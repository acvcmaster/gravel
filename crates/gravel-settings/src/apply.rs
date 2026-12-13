//! Translates the settings into what the engine and the server take. Every value comes from [`super::SETTINGS`]: there
//! are no defaults here.

use std::time::Duration;

use gravel_core::decode::{EngineConfig, PromptSize};
use gravel_core::experts::peer::PeerConfig;
use gravel_core::experts::policy::Policy;
use gravel_core::ngram::NgramConfig;
use gravel_core::ram::RamRequest;
use gravel_cpu::CpuChoice;
use gravel_kernels::dense::WeightFormat;
use gravel_kernels::moe::peer::ReplyForm;
use gravel_model::geometry::LAYERS;
use gravel_server::{ApiKey, ServerConfig};
use gravel_sys::cuda::Context;
use gravel_tokenizer::SamplingDefaults;

use super::value::{Dense, Ranking, Reply, Switch};
use super::{Settings, value::Count};

/// Snapshots of a lone slot with `auto`: one where the last turn began, one where the turn before did, and two spread over
/// the rest.
const SNAPSHOTS_OF_ONE: usize = 4;
/// Snapshots of each of several slots with `auto`. Fewer, because every slot pins them.
const SNAPSHOTS_OF_MANY: usize = 2;

/// Bytes in a MiB.
const MIB: usize = 1 << 20;

/// A number of seconds as a duration.
fn seconds<const MIN: usize, const MAX: usize>(count: Count<MIN, MAX>) -> Duration {
    Duration::from_secs(count.get() as u64)
}

/// Sizes of the memory that stays free, in bytes.
fn mebibytes<const MIN: usize, const MAX: usize>(count: Count<MIN, MAX>) -> usize {
    count.get() * MIB
}

impl Settings {
    /// Snapshots for prefix reuse of each of some slots.
    #[must_use]
    pub fn snapshots_per_slot(&self, slots: usize) -> usize {
        match self.snapshots.get() {
            Some(count) => count.get(),
            None if slots > 1 => SNAPSHOTS_OF_MANY,
            None => SNAPSHOTS_OF_ONE,
        }
    }

    /// How the n-gram table is read.
    #[must_use]
    pub fn ngram(&self) -> NgramConfig {
        NgramConfig {
            table: self.ngram_table,
            cache_bytes: mebibytes(self.ngram_cache_mib),
            queue_depth: self.ngram_queue_depth.get(),
            timeout: seconds(self.ngram_timeout_secs),
        }
    }

    /// The prompt path, if it is on.
    #[must_use]
    pub fn prompt(&self) -> Option<PromptSize> {
        (self.prompt_path == Switch::On).then(|| PromptSize {
            chunk: self.prompt_chunk_tokens.get(),
            pass: self.prompt_pass_tokens.get(),
            ring: self.prompt_ring_experts.get(),
            shortest: self.prompt_min_tokens.get(),
        })
    }

    /// The engine's configuration for some slots, without a second card. `gravel serve` uses [`Self::slots`] of them, and
    /// every other command one.
    #[must_use]
    pub fn engine(&self, slots: usize) -> EngineConfig {
        let copies = self.swap_copies_per_window.get();
        EngineConfig {
            format: match self.dense {
                Dense::Bf16 => WeightFormat::Bf16,
                Dense::Int8 => WeightFormat::Int8Rows,
            },
            sequences: slots,
            reserve: mebibytes(self.vram_free_mib),
            // The plan counts the spare slots too, which hold no expert for good.
            slots: self
                .gpu_experts
                .get()
                .map(|experts| experts.count() + 2 * copies),
            copies_per_window: copies,
            policy: match self.swap_policy {
                Ranking::Lru => Policy::Lru,
                Ranking::Decayed => Policy::Decayed {
                    half_life: self.swap_half_life_tokens.get(),
                },
            },
            ngram: self.ngram(),
            prompt: self.prompt(),
            snapshots: self.snapshots_per_slot(slots),
            ..EngineConfig::new(self.context.get())
        }
    }

    /// How a second card is used.
    #[must_use]
    pub fn peer(&self, context: Context) -> PeerConfig {
        PeerConfig {
            context,
            shares: self.peer_alloc.get().copied(),
            reserve: mebibytes(self.peer_vram_free_mib),
            deadline: Duration::from_millis(self.peer_deadline_ms.get() as u64),
            form: match self.peer_reply {
                Reply::Sums => ReplyForm::Sums,
                Reply::Outputs => ReplyForm::Outputs,
            },
        }
    }

    /// What the engine takes of the RAM with some slots.
    #[must_use]
    pub fn ram(&self, slots: usize) -> RamRequest {
        RamRequest {
            layers: LAYERS,
            snapshots: slots * self.snapshots_per_slot(slots),
            ngram: self.ngram(),
            keep_free: mebibytes(self.ram_free_mib) as u64,
        }
    }

    /// The CPUs of the engine's threads.
    #[must_use]
    pub fn cpu_choice(&self) -> CpuChoice {
        CpuChoice {
            cpus: self.cpus.get().map(|list| list.get().to_vec()),
            threads: self.cpu_threads.get().map(|count| count.get()),
        }
    }

    /// How tokens are chosen for requests that do not say.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the kernel samples with FP32 parameters, and the ranks are at most 64"
    )]
    pub fn sampling(&self) -> SamplingDefaults {
        SamplingDefaults {
            do_sample: true,
            temperature: self.default_temperature.get() as f32,
            top_k: self.default_top_k.get() as u32,
            top_p: self.default_top_p.get() as f32,
        }
    }

    /// The server's configuration, with the key from the environment.
    #[must_use]
    pub fn server(&self, api_key: Option<ApiKey>) -> ServerConfig {
        ServerConfig {
            addr: self.listen,
            api_key,
            max_connections: self.max_connections.get(),
            max_head_bytes: self.max_head_kib.get() << 10,
            max_body_bytes: mebibytes(self.max_body_mib),
            idle_timeout: seconds(self.idle_timeout_secs),
            request_timeout: seconds(self.request_timeout_secs),
            write_timeout: seconds(self.write_timeout_secs),
            keepalive_interval: seconds(self.keepalive_secs),
            resume_window: seconds(self.resume_window_secs),
            resume_bytes: mebibytes(self.resume_memory_mib),
            shutdown_timeout: seconds(self.shutdown_timeout_secs),
            ..ServerConfig::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::resolve;

    /// The defaults.
    fn defaults() -> Settings {
        resolve(&[]).settings
    }

    mod defaults_are_what_they_were {
        use super::*;

        #[test]
        fn for_the_engine() {
            let (ours, theirs) = (defaults().engine(1), EngineConfig::new(32_768));
            assert_eq!(ours.format, theirs.format);
            assert_eq!((ours.context, ours.sequences), (32_768, 1));
            assert_eq!((ours.reserve, ours.slots), (theirs.reserve, theirs.slots));
            assert_eq!(ours.copies_per_window, theirs.copies_per_window);
            assert_eq!(ours.policy, theirs.policy);
            assert_eq!(ours.ngram, theirs.ngram);
            assert_eq!((ours.graphs, ours.layers), (theirs.graphs, theirs.layers));
            assert!(ours.peer.is_none());
        }

        /// `card.rs`, `generation.rs` and the others have these as private constants until they take the settings.
        #[test]
        fn for_what_the_engine_still_has_as_constants() {
            let squeeze = |text: &str| text.split_whitespace().collect::<Vec<_>>().join(" ");
            let card = squeeze(include_str!("../../gravel-core/src/backend/card.rs"));
            let others = [
                include_str!("../../gravel-core/src/backend/mod.rs"),
                include_str!("../../gravel-core/src/decode/generation.rs"),
                include_str!("../../gravel-core/src/decode/engine.rs"),
                include_str!("../../gravel-core/src/decode/mod.rs"),
                include_str!("../../gravel-core/src/experts/peer.rs"),
                include_str!("../../gravel-kernels/src/params/batch.rs"),
            ];
            let others = squeeze(&others.concat());
            let settings = defaults();
            let prompt = settings.prompt().unwrap();
            let in_card = [
                format!(
                    "PromptSize {{ chunk: {}, pass: {}, ring: {}, shortest: {}, }}",
                    prompt.chunk, prompt.pass, prompt.ring, prompt.shortest
                ),
                format!("SNAPSHOTS: usize = {};", settings.snapshots_per_slot(1)),
                format!(
                    "SNAPSHOTS_OF_MANY: usize = {};",
                    settings.snapshots_per_slot(2)
                ),
                format!(
                    "KEEP_FREE: u64 = {} << 30;",
                    settings.ram_free_mib.get() >> 10
                ),
                format!("READERS: usize = {};", settings.load_threads),
            ];
            for text in in_card {
                assert!(card.contains(&text), "{text}");
            }

            let elsewhere = [
                format!("const QUEUE: usize = {};", settings.queue_requests),
                format!("const SLICE: usize = {};", settings.prompt_slice_tokens),
                format!(
                    "PASS_LIMIT: Duration = Duration::from_secs({});",
                    settings.prompt_timeout_secs
                ),
                format!("WINDOW_ROWS: usize = {};", settings.window_rows),
                format!("BATCH_ROWS: usize = {};", settings.batch_rows),
                format!(
                    "reserve: {} << 20, deadline: Duration::from_millis({}), form: ReplyForm::Sums,",
                    settings.peer_vram_free_mib, settings.peer_deadline_ms
                ),
            ];
            for text in elsewhere {
                assert!(others.contains(&text), "{text}");
            }
        }

        #[test]
        fn for_the_server() {
            let ours = format!("{:?}", defaults().server(None));
            assert_eq!(ours, format!("{:?}", ServerConfig::default()));
        }

        #[test]
        fn for_requests() {
            assert_eq!(defaults().sampling(), SamplingDefaults::OFFICIAL);
            assert_eq!(defaults().default_max_tokens.get(), None);
        }

        #[test]
        fn for_the_threads() {
            assert_eq!(defaults().cpu_choice(), CpuChoice::default());
        }
    }

    mod engine {
        use super::*;

        #[test]
        fn takes_every_setting() {
            let settings = resolve(&[
                ("context", "1000"),
                ("dense", "int8"),
                ("vram-free-mib", "100"),
                ("gpu-experts", "50%"),
                ("swap-copies-per-window", "8"),
                ("swap-half-life-tokens", "32.5"),
                ("ngram-table", "ram"),
                ("ngram-timeout-secs", "3"),
                ("prompt-pass-tokens", "2048"),
                ("prompt-chunk-tokens", "256"),
                ("prompt-ring-experts", "300"),
                ("prompt-min-tokens", "100"),
                ("snapshots", "7"),
            ])
            .settings;
            let config = settings.engine(3);
            assert_eq!((config.context, config.sequences), (1000, 3));
            assert_eq!(config.format, WeightFormat::Int8Rows);
            assert_eq!(config.reserve, 100 << 20);
            assert_eq!((config.slots, config.copies_per_window), (Some(5136), 8));
            assert_eq!(config.policy, Policy::Decayed { half_life: 32.5 });
            assert_eq!(config.ngram.table, gravel_core::ngram::TablePlace::Ram);
            assert_eq!(config.ngram.timeout, Duration::from_secs(3));
            let size = PromptSize {
                chunk: 256,
                pass: 2048,
                ring: 300,
                shortest: 100,
            };
            assert_eq!((config.prompt, config.snapshots), (Some(size), 7));
            assert!(size.check().is_ok());
            assert_eq!(settings.ram(3).snapshots, 21);
            let lru = resolve(&[("swap-policy", "lru"), ("prompt-path", "off")]).settings;
            assert_eq!(lru.engine(1).policy, Policy::Lru);
            assert_eq!(lru.engine(1).prompt, None);
        }
    }
}

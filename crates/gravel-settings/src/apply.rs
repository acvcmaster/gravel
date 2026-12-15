//! Translates the settings into what the engine and the server take. Every value comes from [`super::SETTINGS`]: there
//! are no defaults here.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use gravel_core::backend::{CardOptions, PeerOptions, RequestSettings};
use gravel_core::decode::{EngineConfig, PromptSize, RowLimits};
use gravel_core::draft::{DraftConfig, DrafterKind};
use gravel_core::experts::policy::Policy;
use gravel_core::experts::predict::{ExpertPrediction, RouterAhead};
use gravel_core::ngram::NgramConfig;
use gravel_core::vision::ImageLimits;
use gravel_cpu::CpuChoice;
use gravel_kernels::dense::WeightFormat;
use gravel_kernels::moe::peer::ReplyForm;
use gravel_server::{ApiKey, ReasoningEffort, ServerConfig, WebSearch};
use gravel_tokenizer::SamplingDefaults;

use super::value::{Dense, Drafter, Effort, ExpertRam, Guessing, Ranking, Reply, Switch};
use super::{Settings, value::Count};

/// Snapshots of a lone slot with `auto`: one where the last turn began, one where the turn before did, and two spread over
/// the rest.
const SNAPSHOTS_OF_ONE: usize = 4;
/// Snapshots of each of several slots with `auto`. Fewer, because every slot pins them.
const SNAPSHOTS_OF_MANY: usize = 2;

/// Experts copied to each card for each window with `auto` and one card. Measured on the 5070 alone with changing texts
/// (`docs/spec/drafting.md`, "The limit of swaps per window"): 225 to 230 tok/s at 32 against 179 to 182 at 8. The 5060 Ti
/// alone was not measured.
const COPIES_ALONE: usize = 32;
/// Experts copied to each card for each window with `auto` and a second card. Measured with both cards and changing texts
/// (same section): 309 to 349 tok/s at 8 against 284 to 299 at 32.
const COPIES_WITH_PEER: usize = 8;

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

    /// Experts copied to each card for each window at most.
    #[must_use]
    pub fn copies_per_window(&self) -> usize {
        match self.swap_copies_per_window.get() {
            Some(count) => count.get(),
            None if self.gpu.peer.is_some() => COPIES_WITH_PEER,
            None => COPIES_ALONE,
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
            readers: self.load_threads.get(),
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
            fp4: self.prompt_fp4 == Switch::On,
        })
    }

    /// How to draft, if at all.
    #[must_use]
    pub fn drafter(&self) -> Option<DraftConfig> {
        let kind = match self.drafter {
            Drafter::Off => return None,
            Drafter::Dflash2 => DrafterKind::Dflash2,
            Drafter::Mtp => DrafterKind::Mtp,
        };
        Some(DraftConfig {
            kind,
            drafts: self.draft_tokens.get().map(|count| count.get()),
        })
    }

    /// How requests are treated.
    #[must_use]
    pub fn requests(&self) -> RequestSettings {
        RequestSettings {
            sampling: self.sampling(),
            max_tokens: self.default_max_tokens.get().map(|count| count.get()),
            effort: match self.default_effort {
                Effort::None => ReasoningEffort::Off,
                Effort::Low => ReasoningEffort::Low,
                Effort::High => ReasoningEffort::High,
                Effort::Xhigh => ReasoningEffort::XHigh,
            },
            images: (self.vision == Switch::On && !self.gpu.is_cpu()).then(|| ImageLimits {
                images: self.max_images.get(),
                file_bytes: mebibytes(self.max_image_mib),
                pixels: self.max_image_megapixels.get() as u64 * 1_000_000,
                held_bytes: mebibytes(self.image_memory_mib),
            }),
            queue: self.queue_requests.get(),
            model_id: self.model_name.get().map(|id| id.get().to_owned()),
        }
    }

    /// How to run the model from a pack with some slots. `gravel serve` uses [`Self::slots`] of them, and every other command
    /// one.
    #[must_use]
    pub fn card(&self, (pack, slots): (&Path, usize)) -> CardOptions {
        CardOptions {
            pack: pack.to_owned(),
            card: self.gpu.main,
            peer: self.peer(),
            engine: self.engine(slots),
            keep_free: mebibytes(self.ram_free_mib) as u64,
            expert_ram: match self.expert_ram {
                ExpertRam::Auto => gravel_core::ram::ExpertRam::Auto,
                ExpertRam::All => gravel_core::ram::ExpertRam::All,
                ExpertRam::Mib(mib) => gravel_core::ram::ExpertRam::Bytes(mib << 20),
            },
            readers: self.load_threads.get(),
            requests: self.requests(),
        }
    }

    /// The engine's configuration for some slots, without a second card.
    #[must_use]
    pub fn engine(&self, slots: usize) -> EngineConfig {
        let copies = self.copies_per_window();
        EngineConfig {
            format: match self.dense {
                Dense::Bf16 => WeightFormat::Bf16,
                Dense::Int8 => WeightFormat::Int8Rows,
            },
            sequences: slots,
            reserve: mebibytes(self.vram_free_mib),
            // The plan counts the spare slots too, which hold no expert for good, also those of the router ahead.
            slots: self
                .gpu_experts
                .get()
                .map(|experts| experts.count() + 2 * copies + self.prediction_spares()),
            copies_per_window: copies,
            policy: match self.swap_policy {
                Ranking::Lru => Policy::Lru,
                Ranking::Decayed => Policy::Decayed {
                    half_life: self.swap_half_life_tokens.get(),
                },
            },
            ngram: self.ngram(),
            prompt: self.prompt(),
            vision: self.vision == Switch::On,
            drafter: self.drafter(),
            snapshots: self.snapshots_per_slot(slots),
            rows: RowLimits {
                window: self.window_rows.get(),
                batch: self.batch_rows.get(),
                slice: self.prompt_slice_tokens.get(),
            },
            cpus: self.cpu_choice(),
            pass_limit: seconds(self.prompt_timeout_secs),
            image_limit: seconds(self.image_timeout_secs),
            prediction: self.prediction(),
            ..EngineConfig::new(self.context.get())
        }
    }

    /// The slots that the guesses keep free on top of those for the swaps.
    fn prediction_spares(&self) -> usize {
        match self.expert_prediction {
            Guessing::Router => self.expert_prediction_spares.get(),
            Guessing::Off | Guessing::TokenId => 0,
        }
    }

    /// How the main card guesses the experts of a window, if it does.
    fn prediction(&self) -> Option<ExpertPrediction> {
        match self.expert_prediction {
            Guessing::Off => None,
            Guessing::TokenId => Some(ExpertPrediction::TokenIds {
                // At most 100, as the setting allows.
                least: u8::try_from(self.expert_prediction_percent.get())
                    .map_or(1.0, |percent| f64::from(percent) / 100.0),
            }),
            Guessing::Router => Some(ExpertPrediction::Router(RouterAhead {
                best: self.expert_prediction_experts.get(),
                margin: Duration::from_micros(self.expert_prediction_margin_us.get() as u64),
                spares: self.expert_prediction_spares.get(),
                cold_prefetch: false,
            })),
        }
    }

    /// How a second card is used, if there is one.
    #[must_use]
    pub fn peer(&self) -> Option<PeerOptions> {
        self.gpu.peer.map(|card| PeerOptions {
            card,
            shares: self.peer_alloc.get().copied(),
            reserve: mebibytes(self.peer_vram_free_mib),
            deadline: Duration::from_millis(self.peer_deadline_ms.get() as u64),
            form: match self.peer_reply {
                Reply::Sums => ReplyForm::Sums,
                Reply::Outputs => ReplyForm::Outputs,
            },
        })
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

    /// The server's configuration, with the key from the environment and who searches the web.
    #[must_use]
    pub fn server(
        &self,
        (api_key, web_search): (Option<ApiKey>, Option<Arc<dyn WebSearch>>),
    ) -> ServerConfig {
        ServerConfig {
            web_ui: self.web_ui == Switch::On,
            web_search,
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
            assert_eq!(ours.rows, theirs.rows);
            assert_eq!(ours.pass_limit, theirs.pass_limit);
            assert_eq!(ours.image_limit, theirs.image_limit);
            assert_eq!(ours.prediction, theirs.prediction);
        }

        #[test]
        fn for_what_only_the_settings_know() {
            let settings = defaults();
            let one = settings.card((Path::new("p"), 1));
            let prompt = PromptSize {
                chunk: 512,
                pass: 4096,
                ring: 288,
                shortest: 320,
                fp4: false,
            };
            assert_eq!(one.engine.prompt, Some(prompt));
            assert_eq!(
                (one.card, one.keep_free, one.readers),
                (Some(0), 2 << 30, 6)
            );
            assert_eq!((one.engine.snapshots, one.engine.vision), (4, true));
            assert_eq!(settings.engine(2).snapshots, 2);
            assert_eq!((one.engine.drafter, one.peer), (None, None));
            let two = resolve(&[("gpu", "1,0")]).settings.peer();
            let peer = PeerOptions {
                card: 0,
                shares: None,
                reserve: 512 << 20,
                deadline: Duration::from_millis(20),
                form: ReplyForm::Sums,
            };
            assert_eq!(two, Some(peer));
            assert_eq!(defaults().web_search, crate::value::WebSearch::Off);
        }

        #[test]
        fn for_the_server() {
            let ours = format!("{:?}", defaults().server((None, None)));
            assert_eq!(ours, format!("{:?}", ServerConfig::default()));
        }

        #[test]
        fn for_requests() {
            assert_eq!(defaults().requests(), RequestSettings::default());
        }

        #[test]
        fn for_the_threads() {
            assert_eq!(defaults().cpu_choice(), CpuChoice::default());
        }
    }

    mod every_setting {
        use super::*;
        use crate::SETTINGS;

        /// Settings with another value than the default one, what they need beside them, and what they must lead to.
        const CHANGES: &[(&str, &str, &str, &str)] = &[
            ("gpu", "3", "", "card: Some(3),"),
            ("context", "1000", "", "context: 1000,"),
            ("dense", "int8", "", "format: Int8Rows,"),
            (
                "drafter",
                "mtp",
                "",
                "drafter: Some(DraftConfig { kind: Mtp, drafts: None })",
            ),
            ("slots", "3", "", "sequences: 3,"),
            ("listen", "0.0.0.0:99", "", "addr: 0.0.0.0:99,"),
            ("web-ui", "off", "", "web_ui: false,"),
            ("model-name", "swift", "", "model_id: Some(\"swift\") }"),
            ("web-search", "ddg", "", "search: Ddg"),
            ("gpu-experts", "50%", "", "slots: Some(5184),"),
            ("vram-free-mib", "3", "", "reserve: 3145728,"),
            ("ram-free-mib", "3", "", "keep_free: 3145728,"),
            ("expert-ram", "4.5", "", "expert_ram: Bytes(4831838208),"),
            ("snapshots", "7", "", "snapshots: 7,"),
            ("ngram-table", "ram", "", "table: Ram,"),
            ("ngram-cache-mib", "3", "", "cache_bytes: 3145728,"),
            ("ngram-queue-depth", "64", "", "queue_depth: 64,"),
            ("ngram-timeout-secs", "3", "", "timeout: 3s, readers"),
            ("prompt-path", "off", "vision=off", "prompt: None,"),
            ("prompt-pass-tokens", "8192", "", "pass: 8192,"),
            ("prompt-chunk-tokens", "256", "", "chunk: 256,"),
            ("prompt-ring-experts", "300", "", "ring: 300,"),
            ("prompt-min-tokens", "100", "", "shortest: 100,"),
            ("prompt-fp4", "on", "", "fp4: true }"),
            ("cpus", "2-4", "", "cpus: Some([2, 3, 4]),"),
            ("cpu-threads", "2", "", "threads: Some(2) }"),
            ("load-threads", "3", "", "readers: 3 }, graphs"),
            (
                "peer-alloc",
                "35,65",
                "gpu=0,1",
                "shares: Some(Shares { main: 3500, peer: 6500 })",
            ),
            (
                "peer-vram-free-mib",
                "3",
                "gpu=0,1",
                "reserve: 3145728, deadline",
            ),
            ("peer-deadline-ms", "3", "gpu=0,1", "deadline: 3ms,"),
            ("vision", "off", "", "vision: false,"),
            (
                "max-images",
                "3",
                "",
                "images: Some(ImageLimits { images: 3,",
            ),
            ("max-image-mib", "3", "", "file_bytes: 3145728,"),
            ("max-image-megapixels", "3", "", "pixels: 3000000,"),
            ("image-memory-mib", "65", "", "held_bytes: 68157440 }"),
            ("default-temperature", "0.5", "", "temperature: 0.5,"),
            ("default-top-p", "0.5", "", "top_p: 0.5 }"),
            ("default-top-k", "3", "", "top_k: 3,"),
            ("default-max-tokens", "3", "", "max_tokens: Some(3),"),
            ("default-effort", "low", "", "effort: Low,"),
            ("queue-requests", "3", "", "queue: 3,"),
            ("max-connections", "3", "", "max_connections: 3,"),
            ("max-body-mib", "3", "", "max_body_bytes: 3145728,"),
            ("max-head-kib", "3", "", "max_head_bytes: 3072,"),
            ("idle-timeout-secs", "3", "", "idle_timeout: 3s,"),
            ("request-timeout-secs", "3", "", "request_timeout: 3s,"),
            ("write-timeout-secs", "3", "", "write_timeout: 3s,"),
            ("keepalive-secs", "3", "", "keepalive_interval: 3s,"),
            ("resume-window-secs", "3", "", "resume_window: 3s,"),
            ("resume-memory-mib", "3", "", "resume_bytes: 3145728,"),
            ("shutdown-timeout-secs", "3", "", "shutdown_timeout: 3s"),
            ("window-rows", "3", "", "rows: RowLimits { window: 3,"),
            ("batch-rows", "9", "slots=2", "batch: 9,"),
            ("prompt-slice-tokens", "512", "slots=2", "slice: 512 }"),
            ("prompt-timeout-secs", "3", "", "pass_limit: 3s,"),
            ("image-timeout-secs", "3", "", "image_limit: 3s,"),
            (
                "draft-tokens",
                "2",
                "drafter=mtp",
                "kind: Mtp, drafts: Some(2) }",
            ),
            ("swap-policy", "lru", "", "policy: Lru,"),
            ("swap-half-life-tokens", "32.5", "", "half_life: 32.5 }"),
            ("swap-copies-per-window", "3", "", "copies_per_window: 3,"),
            (
                "expert-prediction",
                "token-id",
                "",
                "prediction: Some(TokenIds { least: 0.75 }) }",
            ),
            (
                "expert-prediction-percent",
                "40",
                "expert-prediction=token-id",
                "prediction: Some(TokenIds { least: 0.4 }) }",
            ),
            (
                "expert-prediction-experts",
                "16",
                "expert-prediction=router",
                "best: 16,",
            ),
            (
                "expert-prediction-spares",
                "7",
                "expert-prediction=router",
                "spares: 7,",
            ),
            (
                "expert-prediction-margin-us",
                "30",
                "expert-prediction=router",
                "margin: 30µs,",
            ),
            ("peer-reply", "outputs", "gpu=0,1", "form: Outputs }"),
        ];

        /// Everything that `gravel serve` starts with.
        fn effect(pairs: &[(&str, &str)]) -> String {
            let resolved = resolve(pairs);
            resolved.check(crate::Use::Server).unwrap();
            let settings = &resolved.settings;
            let options = settings.card((Path::new("p"), settings.slots.get()));
            let server = settings.server((None, None));
            let search = resolved.web_search();
            format!("{options:?} {server:?} search: {search:?}")
        }

        #[test]
        fn reaches_the_place_that_uses_it() {
            for (name, value, beside, want) in CHANGES {
                let beside = beside.split_once('=');
                let without: Vec<_> = beside.into_iter().collect();
                // The setting may be what the other one is about.
                let with: Vec<_> = without.iter().copied().chain([(*name, *value)]).collect();
                let (before, after) = (effect(&without), effect(&with));
                assert!(!before.contains(want), "{name} proves nothing: {before}");
                assert!(after.contains(want), "{name}: no {want:?} in {after}");
            }
        }

        #[test]
        fn reaches_every_reader() {
            let text = effect(&[("load-threads", "3")]);
            assert_eq!(text.matches("readers: 3").count(), 2, "{text}");
        }

        #[test]
        fn is_in_this_test() {
            for setting in SETTINGS {
                let count = CHANGES.iter().filter(|change| change.0 == setting.name);
                assert_eq!(count.count(), 1, "{}", setting.name);
            }
        }
    }

    mod ram {
        use super::*;

        /// What the engine is planned to take.
        fn ram(pairs: &[(&str, &str)]) -> gravel_core::ram::RamRequest {
            resolve(pairs).settings.card((Path::new("p"), 1)).ram()
        }

        #[test]
        fn counts_the_drafter_and_the_images() {
            let plain = ram(&[]);
            // 512 MiB of pixels, and 256 MiB for the decoder.
            assert_eq!((plain.drafter, plain.images), (0, 768 << 20));
            assert_eq!(ram(&[("vision", "off")]).images, 0);
            assert_eq!(ram(&[("max-image-megapixels", "100")]).images, 1 << 30);
            assert!(ram(&[("drafter", "dflash2")]).drafter > 0);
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
                ("prompt-fp4", "on"),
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
                fp4: true,
            };
            assert_eq!((config.prompt, config.snapshots), (Some(size), 7));
            assert!(size.check().is_ok());
            assert_eq!(settings.card((Path::new("p"), 3)).ram().snapshots, 21);
            let lru = resolve(&[("swap-policy", "lru"), ("prompt-path", "off")]).settings;
            assert_eq!(lru.engine(1).policy, Policy::Lru);
            assert_eq!(lru.engine(1).prompt, None);
        }
    }

    mod prompt_fp4 {
        use super::*;

        #[test]
        fn is_off_by_default_and_on_only_when_asked() {
            let size = |given: &[(&str, &str)]| resolve(given).settings.engine(1).prompt;
            assert_eq!(size(&[]).map(|size| size.fp4), Some(false));
            assert_eq!(
                size(&[("prompt-fp4", "off")]).map(|size| size.fp4),
                Some(false)
            );
            assert_eq!(
                size(&[("prompt-fp4", "on")]).map(|size| size.fp4),
                Some(true)
            );
        }

        #[test]
        fn changes_nothing_else_of_the_prompt_path() {
            let size = |given: &[(&str, &str)]| resolve(given).settings.engine(1).prompt;
            let (off, on) = (size(&[]).unwrap(), size(&[("prompt-fp4", "on")]).unwrap());
            assert_eq!(PromptSize { fp4: true, ..off }, on);
        }

        #[test]
        fn has_no_prompt_path_without_one() {
            let settings = resolve(&[
                ("prompt-path", "off"),
                ("vision", "off"),
                ("prompt-fp4", "on"),
            ]);
            assert_eq!(settings.settings.engine(1).prompt, None);
        }
    }

    mod copies_per_window {
        use super::*;

        #[test]
        fn auto_is_32_with_one_card() {
            assert_eq!(defaults().copies_per_window(), 32);
            assert_eq!(defaults().engine(1).copies_per_window, 32);
        }

        #[test]
        fn auto_is_8_with_a_second_card() {
            let settings = resolve(&[("gpu", "0,1")]).settings;
            assert_eq!(settings.copies_per_window(), 8);
            assert_eq!(settings.engine(1).copies_per_window, 8);
        }

        #[test]
        fn a_number_wins_over_the_cards() {
            let settings = resolve(&[("gpu", "0,1"), ("swap-copies-per-window", "0")]).settings;
            assert_eq!(settings.copies_per_window(), 0);
        }
    }
}

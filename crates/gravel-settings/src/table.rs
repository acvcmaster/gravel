//! The settings themselves. This is the only place where one is defined: the options, the keys of the config file, the
//! help, the defaults and the limits all come from here.
//!
//! **To add a setting,** add it to the table below and to `docs/spec/settings.md`, and use its field in
//! [`super::apply`]. If some combination of it with others cannot work, refuse that in [`super::check`].

use std::net::SocketAddr;

use gravel_core::experts::placement::Shares;
use gravel_core::ngram::TablePlace;

use super::SettingsError;
use super::value::{
    Auto, Cards, Count, CpuList, Dense, Drafter, Effort, ExpertRam, Experts, Guessing, ModelId,
    Ranking, Real, Reply, Switch, Value, WebSearch,
};

/// A part of the help. The order is that of the help.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    /// What most people set.
    Model,
    /// The same for the server.
    Serving,
    /// Memory of the cards and of the machine.
    Memory,
    /// The n-gram table.
    Ngram,
    /// Reading prompts.
    Prompts,
    /// Threads.
    Cpu,
    /// A second card.
    Peer,
    /// Images in prompts.
    Images,
    /// What a request gets that does not say.
    Requests,
    /// Limits of the server.
    Limits,
    /// What needs knowledge of the engine, and a benchmark.
    Tuning,
}

impl Group {
    /// The heading in the help. `None` puts the group under the ordinary options, which come first.
    #[must_use]
    pub const fn heading(self) -> Option<&'static str> {
        match self {
            Self::Model | Self::Serving => None,
            Self::Memory => Some("Memory"),
            Self::Ngram => Some("N-gram table"),
            Self::Prompts => Some("Prompts"),
            Self::Cpu => Some("CPU"),
            Self::Peer => Some("Second card"),
            Self::Images => Some("Images"),
            Self::Requests => Some("Defaults of requests"),
            Self::Limits => Some("Server limits"),
            Self::Tuning => Some("Tuning, for experiments with a benchmark"),
        }
    }

    /// Whether it matters only to `gravel serve`. The other commands take such settings from a config file, so that one
    /// file serves all of them, and do not have the options.
    #[must_use]
    pub const fn is_for_the_server(self) -> bool {
        matches!(self, Self::Serving | Self::Limits)
    }
}

/// A setting.
#[derive(Debug)]
pub struct Setting {
    /// Its name: the option without the dashes, and the key in the config file.
    pub name: &'static str,
    /// What stands for the value in the help.
    pub form: &'static str,
    /// The default, as text.
    pub default: &'static str,
    /// Where it is in the help.
    pub group: Group,
    /// The lines of its description. The first paragraph is the short help.
    description: &'static [&'static str],
    /// What is allowed.
    pub allowed: fn() -> String,
    /// Checks a value and returns the form in which it is printed.
    pub canonical: fn(&str) -> Result<String, String>,
}

impl Setting {
    /// Finds a setting by its name.
    #[must_use]
    pub fn find(name: &str) -> Option<&'static Self> {
        SETTINGS.iter().find(|setting| setting.name == name)
    }

    /// The paragraphs of its description, each on one line.
    fn paragraphs(&self) -> Vec<String> {
        self.description
            .split(|line| line.trim().is_empty())
            .map(|lines| {
                let lines: Vec<&str> = lines.iter().map(|line| line.trim()).collect();
                lines.join(" ")
            })
            .collect()
    }

    /// The short help, with the default.
    #[must_use]
    pub fn short_help(&self) -> String {
        let first = self.paragraphs().swap_remove(0);
        format!("{first} [default: {}]", self.default)
    }

    /// The long help, with the default and what is allowed.
    #[must_use]
    pub fn long_help(&self) -> String {
        let text = self.paragraphs().join("\n\n");
        let allowed = (self.allowed)();
        format!("{text}\n\n[default: {}] [allowed: {allowed}]", self.default)
    }
}

/// Reads a value and prints it again.
fn canonical<T: Value>(text: &str) -> Result<String, String> {
    T::parse(text).map(|value| value.to_string())
}

/// Reads the value of a setting.
fn read<T: Value>((name, text): (&'static str, &str)) -> Result<T, SettingsError> {
    T::parse(text).map_err(|problem| SettingsError::Value { name, problem })
}

/// Declares the settings: [`Settings`] with a field for each, and [`SETTINGS`], which describes them.
macro_rules! settings {
    ($( $group:ident { $(
        $(#[doc = $line:literal])+
        $field:ident: $type:ty, $name:literal $form:literal = $default:literal;
    )+ } )+) => {
        /// The value of every setting.
        #[derive(Clone, Debug, PartialEq)]
        pub struct Settings {
            $( $( $(#[doc = $line])+ pub $field: $type, )+ )+
        }

        /// Every setting, in the order of the help.
        pub static SETTINGS: &[Setting] = &[
            $( $( Setting {
                name: $name,
                form: $form,
                default: $default,
                group: Group::$group,
                description: &[$($line),+],
                allowed: <$type as Value>::allowed,
                canonical: canonical::<$type>,
            }, )+ )+
        ];

        impl Settings {
            /// Reads every value from its text.
            pub(crate) fn from_texts<'a>(
                text: impl Fn(&'static str) -> &'a str,
            ) -> Result<Self, SettingsError> {
                Ok(Self {
                    $( $( $field: read::<$type>(($name, text($name)))?, )+ )+
                })
            }
        }
    };
}

settings! {
    Model {
        /// The card to use, as CUDA numbers them, or two: MAIN,PEER. none runs the model on the CPU alone.
        ///
        /// The first card runs the model. A second one runs experts that the first has no room for. Both orders work.
        ///
        /// none is the CPU mode: the whole model in RAM, on the performance cores, far more slowly than on a card. It runs
        /// one request at a time, without drafting and without images (docs/spec/cpu-mode.md).
        gpu: Cards, "gpu" "N[,M]|none" = "0";

        /// The most tokens of a conversation, prompt and answer together.
        ///
        /// More context takes memory on the card, which is then missing for experts: about 21 KB for each token and slot.
        context: Count<1, 262_144>, "context" "TOKENS" = "32768";

        /// How to store the weights outside the experts.
        ///
        /// bf16 are the checkpoint's values. int8 is faster and leaves more room for experts. Its effect on the answers has
        /// not been measured yet.
        dense: Dense, "dense" "FORMAT" = "bf16";

        /// How to draft tokens, so that one step of the model can check several.
        ///
        /// dflash2 drafts up to 7 tokens at a time, and mtp, the model's own layer, up to 3. Works with one slot only. Both
        /// draft after images too: mtp at the positions of the model and with the image's rows, dflash2 by token count, as
        /// their reference implementation does.
        drafter: Drafter, "drafter" "DRAFTER" = "off";
    }

    Serving {
        /// Requests that can run at the same time.
        ///
        /// Each slot takes memory on the card for a whole --context, which is then missing for experts: about 0.76 GB at
        /// 32768 tokens. If they don't fit, the server doesn't start and says how much is missing.
        slots: Count<1, 8>, "slots" "N" = "1";

        /// The address to listen on.
        ///
        /// Set `GRAVEL_API_KEY` before you let other machines reach it.
        listen: SocketAddr, "listen" "ADDRESS" = "127.0.0.1:8080";

        /// Whether to serve a page for chatting at `/`, beside the APIs.
        ///
        /// If the server has an API key, the page is public and asks for the key. --no-web-ui is the same as --web-ui off.
        web_ui: Switch, "web-ui" "on|off" = "on";

        /// The model id that the APIs report, in `/v1/models` and in every answer.
        ///
        /// auto is the id that the pack holds, which `gravel convert --model-id` set. A pack converted before that is
        /// qwen4-35b-a3b. The owner stays the pack's. A model cannot be called auto here.
        model_name: Auto<ModelId>, "model-name" "ID" = "auto";

        /// Let the web page search the web, through this server.
        ///
        /// With off there is no search and nothing is sent anywhere. Otherwise the reader of the page still has to turn it on.
        /// The model then writes queries with words from the conversation, and they go to the provider from this machine's
        /// address.
        ///
        /// ddg is `DuckDuckGo`, without a key. It has no official interface for this, so the server reads a page made for browsers,
        /// which can change or refuse at any time. Its acceptable use policy forbids to "frame, inline link, or similarly
        /// display any portion of the services within another service", which may cover this: decide for yourself. See
        /// <https://duckduckgo.com/acceptable-use>
        ///
        /// exa is Exa, through its official API. It needs a key in `GRAVEL_EXA_API_KEY`, and each search costs the owner of the key
        /// money. Exa may keep the queries and train models with them.
        web_search: WebSearch, "web-search" "PROVIDER" = "off";
    }

    Memory {
        /// How many experts the card holds.
        ///
        /// auto takes as many as fit. Fewer leave room for other programs on the card, and more experts then run on the CPU,
        /// which is slower. A number that does not fit is refused. With two cards use --peer-alloc instead.
        gpu_experts: Auto<Experts>, "gpu-experts" "N|P%" = "auto";

        /// Memory to leave free on the card.
        ///
        /// Captured graphs and the rounding of allocations use some of it, and so do other programs that start later. If it is
        /// too small, the engine fails while it loads. More costs about 0.6 experts for each MiB.
        vram_free_mib: Count<0, 1_048_576>, "vram-free-mib" "MIB" = "512";

        /// RAM that must stay available once everything is loaded.
        ///
        /// The engine does not start if there would be less. The n-gram cache is taken out of it, up to 256 MiB. Too little
        /// makes the whole machine swap.
        ram_free_mib: Count<0, 1_048_576>, "ram-free-mib" "MIB" = "2048";

        /// RAM for the routed experts. The others are read from the pack while the model runs, which then has to be on an SSD.
        ///
        /// auto keeps all of them, 16.9 GiB, pinned if they fit beside the rest, and otherwise as many as fit, the most used
        /// ones. all keeps all of them or does not start. A number of GiB keeps as many as fit in it, at least 256 (0.42 GiB).
        /// Every expert that is not in RAM when the CPU needs it is read from the SSD, 1.69 MiB each, which makes answers
        /// slower.
        expert_ram: ExpertRam, "expert-ram" "auto|all|GIB" = "auto";

        /// Snapshots of the state of each slot, for starting a prompt where it differs from the last one. 0 turns that off.
        ///
        /// Each takes 64.5 MB of pinned RAM. auto is 4 with one slot and 2 for each of several. With fewer, a prompt that
        /// leaves the last conversation early runs more of its tokens again.
        snapshots: Auto<Count<0, 64>>, "snapshots" "N" = "auto";
    }

    Ngram {
        /// Where the n-gram table is read from while the model runs.
        ///
        /// ssd reads the rows from the pack, which has to be on an SSD. ram loads the whole table at the start, which takes
        /// 20.5 GB of RAM beside the 18 GB of the experts, and then any drive will do. The answers are the same.
        ngram_table: TablePlace, "ngram-table" "PLACE" = "ssd";

        /// The cache for rows from the SSD.
        ///
        /// A larger one saves reads in texts that come back to the same words. What is beyond 256 MiB has to be available
        /// beside --ram-free-mib.
        ngram_cache_mib: Count<1, 1_048_576>, "ngram-cache-mib" "MIB" = "256";

        /// The most reads of the SSD at the same time.
        ///
        /// A token needs 16. The buffers take 4 KiB each of the memory that the user may lock (`ulimit -l`).
        ngram_queue_depth: Count<8, 32_768, 8>, "ngram-queue-depth" "READS" = "256";

        /// How long to wait for the rows of a window before its request fails.
        ///
        /// It also limits how long the card waits for the host, with 5 seconds more.
        ngram_timeout_secs: Count<1, 600>, "ngram-timeout-secs" "SECONDS" = "10";
    }

    Prompts {
        /// Whether long prompts run layer by layer, with each missing expert copied to the card once.
        ///
        /// Images need it, so off works only with --vision off. It runs every prompt in small windows, as answers are. That is several times slower for long prompts, and leaves
        /// the card about 420 more experts.
        prompt_path: Switch, "prompt-path" "on|off" = "on";

        /// Tokens of a prompt that go through one layer before the next.
        ///
        /// More share the cost of copying the experts and take 16 KiB of the card each. It has to be a multiple of
        /// --prompt-chunk-tokens.
        prompt_pass_tokens: Count<1, 262_144>, "prompt-pass-tokens" "TOKENS" = "4096";

        /// Tokens of a prompt that the kernels take at once, which is the batch size of prompts.
        ///
        /// More need larger buffers on the card. How a prompt is cut changes the rounding, so another value can give another
        /// answer.
        prompt_chunk_tokens: Count<1, 1024>, "prompt-chunk-tokens" "TOKENS" = "512";

        /// Places on the card for the experts that a prompt brings in.
        ///
        /// 256 is the least that works for any layer. More let the copies run further ahead, and take 1.8 MB each from the
        /// experts that stay on the card.
        prompt_ring_experts: Count<256, 10_240>, "prompt-ring-experts" "EXPERTS" = "288";

        /// The shortest prompt that runs layer by layer.
        ///
        /// A pass takes about as long however short it is. Shorter prompts, and what is left after the last pass, run in
        /// windows. Which of the two is faster depends on the card and its link.
        prompt_min_tokens: Count<1, 262_144>, "prompt-min-tokens" "TOKENS" = "320";

        /// Whether the routed experts of long prompts run on the FP4 tensor core, with their inputs rounded to 4 bits.
        ///
        /// Answers and short prompts keep the 16-bit path either way. The rounding of the inputs is inferred, not documented
        /// by the checkpoint's makers, and changes the results: see docs/spec/prompt-fp4.md before turning it on.
        prompt_fp4: Switch, "prompt-fp4" "on|off" = "off";
    }

    Cpu {
        /// The logical CPUs for the threads that matter for speed, such as 2-7,10.
        ///
        /// auto takes every performance core but that of CPU 0. The list may only have CPUs of those cores: the others are
        /// refused. Name both threads of at least one core, or the last core goes to the thread that swaps experts.
        cpus: Auto<CpuList>, "cpus" "LIST" = "auto";

        /// Threads that run windows and the experts that are not on a card, one on each core.
        ///
        /// auto is one for each core that --cpus leaves. Fewer keep the machine usable for other work, and make missing
        /// experts slower.
        cpu_threads: Auto<Count<1, 1024>>, "cpu-threads" "N" = "auto";

        /// Threads that read the experts and the n-gram table into RAM at the start. They may use every CPU.
        load_threads: Count<1, 256>, "load-threads" "N" = "6";
    }

    Peer {
        /// The percentage of the routed experts on each of two cards, for example 35,65.
        ///
        /// What is left of 100 runs in RAM. A share that does not fit its card is refused. auto fills the first card, then the
        /// second.
        peer_alloc: Auto<Shares>, "peer-alloc" "MAIN,PEER" = "auto";

        /// Memory to leave free on the second card.
        peer_vram_free_mib: Count<0, 1_048_576>, "peer-vram-free-mib" "MIB" = "512";

        /// How long the first card waits for the second in a layer before it asks the CPU.
        ///
        /// Too short wastes work that was nearly done. Too long makes a card in trouble stop everything for longer.
        peer_deadline_ms: Count<1, 1000>, "peer-deadline-ms" "MS" = "20";
    }

    Images {
        /// Whether the model can look at images.
        ///
        /// They need --prompt-path. off frees the RAM that is kept for them, and refuses every request with an image.
        vision: Switch, "vision" "on|off" = "on";

        /// The most images of a request.
        max_images: Count<1, 1000>, "max-images" "N" = "100";

        /// The largest image file. --max-body-mib usually comes first, as files are a third larger in a request.
        max_image_mib: Count<1, 4096>, "max-image-mib" "MIB" = "64";

        /// The most pixels of an image, in millions, before it is made smaller for the model.
        ///
        /// Decoding takes about 5.4 MB of RAM for each, for one image at a time.
        max_image_megapixels: Count<1, 400>, "max-image-megapixels" "N" = "50";

        /// The most RAM for the images of all requests together, waiting ones included. More are refused as overload.
        ///
        /// An image takes 3 KiB for each of its tokens, at most 48 MiB.
        image_memory_mib: Count<64, 65_536>, "image-memory-mib" "MIB" = "512";
    }

    Requests {
        /// The temperature of requests that set none. 0 always takes the most likely token.
        default_temperature: Real<0, 2>, "default-temperature" "T" = "1";

        /// The nucleus sampling probability of requests that set none.
        default_top_p: Real<0, 1>, "default-top-p" "P" = "0.95";

        /// How many of the most likely tokens to sample from, for requests that do not say.
        default_top_k: Count<1, 64>, "default-top-k" "K" = "20";

        /// The most tokens to generate for requests that set no limit, reasoning included.
        ///
        /// auto is what the context has room for. A prompt that leaves less room than a number given here gets what is left.
        default_max_tokens: Auto<Count<1, 262_144>>, "default-max-tokens" "TOKENS" = "auto";

        /// How much the model reasons for requests that do not say.
        ///
        /// high is what the model's authors use.
        default_effort: Effort, "default-effort" "LEVEL" = "high";
    }

    Limits {
        /// Requests that may wait for a slot. Further ones are refused as overload.
        queue_requests: Count<1, 65_536>, "queue-requests" "N" = "32";

        /// Connections that may be open at the same time. Further ones are refused as overload. Each has a thread.
        max_connections: Count<1, 65_536>, "max-connections" "N" = "256";

        /// The largest body of a request. Images count with a third more than their files.
        max_body_mib: Count<1, 4096>, "max-body-mib" "MIB" = "64";

        /// The largest head of a request.
        max_head_kib: Count<1, 1024>, "max-head-kib" "KIB" = "64";

        /// How long a connection may stay open between requests.
        idle_timeout_secs: Count<1, 86_400>, "idle-timeout-secs" "SECONDS" = "75";

        /// How long a client may take to send a request.
        request_timeout_secs: Count<1, 86_400>, "request-timeout-secs" "SECONDS" = "60";

        /// How long a client may take to accept data before it counts as gone and its request is cancelled.
        write_timeout_secs: Count<1, 86_400>, "write-timeout-secs" "SECONDS" = "30";

        /// How often a stream gets a sign of life while there is no new text.
        ///
        /// Proxies and clients end a stream that is silent for too long. Gravel's own client waits for 40 seconds.
        keepalive_secs: Count<1, 30>, "keepalive-secs" "SECONDS" = "15";

        /// How long a client may stay away from a resumable stream before its request is cancelled or its answer forgotten.
        ///
        /// Until then a request without a client keeps its slot.
        resume_window_secs: Count<1, 86_400>, "resume-window-secs" "SECONDS" = "300";

        /// The most memory for finished answers that a client may still come back for. The oldest go first.
        resume_memory_mib: Count<0, 65_536>, "resume-memory-mib" "MIB" = "64";

        /// How long to wait for open connections when the server ends.
        shutdown_timeout_secs: Count<0, 3600>, "shutdown-timeout-secs" "SECONDS" = "5";
    }

    Tuning {
        /// Tokens of a prompt in one window, for prompts that are too short for --prompt-path and the last ones of others.
        ///
        /// The kernels take up to 8. Fewer make short prompts slower.
        window_rows: Count<1, 8>, "window-rows" "TOKENS" = "8";

        /// Tokens of all slots together in one window, if there are several slots.
        ///
        /// Every slot that generates gets one, so there have to be at least as many as --slots. Short prompts share the rest.
        batch_rows: Count<1, 16>, "batch-rows" "TOKENS" = "16";

        /// Tokens of a prompt that run before the slots that generate get their turn, if there are several slots.
        ///
        /// Fewer make the pauses of the others shorter and the prompt slower. It has to be a multiple of
        /// --prompt-chunk-tokens.
        prompt_slice_tokens: Count<1, 262_144>, "prompt-slice-tokens" "TOKENS" = "1024";

        /// How long a pass of a prompt may take before the engine gives up on the card.
        prompt_timeout_secs: Count<1, 3600>, "prompt-timeout-secs" "SECONDS" = "120";

        /// How long the vision tower may take for the images of a prompt before the engine gives up on the card.
        image_timeout_secs: Count<1, 3600>, "image-timeout-secs" "SECONDS" = "300";

        /// Drafts that every window checks, with a --drafter.
        ///
        /// auto lets the engine pick the number for each window, from how often drafts were right and how long windows took.
        /// mtp drafts 3 at most.
        draft_tokens: Auto<Count<1, 7>>, "draft-tokens" "N" = "auto";

        /// How experts are ranked for a place on a card: by a count of uses that fades, or by the last use.
        swap_policy: Ranking, "swap-policy" "POLICY" = "decayed";

        /// Tokens after which a use of an expert counts half, with --swap-policy decayed.
        ///
        /// Fewer follow a change of topic sooner, more keep what a conversation needs again and again. Tokens of all slots
        /// count.
        swap_half_life_tokens: Real<1, 1_000_000>, "swap-half-life-tokens" "TOKENS" = "64";

        /// Experts copied to each card for each window at most. 0 leaves them where they are from the start.
        ///
        /// auto is 8 with a second card and 32 with one. Each takes two spare places on the card.
        swap_copies_per_window: Auto<Count<0, 1024>>, "swap-copies-per-window" "EXPERTS" = "auto";

        /// Whether the main card copies in the experts that each window is likely to use before the window needs them, and
        /// how it guesses them.
        ///
        /// token-id guesses before the window, from the experts that its tokens took before. router runs the next layer's
        /// router on each layer's input while the window runs, and copies what it ranks best if the copy can land in time.
        /// The copies take spare places of --swap-copies-per-window, so 0 turns this off too. A wrong guess costs a copy.
        expert_prediction: Guessing, "expert-prediction" "off|token-id|router" = "off";

        /// The least chance, in percent, that a window uses an expert for --expert-prediction token-id to copy it.
        expert_prediction_percent: Count<1, 100>, "expert-prediction-percent" "PERCENT" = "75";

        /// The best experts of each row that --expert-prediction router copies in for the next layer.
        expert_prediction_experts: Count<1, 32>, "expert-prediction-experts" "EXPERTS" = "12";

        /// Places on the main card that --expert-prediction router keeps free for its copies, beside the two of
        /// --swap-copies-per-window. They are also the most of its copies that wait to be taken into the table.
        ///
        /// They come out of --gpu-experts, or are added to it if it is given.
        expert_prediction_spares: Count<1, 1024>, "expert-prediction-spares" "EXPERTS" = "32";

        /// How much before the next layer plans a copy of --expert-prediction router has to land.
        expert_prediction_margin_us: Count<0, 10_000>, "expert-prediction-margin-us" "MICROSECONDS" = "0";

        /// What the second card sends back: sums for each row, or the outputs of each expert.
        ///
        /// outputs gives the bits that one card would give with the experts of both. It is slower and meant for checking.
        peer_reply: Reply, "peer-reply" "FORM" = "sums";
    }
}

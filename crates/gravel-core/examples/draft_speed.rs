//! Compares fixed numbers of drafts with what the policy picks, on the same texts in one engine.
//!
//! ```text
//! cargo run --release -p gravel-core --example draft_speed -- DRAFTER [--settings LIST] [--tokens N] [--greedy] [--rounds]
//!     [--pack PATH] [--card N] [--peer N] [--bf16] [--context N]
//!     [--copies N]
//! ```
//!
//! DRAFTER is `dflash2`, `mtp` or `none`. LIST is of numbers from 0 to 7 and `policy`, separated by commas. The settings run in this
//! order and then in the reverse one, so that the state of the machine falls on all of them alike. Every setting gets all the
//! texts each time: two whose tokens are hard to guess and two where they are easy.
//!
//! For each text it prints the speed after the first token, the tokens for each window, the mean times of a window and of the drafter, the
//! time that the CPU spent on experts in a window, and how often each number of drafts ran. A second line has the host's view of a window:
//! preparing, launching, waiting for n-gram rows, waiting for the cards with the CPU's experts in it, and finishing. With `--peer` it has the part
//! that the main card waited for the second one. `--copies` limits the experts copied to a card per window, 32 by default. Run it with nothing else on the machine.
//! `--rounds` prints a line for each round as well: drafts, kept, tokens, and the milliseconds in all, of the drafter and of the CPU,
//! and the margins of the drafts.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_precision_loss,
    reason = "an example, which may stop on a bad argument"
)]

use gravel_core::decode::{
    Engine, EngineConfig, Generation, GenerationOptions, HostRequest, HostWeights, PromptSize,
    open_card,
};
use gravel_core::draft::{DraftConfig, DrafterKind, RoundRecord};
use gravel_core::experts::counters::ExpertSnapshot;
use gravel_core::experts::peer::PeerConfig;
use gravel_kernels::dense::WeightFormat;
use gravel_kernels::head::Sampling;
use gravel_model::geometry::LAYERS;
use gravel_model::pack::{Pack, SectionKind};
use gravel_tokenizer::{
    Conversation, Message, ReasoningEffort, Role, Tokenizer, TokenizerAssets, ids,
};
use std::io::Write;
use std::sync::Arc;
use std::time::Instant;

/// Writes one line to stdout.
macro_rules! say {
    ($($arg:tt)*) => {
        writeln!(std::io::stdout().lock(), $($arg)*).unwrap()
    };
}

/// The texts: what the answers are made of, and how easy their tokens are to guess.
const TEXTS: [(&str, &str); 4] = [
    (
        "hard story",
        "Write a surreal story about a clockmaker in a city where rain falls upwards. Use unusual images in every sentence.",
    ),
    (
        "hard essay",
        "Write a personal essay about what your grandmother's kitchen would say if it could talk. Avoid every cliche.",
    ),
    (
        "easy json",
        "Give me a JSON array of the 40 largest countries by area, each with the fields name, capital, continent, area_km2 and population.",
    ),
    (
        "easy code",
        "Write a Python class with a getter, a setter and a docstring for each of these fields: name, age, email, phone, street, city, \
         country, zip_code, company, title.",
    ),
];

/// Tokens after a change of the text that are timed on their own.
const EARLY: usize = 100;

/// The official sampling.
const OFFICIAL: Sampling = Sampling {
    temperature: 1.0,
    top_k: 20,
    top_p: 0.95,
};

/// Reads the tokenizer out of the pack.
fn tokenizer(pack: &Pack) -> Tokenizer {
    let read = |name: &str| {
        let location = pack.tensor((SectionKind::Blobs, name)).unwrap();
        let mut bytes = vec![0; usize::try_from(location.range.length).unwrap()];
        pack.read((location.range.offset, &mut bytes)).unwrap();
        bytes
    };
    Tokenizer::load(TokenizerAssets {
        tiktoken_model: &read("tiktoken.model"),
        tokenizer_config: &read("tokenizer_config.json"),
    })
    .unwrap()
}

/// The prompt of a text, without reasoning.
fn prompt((tokenizer, text): (&Tokenizer, &str)) -> Vec<u32> {
    let conversation = Conversation {
        messages: vec![Message::text(Role::User, text)],
        reasoning_effort: Some(ReasoningEffort::Off),
        ..Conversation::default()
    };
    tokenizer.render_prompt(&conversation).unwrap().ids
}

/// What one answer gave.
struct Run {
    /// Tokens after the first one.
    tokens: usize,
    /// Seconds they took.
    seconds: f64,
    /// Share of the expert evaluations that the CPU ran.
    cpu: f64,
    /// Seconds that the first [`EARLY`] tokens took, or all of them if there were fewer.
    early: f64,
    /// Windows, and for each of them the experts copied to the cards, those copied again soon, and the milliseconds that the main card
    /// waited for the second.
    per_window: (u64, f64, f64, f64),
    /// The rounds. Empty without a drafter.
    rounds: Vec<RoundRecord>,
}

/// Generates an answer and times everything after its first token.
fn run((engine, prompt, options): (&mut Engine, &[u32], GenerationOptions)) -> Run {
    let mut generation = Generation::start((engine, prompt, options)).unwrap();
    generation.next_token(engine).unwrap().unwrap();
    engine.take_rounds();
    let before = engine.expert_counters();
    let start = Instant::now();
    let mut tokens = 0;
    let mut early = None;
    while generation.next_token(engine).unwrap().is_some() {
        tokens += 1;
        if tokens == EARLY {
            early = Some(start.elapsed().as_secs_f64());
        }
    }

    let seconds = start.elapsed().as_secs_f64();
    let now = engine.expert_counters();
    let evaluations = now.card.evaluations - before.card.evaluations;
    let windows = now.card.windows - before.card.windows;
    let copies = |counters: &ExpertSnapshot| {
        counters.card.copies_landed + counters.peer.map_or(0, |peer| peer.card.copies_landed)
    };
    let repeated = |counters: &ExpertSnapshot| {
        counters.card.copies_repeated + counters.peer.map_or(0, |peer| peer.card.copies_repeated)
    };
    let waited = |counters: &ExpertSnapshot| {
        counters
            .peer
            .map_or(0.0, |peer| peer.waited.as_secs_f64() * 1000.0)
    };
    let each = |value: f64| value / windows.max(1) as f64;
    let per_window = (
        windows,
        each((copies(&now) - copies(&before)) as f64),
        each((repeated(&now) - repeated(&before)) as f64),
        each(waited(&now) - waited(&before)),
    );
    Run {
        tokens,
        seconds,
        early: early.unwrap_or(seconds),
        cpu: (now.host.evaluations - before.host.evaluations) as f64 / evaluations.max(1) as f64,
        per_window,
        rounds: engine.take_rounds(),
    }
}

/// Prints a run.
fn print((setting, text, run): (&str, &str, &Run)) {
    let count = run.rounds.len().max(1) as f64;
    let mean = |value: fn(&RoundRecord) -> f64| run.rounds.iter().map(value).sum::<f64>() / count;
    let milliseconds = |value: f64| value * 1000.0;
    let mut sizes = [0; 8];
    for round in &run.rounds {
        sizes[round.drafts] += 1;
    }

    let proposed: usize = run.rounds.iter().map(|round| round.drafts).sum();
    let kept: usize = run.rounds.iter().map(|round| round.kept).sum();
    say!(
        "{setting}\t{text}\t{:.1} tok/s\t{} tokens\t{:.2} per window\t{:.0}% kept\tCPU {:.1}%\tround {:.2} ms, drafter {:.2}, experts on the CPU {:.2}\tsizes {sizes:?}",
        run.tokens as f64 / run.seconds,
        run.tokens,
        run.tokens as f64 / count,
        100.0 * kept as f64 / proposed.max(1) as f64,
        100.0 * run.cpu,
        milliseconds(mean(|round| round.total.as_secs_f64())),
        milliseconds(mean(|round| round.drafter.as_secs_f64())),
        milliseconds(mean(|round| round.experts.as_secs_f64())),
    );
    let first = run.tokens.min(EARLY);
    say!(
        "\tfirst {first} tokens {:.1} tok/s, then {:.1}",
        first as f64 / run.early,
        (run.tokens - first) as f64 / (run.seconds - run.early).max(1e-9)
    );
    let (windows, copies, repeated, waited) = run.per_window;
    say!(
        "\t{windows} windows: prepare {:.2} ms, launch {:.2}, n-gram rows {:.2}, cards {:.2}, finish {:.2}, {copies:.1} experts copied, {repeated:.1} of them again within 200 windows, {waited:.2} ms waited for the second card",
        milliseconds(mean(|round| round.window.prepare.as_secs_f64())),
        milliseconds(mean(|round| round.window.launch.as_secs_f64())),
        milliseconds(mean(|round| round.window.ngram.as_secs_f64())),
        milliseconds(mean(|round| round.window.serve.as_secs_f64())),
        milliseconds(mean(|round| round.window.finish.as_secs_f64())),
    );
}

/// Loads the engine that the arguments describe.
fn load((arguments, pack): (&[String], &Pack)) -> Engine {
    let get = |name: &str| {
        let at = arguments.iter().position(|argument| argument == name)?;
        arguments.get(at + 1).map(String::as_str)
    };
    let kind = match arguments[0].as_str() {
        "dflash2" => Some(DrafterKind::Dflash2),
        "mtp" => Some(DrafterKind::Mtp),
        "none" => None,
        other => panic!("{other} is not dflash2, mtp or none"),
    };
    let context = open_card(get("--card").map_or(0, |card| card.parse().unwrap())).unwrap();
    let host = Arc::new(
        HostWeights::load(&HostRequest {
            pack,
            context: &context,
            keep_free: 1 << 30,
            threads: 6,
            layers: LAYERS,
            snapshots: 0,
        })
        .unwrap(),
    );
    let config = EngineConfig {
        format: if arguments.iter().any(|argument| argument == "--bf16") {
            WeightFormat::Bf16
        } else {
            WeightFormat::Int8Rows
        },
        prompt: Some(PromptSize {
            chunk: 512,
            pass: 4096,
            ring: 288,
            shortest: 320,
            fp4: false,
        }),
        drafter: kind.map(DraftConfig::new),
        // The default of the settings: 8 with a second card, 32 with one.
        copies_per_window: get("--copies")
            .map_or(if get("--peer").is_some() { 8 } else { 32 }, |text| {
                text.parse().unwrap()
            }),
        peer: get("--peer").map(|card| PeerConfig::new(open_card(card.parse().unwrap()).unwrap())),
        ..EngineConfig::new(get("--context").map_or(32_768, |text| text.parse().unwrap()))
    };
    let mut engine = Engine::load((&context, pack, &host, &config)).unwrap();
    engine.record_rounds();
    say!(
        "{}, {arguments:?}, {} expert slots",
        context.device().name().unwrap(),
        engine.plan().slots
    );
    engine
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let has = |name: &str| arguments.iter().any(|argument| argument == name);
    let get = |name: &str| {
        let at = arguments.iter().position(|argument| argument == name)?;
        arguments.get(at + 1).map(String::as_str)
    };
    let pack = Pack::open(
        get("--pack")
            .unwrap_or("models/qwen4-35b-a3b.gravel")
            .as_ref(),
    )
    .unwrap();
    let tokenizer = tokenizer(&pack);
    let mut engine = load((&arguments, &pack));
    let mut settings: Vec<&str> = get("--settings").unwrap_or("policy").split(',').collect();
    let back: Vec<&str> = settings.iter().rev().copied().collect();
    settings.extend(back);
    let sampling = if has("--greedy") {
        Sampling::GREEDY
    } else {
        OFFICIAL
    };
    let mut totals: Vec<(&str, &str, usize, f64)> = Vec::new();
    // The first answers move experts to the card, so they count for nobody.
    for (pass, setting) in std::iter::once(&settings[0]).chain(&settings).enumerate() {
        engine.set_drafts((*setting != "policy").then(|| setting.parse().unwrap()));
        for (seed, (name, text)) in TEXTS.iter().enumerate() {
            let options = GenerationOptions {
                sampling,
                seed: seed as u64,
                max_tokens: get("--tokens").map_or(400, |text| text.parse().unwrap()),
                stop: ids::STOP_TOKENS.to_vec(),
                images: Arc::default(),
            };
            let run = run((&mut engine, &prompt((&tokenizer, text)), options));
            if pass == 0 {
                continue;
            }

            print((setting, name, &run));
            if has("--rounds") {
                for round in &run.rounds {
                    let part = |time: std::time::Duration| time.as_secs_f64() * 1000.0;
                    say!(
                        "round\t{}\t{}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.2?}",
                        round.drafts,
                        round.kept,
                        round.tokens,
                        part(round.total),
                        part(round.drafter),
                        part(round.experts),
                        &round.margins[..round.drafts]
                    );
                }
            }

            match totals
                .iter_mut()
                .find(|total| total.0 == *setting && total.1 == *name)
            {
                Some(total) => {
                    total.2 += run.tokens;
                    total.3 += run.seconds;
                }
                None => totals.push((setting, name, run.tokens, run.seconds)),
            }
        }
    }

    for (setting, text, tokens, seconds) in totals {
        say!(
            "TOTAL\t{setting}\t{text}\t{:.1} tok/s over {tokens} tokens",
            tokens as f64 / seconds
        );
    }
}

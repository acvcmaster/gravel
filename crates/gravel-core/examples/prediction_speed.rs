//! Compares decoding with and without the prediction of experts, in one engine, on texts that change.
//!
//! ```text
//! cargo run --release -p gravel-core --example prediction_speed -- [--drafter dflash2|none] [--peer N] [--tokens N]
//!     [--modes off,router,token-id] [--percent P] [--experts K] [--margin-us US] [--spares N] [--rounds N] [--pack PATH] [--context N]
//!     [--expert-ram all|min|GIB] [--prompts N,N] [--cold-prefetch]
//! ```
//!
//! `--expert-ram` keeps only that many GiB of experts in RAM (`min` is the least, 256 experts) and reads the rest from the
//! pack on the SSD, as the setting of the same name does. Each pass then also prints what the cache did per token: experts
//! read from the SSD, experts prefetched and those of them asked for while in RAM, the share of lookups that RAM answered and
//! the drive's read rate over the pass. `--prompts` also times, in each pass, one prompt of each of these lengths in tokens
//! (taken from the specification, with a different first line in every pass so that nothing of an earlier one is reused).
//! Every pass prints the n-gram reads' mean latency and the mean time a window waited for its rows. `--cold-prefetch` lets
//! the router ahead read into RAM listed experts colder than the card's coldest resident.
//!
//! A first pass over the texts warms the engine and counts for nobody. Then each round runs the texts once in each mode of
//! `--modes` and once more in the reverse order (A-B-B-A, or A-B-C-C-B-A). The prediction from token ids keeps learning while
//! it is off, so every pass with it starts warm. Each pass prints the speed over all tokens after the first of each text, the
//! CPU's share of the expert evaluations, and per window the copies, the predicted copies and those of them that the window
//! used, and for the router ahead the experts that it listed and that were not on the card, and of those the ones that would
//! have landed late and the ones without a free slot.

#![allow(
    clippy::unwrap_used,
    clippy::cast_precision_loss,
    reason = "an example, which may stop on a bad argument"
)]

use gravel_core::decode::{
    Engine, EngineConfig, Generation, GenerationOptions, HostRequest, HostWeights, PromptSize,
    open_card,
};
use gravel_core::draft::{DraftConfig, DrafterKind};
use gravel_core::experts::cache::{CacheCounters, MIN_PLACES, PLACE_RAM};
use gravel_core::experts::counters::ExpertSnapshot;
use gravel_core::experts::peer::PeerConfig;
use gravel_core::experts::predict::{ExpertPrediction, RouterAhead};
use gravel_core::experts::store::ExpertShare;
use gravel_core::ngram::NgramSnapshot;
use gravel_kernels::dense::WeightFormat;
use gravel_kernels::head::Sampling;
use gravel_model::geometry::LAYERS;
use gravel_model::pack::{Pack, SectionKind};
use gravel_tokenizer::{
    Conversation, Message, ReasoningEffort, Role, Tokenizer, TokenizerAssets, ids,
};
use std::io::Write;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Writes one line to stdout.
macro_rules! say {
    ($($arg:tt)*) => {
        writeln!(std::io::stdout().lock(), $($arg)*).unwrap()
    };
}

/// The texts of `draft_speed`: two whose tokens are hard to guess and two where they are easy.
const TEXTS: [&str; 4] = [
    "Write a surreal story about a clockmaker in a city where rain falls upwards. Use unusual images in every sentence.",
    "Write a personal essay about what your grandmother's kitchen would say if it could talk. Avoid every cliche.",
    "Give me a JSON array of the 40 largest countries by area, each with the fields name, capital, continent, area_km2 and population.",
    "Write a Python class with a getter, a setter and a docstring for each of these fields: name, age, email, phone, street, city, \
     country, zip_code, company, title.",
];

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

/// Loads the engine that the arguments describe.
fn load((arguments, pack): (&[String], &Pack)) -> Engine {
    let get = |name: &str| {
        let at = arguments.iter().position(|argument| argument == name)?;
        arguments.get(at + 1).map(String::as_str)
    };
    let context = open_card(0).unwrap();
    let share = match get("--expert-ram").unwrap_or("all") {
        "all" => ExpertShare::All,
        "min" => ExpertShare::Cached(MIN_PLACES),
        gib => {
            let bytes = gib.parse::<f64>().unwrap() * f64::from(1u32 << 30);
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a positive size in GiB, rounded down to places as the setting does"
            )]
            ExpertShare::Cached(bytes as usize / PLACE_RAM)
        }
    };
    let host = Arc::new(
        HostWeights::load_with((
            &HostRequest {
                pack,
                context: &context,
                keep_free: 1 << 30,
                threads: 6,
                layers: LAYERS,
                snapshots: 0,
            },
            share,
        ))
        .unwrap(),
    );
    let drafter = match get("--drafter").unwrap_or("dflash2") {
        "dflash2" => Some(DrafterKind::Dflash2),
        "mtp" => Some(DrafterKind::Mtp),
        "none" => None,
        other => panic!("{other} is not dflash2, mtp or none"),
    };
    let config = EngineConfig {
        format: WeightFormat::Int8Rows,
        prompt: Some(PromptSize {
            chunk: 512,
            pass: 4096,
            ring: 288,
            shortest: 320,
            fp4: false,
        }),
        drafter: drafter.map(DraftConfig::new),
        // The default of the settings: 8 with a second card, 32 with one.
        copies_per_window: if get("--peer").is_some() { 8 } else { 32 },
        peer: get("--peer").map(|card| PeerConfig::new(open_card(card.parse().unwrap()).unwrap())),
        ..EngineConfig::new(get("--context").map_or(32_768, |text| text.parse().unwrap()))
    };
    let engine = Engine::load((&context, pack, &host, &config)).unwrap();
    say!(
        "{}, {arguments:?}, {} expert slots, experts in RAM: {share:?}",
        context.device().name().unwrap(),
        engine.plan().slots
    );
    engine
}

/// What a pass over the texts gave.
struct Pass {
    /// Tokens after the first of each text.
    tokens: usize,
    /// Seconds they took.
    seconds: f64,
    /// The counters before and after.
    counters: [ExpertSnapshot; 2],
    /// The n-gram counters before and after.
    ngram: [NgramSnapshot; 2],
    /// Each prompt of `--prompts`: its length and the seconds until its first token.
    prompts: Vec<(usize, f64)>,
}

/// The prompts of `--prompts`: the specification, as many tokens as asked, after a first line that differs in every pass.
fn prompts((tokenizer, lengths, pass): (&Tokenizer, &[usize], usize)) -> Vec<Vec<u32>> {
    const SPECIFICATION: [&str; 3] = [
        include_str!("../../../docs/spec/text-decoder.md"),
        include_str!("../../../docs/spec/prompt-path.md"),
        include_str!("../../../docs/spec/decode-contract.md"),
    ];
    lengths
        .iter()
        .enumerate()
        .map(|(index, length)| {
            let text = format!(
                "Pass {pass}, prompt {index}: summarise this.\n{}",
                SPECIFICATION.concat()
            );
            let mut tokens = tokenizer.encode_text(&text);
            assert!(
                tokens.len() >= *length,
                "the prompts have {} tokens at most",
                tokens.len()
            );
            tokens.truncate(*length);
            tokens
        })
        .collect()
}

/// Runs every text once and times everything after the first token of each, then times each prompt to its first token.
fn pass(
    (engine, tokenizer, (max_tokens, prompts)): (&mut Engine, &Tokenizer, (usize, &[Vec<u32>])),
) -> Pass {
    let ngram = engine.ngram_counters();
    let ngram_before = ngram.snapshot();
    let before = engine.expert_counters();
    let mut tokens = 0;
    let mut seconds = 0.0;
    for (seed, text) in TEXTS.iter().enumerate() {
        let conversation = Conversation {
            messages: vec![Message::text(Role::User, *text)],
            reasoning_effort: Some(ReasoningEffort::Off),
            ..Conversation::default()
        };
        let prompt = tokenizer.render_prompt(&conversation).unwrap().ids;
        let options = GenerationOptions {
            sampling: OFFICIAL,
            seed: seed as u64,
            max_tokens,
            stop: ids::STOP_TOKENS.to_vec(),
            images: Arc::default(),
        };
        let mut generation = Generation::start((&mut *engine, &prompt, options)).unwrap();
        generation.next_token(engine).unwrap();
        let start = Instant::now();
        while generation.next_token(engine).unwrap().is_some() {
            tokens += 1;
        }

        seconds += start.elapsed().as_secs_f64();
    }

    let after = engine.expert_counters();
    let ngram_after = ngram.snapshot();
    let prompts = prompts
        .iter()
        .map(|prompt| {
            let options = GenerationOptions {
                sampling: Sampling::GREEDY,
                seed: 0,
                max_tokens: 1,
                stop: Vec::new(),
                images: Arc::default(),
            };
            let start = Instant::now();
            let mut generation = Generation::start((&mut *engine, prompt, options)).unwrap();
            generation.next_token(engine).unwrap();
            (prompt.len(), start.elapsed().as_secs_f64())
        })
        .collect();
    Pass {
        tokens,
        seconds,
        counters: [before, after],
        ngram: [ngram_before, ngram_after],
        prompts,
    }
}

/// The mean of a latency histogram's growth, in microseconds.
fn mean_us(
    (before, after): (
        &gravel_core::ngram::LatencySnapshot,
        &gravel_core::ngram::LatencySnapshot,
    ),
) -> f64 {
    let count: u64 = after.counts.iter().sum::<u64>() - before.counts.iter().sum::<u64>();
    (after.sum_nanos - before.sum_nanos) as f64 / 1000.0 / count.max(1) as f64
}

/// What the cache of experts did over a pass, per token, as one tab-separated field.
fn cache_line(
    (pass, before, after): (&Pass, Option<CacheCounters>, Option<CacheCounters>),
) -> String {
    let (Some(before), Some(after)) = (before, after) else {
        return "all experts in RAM".to_owned();
    };
    let tokens = pass.tokens.max(1) as f64;
    let grew = |value: fn(&CacheCounters) -> u64| (value(&after) - value(&before)) as f64;
    let lookups = (grew(|counters| counters.hits) + grew(|counters| counters.misses)).max(1.0);
    format!(
        "SSD per token: {:.2} reads ({:.2} for the cache, {:.2} for copies), {:.2} prefetched, {:.2} prefetch hits, {:.2} dropped\tRAM answered {:.1}% of {:.1} lookups per token\tdrive {:.2} GB/s, {:.0} us per read",
        (grew(|counters| counters.reads) + grew(|counters| counters.direct_reads)) / tokens,
        grew(|counters| counters.reads) / tokens,
        grew(|counters| counters.direct_reads) / tokens,
        grew(|counters| counters.prefetched) / tokens,
        grew(|counters| counters.prefetch_hits) / tokens,
        grew(|counters| counters.prefetch_dropped) / tokens,
        100.0 * grew(|counters| counters.hits) / lookups,
        lookups / tokens,
        grew(|counters| counters.bytes) / 1e9 / pass.seconds,
        after
            .read_time
            .saturating_sub(before.read_time)
            .as_secs_f64()
            * 1e6
            / (grew(|counters| counters.reads) + grew(|counters| counters.direct_reads)).max(1.0),
    )
}

/// Prints a pass and returns its speed.
fn print((name, pass): (&str, &Pass)) -> f64 {
    let [before, after] = pass.counters;
    let windows = (after.card.windows - before.card.windows).max(1) as f64;
    let per_window =
        |value: fn(&ExpertSnapshot) -> u64| (value(&after) - value(&before)) as f64 / windows;
    let evaluations = (after.card.evaluations - before.card.evaluations).max(1) as f64;
    let speed = pass.tokens as f64 / pass.seconds;
    say!(
        "{name}\t{speed:.1} tok/s\t{} tokens\t{windows} windows\tCPU {:.2}%\t{:.2} distinct CPU experts per window\t{:.2} copies, {:.2} predicted, {:.2} used per window\tahead per window: {:.1} records, {:.2} wanted, {:.2} late, {:.2} without a slot",
        pass.tokens,
        100.0 * (after.host.evaluations - before.host.evaluations) as f64 / evaluations,
        per_window(|counters| counters.host.experts),
        per_window(|counters| counters.card.copies_landed),
        per_window(|counters| counters.card.copies_predicted),
        per_window(|counters| counters.card.copies_predicted_used),
        per_window(|counters| counters.card.ahead_records),
        per_window(|counters| counters.card.ahead_wanted),
        per_window(|counters| counters.card.ahead_late),
        per_window(|counters| counters.card.ahead_no_slot),
    );
    let [ngram_before, ngram_after] = &pass.ngram;
    let prompts: Vec<String> = pass
        .prompts
        .iter()
        .map(|(length, seconds)| {
            format!(
                "{length} in {:.0} ms ({:.0} tok/s)",
                seconds * 1000.0,
                *length as f64 / seconds
            )
        })
        .collect();
    say!(
        "  {name}\t{}\tCPU busy {:.2} ms per token\tn-gram: {:.1} reads per token, read {:.0} us, wait {:.0} us mean\tprompts: {}",
        cache_line((pass, before.ram, after.ram)),
        after
            .host
            .busy
            .saturating_sub(before.host.busy)
            .as_secs_f64()
            * 1000.0
            / pass.tokens.max(1) as f64,
        (ngram_after.reads - ngram_before.reads) as f64 / pass.tokens.max(1) as f64,
        mean_us((&ngram_before.read_latency, &ngram_after.read_latency)),
        mean_us((&ngram_before.wait_latency, &ngram_after.wait_latency)),
        prompts.join(", "),
    );
    speed
}

/// The prediction of a mode of `--modes`.
fn mode((name, arguments): (&str, &[String])) -> Option<ExpertPrediction> {
    let get = |name: &str| {
        let at = arguments.iter().position(|argument| argument == name)?;
        arguments.get(at + 1).map(String::as_str)
    };
    match name {
        "off" => None,
        "token-id" => Some(ExpertPrediction::TokenIds {
            least: f64::from(get("--percent").map_or(75, |text| text.parse::<u8>().unwrap()))
                / 100.0,
        }),
        "router" => Some(ExpertPrediction::Router(RouterAhead {
            best: get("--experts").map_or(12, |text| text.parse().unwrap()),
            margin: Duration::from_micros(
                get("--margin-us").map_or(0, |text| text.parse().unwrap()),
            ),
            spares: get("--spares").map_or(32, |text| text.parse().unwrap()),
            cold_prefetch: arguments
                .iter()
                .any(|argument| argument == "--cold-prefetch"),
        })),
        other => panic!("{other} is not off, token-id or router"),
    }
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let get = |name: &str| {
        let at = arguments.iter().position(|argument| argument == name)?;
        arguments.get(at + 1).map(String::as_str)
    };
    let pack = Pack::open(
        get("--pack")
            .unwrap_or("models/qwen4-35b-a3b.v2.gravel")
            .as_ref(),
    )
    .unwrap();
    let tokenizer = tokenizer(&pack);
    let mut engine = load((&arguments, &pack));
    let max_tokens = get("--tokens").map_or(400, |text| text.parse().unwrap());
    let modes: Vec<&str> = get("--modes").unwrap_or("off,router").split(',').collect();
    let rounds = get("--rounds").map_or(2, |text| text.parse().unwrap());
    // The guess from token ids learns from the first pass already, without copying.
    if modes.contains(&"token-id") {
        engine
            .set_prediction(mode(("token-id", &arguments)))
            .unwrap();
        engine.set_prediction(None).unwrap();
    }

    let lengths: Vec<usize> = get("--prompts").map_or_else(Vec::new, |text| {
        text.split(',')
            .map(|length| length.parse().unwrap())
            .collect()
    });
    let mut passes = 0;
    let mut next_prompts = || {
        passes += 1;
        prompts((&tokenizer, &lengths, passes))
    };
    let warm = next_prompts();
    print((
        "warm-up",
        &pass((&mut engine, &tokenizer, (max_tokens, &warm))),
    ));
    let mut speeds: Vec<Vec<f64>> = vec![Vec::new(); modes.len()];
    let mut prompt_speeds: Vec<Vec<Vec<f64>>> = vec![Vec::new(); modes.len()];
    let there_and_back: Vec<usize> = (0..modes.len()).chain((0..modes.len()).rev()).collect();
    for _ in 0..rounds {
        for index in &there_and_back {
            engine
                .set_prediction(mode((modes[*index], &arguments)))
                .unwrap();
            let prompts = next_prompts();
            let pass = pass((&mut engine, &tokenizer, (max_tokens, &prompts)));
            speeds[*index].push(print((modes[*index], &pass)));
            prompt_speeds[*index].push(
                pass.prompts
                    .iter()
                    .map(|(length, seconds)| *length as f64 / seconds)
                    .collect(),
            );
        }
    }

    for (name, speeds) in modes.iter().zip(&speeds) {
        let mean = speeds.iter().sum::<f64>() / speeds.len().max(1) as f64;
        let low = speeds.iter().copied().fold(f64::INFINITY, f64::min);
        let high = speeds.iter().copied().fold(0.0, f64::max);
        say!("TOTAL\t{name}\t{mean:.1} tok/s, passes from {low:.1} to {high:.1}");
    }

    for (name, passes) in modes.iter().zip(&prompt_speeds) {
        for (at, length) in lengths.iter().enumerate() {
            let speeds: Vec<f64> = passes.iter().map(|pass| pass[at]).collect();
            let mean = speeds.iter().sum::<f64>() / speeds.len().max(1) as f64;
            let low = speeds.iter().copied().fold(f64::INFINITY, f64::min);
            let high = speeds.iter().copied().fold(0.0, f64::max);
            say!(
                "PROMPT\t{name}\t{length} tokens\t{mean:.0} tok/s, passes from {low:.0} to {high:.0}"
            );
        }
    }
}

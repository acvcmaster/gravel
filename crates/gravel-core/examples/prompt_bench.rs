//! Times prompts of the whole model on one card, through decode windows and through the prompt path.
//!
//! ```text
//! cargo run --release -p gravel-core --example prompt_bench -- TEXT [--pack PATH] [--card N] [--peer N] [--peer-pass-tokens N] [--bf16]
//!     [--context N] [--lengths N,N,...] [--sizes SIZE,SIZE,...] [--decode N] [--times]
//! ```
//!
//! TEXT is a file to take the tokens from. A size is CHUNK:PASS:RING, with `:fp4` for the FP4 experts of
//! `--prompt-fp4` or `:jobs` for the 16-bit experts per chunk in 8-row jobs, as before the wide kernels, or `windows`
//! for no prompt path, and each gets a new engine, in the order given, so A-B-B-A is
//! possible. Every length is timed twice in a row. `windows` feeds at most 1,024 tokens, because it is slow.
//! `--decode` also times that many tokens after each prompt. `--peer-pass-tokens` sets
//! `PeerConfig::pass_tokens`, 0 to keep the peer out of passes. `--peer` adds a second card with the defaults of
//! `--gpu MAIN,PEER`. `--times` then runs the longest length once more with the passes timed by kind of work, which
//! is slower and not counted in the speeds.

#![allow(
    clippy::cast_precision_loss,
    clippy::unwrap_used,
    reason = "an example, which may stop on a bad argument"
)]

use gravel_core::decode::{
    Engine, EngineConfig, Generation, GenerationOptions, HostRequest, HostWeights, PromptSize,
    open_card,
};
use gravel_core::experts::peer::PeerConfig;
use gravel_kernels::dense::WeightFormat;
use gravel_kernels::head::Sampling;
use gravel_model::geometry::LAYERS;
use gravel_model::pack::{Pack, SectionKind};
use gravel_tokenizer::{Tokenizer, TokenizerAssets};
use std::io::Write;
use std::sync::Arc;
use std::time::Instant;

/// Writes one line to stdout.
macro_rules! say {
    ($($arg:tt)*) => {
        writeln!(std::io::stdout().lock(), $($arg)*).unwrap()
    };
}

/// The most tokens to feed through windows.
const WINDOW_LIMIT: usize = 1024;

/// The value after an option.
fn option<'a>((arguments, name): (&'a [String], &str)) -> Option<&'a str> {
    let at = arguments.iter().position(|argument| argument == name)?;
    arguments.get(at + 1).map(String::as_str)
}

/// Numbers with a separator.
fn numbers((text, separator): (&str, char)) -> Vec<usize> {
    text.split(separator)
        .map(|number| number.parse().unwrap())
        .collect()
}

/// Loads the tokenizer from the pack.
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

/// Seconds to feed a prompt, the first token after it, and the tokens per second of those that follow.
fn time((engine, prompt, decode): (&mut Engine, &[u32], usize)) -> (f64, u32, f64) {
    let options = GenerationOptions {
        sampling: Sampling::GREEDY,
        seed: 0,
        max_tokens: 1 + decode,
        stop: Vec::new(),
        images: std::sync::Arc::default(),
    };
    let start = Instant::now();
    let mut generation = Generation::start((engine, prompt, options)).unwrap();
    let seconds = start.elapsed().as_secs_f64();
    let first = generation.next_token(engine).unwrap().unwrap();
    let start = Instant::now();
    while generation.next_token(engine).unwrap().is_some() {}

    (
        seconds,
        first,
        decode as f64 / start.elapsed().as_secs_f64(),
    )
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let get = |name: &str| option((&arguments, name));
    let pack = Pack::open(
        get("--pack")
            .unwrap_or("models/qwen4-35b-a3b.gravel")
            .as_ref(),
    )
    .unwrap();
    let text = std::fs::read_to_string(&arguments[0]).unwrap();
    let tokens = tokenizer(&pack).encode_text(&text);
    let lengths = numbers((get("--lengths").unwrap_or("32,128,512,1024,4096"), ','));
    let sizes = get("--sizes").unwrap_or("windows,512:4096:288");
    let decode = get("--decode").map_or(0, |text| text.parse().unwrap());
    let context = open_card(get("--card").map_or(0, |card| card.parse().unwrap())).unwrap();
    let host = Arc::new(
        HostWeights::load(&HostRequest {
            pack: &pack,
            context: &context,
            keep_free: 1 << 30,
            threads: 6,
            layers: LAYERS,
            snapshots: 0,
        })
        .unwrap(),
    );
    say!(
        "{}, {} tokens of text",
        context.device().name().unwrap(),
        tokens.len()
    );
    let prompts = sizes
        .split(',')
        .map(|size| (prompt_size(size), size.ends_with(":jobs")));
    let peer = get("--peer").map(|card| open_card(card.parse().unwrap()).unwrap());
    let pass_tokens =
        get("--peer-pass-tokens").map_or(PeerConfig::PASS_TOKENS, |text| text.parse().unwrap());
    for (prompt, jobs) in prompts {
        let config = EngineConfig {
            format: if arguments.iter().any(|argument| argument == "--bf16") {
                WeightFormat::Bf16
            } else {
                WeightFormat::Int8Rows
            },
            prompt,
            peer: peer.as_ref().map(|card| PeerConfig {
                pass_tokens,
                ..PeerConfig::new(card.clone())
            }),
            ..EngineConfig::new(get("--context").map_or(32_768, |text| text.parse().unwrap()))
        };
        let mut engine = Engine::load((&context, &pack, &host, &config)).unwrap();
        if jobs {
            engine.prompt_experts_in_jobs(true).unwrap();
        }

        say!(
            "{}{}, {} expert slots",
            prompt.map_or("windows".to_owned(), |size| format!("{size:?}")),
            if jobs { ", experts in 8-row jobs" } else { "" },
            engine.plan().slots
        );
        for length in &lengths {
            if *length > tokens.len() || (prompt.is_none() && *length > WINDOW_LIMIT) {
                continue;
            }

            let runs = [(); 2].map(|()| time((&mut engine, &tokens[..*length], decode)));
            let rates = runs.map(|(seconds, _, _)| *length as f64 / seconds);
            say!(
                "  {length:>6} tokens: {:>8.1} and {:>8.1} ms, {:>7.0} and {:>7.0} tok/s, next token {} {}, then {:.1} and {:.1} tok/s",
                runs[0].0 * 1e3,
                runs[1].0 * 1e3,
                rates[0],
                rates[1],
                runs[0].1,
                runs[1].1,
                runs[0].2,
                runs[1].2
            );
        }

        let longest = lengths
            .iter()
            .copied()
            .filter(|length| *length <= tokens.len())
            .max();
        if let (true, Some(_), Some(length)) =
            (arguments.iter().any(|a| a == "--times"), prompt, longest)
        {
            print_times((&mut engine, &tokens[..length]));
        }
    }
}

/// Reads a size: CHUNK:PASS:RING, with `:fp4` or `:jobs` at the end, or `windows` for none.
fn prompt_size(size: &str) -> Option<PromptSize> {
    let fp4 = size.ends_with(":fp4");
    let bare = size.trim_end_matches(":fp4").trim_end_matches(":jobs");
    let parts = (size != "windows").then(|| numbers((bare, ':')))?;
    Some(PromptSize {
        chunk: parts[0],
        pass: parts[1],
        ring: parts[2],
        shortest: 1,
        fp4,
    })
}

/// Runs a prompt once with its passes timed by kind of work, and prints the times.
fn print_times((engine, prompt): (&mut Engine, &[u32])) {
    engine.time_prompts(true);
    time((engine, prompt, 0));
    let times = engine.prompt_times().unwrap();
    engine.time_prompts(false);
    let total = times.gdn + times.qsa + times.experts + times.other;
    say!(
        "  {:>6} tokens timed by kind over {} passes: experts {:.1} ms, GDN {:.1} ms, QSA {:.1} ms, other {:.1} ms, total {total:.1} ms",
        prompt.len(),
        times.passes,
        times.experts,
        times.gdn,
        times.qsa,
        times.other
    );
}

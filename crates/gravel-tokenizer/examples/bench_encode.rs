//! Measures encoding and decoding throughput on one thread.
//!
//! `bench_encode TIKTOKEN_MODEL TOKENIZER_CONFIG CORPUS...`, in a release build. Compare with
//! `tools/tokenizer-golden/bench_tiktoken.py`, which runs the official `tiktoken` on the same files.

#![allow(clippy::cast_precision_loss, reason = "sizes in a printed rate")]

use std::io::Write as _;
use std::time::Instant;

use gravel_tokenizer::{StreamDecoder, Tokenizer, TokenizerAssets};

/// Repetitions per corpus; the best one counts.
const REPEATS: usize = 7;

/// Runs a closure several times, and returns the shortest time in seconds.
fn best_seconds(mut run: impl FnMut()) -> f64 {
    (0..REPEATS)
        .map(|_| {
            let start = Instant::now();
            run();
            start.elapsed().as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, config, corpora @ ..] = args.as_slice() else {
        return Err("usage: bench_encode TIKTOKEN_MODEL TOKENIZER_CONFIG CORPUS...".into());
    };
    let tiktoken_model = std::fs::read(model)?;
    let tokenizer_config = std::fs::read(config)?;
    let start = Instant::now();
    let tokenizer = Tokenizer::load(TokenizerAssets {
        tiktoken_model: &tiktoken_model,
        tokenizer_config: &tokenizer_config,
    })?;
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "load {:.1} ms", start.elapsed().as_secs_f64() * 1e3)?;
    for path in corpora {
        let text = std::fs::read_to_string(path)?;
        let tokens = tokenizer.encode_text(&text);
        let megabytes = text.len() as f64 / 1e6;
        let encode = best_seconds(|| {
            std::hint::black_box(tokenizer.encode_text(std::hint::black_box(&text)));
        });
        let decode = best_seconds(|| {
            let mut decoder = StreamDecoder::new();
            for &id in &tokens {
                if decoder.push_token((&tokenizer, id)).is_err() {
                    return;
                }
            }
        });
        writeln!(
            stdout,
            "{path}: {megabytes:.2} MB, {} tokens, encode {:.1} MB/s, stream decode {:.1} M tok/s",
            tokens.len(),
            megabytes / encode,
            tokens.len() as f64 / decode / 1e6,
        )?;
    }

    Ok(())
}

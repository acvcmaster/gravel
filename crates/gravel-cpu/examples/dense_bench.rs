//! Times the dense layers of the CPU mode on the engine's CPUs: one token and a chunk of tokens, BF16 and int8, for the
//! shapes of the model, and prints the bandwidth or the multiply-adds per second.
//!
//! ```text
//! cargo run --release -p gravel-cpu --example dense_bench -- [--repeat 20] [--tokens 1,512]
//! ```

#![allow(
    clippy::cast_precision_loss,
    clippy::unwrap_used,
    reason = "an example, which may stop on a bad argument"
)]

use std::io::Write;
use std::time::Instant;

use gravel_cpu::{CpuChoice, DenseFormat, DenseMatrix, PoolConfig, Product, WorkerPool};

/// Writes one line to stdout.
macro_rules! say {
    ($($arg:tt)*) => {
        writeln!(std::io::stdout().lock(), $($arg)*).unwrap()
    };
}

/// The value after an option.
fn option<'a>((arguments, name): (&'a [String], &str)) -> Option<&'a str> {
    let at = arguments.iter().position(|argument| argument == name)?;
    arguments.get(at + 1).map(String::as_str)
}

/// Some BF16 values that are not zero.
fn weights(count: usize) -> Vec<u16> {
    (0..count)
        .map(|index| 0x3c00 + u16::try_from(index % 251).unwrap())
        .collect()
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let repeat: usize = option((&arguments, "--repeat")).map_or(20, |count| count.parse().unwrap());
    let token_counts: Vec<usize> = option((&arguments, "--tokens"))
        .unwrap_or("1,512")
        .split(',')
        .map(|count| count.parse().unwrap())
        .collect();
    let cpus = CpuChoice::default().resolve().unwrap();
    let mut pool = WorkerPool::new(&PoolConfig {
        threads: cpus.pool.len(),
        cpus: cpus.pool.clone(),
        pin_caller: true,
        spin: std::time::Duration::from_millis(20),
    })
    .unwrap();
    say!("{} threads on CPUs {:?}", pool.threads(), cpus.pool);
    // The output head, GDN's input projection, an output projection and a hyper-connection's down projection.
    for (name, rows, cols) in [
        ("head", 248_320, 2048),
        ("gdn qkv", 8192, 2048),
        ("out", 2048, 4096),
        ("hyper down", 256, 8192),
    ] {
        for format in [DenseFormat::Bf16, DenseFormat::Int8Rows] {
            let matrix = DenseMatrix::new((weights(rows * cols), rows, cols, format)).unwrap();
            for tokens in &token_counts {
                if *tokens > 1 && rows > 100_000 {
                    continue;
                }

                let input = vec![0.5f32; tokens * cols];
                let mut output = vec![0.0f32; tokens * rows];
                let mut times = Vec::with_capacity(repeat);
                for _ in 0..repeat {
                    let start = Instant::now();
                    matrix
                        .product((
                            &mut pool,
                            Product {
                                input: &input,
                                output: &mut output,
                            },
                        ))
                        .unwrap();
                    times.push(start.elapsed().as_secs_f64());
                }

                times.sort_by(f64::total_cmp);
                let median = times[times.len() / 2];
                let bytes = matrix.bytes() as f64;
                let macs = (rows * cols * tokens) as f64;
                say!(
                    "{name} [{rows}, {cols}] {format:?}, {tokens} tokens: median {:.3} ms ({:.3} to {:.3}), {:.1} GB/s of \
                     weights, {:.1} GMAC/s",
                    median * 1000.0,
                    times[0] * 1000.0,
                    times[times.len() - 1] * 1000.0,
                    bytes / median / 1e9,
                    macs / median / 1e9
                );
            }
        }
    }
}

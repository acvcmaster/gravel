//! The CPU mode on the real weights: a prompt that reuses a live sequence or a snapshot, and a prompt cut into other chunks,
//! give the bits of a cold run; and a small share of the experts in RAM (`--expert-ram`) gives the bits of all of them.
//!
//! `GRAVEL_TEST_PACK=qwen4-35b-a3b.v2.gravel cargo test --release -p gravel-core --test cpu_mode -- --ignored --test-threads 1`
//!
//! It holds the experts and the int8 dense weights, about 22 GB, and needs the performance cores (`gravel_cpu::topology`).

#![allow(
    clippy::unwrap_used,
    missing_docs,
    clippy::missing_docs_in_private_items,
    reason = "integration test"
)]

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gravel_core::backend::{CardOptions, RequestSettings, Runner};
use gravel_core::cpu::CpuRunner;
use gravel_core::decode::{EngineConfig, GenerationOptions, PromptSize};
use gravel_core::experts::cache::PLACE_RAM;
use gravel_core::ram::ExpertRam;
use gravel_core::vision::PromptImages;
use gravel_kernels::dense::WeightFormat;
use gravel_kernels::head::Sampling;
use gravel_metrics::Registry;
use gravel_model::pack::Pack;

/// The directory of the packs.
fn models() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

/// The first tokens of the code text of the KLD baseline.
fn tokens(count: usize) -> Vec<u32> {
    let file =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/kld-baseline/tokens.json");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    json["code"]
        .as_array()
        .unwrap()
        .iter()
        .take(count)
        .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
        .collect()
}

/// The CPU mode with int8 dense weights, chunks of `chunk` tokens and two snapshots.
fn runner(chunk: usize) -> CpuRunner {
    runner_with((chunk, ExpertRam::Auto))
}

/// [`runner`] with a share of the experts in RAM.
fn runner_with((chunk, expert_ram): (usize, ExpertRam)) -> CpuRunner {
    let name =
        std::env::var("GRAVEL_TEST_PACK").unwrap_or_else(|_| "qwen4-35b-a3b.gravel".to_owned());
    let path = models().join(name);
    let options = CardOptions {
        pack: path.clone(),
        card: None,
        peer: None,
        engine: EngineConfig {
            format: WeightFormat::Int8Rows,
            snapshots: 2,
            prompt: Some(PromptSize {
                chunk,
                pass: 4096,
                ring: 288,
                shortest: 320,
                fp4: false,
            }),
            ..EngineConfig::new(4096)
        },
        keep_free: 1 << 30,
        expert_ram,
        readers: 6,
        requests: RequestSettings::default(),
    };
    CpuRunner::load((&options, &Pack::open(&path).unwrap())).unwrap()
}

/// Runs a prompt to its first token. Returns how many of its tokens were reused, the token and the bits of its logits.
fn first((runner, prompt): (&mut CpuRunner, &[u32])) -> (usize, u32, Vec<u32>) {
    let options = GenerationOptions {
        sampling: Sampling::GREEDY,
        seed: 0,
        max_tokens: 1,
        stop: Vec::new(),
        images: Arc::new(PromptImages::default()),
    };
    let reused = runner.begin((0, prompt, options)).unwrap();
    let token = loop {
        if let Some(token) = runner.step(&[0]).remove(0).unwrap().token {
            break token;
        }
    };
    let bits = runner
        .last_logits()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    runner.end(0);
    (reused, token, bits)
}

#[test]
#[ignore = "needs the pack, 22 GB of RAM and the performance cores"]
fn reuse_and_other_chunks_give_the_bits_of_a_cold_run() {
    let all = tokens(450);
    let (short, long) = (&all[..300], &all[..]);
    let mut small = runner(64);
    let cold_short = first((&mut small, short));
    assert_eq!(cold_short.0, 0);
    // The long prompt goes on from every committed token of the short one.
    let live_long = first((&mut small, long));
    assert_eq!(live_long.0, 300);
    // The short one again starts from the snapshot before its last token.
    let again = first((&mut small, short));
    assert_eq!(again.0, 299);
    assert!(again.2 == cold_short.2, "the snapshot gave other logits");
    drop(small);

    let mut large = runner(512);
    let cold_long = first((&mut large, long));
    assert_eq!(cold_long.0, 0);
    assert!(
        cold_long.2 == live_long.2,
        "a cold run in larger chunks gave other logits"
    );
    // The short prompt begins the long one, but the live state and the snapshot before the long one's last token are
    // both longer than it: it runs cold.
    let cold_short_large = first((&mut large, short));
    assert_eq!(cold_short_large.0, 0);
    assert!(
        cold_short_large.2 == cold_short.2,
        "chunks of 512 against chunks of 64"
    );
    writeln!(
        std::io::stdout().lock(),
        "tokens {} and {}, both equal in every way",
        cold_short.1,
        cold_long.1
    )
    .unwrap();
}

/// Runs a prompt and answers it greedily with `tokens` tokens. Returns the tokens and the bits of the logits of the last.
fn answer((runner, prompt, tokens): (&mut CpuRunner, &[u32], usize)) -> (Vec<u32>, Vec<u32>) {
    let options = GenerationOptions {
        sampling: Sampling::GREEDY,
        seed: 0,
        max_tokens: tokens,
        stop: Vec::new(),
        images: Arc::new(PromptImages::default()),
    };
    runner.begin((0, prompt, options)).unwrap();
    let mut answer = Vec::new();
    while answer.len() < tokens {
        if let Some(token) = runner.step(&[0]).remove(0).unwrap().token {
            answer.push(token);
        }
    }

    let bits = runner
        .last_logits()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    runner.end(0);
    (answer, bits)
}

#[test]
#[ignore = "needs the pack on an SSD, 22 GB of RAM and the performance cores; loads the model twice"]
fn a_small_share_of_experts_in_ram_gives_the_same_bits_as_all_of_them() {
    let prompt = tokens(300);
    let mut all = runner_with((64, ExpertRam::All));
    let expected = answer((&mut all, &prompt, 24));
    drop(all);

    // 1 GiB holds 605 of the 10,240 experts: almost every layer of every chunk and token reads some from the SSD.
    let mut cached = runner_with((64, ExpertRam::Bytes(1 << 30)));
    let metrics = Registry::new();
    cached.publish_plan(&metrics);
    let got = answer((&mut cached, &prompt, 24));
    cached.publish(&metrics);
    let reads = metrics.experts.ssd_reads.get();
    println!(
        "{} experts in RAM, {reads} read from the SSD; tokens {:?}",
        metrics.experts.ram_experts.get(),
        got.0
    );
    let places = (1usize << 30) / PLACE_RAM;
    assert_eq!(
        metrics.experts.ram_experts.get(),
        i64::try_from(places).unwrap()
    );
    assert!(reads > 1000, "{reads} experts read from the SSD");
    assert_eq!(got.0, expected.0, "the answers");
    assert!(got.1 == expected.1, "the logits of the last token");
}

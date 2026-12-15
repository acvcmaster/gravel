//! Prompt passes with the routed experts in wide tiles, against the same passes with the experts per chunk in
//! 8-row jobs (the path before the wide kernels), and against decode windows.
//!
//! `GRAVEL_TEST_PACK=qwen4-35b-a3b.v2.gravel cargo test --release -p gravel-core --test prompt_wide -- --ignored
//! --nocapture`
//!
//! The wide kernels do the operations of the 8-row ones in the same order, and every other kernel of a pass computes
//! a row from that row alone or from the layer's state, so the bits are expected to be the same: the tests check
//! equality and print the largest difference of the last logits.

#![allow(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::expect_used,
    missing_docs,
    clippy::missing_docs_in_private_items,
    reason = "integration test"
)]

mod decode_support;

use decode_support::{models, pack_path};
use gravel_core::decode::{
    Engine, EngineConfig, HostRequest, HostWeights, PromptRequest, PromptSize, open_card,
};
use gravel_kernels::head::Sampling;
use gravel_model::geometry::LAYERS;
use gravel_model::pack::Pack;
use gravel_sys::cuda::Context;
use std::path::Path;
use std::sync::Arc;

/// The texts of the KLD baseline one after the other: 5,888 tokens.
fn tokens() -> Vec<u32> {
    let file =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/kld-baseline/tokens.json");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    [
        "code",
        "prose",
        "chat",
        "technical",
        "mathematics",
        "portuguese",
        "story",
        "table",
    ]
    .iter()
    .flat_map(|name| json[name].as_array().unwrap().clone())
    .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
    .collect()
}

/// A prompt size, with FP4 experts or without.
fn size((chunk, pass, fp4): (usize, usize, bool)) -> PromptSize {
    PromptSize {
        chunk,
        pass,
        ring: 288,
        shortest: 1,
        fp4,
    }
}

/// The logits after the prompt, as `f32`, and the token they choose.
fn last_logits((engine, tokens): (&mut Engine, &[u32])) -> (Vec<f32>, Option<u32>) {
    engine.begin_sequence().unwrap();
    let pass = engine.prompt_size().unwrap().pass;
    let count = tokens.chunks(pass).count();
    let mut chosen = None;
    for (index, part) in tokens.chunks(pass).enumerate() {
        let request = PromptRequest {
            tokens: part,
            choose: (index + 1 == count).then_some((Sampling::GREEDY, 0.0)),
        };
        chosen = engine.prompt(&request).unwrap();
    }

    let logits = engine
        .logits(0)
        .unwrap()
        .iter()
        .map(|half| f32::from_bits(u32::from(*half) << 16))
        .collect();
    (logits, chosen)
}

/// Host weights of the first `layers` layers.
fn host((context, pack, layers): (&Context, &Pack, usize)) -> Arc<HostWeights> {
    Arc::new(
        HostWeights::load(&HostRequest {
            pack,
            context,
            keep_free: 2 << 30,
            threads: 4,
            layers,
            snapshots: 0,
        })
        .unwrap(),
    )
}

#[test]
#[ignore = "needs a GPU, the pack and about 20 GB of RAM; run in release mode"]
fn wide_passes_give_the_logits_of_8_row_jobs() {
    let context = open_card(0).unwrap();
    let pack = Pack::open(&pack_path()).unwrap();
    let host = host((&context, &pack, LAYERS));
    let all = tokens();
    // One pass of 2,048 and a short one; then groups of 2,048, 2,048 and 1,792 rows within one pass of 8,192.
    for ((chunk, pass, fp4), count) in [
        ((512, 2048, false), 2300),
        ((1024, 8192, false), all.len()),
        ((512, 2048, true), 2300),
    ] {
        let tokens = &all[..count];
        let config = EngineConfig {
            prompt: Some(size((chunk, pass, fp4))),
            ..EngineConfig::new(8192)
        };
        let mut engine = Engine::load((&context, &pack, &host, &config)).unwrap();
        let (wide, wide_token) = last_logits((&mut engine, tokens));
        let (again, _) = last_logits((&mut engine, tokens));
        engine.prompt_experts_in_jobs(true).unwrap();
        let (jobs, jobs_token) = last_logits((&mut engine, tokens));
        let differing = wide
            .iter()
            .zip(&jobs)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let largest = wide
            .iter()
            .zip(&jobs)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        println!(
            "{count} tokens, chunks of {chunk}, passes of {pass}, FP4 {fp4}: wide chooses {wide_token:?}, jobs {jobs_token:?}; \
             {differing} of {} logits differ, the largest by {largest}",
            wide.len()
        );
        assert!(wide.iter().all(|value| value.is_finite()));
        assert!(wide == again, "chunks of {chunk}: not repeatable");
        assert_eq!(differing, 0, "chunks of {chunk}");
    }
}

/// Layers of the test against decode windows.
const FEW_LAYERS: usize = 4;
/// Slots for every expert of those layers.
const ALL_SLOTS: usize = FEW_LAYERS * 256 + 64;
/// Slots that leave most experts to the ring.
const FEW_SLOTS: usize = 100;

/// The streams after the last layer from decode windows of 8, `[tokens, 8192]`.
fn windows((engine, tokens): (&mut Engine, &[u32])) -> Vec<u16> {
    tokens
        .chunks(8)
        .flat_map(|window| {
            let mut streams = engine.traced_window((window, None)).unwrap();
            engine.commit(window.len()).unwrap();
            streams.pop().unwrap()
        })
        .collect()
}

/// The same from passes.
fn passes((engine, tokens): (&mut Engine, &[u32])) -> Vec<u16> {
    let pass = engine.prompt_size().unwrap().pass;
    tokens
        .chunks(pass)
        .flat_map(|tokens| {
            let request = PromptRequest {
                tokens,
                choose: None,
            };
            assert_eq!(engine.prompt(&request).unwrap(), None);
            engine.prompt_streams(tokens.len()).unwrap()
        })
        .collect()
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn wide_passes_in_chunks_of_8_give_the_bits_of_decode_windows() {
    let context = open_card(0).unwrap();
    let pack = Pack::open(&pack_path()).unwrap();
    assert!(models().is_dir());
    let host = host((&context, &pack, FEW_LAYERS));
    let tokens = &tokens()[..200];
    let engine = |(slots, prompt): (usize, Option<PromptSize>)| {
        let config = EngineConfig {
            slots: Some(slots),
            layers: FEW_LAYERS,
            prompt,
            ..EngineConfig::new(4096)
        };
        Engine::load((&context, &pack, &host, &config)).unwrap()
    };
    let want = {
        let mut engine = engine((ALL_SLOTS, None));
        engine.begin_sequence().unwrap();
        windows((&mut engine, tokens))
    };
    for (slots, pass) in [(ALL_SLOTS, 64), (FEW_SLOTS, 8), (FEW_SLOTS, 200)] {
        let mut engine = engine((slots, Some(size((8, pass, false)))));
        for round in 0..2 {
            engine.begin_sequence().unwrap();
            let got = passes((&mut engine, tokens));
            let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            println!("{slots} slots, passes of {pass}, round {round}: {differing} values differ");
            assert!(
                got == want,
                "{slots} slots, passes of {pass}, round {round}"
            );
        }

        assert_eq!(engine.expert_counters().host.evaluations, 0, "a miss");
    }
}

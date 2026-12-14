//! A whole prompt through the whole model on the 5070, with the FP4 experts of `--prompt-fp4` off and on.
//!
//! `GRAVEL_TEST_PACK=qwen4-35b-a3b.v2.gravel cargo test --release -p gravel-core --test prompt_fp4 -- --ignored
//! --nocapture`
//!
//! The rounding of FP4 changes the logits, so there is no bound on how far they move: none is set yet. What is checked
//! is that FP4 really runs, that it gives finite logits, and that it gives the same bits again. The distance between
//! the two is printed.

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

use decode_support::pack_path;
use gravel_core::decode::{
    Engine, EngineConfig, HostRequest, HostWeights, PromptRequest, PromptSize, open_card,
};
use gravel_kernels::head::Sampling;
use gravel_model::geometry::LAYERS;
use gravel_model::pack::Pack;
use std::path::Path;
use std::sync::Arc;

/// Tokens of the prompt: more than one pass, and the last one partly filled.
const TOKENS: usize = 2300;

/// The first tokens of the code text of the KLD baseline.
fn tokens() -> Vec<u32> {
    let file =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/kld-baseline/tokens.json");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    json["code"]
        .as_array()
        .unwrap()
        .iter()
        .take(TOKENS)
        .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
        .collect()
}

/// The prompt path with passes of 2,048 in chunks of 512.
fn size(fp4: bool) -> PromptSize {
    PromptSize {
        chunk: 512,
        pass: 2048,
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

/// `KL(p || q)` in nats, with softmax in `f64`.
fn divergence((p, q): (&[f32], &[f32])) -> f64 {
    let log_softmax = |logits: &[f32]| -> Vec<f64> {
        let largest = logits
            .iter()
            .fold(f64::NEG_INFINITY, |most, v| most.max(f64::from(*v)));
        let total: f64 = logits.iter().map(|v| (f64::from(*v) - largest).exp()).sum();
        logits
            .iter()
            .map(|v| f64::from(*v) - largest - total.ln())
            .collect()
    };
    let (p, q) = (log_softmax(p), log_softmax(q));
    p.iter().zip(&q).map(|(a, b)| a.exp() * (a - b)).sum()
}

#[test]
#[ignore = "needs a GPU, the pack and about 20 GB of RAM; run in release mode"]
fn fp4_prompts_run_give_finite_logits_and_repeat_bit_for_bit() {
    let context = open_card(0).unwrap();
    let pack = Pack::open(&pack_path()).unwrap();
    let host = Arc::new(
        HostWeights::load(&HostRequest {
            pack: &pack,
            context: &context,
            keep_free: 2 << 30,
            threads: 4,
            layers: LAYERS,
            snapshots: 0,
        })
        .unwrap(),
    );
    let tokens = tokens();
    let run = |fp4: bool| {
        let config = EngineConfig {
            prompt: Some(size(fp4)),
            ..EngineConfig::new(4096)
        };
        let mut engine = Engine::load((&context, &pack, &host, &config)).unwrap();
        let first = last_logits((&mut engine, &tokens));
        let again = last_logits((&mut engine, &tokens));
        assert!(first.0 == again.0, "FP4 {fp4}: not repeatable");
        assert!(first.0.iter().all(|value| value.is_finite()), "FP4 {fp4}");
        first
    };
    let (off, off_token) = run(false);
    let (on, on_token) = run(true);
    let differing = off
        .iter()
        .zip(&on)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!(
        "{TOKENS} tokens: FP4 off chooses {off_token:?}, on {on_token:?}; {differing} of {} logits differ; \
         KL(off || on) {:.5}",
        off.len(),
        divergence((&off, &on))
    );
    assert!(differing > 0, "the FP4 experts did not run");
}

//! The tokens and the state of whole answers without drafting, as hashes, to compare commits.
//!
//! `cargo test --release -p gravel-core --test answer_bits -- --ignored --test-threads 1 --nocapture`
//!
//! Unlike `one_card_bits`, it runs all 40 layers, the prompt path, the head and the selection, in captured graphs. The placement is
//! frozen, so the CPU always runs the same experts.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::print_stdout,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    missing_docs,
    clippy::missing_docs_in_private_items,
    reason = "integration test"
)]

mod decode_support;

use decode_support::{models, tokenizer};
use gravel_core::decode::{
    Engine, EngineConfig, Generation, GenerationOptions, HostRequest, HostWeights, PromptSize,
    open_card,
};
use gravel_core::experts::predict::{ExpertPrediction, RouterAhead};
use gravel_kernels::dense::WeightFormat;
use gravel_kernels::head::Sampling;
use gravel_model::geometry::LAYERS;
use gravel_model::pack::Pack;
use std::sync::Arc;
use std::time::Duration;

/// FNV-1a, 4 bytes at a time.
fn hash<I: IntoIterator<Item = u32>>(words: I) -> u64 {
    words.into_iter().fold(0xcbf2_9ce4_8422_2325, |hash, word| {
        (hash ^ u64::from(word)).wrapping_mul(0x0100_0000_01b3)
    })
}

#[test]
#[ignore = "needs the 5070, 19 GB of RAM and the pack; prints hashes to compare with another commit"]
fn prints_the_hash_of_every_answer() {
    let context = open_card(0).unwrap();
    // `GRAVEL_TEST_PACK` names another pack in `models/`, as in the other tests on the real weights.
    let name =
        std::env::var("GRAVEL_TEST_PACK").unwrap_or_else(|_| "qwen4-35b-a3b.gravel".to_owned());
    let pack = Pack::open(&models().join(name)).unwrap();
    let host = Arc::new(
        HostWeights::load(&HostRequest {
            pack: &pack,
            context: &context,
            keep_free: 1 << 30,
            threads: 6,
            layers: LAYERS,
            snapshots: 2,
        })
        .unwrap(),
    );
    let config = EngineConfig {
        format: WeightFormat::Int8Rows,
        prompt: Some(PromptSize {
            chunk: 512,
            pass: 4096,
            ring: 288,
            shortest: 320,
            fp4: false,
        }),
        slots: Some(3000),
        copies_per_window: 0,
        snapshots: 2,
        // With `GRAVEL_TEST_ROUTER_AHEAD` set, the router ahead runs in every window. Nothing may be copied with a frozen
        // placement, so the hashes must stay those without it.
        prediction: std::env::var_os("GRAVEL_TEST_ROUTER_AHEAD").map(|_| {
            ExpertPrediction::Router(RouterAhead {
                best: 16,
                margin: Duration::ZERO,
                spares: 32,
            })
        }),
        ..EngineConfig::new(4096)
    };
    let mut engine = Engine::load((&context, &pack, &host, &config)).unwrap();
    let text = include_str!("../../../docs/spec/text-decoder.md");
    let tokens = tokenizer().encode_text(text);
    let sampled = Sampling {
        temperature: 1.0,
        top_k: 20,
        top_p: 0.95,
    };
    // Short prompts go through windows, and the last one through a pass. The second starts from what the first left.
    for (length, sampling) in [
        (100, Sampling::GREEDY),
        (130, sampled),
        (1500, Sampling::GREEDY),
        (1500, sampled),
    ] {
        let options = GenerationOptions {
            sampling,
            seed: 3,
            max_tokens: 150,
            stop: Vec::new(),
            images: Arc::default(),
        };
        let prompt = &tokens[..length];
        let mut generation = Generation::start((&mut engine, prompt, options)).unwrap();
        let mut answer = Vec::new();
        while let Some(token) = generation.next_token(&mut engine).unwrap() {
            answer.push(token);
        }

        let bytes = engine.committed_state().unwrap();
        let (words, rest) = bytes.as_chunks::<4>();
        assert_eq!(rest.len(), 0);
        println!(
            "{length} tokens, T={}: answer {:016x}, state {:016x}, reused {}",
            sampling.temperature,
            hash(answer),
            hash(words.iter().map(|word| u32::from_le_bytes(*word))),
            generation.reused()
        );
    }
}

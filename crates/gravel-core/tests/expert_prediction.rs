//! Prediction of experts on the whole engine.
//!
//! `GRAVEL_TEST_PACK=qwen4-35b-a3b.v2.gravel cargo test --release -p gravel-core --test expert_prediction -- --ignored --test-threads 1 --nocapture`
//!
//! With a frozen placement nothing may be copied, so the answer must keep its bits, with the guess from token ids and with
//! the router ahead, whose kernel then runs in every window and whose records the swap thread reads. With swaps, predicted
//! copies must happen and be used; the bits may then differ, because an expert on the CPU gives other bits than on the
//! card. That a predicted expert is only used once it landed is checked against the store in `experts.rs`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::print_stdout,
    missing_docs,
    clippy::missing_docs_in_private_items,
    reason = "integration test"
)]

mod decode_support;

use decode_support::pack_path;
use gravel_core::decode::{
    Engine, EngineConfig, Generation, GenerationOptions, HostRequest, HostWeights, open_card,
};
use gravel_core::experts::counters::CardCounters;
use gravel_core::experts::predict::{ExpertPrediction, RouterAhead};
use gravel_kernels::head::Sampling;
use gravel_model::geometry::LAYERS;
use gravel_model::pack::{Pack, SectionKind};
use gravel_sys::cuda::Context;
use gravel_tokenizer::{Tokenizer, TokenizerAssets, ids};
use std::sync::Arc;
use std::time::Duration;

/// Slots of the card: a third of the experts, so that many run on the CPU.
const SLOTS: usize = 3400;
/// Tokens generated.
const TOKENS: usize = 96;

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

/// Generates greedily from a prompt that changes its topic halfway, with or without prediction, and returns the tokens
/// and the main card's counters.
fn answer(
    (context, pack, host, config): (&Context, &Pack, &Arc<HostWeights>, &EngineConfig),
) -> (Vec<u32>, CardCounters) {
    let mut engine = Engine::load((context, pack, host, config)).unwrap();
    let tokenizer = tokenizer(pack);
    let mut tokens = Vec::new();
    for text in [
        "The river had been rising for three days before anyone in the village thought to move the grain.",
        "fn main() { let values: Vec<u64> = (0..10).map(|x| x * x).collect(); println!(\"{values:?}\"); }",
    ] {
        let prompt = tokenizer.encode_text(text);
        let options = GenerationOptions {
            sampling: Sampling::GREEDY,
            seed: 0,
            max_tokens: TOKENS / 2,
            stop: ids::STOP_TOKENS.to_vec(),
            images: Arc::default(),
        };
        let mut generation = Generation::start((&mut engine, &prompt, options)).unwrap();
        while let Some(token) = generation.next_token(&mut engine).unwrap() {
            tokens.push(token);
        }
    }

    (tokens, engine.expert_counters().card)
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn prediction_changes_nothing_with_a_frozen_placement_and_copies_otherwise() {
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
    let config = |(copies_per_window, prediction)| EngineConfig {
        slots: Some(SLOTS + 2 * copies_per_window),
        copies_per_window,
        prediction,
        ..EngineConfig::new(4096)
    };
    let (off, counters) = answer((&context, &pack, &host, &config((0, None))));
    assert_eq!(counters.copies_predicted, 0);
    let tokens = Some(ExpertPrediction::TokenIds { least: 0.3 });
    let router = Some(ExpertPrediction::Router(RouterAhead {
        best: 16,
        margin: Duration::ZERO,
        spares: 32,
        cold_prefetch: false,
    }));
    for prediction in [tokens, router] {
        let (on, counters) = answer((&context, &pack, &host, &config((0, prediction))));
        println!("frozen, {prediction:?}: {counters:?}");
        assert_eq!(counters.copies_started, 0);
        assert_eq!(
            off, on,
            "prediction changed the answer of a frozen placement"
        );
        assert_eq!(off.len(), TOKENS);
        if prediction == router {
            // Windows of the prompt path write no records, so a few windows may have none.
            assert!(
                counters.ahead_records >= counters.windows * (LAYERS as u64 - 1) * 9 / 10,
                "the swap thread missed records of the router ahead"
            );
        }
    }

    for prediction in [tokens, router] {
        let (_, counters) = answer((&context, &pack, &host, &config((32, prediction))));
        println!("with swaps, {prediction:?}: {counters:?}");
        assert!(counters.copies_predicted > 0, "nothing was predicted");
        assert!(counters.copies_predicted_used > 0, "no prediction was used");
        assert!(counters.copies_predicted <= counters.copies_started);
    }
}

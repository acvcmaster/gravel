//! The n-gram table in RAM against the one on the SSD: the same rows, and the same bits of the whole model.
//!
//! `cargo test --release -p gravel-core --test ngram_place -- --ignored --test-threads 1 --nocapture`
//!
//! Each test holds the whole table, 20.5 GB, and the second one the experts as well, 40 GB in all. They check
//! `MemAvailable` first and fail if it is too little.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::print_stdout,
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
use gravel_core::ngram::{NgramConfig, NgramContext, NgramStore, NgramWindow, TablePlace};
use gravel_core::ram::{RamPlan, RamRequest};
use gravel_kernels::dense::WeightFormat;
use gravel_kernels::head::Sampling;
use gravel_model::geometry::VOCAB;
use gravel_model::pack::Pack;
use std::sync::Arc;
use std::time::Instant;

/// RAM that stays free beside everything here.
const KEEP_FREE: u64 = 2 << 30;

fn config(table: TablePlace) -> NgramConfig {
    NgramConfig {
        table,
        ..NgramConfig::DEFAULT
    }
}

#[test]
#[ignore = "needs the pack and 21 GB of RAM"]
fn every_row_is_the_same_from_either_place() {
    let pack = Pack::open(&models().join("qwen4-35b-a3b.gravel")).unwrap();
    let start = Instant::now();
    let mut ram = NgramStore::open((&pack, config(TablePlace::Ram))).unwrap();
    println!("loaded in {:?}", start.elapsed());
    let mut ssd = NgramStore::open((&pack, config(TablePlace::Ssd))).unwrap();
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut token = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        u32::try_from(state % VOCAB as u64).unwrap()
    };
    let mut compared = 0;
    for _ in 0..64 {
        let before = [token(), token()];
        let tokens: Vec<u32> = (0..1024).map(|_| token()).collect();
        let window = NgramWindow {
            context: NgramContext::after(&before),
            tokens: &tokens,
        };
        let [from_ram, from_ssd] = [&mut ram, &mut ssd].map(|store| {
            let mut rows = vec![0u8; tokens.len() * 2048];
            store.collect_bytes((window, &mut rows)).unwrap();
            rows
        });
        assert!(from_ram == from_ssd);
        // A table that was never filled would be all zeros.
        assert!(from_ram.iter().filter(|byte| **byte != 0).count() > from_ram.len() / 2);
        compared += tokens.len() * 16;
    }

    println!("{compared} rows are the same");
}

/// What a run leaves behind.
#[derive(PartialEq)]
struct Outcome {
    tokens: Vec<u32>,
    state: Vec<u8>,
    logits: Vec<u16>,
}

#[test]
#[ignore = "needs a GPU, the pack and 41 GB of RAM"]
fn the_whole_model_gives_the_same_bits_from_either_place() {
    RamPlan::new(&RamRequest {
        experts: gravel_core::ram::ExpertRam::Auto,
        layers: 40,
        snapshots: 0,
        ngram: config(TablePlace::Ram),
        drafter: 0,
        images: 0,
        keep_free: KEEP_FREE,
    })
    .check()
    .unwrap();
    let pack = Pack::open(&models().join("qwen4-35b-a3b.gravel")).unwrap();
    let context = open_card(0).unwrap();
    println!("{}", context.device().name().unwrap());
    let host = Arc::new(
        HostWeights::load(&HostRequest {
            pack: &pack,
            context: &context,
            keep_free: KEEP_FREE,
            threads: 6,
            layers: 40,
            snapshots: 0,
        })
        .unwrap(),
    );
    // A long prompt, which takes the prompt path and then windows, and answers made of single tokens.
    let text = include_str!("../../../docs/spec/text-decoder.md");
    let prompt = tokenizer().encode_text(text)[..1500].to_vec();
    let [ssd, ram] = [TablePlace::Ssd, TablePlace::Ram].map(|place| {
        let config = EngineConfig {
            format: WeightFormat::Int8Rows,
            // The same experts on the card in both runs, and they stay there. Where an expert runs changes bits, and without
            // a number the second engine may find another amount of free memory than the first.
            slots: Some(3000),
            copies_per_window: 0,
            ngram: config(place),
            prompt: Some(PromptSize {
                chunk: 512,
                pass: 1024,
                ring: 288,
                shortest: 320,
                fp4: false,
            }),
            ..EngineConfig::new(4096)
        };
        let mut engine = Engine::load((&context, &pack, &host, &config)).unwrap();
        let options = GenerationOptions {
            max_tokens: 64,
            sampling: Sampling::GREEDY,
            seed: 1,
            stop: Vec::new(),
            images: Arc::default(),
        };
        let mut generation = Generation::start((&mut engine, &prompt, options)).unwrap();
        let mut tokens = Vec::new();
        while let Some(token) = generation.next_token(&mut engine).unwrap() {
            tokens.push(token);
        }

        let reads = engine.ngram_counters().snapshot().reads;
        println!(
            "{place}: {reads} reads, {} tokens, {} slots, {} experts run by the CPU",
            tokens.len(),
            engine.plan().slots,
            engine.expert_counters().host.evaluations
        );
        assert_eq!(reads == 0, place == TablePlace::Ram);
        Outcome {
            tokens,
            state: engine.committed_state().unwrap(),
            logits: engine.logits(0).unwrap(),
        }
    });
    assert_eq!(ssd.tokens.len(), 64);
    assert_eq!(ssd.tokens, ram.tokens);
    assert!(ssd.logits == ram.logits, "the last logits differ");
    assert!(ssd.state == ram.state, "the committed states differ");
}

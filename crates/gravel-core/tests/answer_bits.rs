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
use gravel_core::experts::cache::{CacheCounters, PLACE_RAM};
use gravel_core::experts::predict::{ExpertPrediction, RouterAhead};
use gravel_core::experts::store::ExpertShare;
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

/// The hashes of four answers, with a share of the experts in RAM, and what the cache of experts did if there is one.
fn answers(share: ExpertShare) -> (Vec<String>, Option<CacheCounters>) {
    let context = open_card(0).unwrap();
    // `GRAVEL_TEST_PACK` names another pack in `models/`, as in the other tests on the real weights.
    let name =
        std::env::var("GRAVEL_TEST_PACK").unwrap_or_else(|_| "qwen4-35b-a3b.gravel".to_owned());
    let pack = Pack::open(&models().join(name)).unwrap();
    let host = Arc::new(
        HostWeights::load_with((
            &HostRequest {
                pack: &pack,
                context: &context,
                keep_free: 1 << 30,
                threads: 6,
                layers: LAYERS,
                snapshots: 2,
            },
            share,
        ))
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
        // With `GRAVEL_TEST_TOKEN_IDS` set, the guess from token ids runs instead; it copies nothing either, but with a share of
        // the experts in RAM it prefetches from the SSD.
        prediction: match (
            std::env::var_os("GRAVEL_TEST_ROUTER_AHEAD"),
            std::env::var_os("GRAVEL_TEST_TOKEN_IDS"),
        ) {
            (Some(_), _) => Some(ExpertPrediction::Router(RouterAhead {
                best: 16,
                margin: Duration::ZERO,
                spares: 32,
                cold_prefetch: std::env::var_os("GRAVEL_TEST_COLD_PREFETCH").is_some(),
            })),
            (None, Some(_)) => Some(ExpertPrediction::TokenIds { least: 0.75 }),
            (None, None) => None,
        },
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
    let mut lines = Vec::new();
    let start = std::time::Instant::now();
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
        let line = format!(
            "{length} tokens, T={}: answer {:016x}, state {:016x}, reused {}",
            sampling.temperature,
            hash(answer),
            hash(words.iter().map(|word| u32::from_le_bytes(*word))),
            generation.reused()
        );
        println!("{line}");
        lines.push(line);
    }

    // One labelled time, not a measurement: it includes the prompts and the first reads of a cold cache.
    println!(
        "{share:?}: four answers in {:.1} s",
        start.elapsed().as_secs_f64()
    );
    (lines, engine.expert_counters().ram)
}

#[test]
#[ignore = "needs the 5070, 19 GB of RAM and the pack; prints hashes to compare with another commit"]
fn prints_the_hash_of_every_answer() {
    let (_, cache) = answers(ExpertShare::All);
    assert!(cache.is_none(), "all experts are pinned");
}

#[test]
#[ignore = "needs the 5070, 19 GB of RAM and the pack on an SSD; runs the model twice"]
fn a_small_share_of_experts_in_ram_gives_the_same_bits_as_all_of_them() {
    // 4 GiB of experts, as `--expert-ram 4` would keep, or the GiB of `GRAVEL_TEST_EXPERT_GIB`. Only where the bytes come from
    // changes: the placement on the card is frozen, so the CPU runs the same experts with the same arithmetic.
    let gib: usize =
        std::env::var("GRAVEL_TEST_EXPERT_GIB").map_or(4, |text| text.parse().unwrap());
    let places = (gib << 30) / PLACE_RAM;
    let (all, _) = answers(ExpertShare::All);
    let (cached, counters) = answers(ExpertShare::Cached(places));
    let counters = counters.unwrap();
    println!("{places} experts in RAM: {counters:?}");
    assert!(
        counters.reads + counters.direct_reads > 0,
        "some experts came from the SSD"
    );
    assert_eq!(all, cached);
}

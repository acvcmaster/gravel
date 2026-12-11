//! The bits that one card gives, as a hash, to compare commits.
//!
//! `cargo test --release -p gravel-core --test one_card_bits -- --ignored --test-threads 1 --nocapture`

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

use decode_support::{models, tokenizer};
use gravel_core::decode::{Engine, EngineConfig, HostRequest, HostWeights, open_card};
use gravel_model::pack::Pack;
use std::sync::Arc;

const LAYERS: usize = 4;

/// FNV-1a over the BF16 bits.
fn hash(values: &[u16]) -> u64 {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
}

#[test]
#[ignore = "needs a GPU and the pack; prints hashes to compare with another commit"]
fn prints_the_hash_of_every_layer() {
    let context = open_card(0).unwrap();
    let pack = Pack::open(&models().join("qwen4-35b-a3b.gravel")).unwrap();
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
    let text = include_str!("../../../docs/spec/text-decoder.md");
    let tokens = tokenizer().encode_text(text)[..160].to_vec();
    // Everything on the card, and then a frozen placement that leaves most experts to the CPU.
    for slots in [LAYERS * 256, 300] {
        let config = EngineConfig {
            slots: Some(slots),
            copies_per_window: 0,
            layers: LAYERS,
            ..EngineConfig::new(4096)
        };
        let mut engine = Engine::load((&context, &pack, &host, &config)).unwrap();
        engine.begin_sequence().unwrap();
        let mut streams = Vec::new();
        for (index, window) in tokens.chunks(40).enumerate() {
            // Windows of 2, 4, 6 and 8 rows, and shorter ones at the end of each part.
            for rows in window.chunks(index * 2 + 2) {
                let layers = engine.traced_window((rows, None)).unwrap();
                streams.extend(layers.into_iter().flatten());
                engine.commit(rows.len()).unwrap();
            }
        }

        println!("{slots} slots: {:016x}", hash(&streams));
    }
}

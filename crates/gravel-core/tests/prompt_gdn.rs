//! The GDN recurrence of prompt passes, which writes the state at the end of each chunk, against the decode
//! windows, whose commit replays the rows, on the real model.
//!
//! `GRAVEL_TEST_PACK=qwen4-35b-a3b.v2.gravel cargo test --release -p gravel-core --test prompt_gdn -- --ignored
//! --test-threads 1 --nocapture`
//!
//! The kernel-level comparison of the two paths, with chunks of every size, is `gravel-kernels/tests/gdn_prompt.rs`.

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

use decode_support::{distance, pack_path};
use gravel_core::decode::{
    Engine, EngineConfig, HostRequest, HostWeights, PromptRequest, PromptSize, open_card,
};
use gravel_kernels::head::Sampling;
use gravel_model::pack::Pack;
use gravel_sys::cuda::Context;
use std::path::Path;
use std::sync::Arc;

/// Layers of the short model: GDN layers and a QSA layer.
const SHORT: usize = 4;
/// Slots for every expert of the short model, so that no window needs the CPU.
const ALL: usize = SHORT * 256 + 64;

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

/// The card, the pack and the weights in RAM of the first `layers` layers.
fn setup(layers: usize) -> (Context, Pack, Arc<HostWeights>) {
    let context = open_card(0).unwrap();
    let pack = Pack::open(&pack_path()).unwrap();
    let host = HostWeights::load(&HostRequest {
        pack: &pack,
        context: &context,
        keep_free: 2 << 30,
        threads: 4,
        layers,
        snapshots: 0,
    })
    .unwrap();
    (context, pack, Arc::new(host))
}

/// A prompt path with chunks and passes of these sizes.
fn size((chunk, pass): (usize, usize)) -> PromptSize {
    PromptSize {
        chunk,
        pass,
        ring: 288,
        shortest: 1,
        fp4: false,
    }
}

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

/// The logits after a prompt, as BF16 bits, and the token they choose.
fn last_logits((engine, tokens): (&mut Engine, &[u32])) -> (Vec<u16>, Option<u32>) {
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

    (engine.logits(0).unwrap(), chosen)
}

/// The 64-bit FNV-1a hash of some BF16 values, to compare runs of different builds.
fn hash(values: &[u16]) -> u64 {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
}

/// Passes in chunks of 8 run the GDN layers without a commit, and decode windows of 8 with one. Both have to leave
/// the same state, so every row after them is the same, also in the passes after the first.
#[test]
#[ignore = "needs a GPU and the pack; run in release mode"]
fn chunks_of_8_without_a_commit_give_the_bits_of_decode_windows() {
    let (context, pack, host) = setup(SHORT);
    let engine = |prompt: Option<PromptSize>| {
        let config = EngineConfig {
            slots: Some(ALL),
            layers: SHORT,
            prompt,
            ..EngineConfig::new(4096)
        };
        Engine::load((&context, &pack, &host, &config)).unwrap()
    };
    let tokens = tokens(200);
    let want = {
        let mut engine = engine(None);
        engine.begin_sequence().unwrap();
        let want = windows((&mut engine, &tokens));
        assert_eq!(engine.expert_counters().host.evaluations, 0);
        want
    };
    for pass in [8, 64, 200] {
        let mut engine = engine(Some(size((8, pass))));
        engine.begin_sequence().unwrap();
        let got = passes((&mut engine, &tokens));
        let (error, differing) = distance((&got, &want));
        println!("passes of {pass}: {error:.2e}, {differing:.5} differ");
        assert!(got == want, "passes of {pass}");
        assert_eq!(engine.expert_counters().host.evaluations, 0, "a miss");
    }
}

/// A prompt of several passes of the whole model, in chunks of 512 with a partial one at the end, gives the same bits
/// again. The hash of its logits is printed, so that builds with and without the commit's replay can be compared.
#[test]
#[ignore = "needs a GPU, the pack and about 20 GB of RAM; run in release mode"]
fn a_long_prompt_repeats_and_prints_the_hash_of_its_logits() {
    const TOKENS: usize = 2300;
    let (context, pack, host) = setup(gravel_model::geometry::LAYERS);
    let config = EngineConfig {
        prompt: Some(size((512, 2048))),
        ..EngineConfig::new(4096)
    };
    let mut engine = Engine::load((&context, &pack, &host, &config)).unwrap();
    let tokens = tokens(TOKENS);
    let (logits, chosen) = last_logits((&mut engine, &tokens));
    let again = last_logits((&mut engine, &tokens));
    assert!((logits.clone(), chosen) == again, "not repeatable");
    println!(
        "{TOKENS} tokens in chunks of 512: chooses {chosen:?}, logits hash {:016x}",
        hash(&logits)
    );
}

//! Prompt passes in which the second card runs its own experts, against one card on the same tokens.
//!
//! `GRAVEL_TEST_PACK=qwen4-35b-a3b.v2.gravel cargo test --release -p gravel-core --test peer_prompt -- --ignored
//! --test-threads 1 --nocapture`
//!
//! An expert's output has the same bits on either card, and with `ReplyForm::Outputs` the main card adds the peer's
//! outputs in their places, so a pass has the bits of one card that runs every expert itself. That is what one card's
//! pass does, since its ring brings in every expert that it lacks. With `ReplyForm::Sums` only a tolerance holds. See
//! "Prompts" in `docs/spec/peer-mode.md`.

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
    Engine, EngineConfig, Generation, GenerationOptions, HostRequest, HostWeights, PromptRequest,
    PromptSize, open_card,
};
use gravel_core::experts::counters::PeerCounters;
use gravel_core::experts::peer::PeerConfig;
use gravel_kernels::head::Sampling;
use gravel_kernels::moe::peer::ReplyForm;
use gravel_model::geometry::LAYERS;
use gravel_model::pack::Pack;
use gravel_sys::cuda::Context;
use std::path::Path;
use std::sync::Arc;

/// Tokens of the long prompt: more than one pass, and the last one partly filled.
const TOKENS: usize = 2300;
/// Layers of the prefix reuse test, as in `decode_reuse`.
const REUSE_LAYERS: usize = 5;
/// Snapshots of the prefix reuse test.
const SNAPSHOTS: usize = 8;
/// Tokens generated after each prompt of the prefix reuse test.
const NEW: usize = 12;

/// The first tokens of a text of the KLD baseline.
fn text((name, count): (&str, usize)) -> Vec<u32> {
    let file =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/kld-baseline/tokens.json");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    json[name]
        .as_array()
        .unwrap()
        .iter()
        .take(count)
        .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
        .collect()
}

struct Setup {
    pack: Pack,
    cards: [Context; 2],
    host: Arc<HostWeights>,
}

fn setup((layers, snapshots): (usize, usize)) -> Setup {
    let cards = [open_card(0).unwrap(), open_card(1).unwrap()];
    let pack = Pack::open(&pack_path()).unwrap();
    let host = HostWeights::load(&HostRequest {
        pack: &pack,
        context: &cards[0],
        keep_free: 2 << 30,
        threads: 4,
        layers,
        snapshots,
    })
    .unwrap();
    Setup {
        pack,
        cards,
        host: Arc::new(host),
    }
}

impl Setup {
    fn load(&self, (card, config): (usize, &EngineConfig)) -> Engine {
        Engine::load((&self.cards[card], &self.pack, &self.host, config)).unwrap()
    }

    /// A peer that takes part in every pass, longer ones too.
    fn peer(&self, (card, shares, form): (usize, Option<&str>, ReplyForm)) -> PeerConfig {
        PeerConfig {
            shares: shares.map(|shares| shares.parse().unwrap()),
            form,
            pass_tokens: usize::MAX,
            ..PeerConfig::new(self.cards[card].clone())
        }
    }
}

/// Passes of 2,048 in chunks of 512, as the server cuts them but for the pass.
fn size(fp4: bool) -> PromptSize {
    PromptSize {
        chunk: 512,
        pass: 2048,
        ring: 288,
        shortest: 1,
        fp4,
    }
}

/// The whole model with a frozen placement.
fn config((prompt, peer): (PromptSize, Option<PeerConfig>)) -> EngineConfig {
    EngineConfig {
        prompt: Some(prompt),
        peer,
        copies_per_window: 0,
        ..EngineConfig::new(4096)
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

/// Checks that the peer took part in every pass, in time.
fn took_part((counters, passes, layers): (PeerCounters, u64, usize)) {
    println!("  peer: {counters:?}");
    assert!(!counters.is_lost);
    assert_eq!(counters.passes, passes);
    assert!(counters.pass_exchanges >= passes * layers as u64);
    assert_eq!(counters.pass_misses, 0);
}

#[test]
#[ignore = "needs both GPUs, the pack and about 20 GB of RAM; run in release mode"]
fn two_cards_give_the_prompts_of_one_card() {
    let setup = setup((LAYERS, 0));
    let tokens = text(("code", TOKENS));
    let passes = TOKENS.div_ceil(size(false).pass) as u64;
    // Each card as the main one; 30% and 10% of the experts in RAM, so that the ring still runs too.
    for (order, shares) in [([0, 1], "25,45"), ([1, 0], "40,50")] {
        let (want, want_token) = last_logits((
            &mut setup.load((order[0], &config((size(false), None)))),
            &tokens,
        ));
        let peer = setup.peer((order[1], Some(shares), ReplyForm::Outputs));
        let mut engine = setup.load((order[0], &config((size(false), Some(peer)))));
        let (got, token) = last_logits((&mut engine, &tokens));
        println!("{order:?} {shares} outputs: token {token:?}, one card {want_token:?}");
        took_part((engine.expert_counters().peer.unwrap(), passes, LAYERS));
        assert!(got == want, "{order:?}: outputs differ from one card");
        assert_eq!(token, want_token);

        // The same engine with the peer out of the passes runs them as before.
        drop(engine);
        let peer = PeerConfig {
            pass_tokens: 0,
            ..setup.peer((order[1], Some(shares), ReplyForm::Outputs))
        };
        let mut engine = setup.load((order[0], &config((size(false), Some(peer)))));
        assert!(
            last_logits((&mut engine, &tokens)).0 == want,
            "{order:?}: the ring"
        );
        assert_eq!(engine.expert_counters().peer.unwrap().passes, 0);
        drop(engine);

        // As the engine runs by default: sums, and the main card filled first.
        let peer = setup.peer((order[1], None, ReplyForm::Sums));
        let mut engine = setup.load((order[0], &config((size(false), Some(peer)))));
        let (got, token) = last_logits((&mut engine, &tokens));
        let differing = got
            .iter()
            .zip(&want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let kl = divergence((&want, &got));
        println!(
            "{order:?} sums: token {token:?}, {differing} of {} logits differ, KL(one card || two) {kl:.2e}",
            got.len()
        );
        took_part((engine.expert_counters().peer.unwrap(), passes, LAYERS));
        assert_eq!(token, want_token);
        assert!(kl < 1e-3, "{kl}");
    }
}

#[test]
#[ignore = "needs both GPUs, the pack and about 20 GB of RAM; run in release mode"]
fn the_peer_runs_fp4_passes_as_the_main_card_does() {
    let setup = setup((LAYERS, 0));
    let tokens = text(("code", TOKENS));
    let (want, want_token) =
        last_logits((&mut setup.load((0, &config((size(true), None)))), &tokens));
    let peer = setup.peer((1, Some("25,45"), ReplyForm::Outputs));
    let mut engine = setup.load((0, &config((size(true), Some(peer)))));
    let (got, token) = last_logits((&mut engine, &tokens));
    println!("FP4 outputs: token {token:?}, one card {want_token:?}");
    took_part((
        engine.expert_counters().peer.unwrap(),
        TOKENS.div_ceil(size(true).pass) as u64,
        LAYERS,
    ));
    assert!(got == want, "FP4 outputs differ from one card");
    assert_eq!(token, want_token);
}

#[test]
#[ignore = "needs both GPUs, the pack and about 20 GB of RAM; run in release mode"]
fn by_default_only_short_passes_use_the_peer() {
    let setup = setup((LAYERS, 0));
    let tokens = text(("code", TOKENS));
    let peer = PeerConfig::new(setup.cards[1].clone());
    let mut engine = setup.load((0, &config((size(false), Some(peer)))));
    last_logits((&mut engine, &tokens));
    // Of 2,048 and 252 tokens: only the second is within the limit.
    let counters = engine.expert_counters().peer.unwrap();
    took_part((counters, 1, LAYERS));
    assert_eq!(counters.pass_exchanges, LAYERS as u64);
}

/// Everything of a generation that has to be equal.
#[derive(Debug, PartialEq)]
struct Trace {
    /// Reused tokens.
    reused: usize,
    /// The generated tokens.
    tokens: Vec<u32>,
    /// The logits of each.
    logits: Vec<Vec<u16>>,
    /// The committed state after the prompt and after the last token.
    states: [Vec<u8>; 2],
}

/// Generates [`NEW`] tokens after a prompt, with whatever can be reused.
fn run((engine, prompt): (&mut Engine, &[u32])) -> Trace {
    let options = GenerationOptions {
        sampling: Sampling {
            temperature: 0.9,
            top_k: 50,
            top_p: 0.95,
        },
        seed: 7,
        max_tokens: NEW,
        stop: Vec::new(),
        images: Arc::default(),
    };
    let mut generation = Generation::start((engine, prompt, options)).unwrap();
    let state = engine.committed_state().unwrap();
    let (mut tokens, mut logits) = (Vec::new(), Vec::new());
    while let Some(token) = generation.next_token(engine).unwrap() {
        tokens.push(token);
        logits.push(engine.logits(0).unwrap());
    }

    assert_eq!(tokens.len(), NEW);
    Trace {
        reused: generation.reused(),
        tokens,
        logits,
        states: [state, engine.committed_state().unwrap()],
    }
}

/// The same, from the first token.
fn cold((engine, prompt): (&mut Engine, &[u32])) -> Trace {
    engine.begin_sequence().unwrap();
    let trace = run((engine, prompt));
    assert_eq!(trace.reused, 0);
    trace
}

#[test]
#[ignore = "needs both GPUs and the pack"]
fn prefix_reuse_after_two_card_prompts_gives_the_bits_of_one_card() {
    let setup = setup((REUSE_LAYERS, SNAPSHOTS));
    let size = PromptSize {
        chunk: 32,
        pass: 128,
        ring: 256,
        shortest: 40,
        fp4: false,
    };
    let config = |peer: Option<PeerConfig>| EngineConfig {
        layers: REUSE_LAYERS,
        prompt: Some(size),
        snapshots: SNAPSHOTS,
        copies_per_window: 0,
        slots: peer.is_none().then_some(REUSE_LAYERS * 256 + 64),
        peer,
        ..EngineConfig::new(4096)
    };
    let first = text(("code", 600));
    let diverging = |at: usize| [&first[..at], &text(("prose", 200))[1..]].concat();
    let cases = [
        ("equal", first.clone(), 592),
        ("in the middle", diverging(300), 256),
        ("shorter", first[..200].to_vec(), 128),
    ];
    // Nothing in RAM, so that windows need no CPU either: two cards then have the bits of one in windows too. The
    // snapshots are planned for one engine at a time.
    let peer = setup.peer((1, Some("40,60"), ReplyForm::Outputs));
    let mut two = setup.load((0, &config(Some(peer))));
    let mut warm = Vec::new();
    for (name, prompt, reused) in &cases {
        let passes = two.expert_counters().peer.unwrap().passes;
        cold((&mut two, &first));
        assert!(
            two.expert_counters().peer.unwrap().passes > passes,
            "{name}: no pass"
        );
        let trace = run((&mut two, prompt));
        println!("{name}: {} tokens reused", trace.reused);
        assert_eq!(trace.reused, *reused, "{name}");
        let again = cold((&mut two, prompt));
        assert!(
            again == Trace { reused: 0, ..trace },
            "{name}: against cold"
        );
        warm.push(again);
    }

    let counters = two.expert_counters().peer.unwrap();
    took_part((counters, counters.passes, REUSE_LAYERS));
    drop(two);
    let mut one = setup.load((0, &config(None)));
    for ((name, prompt, _), two) in cases.iter().zip(&warm) {
        assert!(cold((&mut one, prompt)) == *two, "{name}: against one card");
    }
}

//! The first three layers of the real model, through the whole engine, against the reference.
//!
//! `cargo test --release -p gravel-core --test decode_prefix -- --ignored --test-threads 1 --nocapture`
//!
//! Three layers hold GDN, the n-gram block and experts, of which some are missing on the card. They take
//! under 4 GB of a card and of RAM, so this can share the machine, unlike the whole model. The
//! reference's streams are the ones the tests of `gravel-kernels` keep in cargo's temporary directory
//! (`dense_support`). Run `parity_hyper` once to make them.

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

use gravel_core::decode::{
    Choose, DecodeError, Engine, EngineConfig, HostRequest, HostWeights, WindowRequest, open_card,
};
use gravel_kernels::fixture::bf16_bits_to_f32;
use gravel_kernels::head::Sampling;
use gravel_model::pack::Pack;
use gravel_sys::cuda::{Context, device_count, init};
use gravel_tokenizer::{Tokenizer, TokenizerAssets};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

const LAYERS: usize = 3;
const TOKENS: usize = 16;
const WIDTH: usize = 8192;
/// The text of `dense_support`.
const TEXT: &str = "The river had been rising for three days before anyone in the village thought to \
move the grain. By the time the old miller walked up";

fn models() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

fn tokens() -> Vec<u32> {
    let root = models().join("Qwen4-35B-A3B-NVFP4");
    let read = |name: &str| std::fs::read(root.join(name)).unwrap();
    let tokenizer = Tokenizer::load(TokenizerAssets {
        tiktoken_model: &read("tiktoken.model"),
        tokenizer_config: &read("tokenizer_config.json"),
    })
    .unwrap();
    tokenizer.encode_text(TEXT)[..TOKENS].to_vec()
}

/// The reference's streams, BF16 bits `[TOKENS][41][8192]`.
fn reference() -> Vec<u16> {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("reference_streams.bf16");
    let bytes = std::fs::read(&path).expect("run parity_hyper first, it writes the streams");
    assert_eq!(bytes.len(), TOKENS * 41 * WIDTH * 2);
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes(*pair))
        .collect()
}

struct Setup {
    pack: Pack,
    contexts: Vec<Context>,
    host: Arc<HostWeights>,
}

fn setup() -> Setup {
    init().unwrap();
    let pack = Pack::open(&models().join("qwen4-35b-a3b.gravel")).unwrap();
    let contexts: Vec<Context> = (0..device_count().unwrap())
        .map(|ordinal| open_card(ordinal).unwrap())
        .collect();
    let host = HostWeights::load(&HostRequest {
        pack: &pack,
        context: &contexts[0],
        keep_free: 2 << 30,
        threads: 4,
        layers: LAYERS,
    })
    .unwrap();
    Setup {
        pack,
        contexts,
        host: Arc::new(host),
    }
}

/// Few enough slots that the card misses experts.
fn config() -> EngineConfig {
    EngineConfig {
        slots: Some(400),
        layers: LAYERS,
        ..EngineConfig::new(1024)
    }
}

/// Runs the tokens in traced windows of a size. Returns `[TOKENS][layer][8192]` bits, flattened.
fn traced((engine, tokens, size): (&mut Engine, &[u32], usize)) -> Vec<u16> {
    engine.begin_sequence().unwrap();
    let mut rows = Vec::new();
    for window in tokens.chunks(size) {
        let streams = engine.traced_window(window).unwrap();
        assert_eq!(streams.len(), LAYERS + 1);
        for row in 0..window.len() {
            for layer in &streams {
                rows.extend_from_slice(&layer[row * WIDTH..][..WIDTH]);
            }
        }

        engine.commit(window.len()).unwrap();
    }

    rows
}

/// `|a - b| / |b|` over all values, and the share of values that differ.
fn distance((left, right): (&[u16], &[u16])) -> (f64, f64) {
    let value = |bits: &u16| f64::from(bf16_bits_to_f32(*bits));
    let (mut error, mut size, mut differing) = (0.0, 0.0, 0);
    for (a, b) in left.iter().zip(right) {
        error += (value(a) - value(b)).powi(2);
        size += value(b).powi(2);
        differing += usize::from(a != b);
    }

    ((error / size).sqrt(), differing as f64 / left.len() as f64)
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn streams_follow_the_reference_after_each_layer() {
    let setup = setup();
    let tokens = tokens();
    let reference = reference();
    for context in &setup.contexts {
        let name = context.device().name().unwrap();
        let mut engine = Engine::load((context, &setup.pack, &setup.host, &config())).unwrap();
        println!("{name}\n{}", engine.plan());
        let rows = traced((&mut engine, &tokens, 8));
        for layer in 0..=LAYERS {
            let pick = |source: &[u16], layers: usize| -> Vec<u16> {
                (0..TOKENS)
                    .flat_map(|token| &source[(token * layers + layer) * WIDTH..][..WIDTH])
                    .copied()
                    .collect()
            };
            let (error, differing) = distance((&pick(&rows, LAYERS + 1), &pick(&reference, 41)));
            println!(
                "{name}: after {layer} layers: relative error {error:.2e}, {differing:.3} differ"
            );
            // The embedding is copied, and later layers differ by rounding: one BF16 step is 4e-3 to 8e-3
            // of a value. Leaving out the commit of the n-gram block, the smallest mistake tried,
            // gives 3.6e-2 after two layers.
            let allowed = if layer == 0 { 0.0 } else { 1e-2 };
            assert!(
                error <= allowed,
                "{name}: layer {layer} differs by {error:.2e}"
            );
        }

        println!("{name}: {:?}", engine.expert_counters());
        assert!(engine.expert_counters().host.evaluations > 0, "no misses");
    }
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn window_sizes_agree_and_rejected_rows_leave_no_trace() {
    let setup = setup();
    let tokens = tokens();
    for context in &setup.contexts {
        let name = context.device().name().unwrap();
        // Every expert of the three layers is resident, so the tier cannot change bits.
        let config = EngineConfig {
            slots: Some(3 * 256 + 64),
            ..config()
        };
        let mut engine = Engine::load((context, &setup.pack, &setup.host, &config)).unwrap();
        let whole = traced((&mut engine, &tokens, 8));
        for size in [1, 3, 5] {
            let (error, differing) = distance((&traced((&mut engine, &tokens, size)), &whole));
            println!("{name}: windows of {size} against 8: {error:.2e}, {differing:.5} differ");
            assert!(differing == 0.0, "windows of {size} give other bits");
        }

        // Wrong tokens after every accepted prefix.
        engine.begin_sequence().unwrap();
        let mut rows = Vec::new();
        let mut at = 0;
        for accepted in [1usize, 0, 3, 2, 4, 0, 5, 1] {
            let accepted = accepted.min(TOKENS - at);
            let mut window = tokens[at..at + accepted].to_vec();
            window.resize(8, 1234);
            let streams = engine.traced_window(&window).unwrap();
            for row in 0..accepted {
                for layer in &streams {
                    rows.extend_from_slice(&layer[row * WIDTH..][..WIDTH]);
                }
            }

            engine.commit(accepted).unwrap();
            at += accepted;
        }

        assert_eq!(at, TOKENS);
        let (error, differing) = distance((&rows, &whole));
        println!("{name}: with rejected rows: {error:.2e}, {differing:.5} differ");
        assert!(differing == 0.0, "rejected rows leave a trace");
        assert_eq!(engine.expert_counters().host.evaluations, 0);
    }
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn graphs_give_the_tokens_of_single_launches_and_misuse_is_refused() {
    let setup = setup();
    let tokens = tokens();
    for context in &setup.contexts {
        let name = context.device().name().unwrap();
        let config = EngineConfig {
            slots: Some(3 * 256 + 64),
            ..config()
        };
        let mut engine = Engine::load((context, &setup.pack, &setup.host, &config)).unwrap();
        let run = |engine: &mut Engine| {
            engine.begin_sequence().unwrap();
            let mut logits = Vec::new();
            for window in tokens.chunks(8) {
                let request = WindowRequest {
                    tokens: window,
                    choose: Choose::All,
                    sampling: Sampling::GREEDY,
                    uniforms: &[],
                };
                let output = engine.window(&request).unwrap();
                assert_eq!(output.tokens.len(), 8);
                println!("{name}: {:?}", output.timing);
                logits.extend((0..8).flat_map(|row| engine.logits(row).unwrap()));
                assert!(matches!(
                    engine.window(&request),
                    Err(DecodeError::Misuse(_))
                ));
                assert!(engine.commit(9).is_err());
                engine.commit(8).unwrap();
            }

            logits
        };
        let captured = run(&mut engine);
        engine.discard_graphs();
        assert!(captured == run(&mut engine), "the graph gives other logits");
        let window = |tokens| WindowRequest {
            tokens,
            choose: Choose::None,
            sampling: Sampling::GREEDY,
            uniforms: &[],
        };
        assert!(matches!(
            engine.window(&window(&[248_320])),
            Err(DecodeError::Token(248_320))
        ));
        assert!(matches!(
            engine.window(&window(&[1; 9])),
            Err(DecodeError::WindowSize { rows: 9, .. })
        ));
    }
}

/// A drive that does not answer in time ends the window with an error, and only the sequence is lost.
#[test]
#[ignore = "needs a GPU and the pack"]
fn a_late_drive_gives_an_error_and_the_next_sequence_works() {
    const ROUNDS: u32 = 20;
    let setup = setup();
    for context in &setup.contexts {
        let mut config = config();
        config.ngram.timeout = Duration::ZERO;
        let mut engine = Engine::load((context, &setup.pack, &setup.host, &config)).unwrap();
        let mut late = 0;
        for round in 0..ROUNDS {
            // Other tokens each round, so that their rows are not cached yet.
            let tokens: Vec<u32> = (0..8).map(|row| 1000 + 97 * (round * 8 + row)).collect();
            let request = WindowRequest {
                tokens: &tokens,
                choose: Choose::Last,
                sampling: Sampling::GREEDY,
                uniforms: &[],
            };
            engine.begin_sequence().unwrap();
            // The reads start before the swaps and the launch, so a fast drive can be in time even so.
            let Err(error) = engine.window(&request) else {
                continue;
            };
            late += 1;
            assert!(matches!(error, DecodeError::Ngram(_)), "{error:?}");
            assert!(matches!(
                engine.window(&request),
                Err(DecodeError::Misuse(_))
            ));
            assert!(engine.commit(1).is_err());
            // The late reads still land. With no time to wait, the engine has to have taken in all of them
            // before the next window, and one look does not always take in every finished read.
            for _ in 0..50 {
                std::thread::sleep(Duration::from_millis(2));
                engine.prefetch(&[]).unwrap();
            }

            engine.begin_sequence().unwrap();
            assert_eq!(engine.window(&request).unwrap().tokens.len(), 1);
            engine.commit(8).unwrap();
            assert_eq!(engine.position(), 8);
        }

        let name = context.device().name().unwrap();
        println!("{name}: {late} of {ROUNDS} windows were late, each refused and then run");
        assert!(late > 0, "{name}: no window was late");
    }
}

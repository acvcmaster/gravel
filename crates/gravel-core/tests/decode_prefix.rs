//! The first four layers of the real model, through the whole engine, against the reference.
//!
//! `cargo test --release -p gravel-core --test decode_prefix -- --ignored --test-threads 1 --nocapture`
//!
//! Four layers hold GDN, the n-gram block, QSA and experts, of which some are missing on the card. They take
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

mod decode_support;

use decode_support::{Reference, TOKENS, WIDTH, distance, models, tokens};
use gravel_core::decode::{
    Choose, DecodeError, Engine, EngineConfig, Generation, GenerationOptions, HostRequest,
    HostWeights, WindowRequest, open_card,
};
use gravel_kernels::head::Sampling;
use gravel_model::pack::Pack;
use gravel_sys::cuda::{Context, device_count, init};
use std::sync::Arc;
use std::time::Duration;

const LAYERS: usize = 4;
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
        snapshots: 0,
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
        let streams = engine.traced_window((window, None)).unwrap();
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

#[test]
#[ignore = "needs a GPU and the pack"]
fn streams_follow_the_reference_after_each_layer() {
    let setup = setup();
    let tokens = tokens();
    let reference = Reference::open();
    for context in &setup.contexts {
        let name = context.device().name().unwrap();
        let mut engine = Engine::load((context, &setup.pack, &setup.host, &config())).unwrap();
        println!("{name}\n{}", engine.plan());
        let rows = traced((&mut engine, &tokens, 8));
        for layer in 0..=LAYERS {
            let ours: Vec<u16> = (0..TOKENS)
                .flat_map(|token| &rows[(token * (LAYERS + 1) + layer) * WIDTH..][..WIDTH])
                .copied()
                .collect();
            let theirs = reference.window((0..TOKENS, layer));
            let (error, differing) = distance((&ours, &theirs));
            println!(
                "{name}: after {layer} layers: relative error {error:.2e}, {differing:.3} differ"
            );
            // The embedding is copied, and later layers differ by rounding: one BF16 step is 4e-3 to 8e-3
            // of a value. A token that chose another expert than the reference differs by several times
            // that, and one is enough to move the total, so the median token is what is checked.
            // `each_layer_alone_follows_the_reference` checks every token.
            let mut each: Vec<f64> = (0..TOKENS)
                .map(|token| {
                    let ours = &ours[token * WIDTH..][..WIDTH];
                    distance((ours, reference.at((token, layer)))).0
                })
                .collect();
            each.sort_by(f64::total_cmp);
            let allowed = if layer == 0 { 0.0 } else { 1e-2 };
            let median = each[TOKENS / 2];
            println!("{name}: median token {median:.2e}");
            assert!(
                median <= allowed,
                "{name}: layer {layer} differs by {median:.2e}"
            );
        }

        println!("{name}: {:?}", engine.expert_counters());
        assert!(engine.expert_counters().host.evaluations > 0, "no misses");
    }
}

/// Each layer gets the reference's own streams, so that what differs afterwards is that layer's error alone.
/// A token that chose other experts than the reference is set apart from those that chose the same.
#[test]
#[ignore = "needs a GPU and the pack"]
fn each_layer_alone_follows_the_reference() {
    let setup = setup();
    let tokens = tokens();
    let reference = Reference::open();
    let choices: Vec<_> = (0..LAYERS)
        .map(|layer| reference.choices((layer, &tokens)))
        .collect();
    for context in &setup.contexts {
        let name = context.device().name().unwrap();
        let mut engine = Engine::load((context, &setup.pack, &setup.host, &config())).unwrap();
        engine.begin_sequence().unwrap();
        for (index, window) in tokens.chunks(8).enumerate() {
            let range = index * 8..index * 8 + window.len();
            let inputs: Vec<Vec<u16>> = (0..LAYERS)
                .map(|layer| reference.window((range.clone(), layer)))
                .collect();
            let streams = engine.traced_window((window, Some(&inputs))).unwrap();
            let routes = engine.routes(window.len()).unwrap().to_vec();
            for layer in 0..LAYERS {
                for row in 0..window.len() {
                    let token = range.start + row;
                    let ours = &streams[layer + 1][row * WIDTH..][..WIDTH];
                    let (error, _) = distance((ours, reference.at((token, layer + 1))));
                    let chosen = &routes[(layer * window.len() + row) * 8..][..8];
                    let choice = &choices[layer][token];
                    let gaps = choice.gaps(chosen);
                    if !gaps.is_empty() {
                        println!(
                            "{name}: layer {layer} token {token}: error {error:.1e}, other experts, by {gaps:?} \
                             BF16 steps of the router logits, reference tied: {}",
                            choice.tied
                        );
                    }

                    // The largest with the same experts was 3.8e-3. One BF16 step is 4e-3 to 8e-3 of a value.
                    assert!(
                        !gaps.is_empty() || error < 5e-3,
                        "{name}: layer {layer} token {token}: {error:.1e}"
                    );
                }
            }

            engine.commit(window.len()).unwrap();
        }
    }
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn window_sizes_agree_and_rejected_rows_leave_no_trace() {
    let setup = setup();
    let tokens = tokens();
    for context in &setup.contexts {
        let name = context.device().name().unwrap();
        // Every expert of these layers is resident, so the tier cannot change bits.
        let config = EngineConfig {
            slots: Some(LAYERS * 256 + 64),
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
            let streams = engine.traced_window((&window, None)).unwrap();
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
            slots: Some(LAYERS * 256 + 64),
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

/// The kernels write cells for every row without checking, so a window that does not fit must be refused before
/// it is launched, and a generation must end with an error there.
#[test]
#[ignore = "needs a GPU and the pack"]
fn nothing_runs_past_the_context() {
    const CONTEXT: usize = 20;
    let setup = setup();
    let tokens = tokens();
    for context in &setup.contexts {
        let config = EngineConfig {
            context: CONTEXT,
            ..config()
        };
        let mut engine = Engine::load((context, &setup.pack, &setup.host, &config)).unwrap();
        let window = |tokens| WindowRequest {
            tokens,
            choose: Choose::All,
            sampling: Sampling::GREEDY,
            uniforms: &[],
        };
        engine.begin_sequence().unwrap();
        for _ in 0..2 {
            engine.window(&window(&tokens[..8])).unwrap();
            engine.commit(8).unwrap();
        }

        // 16 are committed. One real token with 4 drafts needs 21 cells, even if none were accepted.
        assert!(matches!(
            engine.window(&window(&tokens[..5])),
            Err(DecodeError::ContextFull {
                needed: 21,
                context: CONTEXT
            })
        ));
        assert!(matches!(
            engine.traced_window((&tokens[..5], None)),
            Err(DecodeError::ContextFull { .. })
        ));
        // The refusals changed nothing.
        engine.window(&window(&tokens[..4])).unwrap();
        engine.commit(4).unwrap();
        assert!(matches!(
            engine.window(&window(&tokens[..1])),
            Err(DecodeError::ContextFull { .. })
        ));

        let options = GenerationOptions {
            sampling: Sampling::GREEDY,
            seed: 0,
            max_tokens: 100,
            stop: Vec::new(),
            images: std::sync::Arc::default(),
        };
        let mut generation = Generation::start((&mut engine, &tokens[..10], options)).unwrap();
        let mut generated = 0;
        let error = loop {
            match generation.next_token(&mut engine) {
                Ok(Some(_)) => generated += 1,
                Ok(None) => panic!("the generation ended without an error"),
                Err(error) => break error,
            }
        };
        println!("after {generated} tokens: {error}");
        assert!(matches!(error, DecodeError::ContextFull { .. }));
        // The prompt's 10 tokens and 10 generated ones fill it, and the last one's successor is known.
        assert_eq!((generated, engine.position()), (11, CONTEXT));
    }
}

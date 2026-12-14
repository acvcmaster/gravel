//! The prompt path against the decode windows, on the first four layers of the real model and on the 5070 only.
//!
//! `cargo test --release -p gravel-core --test decode_prompt -- --ignored --test-threads 1 --nocapture`
//!
//! Cut into chunks of 8 rows, a pass launches the same kernels on the same rows as a decode window. So it has
//! to give the same bits, wherever the experts come from and however many chunks a pass has.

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

use decode_support::{WIDTH, distance, models, tokenizer};
use gravel_core::decode::{
    Choose, DecodeError, Engine, EngineConfig, HostRequest, HostWeights, PromptRequest, PromptSize,
    WindowRequest, open_card,
};
use gravel_kernels::head::Sampling;
use gravel_model::pack::Pack;
use gravel_sys::cuda::Context;
use std::sync::Arc;

const LAYERS: usize = 4;
const TOKENS: usize = 200;
/// Slots for every expert of the layers, so that no window needs the CPU.
const ALL: usize = LAYERS * 256 + 64;
/// Slots that leave all but a few experts to the ring.
const FEW: usize = 100;

struct Setup {
    pack: Pack,
    context: Context,
    host: Arc<HostWeights>,
}

fn setup() -> Setup {
    let context = open_card(0).unwrap();
    let pack = Pack::open(&models().join("qwen4-35b-a3b.gravel")).unwrap();
    let host = HostWeights::load(&HostRequest {
        pack: &pack,
        context: &context,
        keep_free: 2 << 30,
        threads: 4,
        layers: LAYERS,
        snapshots: 0,
    })
    .unwrap();
    Setup {
        pack,
        context,
        host: Arc::new(host),
    }
}

impl Setup {
    fn engine(&self, (slots, prompt): (usize, Option<PromptSize>)) -> Engine {
        let config = EngineConfig {
            slots: Some(slots),
            layers: LAYERS,
            prompt,
            ..EngineConfig::new(4096)
        };
        Engine::load((&self.context, &self.pack, &self.host, &config)).unwrap()
    }
}

/// Different tokens of a real text, long enough for several passes.
fn tokens(count: usize) -> Vec<u32> {
    let text = include_str!("../../../docs/spec/text-decoder.md");
    tokenizer().encode_text(text)[..count].to_vec()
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

fn size((chunk, pass): (usize, usize)) -> PromptSize {
    PromptSize {
        chunk,
        pass,
        ring: 256,
        shortest: 1,
        fp4: false,
    }
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn chunks_of_8_give_the_bits_of_decode_windows() {
    let setup = setup();
    let tokens = tokens(TOKENS);
    let want = {
        let mut engine = setup.engine((ALL, None));
        engine.begin_sequence().unwrap();
        let want = windows((&mut engine, &tokens));
        assert_eq!(engine.expert_counters().host.evaluations, 0);
        want
    };
    for (slots, pass) in [(ALL, 8), (ALL, 64), (FEW, 8), (FEW, 64), (FEW, 200)] {
        let mut engine = setup.engine((slots, Some(size((8, pass)))));
        // Twice, so that the ring is full of the last pass's experts.
        for round in 0..2 {
            engine.begin_sequence().unwrap();
            let got = passes((&mut engine, &tokens));
            let (error, differing) = distance((&got, &want));
            println!(
                "{slots} slots, passes of {pass}, round {round}: {error:.2e}, {differing:.5} differ"
            );
            assert!(
                got == want,
                "{slots} slots, passes of {pass}, round {round}"
            );
        }

        assert_eq!(engine.expert_counters().host.evaluations, 0, "a miss");
    }
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn windows_continue_after_a_pass_as_after_windows() {
    let setup = setup();
    let tokens = tokens(TOKENS);
    let mut engine = setup.engine((ALL, Some(size((8, 64)))));
    engine.begin_sequence().unwrap();
    let want = windows((&mut engine, &tokens));
    // 72 is a whole number of windows. 64 tokens go through one pass and 8 through a short one.
    engine.begin_sequence().unwrap();
    let mut got = passes((&mut engine, &tokens[..72]));
    assert_eq!(engine.position(), 72);
    got.extend(windows((&mut engine, &tokens[72..])));
    assert!(got == want, "the state after a pass differs");

    // And back again.
    engine.begin_sequence().unwrap();
    let mut got = windows((&mut engine, &tokens[..40]));
    got.extend(passes((&mut engine, &tokens[40..])));
    assert!(got == want, "a pass after windows differs");
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn chooses_the_token_that_a_window_chooses() {
    let setup = setup();
    let tokens = tokens(64);
    let mut engine = setup.engine((ALL, Some(size((8, 64)))));
    engine.begin_sequence().unwrap();
    let mut want = Vec::new();
    for (index, window) in tokens.chunks(8).enumerate() {
        let is_last = index == 7;
        let output = engine
            .window(&WindowRequest {
                tokens: window,
                choose: if is_last { Choose::Last } else { Choose::None },
                sampling: Sampling::GREEDY,
                uniforms: &[],
            })
            .unwrap();
        want = output.tokens;
        engine.commit(window.len()).unwrap();
    }

    let logits = engine.logits(0).unwrap();
    engine.begin_sequence().unwrap();
    let got = engine
        .prompt(&PromptRequest {
            tokens: &tokens,
            choose: Some((Sampling::GREEDY, 0.0)),
        })
        .unwrap();
    assert_eq!(got, want.first().copied());
    assert!(engine.logits(0).unwrap() == logits, "the logits differ");
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn larger_chunks_stay_close_and_repeat_bit_for_bit() {
    let setup = setup();
    let tokens = tokens(3000);
    let want = {
        let mut engine = setup.engine((ALL, None));
        engine.begin_sequence().unwrap();
        windows((&mut engine, &tokens))
    };
    for (chunk, pass) in [(64, 1024), (512, 2048), (1024, 2048)] {
        let mut engine = setup.engine((FEW, Some(size((chunk, pass)))));
        engine.begin_sequence().unwrap();
        let got = passes((&mut engine, &tokens));
        engine.begin_sequence().unwrap();
        assert!(
            got == passes((&mut engine, &tokens)),
            "{chunk}: not repeatable"
        );
        let mut each: Vec<f64> = got
            .chunks(WIDTH)
            .zip(want.chunks(WIDTH))
            .map(|(ours, theirs)| distance((ours, theirs)).0)
            .collect();
        each.sort_by(f64::total_cmp);
        let median = each[each.len() / 2];
        println!(
            "chunks of {chunk}, passes of {pass}: relative error per token, median {median:.2e}, p99 {:.2e}, max \
             {:.2e}",
            each[each.len() * 99 / 100],
            each[each.len() - 1]
        );
        // One BF16 step is 4e-3 to 8e-3 of a value. Tokens that chose another expert differ by more, as they do
        // between the decode windows and the reference, so the median is what is checked.
        assert!(median < 1e-2, "chunks of {chunk} differ by {median:.2e}");
    }
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn refuses_what_does_not_fit_and_stays_usable() {
    let setup = setup();
    let tokens = tokens(100);
    let request = |tokens| PromptRequest {
        tokens,
        choose: None,
    };
    let mut engine = setup.engine((ALL, Some(size((8, 64)))));
    engine.begin_sequence().unwrap();
    for (bad, rows) in [(&tokens[..0], 0), (&tokens[..65], 65)] {
        let error = engine.prompt(&request(bad)).unwrap_err();
        assert!(
            matches!(error, DecodeError::WindowSize { rows: found, limit: 64 } if found == rows),
            "{error}"
        );
    }

    let error = engine.prompt(&request(&[u32::MAX])).unwrap_err();
    assert!(matches!(error, DecodeError::Token(_)), "{error}");
    assert_eq!(engine.position(), 0);
    engine.prompt(&request(&tokens[..64])).unwrap();
    assert_eq!(engine.position(), 64);
    drop(engine);
    let mut without = setup.engine((ALL, None));
    without.begin_sequence().unwrap();
    assert!(matches!(
        without.prompt(&request(&tokens[..8])),
        Err(DecodeError::Misuse(_))
    ));
}

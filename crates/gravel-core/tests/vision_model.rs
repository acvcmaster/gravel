//! A prompt with an image through the first five layers of the real model, against the reference, on the 5070 only.
//!
//! `cargo test --release -p gravel-core --test vision_model -- --ignored --test-threads 1 --nocapture`
//!
//! The five layers have every part that an image changes: the rows, the n-gram block, and the rotations of a QSA layer and of
//! its indexer. The fifth has state behind attention, so that a wrong cut shows.

#![allow(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::expect_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    missing_docs,
    clippy::missing_docs_in_private_items,
    reason = "integration test"
)]

mod decode_support;

use decode_support::{WIDTH, distance, models, tokenizer};
use gravel_core::decode::{
    Choose, DecodeError, Engine, EngineConfig, Generation, GenerationOptions, HostRequest,
    HostWeights, PromptRequest, PromptSize, WindowRequest, open_card,
};
use gravel_core::experts::peer::PeerConfig;
use gravel_core::vision::{CardVision, ImageFile, PreparedImage, PromptImages, Region};
use gravel_kernels::fixture::{bf16_bits_to_f32, f32_to_bf16_bits};
use gravel_kernels::head::Sampling;
use gravel_kernels::moe::SLOT_STRIDE;
use gravel_kernels::moe::peer::ReplyForm;
use gravel_model::geometry::HIDDEN;
use gravel_model::pack::Pack;
use gravel_model::reference::{Nvfp4Weights, ReferenceModel, Shape, StepRow};
use gravel_sys::cuda::Context;
use gravel_tokenizer::ids;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

const LAYERS: usize = 5;
const RING: usize = 288;
const SNAPSHOTS: usize = 4;
/// Text before the image. With 72 tokens of image, the image ends one token into an indexer group.
const BEFORE: usize = 9;
/// Text after it.
const AFTER: usize = 14;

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
        snapshots: SNAPSHOTS,
    })
    .unwrap();
    Setup {
        pack,
        context,
        host: Arc::new(host),
    }
}

impl Setup {
    fn load(&self, config: &EngineConfig) -> Engine {
        Engine::load((&self.context, &self.pack, &self.host, config)).unwrap()
    }

    /// For some sequences, with every expert on the card and a fixed placement. Prompts from `shortest` tokens on go
    /// through passes. The engine has snapshots or not.
    fn config((sequences, shortest, snapshots): (usize, usize, usize)) -> EngineConfig {
        EngineConfig {
            slots: Some(LAYERS * 256),
            sequences,
            copies_per_window: 0,
            layers: LAYERS,
            prompt: Some(PromptSize {
                chunk: 8,
                pass: 128,
                ring: RING,
                shortest,
                fp4: false,
            }),
            vision: true,
            snapshots,
            ..EngineConfig::new(1024)
        }
    }

    fn batch(&self, shape: (usize, usize, usize)) -> Engine {
        self.load(&Self::config(shape))
    }

    fn engine(&self, (chunk, pass): (usize, usize)) -> Engine {
        let config = EngineConfig {
            slots: Some(LAYERS * 256 + 64),
            layers: LAYERS,
            prompt: Some(PromptSize {
                chunk,
                pass,
                ring: RING,
                shortest: 1000,
                fp4: false,
            }),
            vision: true,
            snapshots: SNAPSHOTS,
            ..EngineConfig::new(1024)
        };
        Engine::load((&self.context, &self.pack, &self.host, &config)).unwrap()
    }

    /// The rows of an image, from the same tower in memory of its own.
    fn rows(&self, image: &PreparedImage) -> Vec<f32> {
        let buffer = self.context.alloc(RING * SLOT_STRIDE).unwrap();
        let region = Region {
            buffer: &buffer,
            offset: 0,
            bytes: buffer.len(),
        };
        let stream = self.context.stream().unwrap();
        CardVision::new((&self.context, &self.pack))
            .unwrap()
            .encode((region, &stream, (&[image], Duration::from_secs(60))))
            .unwrap()
            .unwrap()[0]
            .iter()
            .map(|bits| bf16_bits_to_f32(*bits))
            .collect()
    }
}

fn image(name: &str) -> Arc<PreparedImage> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/golden/vision")
        .join(name);
    let file = ImageFile::new(std::fs::read(path).unwrap()).unwrap();
    Arc::new(PreparedImage::new(&file).unwrap())
}

/// Text, an image and text.
fn prompt(image: &Arc<PreparedImage>) -> (Vec<u32>, Arc<PromptImages>) {
    let text = tokenizer().encode_text(include_str!("../../../docs/spec/vision.md"));
    let pads = vec![ids::IMAGE_PAD; image.grid().tokens()];
    let tokens = [&text[..BEFORE], &pads, &text[BEFORE..BEFORE + AFTER]].concat();
    let images = PromptImages::new((&tokens, vec![Arc::clone(image)])).unwrap();
    (tokens, Arc::new(images))
}

/// Runs tokens as a pass and returns the streams after the last layer.
fn pass((engine, tokens): (&mut Engine, &[u32])) -> Vec<u16> {
    let request = PromptRequest {
        tokens,
        choose: None,
    };
    assert_eq!(engine.prompt(&request).unwrap(), None);
    engine.prompt_streams(tokens.len()).unwrap()
}

/// Runs tokens as windows.
fn windows((engine, tokens, size): (&mut Engine, &[u32], usize)) -> Vec<u16> {
    tokens
        .chunks(size)
        .flat_map(|window| {
            let mut streams = engine.traced_window((window, None)).unwrap();
            engine.commit(window.len()).unwrap();
            streams.pop().unwrap()
        })
        .collect()
}

/// The reference's streams after the last layer.
fn reference((setup, tokens, images): (&Setup, &[u32], &PromptImages)) -> Vec<u16> {
    let root = models().join("Qwen4-35B-A3B-NVFP4");
    let mut shape = Shape::from_dir(&root).unwrap();
    shape.is_gdn.truncate(LAYERS);
    let weights = Nvfp4Weights::open((&root, &shape)).unwrap();
    let model = ReferenceModel::load((Box::new(weights), shape)).unwrap();
    let placed = &images.images()[0];
    let rows = setup.rows(placed.image.as_ref().unwrap());
    let mut state = model.new_state();
    state.enable_trace();
    tokens
        .iter()
        .enumerate()
        .flat_map(|(index, token)| {
            let of_image = index
                .checked_sub(placed.span.first)
                .filter(|row| *row < placed.span.grid.tokens());
            let row = StepRow {
                token: *token,
                embedding: of_image.map(|row| &rows[row * HIDDEN..(row + 1) * HIDDEN]),
                place: images.positions().at(index),
            };
            model.step_row((&mut state, &row)).unwrap();
            let outputs = &state.trace().unwrap().layer_outputs;
            outputs[LAYERS - 1]
                .iter()
                .map(|value| f32_to_bf16_bits(*value))
                .collect::<Vec<u16>>()
        })
        .collect()
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn streams_follow_the_reference_before_in_and_after_an_image() {
    let setup = setup();
    let (tokens, images) = prompt(&image("alpha.png"));
    let end = images.images()[0].span.end();
    assert_eq!(end % 4, 1, "the image ends inside an indexer group");
    let want = reference((&setup, &tokens, &images));
    let mut engine = setup.engine((64, 128));
    for (name, windowed) in [("passes alone", false), ("windows after the image", true)] {
        engine.begin_sequence().unwrap();
        engine.set_images(Arc::clone(&images)).unwrap();
        let mut got = if windowed {
            let mut got = pass((&mut engine, &tokens[..end]));
            got.extend(windows((&mut engine, &tokens[end..], 5)));
            got
        } else {
            pass((&mut engine, &tokens))
        };
        assert_eq!(got.len(), want.len());
        got.truncate(want.len());
        let errors: Vec<f64> = got
            .chunks(WIDTH)
            .zip(want.chunks(WIDTH))
            .map(|(ours, theirs)| distance((ours, theirs)).0)
            .collect();
        for (part, range) in [
            ("before", 0..BEFORE),
            ("in the image", BEFORE..end),
            ("after", end..tokens.len()),
        ] {
            let mut errors = errors[range].to_vec();
            errors.sort_by(f64::total_cmp);
            let median = errors[errors.len() / 2];
            println!(
                "{name}, {part}: relative error per token, median {median:.2e}, max {:.2e}",
                errors[errors.len() - 1]
            );
            // The limit of `decode_prefix`: one BF16 step is 4e-3 to 8e-3 of a value, and a token that chose another expert
            // than the reference is off by more.
            assert!(median < 1e-2, "{name}, {part}: {median:.2e}");
        }
    }
}

/// An image that spans passes, with a pass boundary inside it, gives what one pass gives in the same chunks.
#[test]
#[ignore = "needs a GPU and the pack"]
fn an_image_may_span_passes() {
    let setup = setup();
    let (tokens, images) = prompt(&image("alpha.png"));
    let run = |pass_size: usize| {
        let mut engine = setup.engine((8, pass_size));
        engine.begin_sequence().unwrap();
        engine.set_images(Arc::clone(&images)).unwrap();
        tokens
            .chunks(pass_size)
            .flat_map(|tokens| pass((&mut engine, tokens)))
            .collect::<Vec<u16>>()
    };
    assert!(run(128) == run(32), "a pass boundary changes the bits");
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn a_sequence_knows_only_its_own_images() {
    let setup = setup();
    let mut engine = setup.engine((64, 128));
    let (tokens, first) = prompt(&image("alpha.png"));
    // The same number of tokens and other pixels.
    let (others, second) = prompt(&image("grey.png"));
    assert_eq!(tokens, others, "the tokens do not tell them apart");
    let mut run = |images: Option<&Arc<PromptImages>>| {
        engine.begin_sequence().unwrap();
        if let Some(images) = images {
            engine.set_images(Arc::clone(images)).unwrap();
        }

        pass((&mut engine, &tokens))
    };
    let none = run(None);
    let of_first = run(Some(&first));
    assert!(of_first != none && of_first != run(Some(&second)));
    assert!(run(Some(&first)) == of_first, "not repeatable");
    assert!(run(None) == none, "an image outlived its sequence");
}

/// A window may hold rows of an image too. In chunks of 8, with every expert resident, it gives the bits of a pass.
#[test]
#[ignore = "needs a GPU and the pack"]
fn windows_run_the_tokens_of_an_image_as_passes_do() {
    let setup = setup();
    let (tokens, images) = prompt(&image("alpha.png"));
    let mut engine = setup.engine((8, 128));
    engine.begin_sequence().unwrap();
    engine.set_images(Arc::clone(&images)).unwrap();
    let late = engine.prompt(&PromptRequest {
        tokens: &tokens,
        choose: Some((Sampling::GREEDY, 0.0)),
    });
    let want = (late.unwrap(), engine.committed_state().unwrap());
    for graphs in [true, false] {
        if !graphs {
            engine.discard_graphs();
        }

        engine.begin_sequence().unwrap();
        engine.set_images(Arc::clone(&images)).unwrap();
        let mut last = None;
        for (index, window) in tokens.chunks(8).enumerate() {
            let is_last = (index + 1) * 8 >= tokens.len();
            let output = engine.window(&WindowRequest {
                tokens: window,
                choose: if is_last { Choose::Last } else { Choose::None },
                sampling: Sampling::GREEDY,
                uniforms: &[],
            });
            last = output.unwrap().tokens.first().copied();
            engine.commit(window.len()).unwrap();
        }

        assert!(
            (last, engine.committed_state().unwrap()) == want,
            "graphs {graphs}"
        );
    }
}

/// Answers of some prompts from an engine that runs each alone, and the state after each.
fn answers_alone((engine, prompts): (&mut Engine, &[Prompt])) -> Vec<(Vec<u32>, Vec<u8>)> {
    prompts
        .iter()
        .map(|(tokens, images)| {
            engine.begin_sequence().unwrap();
            let (_, answer, state) = generate((engine, tokens, images));
            (answer, state)
        })
        .collect()
}

/// A prompt and its images.
type Prompt = (Vec<u32>, Arc<PromptImages>);

/// Answers of the same prompts together, one in each slot. The first slots start first. Returns how much each reused, too.
fn answers_together(
    (engine, prompts): (&mut Engine, &[Prompt]),
) -> Vec<(usize, Vec<u32>, Vec<u8>)> {
    let mut running: Vec<(usize, Generation)> = Vec::new();
    let mut answers = vec![Vec::new(); prompts.len()];
    let mut reused = vec![0; prompts.len()];
    let mut step = 0;
    loop {
        if step % 3 == 0 && step / 3 < prompts.len() {
            let slot = step / 3;
            let (tokens, images) = &prompts[slot];
            engine.select(slot).unwrap();
            let begun = Generation::begin((engine, tokens, greedy(images))).unwrap();
            reused[slot] = begun.reused();
            running.push((slot, begun));
        }

        for (slot, generation) in &mut running {
            if generation.needs_pass(engine) {
                engine.select(*slot).unwrap();
                generation.feed_part((engine, true)).unwrap();
                if generation.left() == 0 {
                    answers[*slot].extend(generation.next_token(engine).unwrap());
                }
            }
        }

        let mut ready: Vec<(usize, &mut Generation)> = running
            .iter_mut()
            .filter(|(_, generation)| {
                generation.finish().is_none() && !generation.needs_pass(engine)
            })
            .map(|(slot, generation)| (*slot, generation))
            .collect();
        let slots: Vec<usize> = ready.iter().map(|(slot, _)| *slot).collect();
        for (slot, result) in slots
            .iter()
            .zip(Generation::step_together((engine, &mut ready)))
        {
            answers[*slot].extend(result.unwrap().token);
        }

        step += 1;
        if step > 3 * prompts.len() && slots.is_empty() {
            break;
        }
    }

    (0..prompts.len())
        .map(|slot| {
            engine.select(slot).unwrap();
            // As the backend does when a request ends.
            engine.release_images(slot);
            let state = engine.committed_state().unwrap();
            (reused[slot], answers[slot].clone(), state)
        })
        .collect()
}

/// Four slots at once: two with the same tokens and different images, one with the same tokens and no image, and one with text.
/// Each has to end as if it had been alone, whether its prompt goes through windows, where rows of two images can
/// share one, or through passes. A second turn then has to find its own image in its own slot.
#[test]
#[ignore = "needs a GPU and the pack"]
fn slots_with_different_images_do_not_affect_each_other() {
    let setup = setup();
    let (tokens, first) = prompt(&image("alpha.png"));
    let (others, second) = prompt(&image("grey.png"));
    assert_eq!(tokens, others);
    let none = Arc::new(PromptImages::default());
    let prompts = [
        (tokens.clone(), first),
        (tokens.clone(), second),
        (tokens.clone(), Arc::clone(&none)),
        (vec![1234; 30], none),
    ];
    for shortest in [1000, 16] {
        let want = answers_alone((&mut setup.batch((1, shortest, 1)), &prompts));
        for (left, right) in [(0, 1), (0, 2), (1, 2)] {
            assert!(want[left].1 != want[right].1, "nothing to tell apart");
        }

        let mut engine = setup.batch((prompts.len(), shortest, 1));
        let got = answers_together((&mut engine, &prompts));
        for (slot, (want, got)) in want.iter().zip(&got).enumerate() {
            assert!(
                want.0 == got.1 && want.1 == got.2,
                "slot {slot}, passes from {shortest} tokens: {:?} and alone {:?}",
                got.1,
                want.0
            );
        }

        // What each slot would reuse of the first one's next turn.
        let next = [&tokens[..], &got[0].1, &tokens[..BEFORE]].concat();
        let reusable = |slot| engine.reusable((slot, &next, &prompts[0].1));
        println!("reusable: {:?}", [0, 1, 2, 3].map(reusable));
        assert!(reusable(0) >= tokens.len());
        assert!(reusable(1) <= BEFORE && reusable(2) <= BEFORE && reusable(3) == 0);

        // The images of slots 0 and 1 trade places, and both start again. Nothing after the text before them is reused.
        let traded = [prompts[1].clone(), prompts[0].clone()];
        let again = answers_together((&mut engine, &traded));
        for (slot, run) in again.iter().enumerate() {
            assert!(run.0 <= BEFORE, "slot {slot} reused {}", run.0);
            assert_eq!(run.1, want[1 - slot].0, "slot {slot} after the trade");
        }
    }
}

/// The second card runs experts only, so it never sees an image. This needs both cards.
#[test]
#[ignore = "needs both GPUs and the pack"]
fn a_second_card_gives_images_the_bits_of_one_card() {
    let setup = setup();
    let (tokens, first) = prompt(&image("alpha.png"));
    let (_, second) = prompt(&image("grey.png"));
    let prompts = [(tokens.clone(), first), (tokens, second)];
    let want = answers_alone((&mut setup.batch((1, 1000, 1)), &prompts));
    for sequences in [1, 2] {
        let config = EngineConfig {
            slots: None,
            peer: Some(PeerConfig {
                // Every expert is on a card, because the CPU's bits are others.
                shares: Some("50,50".parse().unwrap()),
                deadline: Duration::from_secs(1),
                form: ReplyForm::Outputs,
                ..PeerConfig::new(open_card(1).unwrap())
            }),
            ..Setup::config((sequences, 1000, 0))
        };
        let mut engine = setup.load(&config);
        let got = if sequences == 1 {
            answers_alone((&mut engine, &prompts))
        } else {
            answers_together((&mut engine, &prompts))
                .into_iter()
                .map(|(_, answer, state)| (answer, state))
                .collect()
        };
        assert!(got == want, "{sequences} slots");
        let peer = engine.expert_counters().peer.unwrap();
        println!(
            "{sequences} slots: {} experts ran on the second card",
            peer.evaluations
        );
        assert!(peer.evaluations > 1000 && !peer.is_lost);
    }
}

/// What a generation did: how much it reused, its answer, and the state after it.
type Run = (usize, Vec<u32>, Vec<u8>);

/// The options for a few greedy tokens.
fn greedy(images: &Arc<PromptImages>) -> GenerationOptions {
    GenerationOptions {
        sampling: Sampling::GREEDY,
        seed: 1,
        max_tokens: 4,
        stop: Vec::new(),
        images: Arc::clone(images),
    }
}

/// Generates them.
fn generate((engine, tokens, images): (&mut Engine, &[u32], &Arc<PromptImages>)) -> Run {
    let mut generation = Generation::start((engine, tokens, greedy(images))).unwrap();
    let mut answer = Vec::new();
    while let Some(token) = generation.next_token(engine).unwrap() {
        answer.push(token);
    }

    let state = engine.committed_state().unwrap();
    (generation.reused(), answer, state)
}

/// Two prompts that differ only in the image share nothing from the image on, and the same image is reused. Either way the result is
/// that of a cold run. The prompts are short, so everything runs in windows, whose bits do not depend on the cuts.
#[test]
#[ignore = "needs a GPU and the pack"]
fn reuse_tells_images_apart_and_keeps_their_positions() {
    let setup = setup();
    let mut engine = setup.engine((8, 128));
    let (tokens, first) = prompt(&image("alpha.png"));
    let (others, second) = prompt(&image("grey.png"));
    assert_eq!(tokens, others);
    let mut cold = |tokens: &[u32], images: &Arc<PromptImages>| {
        engine.begin_sequence().unwrap();
        let run = generate((&mut engine, tokens, images));
        assert_eq!(run.0, 0);
        run
    };
    let of_first = cold(&tokens, &first);
    let of_second = cold(&tokens, &second);
    assert!(of_first.2 != of_second.2, "the images make no difference");
    let none = Arc::new(PromptImages::default());
    // The next turn: everything so far, the answer included, and more.
    let turn = |run: &Run| [&tokens[..], &run.1, &tokens[..BEFORE]].concat();
    let longer = cold(&turn(&of_first), &first);

    engine.begin_sequence().unwrap();
    let begun = generate((&mut engine, &tokens, &first));
    assert!(begun == of_first, "a cold run does not repeat");
    let again = generate((&mut engine, &tokens, &first));
    assert!(again.0 >= tokens.len() - 8, "reused {}", again.0);
    assert!((&again.1, &again.2) == (&of_first.1, &of_first.2), "again");

    // A turn continues the live state, after the image and with positions that follow from it.
    let next = generate((&mut engine, &turn(&of_first), &first));
    assert_eq!(
        next.0,
        tokens.len() + 3,
        "all but the last token, which never ran"
    );
    assert!((&next.1, &next.2) == (&longer.1, &longer.2), "a later turn");

    let swapped = generate((&mut engine, &tokens, &second));
    assert!(swapped.0 <= BEFORE, "reused {} across images", swapped.0);
    assert!(
        (&swapped.1, &swapped.2) == (&of_second.1, &of_second.2),
        "swapped"
    );

    // Without its image, the same tokens are another prompt again.
    let bare = generate((&mut engine, &tokens, &none));
    assert!(bare.0 <= BEFORE, "reused {} without the image", bare.0);
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn takes_images_only_before_the_first_token() {
    let setup = setup();
    let mut engine = setup.engine((64, 128));
    let (tokens, images) = prompt(&image("alpha.png"));
    engine.begin_sequence().unwrap();
    pass((&mut engine, &tokens[..BEFORE]));
    let late = engine.set_images(images).unwrap_err();
    assert!(matches!(late, DecodeError::Misuse(_)), "{late}");
}

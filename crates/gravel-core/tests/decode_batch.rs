//! Windows of several sequences against an engine that runs each of them alone, on the first four layers of the real
//! model and on the 5070 only.
//!
//! `cargo test --release -p gravel-core --test decode_batch -- --ignored --test-threads 1 --nocapture`
//!
//! The placement of the experts is frozen (`copies_per_window: 0`), because an expert on the CPU gives other bits than
//! on the card. Then a row must have the same bits whatever else is in its window.

#![allow(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::expect_used,
    missing_docs,
    clippy::missing_docs_in_private_items,
    reason = "integration test"
)]

mod decode_support;

use decode_support::{WIDTH, models, tokenizer};
use gravel_core::decode::{
    Choose, DecodeError, Engine, EngineConfig, Generation, GenerationOptions, HostRequest,
    HostWeights, Segment, WindowRequest, open_card,
};
use gravel_kernels::dense::WeightFormat;
use gravel_kernels::head::Sampling;
use gravel_model::pack::Pack;
use gravel_sys::cuda::Context;
use std::sync::Arc;
use std::time::Duration;

const LAYERS: usize = 4;
const SLOTS: usize = 4;
/// Expert slots for every expert of the layers, so that no window needs the CPU.
const ALL: usize = LAYERS * 256;
/// Expert slots that leave many experts to the CPU.
const FEW: usize = 400;

struct Setup {
    pack: Pack,
    context: Context,
    host: Arc<HostWeights>,
}

fn setup() -> Setup {
    load(LAYERS)
}

fn load(layers: usize) -> Setup {
    let context = open_card(0).unwrap();
    let pack = Pack::open(&models().join("qwen4-35b-a3b.gravel")).unwrap();
    let host = HostWeights::load(&HostRequest {
        pack: &pack,
        context: &context,
        keep_free: 2 << 30,
        threads: 4,
        layers,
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
    fn config((sequences, slots): (usize, usize)) -> EngineConfig {
        EngineConfig {
            slots: Some(slots),
            sequences,
            copies_per_window: 0,
            layers: LAYERS,
            ..EngineConfig::new(2048)
        }
    }

    fn engine(&self, config: &EngineConfig) -> Engine {
        Engine::load((&self.context, &self.pack, &self.host, config)).unwrap()
    }
}

/// A different text for each slot.
fn texts(count: usize) -> Vec<Vec<u32>> {
    let tokenizer = tokenizer();
    let all = tokenizer.encode_text(include_str!("../../../docs/spec/text-decoder.md"));
    (0..SLOTS)
        .map(|slot| all[slot * 700..][..count].to_vec())
        .collect()
}

/// A repeatable source of small numbers.
struct Dice(u64);

impl Dice {
    fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % limit as u64) as usize
    }

    fn uniform(&mut self) -> f32 {
        self.below(1 << 20) as f32 / (1 << 20) as f32
    }
}

const fn greedy((slot, tokens, choose): (usize, &[u32], Choose)) -> Segment<'_> {
    Segment {
        slot,
        tokens,
        choose,
        sampling: Sampling::GREEDY,
        uniforms: &[],
    }
}

/// The streams of every token after the last layer, from an engine that runs one sequence.
fn alone((engine, tokens): (&mut Engine, &[u32])) -> Vec<u16> {
    engine.begin_sequence().unwrap();
    tokens
        .chunks(8)
        .flat_map(|window| {
            let mut streams = engine.traced_window((window, None)).unwrap();
            engine.commit(window.len()).unwrap();
            streams.pop().unwrap()
        })
        .collect()
}

/// Random segments: which slots, how many rows of each, and how many of them are kept. The rows past those kept get
/// wrong tokens, as rejected drafts have.
fn random_window((dice, at, length): (&mut Dice, &[usize], usize)) -> Vec<(usize, usize, usize)> {
    let mut room = 16;
    let first = dice.below(SLOTS);
    (0..SLOTS)
        .map(|index| (first + index) % SLOTS)
        .filter_map(|slot| {
            let left = length - at[slot];
            let rows = (1 + dice.below(8)).min(room);
            if rows == 0 || left == 0 || dice.below(5) == 0 {
                return None;
            }

            room -= rows;
            Some((slot, rows, dice.below(rows + 1).min(left)))
        })
        .collect()
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn every_row_has_the_bits_it_has_alone() {
    const LENGTH: usize = 120;
    let setup = setup();
    let texts = texts(LENGTH);
    for slots in [ALL, FEW] {
        let want: Vec<Vec<u16>> = {
            let mut engine = setup.engine(&Setup::config((1, slots)));
            let want = texts
                .iter()
                .map(|text| alone((&mut engine, text)))
                .collect();
            let missed = engine.expert_counters().host.evaluations;
            assert_eq!(missed > 0, slots == FEW, "{missed} on the CPU");
            want
        };
        let mut engine = setup.engine(&Setup::config((SLOTS, slots)));
        println!("{}", engine.plan());
        for slot in 0..SLOTS {
            engine.select(slot).unwrap();
            engine.begin_sequence().unwrap();
        }

        let mut dice = Dice(0x1234_5678);
        let mut at = [0; SLOTS];
        let (mut windows, mut rows, mut mixtures) = (0, 0, 0);
        while at.iter().any(|at| *at < LENGTH) {
            let shape = random_window((&mut dice, &at, LENGTH));
            if shape.is_empty() {
                continue;
            }

            let tokens: Vec<Vec<u32>> = shape
                .iter()
                .map(|(slot, count, kept)| {
                    let mut tokens = texts[*slot][at[*slot]..][..*kept].to_vec();
                    tokens.resize(*count, 1234);
                    tokens
                })
                .collect();
            let segments: Vec<Segment<'_>> = shape
                .iter()
                .zip(&tokens)
                .map(|((slot, ..), tokens)| greedy((*slot, tokens, Choose::None)))
                .collect();
            let streams = engine.traced_batch(&segments).unwrap().pop().unwrap();
            let kept: Vec<usize> = shape.iter().map(|(_, _, kept)| *kept).collect();
            engine.commit_batch(&kept).unwrap();
            let mut first = 0;
            for (slot, count, kept) in shape.iter().copied() {
                let ours = &streams[first * WIDTH..(first + kept) * WIDTH];
                let theirs = &want[slot][at[slot] * WIDTH..][..kept * WIDTH];
                assert!(
                    ours == theirs,
                    "{slots} expert slots: slot {slot} from token {} in {shape:?}",
                    at[slot]
                );
                at[slot] += kept;
                first += count;
            }

            windows += 1;
            rows += first;
            mixtures += usize::from(shape.len() > 1);
        }

        println!(
            "{slots} expert slots: {windows} windows, {mixtures} of them mixed, {rows} rows, {} on the CPU",
            engine.expert_counters().host.evaluations
        );
        assert!(mixtures * 2 > windows, "few windows were mixed");
        assert_eq!(
            engine.expert_counters().card.copies_started,
            0,
            "not frozen"
        );
    }
}

/// How each slot of the next test samples.
fn settings() -> [Sampling; SLOTS] {
    let sampling = |temperature, top_k, top_p| Sampling {
        temperature,
        top_k,
        top_p,
    };
    [
        sampling(1.0, 20, 0.95),
        Sampling::GREEDY,
        sampling(1.5, 64, 1.0),
        sampling(0.7, 40, 0.9),
    ]
}

/// The tokens that follow a prompt of one window, and the logits of each, from an engine with one sequence.
fn answer_alone(
    (engine, prompt, (sampling, seed)): (&mut Engine, &[u32], (Sampling, u64)),
) -> Vec<(u32, Vec<u16>)> {
    let mut dice = Dice(seed);
    let mut tokens = prompt.to_vec();
    engine.begin_sequence().unwrap();
    (0..ANSWER)
        .map(|_| {
            let uniforms = [dice.uniform()];
            let output = engine
                .window(&WindowRequest {
                    tokens: &tokens,
                    choose: Choose::Last,
                    sampling,
                    uniforms: &uniforms,
                })
                .unwrap();
            engine.commit(tokens.len()).unwrap();
            tokens.clone_from(&output.tokens);
            (output.tokens[0], engine.logits(0).unwrap())
        })
        .collect()
}

/// Tokens of an answer.
const ANSWER: usize = 40;

#[test]
#[ignore = "needs a GPU and the pack"]
fn sampled_answers_are_those_of_each_slot_alone_with_graphs_and_without() {
    let setup = setup();
    let texts = texts(8);
    let prompts: Vec<&[u32]> = (0..SLOTS).map(|slot| &texts[slot][..3 + slot]).collect();
    for slots in [ALL, FEW] {
        let want: Vec<Vec<(u32, Vec<u16>)>> = {
            let mut engine = setup.engine(&Setup::config((1, slots)));
            (0..SLOTS)
                .map(|slot| {
                    let options = (settings()[slot], 99 + slot as u64);
                    answer_alone((&mut engine, prompts[slot], options))
                })
                .collect()
        };
        let mut engine = setup.engine(&Setup::config((SLOTS, slots)));
        for with_graphs in [true, false] {
            if !with_graphs {
                engine.discard_graphs();
            }

            let mut dice: Vec<Dice> = (0..SLOTS).map(|slot| Dice(99 + slot as u64)).collect();
            let mut next: Vec<Vec<u32>> = prompts.iter().map(|prompt| prompt.to_vec()).collect();
            for slot in 0..SLOTS {
                engine.select(slot).unwrap();
                engine.begin_sequence().unwrap();
            }

            let mut got = [0; SLOTS];
            let mut step = 0;
            while got.iter().any(|count| *count < ANSWER) {
                // Slots join one after the other and leave when they are done, so that windows have 1 to 4 segments.
                let active: Vec<usize> = (0..SLOTS)
                    .filter(|slot| step >= slot * 5 && got[*slot] < ANSWER)
                    .collect();
                let uniforms: Vec<[f32; 1]> =
                    active.iter().map(|slot| [dice[*slot].uniform()]).collect();
                let segments: Vec<Segment<'_>> = active
                    .iter()
                    .zip(&uniforms)
                    .map(|(slot, uniforms)| Segment {
                        slot: *slot,
                        tokens: &next[*slot],
                        choose: Choose::Last,
                        sampling: settings()[*slot],
                        uniforms,
                    })
                    .collect();
                let output = engine.window_batch(&segments).unwrap();
                let rows: Vec<usize> = segments
                    .iter()
                    .map(|segment| segment.tokens.len())
                    .collect();
                engine.commit_batch(&rows).unwrap();
                for (index, (slot, tokens)) in active.iter().zip(output.segments).enumerate() {
                    let tokens = tokens.unwrap();
                    let (token, logits) = &want[*slot][got[*slot]];
                    let place = format!("{slots} expert slots, graphs {with_graphs}, slot {slot}");
                    assert!(
                        engine.logits(index).unwrap() == *logits,
                        "{place}: logits of token {}",
                        got[*slot]
                    );
                    assert_eq!(tokens, [*token], "{place}");
                    next[*slot] = tokens;
                    got[*slot] += 1;
                }

                step += 1;
            }
        }
    }
}

/// A request of the whole model's test: its prompt, how it samples, and the step at which it arrives.
struct Request {
    prompt: Vec<u32>,
    options: GenerationOptions,
    arrives: usize,
}

fn requests() -> Vec<Request> {
    let tokenizer = tokenizer();
    let all = tokenizer.encode_text(include_str!("../../../docs/spec/text-decoder.md"));
    let sampled = Sampling {
        temperature: 1.0,
        top_k: 20,
        top_p: 0.95,
    };
    [
        (40, 48, Sampling::GREEDY, 0),
        (7, 60, sampled, 0),
        (130, 24, Sampling::GREEDY, 5),
        (1, 40, sampled, 12),
        (65, 30, sampled, 14),
        (90, 33, Sampling::GREEDY, 20),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, (length, max_tokens, sampling, arrives))| Request {
        prompt: all[index * 500..][..length].to_vec(),
        options: GenerationOptions {
            sampling,
            seed: 1000 + index as u64,
            max_tokens,
            stop: Vec::new(),
        },
        arrives,
    })
    .collect()
}

/// The gate: with the placement frozen, the whole model gives every request the tokens that it gives it alone.
#[test]
#[ignore = "needs a GPU, the pack and 20 GB of free RAM"]
fn the_whole_model_answers_a_batch_as_it_answers_each_alone() {
    let setup = load(40);
    let config = |sequences| EngineConfig {
        format: WeightFormat::Int8Rows,
        // As many as both engines have room for: the placement has to be the same.
        slots: Some(3000),
        sequences,
        copies_per_window: 0,
        ..EngineConfig::new(4096)
    };
    let requests = requests();
    let want: Vec<Vec<u32>> = {
        let mut engine = setup.engine(&config(1));
        requests
            .iter()
            .map(|request| {
                let start = (&mut engine, &request.prompt[..], request.options.clone());
                let mut generation = Generation::start(start).unwrap();
                std::iter::from_fn(|| generation.next_token(&mut engine).unwrap()).collect()
            })
            .collect()
    };
    let mut engine = setup.engine(&config(SLOTS));
    println!("{}", engine.plan());
    let mut got = vec![Vec::new(); requests.len()];
    let mut waiting: Vec<usize> = (0..requests.len()).rev().collect();
    let mut running: Vec<Option<(usize, Generation)>> = (0..SLOTS).map(|_| None).collect();
    let (mut step, mut widest) = (0, 0);
    while !waiting.is_empty() || running.iter().any(Option::is_some) {
        for (slot, place) in running.iter_mut().enumerate() {
            let is_due = waiting
                .last()
                .is_some_and(|request| requests[*request].arrives <= step);
            if place.is_some() || !is_due {
                continue;
            }

            let request = waiting.pop().unwrap();
            let Request {
                prompt, options, ..
            } = &requests[request];
            engine.select(slot).unwrap();
            let generation = Generation::begin((&mut engine, prompt, options.clone())).unwrap();
            *place = Some((request, generation));
        }

        let mut names = Vec::new();
        let mut together: Vec<(usize, &mut Generation)> = running
            .iter_mut()
            .enumerate()
            .filter_map(|(slot, running)| {
                let (request, generation) = running.as_mut()?;
                names.push((slot, *request));
                Some((slot, generation))
            })
            .collect();
        widest = widest.max(together.len());
        let results = Generation::step_together((&mut engine, &mut together));
        for ((slot, request), result) in names.into_iter().zip(results) {
            got[request].extend(result.unwrap().token);
            let is_done = running[slot]
                .as_ref()
                .is_some_and(|(_, generation)| generation.finish().is_some());
            if is_done {
                running[slot] = None;
            }
        }

        step += 1;
    }

    let counters = engine.expert_counters();
    println!("{step} windows of up to {widest} requests, {counters:?}");
    assert_eq!(widest, SLOTS);
    assert_eq!(counters.card.copies_started, 0, "not frozen");
    assert!(counters.host.evaluations > 0, "no expert on the CPU");
    for (index, (got, want)) in got.iter().zip(&want).enumerate() {
        assert_eq!(want.len(), requests[index].options.max_tokens);
        assert_eq!(got, want, "request {index}");
    }
}

/// A window that fails as a whole commits nothing and loses nobody.
#[test]
#[ignore = "needs a GPU and the pack"]
fn a_late_drive_fails_the_window_and_every_slot_goes_on() {
    let setup = setup();
    let mut config = Setup::config((SLOTS, ALL));
    let mut patient = setup.engine(&config);
    config.ngram.timeout = Duration::ZERO;
    let mut engine = setup.engine(&config);
    let mut late = 0;
    for slot in 0..SLOTS {
        for engine in [&mut patient, &mut engine] {
            engine.select(slot).unwrap();
            engine.begin_sequence().unwrap();
        }
    }

    for round in 0..20u32 {
        // Other tokens each round, so that their rows are not cached yet.
        let tokens: Vec<Vec<u32>> = (0..SLOTS as u32)
            .map(|slot| {
                (0..3)
                    .map(|row| 1000 + 97 * (round * 12 + slot * 3 + row))
                    .collect()
            })
            .collect();
        let segments: Vec<Segment<'_>> = tokens
            .iter()
            .enumerate()
            .map(|(slot, tokens)| greedy((slot, tokens, Choose::Last)))
            .collect();
        let read = |output: gravel_core::decode::BatchOutput| -> Vec<Vec<u32>> {
            output.segments.into_iter().map(Result::unwrap).collect()
        };
        let want = read(patient.window_batch(&segments).unwrap());
        let first = patient.logits(0).unwrap();
        patient.commit_batch(&[3; SLOTS]).unwrap();
        let mut tries = 0;
        let output = loop {
            match engine.window_batch(&segments) {
                Ok(output) => break output,
                Err(error) => {
                    assert!(matches!(error, DecodeError::Ngram(_)), "{error:?}");
                    assert!(engine.commit_batch(&[1; SLOTS]).is_err());
                    late += 1;
                    tries += 1;
                    assert!(tries < 100, "never in time");
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
        };
        assert_eq!(read(output), want, "round {round}");
        assert!(engine.logits(0).unwrap() == first, "round {round}: logits");
        engine.commit_batch(&[3; SLOTS]).unwrap();
        assert_eq!(engine.committed(), patient.committed());
    }

    println!("{late} windows were late");
    assert!(late > 0, "no window was late");
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn what_cannot_run_together_is_refused_and_changes_nothing() {
    let setup = setup();
    let mut engine = setup.engine(&EngineConfig {
        context: 20,
        ..Setup::config((2, ALL))
    });
    let tokens = [5u32; 16];
    for slot in 0..2 {
        engine.select(slot).unwrap();
        engine.begin_sequence().unwrap();
    }

    let part = |slot, rows| greedy((slot, &tokens[..rows], Choose::Last));
    let refused = |engine: &mut Engine, segments: &[Segment<'_>]| {
        engine.window_batch(segments).map(|_| ()).unwrap_err()
    };
    for segments in [&[part(0, 1), part(0, 1)][..], &[part(0, 1), part(2, 1)]] {
        let error = refused(&mut engine, segments);
        assert!(matches!(error, DecodeError::Misuse(_)), "{error}");
    }

    for segments in [&[][..], &[part(0, 9)], &[part(0, 1), part(1, 0)]] {
        let error = refused(&mut engine, segments);
        assert!(matches!(error, DecodeError::WindowSize { .. }), "{error}");
    }

    assert!(engine.select(2).is_err());
    // Slot 0 fills its context, and slot 1 goes on next to it.
    for _ in 0..2 {
        engine.window_batch(&[part(0, 8), part(1, 1)]).unwrap();
        engine.commit_batch(&[8, 1]).unwrap();
    }

    let error = refused(&mut engine, &[part(1, 1), part(0, 5)]);
    let full = DecodeError::ContextFull {
        needed: 21,
        context: 20,
    };
    assert_eq!(error.to_string(), full.to_string());
    engine.window_batch(&[part(1, 1), part(0, 4)]).unwrap();
    assert!(engine.commit_batch(&[1]).is_err());
    assert!(engine.commit_batch(&[2, 4]).is_err());
    engine.commit_batch(&[1, 4]).unwrap();
    assert_eq!(engine.committed(), 23);
    assert!(
        setup
            .engine(&Setup::config((1, ALL)))
            .window_batch(&[part(0, 1)])
            .is_err()
    );
}

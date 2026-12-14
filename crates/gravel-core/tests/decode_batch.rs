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
    HostWeights, PromptRequest, PromptSize, Segment, WindowRequest, open_card,
};
use gravel_core::experts::peer::PeerConfig;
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
    load((LAYERS, 0))
}

fn load((layers, snapshots): (usize, usize)) -> Setup {
    let context = open_card(0).unwrap();
    let pack = Pack::open(&models().join("qwen4-35b-a3b.gravel")).unwrap();
    let host = HostWeights::load(&HostRequest {
        pack: &pack,
        context: &context,
        keep_free: 2 << 30,
        threads: 4,
        layers,
        snapshots,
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

/// What each slot is told, and what it has to answer: the tokens, with the logits of each.
type Answers = Vec<Vec<(u32, Vec<u16>)>>;

/// The answers of each slot alone, from an engine with one sequence.
fn answers_alone((engine, prompts): (&mut Engine, &[&[u32]])) -> Answers {
    (0..SLOTS)
        .map(|slot| {
            let options = (settings()[slot], 99 + slot as u64);
            answer_alone((engine, prompts[slot], options))
        })
        .collect()
}

/// Runs all slots together and compares every token and its logits with those of each slot alone.
fn check_together((engine, prompts, want, setting): (&mut Engine, &[&[u32]], &Answers, &str)) {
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
        let uniforms: Vec<[f32; 1]> = active.iter().map(|slot| [dice[*slot].uniform()]).collect();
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
            let place = format!("{setting}, slot {slot}");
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

#[test]
#[ignore = "needs a GPU and the pack"]
fn sampled_answers_are_those_of_each_slot_alone_with_graphs_and_without() {
    let setup = setup();
    let texts = texts(8);
    let prompts: Vec<&[u32]> = (0..SLOTS).map(|slot| &texts[slot][..3 + slot]).collect();
    for slots in [ALL, FEW] {
        let want = {
            let mut engine = setup.engine(&Setup::config((1, slots)));
            answers_alone((&mut engine, &prompts))
        };
        let mut engine = setup.engine(&Setup::config((SLOTS, slots)));
        for with_graphs in [true, false] {
            if !with_graphs {
                engine.discard_graphs();
            }

            let setting = format!("{slots} expert slots, graphs {with_graphs}");
            check_together((&mut engine, &prompts, &want, &setting));
        }
    }
}

/// The experts of a window of several slots are split over two cards and the CPU. This needs both cards.
#[test]
#[ignore = "needs both GPUs and the pack"]
fn a_second_card_gives_a_batch_the_bits_that_it_gives_each_slot() {
    let setup = setup();
    let texts = texts(8);
    let prompts: Vec<&[u32]> = (0..SLOTS).map(|slot| &texts[slot][..3 + slot]).collect();
    let config = |sequences| EngineConfig {
        slots: None,
        peer: Some(PeerConfig {
            // The rest is in RAM.
            shares: Some("20,40".parse().unwrap()),
            // So that a busy machine does not move experts to the CPU.
            deadline: Duration::from_secs(1),
            ..PeerConfig::new(open_card(1).unwrap())
        }),
        ..Setup::config((sequences, ALL))
    };
    let want = {
        let mut engine = setup.engine(&config(1));
        answers_alone((&mut engine, &prompts))
    };
    let mut engine = setup.engine(&config(SLOTS));
    check_together((&mut engine, &prompts, &want, "two cards"));
    let counters = engine.expert_counters();
    let peer = counters.peer.unwrap();
    println!("{counters:?}");
    assert!(peer.evaluations > 1000, "the second card did little");
    assert!(counters.host.evaluations > 1000, "the CPU did little");
    assert_eq!((peer.deadline_misses, peer.is_lost), (0, false));
}

/// A prompt and the greedy tokens after it. Its passes go through the prompt path, its tail through a window.
struct Long {
    prompt: Vec<u32>,
    tokens: Vec<u32>,
}

/// Prompt tokens of a pass in the next test.
const PASS: usize = 512;

/// Runs some tokens of a prompt as a pass of the current slot.
fn pass(engine: &mut Engine, tokens: &[u32]) {
    let request = PromptRequest {
        tokens,
        choose: None,
    };
    engine.prompt(&request).unwrap();
}

/// A prompt through passes and its last tokens through a window, on an engine with one sequence.
fn long_alone((engine, prompt): (&mut Engine, &[u32])) -> Long {
    engine.begin_sequence().unwrap();
    let body = (prompt.len() - 1) / 8 * 8;
    for tokens in prompt[..body].chunks(PASS) {
        pass(engine, tokens);
    }

    let mut next = prompt[body..].to_vec();
    let tokens = (0..ANSWER)
        .map(|_| {
            let output = engine
                .window(&WindowRequest {
                    tokens: &next,
                    choose: Choose::Last,
                    sampling: Sampling::GREEDY,
                    uniforms: &[],
                })
                .unwrap();
            engine.commit(next.len()).unwrap();
            next.clone_from(&output.tokens);
            output.tokens[0]
        })
        .collect();
    Long {
        prompt: prompt.to_vec(),
        tokens,
    }
}

/// Passes run for one slot between windows of the others. Each slot must end as if it had been alone. The fifth layer is
/// there because its state depends on what attention in the fourth one gave.
#[test]
#[ignore = "needs a GPU and the pack"]
fn passes_of_one_slot_leave_the_others_alone() {
    const DEEP: usize = 5;
    let setup = load((DEEP, 0));
    let config = |sequences| EngineConfig {
        // Few, so that the passes stream experts in. The windows then need the CPU too.
        slots: Some(FEW),
        sequences,
        layers: DEEP,
        copies_per_window: 0,
        prompt: Some(PromptSize {
            chunk: 256,
            pass: PASS,
            ring: 256,
            shortest: 1,
            fp4: false,
        }),
        ..EngineConfig::new(4096)
    };
    let tokenizer = tokenizer();
    let text = tokenizer.encode_text(include_str!("../src/decode/engine.rs"));
    // The longest passes 2,048 tokens, from where attention selects groups.
    let prompts: Vec<&[u32]> = [(0, 700), (900, 2300), (3300, 40), (3400, 1111)]
        .iter()
        .map(|(start, length)| &text[*start..][..*length])
        .collect();
    let want: Vec<Long> = {
        let mut engine = setup.engine(&config(1));
        prompts
            .iter()
            .map(|prompt| long_alone((&mut engine, prompt)))
            .collect()
    };
    let mut engine = setup.engine(&config(SLOTS));
    for slot in 0..SLOTS {
        engine.select(slot).unwrap();
        engine.begin_sequence().unwrap();
    }

    let mut fed = [0; SLOTS];
    let mut got: Vec<Vec<u32>> = vec![Vec::new(); SLOTS];
    let mut mixed_after_passes = 0;
    while got.iter().any(|tokens| tokens.len() < ANSWER) {
        // One pass for each slot whose prompt is not through, then a window for all the others.
        let mut ready: Vec<(usize, Vec<u32>)> = Vec::new();
        let mut passes = 0;
        for (slot, long) in want.iter().enumerate() {
            let body = (long.prompt.len() - 1) / 8 * 8;
            if fed[slot] < body {
                engine.select(slot).unwrap();
                let rows = PASS.min(body - fed[slot]);
                pass(&mut engine, &long.prompt[fed[slot]..][..rows]);
                fed[slot] += rows;
                passes += 1;
                continue;
            }

            match got[slot].last() {
                None => ready.push((slot, long.prompt[body..].to_vec())),
                Some(_) if got[slot].len() == ANSWER => {}
                Some(last) => ready.push((slot, vec![*last])),
            }
        }

        if ready.is_empty() {
            continue;
        }

        let segments: Vec<Segment<'_>> = ready
            .iter()
            .map(|(slot, tokens)| greedy((*slot, tokens, Choose::Last)))
            .collect();
        let output = engine.window_batch(&segments).unwrap();
        let rows: Vec<usize> = ready.iter().map(|(_, tokens)| tokens.len()).collect();
        engine.commit_batch(&rows).unwrap();
        mixed_after_passes += usize::from(passes > 0);
        for ((slot, _), tokens) in ready.iter().zip(output.segments) {
            got[*slot].extend(tokens.unwrap());
        }
    }

    println!("{mixed_after_passes} windows between passes");
    assert!(mixed_after_passes >= 3);
    for (slot, long) in want.iter().enumerate() {
        assert_eq!(got[slot], long.tokens, "slot {slot}");
    }
}

/// A long prompt in slices, with windows of another slot in between, against the same prompt in whole passes: the state, the
/// snapshots and the tokens after it are the same.
#[test]
#[ignore = "needs a GPU and the pack"]
fn slices_of_a_pass_leave_the_bits_of_the_whole_pass() {
    const DEEP: usize = 5;
    let setup = load((DEEP, 6));
    let config = |sequences| EngineConfig {
        slots: Some(DEEP * 256),
        sequences,
        layers: DEEP,
        copies_per_window: 0,
        snapshots: 2,
        prompt: Some(PromptSize {
            chunk: 256,
            pass: 2048,
            ring: 256,
            shortest: 320,
            fp4: false,
        }),
        ..EngineConfig::new(4096)
    };
    let text = tokenizer().encode_text(include_str!("../src/decode/engine.rs"));
    let options = |max_tokens| GenerationOptions {
        sampling: Sampling {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
        },
        seed: 5,
        max_tokens,
        stop: Vec::new(),
        images: Arc::default(),
    };
    let rest = |engine: &mut Engine, generation: &mut Generation| -> Vec<u32> {
        std::iter::from_fn(|| generation.next_token(engine).unwrap()).collect()
    };
    // The second one is the first with other tokens near its end, so it starts from a snapshot.
    let first = text[..3400].to_vec();
    let mut second = text[..3400].to_vec();
    second[3395..].reverse();
    let mut whole = setup.engine(&config(1));
    let mut cut = setup.engine(&config(2));
    let mut neighbour = {
        let start = (&mut cut, &text[3500..3540], options(2000));
        Generation::start(start).unwrap()
    };
    neighbour.next_token(&mut cut).unwrap();
    for (prompt, reused) in [(&first, 0), (&second, 3392)] {
        let mut expected = Generation::start((&mut whole, &prompt[..], options(ANSWER))).unwrap();
        assert_eq!(expected.reused(), reused);
        cut.select(1).unwrap();
        let mut generation = Generation::begin((&mut cut, &prompt[..], options(ANSWER))).unwrap();
        assert_eq!(generation.reused(), reused);
        let mut parts = Vec::new();
        while generation.left() > 0 {
            cut.select(1).unwrap();
            parts.extend(generation.feed_part((&mut cut, true)).unwrap());
            cut.select(0).unwrap();
            neighbour.next_token(&mut cut).unwrap();
        }

        println!("reused {reused}, then {parts:?}");
        assert!(reused > 0 || parts.len() > 3, "{parts:?}");
        cut.select(1).unwrap();
        let same = whole.committed_state().unwrap() == cut.committed_state().unwrap();
        assert!(same, "the state after the prompt differs");
        assert_eq!(
            rest(&mut cut, &mut generation),
            rest(&mut whole, &mut expected)
        );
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
        (1700, 24, Sampling::GREEDY, 22),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, (length, max_tokens, sampling, arrives))| Request {
        prompt: all[index * 300..][..length].to_vec(),
        options: GenerationOptions {
            sampling,
            seed: 1000 + index as u64,
            max_tokens,
            stop: Vec::new(),
            images: Arc::default(),
        },
        arrives,
    })
    .collect()
}

/// The gate: with the placement frozen, the whole model gives every request the tokens that it gives it alone.
#[test]
#[ignore = "needs a GPU, the pack and 20 GB of free RAM"]
fn the_whole_model_answers_a_batch_as_it_answers_each_alone() {
    let setup = load((40, 0));
    let config = |sequences| EngineConfig {
        format: WeightFormat::Int8Rows,
        // As many as both engines have room for: the placement has to be the same.
        slots: Some(3000),
        sequences,
        copies_per_window: 0,
        prompt: Some(PromptSize {
            chunk: 512,
            pass: 4096,
            ring: 288,
            shortest: 320,
            fp4: false,
        }),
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
    let (mut step, mut widest, mut passes) = (0, 0, 0);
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

        // A slot whose prompt needs a pass gets a slice of it, and the others their window.
        let mut sliced = [false; SLOTS];
        for (slot, place) in running.iter_mut().enumerate() {
            if let Some((request, generation)) = place
                && generation.needs_pass(&engine)
            {
                engine.select(slot).unwrap();
                let fed = generation.feed_part((&mut engine, true)).unwrap();
                passes += usize::from(fed.is_some());
                // The pass that ends a prompt chooses its first token.
                if generation.left() == 0 {
                    got[*request].extend(generation.next_token(&mut engine).unwrap());
                }

                sliced[slot] = true;
            }
        }

        let mut names = Vec::new();
        let mut together: Vec<(usize, &mut Generation)> = running
            .iter_mut()
            .enumerate()
            .filter_map(|(slot, running)| {
                let (request, generation) = running.as_mut().filter(|_| !sliced[slot])?;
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
    println!("{step} windows of up to {widest} requests and {passes} slices, {counters:?}");
    assert!(passes > 1, "the long prompt was not cut");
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

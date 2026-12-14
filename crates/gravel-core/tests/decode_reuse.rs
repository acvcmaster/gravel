//! Prefix reuse, on the first five layers of the real model and on the 5070 only.
//!
//! `cargo test --release -p gravel-core --test decode_reuse -- --ignored --test-threads 1 --nocapture`
//!
//! Every expert of the layers is on the card, so bits depend only on how a prompt is cut. A start from the live state
//! or from a snapshot is compared bit for bit, in the committed state, the logits and the sampled tokens, with
//!
//! - a cold run of the same prompt, where that cuts it at the same places, and
//! - otherwise a sequence that was cut as this one was, but never went back.
//!
//! See `docs/spec/prefix-reuse.md`.

#![allow(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::expect_used,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    missing_docs,
    clippy::missing_docs_in_private_items,
    reason = "integration test"
)]

mod decode_support;

use decode_support::{distance, models, tokenizer};
use gravel_core::decode::{
    Choose, DecodeError, Engine, EngineConfig, Finish, Generation, GenerationOptions, HostRequest,
    HostWeights, PromptRequest, PromptSize, WINDOW_ROWS, WindowRequest, open_card,
};
use gravel_kernels::head::Sampling;
use gravel_model::pack::Pack;
use gravel_sys::cuda::Context;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// One more than the first attention layer. That is the only part seen so far whose bits depend on the number of rows
/// that run together, and without a layer after it nothing that stays would show a wrong cut.
const LAYERS: usize = 5;
/// Slots for every expert of the layers, so that no window needs the CPU.
const ALL: usize = LAYERS * 256 + 64;
/// Enough that no test loses one that it needs.
const SNAPSHOTS: usize = 8;
/// Tokens to generate after each prompt.
const NEW: usize = 12;
const SIZE: PromptSize = PromptSize {
    chunk: 32,
    pass: 128,
    ring: 256,
    shortest: 40,
    fp4: false,
};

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
    fn engine(&self, change: impl FnOnce(&mut EngineConfig)) -> Engine {
        let mut config = EngineConfig {
            slots: Some(ALL),
            layers: LAYERS,
            prompt: Some(SIZE),
            snapshots: SNAPSHOTS,
            ..EngineConfig::new(4096)
        };
        change(&mut config);
        Engine::load((&self.context, &self.pack, &self.host, &config)).unwrap()
    }
}

/// Tokens of a real text.
fn text(count: usize) -> Vec<u32> {
    let text = include_str!("../../../docs/spec/text-decoder.md");
    tokenizer().encode_text(text)[..count].to_vec()
}

/// Tokens of another text, which starts with another token.
fn other(count: usize) -> Vec<u32> {
    let text = include_str!("../../../docs/plan.md");
    let tokens = tokenizer().encode_text(text)[1..=count].to_vec();
    assert_ne!(tokens[0], self::text(1)[0]);
    tokens
}

/// Two pieces, one after the other.
fn join((first, second): (&[u32], &[u32])) -> Vec<u32> {
    [first, second].concat()
}

fn options(max_tokens: usize) -> GenerationOptions {
    GenerationOptions {
        sampling: Sampling {
            temperature: 0.9,
            top_k: 50,
            top_p: 0.95,
        },
        seed: 7,
        max_tokens,
        stop: Vec::new(),
        images: std::sync::Arc::default(),
    }
}

/// Everything of a run that has to be equal.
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

impl Trace {
    /// Compares the bits of two runs.
    fn check(&self, (want, what): (&Self, &str)) {
        println!(
            "{what}: {} tokens reused, compared with a run that reused {}",
            self.reused, want.reused
        );
        assert!(
            self.states[0] == want.states[0],
            "{what}: the prompt's state"
        );
        for (index, (ours, theirs)) in self.logits.iter().zip(&want.logits).enumerate() {
            assert!(ours == theirs, "{what}: the logits of token {index}");
        }

        assert_eq!(self.tokens, want.tokens, "{what}");
        assert!(self.states[1] == want.states[1], "{what}: the last state");
    }
}

/// Generates [`NEW`] tokens after a prompt, with whatever can be reused.
fn run((engine, prompt): (&mut Engine, &[u32])) -> Trace {
    let mut generation = Generation::start((engine, prompt, options(NEW))).unwrap();
    let state = engine.committed_state().unwrap();
    let (mut tokens, mut logits) = (Vec::new(), Vec::new());
    while let Some(token) = generation.next_token(engine).unwrap() {
        tokens.push(token);
        logits.push(engine.logits(0).unwrap());
    }

    assert_eq!(tokens.len(), NEW);
    assert_eq!(engine.position(), prompt.len() + NEW - 1);
    assert_eq!(engine.expert_counters().host.evaluations, 0, "a miss");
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

/// Runs tokens without choosing any, as passes and windows of these sizes. It is how the tests write down the cuts
/// that they expect.
fn feed((engine, tokens, cuts): (&mut Engine, &[u32], &[usize])) {
    let mut at = 0;
    for rows in cuts {
        let tokens = &tokens[at..at + rows];
        at += rows;
        if *rows > WINDOW_ROWS {
            let request = PromptRequest {
                tokens,
                choose: None,
            };
            engine.prompt(&request).unwrap();
            continue;
        }

        let request = WindowRequest {
            tokens,
            choose: Choose::None,
            sampling: Sampling::GREEDY,
            uniforms: &[],
        };
        engine.window(&request).unwrap();
        engine.commit(*rows).unwrap();
    }

    assert_eq!(at, tokens.len());
}

/// The run of a prompt after its first tokens were fed with these cuts, without going back.
fn uninterrupted((engine, prompt, cuts): (&mut Engine, &[u32], &[usize])) -> Trace {
    engine.begin_sequence().unwrap();
    let fed = cuts.iter().sum();
    feed((engine, &prompt[..fed], cuts));
    let trace = run((engine, prompt));
    assert_eq!(trace.reused, fed);
    trace
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn continues_after_an_answer() {
    let setup = setup();
    let mut engine = setup.engine(|_| {});
    // Short enough for windows alone. They give the same bits for any number of rows, so this is also what a cold
    // run gives.
    let question = text(16);
    engine.begin_sequence().unwrap();
    let answer = run((&mut engine, &question)).tokens;
    let committed = join((&question, &answer[..NEW - 1]));
    let next = join((&committed, &text(30)[20..]));
    let warm = run((&mut engine, &next));
    assert_eq!(warm.reused, committed.len());
    warm.check((
        &cold((&mut engine, &next)),
        "after a short answer, against cold",
    ));

    // With a pass, a cold run of the next prompt would cut the answer into chunks. What holds is that it is the
    // sequence that ran on.
    let question = text(300);
    engine.begin_sequence().unwrap();
    let answer = run((&mut engine, &question)).tokens;
    let committed = join((&question, &answer[..NEW - 1]));
    let next = join((&committed, &other(100)));
    let warm = run((&mut engine, &next));
    assert_eq!(warm.reused, committed.len());
    let cuts = [&[128, 128, 36, 8][..], &[1; NEW - 1]].concat();
    let want = uninterrupted((&mut engine, &next, &cuts));
    warm.check((&want, "after a long answer, against running on"));
    let want = cold((&mut engine, &next));
    println!(
        "after a long answer, against cold: the state is {}equal",
        if warm.states[0] == want.states[0] {
            ""
        } else {
            "not "
        }
    );
}

/// How far a second turn is from a cold run of the same tokens, with the sizes that the server uses. It is no check:
/// the two cut the answer differently, and sums in the kernels depend on the number of rows.
#[test]
#[ignore = "needs a GPU and the pack"]
fn reports_the_distance_to_a_cold_run() {
    let setup = setup();
    for (chunk, length) in [(32, 600), (128, 600), (512, 600), (512, 2500)] {
        let size = PromptSize {
            chunk,
            pass: 4096,
            ring: 288,
            shortest: 320,
            fp4: false,
        };
        let mut engine = setup.engine(|config| config.prompt = Some(size));
        let question = text(length);
        let answer = cold((&mut engine, &question)).tokens;
        let next = join((&join((&question, &answer[..NEW - 1])), &other(100)));
        let warm = run((&mut engine, &next));
        assert_eq!(warm.reused, length + NEW - 1);
        let want = cold((&mut engine, &next));
        let (error, differing) = distance((&warm.logits[0], &want.logits[0]));
        println!(
            "chunks of {chunk} after {length} tokens: the state is {}equal, the first logits differ by {error:.2e} in \
             {differing:.3} of the values, the same tokens: {}",
            if warm.states[0] == want.states[0] {
                ""
            } else {
                "not "
            },
            warm.tokens == want.tokens
        );
    }
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn gives_the_bits_of_a_cold_run_after_whole_passes() {
    let setup = setup();
    let mut engine = setup.engine(|_| {});
    let first = text(600);
    let diverging = |at: usize| join((&first[..at], &other(200)));
    for (name, prompt, reused) in [
        ("in the middle", diverging(300), 256),
        ("at a snapshot", diverging(256), 256),
        ("before it", diverging(255), 128),
        ("in the first pass", diverging(100), 0),
        ("in the first token", diverging(0), 0),
        ("shorter", first[..200].to_vec(), 128),
        ("shorter, to a snapshot", first[..256].to_vec(), 128),
        ("equal", first.clone(), 592),
        (
            "equal up to its last token",
            join((&first[..599], &[5])),
            592,
        ),
        ("equal and then longer", join((&first, &other(300))), 592),
    ] {
        cold((&mut engine, &first));
        let warm = run((&mut engine, &prompt));
        assert_eq!(warm.reused, reused, "{name}");
        // The prompt's own last cut, at 592, is in no longer prompt's cold run.
        if name != "equal and then longer" {
            warm.check((&cold((&mut engine, &prompt)), name));
            continue;
        }

        let cuts = [128, 128, 128, 128, 80];
        warm.check((&uninterrupted((&mut engine, &prompt, &cuts)), name));
    }
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn goes_back_to_the_question_if_the_answer_comes_back_changed() {
    let setup = setup();
    let mut engine = setup.engine(|_| {});
    let question = text(300);
    engine.begin_sequence().unwrap();
    let answer = run((&mut engine, &question)).tokens;
    for same in [0, 1, NEW - 2] {
        let changed = join((&answer[..same], &other(70)));
        assert_ne!(answer[same], changed[same]);
        let next = join((&question, &changed));
        let warm = run((&mut engine, &next));
        assert_eq!(warm.reused, 292, "{same}");
        // The snapshot is found again after each of them.
        let want = uninterrupted((&mut engine, &next, &[128, 128, 36]));
        warm.check((&want, "changed inside the answer"));
        engine.begin_sequence().unwrap();
        assert_eq!(run((&mut engine, &question)).tokens, answer);
    }
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn restores_one_snapshot_any_number_of_times() {
    let setup = setup();
    let mut engine = setup.engine(|_| {});
    let first = text(600);
    // They have nothing in common after the snapshot, or each could start from one of the last.
    let others = other(260);
    let prompts = [0..150, 150..170, 170..260].map(|part| join((&first[..256], &others[part])));
    let want = prompts.each_ref().map(|prompt| cold((&mut engine, prompt)));
    cold((&mut engine, &first));
    for round in 0..3 {
        for (prompt, want) in prompts.iter().zip(&want) {
            let warm = run((&mut engine, prompt));
            assert_eq!(warm.reused, 256);
            warm.check((want, &format!("round {round}")));
        }
    }
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn forgets_what_another_sequence_overwrote() {
    let setup = setup();
    let mut engine = setup.engine(|_| {});
    let first = text(600);
    let want = cold((&mut engine, &first));
    // Nothing in common: the snapshots of the first are gone, even at positions that the other does not reach.
    run((&mut engine, &other(60)));
    let again = run((&mut engine, &first));
    assert_eq!(again.reused, 0);
    again.check((&want, "after an unrelated prompt"));

    // With a start in common, that much is left. 592 and 512 belong to cells that were overwritten.
    run((&mut engine, &join((&first[..300], &other(30)))));
    let again = run((&mut engine, &first));
    assert_eq!(again.reused, 256);
    again.check((&want, "after a prompt with the same start"));

    // A longer one with the same start passes the positions of the first's snapshots, which must not come back.
    let second = join((&first[..300], &other(400)));
    run((&mut engine, &second));
    let third = join((&second[..600], &first[..50]));
    let warm = run((&mut engine, &third));
    assert_eq!(warm.reused, 512);
    warm.check((
        &cold((&mut engine, &third)),
        "where the first's snapshots were",
    ));
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn reuses_what_a_cancelled_request_left() {
    let setup = setup();
    let mut engine = setup.engine(|_| {});
    let prompt = text(600);
    let want = cold((&mut engine, &prompt));

    // Given up in the middle of the prompt.
    engine.begin_sequence().unwrap();
    let mut given_up = Generation::begin((&mut engine, &prompt, options(NEW))).unwrap();
    assert_eq!(given_up.feed(&mut engine).unwrap(), Some(128));
    assert_eq!(given_up.feed(&mut engine).unwrap(), Some(128));
    let again = run((&mut engine, &prompt));
    assert_eq!(again.reused, 256);
    again.check((&want, "cancelled in the prompt"));
    let error = given_up.feed(&mut engine).unwrap_err();
    assert!(matches!(error, DecodeError::Misuse(_)), "{error}");

    // Given up in the middle of the answer, which then comes back in part.
    engine.begin_sequence().unwrap();
    let mut given_up = Generation::start((&mut engine, &prompt, options(NEW))).unwrap();
    for token in &want.tokens[..5] {
        assert_eq!(given_up.next_token(&mut engine).unwrap(), Some(*token));
    }

    drop(given_up);
    let next = join((&join((&prompt, &want.tokens[..5])), &other(20)));
    let warm = run((&mut engine, &next));
    // The last of the 5 was never run.
    assert_eq!(warm.reused, 604);
    let cuts = [128, 128, 128, 128, 80, 8, 1, 1, 1, 1];
    let want = uninterrupted((&mut engine, &next, &cuts));
    warm.check((&want, "cancelled in the answer"));
}

/// A position that is no multiple of 4 needs raw indexer keys that the ring has lost 2,048 tokens later.
#[test]
#[ignore = "needs a GPU and the pack"]
fn goes_back_further_than_the_ring_of_raw_keys() {
    let setup = setup();
    // Few passes, so that the first snapshot is not given up for later ones.
    let mut engine = setup.engine(|config| config.prompt = Some(PromptSize { pass: 1024, ..SIZE }));
    let whole = other(3600);
    for length in [509, 510, 511] {
        let question = &whole[..length];
        cold((&mut engine, question));
        // 2,500 tokens in one answer, from where the question's last window began.
        let long = join((question, &text(2500)));
        assert_eq!(run((&mut engine, &long)).reused, length - 8);
        let next = join((question, &whole[1000..3400]));
        let warm = run((&mut engine, &next));
        assert_eq!(warm.reused, length - 8);
        let want = uninterrupted((&mut engine, &next, &[length - 8]));
        warm.check((&want, &format!("from {}", length - 8)));
    }
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn never_reuses_a_lost_sequence() {
    let setup = setup();
    // No time to wait for the drive, so a prompt fails unless its n-gram rows are cached.
    let mut engine = setup.engine(|config| config.ngram.timeout = Duration::ZERO);
    let prompt = text(200);
    let deadline = Instant::now() + Duration::from_secs(60);
    let warm = loop {
        assert!(Instant::now() < deadline, "the rows never became ready");
        let mut generation = Generation::begin((&mut engine, &prompt, options(1))).unwrap();
        let fed = loop {
            match generation.feed(&mut engine) {
                Ok(Some(_)) => {}
                Ok(None) => break true,
                Err(_) => break false,
            }
        };
        // Failures on the way are the same case: whatever came before them is not reused.
        if fed {
            break engine.position();
        }

        let after = Generation::begin((&mut engine, &prompt, options(1))).unwrap();
        assert_eq!(after.reused(), 0);
        // The reads that came too late still land in the cache, so each round gets further.
        std::thread::sleep(Duration::from_millis(5));
        engine.prefetch(&[]).unwrap();
    };
    assert_eq!(warm, prompt.len());

    // The same tokens and then new ones, whose rows are late. It fails in a pass, with layers at different places.
    let late = join((
        &prompt,
        &(0..120)
            .map(|token| 10_000 + 97 * token)
            .collect::<Vec<u32>>(),
    ));
    let mut generation = Generation::begin((&mut engine, &late, options(1))).unwrap();
    assert_eq!(generation.reused(), 200);
    let error = loop {
        match generation.feed(&mut engine) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("the drive was in time"),
            Err(error) => break error,
        }
    };
    assert!(matches!(error, DecodeError::Ngram(_)), "{error:?}");
    assert!(engine.take_snapshot().is_err());
    let after = Generation::begin((&mut engine, &prompt, options(1))).unwrap();
    assert_eq!((after.reused(), engine.position()), (0, 0));
}

/// Reused tokens take cells like any others, so a continued sequence ends where a cold one does.
#[test]
#[ignore = "needs a GPU and the pack"]
fn never_passes_the_context() {
    const CONTEXT: usize = 200;
    let setup = setup();
    let mut engine = setup.engine(|config| config.context = CONTEXT);
    let prompt = text(CONTEXT);
    cold((&mut engine, &prompt[..180]));
    for (length, reused) in [(CONTEXT, 172), (CONTEXT, 196), (CONTEXT - 3, 196)] {
        // More tokens than fit: 1 more than the free cells, because the last one is never run.
        let request = (&mut engine, &prompt[..length], options(100));
        let mut generation = Generation::start(request).unwrap();
        assert_eq!(generation.reused(), reused);
        let mut generated = 0;
        let error = loop {
            match generation.next_token(&mut engine) {
                Ok(token) => generated += usize::from(token.is_some()),
                Err(error) => break error,
            }
        };
        assert!(
            matches!(
                error,
                DecodeError::ContextFull { needed, context: CONTEXT } if needed == CONTEXT + 1
            ),
            "{error}"
        );
        assert_eq!(generated, CONTEXT - length + 1);
        assert_eq!(engine.position(), CONTEXT);
        assert_eq!(generation.finish(), None::<Finish>);
    }

    // A prompt over the context is refused, and what is committed stays usable.
    let long = text(CONTEXT + 1);
    let error = Generation::begin((&mut engine, &long, options(1))).unwrap_err();
    assert!(
        matches!(error, DecodeError::ContextFull { needed, .. } if needed == CONTEXT + 1),
        "{error}"
    );
    let again = Generation::begin((&mut engine, &prompt, options(1))).unwrap();
    assert!(again.reused() > 0);
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn starts_cold_every_time_if_it_is_off_and_refuses_more_than_was_planned() {
    let setup = setup();
    {
        let mut engine = setup.engine(|config| config.snapshots = 0);
        let prompt = text(300);
        let first = run((&mut engine, &prompt));
        let again = run((&mut engine, &prompt));
        assert_eq!((first.reused, again.reused), (0, 0));
        again.check((&first, "without reuse"));
    }

    let config = EngineConfig {
        slots: Some(ALL),
        layers: LAYERS,
        snapshots: 2 * SNAPSHOTS,
        ..EngineConfig::new(1024)
    };
    let refused = Engine::load((&setup.context, &setup.pack, &setup.host, &config));
    assert!(matches!(refused.err(), Some(DecodeError::Pin(_))));
}

//! Several requests at once over an engine that repeats each prompt: admission, sharing of the time, cancellation and
//! failure, without a card.

#![allow(clippy::unwrap_used, reason = "a test should panic on failure")]

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gravel_core::backend::{EngineBackend, Runner, Step};
use gravel_core::decode::{DecodeError, Finish, GenerationOptions};
use gravel_core::vision::PromptImages;
use gravel_metrics::Registry;
use gravel_server::{
    Backend, BackendError, BackendEvent, CancelToken, CompletionRequest, FinishReason, Sampling,
};
use gravel_tokenizer::{Tokenizer, TokenizerAssets, ids};

/// The context of the engine.
const CONTEXT: usize = 4096;
/// Rows of a window.
const ROWS: usize = 16;
/// Rows of one slot in it.
const SEGMENT: usize = 8;
/// Prompt tokens that make a pass worthwhile.
const SHORTEST: usize = 100;
/// Tokens of a pass, alone and while others wait.
const PASS: (usize, usize) = (400, 100);
/// How long a test waits for something that should happen at once.
const PATIENCE: Duration = Duration::from_secs(20);

/// A piece of work that the engine was asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Work {
    /// A sequence in a slot, and how many tokens it reuses.
    Begin(usize, usize),
    /// A pass for a slot, and whether others waited.
    Pass(usize, bool),
    /// A window with the rows that each slot got.
    Window(Vec<(usize, usize)>),
}

/// How the engine behaves.
#[derive(Clone, Copy, Debug)]
struct Manner {
    /// Its slots.
    slots: usize,
    /// How long a pass takes.
    pass: Duration,
    /// How long a window takes.
    window: Duration,
}

/// One slot's sequence. The answer is the prompt, then the end of the turn.
struct Line {
    /// The prompt.
    prompt: Vec<u32>,
    /// The options.
    options: GenerationOptions,
    /// Prompt tokens fed.
    fed: usize,
    /// Tokens generated.
    told: usize,
    /// Why it ended.
    finish: Option<Finish>,
}

/// An engine that repeats what it is told, unless the prompt has the token that breaks it.
struct Echo {
    /// How it behaves.
    manner: Manner,
    /// The slots.
    lines: Vec<Option<Line>>,
    /// The last prompt of each slot.
    last: Vec<Vec<u32>>,
    /// The token that makes a sequence fail after two tokens.
    poison: u32,
    /// What it did.
    log: Arc<Mutex<Vec<Work>>>,
}

impl Echo {
    /// The sequence of a slot that has one.
    fn line(&mut self, slot: usize) -> &mut Line {
        self.lines[slot].as_mut().unwrap()
    }

    /// What a slot gets once its prompt tokens were fed.
    fn tell(&mut self, (slot, fed, rows): (usize, usize, usize)) -> Result<Step, DecodeError> {
        let poison = self.poison;
        let line = self.line(slot);
        line.fed += fed;
        let is_ready = rows > 0 && line.fed == line.prompt.len();
        if !is_ready {
            return Ok(Step {
                rows,
                fed,
                token: None,
            });
        }

        assert!(line.finish.is_none(), "a finished slot was run");
        if line.told == 2 && line.prompt.contains(&poison) {
            return Err(DecodeError::NotFinite {
                row: 0,
                position: line.fed + line.told,
            });
        }

        let token = line.prompt.get(line.told).copied().unwrap_or(ids::IM_END);
        line.told += 1;
        line.finish = match () {
            () if line.options.stop.contains(&token) => Some(Finish::Stop),
            () if line.told == line.options.max_tokens => Some(Finish::Length),
            () => None,
        };
        Ok(Step {
            rows,
            fed,
            token: Some(token),
        })
    }
}

impl Runner for Echo {
    fn slots(&self) -> usize {
        self.manner.slots
    }

    fn reusable(&self, (slot, prompt, _): (usize, &[u32], &PromptImages)) -> usize {
        let last = &self.last[slot];
        if prompt.len() > last.len() && prompt.starts_with(last) {
            return last.len();
        }

        0
    }

    fn begin(
        &mut self,
        (slot, prompt, options): (usize, &[u32], GenerationOptions),
    ) -> Result<usize, DecodeError> {
        assert!(self.lines[slot].is_none(), "slot {slot} is in use");
        let reused = self.reusable((slot, prompt, &options.images));
        self.log.lock().unwrap().push(Work::Begin(slot, reused));
        self.last[slot] = prompt.to_vec();
        self.lines[slot] = Some(Line {
            prompt: prompt.to_vec(),
            options,
            fed: reused,
            told: 0,
            finish: None,
        });
        Ok(reused)
    }

    fn needs_pass(&self, slot: usize) -> bool {
        self.lines[slot]
            .as_ref()
            .is_some_and(|line| line.prompt.len() - line.fed >= SHORTEST)
    }

    fn pass(&mut self, (slot, others_wait): (usize, bool)) -> Result<Step, DecodeError> {
        assert!(self.needs_pass(slot));
        std::thread::sleep(self.manner.pass);
        self.log.lock().unwrap().push(Work::Pass(slot, others_wait));
        let line = self.line(slot);
        let most = if others_wait { PASS.1 } else { PASS.0 };
        let fed = most.min(line.prompt.len() - line.fed);
        self.tell((slot, fed, fed))
    }

    fn step(&mut self, slots: &[usize]) -> Vec<Result<Step, DecodeError>> {
        assert!(!slots.is_empty(), "an empty window");
        assert!(slots.iter().all(|slot| !self.needs_pass(*slot)));
        std::thread::sleep(self.manner.window);
        let left: Vec<usize> = slots
            .iter()
            .map(|slot| {
                let line = self.line(*slot);
                line.prompt.len() - line.fed
            })
            .collect();
        let mut room = ROWS - left.iter().filter(|left| **left == 0).count();
        let shares: Vec<(usize, usize)> = slots
            .iter()
            .zip(&left)
            .map(|(slot, left)| {
                let fed = (*left).min(SEGMENT).min(room);
                room -= fed;
                (*slot, if *left == 0 { 1 } else { fed })
            })
            .collect();
        self.log.lock().unwrap().push(Work::Window(shares.clone()));
        shares
            .into_iter()
            .zip(left)
            .map(|((slot, rows), left)| self.tell((slot, rows.min(left), rows)))
            .collect()
    }

    fn force(&mut self, _forced: (usize, u32)) {}

    fn replace(&mut self, _replaced: (usize, u32)) {}

    fn finish(&self, slot: usize) -> Option<Finish> {
        self.lines[slot].as_ref().and_then(|line| line.finish)
    }

    fn end(&mut self, slot: usize) {
        self.lines[slot] = None;
    }

    fn publish(&mut self, _metrics: &Registry) {}
}

/// Loads the tokenizer on the fixtures' vocabulary.
fn tokenizer() -> Arc<Tokenizer> {
    let read = |name: &str| {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../gravel-tokenizer/tests/fixtures")
            .join(name);
        std::fs::read(path).unwrap()
    };
    let (vocab, config) = (read("mini_vocab.tiktoken"), read("tokenizer_config.json"));
    let assets = TokenizerAssets {
        tiktoken_model: &vocab,
        tokenizer_config: &config,
    };
    Arc::new(Tokenizer::load_subset(assets).unwrap())
}

/// The word that breaks a sequence.
const POISON: &str = "!";

/// A backend over the engine, and what it did.
struct Bench {
    /// The backend.
    backend: EngineBackend,
    /// The engine's work.
    log: Arc<Mutex<Vec<Work>>>,
    /// The metrics.
    metrics: Arc<Registry>,
}

impl Bench {
    /// Starts one.
    fn new(manner: Manner) -> Self {
        let tokenizer = tokenizer();
        let log = Arc::new(Mutex::new(Vec::new()));
        let echo = Echo {
            manner,
            lines: (0..manner.slots).map(|_| None).collect(),
            last: vec![Vec::new(); manner.slots],
            poison: tokenizer.encode_text(POISON)[0],
            log: Arc::clone(&log),
        };
        let metrics = Arc::new(Registry::new());
        let backend =
            EngineBackend::with_runner((tokenizer, Arc::clone(&metrics)), || Ok((echo, CONTEXT)))
                .unwrap();
        Self {
            backend,
            log,
            metrics,
        }
    }

    /// What the engine did so far.
    fn log(&self) -> Vec<Work> {
        self.log.lock().unwrap().clone()
    }

    /// The slots in use.
    fn active(&self) -> i64 {
        self.metrics.pipeline.slots_active.get()
    }

    /// Waits until no slot is in use.
    fn wait_until_idle(&self) {
        let deadline = Instant::now() + PATIENCE;
        while self.active() != 0 {
            assert!(Instant::now() < deadline, "slots stay in use");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

/// A request to continue a text.
fn request((prompt, max_tokens): (&str, Option<u32>)) -> CompletionRequest {
    CompletionRequest {
        prompt: prompt.to_owned(),
        sampling: Sampling::default(),
        stop: Vec::new(),
        max_tokens,
        stream: true,
        cancel: CancelToken::new(),
    }
}

/// A text of so many words, which differs with the number.
fn text((number, words): (usize, usize)) -> String {
    (0..words)
        .flat_map(|word| {
            let letter = u8::try_from((number * 7 + word * 5) % 26).unwrap();
            [' ', char::from(b'a' + letter)]
        })
        .collect()
}

/// The text of an answer and how it ended.
fn told(
    events: impl Iterator<Item = BackendEvent>,
) -> (String, Option<Result<FinishReason, BackendError>>) {
    let (mut text, mut end) = (String::new(), None);
    for event in events {
        match event {
            BackendEvent::TextDelta(delta) => text.push_str(&delta),
            BackendEvent::Finish(reason) => end = Some(Ok(reason)),
            BackendEvent::Error(error) => end = Some(Err(error)),
            _ => {}
        }
    }

    (text, end)
}

/// Times for tests that do not depend on them.
const QUICK: Duration = Duration::from_micros(200);

#[test]
fn requests_share_windows_and_a_late_one_joins() {
    let bench = Bench::new(Manner {
        slots: 3,
        pass: QUICK,
        window: Duration::from_millis(2),
    });
    let texts: Vec<String> = (0..3).map(|number| text((number, 40 + number))).collect();
    let first = bench.backend.complete(request((&texts[0], None))).unwrap();
    let mut first = first.peekable();
    // The first answer is under way before the others arrive.
    while !matches!(first.peek(), Some(BackendEvent::TextDelta(_))) {
        first.next();
    }

    let others: Vec<_> = texts[1..]
        .iter()
        .map(|text| bench.backend.complete(request((text, None))).unwrap())
        .collect();
    for (stream, text) in others.into_iter().zip(&texts[1..]) {
        let (answer, end) = told(stream);
        assert_eq!(answer, *text);
        assert!(matches!(end, Some(Ok(FinishReason::Stop))), "{end:?}");
    }

    assert_eq!(told(first).0, texts[0]);
    bench.wait_until_idle();
    let widest = bench
        .log()
        .iter()
        .map(|work| match work {
            Work::Window(shares) => shares.len(),
            Work::Pass(..) | Work::Begin(..) => 0,
        })
        .max();
    assert_eq!(widest, Some(3));
}

#[test]
fn decoding_goes_on_between_the_passes_of_a_long_prompt() {
    let bench = Bench::new(Manner {
        slots: 2,
        pass: Duration::from_millis(40),
        window: Duration::from_millis(2),
    });
    let (short, long) = (text((0, 90)), text((1, 1000)));
    let short_stream = bench.backend.complete(request((&short, None))).unwrap();
    let mut short_stream = short_stream.peekable();
    while !matches!(short_stream.peek(), Some(BackendEvent::TextDelta(_))) {
        short_stream.next();
    }

    let long_stream = bench.backend.complete(request((&long, Some(2)))).unwrap();
    assert_eq!(told(short_stream).0, short);
    let (_, end) = told(long_stream);
    assert!(matches!(end, Some(Ok(FinishReason::Length))), "{end:?}");
    let works = bench.log();
    // Windows between two passes, as long as the first answer goes on.
    let mut runs = vec![0];
    for work in &works {
        match work {
            Work::Pass(_, true) => runs.push(0),
            Work::Pass(_, false) => break,
            Work::Begin(..) => {}
            Work::Window(_) => *runs.last_mut().unwrap() += 1,
        }
    }

    // A pass takes 40 ms and a window at least 2, so at most 20 windows make up for it. A busy machine makes windows
    // slower, so the test asks for a few only.
    assert!(
        runs.len() > 3,
        "few passes while the other decoded: {works:?}"
    );
    let between = &runs[1..runs.len() - 1];
    assert!(
        between.iter().all(|windows| (3..=20).contains(windows)),
        "{runs:?}"
    );
    // Alone, the rest of the prompt runs in whole passes.
    assert!(works.contains(&Work::Pass(1, false)), "{works:?}");
}

#[test]
fn the_time_of_a_prompt_leaves_out_the_turns_of_others() {
    let (pass, window) = (Duration::from_millis(40), Duration::from_millis(2));
    let bench = Bench::new(Manner {
        slots: 2,
        pass,
        window,
    });
    let (short, long) = (text((0, 90)), text((1, 1000)));
    let short_stream = bench.backend.complete(request((&short, None))).unwrap();
    let mut short_stream = short_stream.peekable();
    while !matches!(short_stream.peek(), Some(BackendEvent::TextDelta(_))) {
        short_stream.next();
    }

    let start = Instant::now();
    let long_stream = bench.backend.complete(request((&long, Some(1)))).unwrap();
    let reader = std::thread::spawn(move || told(short_stream));
    let times: Vec<_> = long_stream
        .filter_map(|event| match event {
            BackendEvent::Usage(usage) => Some(usage.prompt_time),
            _ => None,
        })
        .collect();
    let wall = start.elapsed();
    reader.join().unwrap();
    assert_eq!(times[0], None, "nothing has run yet");
    let time = times.last().copied().flatten().unwrap();
    let works = bench.log();
    let begun = works.iter().position(|work| *work == Work::Begin(1, 0));
    let ended = works.iter().rposition(|work| match work {
        Work::Pass(slot, _) => *slot == 1,
        Work::Window(shares) => shares.iter().any(|(slot, _)| *slot == 1),
        Work::Begin(..) => false,
    });
    let (mut own, mut others) = (Duration::ZERO, Duration::ZERO);
    for work in &works[begun.unwrap()..=ended.unwrap()] {
        match work {
            Work::Pass(..) => own += pass,
            Work::Window(shares) if shares.iter().any(|(slot, _)| *slot == 1) => own += window,
            Work::Window(_) => others += window,
            Work::Begin(..) => {}
        }
    }

    assert!(others > window * 10, "the other one hardly ran: {works:?}");
    assert!(time >= own, "{time:?} for work of {own:?}");
    assert!(time + others <= wall, "{time:?} and {others:?} in {wall:?}");
}

#[test]
fn the_time_of_a_prompt_leaves_out_windows_without_room_for_it() {
    let window = Duration::from_millis(5);
    let bench = Bench::new(Manner {
        slots: 4,
        pass: QUICK,
        window,
    });
    let start = Instant::now();
    let readers: Vec<_> = (0..4)
        .map(|number| {
            let prompt = text((number, 90));
            let stream = bench.backend.complete(request((&prompt, Some(1)))).unwrap();
            std::thread::spawn(move || {
                let last = stream
                    .filter_map(|event| match event {
                        BackendEvent::Usage(usage) => usage.prompt_time,
                        _ => None,
                    })
                    .last();
                (last.unwrap(), start.elapsed())
            })
        })
        .collect();
    let told: Vec<_> = readers
        .into_iter()
        .map(|reader| reader.join().unwrap())
        .collect();
    // A window has room for two of the four prompts, so the others' windows are a good part of the whole time.
    let without: u32 = bench
        .log()
        .iter()
        .map(|work| match work {
            Work::Window(shares) => shares.iter().map(|(_, rows)| u32::from(*rows == 0)).sum(),
            Work::Pass(..) | Work::Begin(..) => 0,
        })
        .sum();
    assert!(without > 10, "{:?}", bench.log());
    let (times, walls) = told
        .iter()
        .fold((Duration::ZERO, Duration::ZERO), |sums, (time, wall)| {
            (sums.0 + *time, sums.1 + *wall)
        });
    assert!(times + window * without <= walls, "{told:?}, {without}");
}

#[test]
fn long_prompts_take_turns() {
    let bench = Bench::new(Manner {
        slots: 3,
        pass: Duration::from_millis(3),
        window: QUICK,
    });
    let streams: Vec<_> = (0..3)
        .map(|number| {
            let text = text((number, 2000));
            bench.backend.complete(request((&text, Some(1)))).unwrap()
        })
        .collect();
    for stream in streams {
        told(stream);
    }

    let slots: Vec<usize> = bench
        .log()
        .iter()
        .filter_map(|work| match work {
            Work::Pass(slot, _) => Some(*slot),
            Work::Window(_) | Work::Begin(..) => None,
        })
        .collect();
    // Every pass of a prompt that is longer than one, as nobody decodes before the prompts are done.
    let passes: usize = (0..3)
        .map(|number| tokenizer().encode_text(&text((number, 2000))).len())
        .map(|tokens| tokens / PASS.0 + usize::from(tokens % PASS.0 >= SHORTEST))
        .sum();
    assert_eq!(slots.len(), passes, "{slots:?}");
    // Once all three are there, no slot runs twice in a row and each group of three has all of them.
    let groups = slots[3..12].chunks(3);
    for group in groups {
        let mut group = group.to_vec();
        group.sort_unstable();
        assert_eq!(group, [0, 1, 2], "{slots:?}");
    }
}

#[test]
fn a_full_window_still_moves_every_prompt() {
    let bench = Bench::new(Manner {
        slots: 8,
        pass: QUICK,
        window: QUICK,
    });
    let texts: Vec<String> = (0..8).map(|number| text((number, 60))).collect();
    let streams: Vec<_> = texts
        .iter()
        .map(|text| bench.backend.complete(request((text, None))).unwrap())
        .collect();
    for (stream, text) in streams.into_iter().zip(&texts) {
        assert_eq!(told(stream).0, *text);
    }

    for work in bench.log() {
        let shares = match work {
            Work::Window(shares) => shares,
            Work::Begin(..) => continue,
            Work::Pass(..) => panic!("a pass for a short prompt"),
        };
        let rows: usize = shares.iter().map(|(_, rows)| rows).sum();
        assert!((1..=ROWS).contains(&rows), "{shares:?}");
    }
}

#[test]
fn a_conversation_goes_back_to_its_slot_and_a_new_one_takes_the_oldest() {
    let bench = Bench::new(Manner {
        slots: 3,
        pass: QUICK,
        window: QUICK,
    });
    let texts: Vec<String> = (0..4).map(|number| text((number, 30))).collect();
    let run = |prompt: &str| {
        told(bench.backend.complete(request((prompt, None))).unwrap());
        bench.wait_until_idle();
        let begun = bench.log().into_iter().rev().find_map(|work| match work {
            Work::Begin(slot, reused) => Some((slot, reused > 0)),
            _ => None,
        });
        begun.unwrap()
    };
    let first: Vec<(usize, bool)> = texts[..3].iter().map(|text| run(text)).collect();
    let mut slots: Vec<usize> = first.iter().map(|(slot, _)| *slot).collect();
    assert!(first.iter().all(|(_, reused)| !reused), "{first:?}");
    // The first conversation goes on, although its slot is not the one that has been idle for the shortest time.
    let longer = format!("{} z", texts[0]);
    assert_eq!(run(&longer), (slots[0], true));
    // The second one is now the oldest, so it makes room. The others stay.
    assert_eq!(run(&texts[3]), (slots[1], false));
    assert_eq!(run(&format!("{} z", texts[2])), (slots[2], true));
    assert_eq!(run(&format!("{longer} z")), (slots[0], true));
    slots.sort_unstable();
    assert_eq!(slots, [0, 1, 2]);
}

/// Clients with prompts of all lengths, some of which go away and some of which break.
#[test]
fn a_crowd_gets_its_own_answers_up_to_the_slot_limit() {
    const CLIENTS: usize = 12;
    const EACH: usize = 12;
    const SLOTS: usize = 8;
    let bench = Bench::new(Manner {
        slots: SLOTS,
        pass: Duration::from_micros(500),
        window: Duration::from_micros(100),
    });
    let most = Mutex::new(0);
    std::thread::scope(|scope| {
        for client in 0..CLIENTS {
            let (bench, most) = (&bench, &most);
            scope.spawn(move || {
                for turn in 0..EACH {
                    let number = client * EACH + turn;
                    let mut prompt = text((number, 1 + number * 37 % 350));
                    let is_broken = number % 7 == 3;
                    if is_broken {
                        prompt.push_str(POISON);
                    }

                    let asked = request((&prompt, None));
                    let cancel = asked.cancel.clone();
                    let mut stream = bench.backend.complete(asked).unwrap();
                    if number % 5 == 1 {
                        // Some go away at once, and others in the middle.
                        let events = number % 4 * 6;
                        let seen = told(stream.by_ref().take(events)).0;
                        assert!(prompt.starts_with(&seen), "{number}");
                        cancel.cancel();
                        continue;
                    }

                    let (answer, end) = told(stream);
                    let active = bench.active();
                    let mut most = most.lock().unwrap();
                    *most = active.max(*most);
                    assert!(prompt.starts_with(&answer), "{number}: {answer:?}");
                    if is_broken {
                        assert!(
                            matches!(end, Some(Err(BackendError::Internal(_)))),
                            "{number}: {end:?}"
                        );
                        continue;
                    }

                    assert!(
                        matches!(end, Some(Ok(FinishReason::Stop))),
                        "{number}: {end:?}"
                    );
                    assert_eq!(answer, prompt, "{number}");
                }
            });
        }
    });
    bench.wait_until_idle();
    let widest = bench
        .log()
        .iter()
        .map(|work| match work {
            Work::Window(shares) => shares.len(),
            Work::Pass(..) | Work::Begin(..) => 1,
        })
        .max()
        .unwrap();
    assert!(widest <= SLOTS);
    assert!(widest >= SLOTS / 2, "at most {widest} slots ran together");
    let most = *most.lock().unwrap();
    assert!(
        most <= i64::try_from(SLOTS).unwrap(),
        "{most} slots were in use"
    );
    // The engine is free for the next one.
    let last = text((1, 20));
    let stream = bench.backend.complete(request((&last, None))).unwrap();
    assert_eq!(told(stream).0, last);
}

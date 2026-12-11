//! The backend over scripted tokens: everything of a request but the card.

#![allow(clippy::unwrap_used, reason = "a test should panic on failure")]

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gravel_core::backend::{EngineBackend, Runner, Step};
use gravel_core::decode::{DecodeError, Finish, GenerationOptions};
use gravel_metrics::Registry;
use gravel_server::{
    Backend, BackendError, BackendEvent, CancelToken, ChatRequest, CompletionRequest, ContentPart,
    FinishReason, ImageSource, Message, ReasoningEffort, ResponseFormat, Role, Sampling,
    ToolChoice, Usage,
};
use gravel_tokenizer::{Tokenizer, TokenizerAssets, ids};

/// The context of the scripted engine.
const CONTEXT: usize = 4096;
/// Tokens of a prompt window.
const WINDOW: usize = 8;
/// How long a test waits for something that should happen at once.
const PATIENCE: Duration = Duration::from_secs(10);

/// What the engine was asked to do.
#[derive(Debug, Default)]
struct Seen {
    /// The prompt of every sequence.
    prompts: Vec<Vec<u32>>,
    /// The options of every sequence.
    options: Vec<GenerationOptions>,
    /// Prompt windows run.
    windows: usize,
    /// Tokens generated.
    generated: Vec<u32>,
    /// Tokens that each prompt to come reuses, as far as it has them. None after that.
    reuse: VecDeque<usize>,
}

/// An engine that says what it is told to.
struct Script {
    /// The answers to come. An engine without one fails.
    answers: VecDeque<Vec<u32>>,
    /// The current answer.
    current: VecDeque<u32>,
    /// Prompt tokens left to feed.
    left: usize,
    /// The next token instead of the script's.
    forced: Option<u32>,
    /// The options of the current sequence.
    options: Option<GenerationOptions>,
    /// Tokens generated of the current answer.
    count: usize,
    /// Why it ended.
    finish: Option<Finish>,
    /// If set, every prompt window waits for a message.
    gate: Option<Receiver<()>>,
    /// What tests look at.
    seen: Arc<Mutex<Seen>>,
}

impl Script {
    /// The next token of the answer.
    fn generate(&mut self) -> Result<u32, DecodeError> {
        let scripted = self.current.pop_front();
        let token = self
            .forced
            .take()
            .or(scripted)
            .ok_or(DecodeError::NgramFault)?;
        self.count += 1;
        self.seen.lock().unwrap().generated.push(token);
        let options = self.options.as_ref().unwrap();
        self.finish = match () {
            () if options.stop.contains(&token) => Some(Finish::Stop),
            () if self.count == options.max_tokens => Some(Finish::Length),
            () => None,
        };
        Ok(token)
    }

    /// One window of the only slot.
    fn window(&mut self) -> Result<Step, DecodeError> {
        let fed = self.left.min(WINDOW);
        if fed > 0 {
            if let Some(gate) = &self.gate {
                let _ = gate.recv();
            }

            self.left -= fed;
            self.seen.lock().unwrap().windows += 1;
        }

        let token = (self.left == 0).then(|| self.generate()).transpose()?;
        Ok(Step {
            rows: fed.max(1),
            fed,
            token,
        })
    }
}

impl Runner for Script {
    fn slots(&self) -> usize {
        1
    }

    fn begin(
        &mut self,
        (slot, prompt, options): (usize, &[u32], GenerationOptions),
    ) -> Result<usize, DecodeError> {
        assert_eq!(slot, 0);
        let mut seen = self.seen.lock().unwrap();
        seen.prompts.push(prompt.to_vec());
        seen.options.push(options.clone());
        let reused = seen.reuse.pop_front().unwrap_or(0).min(prompt.len() - 1);
        self.left = prompt.len() - reused;
        self.options = Some(options);
        self.current = self.answers.pop_front().unwrap_or_default().into();
        self.forced = None;
        self.count = 0;
        self.finish = None;
        Ok(reused)
    }

    fn reusable(&self, _start: (usize, &[u32])) -> usize {
        0
    }

    fn needs_pass(&self, _slot: usize) -> bool {
        false
    }

    fn pass(&mut self, _pass: (usize, bool)) -> Result<Step, DecodeError> {
        Err(DecodeError::Misuse("the script has no passes"))
    }

    fn step(&mut self, slots: &[usize]) -> Vec<Result<Step, DecodeError>> {
        assert_eq!(slots, [0]);
        vec![self.window()]
    }

    fn force(&mut self, (_slot, token): (usize, u32)) {
        self.forced = Some(token);
    }

    fn finish(&self, _slot: usize) -> Option<Finish> {
        self.finish
    }

    fn end(&mut self, _slot: usize) {}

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

/// A piece of a scripted answer.
#[derive(Clone, Copy)]
enum Piece<'a> {
    /// Text.
    Text(&'a str),
    /// A control token.
    Control(u32),
}

/// The end of the model's turn.
const END: Piece<'_> = Piece::Control(ids::IM_END);
/// The end of the reasoning.
const THOUGHT: Piece<'_> = Piece::Control(ids::THINK_CLOSE);

/// A backend and what its engine sees.
struct Bench {
    /// The backend.
    backend: EngineBackend,
    /// What the engine was asked.
    seen: Arc<Mutex<Seen>>,
    /// The metrics.
    metrics: Arc<Registry>,
    /// Lets one prompt window run, if the bench is gated.
    gate: Sender<()>,
}

impl Bench {
    /// Starts a backend with these answers.
    fn new(answers: &[&[Piece<'_>]]) -> Self {
        Self::build((answers, false))
    }

    /// Starts a backend, whose prompt windows may wait for the gate.
    fn build((answers, gated): (&[&[Piece<'_>]], bool)) -> Self {
        let tokenizer = tokenizer();
        let answers = answers
            .iter()
            .map(|pieces| {
                pieces
                    .iter()
                    .flat_map(|piece| match piece {
                        Piece::Text(text) => tokenizer.encode_text(text),
                        Piece::Control(id) => vec![*id],
                    })
                    .collect()
            })
            .collect();
        let (gate, wait) = channel();
        let seen = Arc::new(Mutex::new(Seen::default()));
        let script = Script {
            answers,
            current: VecDeque::new(),
            left: 0,
            forced: None,
            options: None,
            count: 0,
            finish: None,
            gate: gated.then_some(wait),
            seen: Arc::clone(&seen),
        };
        let metrics = Arc::new(Registry::new());
        let backend =
            EngineBackend::with_runner((tokenizer, Arc::clone(&metrics)), || Ok((script, CONTEXT)))
                .unwrap();
        Self {
            backend,
            seen,
            metrics,
            gate,
        }
    }

    /// Runs a chat request to its end.
    fn chat(&self, request: ChatRequest) -> Vec<BackendEvent> {
        self.backend.chat(request).unwrap().collect()
    }

    /// How many tokens were generated in all.
    fn generated(&self) -> usize {
        self.seen.lock().unwrap().generated.len()
    }
}

/// A chat request with one question.
fn request(stream: bool) -> ChatRequest {
    ChatRequest {
        messages: vec![Message::new(
            Role::User,
            vec![ContentPart::Text("hello".to_owned())],
        )],
        tools: Vec::new(),
        tool_choice: ToolChoice::Auto,
        parallel_tool_calls: true,
        sampling: Sampling::default(),
        stop: Vec::new(),
        max_tokens: None,
        reasoning: None,
        reasoning_budget_tokens: None,
        response_format: ResponseFormat::Text,
        stream,
        cancel: CancelToken::new(),
    }
}

/// The parts of an answer, put together.
#[derive(Debug, Default, PartialEq)]
struct Told {
    /// The reasoning.
    reasoning: String,
    /// The text.
    text: String,
    /// The names of the tool calls.
    calls: Vec<String>,
    /// The last counts.
    usage: Usage,
    /// The finish reason.
    finish: Option<FinishReason>,
}

/// Puts an answer together and checks the order that the server relies on.
fn told(events: &[BackendEvent]) -> Told {
    assert!(matches!(events[0], BackendEvent::Usage(_)), "{events:?}");
    let last = &events[events.len() - 2..];
    assert!(
        matches!(last, [BackendEvent::Usage(_), BackendEvent::Finish(_)]),
        "{events:?}"
    );
    let mut told = Told::default();
    for event in events {
        match event {
            BackendEvent::ReasoningDelta(text) => told.reasoning.push_str(text),
            BackendEvent::TextDelta(text) => told.text.push_str(text),
            BackendEvent::ToolCallStart { name, .. } => told.calls.push(name.clone()),
            BackendEvent::Usage(usage) => told.usage = *usage,
            BackendEvent::Finish(reason) => told.finish = Some(reason.clone()),
            _ => {}
        }
    }

    told
}

/// Waits until something holds.
fn wait_for(holds: impl Fn() -> bool) {
    let deadline = Instant::now() + PATIENCE;
    while !holds() {
        assert!(Instant::now() < deadline, "waited too long");
        std::thread::sleep(Duration::from_millis(1));
    }
}

mod chat {
    use super::*;

    #[test]
    fn answers_the_same_in_both_forms() {
        let answer = [
            Piece::Text("let me see"),
            THOUGHT,
            Piece::Text("the answer"),
            END,
        ];
        let bench = Bench::new(&[&answer, &answer]);
        let streamed = told(&bench.chat(request(true)));
        assert_eq!(streamed, told(&bench.chat(request(false))));
        assert_eq!(streamed.reasoning, "let me see");
        assert_eq!(streamed.text, "the answer");
        assert_eq!(streamed.finish, Some(FinishReason::Stop));

        let seen = bench.seen.lock().unwrap();
        let prompt = seen.prompts[0].len() as u64;
        assert_eq!(streamed.usage.prompt_tokens, prompt);
        assert_eq!(
            streamed.usage.completion_tokens * 2,
            seen.generated.len() as u64
        );
        let reasoning = tokenizer().encode_text("let me see").len() as u64 + 1;
        assert_eq!(streamed.usage.reasoning_tokens, reasoning);
        assert_eq!(bench.metrics.pipeline.prefill_tokens.get(), prompt * 2);
    }

    #[test]
    fn counts_the_tokens_it_would_run() {
        let bench = Bench::new(&[&[THOUGHT, END]]);
        let counted = bench.backend.count_tokens(&request(true)).unwrap();
        bench.chat(request(true));
        assert_eq!(counted, bench.seen.lock().unwrap().prompts[0].len() as u64);
    }

    #[test]
    fn stops_generating_at_a_stop_sequence_in_both_forms() {
        let answer = [
            Piece::Text("STOP is fine here"),
            THOUGHT,
            Piece::Text("one STOP two three four five six"),
            END,
        ];
        let whole: usize = 3
            + tokenizer().encode_text("STOP is fine here").len()
            + tokenizer()
                .encode_text("one STOP two three four five six")
                .len();
        for stream in [true, false] {
            let bench = Bench::new(&[&answer]);
            let events = bench.chat(ChatRequest {
                stop: vec!["STOP".to_owned()],
                ..request(stream)
            });
            let told = told(&events);
            assert_eq!(told.text, "one ", "{stream}");
            assert_eq!(told.reasoning, "STOP is fine here", "{stream}");
            let reason = FinishReason::StopSequence("STOP".to_owned());
            assert_eq!(told.finish, Some(reason), "{stream}");
            assert!(bench.generated() < whole - 3, "{stream}");
        }
    }

    #[test]
    fn ends_the_reasoning_at_its_budget() {
        let long = "a b c d e f g h i j k l m n o p";
        let bench = Bench::new(&[&[Piece::Text(long), Piece::Text("rest"), END]]);
        bench.chat(ChatRequest {
            reasoning_budget_tokens: Some(4),
            ..request(true)
        });
        let seen = bench.seen.lock().unwrap();
        assert_eq!(seen.generated[4], ids::THINK_CLOSE);
        let closes = seen.generated.iter().filter(|id| **id == ids::THINK_CLOSE);
        assert_eq!(closes.count(), 1);
    }

    #[test]
    fn reports_tool_calls_and_stops_after_one_if_asked() {
        let call = Piece::Text("\n<function=look>\n</function>\n");
        let (open, close) = (
            Piece::Control(ids::TOOL_CALL_OPEN),
            Piece::Control(ids::TOOL_CALL_CLOSE),
        );
        let answer = [THOUGHT, open, call, close, open, call, close, END];
        for stream in [true, false] {
            for (parallel, calls) in [(true, 2), (false, 1)] {
                let bench = Bench::new(&[&answer]);
                let told = told(&bench.chat(ChatRequest {
                    parallel_tool_calls: parallel,
                    ..request(stream)
                }));
                assert_eq!(told.calls, vec!["look"; calls], "{stream} {parallel}");
                assert_eq!(told.finish, Some(FinishReason::ToolCalls));
            }
        }
    }

    #[test]
    fn stops_at_the_token_limit() {
        let bench = Bench::new(&[&[THOUGHT, Piece::Text("a b c d e f g h"), END]]);
        let told = told(&bench.chat(ChatRequest {
            max_tokens: Some(3),
            ..request(true)
        }));
        assert_eq!(told.finish, Some(FinishReason::Length));
        assert_eq!(told.usage.completion_tokens, 3);
    }

    #[test]
    fn uses_high_effort_for_the_default_and_for_medium() {
        let bench = Bench::new(&[&[END], &[END], &[END], &[END]]);
        for reasoning in [
            None,
            Some(ReasoningEffort::High),
            Some(ReasoningEffort::Medium),
            Some(ReasoningEffort::Low),
        ] {
            bench.chat(ChatRequest {
                reasoning,
                ..request(true)
            });
        }

        let prompts = &bench.seen.lock().unwrap().prompts;
        assert_eq!(prompts[0], prompts[1]);
        assert_eq!(prompts[0], prompts[2]);
        assert_ne!(prompts[0], prompts[3]);
    }

    #[test]
    fn refuses_what_it_cannot_honour() {
        let bench = Bench::new(&[]);
        let image = ContentPart::Image(ImageSource::Url("http://h/i".to_owned()));
        let assistant = Message::new(Role::Assistant, vec![ContentPart::Text("x".to_owned())]);
        let with = |message: Message| [request(true).messages, vec![message]].concat();
        let cases = [
            (
                "messages",
                ChatRequest {
                    messages: with(Message::new(Role::User, vec![image])),
                    ..request(true)
                },
            ),
            (
                "messages",
                ChatRequest {
                    messages: with(assistant),
                    ..request(true)
                },
            ),
            (
                "tool_choice",
                ChatRequest {
                    tool_choice: ToolChoice::Required,
                    ..request(true)
                },
            ),
            (
                "response_format",
                ChatRequest {
                    response_format: ResponseFormat::JsonObject,
                    ..request(true)
                },
            ),
        ];
        for (field, refused) in cases {
            match bench.backend.chat(refused).err() {
                Some(BackendError::InvalidRequest { param, .. }) => {
                    assert_eq!(param.as_deref(), Some(field));
                }
                other => panic!("{field}: {other:?}"),
            }
        }

        assert_eq!(bench.seen.lock().unwrap().prompts.len(), 0);
    }

    #[test]
    fn reports_a_failure_and_serves_the_next_request() {
        let bench = Bench::new(&[&[THOUGHT, Piece::Text("then nothing")], &[THOUGHT, END]]);
        let failed = bench.chat(request(true));
        let last = failed.last().unwrap();
        assert!(
            matches!(last, BackendEvent::Error(BackendError::Internal(_))),
            "{last:?}"
        );
        let next = told(&bench.chat(request(true)));
        assert_eq!(next.finish, Some(FinishReason::Stop));
    }
}

mod reuse {
    use super::*;
    use gravel_metrics::CacheResult;

    /// The usages of an answer, in order.
    fn usages(events: &[BackendEvent]) -> Vec<Usage> {
        let usages = events.iter().filter_map(|event| match event {
            BackendEvent::Usage(usage) => Some(*usage),
            _ => None,
        });
        usages.collect()
    }

    #[test]
    fn is_reported_before_the_answer_and_after_it() {
        for stream in [true, false] {
            let bench = Bench::new(&[&[THOUGHT, END], &[THOUGHT, END]]);
            bench.seen.lock().unwrap().reuse = [0, 5].into();
            let cold = usages(&bench.chat(request(stream)));
            assert!(cold.iter().all(|usage| usage.cached_prompt_tokens == 0));

            let warm = bench.chat(request(stream));
            let seen = usages(&warm);
            let cached: Vec<u64> = seen
                .iter()
                .map(|usage| usage.cached_prompt_tokens)
                .collect();
            assert_eq!(cached, [0, 5, 5], "{stream}");
            assert!(matches!(
                warm[..2],
                [BackendEvent::Usage(_), BackendEvent::Usage(_)]
            ));
            let last = told(&warm).usage;
            assert_eq!(last.prompt_tokens, cold[0].prompt_tokens);
            assert_eq!(last.completion_tokens, 2);
        }
    }

    #[test]
    fn counts_in_the_metrics_and_leaves_fewer_tokens_to_run() {
        let bench = Bench::new(&[&[THOUGHT, END], &[THOUGHT, END], &[THOUGHT, END]]);
        bench.seen.lock().unwrap().reuse = [0, 5, 7].into();
        let prompt = told(&bench.chat(request(true))).usage.prompt_tokens;
        bench.chat(request(true));
        bench.chat(request(true));
        let memory = &bench.metrics.memory;
        assert_eq!(memory.prefix_cache_lookups.get(CacheResult::Hit).get(), 2);
        assert_eq!(memory.prefix_cache_lookups.get(CacheResult::Miss).get(), 1);
        assert_eq!(memory.prefix_cache_tokens.get(), 12);
        let run = bench.metrics.pipeline.prefill_tokens.get();
        assert_eq!(run, 3 * prompt - 12);
    }

    #[test]
    fn does_not_raise_the_token_cap() {
        let bench = Bench::new(&[&[THOUGHT, END], &[THOUGHT, END], &[THOUGHT, END]]);
        let completion = |words: usize| CompletionRequest {
            prompt: " a".repeat(words),
            sampling: Sampling::default(),
            stop: Vec::new(),
            max_tokens: None,
            stream: true,
            cancel: CancelToken::new(),
        };
        // The tokens of the longest prompt that fits.
        let count = |words: usize| tokenizer().encode_text(&" a".repeat(words)).len();
        let per_word = count(100) / 100;
        assert_eq!(count(CONTEXT / per_word), CONTEXT);
        let full = CONTEXT / per_word;
        bench.seen.lock().unwrap().reuse = [0, CONTEXT, CONTEXT].into();
        for _ in 0..2 {
            let events = bench.backend.complete(completion(full)).unwrap();
            let usage = told(&events.collect::<Vec<_>>()).usage;
            assert_eq!(usage.prompt_tokens, CONTEXT as u64);
            // Only the token that the last row chooses fits, and it is never run.
            assert_eq!(usage.completion_tokens, 1);
        }

        let limits: Vec<usize> = {
            let seen = bench.seen.lock().unwrap();
            seen.options
                .iter()
                .map(|options| options.max_tokens)
                .collect()
        };
        assert_eq!(limits, [1, 1]);
        // One token more is refused with the numbers, however much could be reused.
        let error = bench.backend.complete(completion(full + 1)).err().unwrap();
        let BackendError::ContextLengthExceeded(why) = &error else {
            panic!("{error:?}");
        };
        let numbers = [(CONTEXT + per_word).to_string(), CONTEXT.to_string()];
        assert!(numbers.iter().all(|number| why.contains(number)), "{why}");
        let mut limited = completion(full);
        limited.max_tokens = Some(2);
        assert!(matches!(
            bench.backend.complete(limited).err(),
            Some(BackendError::ContextLengthExceeded(_))
        ));
        assert_eq!(bench.seen.lock().unwrap().prompts.len(), 2);
    }

    #[test]
    fn is_known_even_if_the_request_is_cancelled() {
        let bench = Bench::build((&[&[THOUGHT, END]], true));
        bench.seen.lock().unwrap().reuse = [5].into();
        let running = request(true);
        let cancel = running.cancel.clone();
        let mut events = bench.backend.chat(running).unwrap();
        let first = [events.next().unwrap(), events.next().unwrap()];
        assert_eq!(usages(&first)[1].cached_prompt_tokens, 5);
        cancel.cancel();
        assert_eq!(events.next(), None);
        let _ = bench.gate.send(());
    }
}

mod cancel {
    use super::*;

    #[test]
    fn ends_a_long_prompt_early() {
        let bench = Bench::build((&[&[THOUGHT, END], &[THOUGHT, END]], true));
        let mut long = request(true);
        long.messages[0].content = vec![ContentPart::Text("word ".repeat(500))];
        let cancel = long.cancel.clone();
        let mut events = bench.backend.chat(long).unwrap();
        assert!(matches!(events.next(), Some(BackendEvent::Usage(_))));
        bench.gate.send(()).unwrap();
        wait_for(|| bench.seen.lock().unwrap().windows == 1);
        cancel.cancel();
        assert_eq!(events.next(), None);

        // The window that was waiting still runs, and then the engine is free.
        bench.gate.send(()).unwrap();
        wait_for(|| bench.metrics.pipeline.slots_active.get() == 0);
        assert!(bench.seen.lock().unwrap().windows <= 2);
        assert_eq!(bench.generated(), 0);
    }

    #[test]
    fn ends_a_request_that_still_waits_for_the_engine() {
        let bench = Bench::build((&[&[THOUGHT, END]], true));
        let running = request(true);
        let first = running.cancel.clone();
        let _running = bench.backend.chat(running).unwrap();
        let waiting = request(true);
        let cancel = waiting.cancel.clone();
        let mut events = bench.backend.chat(waiting).unwrap();
        assert!(matches!(events.next(), Some(BackendEvent::Usage(_))));
        cancel.cancel();
        assert_eq!(events.next(), None);
        first.cancel();
        let _ = bench.gate.send(());
    }
}

mod complete {
    use super::*;

    #[test]
    fn continues_plain_text_without_the_chat_format() {
        for stream in [true, false] {
            let close = Piece::Control(ids::THINK_CLOSE);
            let bench = Bench::new(&[&[Piece::Text("and so "), close, Piece::Text(" on"), END]]);
            let events = bench.backend.complete(CompletionRequest {
                prompt: "once upon a time".to_owned(),
                sampling: Sampling::default(),
                stop: Vec::new(),
                max_tokens: None,
                stream,
                cancel: CancelToken::new(),
            });
            let told = told(&events.unwrap().collect::<Vec<_>>());
            assert_eq!(told.text, "and so </think> on");
            assert_eq!(told.finish, Some(FinishReason::Stop));
            assert_eq!(told.usage.reasoning_tokens, 0);
            let prompt = &bench.seen.lock().unwrap().prompts[0];
            assert_eq!(*prompt, tokenizer().encode_text("once upon a time"));
        }
    }
}

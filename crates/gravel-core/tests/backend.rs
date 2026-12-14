//! The backend over scripted tokens: everything of a request but the card.

#![allow(clippy::unwrap_used, reason = "a test should panic on failure")]

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gravel_core::backend::{EngineBackend, RequestSettings, Runner, Step};
use gravel_core::decode::{DecodeError, Finish, GenerationOptions};
use gravel_core::vision::PromptImages;
use gravel_metrics::Registry;
use gravel_model::identity::ModelName;
use gravel_server::{
    Backend, BackendError, BackendEvent, CancelToken, ChatRequest, CompletionRequest, ContentPart,
    FinishReason, ImageSource, Message, ReasoningEffort, ResponseFormat, Role, Sampling,
    ToolChoice, ToolDefinition, Usage,
};
use gravel_tokenizer::{Tokenizer, TokenizerAssets, ids};
use serde_json::json;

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
    /// The images of every sequence that had some.
    images: Vec<Arc<PromptImages>>,
    /// The options of every sequence.
    options: Vec<GenerationOptions>,
    /// Prompt windows run.
    windows: usize,
    /// Tokens generated.
    generated: Vec<u32>,
    /// Tokens that each prompt to come reuses, as far as it has them. None after that.
    reuse: VecDeque<usize>,
    /// How many of them were put in the place of others.
    replaced: usize,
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
        seen.images.extend(
            Some(&options.images)
                .filter(|images| !images.is_empty())
                .cloned(),
        );
        let reused = seen.reuse.pop_front().unwrap_or(0).min(prompt.len() - 1);
        self.left = prompt.len() - reused;
        self.options = Some(options);
        self.current = self.answers.pop_front().unwrap_or_default().into();
        self.forced = None;
        self.count = 0;
        self.finish = None;
        Ok(reused)
    }

    fn reusable(&self, _start: (usize, &[u32], &PromptImages)) -> usize {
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

    fn replace(&mut self, (_slot, token): (usize, u32)) {
        *self.seen.lock().unwrap().generated.last_mut().unwrap() = token;
        self.seen.lock().unwrap().replaced += 1;
        let options = self.options.as_ref().unwrap();
        self.finish = (self.count == options.max_tokens).then_some(Finish::Length);
    }

    fn finish(&self, _slot: usize) -> Option<Finish> {
        self.finish
    }

    fn end(&mut self, _slot: usize) {}

    fn publish(&mut self, metrics: &Registry) {
        metrics.ngram.reads.inc();
    }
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
    /// Lets one prompt window run, if the bench is gated. First, because it is dropped first: the backend waits for its
    /// engine, which a failed test may have left at the gate.
    gate: Sender<()>,
    /// The backend.
    backend: EngineBackend,
    /// What the engine was asked.
    seen: Arc<Mutex<Seen>>,
    /// The metrics.
    metrics: Arc<Registry>,
}

impl Bench {
    /// Starts a backend with these answers.
    fn new(answers: &[&[Piece<'_>]]) -> Self {
        Self::build((answers, false))
    }

    /// Starts a backend, whose prompt windows may wait for the gate.
    fn build((answers, gated): (&[&[Piece<'_>]], bool)) -> Self {
        Self::named((answers, gated, ModelName::default()))
    }

    /// Starts a backend that reports this name.
    fn named((answers, gated, model): (&[&[Piece<'_>]], bool, ModelName)) -> Self {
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
        let settings = RequestSettings::default();
        let parts = (tokenizer, Arc::clone(&metrics), settings, model);
        let backend = EngineBackend::start(parts, || Ok((script, CONTEXT))).unwrap();
        Self {
            gate,
            backend,
            seen,
            metrics,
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
            // No two runs take the same time, and `running_counts` looks at it.
            BackendEvent::Usage(usage) => {
                told.usage = Usage {
                    prompt_time: None,
                    ..*usage
                }
            }
            BackendEvent::Finish(reason) => told.finish = Some(reason.clone()),
            _ => {}
        }
    }

    told
}

/// A tool with one parameter that is a text.
fn tool(name: &str) -> ToolDefinition {
    let parameters = json!({"type": "object", "properties": {"city": {"type": "string"}}});
    ToolDefinition {
        name: name.to_owned(),
        description: None,
        parameters: parameters.clone(),
        strict: false,
        raw: json!({"type": "function", "function": {"name": name, "parameters": parameters}}),
    }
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
        let assistant =
            |text: &str| Message::new(Role::Assistant, vec![ContentPart::Text(text.to_owned())]);
        let with = |message: Message| [request(true).messages, vec![message]].concat();
        let cases = [
            (
                "messages",
                ChatRequest {
                    messages: with(Message::new(Role::User, vec![image])),
                    ..request(true)
                },
            ),
            // Reasoning would have to come before the answer.
            (
                "messages",
                ChatRequest {
                    messages: with(assistant("x")),
                    reasoning: Some(ReasoningEffort::High),
                    ..request(true)
                },
            ),
            (
                "messages",
                ChatRequest {
                    messages: with(assistant("x ")),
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
                "tool_choice",
                ChatRequest {
                    tools: vec![tool("a>\nb")],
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

mod continued {
    use super::*;

    #[test]
    fn goes_on_after_the_last_message() {
        let mut open = request(true);
        open.messages.push(Message::new(
            Role::Assistant,
            vec![ContentPart::Text("once upon".to_owned())],
        ));
        for stream in [true, false] {
            let bench = Bench::new(&[&[Piece::Text(" a time"), END]]);
            let told = told(&bench.chat(ChatRequest {
                stream,
                ..open.clone()
            }));
            assert_eq!(
                (told.reasoning.as_str(), told.text.as_str()),
                ("", " a time")
            );
            assert_eq!(told.usage.reasoning_tokens, 0);
            let seen = bench.seen.lock().unwrap();
            let written = tokenizer().encode_text("once upon");
            assert!(seen.prompts[0].ends_with(&written), "{stream}");
        }
    }
}

mod forced_call {
    use super::*;

    /// The end of a call.
    const CLOSE: Piece<'_> = Piece::Control(ids::TOOL_CALL_CLOSE);
    /// The arguments of a call.
    const CITY: &str = "<parameter=city>\nParis\n</parameter>\n</function>\n";

    /// The tokens of a call up to the line break after its name.
    fn opening(name: &str) -> Vec<u32> {
        tokenizer().call_opening(name).unwrap()
    }

    /// How many tokens the openings of two calls share.
    fn shared((left, right): (&str, &str)) -> usize {
        let (left, right) = (opening(left), opening(right));
        left.iter().zip(&right).take_while(|(l, r)| l == r).count()
    }

    /// What a model says that wants to end its turn, for this many tokens. The engine runs it for a forced
    /// token too, and ignores its choice.
    fn unwilling(tokens: usize) -> Vec<Piece<'static>> {
        vec![END; tokens]
    }

    /// A request that has to call one of two tools.
    fn forced((choice, stream): (ToolChoice, bool)) -> ChatRequest {
        ChatRequest {
            tools: vec![tool("look"), tool("wait")],
            tool_choice: choice,
            ..request(stream)
        }
    }

    /// The choice of one tool.
    fn named(name: &str) -> ToolChoice {
        ToolChoice::Named(name.to_owned())
    }

    /// The arguments of every call, put together.
    fn arguments(events: &[BackendEvent]) -> String {
        events
            .iter()
            .filter_map(|event| match event {
                BackendEvent::ToolCallDelta { arguments, .. } => Some(arguments.as_str()),
                _ => None,
            })
            .collect()
    }

    /// Checks that an answer is one call, and returns its arguments.
    fn only_call((bench, events, name): (&Bench, &[BackendEvent], &str)) -> String {
        let told = told(events);
        assert_eq!(told.calls, [name], "{events:?}");
        assert_eq!(told.text, "");
        assert_eq!(told.finish, Some(FinishReason::ToolCalls));
        assert_eq!(told.usage.completion_tokens, bench.generated() as u64);
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, BackendEvent::ToolCallAbort { .. }))
        );
        arguments(events)
    }

    #[test]
    fn opens_the_named_call_after_the_reasoning() {
        for stream in [true, false] {
            let answer = [
                vec![Piece::Text("let me see"), THOUGHT],
                unwilling(opening("wait").len()),
                vec![Piece::Text(CITY), CLOSE, Piece::Text("never said")],
            ]
            .concat();
            let bench = Bench::new(&[&answer]);
            let events = bench.chat(forced((named("wait"), stream)));
            let arguments = only_call((&bench, &events, "wait"));
            assert_eq!(arguments, r#"{"city": "Paris"}"#);
            assert_eq!(told(&events).reasoning, "let me see");
            let seen = bench.seen.lock().unwrap();
            let thought = seen.generated.iter().position(|id| *id == ids::THINK_CLOSE);
            assert!(seen.generated[thought.unwrap() + 1..].starts_with(&opening("wait")));
            assert_eq!(seen.replaced, 0, "{stream}");
        }
    }

    #[test]
    fn opens_the_call_with_the_first_token_without_reasoning() {
        let answer = [
            unwilling(opening("look").len()),
            vec![Piece::Text(CITY), CLOSE],
        ]
        .concat();
        let bench = Bench::new(&[&answer]);
        let events = bench.chat(ChatRequest {
            reasoning: Some(ReasoningEffort::Off),
            ..forced((named("look"), true))
        });
        only_call((&bench, &events, "look"));
        assert!(
            bench
                .seen
                .lock()
                .unwrap()
                .generated
                .starts_with(&opening("look"))
        );
    }

    #[test]
    fn lets_the_model_choose_among_the_tools_only() {
        let same = shared(("look", "wait"));
        for (choice, called, replaced) in [
            (Piece::Control(opening("wait")[same]), "wait", 0),
            (Piece::Control(opening("look")[same]), "look", 0),
            // Not a tool of the request.
            (Piece::Text("z"), "look", 1),
            (END, "look", 1),
        ] {
            let rest = opening(called).len() - same - 1;
            let answer = [
                vec![THOUGHT],
                unwilling(same),
                vec![choice],
                unwilling(rest),
                vec![Piece::Text(CITY), CLOSE, END],
            ]
            .concat();
            let bench = Bench::new(&[&answer]);
            let events = bench.chat(forced((ToolChoice::Required, true)));
            only_call((&bench, &events, called));
            assert_eq!(bench.seen.lock().unwrap().replaced, replaced, "{called}");
        }
    }

    #[test]
    fn ends_only_the_reasoning_when_the_model_ends_its_turn_in_it() {
        let answer = [
            vec![Piece::Text("no need"), END],
            unwilling(opening("look").len()),
            vec![Piece::Text(CITY), CLOSE],
        ]
        .concat();
        let bench = Bench::new(&[&answer]);
        let events = bench.chat(forced((named("look"), true)));
        only_call((&bench, &events, "look"));
        assert_eq!(told(&events).reasoning, "no need");
        assert!(!bench.seen.lock().unwrap().generated.contains(&ids::IM_END));
    }

    #[test]
    fn completes_the_call_wherever_the_model_ends_it() {
        let city = tokenizer().encode_text(CITY);
        for end in [END, CLOSE] {
            for (cut, stream) in (0..=city.len()).flat_map(|cut| [(cut, true), (cut, false)]) {
                let written = city[..cut].iter().copied().map(Piece::Control);
                let answer = [
                    vec![THOUGHT],
                    unwilling(opening("look").len()),
                    written.collect(),
                    vec![end],
                    unwilling(city.len()),
                ]
                .concat();
                let bench = Bench::new(&[&answer]);
                let events = bench.chat(forced((named("look"), stream)));
                let arguments = only_call((&bench, &events, "look"));
                let whole: serde_json::Value = serde_json::from_str(&arguments).unwrap();
                assert!(whole.is_object(), "{cut}: {arguments}");
                if cut == city.len() {
                    assert_eq!(arguments, r#"{"city": "Paris"}"#);
                }
            }
        }
    }

    #[test]
    fn gets_a_call_from_a_model_that_always_ends_its_turn() {
        for choice in [named("wait"), ToolChoice::Required] {
            for reasoning in [ReasoningEffort::Off, ReasoningEffort::High] {
                let bench = Bench::new(&[&unwilling(100)]);
                let events = bench.chat(ChatRequest {
                    reasoning: Some(reasoning),
                    parallel_tool_calls: false,
                    ..forced((choice.clone(), true))
                });
                let name = told(&events).calls[0].clone();
                assert_eq!(only_call((&bench, &events, &name)), "{}");
            }
        }
    }

    #[test]
    fn frees_the_model_after_the_first_required_call() {
        let same = shared(("look", "wait"));
        let first = [
            vec![THOUGHT],
            unwilling(same),
            vec![Piece::Control(opening("wait")[same])],
            unwilling(opening("wait").len() - same - 1),
            vec![Piece::Text(CITY), CLOSE],
        ]
        .concat();
        let second = [
            Piece::Control(ids::TOOL_CALL_OPEN),
            Piece::Text("\n<function=look>\n</function>\n"),
            CLOSE,
            END,
        ];
        let bench = Bench::new(&[&[first, second.to_vec()].concat()]);
        let told = told(&bench.chat(forced((ToolChoice::Required, true))));
        assert_eq!(told.calls, ["wait", "look"]);
        assert_eq!(bench.seen.lock().unwrap().replaced, 0);
    }

    #[test]
    fn stops_at_the_token_limit_even_without_the_call() {
        let opening = opening("look").len();
        for limit in [1, 2, 4, opening + 1] {
            let answer = [
                vec![END],
                unwilling(opening),
                vec![Piece::Text(CITY), CLOSE],
            ]
            .concat();
            let bench = Bench::new(&[&answer]);
            let told = told(&bench.chat(ChatRequest {
                max_tokens: Some(u32::try_from(limit).unwrap()),
                ..forced((named("look"), false))
            }));
            assert_eq!(told.finish, Some(FinishReason::Length), "{limit}");
            assert_eq!(told.usage.completion_tokens, limit as u64);
            assert_eq!(bench.generated(), limit);
        }
    }
}

mod running_counts {
    use super::*;

    #[test]
    fn have_the_time_of_the_prompt_from_the_first_token_on() {
        let answer: &[Piece] = &[THOUGHT, Piece::Text("Hello world"), END];
        for stream in [true, false] {
            let bench = Bench::new(&[answer]);
            let times: Vec<_> = bench
                .chat(request(stream))
                .iter()
                .filter_map(|event| match event {
                    BackendEvent::Usage(usage) => {
                        Some((usage.completion_tokens, usage.prompt_time))
                    }
                    _ => None,
                })
                .collect();
            let last = times.last().unwrap().1;
            assert!(last.is_some_and(|time| !time.is_zero()));
            for (tokens, time) in times {
                assert_eq!(time, last.filter(|_| tokens > 0), "{tokens}");
            }
        }
    }

    #[test]
    fn come_ahead_of_the_text_they_count() {
        let bench = Bench::new(&[&[Piece::Text("a b c"), THOUGHT, Piece::Text("d e f"), END]]);
        let events = bench.chat(request(true));
        let mut before = 0;
        for pair in events.windows(2) {
            let (BackendEvent::Usage(usage), BackendEvent::TextDelta(_)) = (&pair[0], &pair[1])
            else {
                continue;
            };
            assert!(usage.completion_tokens > before);
            before = usage.completion_tokens;
        }

        assert_eq!(before + 1, told(&events).usage.completion_tokens);
        let texts = |events: &[BackendEvent]| {
            let outputs = events.iter().filter(|event| {
                matches!(
                    event,
                    BackendEvent::TextDelta(_) | BackendEvent::ReasoningDelta(_)
                )
            });
            outputs.count()
        };
        let counts = events
            .iter()
            .filter(|event| matches!(event, BackendEvent::Usage(_)));
        // The prompt's counts come first, again once the engine knows what it reuses, and the final ones last.
        assert_eq!(counts.count(), texts(&events) + 3);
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

mod publish {
    use super::*;

    #[test]
    fn happens_during_a_long_request_and_at_its_end() {
        let bench = Bench::build((&[&[THOUGHT, END]], true));
        let reads = || bench.metrics.ngram.reads.get();
        let mut long = request(true);
        long.messages[0].content = vec![ContentPart::Text("word ".repeat(100))];
        let events = bench.backend.chat(long).unwrap();
        bench.gate.send(()).unwrap();
        wait_for(|| bench.seen.lock().unwrap().windows == 1);
        assert_eq!(reads(), 0);
        std::thread::sleep(Duration::from_millis(1100));
        bench.gate.send(()).unwrap();
        wait_for(|| reads() == 1);
        assert_eq!(bench.metrics.pipeline.slots_active.get(), 1);

        while bench.gate.send(()).is_ok() && bench.metrics.pipeline.slots_active.get() == 1 {
            std::thread::sleep(Duration::from_millis(1));
        }

        events.for_each(drop);
        wait_for(|| reads() >= 2);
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

mod images {
    use super::*;
    use gravel_server::ToolCall;

    /// Encodes a file as base64.
    fn base64(bytes: &[u8]) -> String {
        const DIGITS: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        bytes
            .chunks(3)
            .flat_map(|chunk| {
                let group = chunk
                    .iter()
                    .chain(&[0; 2])
                    .take(3)
                    .fold(0usize, |group, byte| group << 8 | usize::from(*byte));
                (0..=chunk.len())
                    .map(move |digit| char::from(DIGITS[group >> (18 - 6 * digit) & 63]))
            })
            .collect()
    }

    /// A test image as a content part.
    fn image(name: &str) -> ContentPart {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/golden/vision")
            .join(name);
        ContentPart::Image(ImageSource::Base64 {
            media_type: "image/png".to_owned(),
            data: base64(&std::fs::read(path).unwrap()),
        })
    }

    /// The tokens of `small.png`, which is resized to 224x352.
    const SMALL: usize = 77;
    /// The tokens of `tall.png`, which is resized to 416x160.
    const TALL: usize = 65;

    #[test]
    fn take_their_tokens_in_the_prompt_and_in_every_count() {
        let bench = Bench::new(&[&[THOUGHT, END], &[THOUGHT, END]]);
        let plain = bench.backend.count_tokens(&request(true)).unwrap();
        let mut with = request(true);
        with.messages[0].content.push(image("small.png"));
        let count = bench.backend.count_tokens(&with).unwrap();
        // The pads, and a control token on either side.
        assert_eq!(count - plain, SMALL as u64 + 2);

        let events = bench.chat(with);
        let Some(BackendEvent::Usage(usage)) = events.first() else {
            panic!("{events:?}");
        };
        assert_eq!(usage.prompt_tokens, count);
        let seen = bench.seen.lock().unwrap();
        let prompt = &seen.prompts[0];
        let start = prompt
            .iter()
            .position(|id| *id == ids::VISION_START)
            .unwrap();
        let pads = &prompt[start + 1..=start + SMALL];
        assert!(pads.iter().all(|id| *id == ids::IMAGE_PAD));
        assert_eq!(prompt[start + SMALL + 1], ids::VISION_END);
        assert_eq!(seen.images[0].images()[0].span.first, start + 1);
        drop(seen);

        // A request without images does not hear of any.
        bench.chat(request(true));
        assert_eq!(bench.seen.lock().unwrap().images.len(), 1);
    }

    /// The prompt has tool results in the order of their calls, whatever order the client sent them in, so the images have to
    /// follow.
    #[test]
    fn of_tool_results_go_to_the_results_they_came_with() {
        let bench = Bench::new(&[&[THOUGHT, END]]);
        let call = |id: &str| ToolCall {
            id: id.to_owned(),
            name: "look".to_owned(),
            arguments: "{}".to_owned(),
        };
        let mut calls = Message::new(Role::Assistant, Vec::new());
        calls.tool_calls = vec![call("a"), call("b")];
        let result = |id: &str, name: &str| {
            let mut message = Message::new(Role::Tool, vec![image(name)]);
            message.tool_call_id = Some(id.to_owned());
            message
        };
        let mut asked = request(true);
        asked
            .messages
            .extend([calls, result("b", "small.png"), result("a", "tall.png")]);
        bench.chat(asked);
        let seen = bench.seen.lock().unwrap();
        let tokens: Vec<usize> = seen.images[0]
            .images()
            .iter()
            .map(|placed| placed.span.grid.tokens())
            .collect();
        assert_eq!(tokens, [TALL, SMALL]);
    }

    #[test]
    fn that_do_not_fit_the_context_are_refused_with_the_numbers() {
        let mut file = std::io::Cursor::new(Vec::new());
        image::RgbImage::new(2048, 2048)
            .write_to(&mut file, image::ImageFormat::Png)
            .unwrap();
        let bench = Bench::new(&[]);
        let mut large = request(true);
        large.messages[0]
            .content
            .push(ContentPart::Image(ImageSource::Base64 {
                media_type: "image/png".to_owned(),
                data: base64(&file.into_inner()),
            }));
        let Err(BackendError::ContextLengthExceeded(message)) = bench.backend.chat(large) else {
            panic!("a prompt of over 4,096 tokens was taken");
        };
        assert!(message.contains("4096"), "{message}");
    }
}

mod model_info {
    use super::*;
    use gravel_server::{Server, ServerConfig, ServerParts};
    use std::io::{Read as _, Write as _};
    use std::net::TcpStream;

    /// The name of a fine-tune, as a pack would hold it.
    fn swift() -> ModelName {
        ModelName::new(("swift-qwen4-35b-a3b", "UkisAI")).unwrap()
    }

    #[test]
    fn is_the_radixark_checkpoint_by_default() {
        let info = Bench::new(&[]).backend.model_info();
        assert_eq!(
            (info.id.as_str(), info.owned_by.as_str()),
            ("qwen4-35b-a3b", "Qwen")
        );
    }

    #[test]
    fn reports_the_name_it_was_given() {
        let info = Bench::named((&[], false, swift())).backend.model_info();
        assert_eq!(
            (info.id.as_str(), info.owned_by.as_str()),
            ("swift-qwen4-35b-a3b", "UkisAI")
        );
    }

    #[test]
    fn reaches_the_models_endpoint_and_the_answers() {
        let bench = Bench::named((&[&[THOUGHT, Piece::Text("Hi."), END]], false, swift()));
        let server = Server::bind(ServerParts {
            config: ServerConfig {
                addr: "127.0.0.1:0".parse().unwrap(),
                ..ServerConfig::default()
            },
            backend: Arc::new(bench.backend),
            metrics: Arc::clone(&bench.metrics),
        })
        .unwrap()
        .spawn()
        .unwrap();
        let send = |request: String| {
            let mut socket = TcpStream::connect(server.addr()).unwrap();
            socket.write_all(request.as_bytes()).unwrap();
            let mut response = String::new();
            socket.read_to_string(&mut response).unwrap();
            response
        };
        let models =
            send("GET /v1/models HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\r\n".to_owned());
        assert!(models.contains(r#""id":"swift-qwen4-35b-a3b""#), "{models}");
        assert!(models.contains(r#""owned_by":"UkisAI""#), "{models}");
        let body =
            json!({"model": "any", "messages": [{"role": "user", "content": "hi"}]}).to_string();
        let answer = send(format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        ));
        assert!(
            answer.contains(r#""model":"swift-qwen4-35b-a3b""#),
            "{answer}"
        );
    }
}

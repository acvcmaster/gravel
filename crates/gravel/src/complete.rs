//! `gravel complete`: one request, with the answer on stdout. It never changes terminal modes.

use std::io::{self, ErrorKind, IsTerminal as _, Read as _, Write};
use std::time::Duration;

use anyhow::{Context as _, anyhow};
use gravel_server::{
    BackendEvent, CancelToken, ChatRequest, CompletionRequest, ContentPart, EventStream,
    FinishReason, Message, ResponseFormat, Role, ToolChoice, Usage,
};
use serde_json::{Value, json};
use signal_hook::consts::SIGINT;
use signal_hook::iterator::Signals;

use crate::cli::CompleteArgs;
use crate::failure::Failure;
use crate::image;
use crate::sanitize::Sanitizer;
use crate::source::{Selection, Source};

/// How long an interrupted command may take to stop on its own, as a connection attempt or a write
/// to a full pipe does not notice.
const INTERRUPT_GRACE: Duration = Duration::from_millis(500);

/// Runs the command.
pub fn run(args: &CompleteArgs) -> anyhow::Result<()> {
    let selection = Selection::from_args(&args.server)?;
    let prompt = read_prompt(args)?;
    let images = args
        .images
        .iter()
        .map(|source| image::load(source).map(ContentPart::Image))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let cancel = CancelToken::new();
    cancel_on_interrupt(&cancel)?;
    let source = selection.open()?;
    let stdout = io::stdout();
    let on_terminal = stdout.is_terminal();
    let mut answer = Output::new(Box::new(stdout), on_terminal && !args.json);
    let mut reasoning = args
        .show_reasoning
        .then(|| Output::new(Box::new(io::stderr()), io::stderr().is_terminal()));
    let model = source.backend.model_info().id;
    let json = args.json;
    let content = [images, vec![ContentPart::Text(prompt)]].concat();
    let events = start(&source, (args, content, &cancel));
    let events = events.map_err(|error| Failure::from_backend(&error, source.link.is_lost()))?;
    let collected = Collector {
        answer: (!json).then_some(&mut answer),
        reasoning: reasoning.as_mut(),
        source: &source,
        cancel: &cancel,
    }
    .collect(events);
    let (reply, finish) = match collected {
        Ok(collected) => collected,
        Err(error) if is_closed_pipe(&error) => {
            cancel.cancel();
            return Ok(());
        }
        Err(error) => return Err(error),
    };
    if finish == FinishReason::Length {
        tracing::warn!("the answer stopped at the token limit");
    }

    if !json {
        return Ok(());
    }

    let mut line = reply.json((&model, &finish));
    if on_terminal {
        line = escape_controls(&line);
    }

    match answer.line(&line) {
        Err(error) if error.kind() == ErrorKind::BrokenPipe => Ok(()),
        result => result.context("cannot write the answer"),
    }
}

/// Finds the prompt: the argument, or stdin.
fn read_prompt(args: &CompleteArgs) -> anyhow::Result<String> {
    let mut stdin = io::stdin();
    let prompt = match args.prompt.as_deref() {
        Some(prompt) if prompt != "-" => prompt.to_owned(),
        None if stdin.is_terminal() => {
            return Err(Failure::Usage(
                "no prompt: pass one as an argument, or pipe it in".to_owned(),
            )
            .into());
        }
        _ => {
            let mut bytes = Vec::new();
            stdin
                .read_to_end(&mut bytes)
                .context("cannot read the prompt from stdin")?;
            String::from_utf8(bytes)
                .map_err(|_| Failure::Usage("the prompt on stdin is not valid UTF-8".to_owned()))?
        }
    };
    if prompt.is_empty() {
        return Err(Failure::Usage("the prompt is empty".to_owned()).into());
    }

    Ok(prompt)
}

/// Raises the token on Ctrl+C, and ends the process if that is not enough.
fn cancel_on_interrupt(cancel: &CancelToken) -> anyhow::Result<()> {
    let mut signals = Signals::new([SIGINT]).context("cannot handle Ctrl+C")?;
    let cancel = cancel.clone();
    std::thread::Builder::new()
        .name("gravel-signal".to_owned())
        .spawn(move || {
            if signals.forever().next().is_some() {
                cancel.cancel();
                std::thread::sleep(INTERRUPT_GRACE);
                std::process::exit(i32::from(Failure::Interrupted.code()));
            }
        })
        .context("cannot handle Ctrl+C")?;
    Ok(())
}

/// Starts the generation that the arguments ask for.
fn start(
    source: &Source,
    (args, content, cancel): (&CompleteArgs, Vec<ContentPart>, &CancelToken),
) -> Result<EventStream, gravel_server::BackendError> {
    let generation = &args.generation;
    if args.raw {
        let prompt = content.into_iter().filter_map(|part| match part {
            ContentPart::Text(text) => Some(text),
            ContentPart::Image(_) => None,
        });
        return source.backend.complete(CompletionRequest {
            prompt: prompt.collect(),
            sampling: generation.sampling(),
            stop: generation.stop.clone(),
            max_tokens: generation.max_tokens,
            stream: !args.no_stream,
            cancel: cancel.clone(),
        });
    }

    let system = generation
        .system
        .iter()
        .map(|text| Message::new(Role::System, vec![ContentPart::Text(text.clone())]));
    source.backend.chat(ChatRequest {
        messages: system.chain([Message::new(Role::User, content)]).collect(),
        tools: Vec::new(),
        tool_choice: ToolChoice::Auto,
        parallel_tool_calls: true,
        sampling: generation.sampling(),
        stop: generation.stop.clone(),
        max_tokens: generation.max_tokens,
        reasoning: generation.effort.map(Into::into),
        reasoning_budget_tokens: None,
        response_format: ResponseFormat::Text,
        stream: !args.no_stream,
        cancel: cancel.clone(),
    })
}

/// Whether an error is a reader of stdout that went away, as `head` does when it has enough.
fn is_closed_pipe(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<io::Error>()
        .is_some_and(|error| error.kind() == ErrorKind::BrokenPipe)
}

/// A stream of text to stdout or stderr.
struct Output {
    /// Where it goes.
    out: Box<dyn Write>,
    /// Removes escape sequences, if it goes to a terminal.
    filter: Option<Sanitizer>,
    /// Whether the text so far needs a line end, so that what follows starts on its own line.
    open_line: bool,
}

impl Output {
    /// Creates an output.
    fn new(out: Box<dyn Write>, on_terminal: bool) -> Self {
        Self {
            out,
            filter: on_terminal.then(Sanitizer::new),
            open_line: false,
        }
    }

    /// Writes text at once, so that a reader sees it as it is generated.
    fn push(&mut self, text: &str) -> io::Result<()> {
        let clean = self.filter.as_mut().map(|filter| filter.push(text));
        let text = clean.as_deref().unwrap_or(text);
        if let Some(last) = text.chars().next_back() {
            self.open_line = last != '\n';
        }

        self.out.write_all(text.as_bytes())?;
        self.out.flush()
    }

    /// Ends the line, if there is an open one.
    fn close_line(&mut self) -> io::Result<()> {
        if !std::mem::take(&mut self.open_line) {
            return Ok(());
        }

        self.out.write_all(b"\n")?;
        self.out.flush()
    }

    /// Writes a whole line as it is.
    fn line(&mut self, text: &str) -> io::Result<()> {
        writeln!(self.out, "{text}")?;
        self.out.flush()
    }
}

/// A whole answer.
#[derive(Debug, Default, PartialEq, Eq)]
struct Reply {
    /// The answer.
    text: String,
    /// The reasoning.
    reasoning: String,
    /// The token counts, if the backend reported them.
    usage: Option<Usage>,
}

impl Reply {
    /// The object that `--json` prints.
    fn json(&self, (model, finish): (&str, &FinishReason)) -> String {
        let finish = match finish {
            FinishReason::Stop | FinishReason::StopSequence(_) => "stop",
            FinishReason::Length => "length",
            FinishReason::ToolCalls => "tool_calls",
        };
        let usage = self.usage.map_or(Value::Null, |usage| {
            json!({
                "prompt_tokens": usage.prompt_tokens,
                "cached_prompt_tokens": usage.cached_prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "reasoning_tokens": usage.reasoning_tokens,
            })
        });
        json!({
            "model": model,
            "text": self.text,
            "reasoning": self.reasoning,
            "finish_reason": finish,
            "usage": usage,
        })
        .to_string()
    }
}

/// Escapes the control characters that JSON allows unescaped, which a terminal would act on.
fn escape_controls(json: &str) -> String {
    json.chars()
        .map(|c| {
            if c.is_control() {
                format!("\\u{:04x}", u32::from(c))
            } else {
                c.to_string()
            }
        })
        .collect()
}

/// Takes in a generation, printing it on the way.
struct Collector<'a> {
    /// Where the answer goes, unless it is only collected.
    answer: Option<&'a mut Output>,
    /// Where the reasoning goes, if it is shown.
    reasoning: Option<&'a mut Output>,
    /// Where the events come from.
    source: &'a Source,
    /// Raised on Ctrl+C.
    cancel: &'a CancelToken,
}

impl Collector<'_> {
    /// Takes in all events. On a terminal, the last line is closed however it ends.
    fn collect(mut self, events: EventStream) -> anyhow::Result<(Reply, FinishReason)> {
        let result = self.pump(events);
        if let Some(output) = &mut self.reasoning {
            let _ = output.close_line();
        }

        if let Some(answer) = self.answer.filter(|answer| answer.filter.is_some()) {
            let _ = answer.close_line();
        }

        result
    }

    /// Takes in events until the end.
    fn pump(&mut self, events: EventStream) -> anyhow::Result<(Reply, FinishReason)> {
        let mut reply = Reply::default();
        for event in events {
            match event {
                BackendEvent::TextDelta(text) => {
                    self.text(&text)?;
                    reply.text.push_str(&text);
                }
                BackendEvent::ReasoningDelta(text) => {
                    // Reasoning is a side output: losing stderr must not lose the answer.
                    if let Some(output) = &mut self.reasoning {
                        let _ = output.push(&text);
                    }

                    reply.reasoning.push_str(&text);
                }
                BackendEvent::Usage(usage) => reply.usage = Some(usage),
                BackendEvent::Finish(reason) => return Ok((reply, reason)),
                BackendEvent::Error(error) => {
                    return Err(Failure::from_backend(&error, self.source.link.is_lost()).into());
                }
                BackendEvent::ToolCallStart { .. }
                | BackendEvent::ToolCallDelta { .. }
                | BackendEvent::ToolCallEnd { .. }
                | BackendEvent::ToolCallAbort { .. } => {
                    return Err(anyhow!(Failure::Server(
                        "the model called a tool, though none were offered".to_owned()
                    )));
                }
            }
        }

        if self.cancel.is_cancelled() {
            return Err(Failure::Interrupted.into());
        }

        Err(Failure::Server("the answer ended without a finish reason".to_owned()).into())
    }

    /// Prints a piece of the answer.
    fn text(&mut self, text: &str) -> io::Result<()> {
        if let Some(output) = &mut self.reasoning {
            let _ = output.close_line();
        }

        self.answer
            .as_mut()
            .map_or(Ok(()), |answer| answer.push(text))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    /// A writer that the test can look into.
    #[derive(Clone, Default)]
    struct Shared(Arc<Mutex<Vec<u8>>>);

    impl Shared {
        /// What was written.
        fn text(&self) -> String {
            String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
        }
    }

    impl Write for Shared {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    mod output {
        use super::*;

        #[test]
        fn filters_split_sequences_only_for_a_terminal() {
            for (on_terminal, want) in [(true, "ared"), (false, "a\u{1b}[31mred")] {
                let shared = Shared::default();
                let mut output = Output::new(Box::new(shared.clone()), on_terminal);
                output.push("a\u{1b}[3").unwrap();
                output.push("1mred").unwrap();
                assert_eq!(shared.text(), want);
            }
        }

        #[test]
        fn closes_only_an_open_line() {
            let shared = Shared::default();
            let mut output = Output::new(Box::new(shared.clone()), true);
            output.close_line().unwrap();
            output.push("a").unwrap();
            output.close_line().unwrap();
            output.close_line().unwrap();
            output.push("b\n").unwrap();
            output.push("").unwrap();
            output.close_line().unwrap();
            assert_eq!(shared.text(), "a\nb\n");
        }
    }

    mod escape_controls {
        use super::*;

        #[test]
        fn leaves_equivalent_json() {
            let json = json!({"text": "a\u{9b}31m\u{7f}\u{1b}\n"}).to_string();
            let escaped = escape_controls(&json);
            assert!(!escaped.chars().any(char::is_control));
            let parse = |text: &str| serde_json::from_str::<Value>(text).unwrap();
            assert_eq!(parse(&escaped), parse(&json));
        }
    }
}

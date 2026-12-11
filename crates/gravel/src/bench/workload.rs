//! The fixed prompts, and the timing of one request.

use std::time::{Duration, Instant};

use anyhow::{Context as _, bail};
use gravel_server::{
    Backend, BackendEvent, CancelToken, ChatRequest, ContentPart, Message, ReasoningEffort,
    ResponseFormat, Role, Sampling, ToolChoice, Usage,
};

use crate::cli::Workload;

impl Workload {
    /// The name in reports.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Prose => "prose",
            Self::Code => "code",
            Self::Structured => "structured",
            Self::Prefill => "prefill",
        }
    }

    /// The prompt. The long one is a snapshot of this repository's documents and sources, which stays as it is when
    /// they change.
    const fn prompt(self) -> &'static str {
        match self {
            Self::Prose => include_str!("../../bench/prose.txt"),
            Self::Code => include_str!("../../bench/code.txt"),
            Self::Structured => include_str!("../../bench/structured.txt"),
            Self::Prefill => include_str!("../../bench/long.txt"),
        }
    }

    /// The target of `docs/plan.md`, in tokens per second.
    pub const fn target(self) -> f64 {
        match self {
            Self::Prose => 268.0,
            Self::Code => 350.0,
            Self::Structured => 630.0,
            Self::Prefill => 16_500.0,
        }
    }

    /// The request of a run. Runs of the same number are equal, whatever the setting.
    ///
    /// The number comes first in the prompt, so that a cache of prompt prefixes helps no run with an earlier one.
    pub fn request(self, (run, tokens): (u32, u32)) -> ChatRequest {
        let text = format!("(Request {run})\n\n{}", self.prompt());
        ChatRequest {
            messages: vec![Message::new(Role::User, vec![ContentPart::Text(text)])],
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            parallel_tool_calls: true,
            sampling: Sampling {
                seed: Some(u64::from(run)),
                ..Sampling::default()
            },
            stop: Vec::new(),
            max_tokens: Some(if self == Self::Prefill { 1 } else { tokens }),
            reasoning: Some(ReasoningEffort::Off),
            reasoning_budget_tokens: None,
            response_format: ResponseFormat::Text,
            stream: true,
            cancel: CancelToken::new(),
        }
    }
}

/// What one request took.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    /// The final token counts.
    pub usage: Usage,
    /// From sending the request to its first token, so it includes making tokens of the prompt.
    pub first_token: Duration,
    /// Tokens per second after the first, or `None` if there were too few.
    pub decode: Option<f64>,
}

impl Sample {
    /// Prompt tokens per second up to the first token, without those from a cache.
    #[expect(clippy::cast_precision_loss, reason = "far below 2^52 tokens")]
    pub fn prefill(&self) -> f64 {
        let run = self.usage.prompt_tokens - self.usage.cached_prompt_tokens;
        run as f64 / self.first_token.as_secs_f64()
    }

    /// The speed that a workload is about, in tokens per second.
    pub fn speed(&self, workload: Workload) -> Option<f64> {
        match workload {
            Workload::Prefill => Some(self.prefill()),
            _ => self.decode,
        }
    }
}

/// Runs a request and times it.
#[expect(clippy::cast_precision_loss, reason = "far below 2^52 tokens")]
pub fn measure(backend: &dyn Backend, request: ChatRequest) -> anyhow::Result<Sample> {
    let start = Instant::now();
    let mut usage = Usage::default();
    let mut first = None;
    let mut last = None;
    let mut finished = false;
    for event in backend.chat(request)? {
        match event {
            BackendEvent::Usage(counts) => {
                usage = counts;
                continue;
            }
            BackendEvent::Error(error) => return Err(error.into()),
            BackendEvent::Finish(_) => finished = true,
            _ => last = Some((Instant::now(), usage.completion_tokens)),
        }

        first.get_or_insert_with(|| (Instant::now(), usage.completion_tokens));
    }

    if !finished {
        bail!("the engine ended the answer without a finish reason");
    }

    let (began, before) = first.context("the engine gave no token")?;
    let decode = last
        .filter(|(_, after)| *after > before)
        .map(|(ended, after)| (after - before) as f64 / (ended - began).as_secs_f64());
    Ok(Sample {
        usage,
        first_token: began - start,
        decode,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    mod measure {
        use gravel_server::FinishReason;
        use gravel_server::mock::{MockBackend, MockStep};
        use std::sync::mpsc::channel;

        use super::*;

        /// The counts after some tokens.
        fn counts(completion_tokens: u64) -> MockStep {
            MockStep::Emit(BackendEvent::Usage(Usage {
                prompt_tokens: 1000,
                cached_prompt_tokens: 200,
                completion_tokens,
                ..Usage::default()
            }))
        }

        /// A piece of text.
        fn text() -> MockStep {
            MockStep::Emit(BackendEvent::TextDelta("x".to_owned()))
        }

        /// Waits 50 ms.
        fn pause() -> MockStep {
            let (send, wait) = channel();
            std::thread::spawn(move || {
                // The mock's clock starts with the step before this one at the earliest.
                std::thread::sleep(Duration::from_millis(50));
                let _ = send.send(());
            });
            MockStep::WaitGate(wait)
        }

        /// Times a scripted answer.
        fn time(steps: Vec<MockStep>) -> anyhow::Result<Sample> {
            let mock = MockBackend::new();
            mock.push_script(steps);
            measure(&mock, Workload::Prose.request((1, 10)))
        }

        #[test]
        fn counts_decoding_from_the_first_token_to_the_last() {
            let finish = MockStep::Emit(BackendEvent::Finish(FinishReason::Stop));
            let steps = vec![counts(0), counts(1), text(), pause(), counts(11), text()];
            let steps = steps.into_iter().chain([counts(12), finish]).collect();
            let sample = time(steps).unwrap();
            // 10 tokens in at least most of 50 ms. The last token had no text, and no time of its own.
            let decode = sample.decode.unwrap();
            assert!(decode > 1.0 && decode < 10.0 / 0.04, "{decode}");
            assert_eq!(sample.usage.completion_tokens, 12);
            let prefill = sample.prefill() * sample.first_token.as_secs_f64();
            assert!((prefill - 800.0).abs() < 1e-6, "{prefill}");
        }

        #[test]
        fn times_a_single_token_without_a_decode_speed() {
            let finish = MockStep::Emit(BackendEvent::Finish(FinishReason::Length));
            let sample = time(vec![counts(0), counts(1), finish]).unwrap();
            assert_eq!(sample.decode, None);
            assert_eq!(sample.speed(Workload::Prose), None);
            assert!(sample.speed(Workload::Prefill).is_some());
        }

        #[test]
        fn fails_if_the_answer_did_not_end() {
            assert!(time(vec![counts(0), counts(1), text()]).is_err());
        }
    }

    mod request {
        use super::*;

        #[test]
        fn repeats_for_a_run_and_shares_no_prefix_between_runs() {
            let text = |run| {
                let request = Workload::Code.request((run, 5));
                let ContentPart::Text(text) = &request.messages[0].content[0] else {
                    panic!("not text");
                };
                (text.clone(), request.sampling.seed)
            };
            assert_eq!(text(1), text(1));
            assert_ne!(text(1).0[..12], text(2).0[..12]);
            assert_ne!(text(1).1, text(2).1);
        }
    }
}

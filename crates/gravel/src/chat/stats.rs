//! The speed and size of an answer.

use std::time::{Duration, Instant};

use gravel_server::{BackendEvent, Usage};

/// The bytes of text per token assumed until the server reports a count. It only feeds figures that
/// are marked as approximate.
const BYTES_PER_TOKEN: usize = 4;

/// The shortest time over which a speed means anything.
const MIN_SPAN: Duration = Duration::from_millis(50);

/// A number of tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tokens {
    /// As the server counted them.
    Reported(u64),
    /// Guessed from the length of the text.
    Estimated(u64),
}

impl Tokens {
    /// The number.
    fn count(self) -> u64 {
        match self {
            Self::Reported(count) | Self::Estimated(count) => count,
        }
    }

    /// The mark of an approximate figure.
    fn mark(self) -> &'static str {
        match self {
            Self::Reported(_) => "",
            Self::Estimated(_) => "~",
        }
    }
}

/// What was measured of one answer. The times are the client's, so they include the network. Only the time of the prompt is
/// the engine's.
#[derive(Clone, Copy, Debug)]
pub struct Timing {
    /// When the request was sent.
    started: Instant,
    /// When the first reasoning or text arrived.
    first: Option<Instant>,
    /// When the last one arrived.
    last: Option<Instant>,
    /// The bytes of reasoning and text so far.
    bytes: usize,
    /// The latest token counts.
    usage: Option<Usage>,
    /// When the last output that they cover arrived.
    counted: Option<Instant>,
}

impl Timing {
    /// Starts the clock.
    pub fn start(now: Instant) -> Self {
        Self {
            started: now,
            first: None,
            last: None,
            bytes: 0,
            usage: None,
            counted: None,
        }
    }

    /// Takes in an event, at the time it arrived.
    pub fn observe(&mut self, (event, at): (&BackendEvent, Instant)) {
        match event {
            BackendEvent::ReasoningDelta(text) | BackendEvent::TextDelta(text)
                if !text.is_empty() =>
            {
                self.first.get_or_insert(at);
                self.last = Some(at);
                self.bytes += text.len();
            }
            BackendEvent::Usage(usage) => {
                self.usage = Some(*usage);
                self.counted = self.last;
            }
            _ => {}
        }
    }

    /// The generated tokens: the server's count if it has one, which a first usage, sent ahead of
    /// the output, has not.
    pub fn tokens(&self) -> Tokens {
        self.usage
            .map(|usage| usage.completion_tokens)
            .filter(|count| *count > 0 || self.bytes == 0)
            .map_or_else(
                || Tokens::Estimated(self.bytes.div_ceil(BYTES_PER_TOKEN) as u64),
                Tokens::Reported,
            )
    }

    /// The tokens per second after the first output. `None` if that took too little time to tell.
    #[allow(
        clippy::cast_precision_loss,
        reason = "token counts are far below 2^52"
    )]
    pub fn rate(&self) -> Option<f64> {
        let tokens = self.tokens();
        let until = match tokens {
            Tokens::Reported(_) => self.counted,
            Tokens::Estimated(_) => self.last,
        };
        let span = until?.duration_since(self.first?);
        let after_first = tokens.count().checked_sub(1)?;
        (span >= MIN_SPAN).then(|| after_first as f64 / span.as_secs_f64())
    }

    /// The share of the prompt that did not have to run, in percent. It is rounded down, so that 100% would mean
    /// all of it.
    ///
    /// The usage ahead of the output is sent before the engine has looked, and then has no cached tokens whether or
    /// not there are any. So none of them counts only once the usage covers output as well.
    fn cache_percent(&self) -> Option<u64> {
        let usage = self.usage.filter(|usage| {
            usage.prompt_tokens > 0
                && (usage.cached_prompt_tokens > 0 || usage.completion_tokens > 0)
        })?;
        Some(usage.cached_prompt_tokens.saturating_mul(100) / usage.prompt_tokens)
    }

    /// The parts of the status line, the most important first.
    pub fn segments(&self, context_length: u64) -> Vec<String> {
        let tokens = self.tokens();
        let mark = tokens.mark();
        let rate = self.rate().map(|rate| format!("{mark}{rate:.1} tok/s"));
        let ttft = self.first.map(|first| {
            let ttft = first.duration_since(self.started);
            format!("TTFT {}", seconds(ttft))
        });
        let cache = self
            .cache_percent()
            .map(|percent| format!("cache {percent}%"));
        let prefill = self
            .usage
            .and_then(|usage| usage.prompt_rate())
            .map(|rate| format!("prefill {rate:.0} tok/s"));
        let reasoning = self
            .usage
            .filter(|usage| usage.reasoning_tokens > 0)
            .map_or_default(|usage| format!(" ({} reasoning)", usage.reasoning_tokens));
        let output = format!("output {mark}{}{reasoning}", tokens.count());
        let prompt = self.usage.map(|usage| match usage.cached_prompt_tokens {
            0 => format!("prompt {}", usage.prompt_tokens),
            cached => format!("prompt {} ({cached} cached)", usage.prompt_tokens),
        });
        let context = self.usage.filter(|_| context_length > 0).map(|usage| {
            let used = usage.prompt_tokens + tokens.count();
            format!("context {mark}{used}/{context_length}")
        });
        [rate, ttft, cache, prefill, Some(output), prompt, context]
            .into_iter()
            .flatten()
            .collect()
    }

    /// How long the request has been waiting for its first output, if it still is.
    pub fn waiting(&self, now: Instant) -> Option<Duration> {
        match self.first {
            Some(_) => None,
            None => Some(now.duration_since(self.started)),
        }
    }
}

/// Formats a duration with a fitting unit.
pub fn seconds(duration: Duration) -> String {
    if duration < Duration::from_secs(1) {
        return format!("{} ms", duration.as_millis());
    }

    format!("{:.1} s", duration.as_secs_f64())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A text event.
    fn text(text: &str) -> BackendEvent {
        BackendEvent::TextDelta(text.to_owned())
    }

    /// A timing after two deltas one second apart, the first 250 ms after the start.
    fn two_deltas() -> (Timing, Instant) {
        let start = Instant::now();
        let mut timing = Timing::start(start);
        let first = start + Duration::from_millis(250);
        timing.observe((&text("four"), first));
        timing.observe((&text("and eight"), first + Duration::from_secs(1)));
        (timing, start)
    }

    mod rate {
        use super::*;

        #[test]
        fn uses_the_reported_tokens_and_not_the_deltas() {
            let (mut timing, start) = two_deltas();
            assert_eq!(timing.tokens(), Tokens::Estimated(4));
            let usage = Usage {
                completion_tokens: 101,
                ..Usage::default()
            };
            timing.observe((&BackendEvent::Usage(usage), start + Duration::from_secs(9)));
            assert_eq!(timing.tokens(), Tokens::Reported(101));
            assert_eq!(timing.rate(), Some(100.0));
            // Output after a running count does not change the speed that the count gives.
            timing.observe((&text("more"), start + Duration::from_secs(10)));
            assert_eq!(timing.rate(), Some(100.0));
        }

        #[test]
        fn is_unknown_when_everything_came_at_once() {
            let start = Instant::now();
            let mut timing = Timing::start(start);
            timing.observe((&text("a"), start));
            timing.observe((&text("b"), start));
            assert_eq!(timing.rate(), None);
        }
    }

    mod cache_percent {
        use super::*;

        /// The share after a usage with these prompt, cached and generated tokens.
        fn percent((prompt, cached, output): (u64, u64, u64)) -> Option<u64> {
            let start = Instant::now();
            let mut timing = Timing::start(start);
            let usage = Usage {
                prompt_tokens: prompt,
                cached_prompt_tokens: cached,
                completion_tokens: output,
                ..Usage::default()
            };
            timing.observe((&BackendEvent::Usage(usage), start));
            timing.cache_percent()
        }

        #[test]
        fn is_unknown_until_the_engine_has_looked() {
            assert_eq!(Timing::start(Instant::now()).cache_percent(), None);
            assert_eq!(percent((100, 0, 0)), None);
            assert_eq!(percent((100, 97, 0)), Some(97));
            assert_eq!(percent((100, 0, 1)), Some(0));
        }

        #[test]
        fn rounds_down_and_never_divides_by_zero() {
            assert_eq!(percent((1000, 999, 1)), Some(99));
            assert_eq!(percent((1000, 1, 1)), Some(0));
            assert_eq!(percent((0, 0, 1)), None);
        }
    }

    mod segments {
        use super::*;

        #[test]
        fn marks_figures_as_approximate_until_there_is_a_count() {
            let (mut timing, start) = two_deltas();
            // A usage ahead of the output has no count of it yet.
            let mut usage = Usage {
                prompt_tokens: 10,
                ..Usage::default()
            };
            timing.observe((&BackendEvent::Usage(usage), start));
            assert_eq!(
                timing.segments(100),
                [
                    "~3.0 tok/s",
                    "TTFT 250 ms",
                    "output ~4",
                    "prompt 10",
                    "context ~14/100"
                ]
            );
            usage.completion_tokens = 51;
            usage.reasoning_tokens = 5;
            usage.cached_prompt_tokens = 8;
            timing.observe((&BackendEvent::Usage(usage), start));
            assert_eq!(
                timing.segments(100),
                [
                    "50.0 tok/s",
                    "TTFT 250 ms",
                    "cache 80%",
                    "output 51 (5 reasoning)",
                    "prompt 10 (8 cached)",
                    "context 61/100"
                ]
            );
        }

        #[test]
        fn have_the_speed_of_the_prompt_once_it_was_measured() {
            let start = Instant::now();
            let mut timing = Timing::start(start);
            let usage = Usage {
                prompt_tokens: 1000,
                cached_prompt_tokens: 200,
                completion_tokens: 1,
                prompt_time: Some(Duration::from_millis(500)),
                ..Usage::default()
            };
            timing.observe((&BackendEvent::Usage(usage), start));
            let segments = timing.segments(0);
            assert_eq!(segments[..2], ["cache 20%", "prefill 1600 tok/s"]);
        }
    }
}

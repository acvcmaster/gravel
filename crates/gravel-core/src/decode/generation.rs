//! A prompt and the tokens that follow it.

use gravel_kernels::head::Sampling;

use super::WINDOW_ROWS;
use super::engine::{Choose, Engine, WindowRequest, WindowTiming};
use super::error::{DecodeError, Result};

/// How to generate.
#[derive(Clone, Debug, PartialEq)]
pub struct GenerationOptions {
    /// How tokens are chosen.
    pub sampling: Sampling,
    /// Seeds the random numbers. The same seed, prompt and options give the same numbers.
    pub seed: u64,
    /// The most tokens to generate, at least 1.
    pub max_tokens: usize,
    /// Tokens that end the generation. They are returned like any other.
    pub stop: Vec<u32>,
}

/// Why a generation ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// A stop token.
    Stop,
    /// The token limit.
    Length,
    /// The context is full.
    ContextFull,
}

/// One sequence being generated. It holds no engine: every step takes it, and checks that it still runs
/// this generation's sequence.
///
/// ```text
/// let mut generation = Generation::start((&mut engine, &prompt, options))?;
/// while let Some(token) = generation.next_token(&mut engine)? { ... }
/// ```
///
/// Dropping it cancels the generation. The engine can start another at once.
#[derive(Debug)]
pub struct Generation {
    /// The options.
    options: GenerationOptions,
    /// The engine's number of the sequence.
    sequence: u64,
    /// The state of the random numbers.
    random: u64,
    /// The last token, not yet run.
    last: Option<u32>,
    /// Tokens generated.
    generated: usize,
    /// Why it ended.
    finish: Option<Finish>,
    /// Timing of the last window.
    timing: WindowTiming,
}

/// One `SplitMix64` step.
fn next_random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut mixed = *state;
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    mixed ^ (mixed >> 31)
}

/// A random number in `[0, 1)` with 24 bits, which FP32 holds exactly.
#[expect(
    clippy::cast_precision_loss,
    reason = "24 bits fit the mantissa exactly"
)]
fn uniform(state: &mut u64) -> f32 {
    (next_random(state) >> 40) as f32 / 16_777_216.0
}

impl Generation {
    /// Starts a sequence and feeds the prompt in windows of 8. The first token is chosen by the last of
    /// them and comes out of the first [`Self::next_token`].
    ///
    /// # Errors
    ///
    /// Fails if the prompt is empty or fills the context, and reports any failure of a window.
    pub fn start(
        (engine, prompt, options): (&mut Engine, &[u32], GenerationOptions),
    ) -> Result<Self> {
        options.sampling.check()?;
        if prompt.is_empty() {
            return Err(DecodeError::EmptyPrompt);
        }

        if options.max_tokens == 0 {
            return Err(DecodeError::Misuse("a generation needs at least one token"));
        }

        if prompt.len() > engine.context_limit() {
            return Err(DecodeError::ContextFull {
                needed: prompt.len(),
                context: engine.context_limit(),
            });
        }

        let sequence = engine.begin_sequence()?;
        let mut generation = Self {
            random: options.seed,
            options,
            sequence,
            last: None,
            generated: 0,
            finish: None,
            timing: WindowTiming::default(),
        };
        let windows = prompt.len().div_ceil(WINDOW_ROWS);
        for (index, tokens) in prompt.chunks(WINDOW_ROWS).enumerate() {
            let choose = if index + 1 == windows {
                Choose::Last
            } else {
                Choose::None
            };
            generation.last = generation.run((engine, tokens, choose))?;
        }

        Ok(generation)
    }

    /// Runs and commits a window, and returns the token it chose.
    fn run(
        &mut self,
        (engine, tokens, choose): (&mut Engine, &[u32], Choose),
    ) -> Result<Option<u32>> {
        let uniforms = match choose {
            Choose::None => [0.0],
            _ => [uniform(&mut self.random)],
        };
        let output = engine.window(&WindowRequest {
            tokens,
            choose,
            sampling: self.options.sampling,
            uniforms: &uniforms,
        })?;
        engine.commit(tokens.len())?;
        self.timing = output.timing;
        Ok(output.tokens.first().copied())
    }

    /// The next token, or `None` after the last.
    ///
    /// # Errors
    ///
    /// Reports any failure of a window, and then the generation is over. Fails if the engine has started
    /// another sequence since.
    pub fn next_token(&mut self, engine: &mut Engine) -> Result<Option<u32>> {
        if self.finish.is_some() {
            return Ok(None);
        }

        if engine.sequence() != self.sequence {
            return Err(DecodeError::Misuse(
                "the engine is running another sequence",
            ));
        }

        if self.generated > 0 {
            let Some(last) = self.last else {
                return Err(DecodeError::Misuse("the generation failed earlier"));
            };
            if engine.position() == engine.context_limit() {
                self.finish = Some(Finish::ContextFull);
                return Ok(None);
            }

            self.last = None;
            self.last = self.run((engine, &[last], Choose::Last))?;
        }

        let Some(token) = self.last else {
            return Err(DecodeError::Misuse("the generation failed earlier"));
        };
        self.generated += 1;
        self.finish = match () {
            () if self.options.stop.contains(&token) => Some(Finish::Stop),
            () if self.generated == self.options.max_tokens => Some(Finish::Length),
            () => None,
        };
        Ok(Some(token))
    }

    /// Why the generation ended, once it has.
    #[must_use]
    pub fn finish(&self) -> Option<Finish> {
        self.finish
    }

    /// Tokens generated so far.
    #[must_use]
    pub fn generated(&self) -> usize {
        self.generated
    }

    /// Where the time of the last window went.
    #[must_use]
    pub fn last_timing(&self) -> WindowTiming {
        self.timing
    }
}

#[cfg(test)]
mod tests {
    mod uniform {
        use super::super::uniform;

        #[test]
        fn stays_below_one_and_repeats_for_a_seed() {
            let draw = |seed: u64| {
                let mut state = seed;
                (0..10_000).map(|_| uniform(&mut state)).collect::<Vec<_>>()
            };
            let values = draw(7);
            assert!(values.iter().all(|value| (0.0..1.0).contains(value)));
            let mean = values.iter().sum::<f32>() / 10_000.0;
            assert!((mean - 0.5).abs() < 0.02, "{mean}");
            assert_eq!(values, draw(7));
            assert_ne!(values, draw(8));
        }
    }
}

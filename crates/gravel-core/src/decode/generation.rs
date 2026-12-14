//! A prompt and the tokens that follow it.

mod together;

use std::sync::Arc;

use gravel_kernels::head::Sampling;

use super::drafting::Fed;
use super::engine::{Choose, Engine, PromptRequest, WindowRequest, WindowTiming};
use super::error::{DecodeError, Result};
use super::prompt::PromptSize;
use crate::draft::{Limits, Rounds};
use crate::vision::PromptImages;
pub use together::Step;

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
    /// The images of the prompt, which its tokens do not tell apart.
    pub images: Arc<PromptImages>,
}

/// Why a generation ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// A stop token.
    Stop,
    /// The token limit.
    Length,
}

/// One sequence being generated. It holds no engine: every step takes it, and checks that it still runs
/// this generation's sequence.
///
/// ```text
/// let mut generation = Generation::start((&mut engine, &prompt, options))?;
/// while let Some(token) = generation.next_token(&mut engine)? { ... }
/// ```
///
/// [`Self::begin`] and [`Self::feed`] do what [`Self::start`] does in steps, so that a long prompt can be
/// given up halfway.
///
/// Dropping it cancels the generation. The engine can start another at once.
#[derive(Debug)]
pub struct Generation {
    /// The options.
    options: GenerationOptions,
    /// The engine's number of the sequence.
    sequence: u64,
    /// The prompt.
    prompt: Vec<u32>,
    /// Prompt tokens that did not have to run.
    reused: usize,
    /// Prompt tokens that are committed, the reused ones included.
    fed: usize,
    /// Where the pass ends that is being run in slices. Not after `fed` if there is none.
    pass_end: usize,
    /// The state of the random numbers.
    random: u64,
    /// The last token, not yet run.
    last: Option<u32>,
    /// What the next token will be, whatever the model chooses.
    forced: Option<u32>,
    /// Tokens generated.
    generated: usize,
    /// Why it ended.
    finish: Option<Finish>,
    /// Timing of the last window.
    timing: WindowTiming,
    /// Drafts the tokens after the prompt, if the engine has a drafter and the prompt has no images.
    rounds: Option<Rounds>,
}

/// The next part of a prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Piece {
    /// Tokens for a pass of the prompt path.
    Pass(usize),
    /// Tokens for a decode window.
    Window(usize),
}

/// Cuts the next part off the `left` tokens of a prompt, in windows of up to `rows`.
///
/// With prefix reuse, a pass never ends the prompt: such a window does. The snapshot before that
/// window serves both a prompt that continues this one and the same prompt again, which needs a token to run.
/// And every prompt is cut after each whole pass, if any tokens follow, so that those snapshots are what a cold run
/// of another prompt would have made.
fn cut((left, size, reuses): (usize, Option<PromptSize>, bool), rows: usize) -> Piece {
    let window = Piece::Window(left.min(rows));
    let Some(size) = size.filter(|size| left >= size.shortest) else {
        return window;
    };
    if left > size.pass {
        return Piece::Pass(size.pass);
    }

    match left.checked_sub(if reuses { rows } else { 0 }) {
        None | Some(0) => window,
        Some(rows) => Piece::Pass(rows),
    }
}

/// Cuts a slice of about `slice` tokens off the `rows` left of a pass. It ends at a multiple of the chunk, so that the kernels get the
/// same chunks as in one piece and give the same bits. What would be left is added if it is not worth a pass.
fn slice((rows, size): (usize, PromptSize), slice: usize) -> usize {
    let wanted = (slice / size.chunk).max(1) * size.chunk;
    if rows < wanted + size.shortest {
        return rows;
    }

    wanted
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
    /// Starts a sequence and feeds the whole prompt.
    ///
    /// # Errors
    ///
    /// As [`Self::begin`] and [`Self::feed`].
    pub fn start(
        (engine, prompt, options): (&mut Engine, &[u32], GenerationOptions),
    ) -> Result<Self> {
        let mut generation = Self::begin((engine, prompt, options))?;
        while generation.feed(engine)?.is_some() {}

        Ok(generation)
    }

    /// Starts a sequence without running anything. [`Self::feed`] then has to run the prompt, or what is left of it
    /// after [`Self::reused`].
    ///
    /// # Errors
    ///
    /// Fails if the prompt is empty or does not fit the context, and if the engine is broken.
    pub fn begin(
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

        let reused = engine.resume((prompt, &options.images))?;
        // The drafters do not know the positions and the rows of images. Beginning still brings the drafter to where the engine is,
        // so that what it holds later is not from a text that this sequence has replaced.
        let rounds = Rounds::begin((engine, options.seed, prompt[reused]))?
            .filter(|_| options.images.is_empty());
        Ok(Self {
            random: options.seed,
            sequence: engine.sequence(),
            rounds,
            options,
            prompt: prompt.to_vec(),
            reused,
            fed: reused,
            pass_end: 0,
            last: None,
            forced: None,
            generated: 0,
            finish: None,
            timing: WindowTiming::default(),
        })
    }

    /// Runs the next part of the prompt and returns how many tokens it had, or `None` when the whole prompt has
    /// run. A part is a pass of the engine's prompt path if enough tokens are left for one, and otherwise a
    /// window of up to 8. The last part also chooses the first token, which comes out of the
    /// first [`Self::next_token`].
    ///
    /// With prefix reuse, the engine keeps a snapshot between passes and before the last part.
    ///
    /// # Errors
    ///
    /// Reports any failure of a window, and then the generation is over. Fails if the engine has started
    /// another sequence since.
    pub fn feed(&mut self, engine: &mut Engine) -> Result<Option<usize>> {
        self.feed_part((engine, false))
    }

    /// The next part of the prompt. The rest of a pass that was begun comes first.
    fn piece(&self, engine: &Engine) -> Piece {
        if self.fed < self.pass_end {
            return Piece::Pass(self.pass_end - self.fed);
        }

        cut(
            (self.left(), engine.prompt_size(), engine.reuses_prefixes()),
            engine.row_limits().window,
        )
    }

    /// Whether the next part of the prompt is a pass, or a slice of one.
    #[must_use]
    pub fn needs_pass(&self, engine: &Engine) -> bool {
        self.left() > 0 && matches!(self.piece(engine), Piece::Pass(_))
    }

    /// As [`Self::feed`]. If others wait for the card, a pass is run in slices, one for each call. The result has the
    /// same bits.
    ///
    /// # Errors
    ///
    /// As [`Self::feed`].
    pub fn feed_part(
        &mut self,
        (engine, others_wait): (&mut Engine, bool),
    ) -> Result<Option<usize>> {
        let left = self.left();
        if left == 0 {
            return Ok(None);
        }

        self.check_sequence(engine)?;
        let rows = match self.piece(engine) {
            Piece::Pass(rows) => {
                let is_new = self.fed >= self.pass_end;
                // What was reused is covered by a snapshot or by the end of the last answer.
                if is_new && self.fed > self.reused {
                    engine.take_snapshot()?;
                }

                self.pass_end = self.fed + rows;
                let size = engine.prompt_size().filter(|_| others_wait);
                let rows = size.map_or(rows, |size| slice((rows, size), engine.row_limits().slice));
                self.feed_pass((engine, rows))?;
                return Ok(Some(rows));
            }
            Piece::Window(rows) => rows,
        };
        if rows == left {
            engine.take_snapshot()?;
        }

        let end = self.fed + rows;
        let choose = if end == self.prompt.len() {
            Choose::Last
        } else {
            Choose::None
        };
        let tokens = self.prompt[self.fed..end].to_vec();
        self.last = self.run((engine, &tokens, choose))?;
        self.fed = end;
        self.note_fed((engine, Fed::Window(tokens.len())))?;
        Ok(Some(tokens.len()))
    }

    /// Runs the next tokens of the prompt as a pass.
    fn feed_pass(&mut self, (engine, rows): (&mut Engine, usize)) -> Result<()> {
        let end = self.fed + rows;
        let choose =
            (end == self.prompt.len()).then(|| (self.options.sampling, uniform(&mut self.random)));
        self.last = engine.prompt(&PromptRequest {
            tokens: &self.prompt[self.fed..end],
            choose,
        })?;
        self.fed = end;
        self.note_fed((engine, Fed::Pass(rows)))
    }

    /// Tells the drafter about the part of the prompt that just ran, with the prompt's tokens after its rows.
    fn note_fed(&mut self, (engine, fed): (&mut Engine, Fed)) -> Result<()> {
        if self.rounds.is_none() {
            return Ok(());
        }

        let first = self.fed - fed.rows() + 1;
        let end = (self.fed + 1).min(self.prompt.len());
        engine.follow((fed, &self.prompt[first..end]))
    }

    /// Prompt tokens that were reused from the last sequence and did not have to run.
    #[must_use]
    pub fn reused(&self) -> usize {
        self.reused
    }

    /// Makes the next token this one, whatever the model chooses. The model still runs as usual.
    pub fn force(&mut self, token: u32) {
        self.forced = Some(token);
    }

    /// Puts this token in the place of the last one, which [`Self::next_token`] returned and which was not run yet.
    /// The generation goes on even if the last one was a stop token, unless it was also the last one allowed.
    pub fn replace(&mut self, token: u32) {
        self.last = self.last.map(|_| token);
        self.finish = (self.generated >= self.options.max_tokens).then_some(Finish::Length);
    }

    /// Checks that the engine still runs this sequence.
    fn check_sequence(&self, engine: &Engine) -> Result<()> {
        if engine.sequence() == self.sequence {
            return Ok(());
        }

        Err(DecodeError::Misuse(
            "the engine is running another sequence",
        ))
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
    /// Reports any failure of a window, and then the generation is over. That includes
    /// [`DecodeError::ContextFull`] when the last token no longer fits the context. Fails if the engine has
    /// started another sequence since.
    pub fn next_token(&mut self, engine: &mut Engine) -> Result<Option<u32>> {
        if self.finish.is_some() {
            return Ok(None);
        }

        self.check_sequence(engine)?;
        if self.fed < self.prompt.len() {
            return Err(DecodeError::Misuse("the prompt has not been fed"));
        }

        if self.generated > 0 {
            let Some(last) = self.last else {
                return Err(DecodeError::Misuse("the generation failed earlier"));
            };
            self.last = None;
            self.last = match &mut self.rounds {
                Some(rounds) => Some(rounds.next((
                    engine,
                    last,
                    &Limits {
                        sampling: self.options.sampling,
                        stop: &self.options.stop,
                        remaining: self.options.max_tokens - self.generated,
                    },
                ))?),
                None => self.run((engine, &[last], Choose::Last))?,
            };
        }

        let Some(chosen) = self.last else {
            return Err(DecodeError::Misuse("the generation failed earlier"));
        };
        let token = self.forced.take().unwrap_or(chosen);
        self.last = Some(token);
        self.generated += 1;
        self.finish = match () {
            () if self.options.stop.contains(&token) => Some(Finish::Stop),
            () if self.generated == self.options.max_tokens => Some(Finish::Length),
            () => None,
        };
        if let Some(rounds) = self.rounds.as_mut().filter(|_| self.finish.is_some()) {
            rounds.settle(engine)?;
        }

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
        self.rounds
            .as_ref()
            .filter(|_| self.generated > 1)
            .map_or(self.timing, Rounds::timing)
    }

    /// Rows of the window that the last token came from, or 0 if it came from the same window as the token before it.
    #[must_use]
    pub fn last_rows(&self) -> usize {
        self.rounds.as_ref().map_or(1, Rounds::rows)
    }
}

#[cfg(test)]
mod tests {
    mod slice {
        use super::super::{PromptSize, slice};

        /// The slices of a pass.
        fn slices((mut rows, size): (usize, PromptSize)) -> Vec<usize> {
            let mut slices = Vec::new();
            while rows > 0 {
                let slice = slice((rows, size), 1024);
                slices.push(slice);
                rows -= slice;
            }

            slices
        }

        #[test]
        fn end_at_chunks_and_leave_no_tail_that_is_too_short() {
            let size = PromptSize {
                chunk: 512,
                pass: 4096,
                ring: 288,
                shortest: 320,
                fp4: false,
            };
            assert_eq!(slices((4096, size)), [1024; 4]);
            assert_eq!(slices((1300, size)), [1300]);
            assert_eq!(slices((1344, size)), [1024, 320]);
            for rows in 1..=4096 {
                let slices = slices((rows, size));
                assert_eq!(slices.iter().sum::<usize>(), rows);
                let (last, whole) = slices.split_last().unwrap();
                assert!(whole.iter().all(|slice| slice.is_multiple_of(512)));
                assert!(whole.is_empty() || *last >= size.shortest, "{rows}");
                assert!(slices.iter().all(|slice| *slice < 1024 + 320), "{rows}");
            }
        }

        #[test]
        fn are_a_whole_chunk_if_chunks_are_large() {
            let size = PromptSize {
                chunk: 1000,
                pass: 3000,
                ring: 288,
                shortest: 1,
                fp4: false,
            };
            assert_eq!(slices((3000, size)), [1000; 3]);
        }
    }

    mod cut {
        use super::super::{Piece, PromptSize, cut};

        const SIZE: PromptSize = PromptSize {
            chunk: 512,
            pass: 4096,
            ring: 288,
            shortest: 320,
            fp4: false,
        };

        /// Where a prompt is cut from a position on, with prefix reuse.
        fn cuts((mut at, length): (usize, usize)) -> Vec<usize> {
            let mut cuts = Vec::new();
            while at < length {
                at += match cut((length - at, Some(SIZE), true), 8) {
                    Piece::Pass(rows) | Piece::Window(rows) => rows,
                };
                cuts.push(at);
            }

            assert_eq!(at, length);
            cuts
        }

        #[test]
        fn ends_a_prompt_with_a_window_only_if_it_may_be_reused() {
            assert_eq!(cut((4096, Some(SIZE), false), 8), Piece::Pass(4096));
            assert_eq!(cut((4096, Some(SIZE), true), 8), Piece::Pass(4088));
            assert_eq!(cut((4097, Some(SIZE), true), 8), Piece::Pass(4096));
            assert_eq!(cut((320, Some(SIZE), true), 8), Piece::Pass(312));
            assert_eq!(cut((319, Some(SIZE), true), 8), Piece::Window(8));
            assert_eq!(cut((3, None, true), 8), Piece::Window(3));
            assert_eq!(cut((3, None, true), 2), Piece::Window(2));
            assert_eq!(cut((4096, Some(SIZE), true), 2), Piece::Pass(4094));
            let any = PromptSize {
                shortest: 1,
                fp4: false,
                ..SIZE
            };
            assert_eq!(cut((8, Some(any), true), 8), Piece::Window(8));
            assert_eq!(cut((9, Some(any), true), 8), Piece::Pass(1));
            assert_eq!(cut((8, Some(any), false), 8), Piece::Pass(8));
        }

        #[test]
        fn goes_on_from_any_cut_as_a_cold_run_does() {
            for length in [100, 320, 4096, 4097, 4104, 4105, 8200, 12_000, 12_289] {
                let cold = cuts((0, length));
                let whole = (1..).map(|pass| pass * 4096).take_while(|at| *at < length);
                assert!(whole.into_iter().all(|at| cold.contains(&at)), "{length}");
                for (index, at) in cold.iter().enumerate() {
                    assert_eq!(cuts((*at, length)), cold[index + 1..], "{length} from {at}");
                }
            }
        }
    }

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

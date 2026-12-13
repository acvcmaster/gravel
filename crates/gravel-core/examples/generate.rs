//! Answers one prompt with the whole model on one card, so that you can see it talk.
//!
//! ```text
//! cargo run --release -p gravel-core --example generate -- [OPTIONS] PROMPT
//!
//!   --pack PATH      the pack, models/qwen4-35b-a3b.gravel by default
//!   --card N         the CUDA ordinal, 1 by default
//!   --context N      tokens of context, 8192 by default
//!   --max N          the most tokens to generate, 256 by default
//!   --seed N         seeds the sampling, 0 by default
//!   --effort LEVEL   off, low, high or xhigh, high by default
//!   --greedy         take the best token every time, instead of the official sampling defaults
//!   --int8           dense weights as int8 rows instead of BF16
//!   --raw            continue the prompt as plain text, without the chat format
//! ```
//!
//! The answer goes to stdout, and the memory plan and the timing to stderr. Loading pins 18 GB of RAM.

#![allow(
    clippy::cast_precision_loss,
    clippy::unwrap_used,
    reason = "an example, which may stop on a bad argument"
)]

use gravel_core::decode::{
    Engine, EngineConfig, Generation, GenerationOptions, HostRequest, HostWeights, WindowTiming,
    open_card,
};
use gravel_kernels::dense::WeightFormat;
use gravel_kernels::head::Sampling;
use gravel_model::geometry::LAYERS;
use gravel_model::pack::{Pack, SectionKind};
use gravel_tokenizer::{
    Conversation, Message, ReasoningEffort, Role, SamplingDefaults, StreamDecoder, Tokenizer,
    TokenizerAssets, ids,
};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Writes one line to stderr.
macro_rules! note {
    ($($arg:tt)*) => {
        writeln!(std::io::stderr().lock(), $($arg)*).unwrap()
    };
}

/// The command line.
struct Options {
    /// The pack.
    pack: PathBuf,
    /// The CUDA ordinal.
    card: u32,
    /// Tokens of context.
    context: usize,
    /// The most tokens to generate.
    max: usize,
    /// Seeds the sampling.
    seed: u64,
    /// The reasoning effort.
    effort: ReasoningEffort,
    /// Whether to take the best token.
    greedy: bool,
    /// The dense weights' format.
    format: WeightFormat,
    /// Whether to skip the chat format.
    raw: bool,
    /// The prompt.
    prompt: String,
}

/// Reads the command line.
fn options() -> Result<Options, String> {
    let mut found = Options {
        pack: PathBuf::from("models/qwen4-35b-a3b.gravel"),
        card: 1,
        context: 8192,
        max: 256,
        seed: 0,
        effort: ReasoningEffort::High,
        greedy: false,
        format: WeightFormat::Bf16,
        raw: false,
        prompt: String::new(),
    };
    let mut arguments = std::env::args().skip(1);
    while let Some(argument) = arguments.next() {
        let mut value = || {
            arguments
                .next()
                .ok_or_else(|| format!("{argument} needs a value"))
        };
        let number = |text: String| {
            text.parse::<usize>()
                .map_err(|_| format!("{text} is not a number"))
        };
        match argument.as_str() {
            "--pack" => found.pack = PathBuf::from(value()?),
            "--card" => found.card = u32::try_from(number(value()?)?).unwrap_or(u32::MAX),
            "--context" => found.context = number(value()?)?,
            "--max" => found.max = number(value()?)?,
            "--seed" => found.seed = number(value()?)? as u64,
            "--effort" => {
                found.effort = match value()?.as_str() {
                    "off" => ReasoningEffort::Off,
                    "low" => ReasoningEffort::Low,
                    "high" => ReasoningEffort::High,
                    "xhigh" => ReasoningEffort::XHigh,
                    other => return Err(format!("unknown effort {other}")),
                }
            }
            "--greedy" => found.greedy = true,
            "--int8" => found.format = WeightFormat::Int8Rows,
            "--raw" => found.raw = true,
            other if other.starts_with("--") => return Err(format!("unknown option {other}")),
            prompt => {
                if !found.prompt.is_empty() {
                    return Err("more than one prompt: quote it".to_owned());
                }

                prompt.clone_into(&mut found.prompt);
            }
        }
    }

    if found.prompt.is_empty() {
        return Err("no prompt given".to_owned());
    }

    Ok(found)
}

/// Loads the tokenizer from the pack's copy of the checkpoint's files.
fn tokenizer(pack: &Pack) -> Result<Tokenizer, Box<dyn std::error::Error>> {
    let read = |name: &str| -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let location = pack
            .tensor((SectionKind::Blobs, name))
            .ok_or_else(|| format!("the pack has no {name}"))?;
        let mut bytes = vec![0; usize::try_from(location.range.length)?];
        pack.read((location.range.offset, &mut bytes))?;
        Ok(bytes)
    };
    Ok(Tokenizer::load(TokenizerAssets {
        tiktoken_model: &read("tiktoken.model")?,
        tokenizer_config: &read("tokenizer_config.json")?,
    })?)
}

/// Adds up where the windows' time went.
fn add((total, window): (&mut WindowTiming, WindowTiming)) {
    total.prepare += window.prepare;
    total.launch += window.launch;
    total.ngram += window.ngram;
    total.serve += window.serve;
    total.experts += window.experts;
    total.finish += window.finish;
}

/// Runs it.
fn run(options: &Options) -> Result<(), Box<dyn std::error::Error>> {
    let pack = Pack::open(&options.pack)?;
    let tokenizer = tokenizer(&pack)?;
    let prompt = if options.raw {
        tokenizer.encode_text(&options.prompt)
    } else {
        let conversation = Conversation {
            messages: vec![Message::text(Role::User, options.prompt.as_str())],
            reasoning_effort: Some(options.effort),
            ..Conversation::default()
        };
        tokenizer.render_prompt(&conversation)?.ids
    };

    let context = open_card(options.card)?;
    let start = Instant::now();
    let host = Arc::new(HostWeights::load(&HostRequest {
        pack: &pack,
        context: &context,
        keep_free: 1 << 30,
        threads: 6,
        layers: LAYERS,
        snapshots: 0,
    })?);
    let hosted = start.elapsed();
    let config = EngineConfig {
        format: options.format,
        ..EngineConfig::new(options.context)
    };
    let mut engine = Engine::load((&context, &pack, &host, &config))?;
    note!(
        "{}: experts in RAM after {:.1} s, the card ready after {:.1} s\n{}",
        context.device().name()?,
        hosted.as_secs_f64(),
        start.elapsed().as_secs_f64(),
        engine.plan()
    );

    let defaults = SamplingDefaults::OFFICIAL;
    let sampling = if options.greedy {
        Sampling::GREEDY
    } else {
        Sampling {
            temperature: defaults.temperature,
            top_k: defaults.top_k,
            top_p: defaults.top_p,
        }
    };
    let start = Instant::now();
    let mut generation = Generation::start((
        &mut engine,
        &prompt,
        GenerationOptions {
            sampling,
            seed: options.seed,
            max_tokens: options.max,
            stop: ids::STOP_TOKENS.to_vec(),
            images: std::sync::Arc::default(),
        },
    ))?;
    let prompted = start.elapsed();
    let mut decoder = StreamDecoder::new();
    let mut timing = WindowTiming::default();
    let mut windows = 0u32;
    let mut out = std::io::stdout().lock();
    let start = Instant::now();
    while let Some(token) = generation.next_token(&mut engine)? {
        if generation.generated() > 1 {
            add((&mut timing, generation.last_timing()));
            windows += 1;
        }

        if !tokenizer.is_special(token) || token == ids::THINK_CLOSE {
            write!(out, "{}", decoder.push_token((&tokenizer, token))?)?;
            out.flush()?;
        }
    }

    writeln!(out, "{}", decoder.finish())?;
    let elapsed = start.elapsed();
    drop(out);
    note!(
        "\n{} prompt tokens in {:.2} s; {} generated, {:?}",
        prompt.len(),
        prompted.as_secs_f64(),
        generation.generated(),
        generation.finish()
    );
    if windows > 0 {
        let mean = |part: Duration| part.as_secs_f64() * 1e3 / f64::from(windows);
        note!(
            "{windows} decode windows of 1 in {:.2} s, {:.1} tok/s; ms each: prepare {:.2}, launch {:.2}, \
             n-gram {:.2}, card and CPU experts {:.2} (of which CPU experts {:.2}), finish {:.2}",
            elapsed.as_secs_f64(),
            f64::from(windows) / elapsed.as_secs_f64(),
            mean(timing.prepare),
            mean(timing.launch),
            mean(timing.ngram),
            mean(timing.serve),
            mean(timing.experts),
            mean(timing.finish)
        );
    }

    note!("{:?}", engine.expert_counters());
    Ok(())
}

fn main() {
    let outcome = options()
        .map_err(Into::into)
        .and_then(|options| run(&options));
    if let Err(error) = outcome {
        note!("error: {error}");
        std::process::exit(1);
    }
}

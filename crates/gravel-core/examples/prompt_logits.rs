//! Writes the logits after prompts fed through the prompt path, so that two builds can be compared bit for bit.
//!
//! ```text
//! cargo run --release -p gravel-core --example prompt_logits -- TEXT OUT [--pack PATH] [--card N] [--bf16]
//!     [--context N] [--lengths N,N,...] [--size CHUNK:PASS:RING]
//! ```
//!
//! Each length feeds the first tokens of TEXT as a new sequence, and appends the BF16 logits of its last token,
//! `u16 [248320]` little-endian, to OUT. It prints the top token and a hash of the logits for each length.

#![allow(
    clippy::unwrap_used,
    reason = "an example, which may stop on a bad argument"
)]

use gravel_core::decode::{
    Engine, EngineConfig, HostRequest, HostWeights, PromptRequest, PromptSize, open_card,
};
use gravel_kernels::dense::WeightFormat;
use gravel_kernels::head::Sampling;
use gravel_model::geometry::LAYERS;
use gravel_model::pack::{Pack, SectionKind};
use gravel_tokenizer::{Tokenizer, TokenizerAssets};
use std::io::Write;
use std::sync::Arc;

/// Writes one line to stdout.
macro_rules! say {
    ($($arg:tt)*) => {
        writeln!(std::io::stdout().lock(), $($arg)*).unwrap()
    };
}

/// The value after an option.
fn option<'a>((arguments, name): (&'a [String], &str)) -> Option<&'a str> {
    let at = arguments.iter().position(|argument| argument == name)?;
    arguments.get(at + 1).map(String::as_str)
}

/// Numbers with a separator.
fn numbers((text, separator): (&str, char)) -> Vec<usize> {
    text.split(separator)
        .map(|number| number.parse().unwrap())
        .collect()
}

/// Loads the tokenizer from the pack.
fn tokenizer(pack: &Pack) -> Tokenizer {
    let read = |name: &str| {
        let location = pack.tensor((SectionKind::Blobs, name)).unwrap();
        let mut bytes = vec![0; usize::try_from(location.range.length).unwrap()];
        pack.read((location.range.offset, &mut bytes)).unwrap();
        bytes
    };
    Tokenizer::load(TokenizerAssets {
        tiktoken_model: &read("tiktoken.model"),
        tokenizer_config: &read("tokenizer_config.json"),
    })
    .unwrap()
}

/// The logits of the last token of a prompt fed as a new sequence, as BF16 bits.
fn last_logits((engine, tokens): (&mut Engine, &[u32])) -> Vec<u16> {
    engine.begin_sequence().unwrap();
    let pass = engine.prompt_size().unwrap().pass;
    let count = tokens.chunks(pass).count();
    for (index, part) in tokens.chunks(pass).enumerate() {
        let request = PromptRequest {
            tokens: part,
            choose: (index + 1 == count).then_some((Sampling::GREEDY, 0.0)),
        };
        engine.prompt(&request).unwrap();
    }

    engine.logits(0).unwrap()
}

/// The FNV-1a hash of BF16 bits.
fn hash(bits: &[u16]) -> u64 {
    bits.iter()
        .flat_map(|bits| bits.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let get = |name: &str| option((&arguments, name));
    let pack = Pack::open(
        get("--pack")
            .unwrap_or("models/qwen4-35b-a3b.v2.gravel")
            .as_ref(),
    )
    .unwrap();
    let text = std::fs::read_to_string(&arguments[0]).unwrap();
    let tokens = tokenizer(&pack).encode_text(&text);
    let size = numbers((get("--size").unwrap_or("512:4096:288"), ':'));
    let context = open_card(get("--card").map_or(0, |card| card.parse().unwrap())).unwrap();
    let host = Arc::new(
        HostWeights::load(&HostRequest {
            pack: &pack,
            context: &context,
            keep_free: 1 << 30,
            threads: 6,
            layers: LAYERS,
            snapshots: 0,
        })
        .unwrap(),
    );
    let config = EngineConfig {
        format: if arguments.iter().any(|argument| argument == "--bf16") {
            WeightFormat::Bf16
        } else {
            WeightFormat::Int8Rows
        },
        prompt: Some(PromptSize {
            chunk: size[0],
            pass: size[1],
            ring: size[2],
            shortest: 1,
            fp4: false,
        }),
        ..EngineConfig::new(get("--context").map_or(32_768, |text| text.parse().unwrap()))
    };
    let mut engine = Engine::load((&context, &pack, &host, &config)).unwrap();
    let mut out = std::fs::File::create(&arguments[1]).unwrap();
    say!(
        "{}, {:?} dense weights, {} tokens of text",
        context.device().name().unwrap(),
        config.format,
        tokens.len()
    );
    let lengths = numbers((get("--lengths").unwrap_or("1000,4096,16384"), ','));
    for length in lengths.into_iter().filter(|length| *length <= tokens.len()) {
        let logits = last_logits((&mut engine, &tokens[..length]));
        let bytes: Vec<u8> = logits.iter().flat_map(|bits| bits.to_le_bytes()).collect();
        out.write_all(&bytes).unwrap();
        let top = logits
            .iter()
            .map(|bits| f32::from_bits(u32::from(*bits) << 16))
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(&right.1))
            .map_or(0, |(index, _)| index);
        say!(
            "{length:>6} tokens: top token {top}, logits hash {:016x}",
            hash(&logits)
        );
    }
}

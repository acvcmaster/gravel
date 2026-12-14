//! Measures how many tokens a window gives with a drafter on given prompts. It measures acceptance and not speed.
//!
//! ```text
//! cargo run --release -p gravel-core --example draft_acceptance -- PROMPTS DRAFTER [--sampled] [--policy]
//!     [--pack PATH] [--card N] [--bf16]
//! ```
//!
//! PROMPTS is a JSON array of `{"dataset": NAME, "max_tokens": N, "turns": [TEXT, ...]}`. DRAFTER is `dflash2` or `mtp`.
//! Thinking is on, as in the published figures. `--sampled` uses T=1, top-p 0.95 and top-k 20 instead of greedy. Without
//! `--policy`, every window verifies as many drafts as the drafter makes, as in the published figures.
//!
//! It prints a line for each turn and then, for each dataset and for all of them, the tokens divided by the windows. A later turn
//! gets the answers of the earlier ones without their reasoning.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_precision_loss,
    reason = "an example, which may stop on a bad argument"
)]

use gravel_core::decode::{
    Engine, EngineConfig, Generation, GenerationOptions, HostRequest, HostWeights, PromptSize,
    open_card,
};
use gravel_core::draft::{DraftConfig, DraftCounters, DrafterKind};
use gravel_kernels::dense::WeightFormat;
use gravel_kernels::head::Sampling;
use gravel_model::geometry::LAYERS;
use gravel_model::pack::{Pack, SectionKind};
use gravel_tokenizer::{Conversation, Message, Role, Tokenizer, TokenizerAssets, ids};
use std::collections::BTreeMap;
use std::io::Write;
use std::sync::Arc;

/// Writes one line to stdout.
macro_rules! say {
    ($($arg:tt)*) => {
        writeln!(std::io::stdout().lock(), $($arg)*).unwrap()
    };
}

/// Tokens of context. Enough for two turns of the longest answers.
const CONTEXT: usize = 8192;

/// The official sampling.
const OFFICIAL: Sampling = Sampling {
    temperature: 1.0,
    top_k: 20,
    top_p: 0.95,
};

/// What one run of a prompt gave: tokens, windows, and the kept and the proposed drafts at each position.
#[derive(Clone, Copy, Debug, Default)]
struct Tally {
    /// Turns.
    turns: usize,
    /// Tokens generated after the first one, which comes from the prompt.
    tokens: u64,
    /// Windows they took.
    windows: u64,
    /// Drafts kept, by position.
    kept: [u64; 7],
    /// Drafts verified, by position.
    proposed: [u64; 7],
}

impl Tally {
    /// Adds what was counted between two moments.
    fn add(&mut self, (now, before): (&DraftCounters, &DraftCounters)) {
        self.turns += 1;
        self.tokens += now.tokens - before.tokens;
        self.windows += now.windows - before.windows;
        for position in 0..self.kept.len() {
            self.kept[position] += now.kept[position] - before.kept[position];
            self.proposed[position] += now.proposed[position] - before.proposed[position];
        }
    }

    /// Tokens per window.
    fn length(&self) -> f64 {
        self.tokens as f64 / self.windows.max(1) as f64
    }
}

/// Reads the tokenizer out of the pack.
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

/// Generates the answer to a conversation.
fn answer((engine, prompt, options): (&mut Engine, &[u32], GenerationOptions)) -> Vec<u32> {
    let mut generation = Generation::start((engine, prompt, options)).unwrap();
    std::iter::from_fn(|| generation.next_token(engine).unwrap()).collect()
}

/// The part of an answer after its reasoning.
fn visible((tokenizer, tokens): (&Tokenizer, &[u32])) -> String {
    let start = tokens
        .iter()
        .position(|token| *token == ids::THINK_CLOSE)
        .map_or(tokens.len(), |at| at + 1);
    let end = tokens
        .iter()
        .position(|token| ids::STOP_TOKENS.contains(token))
        .unwrap_or(tokens.len())
        .max(start);
    tokenizer
        .decode(&tokens[start..end])
        .unwrap()
        .trim()
        .to_owned()
}

/// Prints the totals.
fn report(tallies: &BTreeMap<String, Tally>) {
    for (name, tally) in tallies {
        let rates: Vec<f64> = tally
            .kept
            .iter()
            .zip(&tally.proposed)
            .filter(|(_, proposed)| **proposed > 0)
            .map(|(kept, proposed)| *kept as f64 / *proposed as f64)
            .collect();
        say!(
            "{name}: {} turns, {} tokens in {} windows, {:.3} per window, kept by position {rates:.3?}",
            tally.turns,
            tally.tokens,
            tally.windows,
            tally.length()
        );
    }
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let has = |name: &str| arguments.iter().any(|argument| argument == name);
    let get = |name: &str| {
        let at = arguments.iter().position(|argument| argument == name)?;
        arguments.get(at + 1).map(String::as_str)
    };
    let prompts: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&arguments[0]).unwrap()).unwrap();
    let kind = match arguments[1].as_str() {
        "dflash2" => DrafterKind::Dflash2,
        "mtp" => DrafterKind::Mtp,
        other => panic!("{other} is neither dflash2 nor mtp"),
    };
    let sampling = if has("--sampled") {
        OFFICIAL
    } else {
        Sampling::GREEDY
    };
    let pack = Pack::open(
        get("--pack")
            .unwrap_or("models/qwen4-35b-a3b.gravel")
            .as_ref(),
    )
    .unwrap();
    let tokenizer = tokenizer(&pack);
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
        format: if has("--bf16") {
            WeightFormat::Bf16
        } else {
            WeightFormat::Int8Rows
        },
        prompt: Some(PromptSize {
            chunk: 512,
            pass: 4096,
            ring: 288,
            shortest: 320,
            fp4: false,
        }),
        drafter: Some(DraftConfig {
            kind,
            drafts: (!has("--policy")).then_some(7),
        }),
        ..EngineConfig::new(CONTEXT)
    };
    let mut engine = Engine::load((&context, &pack, &host, &config)).unwrap();
    say!("{arguments:?}, {:?}", config.format);
    let mut tallies: BTreeMap<String, Tally> = BTreeMap::new();
    for (index, entry) in prompts.as_array().unwrap().iter().enumerate() {
        let dataset = entry["dataset"].as_str().unwrap().to_owned();
        let limit = usize::try_from(entry["max_tokens"].as_u64().unwrap()).unwrap();
        let mut conversation = Conversation::default();
        for (turn, text) in entry["turns"].as_array().unwrap().iter().enumerate() {
            let text = text.as_str().unwrap();
            conversation.messages.push(Message::text(Role::User, text));
            let prompt = tokenizer.render_prompt(&conversation).unwrap().ids;
            let options = GenerationOptions {
                sampling,
                seed: index as u64,
                max_tokens: limit.min(CONTEXT.saturating_sub(prompt.len() + 1)),
                stop: ids::STOP_TOKENS.to_vec(),
                images: Arc::default(),
            };
            let before = engine.draft_counters();
            let tokens = answer((&mut engine, &prompt, options));
            let now = engine.draft_counters();
            let mut tally = Tally::default();
            tally.add((&now, &before));
            say!(
                "{dataset}\t{index}.{turn}\t{} prompt\t{}\t{}\t{:.3}",
                prompt.len(),
                tally.tokens,
                tally.windows,
                tally.length()
            );
            for name in [dataset.as_str(), "all"] {
                tallies
                    .entry(name.to_owned())
                    .or_default()
                    .add((&now, &before));
            }

            let reply = visible((&tokenizer, &tokens));
            conversation
                .messages
                .push(Message::text(Role::Assistant, reply));
        }
    }

    report(&tallies);
}

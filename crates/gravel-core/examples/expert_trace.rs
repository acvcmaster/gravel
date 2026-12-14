//! Records the routes of every window of chats that change their topic, for `expert_replay`.
//!
//! ```text
//! cargo run --release -p gravel-core --example expert_trace -- OUTPUT.jsonl [--drafter dflash2|mtp|none] [--tokens N]
//!     [--pack PATH] [--card N] [--peer N] [--copies N] [--context N]
//! ```
//!
//! Three chats of four turns each. Every turn asks for something else than the one before it, and the answers of
//! earlier turns stay in the conversation. Sampling is the official one, with reasoning off. The first line of the
//! output describes the engine; every other line is one window or the last chunk of a prompt pass:
//!
//! `{"chat", "turn", "kind": "decode"|"prompt", "rows", "tokens": [rows], "routes": [40 * rows * 8], "runners": "0112...", "us", "at_us"}`
//!
//! `runners` has one digit per route: 0 for the CPU, 1 for the main card, 2 for the second card, as the tables were at the
//! window's start. `us` is the window's time as the host saw it, from its boundary to its routes, and `at_us` when it began.

#![allow(
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    reason = "an example, which may stop on a bad argument"
)]

use gravel_core::decode::{
    Engine, EngineConfig, Generation, GenerationOptions, HostRequest, HostWeights, PromptSize,
    open_card,
};
use gravel_core::draft::{DraftConfig, DrafterKind};
use gravel_core::experts::peer::PeerConfig;
use gravel_core::experts::trace::{PassKind, WindowRecord};
use gravel_kernels::dense::WeightFormat;
use gravel_kernels::head::Sampling;
use gravel_model::geometry::LAYERS;
use gravel_model::pack::{Pack, SectionKind};
use gravel_tokenizer::{
    Conversation, Message, ReasoningEffort, Role, Tokenizer, TokenizerAssets, ids,
};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::Arc;

/// The chats, each a list of user turns that change the topic.
const CHATS: [[&str; 4]; 3] = [
    [
        "How does a sourdough starter work, and why does it sometimes smell like acetone?",
        "Different question: write a Rust function that splits one CSV line into fields, with quoted fields and escaped quotes.",
        "Now something else entirely. What were the main causes of the French Revolution?",
        "Give me a JSON array of 12 well known hiking trails, each with name, country, length_km, difficulty and best_season.",
    ],
    [
        "Escreve um poema curto sobre o inverno em Lisboa, com rima.",
        "Switching topics: compute the integral of x^2 e^x step by step.",
        "Write a SQL query that finds, for each customer, the three most recent orders and their totals, with the tables you assume.",
        "Back to the poem: translate it into English and explain its meter.",
    ],
    [
        "Plan a three day trip to Kyoto for someone who likes gardens and food.",
        "Explain how TCP congestion control works, from slow start to fast recovery.",
        "Write a Python class for a bank account with deposits, withdrawals, an overdraft limit and unit tests.",
        "Make a markdown table that compares Rust, Go, Python, Java and C++ on speed, safety, tooling and learning curve.",
    ],
];

/// The official sampling.
const OFFICIAL: Sampling = Sampling {
    temperature: 1.0,
    top_k: 20,
    top_p: 0.95,
};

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

/// Loads the engine that the arguments describe. Returns it with a description of it.
fn load((arguments, pack): (&[String], &Pack)) -> (Engine, serde_json::Value) {
    let get = |name: &str| {
        let at = arguments.iter().position(|argument| argument == name)?;
        arguments.get(at + 1).map(String::as_str)
    };
    let kind = match get("--drafter").unwrap_or("dflash2") {
        "dflash2" => Some(DrafterKind::Dflash2),
        "mtp" => Some(DrafterKind::Mtp),
        "none" => None,
        other => panic!("{other} is not dflash2, mtp or none"),
    };
    let context = open_card(get("--card").map_or(0, |card| card.parse().unwrap())).unwrap();
    let host = Arc::new(
        HostWeights::load(&HostRequest {
            pack,
            context: &context,
            keep_free: 1 << 30,
            threads: 6,
            layers: LAYERS,
            snapshots: 0,
        })
        .unwrap(),
    );
    let has_peer = get("--peer").is_some();
    let copies =
        get("--copies").map_or(if has_peer { 8 } else { 32 }, |text| text.parse().unwrap());
    let config = EngineConfig {
        format: WeightFormat::Int8Rows,
        prompt: Some(PromptSize {
            chunk: 512,
            pass: 4096,
            ring: 288,
            shortest: 320,
            fp4: false,
        }),
        drafter: kind.map(DraftConfig::new),
        copies_per_window: copies,
        peer: get("--peer").map(|card| PeerConfig::new(open_card(card.parse().unwrap()).unwrap())),
        ..EngineConfig::new(get("--context").map_or(32_768, |text| text.parse().unwrap()))
    };
    let mut engine = Engine::load((&context, pack, &host, &config)).unwrap();
    engine.record_routes();
    let header = serde_json::json!({
        "card": context.device().name().unwrap(),
        "slots": engine.plan().slots,
        "copies_per_window": copies,
        "drafter": get("--drafter").unwrap_or("dflash2"),
        "peer": has_peer,
        "arguments": arguments,
    });
    (engine, header)
}

/// Writes the windows of one turn.
fn write((output, chat, turn, records): (&mut impl Write, usize, usize, Vec<WindowRecord>)) {
    for record in records {
        let runners: String = record
            .runners
            .iter()
            .map(|runner| char::from(b'0' + *runner as u8))
            .collect();
        let line = serde_json::json!({
            "chat": chat,
            "turn": turn,
            "kind": match record.kind {
                PassKind::Decode => "decode",
                PassKind::Prompt => "prompt",
                PassKind::Traced => "traced",
            },
            "rows": record.rows,
            "tokens": record.tokens,
            "routes": record.routes,
            "runners": runners,
            "us": record.elapsed.as_micros() as u64,
            "at_us": record.began.as_micros() as u64,
        });
        writeln!(output, "{line}").unwrap();
    }
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let get = |name: &str| {
        let at = arguments.iter().position(|argument| argument == name)?;
        arguments.get(at + 1).map(String::as_str)
    };
    let pack = Pack::open(
        get("--pack")
            .unwrap_or("models/qwen4-35b-a3b.v2.gravel")
            .as_ref(),
    )
    .unwrap();
    let tokenizer = tokenizer(&pack);
    let (mut engine, header) = load((&arguments[1..], &pack));
    let mut output = BufWriter::new(File::create(&arguments[0]).unwrap());
    writeln!(output, "{header}").unwrap();
    let max_tokens = get("--tokens").map_or(320, |text| text.parse().unwrap());
    for (chat, turns) in CHATS.iter().enumerate() {
        let mut messages = Vec::new();
        for (turn, text) in turns.iter().enumerate() {
            messages.push(Message::text(Role::User, *text));
            let conversation = Conversation {
                messages: messages.clone(),
                reasoning_effort: Some(ReasoningEffort::Off),
                ..Conversation::default()
            };
            let prompt = tokenizer.render_prompt(&conversation).unwrap().ids;
            let options = GenerationOptions {
                sampling: OFFICIAL,
                seed: (chat * 4 + turn) as u64,
                max_tokens,
                stop: ids::STOP_TOKENS.to_vec(),
                images: Arc::default(),
            };
            let mut generation = Generation::start((&mut engine, &prompt, options)).unwrap();
            let mut answer = Vec::new();
            while let Some(token) = generation.next_token(&mut engine).unwrap() {
                answer.push(token);
            }

            let counters = engine.expert_counters();
            writeln!(
                std::io::stderr().lock(),
                "chat {chat} turn {turn}: {} prompt and {} answer tokens, CPU evaluations so far {} of {}",
                prompt.len(),
                answer.len(),
                counters.host.evaluations,
                counters.card.evaluations
            )
            .unwrap();
            let kept: Vec<u32> = answer
                .iter()
                .copied()
                .filter(|token| !ids::STOP_TOKENS.contains(token))
                .collect();
            messages.push(Message::text(
                Role::Assistant,
                tokenizer.decode(&kept).unwrap(),
            ));
            write((&mut output, chat, turn, engine.take_routes()));
        }
    }

    output.flush().unwrap();
}

//! Measures how well the router of a later layer, applied to the input of an earlier layer's experts, foresees the
//! experts of the later layer, and writes a trace with those guesses for `expert_replay`.
//!
//! ```text
//! cargo run --release -p gravel-core --example router_ahead -- OUTPUT.jsonl [--tokens N] [--pack PATH] [--window-us US] [--gap-us US]
//! ```
//!
//! The chats of `expert_trace` are answered first, with the official sampling. Then the last turn of each, prompt and
//! answer, runs again one token at a time and layer by layer, which leaves the input of every layer's experts to be
//! read. On the CPU, the BF16 router of layer `l + k` multiplies the input of layer `l`, and its best `K` experts are
//! compared with the experts that layer `l + k` really took.
//!
//! The output has the form of `expert_trace`, plus `ahead`: for each layer `l` below 39, the 24 best experts of layer
//! `l + 1` from the input of layer `l`. Windows have no time of their own here, so each gets `--window-us`, with
//! `--gap-us` between two. Only the last 512 tokens of a prompt are written, as one pass, as the prompt path would
//! give them to the tiers.

#![allow(
    clippy::unwrap_used,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "a measurement, which may stop on a bad argument"
)]
#![allow(clippy::float_cmp, reason = "ties of BF16 logits are exact equalities")]

use gravel_core::decode::{
    Engine, EngineConfig, Generation, GenerationOptions, HostRequest, HostWeights, PromptSize,
    open_card,
};
use gravel_core::experts::trace::{PassKind, WindowRecord};
use gravel_kernels::dense::WeightFormat;
use gravel_kernels::head::Sampling;
use gravel_model::geometry::{EXPERTS_PER_LAYER, EXPERTS_PER_TOKEN, HIDDEN, LAYERS};
use gravel_model::pack::{Pack, SectionKind};
use gravel_tokenizer::{
    Conversation, Message, ReasoningEffort, Role, Tokenizer, TokenizerAssets, ids,
};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::Arc;

/// The chats of `expert_trace`.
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

/// Layers ahead that are measured.
const AHEAD: [usize; 3] = [1, 2, 3];
/// Experts fetched per layer that are measured.
const FETCHED: [usize; 4] = [8, 12, 16, 24];
/// Guesses written for each layer.
const WRITTEN: usize = 24;
/// Rows of the last pass of a prompt.
const CHUNK: usize = 512;

/// The official sampling.
const OFFICIAL: Sampling = Sampling {
    temperature: 1.0,
    top_k: 20,
    top_p: 0.95,
};

/// Writes one line to stdout.
macro_rules! say {
    ($($arg:tt)*) => {
        writeln!(std::io::stdout().lock(), $($arg)*).unwrap()
    };
}

/// Reads a blob of the pack.
fn blob((pack, name): (&Pack, &str)) -> Vec<u8> {
    let location = pack.tensor((SectionKind::Blobs, name)).unwrap();
    let mut bytes = vec![0; usize::try_from(location.range.length).unwrap()];
    pack.read((location.range.offset, &mut bytes)).unwrap();
    bytes
}

/// Reads the tokenizer out of the pack.
fn tokenizer(pack: &Pack) -> Tokenizer {
    Tokenizer::load(TokenizerAssets {
        tiktoken_model: &blob((pack, "tiktoken.model")),
        tokenizer_config: &blob((pack, "tokenizer_config.json")),
    })
    .unwrap()
}

/// The routers of every layer, `[256][2048]` each, as `f32`.
fn routers(pack: &Pack) -> Vec<Vec<f32>> {
    (0..LAYERS)
        .map(|layer| {
            let name = format!("model.language_model.layers.{layer}.mlp.gate.weight");
            let location = pack.tensor((SectionKind::Dense, &name)).unwrap();
            let mut bytes = vec![0u8; usize::try_from(location.range.length).unwrap()];
            pack.read((location.range.offset, &mut bytes)).unwrap();
            assert_eq!(bytes.len(), EXPERTS_PER_LAYER * HIDDEN * 2);
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16))
                .collect()
        })
        .collect()
}

/// The logits of a router on an input, FP32.
fn logits((router, input): (&[f32], &[f32])) -> Vec<f32> {
    router
        .as_chunks::<HIDDEN>()
        .0
        .iter()
        .map(|row| row.iter().zip(input).map(|(w, x)| w * x).sum())
        .collect()
}

/// The experts of logits, best first, ties to the lower expert.
fn order(logits: &[f32]) -> Vec<u8> {
    let mut ranked: Vec<(f32, u8)> = logits.iter().copied().zip(0..=255u8).collect();
    ranked.sort_by(|left, right| right.0.total_cmp(&left.0).then(left.1.cmp(&right.1)));
    ranked.into_iter().map(|(_, expert)| expert).collect()
}

/// Rounds to BF16, to nearest even, as `f32_to_bf16` of the kernels does. Both zeros are the same logit there.
fn bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    let rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
    let value = f32::from_bits(rounded);
    if value == 0.0 { 0.0 } else { value }
}

/// The experts of a router on an input, best first.
fn ranked((router, input): (&[f32], &[f32])) -> Vec<u8> {
    order(&logits((router, input)))
}

/// What one row gave: for each layer, the ranking of its own router, and of the routers ahead.
struct Row {
    /// `[layer][ahead index]`: the experts of layer `layer + AHEAD[ahead]`, best first, from the input of `layer`.
    ahead: Vec<Vec<Vec<u8>>>,
    /// `[layer]`: the experts of the layer's own router, best first.
    own: Vec<Vec<u8>>,
    /// `[layer]`: the same with the logits rounded to BF16 as the card rounds them, ties to the lower expert.
    own_bf16: Vec<Vec<u8>>,
    /// `[layer]`: whether the eighth and ninth logits round to the same BF16 value.
    tied: Vec<bool>,
}

/// Ranks the experts of one row of a traced window.
fn rank_row((routers, record, row): (&[Vec<f32>], &WindowRecord, usize)) -> Row {
    let inputs: Vec<Vec<f32>> = record
        .inputs
        .iter()
        .map(|layer| {
            layer[row * HIDDEN..(row + 1) * HIDDEN]
                .iter()
                .map(|bits| f32::from_bits(u32::from(*bits) << 16))
                .collect()
        })
        .collect();
    let own_logits: Vec<Vec<f32>> = (0..LAYERS)
        .map(|layer| logits((&routers[layer], &inputs[layer])))
        .collect();
    let own = own_logits.iter().map(|logits| order(logits)).collect();
    let rounded: Vec<Vec<f32>> = own_logits
        .iter()
        .map(|logits| logits.iter().map(|logit| bf16(*logit)).collect())
        .collect();
    let own_bf16: Vec<Vec<u8>> = rounded.iter().map(|logits| order(logits)).collect();
    let tied = rounded
        .iter()
        .zip(&own_bf16)
        .map(|(logits, ranks)| {
            logits[usize::from(ranks[EXPERTS_PER_TOKEN - 1])]
                == logits[usize::from(ranks[EXPERTS_PER_TOKEN])]
        })
        .collect();
    let ahead = (0..LAYERS)
        .map(|layer| {
            AHEAD
                .iter()
                .filter(|ahead| layer + *ahead < LAYERS)
                .map(|ahead| ranked((&routers[layer + ahead], &inputs[layer])))
                .collect()
        })
        .collect();
    Row {
        ahead,
        own,
        own_bf16,
        tied,
    }
}

/// The experts that a layer really took in a row.
fn taken((record, layer, row): (&WindowRecord, usize, usize)) -> &[u16] {
    let at = (layer * record.rows + row) * EXPERTS_PER_TOKEN;
    &record.routes[at..at + EXPERTS_PER_TOKEN]
}

/// Counts over all rows.
#[derive(Default)]
struct Tally {
    /// Rows and layers.
    layers: usize,
    /// Of them, those whose own router's best 8 were the experts taken.
    own_exact: usize,
    /// The same with the logits rounded to BF16, ties to the lower expert.
    own_exact_bf16: usize,
    /// Rows and layers whose eighth and ninth logits round to the same BF16 value.
    tied: usize,
    /// Of them, those whose own router's best 8 in FP32 were the experts taken.
    tied_exact: usize,
    /// `[ahead][fetched]`: experts taken that were among the best, and experts taken, over the layers that have that layer ahead.
    found: [[usize; FETCHED.len()]; AHEAD.len()],
    /// `[ahead]`: experts taken.
    taken: [usize; AHEAD.len()],
    /// `[ahead][fetched]` by thirds of the layers.
    found_by_third: [[[usize; FETCHED.len()]; AHEAD.len()]; 3],
    /// `[ahead]` by thirds of the layers.
    taken_by_third: [[usize; AHEAD.len()]; 3],
}

impl Tally {
    /// Counts one row.
    fn add(&mut self, (record, ranks): (&WindowRecord, &Row)) {
        for layer in 0..LAYERS {
            self.layers += 1;
            let mut own: Vec<u16> = ranks.own[layer][..EXPERTS_PER_TOKEN]
                .iter()
                .map(|expert| u16::from(*expert))
                .collect();
            own.sort_unstable();
            let is_exact = own == taken((record, layer, 0));
            self.own_exact += usize::from(is_exact);
            let mut own: Vec<u16> = ranks.own_bf16[layer][..EXPERTS_PER_TOKEN]
                .iter()
                .map(|expert| u16::from(*expert))
                .collect();
            own.sort_unstable();
            self.own_exact_bf16 += usize::from(own == taken((record, layer, 0)));
            self.tied += usize::from(ranks.tied[layer]);
            self.tied_exact += usize::from(ranks.tied[layer] && is_exact);

            for (index, ahead) in AHEAD.iter().enumerate() {
                let Some(guess) = ranks.ahead[layer].get(index) else {
                    continue;
                };
                let real = taken((record, layer + ahead, 0));
                let third = (layer + ahead) * 3 / LAYERS;
                self.taken[index] += EXPERTS_PER_TOKEN;
                self.taken_by_third[third][index] += EXPERTS_PER_TOKEN;
                for (place, fetched) in FETCHED.iter().enumerate() {
                    let found = real
                        .iter()
                        .filter(|expert| guess[..*fetched].contains(&(**expert as u8)))
                        .count();
                    self.found[index][place] += found;
                    self.found_by_third[third][index][place] += found;
                }
            }
        }
    }
}

/// Loads the engine without a drafter, and describes it.
fn load(pack: &Pack) -> (Engine, serde_json::Value) {
    let context = open_card(0).unwrap();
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
    let config = EngineConfig {
        format: WeightFormat::Int8Rows,
        prompt: Some(PromptSize {
            chunk: 512,
            pass: 4096,
            ring: 288,
            shortest: 320,
            fp4: false,
        }),
        ..EngineConfig::new(8192)
    };
    let engine = Engine::load((&context, pack, &host, &config)).unwrap();
    let header = serde_json::json!({
        "card": context.device().name().unwrap(),
        "slots": engine.plan().slots,
        "copies_per_window": config.copies_per_window,
        "drafter": "none",
        "router_ahead": true,
    });
    (engine, header)
}

/// Answers the turns of a chat and returns the prompt and the answer of the last one.
fn answer(
    (engine, tokenizer, chat, max_tokens): (&mut Engine, &Tokenizer, usize, usize),
) -> (Vec<u32>, Vec<u32>) {
    let mut messages = Vec::new();
    let mut last = (Vec::new(), Vec::new());
    for (turn, text) in CHATS[chat].iter().enumerate() {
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
        let mut generation = Generation::start((&mut *engine, &prompt, options)).unwrap();
        let mut answer = Vec::new();
        while let Some(token) = generation.next_token(engine).unwrap() {
            answer.push(token);
        }

        let kept: Vec<u32> = answer
            .iter()
            .copied()
            .filter(|token| !ids::STOP_TOKENS.contains(token))
            .collect();
        messages.push(Message::text(
            Role::Assistant,
            tokenizer.decode(&kept).unwrap(),
        ));
        last = (prompt, answer);
    }

    last
}

/// Runs tokens again one at a time and layer by layer, and ranks the experts of every row by the routers.
fn trace(
    (engine, routers, tokens): (&mut Engine, &[Vec<f32>], &[u32]),
) -> (Vec<WindowRecord>, Vec<Row>) {
    engine.record_routes();
    engine.take_routes();
    engine.begin_sequence().unwrap();
    for token in tokens {
        engine.traced_window((&[*token], None)).unwrap();
        engine.commit(1).unwrap();
    }

    let records: Vec<WindowRecord> = engine
        .take_routes()
        .into_iter()
        .filter(|record| record.kind == PassKind::Traced)
        .collect();
    let ranks = std::thread::scope(|scope| {
        let parts: Vec<_> = records
            .chunks(records.len().div_ceil(6).max(1))
            .map(|part| {
                scope.spawn(move || {
                    part.iter()
                        .map(|record| rank_row((routers, record, 0)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        parts
            .into_iter()
            .flat_map(|part| part.join().unwrap())
            .collect()
    });
    (records, ranks)
}

/// When windows begin and how long they take, in microseconds: the next start, the length and the gap.
type Clock = (u64, u64, u64);

/// The windows of a chat that ran layer by layer, with the rankings of their rows.
type Traced<'a> = (&'a [WindowRecord], &'a [Row]);

/// Writes the last pass of a prompt and then the answer window by window, for `expert_replay`.
fn write(
    (output, chat, prompt, traced, clock): (&mut impl Write, usize, &[u32], Traced<'_>, &mut Clock),
) {
    let (records, ranks) = traced;
    let first = prompt.len().saturating_sub(CHUNK);
    let pass: Vec<&WindowRecord> = records[first..prompt.len()].iter().collect();
    let mut pass_routes = Vec::new();
    for layer in 0..LAYERS {
        for record in &pass {
            pass_routes.extend_from_slice(taken((record, layer, 0)));
        }
    }

    let line = serde_json::json!({
        "chat": chat, "turn": 3, "kind": "prompt", "rows": pass.len(),
        "tokens": &prompt[first..], "routes": pass_routes,
        "runners": "1".repeat(pass_routes.len()), "us": clock.1, "at_us": clock.0,
    });
    writeln!(output, "{line}").unwrap();
    clock.0 += clock.1 + clock.2;
    for (record, rank) in records.iter().zip(ranks).skip(prompt.len()) {
        let ahead: Vec<Vec<u8>> = (0..LAYERS - 1)
            .map(|layer| rank.ahead[layer][0][..WRITTEN].to_vec())
            .collect();
        let line = serde_json::json!({
            "chat": chat, "turn": 3, "kind": "decode", "rows": 1,
            "tokens": record.tokens, "routes": record.routes,
            "runners": "1".repeat(record.routes.len()), "us": clock.1, "at_us": clock.0,
            "ahead": ahead,
        });
        writeln!(output, "{line}").unwrap();
        clock.0 += clock.1 + clock.2;
    }
}

/// Prints the shares found.
fn report(tally: &Tally) {
    say!(
        "own router, best 8 = experts taken: {:.2}% of {} rows and layers",
        100.0 * tally.own_exact as f64 / tally.layers.max(1) as f64,
        tally.layers
    );
    say!(
        "own router with the logits rounded to BF16, ties to the lower expert: {:.2}%",
        100.0 * tally.own_exact_bf16 as f64 / tally.layers.max(1) as f64
    );
    say!(
        "rows and layers whose eighth and ninth logits are the same in BF16: {:.2}%, of them {:.2}% exact in FP32",
        100.0 * tally.tied as f64 / tally.layers.max(1) as f64,
        100.0 * tally.tied_exact as f64 / tally.tied.max(1) as f64
    );
    let share = |(found, taken): (usize, usize)| 100.0 * found as f64 / taken.max(1) as f64;
    for (index, ahead) in AHEAD.iter().enumerate() {
        let all: Vec<String> = FETCHED
            .iter()
            .zip(tally.found[index])
            .map(|(fetched, found)| {
                format!("best {fetched}: {:.1}%", share((found, tally.taken[index])))
            })
            .collect();
        say!(
            "router {ahead} layers ahead, share of the experts taken that are found: {}",
            all.join(", ")
        );
        for third in 0..3 {
            let part: Vec<String> = FETCHED
                .iter()
                .zip(tally.found_by_third[third][index])
                .map(|(fetched, found)| {
                    format!(
                        "best {fetched}: {:.1}%",
                        share((found, tally.taken_by_third[third][index]))
                    )
                })
                .collect();
            say!("    layers of third {third}: {}", part.join(", "));
        }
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
    let mut clock: Clock = (
        0,
        get("--window-us").map_or(8000, |text| text.parse().unwrap()),
        get("--gap-us").map_or(500, |text| text.parse().unwrap()),
    );
    let max_tokens = get("--tokens").map_or(320, |text| text.parse().unwrap());
    let tokenizer = tokenizer(&pack);
    let routers = routers(&pack);
    let (mut engine, header) = load(&pack);
    let mut output = BufWriter::new(File::create(&arguments[0]).unwrap());
    writeln!(output, "{header}").unwrap();
    let mut tally = Tally::default();
    for chat in 0..CHATS.len() {
        let (prompt, answer) = answer((&mut engine, &tokenizer, chat, max_tokens));
        let all: Vec<u32> = prompt.iter().chain(&answer).copied().collect();
        let (records, ranks) = trace((&mut engine, &routers, &all[..all.len() - 1]));
        for (record, rank) in records.iter().zip(&ranks) {
            tally.add((record, rank));
        }

        write((&mut output, chat, &prompt, (&records, &ranks), &mut clock));
        say!(
            "chat {chat}: {} tokens of prompt and {} of answer traced",
            prompt.len(),
            answer.len()
        );
    }

    output.flush().unwrap();
    report(&tally);
}

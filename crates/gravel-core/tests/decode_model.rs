//! The whole model on the real weights, against the reference.
//!
//! ```text
//! flock -x ram.lock gpu-bench.sh cargo test --release -p gravel-core --test decode_model \
//!     -- --ignored --test-threads 1 --nocapture
//! ```
//!
//! It pins 18 GB of RAM and fills a card, so it needs both to itself. `GRAVEL_TEST_CARD` picks the card, 1
//! by default. The reference's streams are those of `decode_prefix`, and its logits come from
//! `real_prompts` in `gravel-model`.
//!
//! Rounding changes this model's logits visibly without anything being wrong, so the comparisons with the
//! reference print what they find and assert only that it is finite. The limits come from the KLD
//! baseline and are not set here. Window sizes and rejected rows have one right answer, and that is
//! asserted.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::print_stdout,
    missing_docs,
    clippy::missing_docs_in_private_items,
    reason = "integration test"
)]

mod decode_support;

use decode_support::{Reference, TOKENS, WIDTH, distance, models, tokenizer, tokens};
use gravel_core::decode::{
    Choose, Engine, EngineConfig, HostRequest, HostWeights, WindowRequest, open_card,
};
use gravel_kernels::fixture::bf16_bits_to_f32;
use gravel_kernels::head::Sampling;
use gravel_model::pack::Pack;
use gravel_model::safetensors::SafetensorsIndex;
use gravel_sys::cuda::Context;
use std::sync::{Arc, Mutex, OnceLock};

const LAYERS: usize = 40;
const VOCAB: usize = 248_320;

struct Setup {
    pack: Pack,
    context: Context,
    host: Arc<HostWeights>,
}

/// What every test shares. The experts are loaded once.
fn setup() -> &'static Setup {
    static SETUP: OnceLock<Setup> = OnceLock::new();
    SETUP.get_or_init(|| {
        let card = std::env::var("GRAVEL_TEST_CARD").map_or(1, |text| text.parse().unwrap());
        let context = open_card(card).unwrap();
        let pack = Pack::open(&models().join("qwen4-35b-a3b.gravel")).unwrap();
        let start = std::time::Instant::now();
        let host = HostWeights::load(&HostRequest {
            pack: &pack,
            context: &context,
            keep_free: 2 << 30,
            threads: 6,
            layers: LAYERS,
            snapshots: 0,
        })
        .unwrap();
        println!(
            "{}: host loaded in {:.1} s, {:?}",
            context.device().name().unwrap(),
            start.elapsed().as_secs_f64(),
            host.store().report()
        );
        Setup {
            pack,
            context,
            host: Arc::new(host),
        }
    })
}

/// Loads an engine, one at a time, because two do not fit a card.
fn engine(config: &EngineConfig) -> Engine {
    let setup = setup();
    let start = std::time::Instant::now();
    let engine = Engine::load((&setup.context, &setup.pack, &setup.host, config)).unwrap();
    println!(
        "engine loaded in {:.1} s\n{}",
        start.elapsed().as_secs_f64(),
        engine.plan()
    );
    engine
}

fn config() -> EngineConfig {
    EngineConfig::new(4096)
}

/// Guards the card.
fn guard() -> std::sync::MutexGuard<'static, ()> {
    static GUARD: Mutex<()> = Mutex::new(());
    GUARD
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Computes the reference's choices for every layer, without a GPU. It takes minutes, so do it before
/// holding a card.
#[test]
#[ignore = "needs the checkpoint and some minutes"]
fn make_the_reference_choices() {
    let reference = Reference::open();
    for layer in 0..LAYERS {
        let tied = reference
            .choices((layer, &tokens()))
            .iter()
            .filter(|choice| choice.tied)
            .count();
        println!("layer {layer}: {tied} of {TOKENS} choices tied");
    }
}

/// Runs the text in traced windows of 8 and returns the streams `[token][layer]` and the experts
/// `[token][layer]`, with every layer on the reference's streams if `forced`.
#[allow(clippy::type_complexity, reason = "one caller")]
fn trace(
    (engine, reference, forced): (&mut Engine, &Reference, bool),
) -> (Vec<Vec<Vec<u16>>>, Vec<Vec<Vec<u16>>>) {
    let (mut streams, mut routes) = (Vec::new(), Vec::new());
    engine.begin_sequence().unwrap();
    for (index, window) in tokens().chunks(8).enumerate() {
        let range = index * 8..index * 8 + window.len();
        let inputs: Vec<Vec<u16>> = (0..LAYERS)
            .map(|layer| reference.window((range.clone(), layer)))
            .collect();
        let traced = engine
            .traced_window((window, forced.then_some(&inputs[..])))
            .unwrap();
        let chosen = engine.routes(window.len()).unwrap().to_vec();
        for row in 0..window.len() {
            streams.push(
                traced
                    .iter()
                    .map(|layer| layer[row * WIDTH..][..WIDTH].to_vec())
                    .collect(),
            );
            routes.push(
                (0..LAYERS)
                    .map(|layer| chosen[(layer * window.len() + row) * 8..][..8].to_vec())
                    .collect(),
            );
        }

        engine.commit(window.len()).unwrap();
    }

    (streams, routes)
}

/// Where the error starts: the model running on its own streams, and each layer on the reference's. A
/// mistake shows as a layer whose own error is large in tokens that chose the reference's experts.
#[test]
#[ignore = "needs a GPU, the pack and 18 GB of RAM"]
fn streams_after_each_layer_against_the_reference() {
    let _guard = guard();
    let reference = Reference::open();
    let tokens = tokens();
    let mut engine = engine(&config());
    let (free, free_routes) = trace((&mut engine, &reference, false));
    let (forced, forced_routes) = trace((&mut engine, &reference, true));
    println!(
        "layer kind | free run: error of all tokens, median token, tokens with other experts | \
         own error, same experts: tokens, median, largest | own error, other experts: tokens, largest, \
         gaps in BF16 steps of the router logits"
    );
    let mut gaps_seen = Vec::new();
    for layer in 0..LAYERS {
        let kind = if (layer + 1).is_multiple_of(4) {
            "qsa"
        } else {
            "gdn"
        };
        let choices = reference.choices((layer, &tokens));
        let error = |streams: &[Vec<Vec<u16>>], token: usize| {
            let theirs = reference.at((token, layer + 1));
            distance((&streams[token][layer + 1], theirs)).0
        };
        let mut each: Vec<f64> = (0..TOKENS).map(|token| error(&free, token)).collect();
        each.sort_by(f64::total_cmp);
        let ours: Vec<u16> = (0..TOKENS)
            .flat_map(|token| free[token][layer + 1].clone())
            .collect();
        let whole = distance((&ours, &reference.window((0..TOKENS, layer + 1)))).0;
        let moved = (0..TOKENS)
            .filter(|token| !choices[*token].gaps(&free_routes[*token][layer]).is_empty())
            .count();
        let (mut same, mut other) = (Vec::new(), Vec::new());
        let mut gaps = Vec::new();
        for token in 0..TOKENS {
            let found = choices[token].gaps(&forced_routes[token][layer]);
            let errors = if found.is_empty() {
                &mut same
            } else {
                &mut other
            };
            errors.push(error(&forced, token));
            gaps.extend(found);
        }

        same.sort_by(f64::total_cmp);
        let largest = |errors: &[f64]| errors.iter().copied().fold(0.0, f64::max);
        println!(
            "{layer:>2} {kind} | {whole:.2e} {:.2e} {moved:>2} | {:>2} {:.2e} {:.2e} | {:>2} {:.2e} {gaps:?}",
            each[TOKENS / 2],
            same.len(),
            same.get(same.len() / 2).copied().unwrap_or(0.0),
            largest(&same),
            other.len(),
            largest(&other),
        );
        assert!(whole.is_finite());
        gaps_seen.extend(gaps);
    }

    gaps_seen.sort_unstable();
    println!("all gaps: {gaps_seen:?}");
    println!("{:?}", engine.expert_counters());
}

/// KL divergence in nats of our distribution from the reference's, over the whole vocabulary.
fn kld((reference, ours): (&[f32], &[f32])) -> f64 {
    let log_softmax = |logits: &[f32]| -> Vec<f64> {
        let peak = logits.iter().copied().fold(f32::MIN, f32::max);
        let sum: f64 = logits
            .iter()
            .map(|value| f64::from(value - peak).exp())
            .sum();
        logits
            .iter()
            .map(|value| f64::from(value - peak) - sum.ln())
            .collect()
    };
    log_softmax(reference)
        .iter()
        .zip(log_softmax(ours))
        .map(|(p, q)| p.exp() * (p - q))
        .sum()
}

/// The index of the largest value. The lowest index wins a tie, as in the head.
fn best(logits: &[f32]) -> usize {
    let mut best = 0;
    for (index, value) in logits.iter().enumerate() {
        if *value > logits[best] {
            best = index;
        }
    }

    best
}

#[test]
#[ignore = "needs a GPU, the pack and 18 GB of RAM"]
fn logits_against_the_stored_real_runs() {
    let _guard = guard();
    let index =
        SafetensorsIndex::open(&models().join("reference-logits/qwen4-35b-a3b-nvfp4")).unwrap();
    let mut engine = engine(&config());
    let mut all = Vec::new();
    for prompt in ["capital", "counting", "fibonacci"] {
        let read = |name: &str| {
            let name = format!("{prompt}.{name}");
            let mut bytes = vec![0; index.tensor(&name).unwrap().byte_len];
            index.read((&name, &mut bytes)).unwrap();
            bytes
        };
        let tokens: Vec<u32> = read("tokens")
            .as_chunks::<8>()
            .0
            .iter()
            .map(|bytes| u32::try_from(i64::from_le_bytes(*bytes)).unwrap())
            .collect();
        let stored: Vec<f32> = read("logits")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect();
        assert_eq!(stored.len(), tokens.len() * VOCAB);
        engine.begin_sequence().unwrap();
        for (start, window) in tokens.chunks(8).enumerate() {
            engine
                .window(&WindowRequest {
                    tokens: window,
                    choose: Choose::All,
                    sampling: Sampling::GREEDY,
                    uniforms: &[],
                })
                .unwrap();
            for row in 0..window.len() {
                let position = start * 8 + row;
                let ours: Vec<f32> = engine
                    .logits(row)
                    .unwrap()
                    .iter()
                    .map(|bits| bf16_bits_to_f32(*bits))
                    .collect();
                let theirs = &stored[position * VOCAB..][..VOCAB];
                assert!(ours.iter().all(|value| value.is_finite()));
                let divergence = kld((theirs, &ours));
                let largest = ours
                    .iter()
                    .zip(theirs)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let agree = best(&ours) == best(theirs);
                let mut top = theirs.to_vec();
                top.sort_by(|a, b| b.total_cmp(a));
                println!(
                    "{prompt} {position:>2}: KLD {divergence:.2e}, largest logit difference {largest:.3}, \
                     top-1 {}, reference margin {:.3}",
                    if agree { "same" } else { "DIFFERENT" },
                    top[0] - top[1]
                );
                all.push((divergence, agree));
            }

            engine.commit(window.len()).unwrap();
        }
    }

    let same = all.iter().filter(|(_, agree)| *agree).count();
    let mut divergences: Vec<f64> = all.iter().map(|(divergence, _)| *divergence).collect();
    divergences.sort_by(f64::total_cmp);
    println!(
        "top-1 {same} of {}; KLD mean {:.2e}, median {:.2e}, worst {:.2e}",
        all.len(),
        divergences.iter().sum::<f64>() / divergences.len() as f64,
        divergences[divergences.len() / 2],
        divergences[divergences.len() - 1]
    );
}

/// Runs the tokens in windows of a size, with wrong tokens after each window's accepted ones if asked,
/// and returns the logits of every accepted row.
fn run((engine, tokens, size, drafts): (&mut Engine, &[u32], usize, bool)) -> Vec<u16> {
    engine.begin_sequence().unwrap();
    let mut logits = Vec::new();
    for accepted in tokens.chunks(size) {
        let mut window = accepted.to_vec();
        if drafts {
            window.resize(8, 4321);
        }

        engine
            .window(&WindowRequest {
                tokens: &window,
                choose: Choose::All,
                sampling: Sampling::GREEDY,
                uniforms: &[],
            })
            .unwrap();
        for row in 0..accepted.len() {
            logits.extend(engine.logits(row).unwrap());
        }

        engine.commit(accepted.len()).unwrap();
    }

    logits
}

/// Without swaps every expert stays where it is, so a row's result may not depend on its window.
#[test]
#[ignore = "needs a GPU, the pack and 18 GB of RAM"]
fn window_sizes_agree_and_rejected_rows_leave_no_trace() {
    let _guard = guard();
    let tokens: Vec<u32> = tokens().into_iter().cycle().take(40).collect();
    let mut engine = engine(&EngineConfig {
        copies_per_window: 0,
        ..config()
    });
    let whole = run((&mut engine, &tokens, 8, false));
    let mut failures = Vec::new();
    for (size, drafts) in [
        (8, false),
        (1, false),
        (3, false),
        (3, true),
        (1, true),
        (5, true),
    ] {
        let logits = run((&mut engine, &tokens, size, drafts));
        let rows = logits
            .chunks(VOCAB)
            .zip(whole.chunks(VOCAB))
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .map(|(row, _)| row)
            .collect::<Vec<_>>();
        println!(
            "windows of {size}{}: relative difference {:.2e}, rows with other bits {rows:?}",
            if drafts { " with rejected rows" } else { "" },
            distance((&logits, &whole)).0
        );
        if !rows.is_empty() {
            failures.push((size, drafts));
        }
    }

    println!("{:?}", engine.expert_counters());
    assert!(failures.is_empty(), "{failures:?}");
}

/// Tokens of the long answer that is compared with the reference, and the prompt it answers.
const ANSWER_TOKENS: usize = 560;
const QUESTION: &str = "Write a Python function that returns the longest palindromic substring of a string, \
with a docstring and three example calls. Then explain its running time.";

/// Where the engine's answer is kept for the reference: the tokens, then the logits.
fn answer_files() -> [std::path::PathBuf; 2] {
    let root = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    [
        root.join("greedy_answer.u32"),
        root.join("greedy_answer.bf16"),
    ]
}

/// Lets the engine answer greedily, one token per window after the prompt, and keeps its tokens and logits. The
/// first logits are those of the prompt's last token.
#[test]
#[ignore = "needs a GPU, the pack and 18 GB of RAM"]
fn write_a_greedy_answer() {
    let _guard = guard();
    let conversation = gravel_tokenizer::Conversation {
        messages: vec![gravel_tokenizer::Message::text(
            gravel_tokenizer::Role::User,
            QUESTION,
        )],
        reasoning_effort: Some(gravel_tokenizer::ReasoningEffort::Off),
        ..gravel_tokenizer::Conversation::default()
    };
    let prompt = tokenizer().render_prompt(&conversation).unwrap().ids;
    let mut engine = engine(&config());
    engine.begin_sequence().unwrap();
    let mut tokens = prompt.clone();
    let mut logits: Vec<u8> = Vec::new();
    let mut next = 0;
    while next < tokens.len() && tokens.len() - prompt.len() < ANSWER_TOKENS {
        let rows = (tokens.len() - next).min(8);
        let last = next + rows == tokens.len();
        let output = engine
            .window(&WindowRequest {
                tokens: &tokens[next..next + rows],
                choose: if last { Choose::Last } else { Choose::None },
                sampling: Sampling::GREEDY,
                uniforms: &[],
            })
            .unwrap();
        if last {
            logits.extend(
                engine
                    .logits(0)
                    .unwrap()
                    .iter()
                    .flat_map(|bits| bits.to_le_bytes()),
            );
        }

        engine.commit(rows).unwrap();
        next += rows;
        if let Some(token) = output.tokens.first() {
            tokens.push(*token);
        }
    }

    let ids: Vec<u8> = std::iter::once(prompt.len() as u32)
        .chain(tokens.iter().copied())
        .flat_map(u32::to_le_bytes)
        .collect();
    let [tokens_file, logits_file] = answer_files();
    std::fs::write(tokens_file, ids).unwrap();
    std::fs::write(logits_file, logits).unwrap();
    println!("{}", tokenizer().decode(&tokens[prompt.len()..]).unwrap());
}

/// Feeds the engine's answer to the reference, and compares at every step what both would say next. It takes
/// about a second per token and 10 GB of RAM, but no GPU. Differences are printed, not judged.
#[test]
#[ignore = "needs the checkpoint, 10 GB of RAM and 10 minutes"]
fn the_reference_on_the_engines_answer() {
    let [tokens_file, logits_file] = answer_files();
    let ids: Vec<u32> = std::fs::read(tokens_file)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| u32::from_le_bytes(*bytes))
        .collect();
    let (prompt, tokens) = (ids[0] as usize, &ids[1..]);
    let logits = std::fs::read(logits_file).unwrap();
    let root = models().join("Qwen4-35B-A3B-NVFP4");
    let shape = gravel_model::reference::Shape::from_dir(&root).unwrap();
    let weights = gravel_model::reference::Nvfp4Weights::open((&root, &shape)).unwrap();
    let model = gravel_model::reference::ReferenceModel::load((Box::new(weights), shape)).unwrap();
    let tokenizer = tokenizer();
    let mut state = model.new_state();
    let mut all: Vec<(f64, bool)> = Vec::new();
    for (position, token) in tokens[..tokens.len() - 1].iter().enumerate() {
        let theirs = model.step((&mut state, *token)).unwrap();
        let Some(step) = (position + 1).checked_sub(prompt) else {
            continue;
        };
        let (pairs, _) = logits[step * VOCAB * 2..][..VOCAB * 2].as_chunks::<2>();
        let ours: Vec<f32> = pairs
            .iter()
            .map(|pair| bf16_bits_to_f32(u16::from_le_bytes(*pair)))
            .collect();
        let (mine, reference) = (best(&ours), best(&theirs));
        assert_eq!(mine as u32, tokens[position + 1], "the files do not match");
        all.push((kld((&theirs, &ours)), mine == reference));
        if mine != reference {
            let text = |id: usize| tokenizer.decode(&[id as u32]).unwrap();
            println!(
                "step {step}: engine {:?}, reference {:?}; the reference's lead {:.3}, the engine's lead {:.3}, \
                 after {:?}",
                text(mine),
                text(reference),
                theirs[reference] - theirs[mine],
                ours[mine] - ours[reference],
                tokenizer
                    .decode(&tokens[(position + 1).saturating_sub(8)..=position])
                    .unwrap()
            );
        }

        // The line that the example gets wrong.
        let tail = tokenizer
            .decode(&tokens[(position + 1).saturating_sub(6)..=position])
            .unwrap();
        if tail.ends_with("[start:end") {
            let mut ranked: Vec<usize> = (0..VOCAB).collect();
            ranked.sort_by(|a, b| theirs[*b].total_cmp(&theirs[*a]));
            let top: Vec<String> = ranked[..4]
                .iter()
                .map(|id| {
                    format!(
                        "{:?} {:.2} (engine {:.2})",
                        tokenizer.decode(&[*id as u32]).unwrap(),
                        theirs[*id],
                        ours[*id]
                    )
                })
                .collect();
            println!("step {step}, after {tail:?}: the reference's best {top:?}");
        }

        if step % 80 == 79 {
            let recent = &all[all.len() - 80..];
            let mean = recent.iter().map(|(kld, _)| kld).sum::<f64>() / 80.0;
            let same = recent.iter().filter(|(_, same)| *same).count();
            println!(
                "steps {} to {step}: KLD mean {mean:.2e}, top-1 {same} of 80",
                step - 79
            );
        }
    }

    let same = all.iter().filter(|(_, same)| *same).count();
    let mean = all.iter().map(|(kld, _)| kld).sum::<f64>() / all.len() as f64;
    println!("{} steps: KLD mean {mean:.2e}, top-1 {same}", all.len());
}

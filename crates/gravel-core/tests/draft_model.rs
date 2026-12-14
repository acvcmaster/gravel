//! Drafting on the whole model, on the 5070.
//!
//! ```text
//! cargo test --release -p gravel-core --test draft_model -- --ignored --test-threads 1 --nocapture
//! ```
//!
//! It pins about 19 GB of RAM and fills the card, so it needs both to itself.
//!
//! # What "the same output" can mean
//!
//! An expert's output depends on whether the card or the CPU runs it, and which of them does depends on what the last
//! windows needed. So two runs of the same text can differ without drafting too, once experts move. The comparisons here
//! freeze the placement: no expert is ever copied, and both engines have the same slots. What is left is whether windows
//! of other sizes, with rejected rows among them, give the same tokens and leave the same state, bit for bit.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_possible_truncation,
    clippy::print_stdout,
    clippy::cast_precision_loss,
    missing_docs,
    clippy::missing_docs_in_private_items,
    reason = "integration test"
)]

mod decode_support;

use decode_support::pack_path;
use gravel_core::decode::{
    Choose, Engine, EngineConfig, Finish, Generation, GenerationOptions, HostRequest, HostWeights,
    PromptSize, WindowRequest, open_card,
};
use gravel_core::draft::{DraftConfig, DraftCounters, DrafterKind};
use gravel_core::experts::ExpertId;
use gravel_core::experts::peer::PeerConfig;
use gravel_core::vision::{ImageFile, PreparedImage, PromptImages};
use gravel_kernels::dense::WeightFormat;
use gravel_kernels::fixture::bf16_bits_to_f32;
use gravel_kernels::head::Sampling;
use gravel_model::geometry::LAYERS;
use gravel_model::pack::{Pack, SectionKind};
use gravel_sys::cuda::Context;
use gravel_sys::nvml::Nvml;
use gravel_tokenizer::{
    Content, ContentPart, Conversation, MediaGrids, Message, ReasoningEffort, Role, Tokenizer,
    TokenizerAssets, ids,
};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

struct Setup {
    pack: Pack,
    context: Context,
    host: Arc<HostWeights>,
    /// A hash of each expert in RAM, right after loading.
    experts: Vec<u64>,
}

/// FNV-1a, 8 bytes at a time.
fn hash(bytes: &[u8]) -> u64 {
    let (words, rest) = bytes.as_chunks::<8>();
    words
        .iter()
        .map(|word| u64::from_le_bytes(*word))
        .chain(rest.iter().map(|byte| u64::from(*byte)))
        .fold(0xcbf2_9ce4_8422_2325, |hash, word| {
            (hash ^ word).wrapping_mul(0x0100_0000_01b3)
        })
}

fn expert_hashes(host: &HostWeights) -> Vec<u64> {
    ExpertId::all()
        .map(|id| hash(host.store().slot(id).unwrap().bytes()))
        .collect()
}

/// Says which experts in RAM are not what was loaded. Nothing writes to them, so a wrong answer with changed experts is
/// the machine's fault, and one with the right experts is not explained by them.
fn report_changed_experts() {
    let setup = setup();
    let changed: Vec<String> = ExpertId::all()
        .zip(expert_hashes(&setup.host).iter().zip(&setup.experts))
        .filter(|(_, (now, loaded))| now != loaded)
        .map(|(id, _)| format!("layer {} expert {}", id.layer(), id.expert()))
        .collect();
    println!("experts in RAM that changed since loading: {changed:?}");
}

fn setup() -> &'static Setup {
    static SETUP: OnceLock<Setup> = OnceLock::new();
    SETUP.get_or_init(|| {
        let context = open_card(0).unwrap();
        let pack = Pack::open(&pack_path()).unwrap();
        let host = HostWeights::load(&HostRequest {
            pack: &pack,
            context: &context,
            keep_free: 1 << 30,
            threads: 6,
            layers: LAYERS,
            snapshots: SNAPSHOTS,
        })
        .unwrap();
        Setup {
            pack,
            context,
            experts: expert_hashes(&host),
            host: Arc::new(host),
        }
    })
}

/// The tokenizer, out of the pack.
fn tokenizer() -> Tokenizer {
    let pack = &setup().pack;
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

/// Snapshots for the test of prefix reuse. The others turn it off.
const SNAPSHOTS: usize = 4;
/// Slots that fit beside every drafter.
const SLOTS: usize = 3000;
/// The official sampling.
const OFFICIAL: Sampling = Sampling {
    temperature: 1.0,
    top_k: 20,
    top_p: 0.95,
};

/// Loads an engine without prefix reuse. A frozen one never moves an expert.
fn engine((drafter, is_frozen): (Option<DraftConfig>, bool)) -> Engine {
    engine_with((drafter, is_frozen, 0))
}

/// Loads an engine with snapshots for prefix reuse.
fn engine_with((drafter, is_frozen, snapshots): (Option<DraftConfig>, bool, usize)) -> Engine {
    let setup = setup();
    let config = EngineConfig {
        format: WeightFormat::Int8Rows,
        prompt: Some(PromptSize {
            chunk: 512,
            pass: 4096,
            ring: 288,
            shortest: 320,
            fp4: false,
        }),
        slots: is_frozen.then_some(SLOTS),
        copies_per_window: if is_frozen { 0 } else { 32 },
        drafter,
        snapshots,
        ..EngineConfig::new(4096)
    };
    let start = Instant::now();
    let engine = Engine::load((&setup.context, &setup.pack, &setup.host, &config)).unwrap();
    println!(
        "{drafter:?} loaded in {:.1} s\n{}",
        start.elapsed().as_secs_f64(),
        engine.plan()
    );
    engine
}

/// The questions, by what their answers are made of.
const QUESTIONS: [(&str, &str); 3] = [
    (
        "prose",
        "Write a short story about a lighthouse keeper who finds a letter in a bottle.",
    ),
    (
        "code",
        "Write a Rust function that merges two sorted slices into a new vector, with unit tests.",
    ),
    (
        "structured",
        "Give me a JSON array of 12 European capitals, each with the fields name, country, population and river.",
    ),
];

fn chat((question, effort): (&str, ReasoningEffort)) -> Vec<u32> {
    let conversation = Conversation {
        messages: vec![Message::text(Role::User, question)],
        reasoning_effort: Some(effort),
        ..Conversation::default()
    };
    tokenizer().render_prompt(&conversation).unwrap().ids
}

/// A prompt that is long enough for a pass.
fn long_prompt() -> Vec<u32> {
    let text = include_str!("../../../docs/spec/text-decoder.md");
    // Longer than what DFlash 2 sees, and shorter than the context.
    let text: Vec<&str> = text.lines().take(130).collect();
    let text = text.join("\n");
    let question = format!("{text}\n\nSummarize this document in five sentences.");
    chat((&question, ReasoningEffort::Off))
}

/// What a generation gave, and where it left the engine.
#[derive(Debug, PartialEq, Eq)]
struct Answer {
    tokens: Vec<u32>,
    finish: Option<Finish>,
    position: usize,
    /// A hash of the committed state: every bit that later tokens can depend on.
    state: u64,
}

fn state(engine: &Engine) -> u64 {
    hash(&engine.committed_state().unwrap())
}

/// What the caller does about a token.
#[derive(Clone, Copy, Debug)]
enum Change {
    /// Says what it will be before it is generated.
    Force(u32),
    /// Puts another in its place after it was taken.
    Replace(u32),
    /// Forces the first, which ends the generation, and puts the second in its place, which takes that back.
    Revive(u32, u32),
}

/// Generates, and changes the tokens with these numbers.
fn answer(
    (engine, prompt, options, changes): (
        &mut Engine,
        &[u32],
        &GenerationOptions,
        &[(usize, Change)],
    ),
) -> Answer {
    let mut generation = Generation::start((engine, prompt, options.clone())).unwrap();
    let mut tokens = Vec::new();
    loop {
        let change = changes.iter().find(|(at, _)| *at == tokens.len());
        if let Some((_, Change::Force(token) | Change::Revive(token, _))) = change {
            generation.force(*token);
        }

        let Some(mut token) = generation.next_token(engine).unwrap() else {
            break;
        };
        if let Some((_, Change::Replace(other) | Change::Revive(_, other))) = change {
            generation.replace(*other);
            token = *other;
        }

        tokens.push(token);
    }

    Answer {
        tokens,
        finish: generation.finish(),
        position: engine.position(),
        state: state(engine),
    }
}

fn options((sampling, max_tokens, stop): (Sampling, usize, &[u32])) -> GenerationOptions {
    GenerationOptions {
        sampling,
        seed: 5,
        max_tokens,
        stop: stop.to_vec(),
        images: Arc::default(),
    }
}

/// What both kinds of engine are asked: a name, a prompt, the options and the forced tokens.
type Case = (String, Vec<u32>, GenerationOptions, Vec<(usize, Change)>);

fn cases() -> Vec<Case> {
    let mut cases: Vec<Case> = QUESTIONS
        .iter()
        .map(|(name, question)| {
            let prompt = chat((question, ReasoningEffort::Off));
            let options = options((Sampling::GREEDY, 200, &ids::STOP_TOKENS));
            ((*name).to_owned(), prompt, options, Vec::new())
        })
        .collect();
    cases.push((
        "long prompt".to_owned(),
        long_prompt(),
        options((Sampling::GREEDY, 120, &ids::STOP_TOKENS)),
        Vec::new(),
    ));
    let code = chat((QUESTIONS[1].1, ReasoningEffort::Off));
    // Every limit and every forced token falls at another place of a window.
    for limit in [1, 2, 3, 5, 8, 9, 21] {
        let options = options((Sampling::GREEDY, limit, &[]));
        cases.push((format!("limit {limit}"), code.clone(), options, Vec::new()));
    }

    let colon = tokenizer().encode_text(":")[0];
    cases.push((
        "forced".to_owned(),
        code.clone(),
        options((Sampling::GREEDY, 80, &[])),
        [0, 7, 8, 20, 43]
            .map(|at| (at, Change::Force(colon)))
            .to_vec(),
    ));
    cases.push((
        "replaced".to_owned(),
        code.clone(),
        options((Sampling::GREEDY, 80, &[])),
        [0, 7, 8, 20, 43, 79]
            .map(|at| (at, Change::Replace(colon)))
            .to_vec(),
    ));
    // A stop token ends the generation, and replacing it lets it go on.
    let stop = ids::STOP_TOKENS[0];
    cases.push((
        "replaced stop".to_owned(),
        code,
        options((Sampling::GREEDY, 60, &[stop])),
        vec![
            (5, Change::Force(colon)),
            (11, Change::Revive(stop, colon)),
            (30, Change::Replace(colon)),
        ],
    ));
    cases
}

fn compare((name, kind): (&str, DrafterKind)) {
    let mut cases = cases();
    let expected: Vec<Answer> = {
        let mut plain = engine((None, true));
        let mut expected: Vec<Answer> = cases
            .iter()
            .map(|(_, prompt, options, forced)| {
                answer((&mut plain, prompt, options, forced.as_slice()))
            })
            .collect();
        // A stop token that is sure to come, so that it falls inside windows.
        let common = expected[1].tokens[60];
        let (_, prompt, _, _) = cases[1].clone();
        let stopping = options((Sampling::GREEDY, 200, &[common]));
        expected.push(answer((&mut plain, &prompt, &stopping, &[])));
        cases.push(("stop token".to_owned(), prompt, stopping, Vec::new()));
        let again = answer((&mut plain, &cases[0].1, &cases[0].2, &[]));
        assert_eq!(again, expected[0], "the engine differs from itself");
        let host = plain.expert_counters().host.evaluations;
        println!("without drafts, the CPU ran {host} experts");
        expected
    };
    for drafts in [Some(7), Some(3), Some(1), Some(0), None] {
        let config = DraftConfig { kind, drafts };
        let mut drafting = engine((Some(config), true));
        for (case, expected) in cases.iter().zip(&expected) {
            let before = drafting.draft_counters();
            let (case_name, prompt, options, forced) = case;
            let found = answer((&mut drafting, prompt, options, forced.as_slice()));
            let same = found
                .tokens
                .iter()
                .zip(&expected.tokens)
                .take_while(|(a, b)| a == b)
                .count();
            println!(
                "{name}, {drafts:?} drafts, {case_name}: {} tokens, {:.2} per window, the first {same} agree",
                found.tokens.len(),
                since((drafting.draft_counters(), before)).acceptance_length()
            );
            if &found != expected {
                report_changed_experts();
            }

            assert_eq!(&found, expected, "{name} {drafts:?} {case_name}");
        }
    }
}

/// How often each token came.
type Counts = Vec<(u32, u32)>;
/// How often each should.
type Chances = [(u32, f64)];

/// What was counted after `before`.
fn since((now, before): (DraftCounters, DraftCounters)) -> DraftCounters {
    let less = |now: [u64; 7], before: [u64; 7]| std::array::from_fn(|at| now[at] - before[at]);
    DraftCounters {
        proposed: less(now.proposed, before.proposed),
        kept: less(now.kept, before.kept),
        windows: now.windows - before.windows,
        tokens: now.tokens - before.tokens,
    }
}

#[test]
#[ignore = "needs the 5070, 19 GB of RAM and some minutes"]
fn dflash_changes_no_greedy_token() {
    compare(("DFlash 2", DrafterKind::Dflash2));
}

#[test]
#[ignore = "needs the 5070, 19 GB of RAM and some minutes"]
fn mtp_changes_no_greedy_token() {
    compare(("MTP", DrafterKind::Mtp));
}

/// Runs turns that go on from each other, go back, and share only a start. Returns the answers, how much of each prompt was
/// reused, and how many tokens a window gave.
fn converse(engine: &mut Engine) -> (Vec<Answer>, Vec<usize>, Vec<f64>) {
    let (mut answers, mut reused, mut lengths) = (Vec::new(), Vec::new(), Vec::new());
    let mut turn = |(engine, prompt): (&mut Engine, &[u32])| {
        let before = engine.draft_counters();
        let options = options((Sampling::GREEDY, 120, &[]));
        let mut generation = Generation::start((engine, prompt, options)).unwrap();
        let mut tokens = Vec::new();
        while let Some(token) = generation.next_token(engine).unwrap() {
            tokens.push(token);
        }

        reused.push(generation.reused());
        lengths.push(since((engine.draft_counters(), before)).acceptance_length());
        answers.push(Answer {
            tokens: tokens.clone(),
            finish: generation.finish(),
            position: engine.position(),
            state: state(engine),
        });
        tokens
    };
    let text = |text: &str| tokenizer().encode_text(text);
    let first = chat((QUESTIONS[1].1, ReasoningEffort::Off));
    let answer = turn((engine, &first));
    // The next turn continues the live state.
    let second = [
        &first[..],
        &answer,
        &text("\n\nThe same function in Python:\n"),
    ]
    .concat();
    turn((engine, &second));
    // The same turn again goes back to the snapshot before its last window.
    turn((engine, &second));
    // Another follow-up, for which the first answer is not committed any more or has to be shared.
    let other = [
        &first[..],
        &answer[..60],
        &text("\n\nWait. In C instead:\n"),
    ]
    .concat();
    turn((engine, &other));
    // Cold, with everything the second turn had, for comparing the acceptance.
    engine.begin_sequence().unwrap();
    turn((engine, &second));
    (answers, reused, lengths)
}

#[test]
#[ignore = "needs the 5070, 19 GB of RAM and some minutes"]
fn reused_prefixes_change_no_greedy_token() {
    let expected = converse(&mut engine_with((None, true, SNAPSHOTS)));
    println!("reused {:?}", expected.1);
    assert!(expected.1[1] > 0 && expected.1[2] > 0 && expected.1[3] > 0 && expected.1[4] == 0);
    for kind in [DrafterKind::Dflash2, DrafterKind::Mtp] {
        for drafts in [Some(7), None] {
            let config = DraftConfig { kind, drafts };
            let found = converse(&mut engine_with((Some(config), true, SNAPSHOTS)));
            println!(
                "{kind:?}, {drafts:?} drafts: {:.2?} tokens per window",
                found.2
            );
            assert_eq!(found.0, expected.0);
            assert_eq!(found.1, expected.1);
        }
    }
}

#[test]
#[ignore = "needs both cards, 19 GB of RAM and some minutes"]
fn drafts_change_no_greedy_token_in_peer_mode() {
    let setup = setup();
    let load = |drafter| {
        let config = EngineConfig {
            format: WeightFormat::Int8Rows,
            copies_per_window: 0,
            drafter,
            peer: Some(PeerConfig {
                shares: Some("28,72".parse().unwrap()),
                ..PeerConfig::new(open_card(1).unwrap())
            }),
            ..EngineConfig::new(4096)
        };
        Engine::load((&setup.context, &setup.pack, &setup.host, &config)).unwrap()
    };
    let run = |engine: &mut Engine| -> Vec<Answer> {
        let answers = QUESTIONS
            .iter()
            .map(|(_, question)| {
                let prompt = chat((question, ReasoningEffort::Off));
                let options = options((Sampling::GREEDY, 200, &ids::STOP_TOKENS));
                answer((engine, &prompt, &options, &[]))
            })
            .collect();
        // A late peer is replaced by the CPU, which gives other bits, and then this test would say nothing.
        let counters = engine.expert_counters();
        assert_eq!(counters.peer.unwrap().deadline_misses, 0);
        assert_eq!(counters.host.evaluations, 0);
        answers
    };
    let expected = run(&mut load(None));
    for kind in [DrafterKind::Dflash2, DrafterKind::Mtp] {
        for drafts in [Some(7), None] {
            let mut engine = load(Some(DraftConfig { kind, drafts }));
            let found = run(&mut engine);
            let length = engine.draft_counters().acceptance_length();
            println!("{kind:?}, {drafts:?} drafts, two cards: {length:.2} tokens per window");
            assert_eq!(found, expected);
        }
    }
}

/// Tokens of a pass in the tests with images, small so that there are snapshots between passes.
const IMAGE_PASS: usize = 512;

/// Loads an engine for images: with the vision tower, prefix reuse and a frozen placement.
fn vision_engine(drafter: Option<DraftConfig>) -> Engine {
    let setup = setup();
    let config = EngineConfig {
        format: WeightFormat::Int8Rows,
        prompt: Some(PromptSize {
            chunk: 256,
            pass: IMAGE_PASS,
            ring: 288,
            shortest: 320,
            fp4: false,
        }),
        vision: true,
        slots: Some(SLOTS),
        copies_per_window: 0,
        drafter,
        snapshots: SNAPSHOTS,
        ..EngineConfig::new(4096)
    };
    Engine::load((&setup.context, &setup.pack, &setup.host, &config)).unwrap()
}

/// An image of the golden set.
fn golden(name: &str) -> ImageFile {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/golden/vision")
        .join(name);
    ImageFile::new(std::fs::read(path).unwrap()).unwrap()
}

/// A conversation as the server renders it: its messages, with images where they are given, and the image of each. Returns the
/// prompt and its images.
fn render(
    (messages, files, effort): (&[Said], &[&str], ReasoningEffort),
) -> (Vec<u32>, Arc<PromptImages>) {
    let messages = messages
        .iter()
        .map(|(role, parts)| Message {
            content: Content::Parts(parts.clone()),
            ..Message::text(*role, "")
        })
        .collect();
    let conversation = Conversation {
        messages,
        reasoning_effort: Some(effort),
        ..Conversation::default()
    };
    let tokenizer = tokenizer();
    let ids = tokenizer.render_prompt(&conversation).unwrap().ids;
    let files: Vec<ImageFile> = files.iter().map(|name| golden(name)).collect();
    let grids: Vec<[u32; 3]> = files.iter().map(|file| file.grid().thw()).collect();
    let media = MediaGrids {
        images: &grids,
        videos: &[],
    };
    let prompt = tokenizer.expand_media((&ids, media)).unwrap();
    let prepared = files
        .iter()
        .map(|file| Arc::new(PreparedImage::new(file).unwrap()))
        .collect();
    let images = PromptImages::new((&prompt, prepared)).unwrap();
    (prompt, Arc::new(images))
}

/// A message: who says it, and its parts.
type Said = (Role, Vec<ContentPart>);

/// A user's message of an image and a question.
fn shown(question: &str) -> Said {
    (
        Role::User,
        vec![ContentPart::Image, ContentPart::Text(question.to_owned())],
    )
}

/// A message of text alone.
fn said((role, text): (Role, &str)) -> Said {
    (role, vec![ContentPart::Text(text.to_owned())])
}

/// A prompt, its images, and how much of it the last turn left to reuse.
struct Turn {
    prompt: Vec<u32>,
    images: Arc<PromptImages>,
    reused: usize,
}

/// Three turns in one slot: text, the start of it with other text and an image, and the start of that with more text. The last one
/// starts where the drafter followed the first turn, whose text was another.
fn turns_with_an_image() -> [Turn; 3] {
    let image = Arc::new(PreparedImage::new(&golden("alpha.png")).unwrap());
    let tokenizer = tokenizer();
    let document = tokenizer.encode_text(include_str!("../../../docs/spec/text-decoder.md"));
    let before = [&document[..600], &document[2200..2900]].concat();
    let pads = vec![ids::IMAGE_PAD; image.grid().tokens()];
    let prompts = [
        document[..1400].to_vec(),
        [&before[..], &pads, &document[3000..3100]].concat(),
        [&before[..], &document[1400..1500]].concat(),
    ];
    let shown = PromptImages::new((&prompts[1], vec![image])).unwrap();
    let images = [Arc::default(), Arc::new(shown), Arc::default()];
    let mut reused = [0, IMAGE_PASS, 2 * IMAGE_PASS].into_iter();
    let mut images = images.into_iter();
    prompts.map(|prompt| Turn {
        prompt,
        images: images.next().unwrap(),
        reused: reused.next().unwrap(),
    })
}

/// The question of the chat with an image in its first turn.
const PHOTO_QUESTION: &str = "Describe this picture in detail.";

/// The first turn of a chat with an image.
fn chat_with_an_image() -> Turn {
    let (prompt, images) = render((
        &[shown(PHOTO_QUESTION)],
        &["photo.jpg"],
        ReasoningEffort::Off,
    ));
    Turn {
        prompt,
        images,
        reused: 0,
    }
}

/// The second turn of that chat, text that goes on from the first answer. How much it reuses depends on that answer.
fn follow_up(answer: &[u32]) -> Turn {
    let reply = tokenizer().decode(answer).unwrap_or_default();
    let messages = [
        shown(PHOTO_QUESTION),
        said((Role::Assistant, &reply)),
        said((Role::User, "Now say the same in three short sentences.")),
    ];
    let (prompt, images) = render((&messages, &["photo.jpg"], ReasoningEffort::Off));
    Turn {
        prompt,
        images,
        reused: 0,
    }
}

/// Runs a turn. Returns the answer, the tokens reused, and what was drafted.
fn run_turn((engine, turn): (&mut Engine, &Turn)) -> (Answer, usize, DraftCounters) {
    let before = engine.draft_counters();
    let options = GenerationOptions {
        images: Arc::clone(&turn.images),
        ..options((Sampling::GREEDY, 60, &[]))
    };
    let mut generation = Generation::start((engine, &turn.prompt, options)).unwrap();
    let mut tokens = Vec::new();
    while let Some(token) = generation.next_token(engine).unwrap() {
        tokens.push(token);
    }

    let answer = Answer {
        tokens,
        finish: generation.finish(),
        position: engine.position(),
        state: state(engine),
    };
    let counters = since((engine.draft_counters(), before));
    (answer, generation.reused(), counters)
}

/// What one engine gives for the conversations with images: the three turns of [`turns_with_an_image`] in one slot, then the
/// chat of [`chat_with_an_image`] from a new sequence. Returns each turn's answer, the tokens it reused, and what was drafted.
fn image_conversations(engine: &mut Engine) -> Vec<(Answer, usize, DraftCounters)> {
    let mut turns: Vec<(Answer, usize, DraftCounters)> = turns_with_an_image()
        .iter()
        .map(|turn| {
            let done = run_turn((engine, turn));
            assert_eq!(done.1, turn.reused);
            done
        })
        .collect();
    engine.begin_sequence().unwrap();
    let first = chat_with_an_image();
    let done = run_turn((engine, &first));
    let next = follow_up(&done.0.tokens);
    turns.push(done);
    let done = run_turn((engine, &next));
    // The image is not run again.
    let image_end = first.images.images()[0].span.end();
    assert!(done.1 > image_end, "the second turn reused {}", done.1);
    turns.push(done);
    turns
}

/// Requests with images give the tokens and the state of an engine without a drafter, with drafts in windows of every size: an
/// image in a later turn after text that it partly reuses, text after it that reuses its start, and an image in the first turn of
/// a chat that goes on.
#[test]
#[ignore = "needs a card, 19 GB of RAM and some minutes"]
fn images_change_no_greedy_token() {
    let expected = image_conversations(&mut vision_engine(None));
    let with_images = [false, true, false, true, true];
    for kind in [DrafterKind::Dflash2, DrafterKind::Mtp] {
        for drafts in [Some(7), Some(3), Some(1), None] {
            let mut engine = vision_engine(Some(DraftConfig { kind, drafts }));
            let found = image_conversations(&mut engine);
            for (number, ((answer, reused, counters), (expected, expected_reused, _))) in
                found.iter().zip(&expected).enumerate()
            {
                println!(
                    "{kind:?}, {drafts:?} drafts, turn {number}, images {}: {reused} tokens reused, {} windows, {:.2} per window, \
                     {:?} of {:?} kept",
                    with_images[number],
                    counters.windows,
                    counters.acceptance_length(),
                    counters.kept,
                    counters.proposed
                );
                if answer != expected {
                    report_changed_experts();
                }

                assert_eq!(answer, expected, "{kind:?} {drafts:?} turn {number}");
                assert_eq!(reused, expected_reused);
                if drafts.is_some() {
                    assert!(
                        counters.proposed[0] > 0,
                        "{kind:?} {drafts:?} turn {number} drafted nothing"
                    );
                }
            }
        }
    }
}

/// The drafter keeps nothing of a text that a request with an image replaced: the last two turns of [`turns_with_an_image`]
/// draft the same on an engine that forgot the first.
#[test]
#[ignore = "needs a card, 19 GB of RAM and some minutes"]
fn the_drafter_forgets_text_that_an_image_replaced() {
    let turns = turns_with_an_image();
    for kind in [DrafterKind::Dflash2, DrafterKind::Mtp] {
        let mut engine = vision_engine(Some(DraftConfig {
            kind,
            drafts: Some(7),
        }));
        let last = turns
            .iter()
            .map(|turn| run_turn((&mut engine, turn)))
            .last()
            .unwrap();
        engine.begin_sequence().unwrap();
        run_turn((&mut engine, &turns[1]));
        let again = run_turn((&mut engine, &turns[2]));
        assert_eq!((&again.0, again.1), (&last.0, last.1));
        assert_eq!(
            (again.2.kept, again.2.windows),
            (last.2.kept, last.2.windows),
            "{kind:?} drafted from a text that was replaced"
        );
    }
}

/// Image prompts for measuring acceptance: an image and what is asked about it.
const IMAGE_QUESTIONS: [(&str, &str); 5] = [
    ("photo.jpg", "Describe this picture in detail."),
    (
        "alpha.png",
        "What do you see in this image? Answer with a list.",
    ),
    (
        "wide.png",
        "Describe this image, then write a short poem about it.",
    ),
    (
        "tall.png",
        "Write a JSON object with the fields colors, shapes and mood for this image.",
    ),
    (
        "grey.png",
        "Write a Python function that could draw something like this image.",
    ),
];

/// Prints how many tokens a window gives after images, and on the text questions in the same engine, greedy and at T=1, in
/// windows of a fixed size.
fn acceptance_after_images(kind: DrafterKind) {
    let config = DraftConfig {
        kind,
        drafts: Some(kind.most_drafts()),
    };
    let mut engine = vision_engine(Some(config));
    for (sampling, how) in [(Sampling::GREEDY, "greedy"), (OFFICIAL, "T=1")] {
        let mut pooled = [DraftCounters::default(); 2];
        for (index, with_image) in [true, false].into_iter().enumerate() {
            let start = engine.draft_counters();
            let prompts: Vec<(String, Vec<u32>, Arc<PromptImages>)> = if with_image {
                IMAGE_QUESTIONS
                    .iter()
                    .map(|(file, question)| {
                        let (prompt, images) =
                            render((&[shown(question)], &[file], ReasoningEffort::Off));
                        ((*file).to_owned(), prompt, images)
                    })
                    .collect()
            } else {
                QUESTIONS
                    .iter()
                    .map(|(name, question)| {
                        let prompt = chat((question, ReasoningEffort::Off));
                        ((*name).to_owned(), prompt, Arc::default())
                    })
                    .collect()
            };
            for (name, prompt, images) in prompts {
                engine.begin_sequence().unwrap();
                let before = engine.draft_counters();
                let options = GenerationOptions {
                    images,
                    ..options((sampling, 300, &ids::STOP_TOKENS))
                };
                let found = answer((&mut engine, &prompt, &options, &[]));
                let counters = since((engine.draft_counters(), before));
                println!(
                    "{kind:?}, {how}, {name}: {} prompt tokens, {} tokens, {:.2} per window, {:?} of {:?} kept",
                    prompt.len(),
                    found.tokens.len(),
                    counters.acceptance_length(),
                    counters.kept,
                    counters.proposed
                );
            }

            pooled[index] = since((engine.draft_counters(), start));
        }

        println!(
            "{kind:?}, {how}: {:.2} tokens per window after images, {:.2} on text",
            pooled[0].acceptance_length(),
            pooled[1].acceptance_length()
        );
    }
}

#[test]
#[ignore = "needs a card, 19 GB of RAM and some minutes"]
fn dflash_acceptance_after_images() {
    acceptance_after_images(DrafterKind::Dflash2);
}

#[test]
#[ignore = "needs a card, 19 GB of RAM and some minutes"]
fn mtp_acceptance_after_images() {
    acceptance_after_images(DrafterKind::Mtp);
}

/// Bytes in use on the 5070.
fn used() -> u64 {
    let bus = setup().context.device().pci_bus_id().unwrap();
    let nvml = Nvml::init().unwrap();
    nvml.gpu(&bus).unwrap().sample().unwrap().memory_used
}

#[test]
#[ignore = "needs the 5070, 19 GB of RAM and some minutes"]
fn the_plan_covers_what_the_drafters_take() {
    let measure = |drafter| {
        let before = used();
        let engine = engine((drafter, true));
        (used() - before, engine.plan().drafter as u64)
    };
    let (plain, none) = measure(None);
    assert_eq!(none, 0);
    for kind in [DrafterKind::Dflash2, DrafterKind::Mtp] {
        let (with, planned) = measure(Some(DraftConfig::new(kind)));
        let taken = with.saturating_sub(plain);
        println!("{kind:?}: planned {planned} B, took {taken} B more than an engine without it");
        // The rest is kernels, graphs and the rounding of allocations, which the reserve of 512 MiB is for.
        assert!(
            taken < planned + (96 << 20),
            "{taken} B for {planned} planned"
        );
        assert!(
            planned < taken + (32 << 20),
            "{planned} B planned for {taken}"
        );
    }
}

/// The distribution of the token after a row, in `f64` from its logits, as the sampling defines it.
fn distribution((logits, sampling): (&[u16], Sampling)) -> Vec<(u32, f64)> {
    let mut ranked: Vec<(u32, f64)> = (0..)
        .zip(logits.iter().map(|bits| f64::from(bf16_bits_to_f32(*bits))))
        .collect();
    ranked.sort_by(|left, right| right.1.total_cmp(&left.1));
    ranked.truncate(sampling.top_k as usize);
    let best = ranked[0].1;
    let mut weights: Vec<(u32, f64)> = ranked
        .iter()
        .map(|(id, logit)| {
            (
                *id,
                ((logit - best) / f64::from(sampling.temperature)).exp(),
            )
        })
        .collect();
    let limit = f64::from(sampling.top_p) * weights.iter().map(|(_, weight)| weight).sum::<f64>();
    let mut reached = 0.0;
    let kept = weights
        .iter()
        .take_while(|(_, weight)| {
            let keeps = reached == 0.0 || reached < limit;
            reached += weight;
            keeps
        })
        .count();
    weights.truncate(kept);
    let total: f64 = weights.iter().map(|(_, weight)| weight).sum();
    weights
        .into_iter()
        .map(|(id, weight)| (id, weight / total))
        .collect()
}

/// The distribution after `tokens` with these images that the engine gives in windows of its own.
fn exact((engine, tokens, images): (&mut Engine, &[u32], &Arc<PromptImages>)) -> Vec<(u32, f64)> {
    engine.begin_sequence().unwrap();
    engine.set_images(Arc::clone(images)).unwrap();
    for window in tokens.chunks(8) {
        engine
            .window(&WindowRequest {
                tokens: window,
                choose: Choose::Last,
                sampling: Sampling::GREEDY,
                uniforms: &[],
            })
            .unwrap();
        engine.commit(window.len()).unwrap();
    }

    distribution((&engine.logits(0).unwrap(), OFFICIAL))
}

/// Chi-squared of counts against a distribution, with everything expected less than 5 times put together. Returns it with
/// its degrees of freedom. A token that cannot occur makes it infinite.
fn chi_squared((counts, expected): (&Counts, &Chances)) -> (f64, usize) {
    let runs: u32 = counts.iter().map(|(_, count)| count).sum();
    if counts
        .iter()
        .any(|(id, _)| expected.iter().all(|(other, _)| other != id))
    {
        return (f64::INFINITY, 1);
    }

    let (mut rare, mut sum, mut bins) = ((0.0, 0.0), 0.0, 0);
    let mut add = |found: f64, expected: f64| {
        sum += (found - expected).powi(2) / expected;
        bins += 1;
    };
    for (id, probability) in expected {
        let found = counts
            .iter()
            .find(|(other, _)| other == id)
            .map_or(0.0, |(_, count)| f64::from(*count));
        let wanted = probability * f64::from(runs);
        if wanted < 5.0 {
            rare = (rare.0 + found, rare.1 + wanted);
        } else {
            add(found, wanted);
        }
    }

    if rare.1 > 0.0 {
        add(rare.0, rare.1);
    }

    (sum, bins - 1)
}

/// The 99.99% point of chi-squared, by Wilson and Hilferty.
fn limit(freedom: usize) -> f64 {
    let part = 2.0 / (9.0 * freedom as f64);
    freedom as f64 * (1.0 - part + 3.719 * part.sqrt()).powi(3)
}

#[test]
#[ignore = "needs one card, 19 GB of RAM and 10 to 20 minutes"]
fn sampled_dflash_drafts_in_full_windows_keep_the_models_distribution() {
    sampled((DrafterKind::Dflash2, Some(7), false));
}

#[test]
#[ignore = "needs one card, 19 GB of RAM and 10 to 20 minutes"]
fn sampled_dflash_drafts_in_windows_of_the_policy_keep_the_models_distribution() {
    sampled((DrafterKind::Dflash2, None, false));
}

#[test]
#[ignore = "needs one card, 19 GB of RAM and 10 to 20 minutes"]
fn sampled_mtp_drafts_in_full_windows_keep_the_models_distribution() {
    sampled((DrafterKind::Mtp, Some(7), false));
}

#[test]
#[ignore = "needs one card, 19 GB of RAM and 10 to 20 minutes"]
fn sampled_mtp_drafts_in_windows_of_the_policy_keep_the_models_distribution() {
    sampled((DrafterKind::Mtp, None, false));
}

#[test]
#[ignore = "needs one card, 19 GB of RAM and 10 to 20 minutes"]
fn sampled_dflash_drafts_after_an_image_keep_the_models_distribution() {
    sampled((DrafterKind::Dflash2, Some(7), true));
}

#[test]
#[ignore = "needs one card, 19 GB of RAM and 10 to 20 minutes"]
fn sampled_mtp_drafts_after_an_image_keep_the_models_distribution() {
    sampled((DrafterKind::Mtp, Some(7), true));
}

/// Samples the same two positions many times, after an image if `with_image`, and compares them with the model's own
/// probabilities.
fn sampled((kind, drafts, with_image): (DrafterKind, Option<usize>, bool)) {
    const RUNS: u32 = 4000;
    let tokenizer = tokenizer();
    let text = tokenizer.encode_text("The old man opened the door and saw");
    let config = DraftConfig { kind, drafts };
    let (prompt, images, mut engine) = if with_image {
        let image = Arc::new(PreparedImage::new(&golden("alpha.png")).unwrap());
        let pads = vec![ids::IMAGE_PAD; image.grid().tokens()];
        let prompt = [&tokenizer.encode_text("A picture:\n")[..], &pads, &text].concat();
        let images = PromptImages::new((&prompt, vec![image])).unwrap();
        (prompt, Arc::new(images), vision_engine(Some(config)))
    } else {
        (text, Arc::default(), engine((Some(config), true)))
    };
    let anchor = tokenizer.encode_text(" a")[0];
    let after_anchor = [prompt.as_slice(), &[anchor]].concat();
    let first = exact((&mut engine, &after_anchor, &images));
    let common = first[0].0;
    let second = exact((
        &mut engine,
        &[after_anchor.as_slice(), &[common]].concat(),
        &images,
    ));
    println!("{} and {} possible tokens", first.len(), second.len());
    let before = engine.draft_counters();
    let (mut firsts, mut seconds) = (Counts::new(), Counts::new());
    let count = |(counts, id): (&mut Counts, u32)| match counts
        .iter_mut()
        .find(|(other, _)| *other == id)
    {
        Some((_, count)) => *count += 1,
        None => counts.push((id, 1)),
    };
    for seed in 0..RUNS {
        let options = GenerationOptions {
            seed: u64::from(seed),
            images: Arc::clone(&images),
            ..options((OFFICIAL, 9, &[]))
        };
        let mut generation = Generation::start((&mut engine, &prompt, options)).unwrap();
        generation.force(anchor);
        let tokens: Vec<u32> = (0..3)
            .map(|_| generation.next_token(&mut engine).unwrap().unwrap())
            .collect();
        count((&mut firsts, tokens[1]));
        if tokens[1] == common {
            count((&mut seconds, tokens[2]));
        }
    }

    let counters = since((engine.draft_counters(), before));
    println!(
        "{drafts:?} drafts: {:?} of {:?} kept",
        counters.kept, counters.proposed
    );
    assert!(counters.kept[0] > 0 && counters.kept[0] < counters.proposed[0]);
    for (name, counts, expected) in [("first", &firsts, &first), ("second", &seconds, &second)] {
        let (found, freedom) = chi_squared((counts, expected));
        let runs: u32 = counts.iter().map(|(_, count)| count).sum();
        println!(
            "{drafts:?} drafts, {name} token: {found:.1} with {freedom} degrees of freedom, limit {:.1}, {runs} runs",
            limit(freedom)
        );
        assert!(found < limit(freedom));
    }
}

#[test]
#[ignore = "needs the 5070, 19 GB of RAM and some minutes"]
fn dflash_acceptance_on_prose_code_and_structured_text() {
    acceptance((DrafterKind::Dflash2, 2.0));
}

#[test]
#[ignore = "needs the 5070, 19 GB of RAM and some minutes"]
fn mtp_acceptance_on_prose_code_and_structured_text() {
    acceptance((DrafterKind::Mtp, 1.5));
}

/// Prints how many tokens a window gives. At least `least` in windows of a fixed size, far below what others report, but more
/// than wrong hidden states would give.
fn acceptance((kind, least): (DrafterKind, f64)) {
    let efforts = [ReasoningEffort::Off, ReasoningEffort::High];
    for drafts in [Some(7), None] {
        let config = DraftConfig { kind, drafts };
        let mut engine = engine((Some(config), false));
        for (sampling, how) in [(Sampling::GREEDY, "greedy"), (OFFICIAL, "T=1")] {
            let start = engine.draft_counters();
            for (name, question) in QUESTIONS {
                for effort in efforts {
                    let prompt = chat((question, effort));
                    let before = engine.draft_counters();
                    let time = Instant::now();
                    let options = options((sampling, 400, &ids::STOP_TOKENS));
                    let found = answer((&mut engine, &prompt, &options, &[]));
                    let counters = since((engine.draft_counters(), before));
                    println!(
                        "{drafts:?} drafts, {how}, {name}, {effort:?}: {} tokens, {:.2} per window, {:?} of {:?} kept, \
                         {:.0} tok/s in this one run, prompt included",
                        found.tokens.len(),
                        counters.acceptance_length(),
                        counters.kept,
                        counters.proposed,
                        found.tokens.len() as f64 / time.elapsed().as_secs_f64()
                    );
                }
            }

            let pooled = since((engine.draft_counters(), start)).acceptance_length();
            println!("{drafts:?} drafts, {how}, all: {pooled:.2} tokens per window");
            assert!(drafts.is_none() || pooled > least, "{pooled}");
        }
    }
}

//! Peer mode on the first four layers of the real model, with each card as the main one.
//!
//! `cargo test --release -p gravel-core --test peer -- --ignored --test-threads 1 --nocapture`
//!
//! With a frozen placement and `ReplyForm::Outputs`, two cards have to give the bits of one card that holds the experts of
//! both. See `docs/spec/peer-mode.md` for when that can hold.

#![allow(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    missing_docs,
    clippy::missing_docs_in_private_items,
    reason = "integration test"
)]

mod decode_support;

use decode_support::{WIDTH, distance, models, tokenizer};
use gravel_core::decode::{
    Choose, DecodeError, Engine, EngineConfig, HostRequest, HostWeights, PromptRequest, PromptSize,
    WindowRequest, open_card,
};
use gravel_core::experts::ExpertId;
use gravel_core::experts::card::{CardSetup, CardTier};
use gravel_core::experts::counters::ExpertSnapshot;
use gravel_core::experts::peer::{PeerCard, PeerConfig, PeerSetup};
use gravel_core::experts::placement::PlacementError;
use gravel_core::experts::policy::Policy;
use gravel_core::experts::service::{MissService, decode_pool};
use gravel_cpu::{PartialExecutor, Topology, WorkerPool};
use gravel_kernels::dense::WeightFormat;
use gravel_kernels::head::Sampling;
use gravel_kernels::moe::mailbox::Mailbox;
use gravel_kernels::moe::peer::ReplyForm;
use gravel_kernels::moe::{
    MoeKernels, MoeLayer, MoeScratch, MoeTier, MoeWeights, MoeWindow, NOT_RESIDENT,
};
use gravel_model::pack::{Pack, SectionKind};
use gravel_sys::cuda::{Context, DevicePtr};
use std::sync::Arc;
use std::time::{Duration, Instant};

const LAYERS: usize = 4;
const EXPERTS: usize = LAYERS * 256;
const ORDERS: [[usize; 2]; 2] = [[0, 1], [1, 0]];

struct Setup {
    pack: Pack,
    cards: [Context; 2],
    host: Arc<HostWeights>,
}

fn setup() -> Setup {
    setup_layers(LAYERS)
}

fn setup_layers(layers: usize) -> Setup {
    let cards = [open_card(0).unwrap(), open_card(1).unwrap()];
    let pack = Pack::open(&models().join("qwen4-35b-a3b.gravel")).unwrap();
    let host = HostWeights::load(&HostRequest {
        pack: &pack,
        context: &cards[0],
        keep_free: 2 << 30,
        threads: 4,
        layers,
        snapshots: 0,
    })
    .unwrap();
    Setup {
        pack,
        cards,
        host: Arc::new(host),
    }
}

impl Setup {
    fn config() -> EngineConfig {
        EngineConfig {
            copies_per_window: 0,
            layers: LAYERS,
            ..EngineConfig::new(4096)
        }
    }

    fn load(&self, (card, config): (usize, &EngineConfig)) -> Result<Engine, DecodeError> {
        Engine::load((&self.cards[card], &self.pack, &self.host, config))
    }

    /// One card with a fixed number of experts and no swaps.
    fn one(&self, (card, experts): (usize, usize)) -> Engine {
        let config = EngineConfig {
            slots: Some(experts),
            ..Self::config()
        };
        self.load((card, &config)).unwrap()
    }

    fn peer(&self, (card, shares, form): (usize, &str, ReplyForm)) -> PeerConfig {
        PeerConfig {
            shares: Some(shares.parse().unwrap()),
            form,
            ..PeerConfig::new(self.cards[card].clone())
        }
    }

    /// Two cards and no swaps.
    fn two(&self, (order, shares, form): ([usize; 2], &str, ReplyForm)) -> Engine {
        let config = EngineConfig {
            peer: Some(self.peer((order[1], shares, form))),
            ..Self::config()
        };
        self.load((order[0], &config)).unwrap()
    }
}

fn tokens(count: usize) -> Vec<u32> {
    let text = include_str!("../../../docs/spec/text-decoder.md");
    tokenizer().encode_text(text)[..count].to_vec()
}

/// The streams after every layer, from windows of 1 to 8 rows launched layer by layer.
fn traced((engine, tokens): (&mut Engine, &[u32])) -> Vec<u16> {
    engine.begin_sequence().unwrap();
    let mut streams = Vec::new();
    let mut rest = tokens;
    for rows in (1..=8).cycle() {
        if rest.is_empty() {
            break;
        }

        let (window, after) = rest.split_at(rows.min(rest.len()));
        let layers = engine.traced_window((window, None)).unwrap();
        streams.extend(layers.into_iter().flatten());
        engine.commit(window.len()).unwrap();
        rest = after;
    }

    streams
}

/// Greedy tokens and every row's logits of whole windows, which run as captured graphs.
fn greedy((engine, tokens): (&mut Engine, &[u32])) -> (Vec<u32>, Vec<u16>) {
    engine.begin_sequence().unwrap();
    let mut output = (Vec::new(), Vec::new());
    for (index, window) in tokens.chunks(5).chain([&tokens[..1]; 4]).enumerate() {
        let run = engine
            .window(&WindowRequest {
                tokens: window,
                choose: Choose::All,
                sampling: Sampling::GREEDY,
                uniforms: &[],
            })
            .unwrap_or_else(|error| panic!("window {index}: {error}"));
        output.0.extend(run.tokens);
        for row in 0..window.len() {
            output.1.extend(engine.logits(row).unwrap());
        }

        engine.commit(window.len()).unwrap();
    }

    output
}

#[test]
#[ignore = "needs both GPUs and the pack"]
fn two_cards_give_the_bits_of_one_that_holds_the_experts_of_both() {
    let setup = setup();
    let tokens = tokens(120);
    for order in ORDERS {
        // All on the cards, and then 40% in RAM.
        for (shares, held) in [("30,70", EXPERTS), ("20,40", 614)] {
            let want = {
                let mut engine = setup.one((order[0], held));
                let want = (
                    traced((&mut engine, &tokens)),
                    greedy((&mut engine, &tokens)),
                );
                let misses = engine.expert_counters().host.evaluations;
                assert_eq!(misses == 0, held == EXPERTS);
                want
            };
            let mut engine = setup.two((order, shares, ReplyForm::Outputs));
            let got = traced((&mut engine, &tokens));
            let (error, differing) = distance((&got, &want.0));
            println!("{order:?} {shares} outputs: {error:.2e}, {differing:.5} differ");
            assert!(got == want.0, "{order:?} {shares}: the streams differ");
            assert!(
                greedy((&mut engine, &tokens)) == want.1,
                "{order:?} {shares}: the graphs give other tokens or logits"
            );
            let counters = engine.expert_counters();
            let peer = counters.peer.unwrap();
            println!("  {counters:?}");
            assert!(peer.evaluations > 1000 && peer.deadline_misses == 0);
            assert_eq!(counters.host.evaluations == 0, held == EXPERTS);
            drop(engine);

            // Sums are added in another order, so most bits agree and the rest is rounding.
            let mut engine = setup.two((order, shares, ReplyForm::Sums));
            let got = traced((&mut engine, &tokens));
            let mut each: Vec<f64> = got
                .chunks(WIDTH)
                .zip(want.0.chunks(WIDTH))
                .map(|(ours, theirs)| distance((ours, theirs)).0)
                .collect();
            each.sort_by(f64::total_cmp);
            let (_, differing) = distance((&got, &want.0));
            let (tokens_got, _) = greedy((&mut engine, &tokens));
            let same = tokens_got
                .iter()
                .zip(&want.1.0)
                .filter(|(a, b)| a == b)
                .count();
            println!(
                "{order:?} {shares} sums: {differing:.5} of the values differ, relative error per row and layer: median \
                 {:.2e}, max {:.2e}; {same} of {} greedy tokens agree",
                each[each.len() / 2],
                each[each.len() - 1],
                tokens_got.len()
            );
            assert!(each[each.len() / 2] < 1e-2);
        }
    }
}

#[test]
#[ignore = "needs both GPUs and the pack"]
fn a_late_or_lost_peer_is_replaced_by_the_cpu() {
    let setup = setup();
    let tokens = tokens(120);
    for order in ORDERS {
        // What the main card and the CPU give without any peer. 30% of 1,024 are 307.
        let want = traced((&mut setup.one((order[0], 307)), &tokens));
        let mut peer = setup.peer((order[1], "30,70", ReplyForm::Sums));
        peer.deadline = Duration::ZERO;
        let config = EngineConfig {
            peer: Some(peer),
            ..Setup::config()
        };
        let mut engine = setup.load((order[0], &config)).unwrap();
        let late = traced((&mut engine, &tokens));
        let counters = engine.expert_counters();
        let peer = counters.peer.unwrap();
        println!("{order:?} without patience: {peer:?}");
        assert!(peer.deadline_misses > 0 && !peer.is_lost);
        assert!(counters.host.evaluations >= peer.late_evaluations);
        assert!(peer.late_evaluations > 0);
        let error = distance((&late, &want)).0;
        println!("  relative error against no peer {error:.2e}");
        assert!(error < 0.1);
        greedy((&mut engine, &tokens));

        // Without the peer it is one card, bit for bit.
        engine.disconnect_peer().unwrap();
        let before = engine.expert_counters().peer.unwrap();
        assert!(before.is_lost);
        assert!(traced((&mut engine, &tokens)) == want, "{order:?}");
        let after = engine.expert_counters().peer.unwrap();
        assert_eq!(after.exchanges, before.exchanges);
        greedy((&mut engine, &tokens));
    }
}

#[test]
#[ignore = "needs both GPUs and the pack"]
fn prompt_passes_give_the_bits_of_one_card() {
    let setup = setup();
    let tokens = tokens(200);
    let prompt = Some(PromptSize {
        chunk: 8,
        pass: 64,
        ring: 256,
        shortest: 1,
        fp4: false,
    });
    let run = |engine: &mut Engine| -> Vec<u16> {
        engine.begin_sequence().unwrap();
        let mut streams = Vec::new();
        for pass in tokens.chunks(64) {
            let request = PromptRequest {
                tokens: pass,
                choose: None,
            };
            engine.prompt(&request).unwrap();
            streams.extend(engine.prompt_streams(pass.len()).unwrap());
        }

        // A window after them, with the peer again.
        streams.extend(
            engine
                .traced_window((&tokens[..8], None))
                .unwrap()
                .pop()
                .unwrap(),
        );
        streams
    };
    for order in ORDERS {
        let config = EngineConfig {
            slots: Some(EXPERTS),
            prompt,
            ..Setup::config()
        };
        let want = run(&mut setup.load((order[0], &config)).unwrap());
        let config = EngineConfig {
            peer: Some(setup.peer((order[1], "30,70", ReplyForm::Outputs))),
            prompt,
            ..Setup::config()
        };
        let mut engine = setup.load((order[0], &config)).unwrap();
        assert!(run(&mut engine) == want, "{order:?}");
        assert!(engine.expert_counters().peer.unwrap().exchanges > 0);
    }
}

#[test]
#[ignore = "needs both GPUs and the pack"]
fn swaps_move_experts_between_the_cards_and_keep_the_counts() {
    let setup = setup();
    let tokens = tokens(900);
    for order in ORDERS {
        let config = EngineConfig {
            copies_per_window: 16,
            peer: Some(setup.peer((order[1], "15,60", ReplyForm::Sums))),
            ..Setup::config()
        };
        let mut engine = setup.load((order[0], &config)).unwrap();
        let start = engine.expert_counters();
        assert_eq!(
            (start.card.resident, start.peer.unwrap().card.resident),
            (154, 614)
        );
        engine.begin_sequence().unwrap();
        let mut last = start;
        for part in tokens.chunks(300) {
            for window in part.chunks(8) {
                engine
                    .window(&WindowRequest {
                        tokens: window,
                        choose: Choose::None,
                        sampling: Sampling::GREEDY,
                        uniforms: &[],
                    })
                    .unwrap();
                engine.commit(window.len()).unwrap();
            }

            let now = engine.expert_counters();
            let peer = now.peer.unwrap();
            assert_eq!((now.card.resident, peer.card.resident), (154, 614));
            println!(
                "{order:?}: main {}, peer {}, RAM {} evaluations, {} and {} swaps",
                now.card_evaluations() - last.card_evaluations(),
                now.peer_evaluations() - last.peer_evaluations(),
                now.host.evaluations - last.host.evaluations,
                now.card.copies_landed - last.card.copies_landed,
                peer.card.copies_landed - last.peer.unwrap().card.copies_landed,
            );
            last = now;
        }

        // The output must stay that of one card while experts move: a table that names the wrong slot would show at
        // once. Sums and CPU experts still differ from it by rounding.
        let before = engine.expert_counters();
        let got = traced((&mut engine, &tokens[300..]));
        let after = engine.expert_counters();
        let moved = |now: ExpertSnapshot| now.peer.unwrap().card.copies_landed;
        assert!(moved(after) > moved(before) + 50, "nothing moved");
        drop(engine);
        let want = traced((&mut setup.one((order[0], EXPERTS)), &tokens[300..]));
        let mut each: Vec<f64> = got
            .chunks(WIDTH)
            .zip(want.chunks(WIDTH))
            .map(|(ours, theirs)| distance((ours, theirs)).0)
            .collect();
        each.sort_by(f64::total_cmp);
        let at = |percent: usize| each[(each.len() - 1) * percent / 100];
        println!(
            "  relative error per row and layer while swapping: median {:.2e}, p90 {:.2e}, p99 {:.2e}, max {:.2e}",
            at(50),
            at(90),
            at(99),
            at(100)
        );
        assert!(at(50) < 1e-2 && at(90) < 3e-2);
        assert!(last.card.copies_landed > 50);
        assert!(last.peer.unwrap().card.copies_landed > 50);
        assert_eq!(last.peer.unwrap().deadline_misses, 0);
        assert!(!last.peer.unwrap().is_lost);
    }
}

#[test]
#[ignore = "needs both GPUs and the pack"]
fn a_share_that_does_not_fit_is_refused_with_the_numbers() {
    let setup = setup();
    let mut peer = setup.peer((1, "30,70", ReplyForm::Sums));
    peer.reserve = 1 << 40;
    let config = EngineConfig {
        peer: Some(peer),
        ..Setup::config()
    };
    let error = setup.load((0, &config)).err().unwrap();
    println!("{error}");
    assert!(matches!(
        error,
        DecodeError::Placement(PlacementError::Share { wanted: 717, .. })
    ));
    // The main card, given fewer slots than its share.
    let config = EngineConfig {
        slots: Some(200),
        peer: Some(setup.peer((1, "30,70", ReplyForm::Sums))),
        ..Setup::config()
    };
    let error = setup.load((0, &config)).err().unwrap();
    println!("{error}");
    assert!(matches!(
        error,
        DecodeError::Placement(PlacementError::Share { wanted: 307, .. })
    ));
}

/// The dense weights of a layer's expert block on a card.
fn dense_layer((pack, context, layer): (&Pack, &Context, u32)) -> MoeLayer {
    let tensor = |suffix: &str| {
        let name = format!("model.language_model.layers.{layer}.mlp.{suffix}.weight");
        let location = pack.tensor((SectionKind::Dense, &name)).unwrap();
        let mut bytes = vec![0u8; location.range.length as usize];
        pack.read((location.range.offset, &mut bytes)).unwrap();
        bytes
    };
    let [router, gate, up, down, switch] = [
        "gate",
        "shared_expert.gate_proj",
        "shared_expert.up_proj",
        "shared_expert.down_proj",
        "shared_expert_gate",
    ]
    .map(tensor);
    let weights = MoeWeights {
        router: &router,
        shared_gate: &gate,
        shared_up: &up,
        shared_down: &down,
        shared_switch: &switch,
    };
    MoeLayer::upload((context, layer, &weights)).unwrap()
}

/// Pseudo-random BF16 block inputs of up to 0.5.
fn inputs(rows: usize) -> Vec<u16> {
    let mut state = 0x7777_5555_3333_1111u64;
    (0..rows * 2048)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let value = ((state >> 16) % 4096) as f32 / 4096.0 - 0.5;
            (value.to_bits() >> 16) as u16
        })
        .collect()
}

/// The expert kernels alone, with more rows than a decode window has: every expert of every row has the same output bits
/// on the peer as on the main card. Also shows that a peer whose main card never rings is free again after its limit.
#[test]
#[ignore = "needs both GPUs and the pack"]
fn every_experts_rows_have_the_same_bits_on_both_cards() {
    const LAYER: usize = 1;
    const ROWS: usize = 24;
    const WINDOW: u32 = 7;
    let setup = setup();
    // The experts of layer 1 after one of layer 0, which is all that the main card gets.
    let order: Vec<ExpertId> = std::iter::once((0, 0))
        .chain((0..256).map(|expert| (LAYER, expert)))
        .filter_map(ExpertId::new)
        .collect();
    for [main, other] in ORDERS {
        let (context, store) = (&setup.cards[main], setup.host.store());
        let kernels = MoeKernels::load(context).unwrap();
        let dense = dense_layer((&setup.pack, context, LAYER as u32));
        let stream = context.stream().unwrap();
        let window = context.alloc(4).unwrap();
        window.write((0, &[WINDOW])).unwrap();
        let (x, y) = (
            context.alloc(ROWS * 4096).unwrap(),
            context.alloc(ROWS * 4096).unwrap(),
        );
        x.write((0, inputs(ROWS).as_slice())).unwrap();
        let routes = context.alloc_mapped_host(ROWS * 16).unwrap();
        let tier_of = |(context, slots, order)| CardSetup {
            context,
            store,
            slots,
            ring: 0,
            copies_per_window: 0,
            policy: Policy::DEFAULT,
            order,
        };
        let whole = CardTier::new(&tier_of((context, 256, &order[1..]))).unwrap();
        let little = CardTier::new(&tier_of((context, 1, &order[..1]))).unwrap();
        let config = PeerConfig {
            form: ReplyForm::Outputs,
            deadline: Duration::from_secs(1),
            ..PeerConfig::new(setup.cards[other].clone())
        };
        let mut peer = PeerCard::new((
            &PeerSetup {
                config: &config,
                tier: tier_of((&config.context, 256, &order)),
                main: context,
                swap_cpu: None,
                rows: ROWS,
                layers: LAYERS,
                limit: Duration::from_millis(100),
            },
            &little,
        ))
        .unwrap();
        let on_peer = peer.tier().published().iter().skip(256).take(256);
        assert!(on_peer.clone().all(|slot| *slot != NOT_RESIDENT));
        let mailboxes = context
            .alloc_mapped_host(LAYERS * peer.link().layout.fallback().stride())
            .unwrap();
        let run = |card: &CardTier, link: Option<_>| {
            let scratch = MoeScratch::new(context, ROWS).unwrap();
            let tier = MoeTier {
                slots: card.slots(),
                residency: card.table(),
                window: &window,
                mailboxes: context.device_pointer(mailboxes.view()).unwrap(),
                layout: peer.link().layout.fallback(),
                timeout_ns: 1_000_000,
            };
            let mut params = MoeKernels::params((
                &dense,
                &scratch,
                &tier,
                &MoeWindow {
                    x: x.ptr(),
                    y: y.ptr(),
                    report: context.device_pointer(routes.view()).unwrap(),
                    partial: DevicePtr::NULL,
                    rows: ROWS as u32,
                },
            ))
            .unwrap();
            if let Some(link) = link {
                gravel_kernels::moe::peer::PeerLink::attach(&link, &mut params).unwrap();
            }

            (scratch, params)
        };
        let read = || {
            let mut output = vec![0u16; ROWS * 2048];
            y.read((0, output.as_mut_slice())).unwrap();
            output
        };
        let (scratch, params) = run(&whole, None);
        kernels.forward((&stream, &params)).unwrap();
        stream.sync().unwrap();
        let want = read();
        let outputs: Vec<Vec<f32>> = (0..ROWS)
            .map(|row| scratch.read_outputs(row).unwrap())
            .collect();

        let (_scratch, params) = run(&little, Some(peer.link()));
        // Nobody rings.
        let start = Instant::now();
        peer.launch((&stream, WINDOW - 1, ROWS, Some(LAYER)))
            .unwrap();
        peer.settle(&stream).unwrap();
        println!(
            "{main} then {other}: an abandoned peer took {:?}, lost: {}",
            start.elapsed(),
            peer.counters().is_lost
        );
        assert!(start.elapsed() < Duration::from_secs(2));
        assert!(
            !peer.counters().is_lost,
            "the peer was still waiting after its limit"
        );

        peer.launch((&stream, WINDOW, ROWS, Some(LAYER))).unwrap();
        kernels.forward((&stream, &params)).unwrap();
        stream.sync().unwrap();
        peer.settle(&stream).unwrap();
        let counters = peer.counters();
        println!("  {counters:?}");
        assert_eq!(counters.evaluations, (ROWS * 8) as u64);
        for (row, outputs) in outputs.iter().enumerate() {
            let mut got = vec![0.0f32; 8 * 2048];
            peer.read_reply((LAYER, row * 8 * 2048, &mut got)).unwrap();
            assert!(got.iter().any(|value| *value != 0.0));
            let same = got
                .iter()
                .zip(outputs)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "row {row}");
        }

        assert!(read() == want, "the block outputs differ");
    }
}

/// Continues a text greedily, one token per window. Returns the tokens and the time of the windows after the text.
fn continue_text((engine, text, count): (&mut Engine, &[u32], usize)) -> (Vec<u32>, Duration) {
    engine.begin_sequence().unwrap();
    let mut window = |tokens: &[u32]| {
        let output = engine
            .window(&WindowRequest {
                tokens,
                choose: Choose::Last,
                sampling: Sampling::GREEDY,
                uniforms: &[],
            })
            .unwrap();
        engine.commit(tokens.len()).unwrap();
        output.tokens[0]
    };
    let mut next = text.chunks(8).map(&mut window).last().unwrap();
    let start = Instant::now();
    let tokens = (0..count)
        .map(|_| {
            let token = next;
            next = window(&[token]);
            token
        })
        .collect();
    (tokens, start.elapsed())
}

/// No card holds the whole model, so splits are compared with each other: with every expert on a card and
/// `ReplyForm::Outputs`, the tokens must not depend on where the experts are. Needs 20 GB of free RAM.
#[test]
#[ignore = "needs both GPUs, the pack and 20 GB of free RAM"]
fn the_whole_model_gives_the_same_tokens_for_every_split() {
    const COUNT: usize = 96;
    let setup = setup_layers(40);
    let text = tokens(96);
    let config = |peer, copies_per_window| EngineConfig {
        format: WeightFormat::Int8Rows,
        copies_per_window,
        peer: Some(peer),
        ..EngineConfig::new(4096)
    };
    for (order, splits) in [([0, 1], ["25,75", "35,65"]), ([1, 0], ["50,50", "60,40"])] {
        let mut want: Option<Vec<u32>> = None;
        for split in splits {
            let peer = setup.peer((order[1], split, ReplyForm::Outputs));
            let mut engine = setup.load((order[0], &config(peer, 0))).unwrap();
            let (got, time) = continue_text((&mut engine, &text, COUNT));
            let counters = engine.expert_counters();
            println!("{order:?} {split} outputs: {COUNT} windows in {time:?}, {counters:?}");
            assert_eq!(counters.host.evaluations, 0);
            assert_eq!(counters.peer.unwrap().deadline_misses, 0);
            let want = want.get_or_insert_with(|| got.clone());
            assert_eq!(&got, want, "{order:?} {split}");
        }

        let want = want.unwrap();
        println!("{:?}", tokenizer().decode(&want));
        // As the engine runs by default: sums, swaps, and the main card filled first. Then with experts in RAM.
        let filled = PeerConfig::new(setup.cards[order[1]].clone());
        let spilled = setup.peer((order[1], "20,50", ReplyForm::Sums));
        for (name, peer) in [("default", filled), ("20,50", spilled)] {
            let mut engine = setup.load((order[0], &config(peer, 32))).unwrap();
            let (got, time) = continue_text((&mut engine, &text, COUNT));
            let same = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
            let counters = engine.expert_counters();
            println!(
                "{order:?} {name} sums: {COUNT} windows in {time:?}, the first {same} tokens agree, {counters:?}"
            );
            assert_eq!(counters.peer.unwrap().deadline_misses, 0);
            assert!(name == "default" || counters.host.evaluations > 0);
        }
    }
}

/// The logits of every row of a text, in windows of 8, as numbers.
fn text_logits((engine, text): (&mut Engine, &[u32])) -> Vec<Vec<f32>> {
    engine.begin_sequence().unwrap();
    let mut all = Vec::new();
    for window in text.chunks(8) {
        engine
            .window(&WindowRequest {
                tokens: window,
                choose: Choose::All,
                sampling: Sampling::GREEDY,
                uniforms: &[],
            })
            .unwrap();
        all.extend((0..window.len()).map(|row| {
            let bits = engine.logits(row).unwrap();
            bits.iter()
                .map(|bits| f32::from_bits(u32::from(*bits) << 16))
                .collect::<Vec<f32>>()
        }));
        engine.commit(window.len()).unwrap();
    }

    all
}

/// The best token of a row.
fn best(logits: &[f32]) -> usize {
    (0..logits.len()).fold(0, |best, token| {
        if logits[token] > logits[best] {
            token
        } else {
            best
        }
    })
}

/// With the same tokens given, how far each way of running the experts is from two cards with `ReplyForm::Outputs`. One
/// card and the CPU, which is the mode without a peer, is the yardstick: a peer's sums must not be further away.
#[test]
#[ignore = "needs both GPUs, the pack and 20 GB of free RAM"]
fn sums_differ_from_outputs_no_more_than_the_cpu_tier_does() {
    let setup = setup_layers(40);
    let text = tokens(512);
    let config = |peer, copies_per_window| EngineConfig {
        format: WeightFormat::Int8Rows,
        copies_per_window,
        peer,
        ..EngineConfig::new(4096)
    };
    let of = |config: EngineConfig| {
        let mut engine = setup.load((0, &config)).unwrap();
        let logits = text_logits((&mut engine, &text));
        (logits, engine.expert_counters())
    };
    let peer = |shares, form| Some(setup.peer((1, shares, form)));
    let (want, _) = of(config(peer("35,65", ReplyForm::Outputs), 0));
    let mut shares = Vec::new();
    for (name, config) in [
        ("one card and the CPU, frozen", config(None, 0)),
        ("sums, frozen", config(peer("35,65", ReplyForm::Sums), 0)),
        ("sums, swapping", config(peer("35,65", ReplyForm::Sums), 32)),
        (
            "sums, 30% in RAM, swapping",
            config(peer("20,50", ReplyForm::Sums), 32),
        ),
    ] {
        let (got, counters) = of(config);
        let mut margins = Vec::new();
        let mut errors = Vec::new();
        for (ours, theirs) in got.iter().zip(&want) {
            let (a, b) = (best(ours), best(theirs));
            if a != b {
                margins.push(theirs[b] - theirs[a]);
            }

            let error: f32 = ours.iter().zip(theirs).map(|(a, b)| (a - b).powi(2)).sum();
            errors.push((error / ours.len() as f32).sqrt());
        }

        margins.sort_by(f32::total_cmp);
        errors.sort_by(f32::total_cmp);
        println!(
            "{name}: {} of {} best tokens differ, by these margins of the others' logits {margins:?}; RMS logit difference \
             median {:.3}, p90 {:.3}; peer {}, CPU {} evaluations",
            margins.len(),
            want.len(),
            errors[errors.len() / 2],
            errors[errors.len() * 9 / 10],
            counters.peer_evaluations(),
            counters.host.evaluations
        );
        shares.push((margins.len(), errors[errors.len() / 2]));
    }

    // Twice the yardstick, because 512 tokens are a small sample.
    let (differing, error) = shares[0];
    for (count, median) in &shares[1..] {
        assert!(*count <= 2 * differing.max(4) && *median <= 2.0 * error);
    }
}

/// A peer that never runs: its region stays zero, so the output can only be right if the main card takes the CPU's answer.
/// It must then have the bits of the same experts as ordinary misses.
#[test]
#[ignore = "needs both GPUs and the pack"]
fn a_peer_that_never_answers_gives_the_bits_of_ordinary_misses() {
    const LAYER: usize = 1;
    const ROWS: usize = 8;
    let setup = setup();
    let store = setup.host.store();
    let pool = WorkerPool::new(&decode_pool(&Topology::detect().unwrap().engine())).unwrap();
    let executor = PartialExecutor::detect((pool, ROWS)).unwrap();
    let mut service = MissService::new((Arc::clone(store), executor, ROWS));
    let layout = service.layout();
    // The main card has 100 experts of the layer, and the peer the other 156.
    let order: Vec<ExpertId> = (0..256)
        .filter_map(|expert| ExpertId::new((LAYER, expert)))
        .collect();
    for [main, other] in ORDERS {
        let context = &setup.cards[main];
        let kernels = MoeKernels::load(context).unwrap();
        let dense = dense_layer((&setup.pack, context, LAYER as u32));
        let scratch = MoeScratch::new(context, ROWS).unwrap();
        let stream = context.stream().unwrap();
        let number = context.alloc(4).unwrap();
        let (x, y) = (
            context.alloc(ROWS * 4096).unwrap(),
            context.alloc(ROWS * 4096).unwrap(),
        );
        x.write((0, inputs(ROWS).as_slice())).unwrap();
        let tier_of = |(context, slots)| CardSetup {
            context,
            store,
            slots,
            ring: 0,
            copies_per_window: 0,
            policy: Policy::DEFAULT,
            order: &order,
        };
        let card = CardTier::new(&tier_of((context, 100))).unwrap();
        let config = PeerConfig {
            deadline: Duration::from_millis(2),
            ..PeerConfig::new(setup.cards[other].clone())
        };
        let peer = PeerCard::new((
            &PeerSetup {
                config: &config,
                tier: tier_of((&config.context, 156)),
                main: context,
                swap_cpu: None,
                rows: ROWS,
                layers: LAYERS,
                limit: Duration::from_millis(100),
            },
            &card,
        ))
        .unwrap();
        let mailboxes = context.alloc_mapped_host(40 * layout.stride()).unwrap();
        let zeros = vec![0u8; mailboxes.view().len()];
        mailboxes.view().write((0, zeros.as_slice())).unwrap();
        let tier = MoeTier {
            slots: card.slots(),
            residency: card.table(),
            window: &number,
            mailboxes: context.device_pointer(mailboxes.view()).unwrap(),
            layout,
            timeout_ns: 2_000_000_000,
        };
        let window = MoeWindow {
            x: x.ptr(),
            y: y.ptr(),
            report: DevicePtr::NULL,
            partial: DevicePtr::NULL,
            rows: ROWS as u32,
        };
        let alone = MoeKernels::params((&dense, &scratch, &tier, &window)).unwrap();
        let mut attached = alone;
        peer.link().attach(&mut attached).unwrap();
        let mut run = |params: &_, window: u32| {
            let before = service.counters().evaluations;
            stream.write((&number, 0, &[window])).unwrap();
            service.warm_up();
            kernels.forward((&stream, params)).unwrap();
            let views = [mailboxes.view(), peer.fallback()];
            let mut done = || stream.is_idle();
            let served = service.serve_all((&views, window, &mut done)).unwrap();
            assert_eq!((served.requests, served.failure), (1, None));
            let faulted = views
                .iter()
                .any(|view| Mailbox::new((view, layout, LAYER)).fault(window).is_some());
            assert!(!faulted);
            let mut output = vec![0u16; ROWS * 2048];
            y.read((0, output.as_mut_slice())).unwrap();
            (output, service.counters().evaluations - before)
        };
        let (want, misses) = run(&alone, 1);
        let (got, fallbacks) = run(&attached, 2);
        println!("[{main}, {other}]: {misses} evaluations as misses, {fallbacks} as fallback");
        assert!(misses > 8 && misses == fallbacks);
        assert!(got == want, "the CPU's answer for the peer was not used");
    }
}

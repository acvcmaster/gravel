//! The host side of the experts on real weights and real cards.
//!
//! `cargo test --release -p gravel-core --test experts -- --ignored --test-threads 1`
//!
//! They load 2 of the 40 layers, 0.9 GiB. One test runs the real expert kernels against the miss service.
//! Another plays the device with a host thread, to check the sums against the reference and to post bad
//! requests that the kernels would never make.

#![allow(
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::print_stdout,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    missing_docs,
    clippy::missing_docs_in_private_items,
    reason = "integration test"
)]

use gravel_core::experts::ExpertId;
use gravel_core::experts::card::{CardSetup, CardTier, RouteReport};
use gravel_core::experts::policy::Policy;
use gravel_core::experts::predict::RouterAhead;
use gravel_core::experts::service::{FailureStatus, MissService, decode_pool};
use gravel_core::experts::store::{HostStore, LoadRequest, StoreError};
use gravel_cpu::{PartialExecutor, PoolConfig, Topology, WorkerPool};
use gravel_kernels::expert::{WeightShape, tile_weights};
use gravel_kernels::moe::ahead::AheadRecords;
use gravel_kernels::moe::mailbox::Mailbox;
use gravel_kernels::moe::{
    MATRIX_BYTES, MoeKernels, MoeLayer, MoeScratch, MoeTier, MoeWeights, MoeWindow, NOT_RESIDENT,
    SLOT_SCALARS,
};
use gravel_model::pack::{Pack, Projection, SectionKind};
use gravel_model::reference::{Matrix, Nvfp4Weights, Precision, Shape, Weights};
use gravel_sys::cuda::{Context, Device, DevicePtr, HostView, device_count, init};
use gravel_sys::pinned::{PinError, PinPool};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const TEST_LAYERS: usize = 2;
const GIB: u64 = 1 << 30;

fn models() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

/// The pack: `GRAVEL_TEST_PACK`, a file in `models/`, or the one made from the `RadixArk` checkpoint.
fn pack() -> Pack {
    let name =
        std::env::var("GRAVEL_TEST_PACK").unwrap_or_else(|_| "qwen4-35b-a3b.gravel".to_owned());
    Pack::open(&models().join(name)).unwrap()
}

fn contexts() -> Vec<Context> {
    init().unwrap();
    (0..device_count().unwrap())
        .map(|ordinal| Context::new(&Device::get(ordinal).unwrap()).unwrap())
        .collect()
}

fn store(context: &Context) -> Arc<HostStore> {
    let pool = PinPool::new(HostStore::bytes(TEST_LAYERS).next_multiple_of(2 << 20));
    Arc::new(
        HostStore::load(&LoadRequest {
            pack: &pack(),
            context,
            pool: &pool,
            layers: TEST_LAYERS,
            keep_free: 2 * GIB,
            threads: 4,
        })
        .unwrap(),
    )
}

fn next(state: &mut u64) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 16) as usize
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn slots_hold_the_packs_experts_in_the_layout_of_the_gpu_kernels() {
    let pack = pack();
    let store = store(&contexts()[0]);
    for (layer, expert) in [(0, 0), (0, 255), (1, 17)] {
        let id = ExpertId::new((layer, expert)).unwrap();
        let location = pack.expert((layer, expert)).unwrap();
        let range = store.slot(id).unwrap();
        for (index, projection) in Projection::ALL.into_iter().enumerate() {
            let mut codes = vec![0; location.codes(projection).length as usize];
            pack.read((location.codes(projection).offset, &mut codes))
                .unwrap();
            let mut scales = vec![0; location.scales(projection).length as usize];
            pack.read((location.scales(projection).offset, &mut scales))
                .unwrap();
            let shape = match projection {
                Projection::Down => WeightShape::DOWN,
                Projection::Gate | Projection::Up => WeightShape::GATE_UP,
            };
            let expected = tile_weights((&codes, &scales, shape));
            assert!(range.bytes()[index * MATRIX_BYTES..][..MATRIX_BYTES] == expected[..]);
        }

        let mut scalars = [0; 24];
        pack.read((location.scalars().offset, &mut scalars))
            .unwrap();
        assert_eq!(range.bytes()[SLOT_SCALARS..], scalars);
    }

    assert!(store.expert(ExpertId::new((2, 0)).unwrap()).is_none());
    println!("load of {TEST_LAYERS} layers: {:?}", store.report());
}

#[test]
#[ignore = "needs a GPU and the pack"]
fn refuses_a_load_that_does_not_fit_and_leaves_nothing_pinned() {
    let contexts = contexts();
    let pack = pack();
    let pool = PinPool::new(1 << 20);
    let request = |keep_free| LoadRequest {
        pack: &pack,
        context: &contexts[0],
        pool: &pool,
        layers: 1,
        keep_free,
        threads: 1,
    };
    let refused = HostStore::load(&request(1 << 50)).unwrap_err();
    println!("{refused}");
    assert!(matches!(refused, StoreError::NotEnoughRam { .. }));
    let refused = HostStore::load(&request(0)).unwrap_err();
    println!("{refused}");
    assert!(matches!(
        refused,
        StoreError::Pin(PinError::OverBudget { .. })
    ));
    assert_eq!(pool.report().pinned, 0);
}

/// Every slot that the device's table names must hold that expert, byte for byte, at every window,
/// while copies into other slots are in flight.
#[test]
#[ignore = "needs a GPU and the pack"]
fn swaps_keep_every_resident_slot_correct_on_every_card() {
    let contexts = contexts();
    let store = store(&contexts[0]);
    for context in &contexts {
        let mut card = CardTier::new(&CardSetup {
            context,
            store: &store,
            slots: 100,
            ring: 0,
            copies_per_window: 8,
            policy: Policy::Decayed { half_life: 64.0 },
            order: &ExpertId::interleaved(),
        })
        .unwrap();
        assert_eq!(card.counters().resident, 84);
        let windows = context.stream().unwrap();
        let mut state = 0x1234_5678_9abc_def1u64;
        for window in 0..120 {
            card.begin_window(&windows).unwrap();
            windows.sync().unwrap();
            let named = check_device_slots((&card, &store, &mut state));
            assert_eq!(named as u64, card.counters().resident);
            // The text moves on every 40 windows, so residents must be replaced.
            let shift = window / 40 * 60;
            let routes: Vec<u16> = (0..40 * 2 * 8)
                .map(|_| ((next(&mut state) % 60 + shift) % 256) as u16)
                .collect();
            card.end_window((&routes, 2)).unwrap();
        }

        let counters = card.counters();
        println!("{}: {counters:?}", context.device().name().unwrap());
        assert!(counters.copies_landed > 200);
        assert_eq!(counters.evaluations, 120 * 2 * 320);
        assert!(card.end_window((&[0; 8], 2)).is_err());
    }
}

/// With prediction, the swap thread writes entries into the device's table while windows run. Every entry that the
/// table names at any moment must hold its expert byte for byte: a predicted expert may only appear once it landed.
#[test]
#[ignore = "needs a GPU and the pack"]
fn predicted_copies_enter_the_table_only_once_they_landed() {
    let contexts = contexts();
    let store = store(&contexts[0]);
    for context in &contexts {
        let mut card = CardTier::new(&CardSetup {
            context,
            store: &store,
            slots: 100,
            ring: 0,
            copies_per_window: 8,
            policy: Policy::Decayed { half_life: 64.0 },
            order: &ExpertId::interleaved(),
        })
        .unwrap();
        card.predict(Some((0.3, TEST_LAYERS))).unwrap();
        let windows = context.stream().unwrap();
        let mut state = 0x0bad_cafe_1234_5678u64;
        let mut early = 0;
        let mut checked = 0;
        for window in 0..200 {
            card.begin_window(&windows).unwrap();
            windows.sync().unwrap();
            // Two rows, each with one of 12 tokens. A token takes the same 6 experts of each layer, and 2 at random.
            let shift = window / 50 * 40;
            let tokens: Vec<u32> = (0..2).map(|_| (next(&mut state) % 12) as u32).collect();
            card.begin_tokens((&tokens, window as u32 + 1)).unwrap();
            // The window runs for a while: the table is read again and again while copies land.
            for _ in 0..4 {
                std::thread::sleep(Duration::from_micros(300));
                let (named, unpublished) = check_every_named_slot((&card, &store));
                checked += named;
                early += unpublished;
            }

            let mut routes = vec![0u16; 40 * 2 * 8];
            for layer in 0..40 {
                for (row, token) in tokens.iter().enumerate() {
                    let mut picks: Vec<u16> = (0..6)
                        .map(|at| ((*token as usize * 7 + at * 13 + shift) % 256) as u16)
                        .collect();
                    while picks.len() < 8 {
                        let pick = (next(&mut state) % 256) as u16;
                        if !picks.contains(&pick) {
                            picks.push(pick);
                        }
                    }

                    picks.sort_unstable();
                    routes[(layer * 2 + row) * 8..][..8].copy_from_slice(&picks);
                }
            }

            card.end_window((&routes, 2)).unwrap();
        }

        let counters = card.counters();
        println!(
            "{}: {counters:?}, {checked} named entries checked, {early} seen before their table was published",
            context.device().name().unwrap()
        );
        assert!(counters.copies_predicted > 50, "too few predicted copies");
        assert!(counters.copies_predicted_used > 0);
        assert!(early > 0, "no predicted entry was seen in a running window");
    }
}

/// The experts that a token takes in a layer, two of eight at random, sorted.
fn picks((token, shift, state): (u32, usize, &mut u64)) -> Vec<u16> {
    let mut picks: Vec<u16> = (0..6)
        .map(|at| ((token as usize * 7 + at * 13 + shift) % 256) as u16)
        .collect();
    while picks.len() < 8 {
        let pick = (next(state) % 256) as u16;
        if !picks.contains(&pick) {
            picks.push(pick);
        }
    }

    picks.sort_unstable();
    picks
}

/// Writes a record of the router ahead as the kernel does: the experts, their count, then the window number with release
/// order.
fn write_record((records, layer, window, listed): (&HostView, usize, u32, &[u8])) {
    let at = AheadRecords::offset(layer);
    records.write((at + 16, listed)).unwrap();
    records
        .atomic_u32(at + 4)
        .store(listed.len() as u32, Ordering::Relaxed);
    records.atomic_u32(at).store(window, Ordering::Release);
}

/// The same with the router ahead: this test plays the window's kernels and writes the records while the window runs. A
/// window of three layers has records for layers 0 and 1, and the store holds layers 0 and 1, so the record of layer 0 is
/// the one that copies.
#[test]
#[ignore = "needs a GPU and the pack"]
fn router_ahead_copies_enter_the_table_only_once_they_landed() {
    let contexts = contexts();
    let store = store(&contexts[0]);
    for context in &contexts {
        let mut card = CardTier::new(&CardSetup {
            context,
            store: &store,
            slots: 100,
            ring: 0,
            copies_per_window: 8,
            policy: Policy::Decayed { half_life: 64.0 },
            order: &ExpertId::interleaved(),
        })
        .unwrap();
        let ahead = RouterAhead {
            best: 16,
            margin: Duration::ZERO,
            // Also the most predicted copies held at once: with 0 nothing would be copied.
            spares: 8,
            cold_prefetch: false,
        };
        card.predict_ahead(Some((ahead, 3))).unwrap();
        let windows = context.stream().unwrap();
        let mut state = 0x0bad_cafe_1234_5678u64;
        let mut early = 0;
        let mut checked = 0;
        for window in 0..200u32 {
            card.begin_window(&windows).unwrap();
            windows.sync().unwrap();
            let shift = window as usize / 50 * 40;
            let tokens: Vec<u32> = (0..2).map(|_| (next(&mut state) % 12) as u32).collect();
            let number = window + 1;
            card.begin_tokens((&tokens, number)).unwrap();
            let routes: Vec<Vec<u16>> = (0..40)
                .flat_map(|_| {
                    tokens
                        .iter()
                        .map(|token| picks((*token, shift, &mut state)))
                        .collect::<Vec<_>>()
                })
                .collect();
            // The router ahead lists the 8 of each row in layer 1 and 4 more that the window does not take.
            let mut listed: Vec<u8> = routes[2..4]
                .iter()
                .flatten()
                .map(|expert| *expert as u8)
                .collect();
            listed.extend((0..4).map(|_| (next(&mut state) % 256) as u8));
            listed.sort_unstable();
            listed.dedup();
            write_record((card.ahead_records(), 0, number, &listed));
            // Long enough for two copies on the 5060 Ti: one swap ahead of it at most, and its own.
            std::thread::sleep(Duration::from_micros(1000));
            write_record((card.ahead_records(), 1, number, &[1, 2, 3]));
            for _ in 0..4 {
                std::thread::sleep(Duration::from_micros(300));
                let (named, unpublished) = check_every_named_slot((&card, &store));
                checked += named;
                early += unpublished;
            }

            let routes: Vec<u16> = routes.into_iter().flatten().collect();
            card.end_window((&routes, 2)).unwrap();
        }

        let counters = card.counters();
        println!(
            "{}: {counters:?}, {checked} named entries checked, {early} seen before their table was published",
            context.device().name().unwrap()
        );
        assert_eq!(counters.ahead_records, 400, "a record was missed");
        // Only experts hotter than the coldest resident are copied ahead, which leaves out the random four and every expert
        // never used before: 45 copies on the 5060 Ti, where 621 were made without that rule. What matters is `early` below.
        assert!(counters.copies_predicted > 30, "too few predicted copies");
        assert!(counters.copies_predicted_used > 0);
        assert!(early > 0, "no predicted entry was seen in a running window");
    }
}

/// Reads the table as the device has it and compares every slot it names with the store. Returns how many entries it
/// names, and how many of them the table published at the last boundary does not.
fn check_every_named_slot((card, store): (&CardTier, &HostStore)) -> (usize, usize) {
    let table = card.read_table().unwrap();
    let mut unpublished = 0;
    let named: Vec<ExpertId> = ExpertId::all()
        .filter(|id| table[id.index()] != NOT_RESIDENT)
        .collect();
    for id in &named {
        let slot = table[id.index()] as usize;
        let expected = store.slot(*id).unwrap();
        let mut bytes = vec![0u8; expected.bytes().len()];
        card.read_slot((slot, &mut bytes)).unwrap();
        assert!(
            bytes == expected.bytes(),
            "slot {slot} does not hold {id:?}"
        );
        if card.published()[id.index()] == NOT_RESIDENT {
            unpublished += 1;
        }
    }

    (named.len(), unpublished)
}

#[test]
#[ignore = "needs a GPU"]
fn the_route_report_skips_the_spacing_between_layers() {
    let context = &contexts()[0];
    let mut report = RouteReport::new(8);
    assert_eq!((report.stride(), report.bytes()), (128, 5120));
    let memory = context.alloc_mapped_host(report.bytes()).unwrap();
    let written: Vec<u16> = (0..40 * 64).collect();
    memory.view().write((0, &written)).unwrap();
    let routes = report.read((memory.view(), 3)).unwrap();
    assert_eq!(routes.len(), 40 * 3 * 8);
    assert_eq!(routes[..24], written[..24]);
    assert_eq!(routes[39 * 24..], written[39 * 64..][..24]);
    assert!(report.read((memory.view(), 9)).is_err());
}

/// Reads the table as the device has it and compares a sample of the slots it names with the store.
fn check_device_slots((card, store, state): (&CardTier, &HostStore, &mut u64)) -> usize {
    let table = card.read_table().unwrap();
    assert_eq!(table, card.published());
    let named: Vec<ExpertId> = ExpertId::all()
        .filter(|id| table[id.index()] != NOT_RESIDENT)
        .collect();
    for _ in 0..6 {
        let id = named[next(state) % named.len()];
        let slot = table[id.index()] as usize;
        let expected = store.slot(id).unwrap();
        let mut bytes = vec![0u8; expected.bytes().len()];
        card.read_slot((slot, &mut bytes)).unwrap();
        assert!(
            bytes == expected.bytes(),
            "slot {slot} does not hold {id:?}"
        );
    }

    named.len()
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
    let names = [
        "gate",
        "shared_expert.gate_proj",
        "shared_expert.up_proj",
        "shared_expert.down_proj",
        "shared_expert_gate",
    ];
    let [router, gate, up, down, switch] = names.map(tensor);
    let weights = MoeWeights {
        router: &router,
        shared_gate: &gate,
        shared_up: &up,
        shared_down: &down,
        shared_switch: &switch,
    };
    MoeLayer::upload((context, layer, &weights)).unwrap()
}

/// BF16 inputs of layer 1 for 8 rows: real activations if the parity test of `gravel-kernels` has made
/// them in this target directory, otherwise synthetic ones.
fn layer_inputs() -> Vec<u16> {
    let cache = Path::new(env!("CARGO_TARGET_TMPDIR")).join("moe_inputs.bin");
    if let Ok(bytes) = std::fs::read(cache) {
        println!("inputs: real activations");
        return bytes[17 * 4096..][..8 * 4096]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_le_bytes(*pair))
            .collect();
    }

    println!("inputs: synthetic");
    let mut state = 0x7777_5555_3333_1111u64;
    (0..8 * 2048)
        .map(|_| ((next(&mut state) as f32 % 4096.0 / 4096.0 - 0.5).to_bits() >> 16) as u16)
        .collect()
}

/// The whole expert path on real kernels: a card that starts without any expert of the layer asks the
/// host for all of them, swaps them in while windows run, and must give the same output at every point.
#[test]
#[ignore = "needs a GPU and the pack"]
fn a_card_gives_the_same_output_while_its_misses_turn_into_residents() {
    const LAYER: usize = 1;
    const ROWS: usize = 8;
    let contexts = contexts();
    let pack = pack();
    let store = store(&contexts[0]);
    let pool = WorkerPool::new(&decode_pool(&Topology::detect().unwrap().engine())).unwrap();
    let executor = PartialExecutor::detect((pool, ROWS)).unwrap();
    let mut service = MissService::new((Arc::clone(&store), executor, ROWS));
    let inputs = layer_inputs();
    let of_layer = |wanted: usize| -> Vec<ExpertId> {
        (0..256)
            .map(|expert| ExpertId::new((wanted, expert)).unwrap())
            .collect()
    };
    for context in &contexts {
        let name = context.device().name().unwrap();
        let kernels = MoeKernels::load(context).unwrap();
        let scratch = MoeScratch::new(context, ROWS).unwrap();
        let dense = dense_layer((&pack, context, LAYER as u32));
        let stream = context.stream().unwrap();
        let window_buffer = context.alloc(4).unwrap();
        let (x, y) = (
            context.alloc(ROWS * 4096).unwrap(),
            context.alloc(ROWS * 4096).unwrap(),
        );
        x.write((0, inputs.as_slice())).unwrap();
        let mut report = RouteReport::new(ROWS);
        let routes = context.alloc_mapped_host(report.bytes()).unwrap();
        routes
            .view()
            .write((0, vec![0u8; report.bytes()].as_slice()))
            .unwrap();
        let layout = service.layout();
        let mailboxes = context.alloc_mapped_host(40 * layout.stride()).unwrap();
        mailboxes
            .view()
            .write((0, vec![0u8; mailboxes.view().len()].as_slice()))
            .unwrap();
        let mut expected: Option<Vec<u16>> = None;
        let mut window = 0;
        // First with the whole layer resident, then starting from none of it.
        for (slots, start, windows) in [(256 + 16, of_layer(LAYER), 2), (150, of_layer(0), 24)] {
            let mut card = CardTier::new(&CardSetup {
                context,
                store: &store,
                slots,
                ring: 0,
                copies_per_window: 8,
                policy: Policy::Decayed { half_life: 64.0 },
                order: &start,
            })
            .unwrap();
            let tier = MoeTier {
                slots: card.slots(),
                residency: card.table(),
                window: &window_buffer,
                mailboxes: context.device_pointer(mailboxes.view()).unwrap(),
                layout,
                timeout_ns: 2_000_000_000,
            };
            let report_base = context.device_pointer(routes.view()).unwrap();
            let params = MoeKernels::params((
                &dense,
                &scratch,
                &tier,
                &MoeWindow {
                    x: x.ptr(),
                    y: y.ptr(),
                    report: report_base.offset(LAYER * report.stride()),
                    partial: DevicePtr::NULL,
                    rows: ROWS as u32,
                },
            ))
            .unwrap();
            let before = service.counters();
            let mut missed = Vec::new();
            let mut differing = Vec::new();
            for _ in 0..windows {
                window += 1;
                card.begin_window(&stream).unwrap();
                service.warm_up();
                stream.write((&window_buffer, 0, &[window])).unwrap();
                kernels.forward((&stream, &params)).unwrap();
                let served = service
                    .serve((mailboxes.view(), window, &mut || stream.is_idle()))
                    .unwrap();
                assert_eq!(served.failure, None);
                let mailbox = Mailbox::new((mailboxes.view(), layout, LAYER));
                assert_eq!(mailbox.fault(window), None);
                missed.push(service.counters().experts);
                let mut output = vec![0u16; ROWS * 2048];
                y.read((0, output.as_mut_slice())).unwrap();
                let expected = expected.get_or_insert_with(|| output.clone());
                let distance = bf16_distance((&output, expected));
                differing.push(distance.0);
                assert!(
                    distance.1 < 1.0 / 256.0,
                    "{name} window {window}: {distance:?}"
                );
                if served.requests == 0 {
                    assert!(
                        output == *expected,
                        "{name}: a resident window changed bits"
                    );
                }

                card.end_window((report.read((routes.view(), ROWS)).unwrap(), ROWS))
                    .unwrap();
                // Time for the copies to land, as the other 39 layers would give.
                std::thread::sleep(Duration::from_millis(4));
            }

            let per_window: Vec<u64> = missed
                .iter()
                .scan(before.experts, |last, total| {
                    Some(total - std::mem::replace(last, *total))
                })
                .collect();
            println!("{name}, {slots} slots: host experts per window {per_window:?}");
            println!("  of 16384 output values, different from all resident: {differing:?}");
            if start[0].layer() == LAYER {
                assert_eq!(per_window, [0, 0]);
            } else {
                assert!(per_window[0] > 8, "nothing was missed at the start");
                assert_eq!(per_window.last(), Some(&0), "the misses never went away");
            }
        }
    }
}

/// How many BF16 values differ, and the largest difference as a share of the row's largest value.
fn bf16_distance((left, right): (&[u16], &[u16])) -> (usize, f32) {
    let value = |bits: &u16| f32::from_bits(u32::from(*bits) << 16);
    let differing = left.iter().zip(right).filter(|(a, b)| a != b).count();
    let worst = left
        .chunks(2048)
        .zip(right.chunks(2048))
        .map(|(left, right)| {
            let peak = right
                .iter()
                .fold(0.0f32, |peak, bits| peak.max(value(bits).abs()));
            left.iter().zip(right).fold(0.0f32, |worst, (a, b)| {
                worst.max((value(a) - value(b)).abs() / peak)
            })
        })
        .fold(0.0f32, f32::max);
    (differing, worst)
}

/// What an expert's output may be.
struct Expected {
    /// With sums in `f64` and the hidden values rounded to BF16 as the decode contract's block does.
    output: Vec<f64>,
    /// How far an FP32 kernel may be from it.
    allowed: Vec<f64>,
    /// Hidden values that an FP32 sum may round to either of two BF16 values.
    ambiguous: usize,
}

/// `down·(silu(gate·x) * (up·x))` from the reference's decoded weights. An FP32 sum may be off by
/// `(steps + 24) * 2^-24` of the sum of its magnitudes, as in the parity test of `gravel-kernels`. Next to a
/// rounding midpoint that moves a hidden value by a whole BF16 step, so each output is allowed the sum of
/// what those steps do to it.
fn expected_expert((weights, id, x): (&Nvfp4Weights, ExpertId, &[f32])) -> Expected {
    let expert = weights.expert((id.layer(), id.expert())).unwrap();
    let multiply = |(matrix, x, steps): (&Matrix, &[f64], f64)| -> Vec<(f64, f64)> {
        matrix
            .rows_iter()
            .map(|row| {
                let products = row.iter().zip(x).map(|(w, x)| f64::from(*w) * x);
                let (sum, mass) = products.fold((0.0, 0.0), |(s, m), p| (s + p, m + p.abs()));
                (sum, (steps + 24.0) * 2f64.powi(-24) * mass)
            })
            .collect()
    };
    let round = |value: f64| f64::from(Precision::Bf16.round_exact(value));
    let hidden_of = |gate: f64, up: f64| {
        let gate = round(gate);
        round(round(gate / (1.0 + (-gate).exp())) * round(up))
    };
    let x: Vec<f64> = x.iter().map(|value| f64::from(*value)).collect();
    let gate = multiply((&expert.gate, &x, 128.0));
    let up = multiply((&expert.up, &x, 128.0));
    let mut ambiguous = 0;
    let (hidden, moves): (Vec<f64>, Vec<f64>) = gate
        .iter()
        .zip(&up)
        .map(|((gate, gate_error), (up, up_error))| {
            let hidden = hidden_of(*gate, *up);
            let mut largest = 0.0f64;
            for gate in [gate - gate_error, gate + gate_error] {
                for up in [up - up_error, up + up_error] {
                    largest = largest.max((hidden_of(gate, up) - hidden).abs());
                }
            }

            ambiguous += usize::from(largest > 0.0);
            (hidden, largest)
        })
        .unzip();
    let sums = multiply((&expert.down, &hidden, 32.0));
    let allowed = expert
        .down
        .rows_iter()
        .zip(&sums)
        .map(|(row, (_, error))| {
            let from_hidden: f64 = row
                .iter()
                .zip(&moves)
                .map(|(w, m)| f64::from(w.abs()) * m)
                .sum();
            error + from_hidden
        })
        .collect();
    Expected {
        output: sums.into_iter().map(|(sum, _)| sum).collect(),
        allowed,
        ambiguous,
    }
}

/// Distance in BF16 steps between an `f32` rounded to BF16 and an exact value rounded to BF16.
fn bf16_ulps((value, exact): (f32, f64)) -> i32 {
    let round = |value: f32| {
        let bits = value.to_bits();
        let rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
        let magnitude = (rounded & 0x7fff).cast_signed();
        if rounded & 0x8000 == 0 {
            magnitude
        } else {
            -magnitude
        }
    };
    (round(value) - round(exact as f32)).abs()
}

/// The expert as the reference computes it, rounding to BF16 after every operation.
fn bf16_expert((weights, id, x): (&Nvfp4Weights, ExpertId, &[f32])) -> Vec<f32> {
    let expert = weights.expert((id.layer(), id.expert())).unwrap();
    let precision = Precision::Bf16;
    let gate = precision.linear((&expert.gate, x));
    let gate = precision.map((&gate, |value| value / (1.0 + (-value).exp())));
    let up = precision.linear((&expert.up, x));
    precision.linear((&expert.down, &precision.multiply((&gate, &up))))
}

/// How far some values are from exact ones, after rounding both to BF16.
#[derive(Debug, Default)]
struct Distance {
    values: usize,
    off_by_1: usize,
    off_by_more_than_1: usize,
    largest_steps: i32,
    /// The largest absolute error, as a share of the row's largest value.
    error_of_peak: f64,
    /// The largest value more than one step off, as a share of the row's largest value.
    largest_value_off_by_more_than_1: f64,
}

impl Distance {
    fn add(&mut self, (values, exact): (&[f32], &[f64])) {
        let peak = exact
            .iter()
            .fold(0.0f64, |peak, value| peak.max(value.abs()));
        for (value, exact) in values.iter().zip(exact) {
            let steps = bf16_ulps((*value, *exact));
            self.values += 1;
            self.largest_steps = self.largest_steps.max(steps);
            self.error_of_peak = self
                .error_of_peak
                .max((f64::from(*value) - exact).abs() / peak);
            match steps {
                0 => {}
                1 => self.off_by_1 += 1,
                _ => {
                    self.off_by_more_than_1 += 1;
                    self.largest_value_off_by_more_than_1 = self
                        .largest_value_off_by_more_than_1
                        .max(exact.abs() / peak);
                }
            }
        }
    }
}

/// Offsets within a mailbox for 8 rows, as documented in `gravel_kernels::moe::mailbox`.
type Post<'a> = (usize, u32, u32, &'a [(u16, u16, f32)], &'a [u16]);

struct FakeDevice<'a> {
    view: &'a HostView,
    layout: gravel_kernels::moe::mailbox::MailboxLayout,
}

impl FakeDevice<'_> {
    fn post(&self, (layer, window, rows, entries, x): Post<'_>) {
        let base = layer * self.layout.stride();
        let words: Vec<u32> = entries
            .iter()
            .flat_map(|(row, expert, weight)| {
                [u32::from(*row) | u32::from(*expert) << 16, weight.to_bits()]
            })
            .collect();
        self.view.write((base + 192, &words)).unwrap();
        self.view.write((base + self.layout.inputs(), x)).unwrap();
        self.view
            .write((base + 4, &[rows, entries.len() as u32, layer as u32]))
            .unwrap();
        self.view.atomic_u32(base).store(window, Ordering::Release);
    }

    fn wait(&self, (layer, window): (usize, u32)) -> u32 {
        let base = layer * self.layout.stride();
        while self.view.atomic_u32(base + 64).load(Ordering::Acquire) != window {
            std::hint::spin_loop();
        }

        self.view.atomic_u32(base + 68).load(Ordering::Relaxed)
    }

    fn partial(&self, (layer, row): (usize, usize)) -> Vec<f32> {
        let mut out = vec![0.0f32; 2048];
        let base = layer * self.layout.stride() + self.layout.partial();
        self.view.read((base + row * 8192, &mut out)).unwrap();
        out
    }
}

#[test]
#[ignore = "needs a GPU and the checkpoint"]
fn the_miss_service_returns_the_references_partial_sums() {
    let contexts = contexts();
    let store = store(&contexts[0]);
    let checkpoint = models().join("Qwen4-35B-A3B-NVFP4");
    let shape = Shape::from_dir(&checkpoint).unwrap();
    let weights = Nvfp4Weights::open((&checkpoint, &shape)).unwrap();
    let pool = WorkerPool::new(&PoolConfig {
        threads: 4,
        cpus: Vec::new(),
        pin_caller: false,
        spin: Duration::from_millis(5),
    })
    .unwrap();
    let executor = PartialExecutor::detect((pool, 8)).unwrap();
    let mut service = MissService::new((Arc::clone(&store), executor, 8));
    let layout = service.layout();
    let memory = contexts[0].alloc_mapped_host(40 * layout.stride()).unwrap();
    memory
        .view()
        .write((0, vec![0u8; memory.view().len()].as_slice()))
        .unwrap();
    let device = FakeDevice {
        view: memory.view(),
        layout,
    };
    let mut state = 0x0bad_cafe_0bad_cafe_u64;
    let mut floats = || {
        (0..4)
            .map(|_| next(&mut state) as f32 % 4096.0 / 4096.0 - 0.5)
            .sum::<f32>()
    };
    // Row 1 is named by no entry, and holds NaN.
    let x: Vec<u16> = (0..3 * 2048)
        .map(|index| match index / 2048 {
            1 => 0x7fc0,
            _ => (floats().to_bits() >> 16) as u16,
        })
        .collect();
    let decoded: Vec<f32> = x
        .iter()
        .map(|bits| f32::from_bits(u32::from(*bits) << 16))
        .collect();
    let entries = [
        (0, 3, 0.25f32),
        (2, 3, 0.5),
        (0, 200, 0.75),
        (2, 255, 0.125),
    ];
    let finished = AtomicBool::new(false);
    let served = std::thread::scope(|scope| {
        scope.spawn(|| {
            device.post((1, 7, 3, &entries, &x));
            assert_eq!(device.wait((1, 7)), 0);
            // A request that cannot be run must still get a reply, with its reason.
            device.post((2, 7, 3, &entries, &x));
            assert_eq!(device.wait((2, 7)), FailureStatus::MissingExpert as u32);
            device.post((3, 7, 9, &entries, &x));
            assert_eq!(device.wait((3, 7)), FailureStatus::BadRequest as u32);
            let swapped = [entries[1], entries[0]];
            device.post((4, 7, 3, &swapped, &x));
            assert_eq!(device.wait((4, 7)), FailureStatus::BadRequest as u32);
            finished.store(true, Ordering::Release);
        });
        service
            .serve((memory.view(), 7, &mut || {
                Ok(finished.load(Ordering::Acquire))
            }))
            .unwrap()
    });
    assert_eq!(served.requests, 4);
    assert_eq!(served.failure, Some((2, FailureStatus::MissingExpert)));
    let (mut ambiguous, mut share_used) = (0, 0.0f64);
    let mut host = Distance::default();
    let mut rounded_graph = Distance::default();
    for row in [0usize, 2] {
        let x = &decoded[row * 2048..][..2048];
        let mut exact = vec![0.0f64; 2048];
        let mut allowed = vec![0.0f64; 2048];
        let mut reference = vec![0.0f32; 2048];
        for (_, expert, weight) in entries.iter().filter(|entry| usize::from(entry.0) == row) {
            let id = ExpertId::new((1, usize::from(*expert))).unwrap();
            let expected = expected_expert((&weights, id, x));
            ambiguous += expected.ambiguous;
            for (column, (output, error)) in
                expected.output.iter().zip(&expected.allowed).enumerate()
            {
                exact[column] += f64::from(*weight) * output;
                allowed[column] += f64::from(*weight) * error;
            }

            let output = bf16_expert((&weights, id, x));
            let scaled = Precision::Bf16.map((&output, |value| value * weight));
            reference = Precision::Bf16.plus((&reference, &scaled));
        }

        let partial = device.partial((1, row));
        for (column, value) in partial.iter().enumerate() {
            let error = (f64::from(*value) - exact[column]).abs();
            assert!(
                error <= allowed[column],
                "row {row} column {column}: {error:e} over {:e}",
                allowed[column]
            );
            share_used = share_used.max(error / allowed[column]);
        }

        host.add((&partial, &exact));
        rounded_graph.add((&reference, &exact));
    }

    println!("host tier against the exact sum:  {host:?}");
    println!("BF16 reference against the exact: {rounded_graph:?}");
    println!(
        "{ambiguous} of 2048 hidden values ambiguous, largest share of the allowance {share_used:.3}"
    );
    assert!(host.off_by_more_than_1 * 4 < rounded_graph.off_by_more_than_1);
    println!("{:?}", service.counters());
    assert_eq!(service.counters().failures, 3);
    assert_eq!(service.counters().evaluations, 4);
}

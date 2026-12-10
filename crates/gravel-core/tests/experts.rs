//! The host side of the experts on real weights and real cards.
//!
//! `flock -s $SCRATCH/gpu.lock cargo test --release -p gravel-core --test experts -- --ignored`
//!
//! They load 2 of the 40 layers, 0.9 GiB. The device side of the mailbox is played by a host thread
//! here, through the same mapped memory.

#![allow(
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    missing_docs,
    clippy::missing_docs_in_private_items,
    reason = "integration test"
)]

use gravel_core::experts::ExpertId;
use gravel_core::experts::card::{CardSetup, CardTier, RouteReport};
use gravel_core::experts::policy::Policy;
use gravel_core::experts::service::{FailureStatus, MissService};
use gravel_core::experts::store::{HostStore, LoadRequest, StoreError};
use gravel_cpu::{PartialExecutor, PoolConfig, WorkerPool};
use gravel_kernels::expert::{WeightShape, tile_weights};
use gravel_kernels::moe::{MATRIX_BYTES, NOT_RESIDENT, SLOT_SCALARS};
use gravel_model::pack::{Pack, Projection};
use gravel_model::reference::{Matrix, Nvfp4Weights, Precision, Shape, Weights};
use gravel_sys::cuda::{Context, Device, HostView, device_count, init};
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

fn pack() -> Pack {
    Pack::open(&models().join("qwen4-35b-a3b.gravel")).unwrap()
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
    assert_eq!(table, card.residency().table());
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

/// `down·(silu(gate·x) * (up·x))` in `f64` from the reference's decoded weights.
fn exact_expert((weights, id, x): (&Nvfp4Weights, ExpertId, &[f32])) -> Vec<f64> {
    let expert = weights.expert((id.layer(), id.expert())).unwrap();
    let multiply = |matrix: &Matrix, x: &[f64]| -> Vec<f64> {
        matrix
            .rows_iter()
            .map(|row| {
                row.iter()
                    .zip(x)
                    .map(|(weight, x)| f64::from(*weight) * x)
                    .sum()
            })
            .collect()
    };
    let x: Vec<f64> = x.iter().map(|value| f64::from(*value)).collect();
    let (gate, up) = (multiply(&expert.gate, &x), multiply(&expert.up, &x));
    let hidden: Vec<f64> = gate
        .iter()
        .zip(&up)
        .map(|(gate, up)| gate / (1.0 + (-gate).exp()) * up)
        .collect();
    multiply(&expert.down, &hidden)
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
    let mut host = Distance::default();
    let mut rounded_graph = Distance::default();
    for row in [0usize, 2] {
        let x = &decoded[row * 2048..][..2048];
        let mut exact = vec![0.0f64; 2048];
        let mut reference = vec![0.0f32; 2048];
        for (_, expert, weight) in entries.iter().filter(|entry| usize::from(entry.0) == row) {
            let id = ExpertId::new((1, usize::from(*expert))).unwrap();
            for (total, value) in exact.iter_mut().zip(exact_expert((&weights, id, x))) {
                *total += f64::from(*weight) * value;
            }

            let output = bf16_expert((&weights, id, x));
            let scaled = Precision::Bf16.map((&output, |value| value * weight));
            reference = Precision::Bf16.plus((&reference, &scaled));
        }

        host.add((&device.partial((1, row)), &exact));
        rounded_graph.add((&reference, &exact));
    }

    println!("host tier against the exact sum:  {host:?}");
    println!("BF16 reference against the exact: {rounded_graph:?}");
    assert!(host.error_of_peak < 1e-4);
    assert!(host.largest_value_off_by_more_than_1 < 0.01);
    assert!(host.off_by_more_than_1 * 4 < rounded_graph.off_by_more_than_1);
    println!("{:?}", service.counters());
    assert_eq!(service.counters().failures, 3);
    assert_eq!(service.counters().evaluations, 4);
}

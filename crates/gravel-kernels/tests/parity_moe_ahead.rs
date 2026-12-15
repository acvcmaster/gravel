//! Parity of the router ahead (`moe_ahead`) with a CPU computation, on every card the process sees.
//!
//! `cargo test --release -p gravel-kernels --test parity_moe_ahead -- --ignored --test-threads 1 --nocapture`
//!
//! The CPU takes the exact logits of BF16 weights and inputs in FP64, ranks each row's experts, ties to the lower index,
//! and lists every expert that is among the best of some row, by its best rank and then by index. The card sums in FP32,
//! so an expert whose logit is within the FP32 error `64 * 2^-24 * sum |w * x|` of the border may fall either way: where a
//! row has such a near tie the list is only checked as a set with that freedom, elsewhere it has to be the CPU's exactly.
//! Several windows run on the same scratch, which checks that the count of finished blocks starts again at 0.

#![allow(clippy::unwrap_used, reason = "tests fail by panicking")]
#![allow(clippy::print_stdout, reason = "tests report what they compared")]

use gravel_kernels::fixture::{Rng, bf16_bits_to_f32, f32_to_bf16_bits};
use gravel_kernels::moe::ahead::{AheadKernels, AheadRecords, AheadScratch, AheadWindow};
use gravel_kernels::moe::{MoeLayer, MoeWeights};
use gravel_sys::cuda::{Context, Device, device_count};

/// Hidden size.
const HIDDEN: usize = 2048;
/// Routed experts in a layer.
const EXPERTS: usize = 256;

/// Random BF16 values of a normal distribution with this spread.
fn values((rng, count, spread): (&mut Rng, usize, f32)) -> Vec<u16> {
    (0..count)
        .map(|_| f32_to_bf16_bits(rng.normal() * spread))
        .collect()
}

/// Little-endian bytes of BF16 values.
fn bytes(values: &[u16]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// One row's exact logits and the bound of the card's error on each.
fn logits((router, input): (&[u16], &[u16])) -> Vec<(f64, f64)> {
    router
        .as_chunks::<HIDDEN>()
        .0
        .iter()
        .map(|weights| {
            let (sum, magnitude) = weights.iter().zip(input).fold(
                (0.0f64, 0.0f64),
                |(sum, magnitude), (weight, value)| {
                    let product =
                        f64::from(bf16_bits_to_f32(*weight)) * f64::from(bf16_bits_to_f32(*value));
                    (sum + product, magnitude + product.abs())
                },
            );
            (sum, 64.0 * f64::from(f32::EPSILON) / 2.0 * magnitude)
        })
        .collect()
}

/// What the CPU expects of a record: the list, best rank first; for each expert whether some row surely takes it and whether
/// some row may take it; and whether some row has a near tie among its best.
type Expected = (Vec<u8>, Vec<[bool; 2]>, bool);

/// What the CPU expects of a record.
fn expected((router, inputs, best): (&[u16], &[u16], usize)) -> Expected {
    let mut ranks = vec![usize::MAX; EXPERTS];
    // For each expert: whether some row surely takes it, and whether some row may take it.
    let mut bounds = vec![[false; 2]; EXPERTS];
    let mut is_near = false;
    for input in inputs.as_chunks::<HIDDEN>().0 {
        let row = logits((router, input));
        let mut order: Vec<usize> = (0..EXPERTS).collect();
        order.sort_by(|left, right| row[*right].0.total_cmp(&row[*left].0).then(left.cmp(right)));
        for (rank, expert) in order.iter().take(best).enumerate() {
            ranks[*expert] = ranks[*expert].min(rank);
        }

        let last_in = row[order[best - 1]].0;
        let first_out = row[order[best]].0;
        let tolerance = row.iter().map(|(_, bound)| *bound).fold(0.0, f64::max);
        // Neighbours among the listed ones may swap their ranks too.
        is_near |= order[..=best]
            .windows(2)
            .any(|pair| row[pair[0]].0 - row[pair[1]].0 <= 2.0 * tolerance);
        for (expert, (logit, bound)) in row.iter().enumerate() {
            bounds[expert][0] |= *logit - bound > first_out + tolerance;
            bounds[expert][1] |= *logit + bound >= last_in - tolerance;
        }
    }

    let mut listed: Vec<usize> = (0..EXPERTS).filter(|e| ranks[*e] < best).collect();
    listed.sort_by_key(|expert| (ranks[*expert], *expert));
    let listed = listed
        .into_iter()
        .map(|expert| u8::try_from(expert).unwrap())
        .collect();
    (listed, bounds, is_near)
}

/// Compares a record with what the CPU expects, and returns whether it was compared exactly.
fn compare((label, listed, (cpu, bounds, is_near)): (&str, &[u8], Expected)) -> bool {
    let mut sorted = listed.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(
        sorted.len(),
        listed.len(),
        "{label}: an expert is listed twice"
    );
    for (expert, [surely, maybe]) in bounds.iter().copied().enumerate() {
        let is_listed = sorted.contains(&u8::try_from(expert).unwrap());
        assert!(!surely || is_listed, "{label}: expert {expert} is missing");
        assert!(
            !is_listed || maybe,
            "{label}: expert {expert} should not be listed"
        );
    }

    if !is_near {
        assert_eq!(listed, cpu, "{label}: the order differs");
    }

    println!(
        "{label}: {} experts listed, {}",
        listed.len(),
        if is_near {
            "a near tie, checked as a set"
        } else {
            "the CPU's list exactly"
        }
    );
    !is_near
}

/// Runs windows of several sizes on one card and checks each record against the CPU.
fn check_card(context: &Context) {
    let name = context.device().name().unwrap();
    let kernels = AheadKernels::load(context).unwrap();
    for (function, size) in kernels.param_sizes() {
        assert_eq!(function.param_bytes(), size, "{}", function.name());
    }

    let mut rng = Rng::new(7);
    let router = values((&mut rng, EXPERTS * HIDDEN, 0.02));
    let zeros = vec![0u8; 512 * HIDDEN * 2];
    let layer = MoeLayer::upload((
        context,
        4,
        &MoeWeights {
            router: &bytes(&router),
            shared_gate: &zeros,
            shared_up: &zeros,
            shared_down: &zeros,
            shared_switch: &zeros[..HIDDEN * 2],
        },
    ))
    .unwrap();
    let most = 16;
    let scratch = AheadScratch::new((context, most)).unwrap();
    let input = context.alloc(most * HIDDEN * 2).unwrap();
    let window = context.alloc(4).unwrap();
    let memory = context.alloc_mapped_host(AheadRecords::bytes(2)).unwrap();
    let records = AheadRecords {
        view: memory.view(),
    };
    let stream = context.stream().unwrap();
    let mut exact = 0;
    let mut number = 0u32;
    for (rows, best) in [(1, 12), (1, 1), (3, 16), (8, 32), (16, 12), (5, 8), (1, 16)] {
        number += 1;
        let inputs = values((&mut rng, rows * HIDDEN, 1.0));
        input.write((0, inputs.as_slice())).unwrap();
        window.write((0, &[number])).unwrap();
        let record = usize::from(number.is_multiple_of(2));
        let params = AheadKernels::params((
            &layer,
            &scratch,
            &AheadWindow {
                x: input.ptr(),
                window: window.ptr(),
                record: context
                    .device_pointer(memory.view())
                    .unwrap()
                    .offset(AheadRecords::offset(record)),
                rows: u32::try_from(rows).unwrap(),
                best: u32::try_from(best).unwrap(),
                layer: 4,
            },
        ))
        .unwrap();
        kernels.launch((&stream, &params)).unwrap();
        stream.sync().unwrap();
        let mut listed = Vec::new();
        assert!(
            records.read((record, number, &mut listed)).unwrap(),
            "{name}: the record of window {number} is not marked done"
        );
        assert!(
            !records.read((1 - record, number, &mut Vec::new())).unwrap(),
            "{name}: the other record is marked done"
        );
        let label = format!("{name}, {rows} rows, best {best}");
        exact += usize::from(compare((
            &label,
            &listed,
            expected((&router, &inputs, best)),
        )));
    }

    assert!(
        exact >= 4,
        "{name}: only {exact} windows were free of near ties"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn the_router_ahead_lists_the_best_experts_of_every_row_on_every_card() {
    gravel_sys::cuda::init().unwrap();
    for ordinal in 0..device_count().unwrap() {
        let context = Context::new(&Device::get(ordinal).unwrap()).unwrap();
        check_card(&context);
    }
}

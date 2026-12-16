//! The kernel variant each card runs, checked on the card: the variant picked, its compiled features, and on a card
//! with the native `sm_120a` variant, the emulated primitives of the older variants against the native instructions.
//!
//! Run with `GRAVEL_KERNELS=sm_120` as well, and so the other kernel tests, to put the portable code (the `sm_80`
//! sources built for `sm_120`) on a card here. See `docs/spec/gpu-archs.md`.

#![allow(clippy::unwrap_used, reason = "tests fail by panicking")]
#![allow(clippy::print_stdout, reason = "tests report what they found")]

use gravel_kernels::arch::{self, Variant};
use gravel_sys::cuda::{Context, Device};

/// Opens card 0.
fn card() -> Context {
    Context::new(&Device::get(0).unwrap()).unwrap()
}

/// The card runs the variant the table says: `sm_120a` on compute capability 12.0 unless one is forced.
#[test]
#[ignore = "needs a GPU"]
fn the_card_runs_the_variant_of_its_compute_capability() {
    let context = card();
    let capability = context.compute_capability();
    let variant = Variant::for_context(&context).unwrap();
    println!(
        "{}: compute capability {}.{}, variant {variant}",
        context.device().name().unwrap(),
        capability.0,
        capability.1
    );
    assert!(variant.runs_on(capability));
    match std::env::var(arch::FORCE_VARIABLE) {
        Ok(name) if !name.is_empty() => assert_eq!(variant.name, name),
        _ if capability == (12, 0) => assert_eq!(variant.name, "sm_120a"),
        _ => {}
    }
}

/// The FP4 tensor core flag of the host table matches what the variant's sources were compiled with.
#[test]
#[ignore = "needs a GPU"]
fn the_compiled_features_match_the_table() {
    let context = card();
    let variant = Variant::for_context(&context).unwrap();
    let features = arch::compiled_features(&context).unwrap();
    assert_eq!(features & 1 == 1, variant.fp4_mma, "{variant}");
}

/// Every emulated primitive gives the bits of its instruction, over every input. Runs on the `sm_120a` variant only,
/// the one that has both forms.
#[test]
#[ignore = "needs a GPU with compute capability 12.0; run in release mode"]
fn the_emulated_primitives_give_the_native_bits() {
    let context = card();
    let variant = Variant::for_context(&context).unwrap();
    if variant.name != "sm_120a" {
        println!("skipped: the variant {variant} has no native forms to compare with");
        return;
    }

    let results = arch::emulation_check(&context).unwrap();
    for result in &results {
        println!(
            "{}: {} inputs, {} differ, first {:?}",
            result.check.name, result.check.inputs, result.differ, result.first
        );
    }

    assert!(results.iter().all(|result| result.differ == 0));
}

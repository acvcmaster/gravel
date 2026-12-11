//! The rotations of prompts with images against `gravel_model::reference`, and against the rotations of text. The vision tower
//! itself is compared with its reference in `gravel_core::vision`, which loads its weights.
//!
//! On the 5070 only, as the owner decided.

#![allow(clippy::unwrap_used, reason = "tests fail by panicking")]

mod qsa_support;

use gravel_kernels::dense::WeightFormat;
use gravel_kernels::fixture::f32_to_bf16_bits;
use gravel_kernels::qsa::{Limits, NO_PLACE};
use gravel_kernels::vision::VisionKernels;
use gravel_model::reference::{Precision, Rope};
use qsa_support::{Sequence, cards, read, upload, zero_weights};

/// Rows of a window.
const ROWS: usize = 40;
/// Values of one rotation.
const VALUES: usize = 64;

#[test]
#[ignore = "needs a GPU"]
fn parameter_sizes_match_the_compiled_kernels() {
    let cards = cards();
    let kernels = VisionKernels::load(&cards[0].context).unwrap();
    for (function, size) in kernels.param_sizes() {
        assert_eq!(function.param_bytes(), size, "{}", function.name());
    }
}

#[test]
#[ignore = "needs a GPU"]
fn rotations_take_the_three_positions_in_turn() {
    let cards = cards();
    let card = &cards[0];
    let layer = upload((card, WeightFormat::Bf16, &zero_weights()));
    let limits = Limits {
        rows: ROWS,
        context: 1024,
    };
    let sequence = Sequence::unfilled((card, &layer, limits));
    let window = sequence.window(ROWS);
    let places: Vec<[u32; 3]> = (0..u32::try_from(ROWS + 3).unwrap())
        .map(|row| [7 + row, 3000 + row * 17, row * row])
        .collect();
    let buffer = card.context.alloc(places.len() * 12).unwrap();
    buffer.write((0, places.as_flattened())).unwrap();
    card.kernels
        .rotations_at((&card.stream, &window, buffer.ptr()))
        .unwrap();
    card.stream.sync().unwrap();
    let got = read::<u16>((&sequence.workspace.rotations, 0, places.len() * VALUES));
    let rope = Rope::new((1e7, VALUES, Precision::Bf16));
    for (place, got) in places.iter().zip(got.chunks(VALUES)) {
        let want = rope.at_place(place.map(|part| part as usize));
        let want: Vec<u16> = [want.cosines, want.sines]
            .concat()
            .into_iter()
            .map(f32_to_bf16_bits)
            .collect();
        assert_eq!(got, want, "{place:?}");
    }
}

/// Text keeps its bits: the same positions give the same rotations through either kernel, also at the start of a sequence.
#[test]
#[ignore = "needs a GPU"]
fn equal_positions_give_the_bits_of_a_text_window() {
    let cards = cards();
    let card = &cards[0];
    let layer = upload((card, WeightFormat::Bf16, &zero_weights()));
    let limits = Limits {
        rows: ROWS,
        context: 262_144,
    };
    let mut sequence = Sequence::unfilled((card, &layer, limits));
    for position in [0usize, 1, 2, 3, 4095, 262_000] {
        sequence.count = position;
        let count = u32::try_from(position).unwrap();
        sequence.position.write((0, &[count])).unwrap();
        let window = sequence.window(ROWS);
        let places: Vec<[u32; 3]> = (count..count + 3 + u32::try_from(ROWS).unwrap())
            .map(|shifted| [shifted.checked_sub(3).unwrap_or(NO_PLACE); 3])
            .collect();
        let buffer = card.context.alloc(places.len() * 12).unwrap();
        buffer.write((0, places.as_flattened())).unwrap();
        let values = (ROWS + 3) * VALUES;
        let blank = vec![0x1234u16; values];
        let rotations = |run: &dyn Fn()| {
            sequence.workspace.rotations.write((0, &blank)).unwrap();
            run();
            card.stream.sync().unwrap();
            read::<u16>((&sequence.workspace.rotations, 0, values))
        };
        let text = rotations(&|| card.kernels.rotations((&card.stream, &window)).unwrap());
        let given = rotations(&|| {
            card.kernels
                .rotations_at((&card.stream, &window, buffer.ptr()))
                .unwrap();
        });
        assert_eq!(text, given, "at {position}");
        assert_ne!(text, blank);
    }
}

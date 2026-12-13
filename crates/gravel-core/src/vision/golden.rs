//! The goldens of `tests/golden/vision`, for the tests of this module.

use gravel_model::safetensors::SafetensorsIndex;
use std::path::{Path, PathBuf};

/// The directory.
fn directory() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/vision")
}

/// A test image.
pub(super) fn file(name: &str) -> Vec<u8> {
    std::fs::read(directory().join(name)).unwrap()
}

/// The bytes of a golden tensor.
pub(super) fn bytes(name: &str) -> Vec<u8> {
    let index = SafetensorsIndex::open(&directory().join("expected")).unwrap();
    let mut data = vec![0; index.tensor(name).unwrap().byte_len];
    index.read((name, &mut data)).unwrap();
    data
}

/// An `I64` tensor.
pub(super) fn integers(name: &str) -> Vec<i64> {
    let words = bytes(name);
    words
        .as_chunks::<8>()
        .0
        .iter()
        .map(|word| i64::from_le_bytes(*word))
        .collect()
}

/// An FP32 tensor.
pub(super) fn floats(name: &str) -> Vec<f32> {
    let words = bytes(name);
    words
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

/// FNV-1a with 64 bits, as in `tools/golden/vision.py`.
pub(super) fn fnv(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The test pattern of `tools/golden/vision.py`, RGB, for a height and width.
pub(super) fn pattern((height, width): (usize, usize)) -> Vec<u8> {
    let level = |value: usize| u8::try_from(value & 0xff).unwrap();
    let mut pixels = Vec::with_capacity(height * width * 3);
    for y in 0..height {
        for x in 0..width {
            let red = x * 255 / (width - 1).max(1);
            let (across, down) = ((2 * x).abs_diff(width), (2 * y).abs_diff(height));
            let inside = across.pow(2) + down.pow(2) < (height.min(width) * 3 / 4).pow(2);
            pixels.extend([
                level(if inside { 255 - red } else { red }),
                level(y * 255 / (height - 1).max(1)),
                level((x / 7 + y / 5) % 2 * 200 + x * y % 56),
            ]);
        }
    }

    pixels
}

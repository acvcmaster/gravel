//! MLX on the Mac's GPU against plain arithmetic, on tensors of the Mac's pack (`mlx-affine4`): one dense projection
//! through `quantized_matmul` and one routed expert's gate through `gather_qmm`, each compared with a scalar product in
//! `f64` of the values that the pack's codes, scales and biases define.
//!
//! ```sh
//! GRAVEL_MLX_PREFIX=... GRAVEL_TEST_MAC_PACK=/path/to/qwen4-35b-a3b.mlx-affine4.gravel \
//!     cargo test --release -p gravel-core --features mlx --test mlx_smoke -- --ignored --nocapture
//! ```

#![cfg(all(target_os = "macos", feature = "mlx"))]
#![allow(clippy::unwrap_used, reason = "a test should panic on failure")]
#![allow(clippy::print_stdout, reason = "the test reports what it compared")]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "test data"
)]

use gravel_model::pack::{Pack, SectionKind};
use gravel_model::recipe::MlxExpert;
use gravel_sys::mlx::{Array, Dtype, Quantized, Stream};

/// Values per group.
const GROUP: usize = 64;

/// A named tensor's bytes.
fn tensor(pack: &Pack, name: &str) -> (Vec<u8>, Vec<usize>) {
    let location = pack
        .tensor((SectionKind::Dense, name))
        .unwrap_or_else(|| panic!("no {name}"));
    let mut bytes = vec![0u8; usize::try_from(location.range.length).unwrap()];
    pack.read((location.range.offset, &mut bytes)).unwrap();
    (bytes, location.shape.clone())
}

/// A BF16 value from two bytes.
fn bf16(bytes: &[u8]) -> f64 {
    f64::from(f32::from_bits(
        u32::from(u16::from_le_bytes([bytes[0], bytes[1]])) << 16,
    ))
}

/// `y = W x` in `f64` from MLX's affine 4-bit codes, scales and biases of `rows` rows of `cols` values.
fn reference(
    (codes, scales, biases): (&[u8], &[u8], &[u8]),
    (rows, cols, x): (usize, usize, &[f32]),
) -> Vec<f64> {
    (0..rows)
        .map(|row| {
            (0..cols)
                .map(|col| {
                    let index = row * cols + col;
                    let byte = codes[index / 2];
                    let code = if index % 2 == 0 { byte & 15 } else { byte >> 4 };
                    let group = row * (cols / GROUP) + col / GROUP;
                    let value =
                        f64::from(code) * bf16(&scales[2 * group..]) + bf16(&biases[2 * group..]);
                    value * f64::from(x[col])
                })
                .sum()
        })
        .collect()
}

/// Inputs in `[-1, 1)`.
fn inputs(count: usize) -> Vec<f32> {
    let mut state = 0x2545_f491_u32;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}

/// The largest difference relative to the largest magnitude of the reference.
fn relative_error((found, expected): (&[f32], &[f64])) -> f64 {
    let scale = expected
        .iter()
        .fold(0.0f64, |peak, value| peak.max(value.abs()));
    let worst = found
        .iter()
        .zip(expected)
        .fold(0.0f64, |worst, (found, expected)| {
            worst.max((f64::from(*found) - expected).abs())
        });
    worst / scale
}

#[test]
#[ignore = "needs a Mac with MLX and the mlx-affine4 pack"]
fn mlx_on_the_gpu_matches_scalar_products_on_pack_tensors() {
    let pack = Pack::open(std::path::Path::new(
        &std::env::var("GRAVEL_TEST_MAC_PACK").unwrap(),
    ))
    .unwrap();
    let gpu = Stream::gpu();

    // A dense projection: layer 0's GDN in_proj_qkv, [8192, 2048].
    let stem = "model.layers.0.linear_attn.in_proj_qkv";
    let (codes, codes_shape) = tensor(&pack, &format!("{stem}.weight"));
    let (scales, groups_shape) = tensor(&pack, &format!("{stem}.scales"));
    let (biases, _) = tensor(&pack, &format!("{stem}.biases"));
    let (rows, cols) = (codes_shape[0], codes_shape[1] * 8);
    let x = inputs(cols);
    let matrix = (
        Array::from_bytes((&codes, &codes_shape, Dtype::U32)).unwrap(),
        Array::from_bytes((&scales, &groups_shape, Dtype::Bf16)).unwrap(),
        Array::from_bytes((&biases, &groups_shape, Dtype::Bf16)).unwrap(),
    );
    let quantized = Quantized {
        codes: &matrix.0,
        scales: &matrix.1,
        biases: Some(&matrix.2),
        group: 64,
        bits: 4,
        mode: "affine",
    };
    let input = Array::from_f32((&x, &[1, cols])).unwrap();
    let found = quantized
        .matmul((&input, &gpu))
        .unwrap()
        .to_f32(&gpu)
        .unwrap();
    let expected = reference((&codes, &scales, &biases), (rows, cols, &x));
    let dense_error = relative_error((&found, &expected));
    println!(
        "{stem}: {rows} x {cols} on the GPU, largest error {dense_error:.2e} of the largest output"
    );
    assert!(dense_error < 1e-5, "{dense_error}");

    // A routed expert's gate: expert 77 of layer 5, from its blob, through gather_qmm over a stack of two experts.
    let mut blobs = vec![0u8; 2 * MlxExpert::BYTES];
    let (first, second) = blobs.split_at_mut(MlxExpert::BYTES);
    pack.read((pack.expert((5, 76)).unwrap().offset, first))
        .unwrap();
    pack.read((pack.expert((5, 77)).unwrap().offset, second))
        .unwrap();
    let [gate_codes, _, _, gate_scales, _, _, gate_biases, _, _] = MlxExpert::parts();
    let part = |(blob, (_, _, offset, bytes)): (&[u8], (&str, &str, usize, usize))| {
        blob[offset..offset + bytes].to_vec()
    };
    let stack = |which: (&str, &str, usize, usize)| -> Vec<u8> {
        [
            part((&blobs[..MlxExpert::BYTES], which)),
            part((&blobs[MlxExpert::BYTES..], which)),
        ]
        .concat()
    };
    let (rows, cols) = (512, 2048);
    let experts = (
        Array::from_bytes((&stack(gate_codes), &[2, rows, cols / 8], Dtype::U32)).unwrap(),
        Array::from_bytes((&stack(gate_scales), &[2, rows, cols / GROUP], Dtype::Bf16)).unwrap(),
        Array::from_bytes((&stack(gate_biases), &[2, rows, cols / GROUP], Dtype::Bf16)).unwrap(),
    );
    let gathered = Quantized {
        codes: &experts.0,
        scales: &experts.1,
        biases: Some(&experts.2),
        group: 64,
        bits: 4,
        mode: "affine",
    };
    let x = inputs(cols);
    let input = Array::from_f32((&x, &[1, 1, cols])).unwrap();
    let index = Array::from_u32((&[1], &[1])).unwrap();
    let found = gathered
        .gather_matmul((&input, &index, &gpu))
        .unwrap()
        .to_f32(&gpu)
        .unwrap();
    let second = &blobs[MlxExpert::BYTES..];
    let expected = reference(
        (
            &part((second, gate_codes)),
            &part((second, gate_scales)),
            &part((second, gate_biases)),
        ),
        (rows, cols, &x),
    );
    let expert_error = relative_error((&found, &expected));
    println!(
        "expert 77 of layer 5, gate {rows} x {cols} through gather_qmm: largest error {expert_error:.2e}"
    );
    assert!(expert_error < 1e-5, "{expert_error}");
}

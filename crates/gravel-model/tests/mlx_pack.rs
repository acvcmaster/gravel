//! Compares a pack of `mlx-affine4` with the checkpoint it was converted from: whole experts at both ends and in the
//! middle of the model, the first and last row of every n-gram head and the padding after them, and every named text
//! tensor, byte for byte.
//!
//! Needs the checkpoint and the pack (`docs/spec/macos.md`):
//!
//! ```sh
//! GRAVEL_TEST_MLX_CHECKPOINT=models/mlx-community-Qwen4-35B-A3B-4bit \
//! GRAVEL_TEST_MLX_PACK=models/qwen4-35b-a3b.mlx-affine4.gravel \
//!     cargo test --release -p gravel-model --test mlx_pack -- --ignored --nocapture
//! ```

#![allow(clippy::unwrap_used, reason = "a test should panic on failure")]
#![allow(clippy::print_stdout, reason = "the test reports what it compared")]

use std::path::PathBuf;

use gravel_model::geometry::{EXPERTS_PER_LAYER, LAYERS, NGRAM_HEAD_SIZES, NGRAM_ROWS};
use gravel_model::pack::{Pack, SectionKind};
use gravel_model::recipe::{MLX_NGRAM_ROW_BYTES, MlxExpert, Recipe};
use gravel_model::safetensors::SafetensorsIndex;

/// A path from the environment.
fn path(variable: &str) -> PathBuf {
    PathBuf::from(std::env::var(variable).unwrap_or_else(|_| panic!("set {variable}")))
}

#[test]
#[ignore = "needs the mlx-community checkpoint and its pack"]
fn the_pack_holds_the_checkpoint_s_bytes() {
    let index = SafetensorsIndex::open(&path("GRAVEL_TEST_MLX_CHECKPOINT")).unwrap();
    let pack = Pack::open(&path("GRAVEL_TEST_MLX_PACK")).unwrap();
    assert_eq!(pack.recipe(), Recipe::MlxAffine4);
    assert_eq!(pack.version(), 3);

    let mut blob = vec![0u8; MlxExpert::BYTES];
    let mut expected = vec![0u8; MlxExpert::GATE_UP_CODES];
    let experts = [
        (0, 0),
        (0, 255),
        (17, 101),
        (LAYERS - 1, EXPERTS_PER_LAYER - 1),
    ];
    for (layer, expert) in experts {
        pack.read((pack.expert((layer, expert)).unwrap().offset, &mut blob))
            .unwrap();
        for (suffix, projection, offset, bytes) in MlxExpert::parts() {
            let name = format!("model.layers.{layer}.mlp.switch_mlp.{projection}.{suffix}");
            index
                .read_range((&name, expert * bytes, &mut expected[..bytes]))
                .unwrap();
            assert!(
                blob[offset..offset + bytes] == expected[..bytes],
                "expert {expert} of layer {layer}: {projection}.{suffix} differs"
            );
        }
    }

    let table = pack.ngram();
    let mut first_row = 0u64;
    let mut row = [0u8; MLX_NGRAM_ROW_BYTES];
    let mut want = [0u8; MLX_NGRAM_ROW_BYTES];
    for (head, rows) in NGRAM_HEAD_SIZES.iter().enumerate() {
        let name = format!("model.layers.1.ple.ple_embedding.ngram_embedding.{head}");
        for local in [0, rows - 1] {
            let at = usize::try_from(local).unwrap();
            index
                .read_range((&format!("{name}.weight"), at * 64, &mut want[..64]))
                .unwrap();
            index
                .read_range((&format!("{name}.scales"), at * 4, &mut want[64..68]))
                .unwrap();
            index
                .read_range((&format!("{name}.biases"), at * 4, &mut want[68..]))
                .unwrap();
            pack.read((table.row_offset(first_row + local).unwrap(), &mut row))
                .unwrap();
            assert_eq!(row, want, "row {local} of head {head}");
        }

        first_row += rows;
    }

    for padding in first_row..NGRAM_ROWS as u64 {
        pack.read((table.row_offset(padding).unwrap(), &mut row))
            .unwrap();
        assert_eq!(row, [0; MLX_NGRAM_ROW_BYTES], "padding row {padding}");
    }

    assert!(table.row_offset(NGRAM_ROWS as u64).is_none());
    let mut compared = 0usize;
    for (name, location) in pack.tensors(SectionKind::Dense) {
        let length = usize::try_from(location.range.length).unwrap();
        let mut stored = vec![0u8; length];
        pack.read((location.range.offset, &mut stored)).unwrap();
        let mut source = vec![0u8; length];
        index.read((name, &mut source)).unwrap();
        assert!(stored == source, "{name} differs");
        compared += length;
    }

    println!(
        "4 experts, {} n-gram rows and {compared} bytes of {} text tensors are the checkpoint's",
        2 * NGRAM_HEAD_SIZES.len() + (NGRAM_ROWS - usize::try_from(first_row).unwrap()),
        pack.tensors(SectionKind::Dense).count()
    );
}

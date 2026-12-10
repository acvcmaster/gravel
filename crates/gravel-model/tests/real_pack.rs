//! Converts the real checkpoints and compares samples of the pack against them.
//!
//! Needs `models/Qwen4-35B-A3B-NVFP4`, `models/Qwen4-35B-A3B-Dflash2` and about 47 GB of free disk.
//! An existing `models/qwen4-35b-a3b.gravel` is checked as it is, not replaced. Run with:
//!
//! ```sh
//! cargo test --release -p gravel-model --test real_pack -- --ignored --nocapture --test-threads=1
//! ```

#![allow(clippy::unwrap_used, reason = "a test should panic on failure")]
#![allow(
    clippy::print_stdout,
    reason = "a long test reports its progress and timings"
)]

use std::path::{Path, PathBuf};
use std::time::Instant;

use gravel_model::convert::{CheckpointDirs, ConvertParams, Stage, convert, validate};
use gravel_model::geometry::{EXPERTS_PER_LAYER, LAYERS, NGRAM_ROWS, NGRAM_SHARD_ROWS};
use gravel_model::pack::{
    CHECKPOINT_TENSORS, DFLASH_TENSORS, MANIFEST_DIGEST, NGRAM_ROW_BYTES, Pack, Projection,
    SectionKind,
};
use gravel_model::safetensors::SafetensorsIndex;

/// The repository's `models` directory.
fn models() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

/// The NVFP4 checkpoint.
fn checkpoint() -> PathBuf {
    models().join("Qwen4-35B-A3B-NVFP4")
}

/// The `DFlash` 2 checkpoint.
fn dflash() -> PathBuf {
    models().join("Qwen4-35B-A3B-Dflash2")
}

/// Reads a range of the pack.
fn pack_bytes(pack: &Pack, (offset, length): (u64, u64)) -> Vec<u8> {
    let mut out = vec![0; usize::try_from(length).unwrap()];
    pack.read((offset, &mut out)).unwrap();
    out
}

/// Reads a whole checkpoint tensor.
fn source_bytes(index: &SafetensorsIndex, name: &str) -> Vec<u8> {
    let mut out = vec![0; index.tensor(name).unwrap().byte_len];
    index.read((name, &mut out)).unwrap();
    out
}

/// Compares every part of one expert to the checkpoint.
fn compare_expert((pack, index): (&Pack, &SafetensorsIndex), (layer, expert): (usize, usize)) {
    let location = pack.expert((layer, expert)).unwrap();
    let scalars = pack.expert_scalars(location).unwrap();
    let per_projection = [
        (Projection::Gate, scalars.gate),
        (Projection::Up, scalars.up),
        (Projection::Down, scalars.down),
    ];
    for (projection, values) in per_projection {
        let prefix = format!(
            "model.language_model.layers.{layer}.mlp.experts.{expert}.{}",
            projection.name()
        );
        let codes = location.codes(projection);
        assert_eq!(
            pack_bytes(pack, (codes.offset, codes.length)),
            source_bytes(index, &format!("{prefix}.weight")),
            "{prefix} codes"
        );
        let scales = location.scales(projection);
        assert_eq!(
            pack_bytes(pack, (scales.offset, scales.length)),
            source_bytes(index, &format!("{prefix}.weight_scale")),
            "{prefix} block scales"
        );
        assert_eq!(
            values.global_scale.to_le_bytes().to_vec(),
            source_bytes(index, &format!("{prefix}.weight_scale_2")),
            "{prefix} global scale"
        );
        assert_eq!(
            values.input_scale.to_le_bytes().to_vec(),
            source_bytes(index, &format!("{prefix}.input_scale")),
            "{prefix} input scale"
        );
    }
}

/// Compares sampled n-gram rows to their shards.
fn compare_ngram(pack: &Pack, index: &SafetensorsIndex) {
    let table = pack.ngram();
    assert_eq!(table.rows, NGRAM_ROWS as u64);
    for shard in [0, 1, 63, 64, 126, 127] {
        let name = format!(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"
        );
        for row in [0, 1, NGRAM_SHARD_ROWS / 2, NGRAM_SHARD_ROWS - 1] {
            let mut expected = [0u8; NGRAM_ROW_BYTES];
            index
                .read_range((&name, row * NGRAM_ROW_BYTES, &mut expected))
                .unwrap();
            let offset = table
                .row_offset((shard * NGRAM_SHARD_ROWS + row) as u64)
                .unwrap();
            let actual = pack_bytes(pack, (offset, NGRAM_ROW_BYTES as u64));
            assert_eq!(actual, expected, "shard {shard} row {row}");
        }
    }

    let scale = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
    assert_eq!(
        table.scale.to_le_bytes().to_vec(),
        source_bytes(index, scale)
    );
    assert!(table.row_offset(NGRAM_ROWS as u64).is_none());
}

/// Compares every named tensor of a section to its checkpoint, returning how many it compared.
fn compare_named((pack, index): (&Pack, &SafetensorsIndex), kind: SectionKind) -> usize {
    let mut compared = 0;
    for (name, location) in pack.tensors(kind) {
        let info = index.tensor(name).unwrap();
        assert_eq!(info.dtype, location.dtype, "{name}");
        assert_eq!(info.shape, location.shape, "{name}");
        assert_eq!(info.byte_len as u64, location.range.length, "{name}");
        assert_eq!(
            pack_bytes(pack, (location.range.offset, location.range.length)),
            source_bytes(index, name),
            "{name}"
        );
        compared += 1;
    }

    compared
}

#[test]
#[ignore = "needs the real checkpoints and about 47 GB of free disk"]
fn real_checkpoint_round_trips_through_the_pack() {
    let (qwen_dir, dflash_dir) = (checkpoint(), dflash());
    let dirs = CheckpointDirs {
        checkpoint: &qwen_dir,
        dflash: &dflash_dir,
    };
    let started = Instant::now();
    let record = validate(dirs).unwrap();
    println!("validated in {:?}: {record:?}", started.elapsed());
    assert_eq!(record.manifest_digest, MANIFEST_DIGEST);

    let output = models().join("qwen4-35b-a3b.gravel");
    if output.exists() {
        println!("checking the existing {}", output.display());
    } else {
        let mut last_stage = None;
        let report = convert(ConvertParams {
            dirs,
            output: &output,
            progress: &mut |progress| {
                if last_stage != Some(progress.stage) {
                    last_stage = Some(progress.stage);
                    println!(
                        "{:?}: {} of {} bytes, at {:?}",
                        progress.stage,
                        progress.bytes_done,
                        progress.bytes_total,
                        started.elapsed()
                    );
                }

                assert!(progress.stage != Stage::Validating || progress.bytes_done == 0);
            },
        })
        .unwrap();
        println!(
            "converted {} source bytes into {} pack bytes in {:?}",
            report.source_bytes, report.file_bytes, report.elapsed
        );
        for section in &report.sections {
            println!("{section:?}");
        }
    }

    let pack = Pack::open(&output).unwrap();
    let validated = pack.validated();
    assert_eq!(validated.checkpoint_tensors, CHECKPOINT_TENSORS);
    assert_eq!(validated.dflash_tensors, DFLASH_TENSORS);
    let qwen = SafetensorsIndex::open(&qwen_dir).unwrap();
    let draft = SafetensorsIndex::open(&dflash_dir).unwrap();

    let compared = Instant::now();
    let samples = [
        (0, 0),
        (0, EXPERTS_PER_LAYER - 1),
        (1, 17),
        (LAYERS / 2, EXPERTS_PER_LAYER / 2),
        (LAYERS - 1, 0),
        (LAYERS - 1, EXPERTS_PER_LAYER - 1),
    ];
    for sample in samples {
        compare_expert((&pack, &qwen), sample);
    }

    compare_ngram(&pack, &qwen);
    let dense = compare_named((&pack, &qwen), SectionKind::Dense);
    let mtp = compare_named((&pack, &qwen), SectionKind::Mtp);
    let vision = compare_named((&pack, &qwen), SectionKind::Vision);
    let dflash_tensors = compare_named((&pack, &draft), SectionKind::Dflash);
    println!(
        "compared {} experts and {dense} dense, {mtp} MTP, {vision} vision and {dflash_tensors} \
         DFlash tensors in {:?}",
        samples.len(),
        compared.elapsed()
    );
    assert_eq!(dense + mtp + vision, 894 + 31 + 333);
    assert_eq!(dflash_tensors as u64, DFLASH_TENSORS);

    for (name, source) in [
        ("tiktoken.model", qwen_dir.join("tiktoken.model")),
        (
            "tokenizer-compat/chat_template.jinja",
            qwen_dir.join("tokenizer-compat/chat_template.jinja"),
        ),
        ("dflash2/config.json", dflash_dir.join("config.json")),
    ] {
        let blob = pack.tensor((SectionKind::Blobs, name)).unwrap();
        let actual = pack_bytes(&pack, (blob.range.offset, blob.range.length));
        assert_eq!(actual, std::fs::read(source).unwrap(), "{name}");
    }

    let verified = Instant::now();
    pack.verify(&mut |section| println!("verified {section:?} at {:?}", verified.elapsed()))
        .unwrap();
    println!("verified all checksums in {:?}", verified.elapsed());
}

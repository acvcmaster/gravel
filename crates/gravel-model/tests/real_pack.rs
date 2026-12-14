//! Converts the real checkpoints and compares every byte of the pack's contents against them.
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

use gravel_model::convert::{
    CheckpointDirs, ConvertParams, Stage, convert, scan_checkpoint, validate,
};
use gravel_model::geometry::{
    EXPERTS_PER_LAYER, EXPERTS_TOTAL, LAYERS, NGRAM_ROWS, NGRAM_SHARD_ROWS,
};
use gravel_model::identity::ModelName;
use gravel_model::pack::{
    ByteHistogram, CHECKPOINT_TENSORS, DFLASH_TENSORS, MANIFEST_DIGEST, NGRAM_ROW_BYTES, Pack,
    Projection, ProjectionScan, Section, SectionKind, ValueScan,
};
use gravel_model::safetensors::SafetensorsIndex;

/// How much of an n-gram shard to compare at once, so the test stays small next to other work.
const COMPARE_BUFFER_BYTES: usize = 16 << 20;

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

/// Compares every row of every n-gram shard, a bounded buffer at a time, returning the row count.
fn compare_ngram(pack: &Pack, index: &SafetensorsIndex) -> usize {
    let table = pack.ngram();
    assert_eq!(table.rows, NGRAM_ROWS as u64);
    let shards = NGRAM_ROWS / NGRAM_SHARD_ROWS;
    let chunk_rows = COMPARE_BUFFER_BYTES / NGRAM_ROW_BYTES;
    let mut expected = vec![0u8; chunk_rows * NGRAM_ROW_BYTES];
    let mut actual = vec![0u8; chunk_rows * NGRAM_ROW_BYTES];
    let mut compared = 0;
    for shard in 0..shards {
        let name = format!(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"
        );
        assert_eq!(
            index.tensor(&name).unwrap().byte_len,
            NGRAM_SHARD_ROWS * NGRAM_ROW_BYTES,
            "{name}"
        );
        for first_row in (0..NGRAM_SHARD_ROWS).step_by(chunk_rows) {
            let rows = chunk_rows.min(NGRAM_SHARD_ROWS - first_row);
            let length = rows * NGRAM_ROW_BYTES;
            index
                .read_range((&name, first_row * NGRAM_ROW_BYTES, &mut expected[..length]))
                .unwrap();
            let offset = table
                .row_offset((shard * NGRAM_SHARD_ROWS + first_row) as u64)
                .unwrap();
            pack.read((offset, &mut actual[..length])).unwrap();
            assert!(
                actual[..length] == expected[..length],
                "shard {shard} differs in the {rows} rows from row {first_row}"
            );
            compared += rows;
        }
    }

    let scale = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
    assert_eq!(
        table.scale.to_le_bytes().to_vec(),
        source_bytes(index, scale)
    );
    assert!(table.row_offset(NGRAM_ROWS as u64).is_none());
    compared
}

/// Proves the comparison can fail: an expert's codes must differ from its neighbour's source.
fn assert_neighbouring_experts_differ(pack: &Pack, index: &SafetensorsIndex) {
    let location = pack.expert((0, 0)).unwrap();
    let codes = location.codes(Projection::Gate);
    let neighbour = "model.language_model.layers.0.mlp.experts.1.gate_proj.weight";
    assert_ne!(
        pack_bytes(pack, (codes.offset, codes.length)),
        source_bytes(index, neighbour)
    );
}

/// Compares every blob to the file it came from, returning how many it compared.
fn compare_blobs(pack: &Pack, (qwen_dir, dflash_dir): (&Path, &Path)) -> usize {
    let mut compared = 0;
    for (name, location) in pack.tensors(SectionKind::Blobs) {
        let source = match name.strip_prefix("dflash2/") {
            Some(relative) => dflash_dir.join(relative),
            None => qwen_dir.join(name),
        };
        assert_eq!(
            pack_bytes(pack, (location.range.offset, location.range.length)),
            std::fs::read(&source).unwrap(),
            "{name}"
        );
        compared += 1;
    }

    compared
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

/// Prints a histogram's summary and every byte value seen.
fn print_histogram(label: &str, histogram: &ByteHistogram) {
    let seen: Vec<String> = histogram
        .nonzero()
        .map(|(byte, count)| format!("{byte:02x}:{count}"))
        .collect();
    println!(
        "{label}: total {} min {:?} max {:?} zero {} 0x7f {} 0xff {} sign-bit {}",
        histogram.total(),
        histogram.min(),
        histogram.max(),
        histogram.count(0),
        histogram.count(0x7f),
        histogram.count(0xff),
        histogram.sign_bit_count()
    );
    println!("{label} histogram: {}", seen.join(" "));
}

/// Prints a whole scan.
fn print_scan(scan: &ValueScan) {
    for projection in Projection::ALL {
        let ProjectionScan {
            block_scales,
            global_scale,
            input_scale,
        } = scan.projection(projection);
        print_histogram(projection.name(), block_scales);
        println!("{} weight_scale_2: {global_scale:?}", projection.name());
        println!("{} input_scale: {input_scale:?}", projection.name());
    }

    print_histogram("n-gram", &scan.ngram);
    println!("n-gram scale: {}", scan.ngram_scale);
}

/// Asserts everything the hardware requires of a scan's values.
fn assert_values_are_clean(scan: &ValueScan) {
    assert_eq!(scan.total_problems, 0, "{:?}", scan.problems);
    scan.ensure_clean().unwrap();
    for projection in Projection::ALL {
        let values = scan.projection(projection);
        let scales = &values.block_scales;
        assert_eq!(scales.total(), 10_240 * 65_536, "{}", projection.name());
        assert_eq!(scales.count(0x7f), 0, "{}", projection.name());
        assert_eq!(scales.sign_bit_count(), 0, "{}", projection.name());
        for scalars in [values.global_scale, values.input_scale] {
            assert_eq!(scalars.count, 10_240);
            assert_eq!((scalars.non_finite, scalars.non_positive), (0, 0));
        }
    }

    assert_eq!(scan.ngram.total(), (NGRAM_ROWS * NGRAM_ROW_BYTES) as u64);
    assert_eq!((scan.ngram.count(0x7f), scan.ngram.count(0xff)), (0, 0));
    assert!(scan.ngram_scale.is_finite() && scan.ngram_scale > 0.0);
}

#[test]
#[ignore = "needs the real checkpoints and the pack; reads about 46 GB"]
fn real_scales_and_ngram_values_are_clean_in_the_checkpoint_and_the_pack() {
    let (qwen_dir, dflash_dir) = (checkpoint(), dflash());
    let dirs = CheckpointDirs {
        checkpoint: &qwen_dir,
        dflash: &dflash_dir,
    };
    let started = Instant::now();
    let from_checkpoint = scan_checkpoint(dirs).unwrap();
    println!("scanned the checkpoint in {:?}", started.elapsed());
    print_scan(&from_checkpoint);
    assert_values_are_clean(&from_checkpoint);

    let pack = Pack::open(&models().join("qwen4-35b-a3b.gravel")).unwrap();
    let started = Instant::now();
    let from_pack = pack.scan_values().unwrap();
    println!("scanned the pack in {:?}", started.elapsed());
    assert_values_are_clean(&from_pack);
    assert_eq!(from_checkpoint, from_pack);
}

/// Removes a file when dropped, so a failing test leaves no 48 GB behind.
struct RemoveOnDrop(PathBuf);

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        drop(std::fs::remove_file(&self.0));
    }
}

#[test]
#[ignore = "needs the real checkpoints, the pack and about 48 GB of free disk"]
fn real_conversion_with_the_value_scan_reproduces_the_existing_pack() {
    let (qwen_dir, dflash_dir) = (checkpoint(), dflash());
    let output = models().join("qwen4-35b-a3b.scan-check.gravel");
    let _cleanup = RemoveOnDrop(output.clone());
    let report = convert(ConvertParams {
        dirs: CheckpointDirs {
            checkpoint: &qwen_dir,
            dflash: &dflash_dir,
        },
        output: &output,
        model: &ModelName::default(),
        progress: &mut |_| {},
    })
    .unwrap();
    println!("converted in {:?}", report.elapsed);
    assert_values_are_clean(&report.scan);
    let existing = Pack::open(&models().join("qwen4-35b-a3b.gravel")).unwrap();
    // A pack of version 1 has no model name, which changes only the blobs and the directory.
    let named = |sections: &[Section]| -> Vec<Section> {
        sections
            .iter()
            .filter(|section| !matches!(section.kind, SectionKind::Blobs | SectionKind::Directory))
            .copied()
            .collect()
    };
    assert_eq!(named(&report.sections), named(existing.sections()));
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
            model: &ModelName::default(),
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
    assert_neighbouring_experts_differ(&pack, &qwen);
    let mut experts = 0;
    for layer in 0..LAYERS {
        for expert in 0..EXPERTS_PER_LAYER {
            compare_expert((&pack, &qwen), (layer, expert));
            experts += 1;
        }

        println!("compared layer {layer} at {:?}", compared.elapsed());
    }

    assert_eq!(experts, EXPERTS_TOTAL);
    let rows = compare_ngram(&pack, &qwen);
    println!("compared {rows} n-gram rows at {:?}", compared.elapsed());
    assert_eq!(rows, NGRAM_ROWS);
    let dense = compare_named((&pack, &qwen), SectionKind::Dense);
    let mtp = compare_named((&pack, &qwen), SectionKind::Mtp);
    let vision = compare_named((&pack, &qwen), SectionKind::Vision);
    let dflash_tensors = compare_named((&pack, &draft), SectionKind::Dflash);
    println!(
        "compared {experts} experts and {dense} dense, {mtp} MTP, {vision} vision and \
         {dflash_tensors} DFlash tensors in {:?}",
        compared.elapsed()
    );
    assert_eq!(dense + mtp + vision, 894 + 31 + 333);
    assert_eq!(dflash_tensors as u64, DFLASH_TENSORS);

    let blobs = compare_blobs(&pack, (&qwen_dir, &dflash_dir));
    println!("compared {blobs} blobs");
    assert_eq!(blobs, 20);

    let verified = Instant::now();
    pack.verify(&mut |section| println!("verified {section:?} at {:?}", verified.elapsed()))
        .unwrap();
    println!("verified all checksums in {:?}", verified.elapsed());
}

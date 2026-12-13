//! Compares the module with the official implementation's outputs in `tests/golden/vision`.

use std::path::{Path, PathBuf};

use super::{Grid, ImagePositions, ImageSpan, Tower, normalized, relative_error};
use crate::geometry::HIDDEN;
use crate::pack::Pack;
use crate::reference::{PlainWeights, Precision, ReferenceModel, Rope, Shape, StepRow};
use crate::safetensors::SafetensorsIndex;

/// The goldens.
fn directory() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/vision/expected")
}

/// The position of a token as an array.
fn place(values: &[usize]) -> [usize; 3] {
    values.try_into().unwrap()
}

#[test]
fn rotations_match_the_official_ones() {
    let index = SafetensorsIndex::open(&directory()).unwrap();
    let places = integers((&index, "rotations.positions"));
    let cosines = floats((&index, "rotations.cosines"));
    let sines = floats((&index, "rotations.sines"));
    let rope = Rope::new((1e7, 64, Precision::F32));
    for (row, values) in places.chunks(3).enumerate() {
        let got = rope.at_place(place(values));
        for i in 0..32 {
            let at = row * 32 + i;
            // An FP32 angle of 30,000 has steps of 0.002, so a different rounding of a frequency shows.
            let gap = (got.cosines[i] - cosines[at])
                .abs()
                .max((got.sines[i] - sines[at]).abs());
            assert!(gap < 1e-6, "{values:?}, frequency {i}: {gap:.1e}");
        }
    }
}

/// The text model over a prompt with the rows of two images, one of which ends inside an indexer group.
#[test]
fn a_prompt_with_images_matches_the_official_text_model() {
    let golden = directory().join("..");
    let index = SafetensorsIndex::open(&golden.join("tiny-text")).unwrap();
    let dir = golden.join("../tiny-f32");
    let shape = Shape::from_dir(&dir).unwrap();
    let weights = PlainWeights::open((&dir, &shape)).unwrap();
    let model = ReferenceModel::load((Box::new(weights), shape.clone())).unwrap();
    let tokens = integers((&index, "tokens"));
    let spans: Vec<ImageSpan> = integers((&index, "images"))
        .chunks(3)
        .map(|image| ImageSpan {
            first: image[0],
            grid: Grid::new((
                u32::try_from(image[1]).unwrap(),
                u32::try_from(image[2]).unwrap(),
            ))
            .unwrap(),
        })
        .collect();
    let positions = ImagePositions::new(&spans).unwrap();
    let places = integers((&index, "positions"));
    let rows = floats((&index, "rows"));
    let logits = floats((&index, "logits"));
    let mut rows = rows.chunks(shape.hidden);
    let mut state = model.new_state();
    for (at, token) in tokens.iter().enumerate() {
        let is_image = spans
            .iter()
            .any(|span| (span.first..span.end()).contains(&at));
        assert_eq!(positions.at(at), place(&places[at * 3..at * 3 + 3]));
        let row = StepRow {
            token: u32::try_from(*token).unwrap(),
            embedding: is_image.then(|| rows.next().unwrap()),
            place: positions.at(at),
        };
        let got = model.step_row((&mut state, &row)).unwrap();
        let want = &logits[at * shape.vocab..(at + 1) * shape.vocab];
        let gap = got
            .iter()
            .zip(want)
            .fold(0f32, |gap, (a, b)| gap.max((a - b).abs()));
        assert!(gap < 1e-5, "token {at}: {gap:.1e}");
    }
}

/// A tensor's bytes.
fn bytes((index, name): (&SafetensorsIndex, &str)) -> Vec<u8> {
    let info = index.tensor(name).unwrap();
    let mut data = vec![0; info.shape.iter().product::<usize>() * info.dtype.size()];
    index.read((name, &mut data)).unwrap();
    data
}

/// An `I64` tensor.
fn integers((index, name): (&SafetensorsIndex, &str)) -> Vec<usize> {
    bytes((index, name))
        .as_chunks::<8>()
        .0
        .iter()
        .map(|word| usize::try_from(i64::from_le_bytes(*word)).unwrap())
        .collect()
}

/// An FP32 tensor.
fn floats((index, name): (&SafetensorsIndex, &str)) -> Vec<f32> {
    bytes((index, name))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

#[test]
fn positions_match_the_official_ones() {
    let index = SafetensorsIndex::open(&directory()).unwrap();
    let grids = integers((&index, "positions.grids"));
    let tokens = integers((&index, "positions.tokens"));
    let mut from = 0;
    let spans: Vec<ImageSpan> = grids
        .chunks(3)
        .map(|grid| {
            let side = |patches: usize| u32::try_from(patches / 2).unwrap();
            let grid = Grid::new((side(grid[1]), side(grid[2]))).unwrap();
            let first = from + tokens[from..].iter().position(|id| *id == 248_056).unwrap();
            from = first + grid.tokens();
            ImageSpan { first, grid }
        })
        .collect();
    let positions = ImagePositions::new(&spans).unwrap();
    let want = integers((&index, "positions.expected"));
    for (token, want) in want.chunks(3).enumerate() {
        assert_eq!(positions.at(token), want, "token {token}");
    }
}

/// Measured: the worst token is off by 3.7e-5 and a typical one by 7.7e-6, from the order of FP32 sums. The official BF16
/// run is off by 1.3e-1 and 2.5e-2.
#[test]
#[ignore = "reads the tower from the pack and takes about 10 s"]
fn the_tower_matches_the_official_fp32_run() {
    let pack = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/qwen4-35b-a3b.gravel");
    let tower = Tower::load(&Pack::open(&pack).unwrap()).unwrap();
    let index = SafetensorsIndex::open(&directory()).unwrap();
    let grid = integers((&index, "photo.jpg.grid"));
    let side = |patches: usize| u32::try_from(patches / 2).unwrap();
    let grid = Grid::new((side(grid[1]), side(grid[2]))).unwrap();
    let levels = bytes((&index, "photo.jpg.levels"));
    let patches: Vec<f32> = levels
        .chunks(256)
        .flat_map(|channel| [channel, channel].concat())
        .map(normalized)
        .collect();
    let got: Vec<f32> = tower
        .forward((&patches, grid))
        .as_chunks::<HIDDEN>()
        .0
        .iter()
        .step_by(4)
        .flatten()
        .copied()
        .collect();
    let want = floats((&index, "photo.jpg.embeddings"));
    let (worst, typical) = relative_error((&got, &want, HIDDEN));
    println!("the worst token is off by {worst:.2e}, a typical one by {typical:.2e}");
    assert!(worst < 2e-4, "{worst:.2e}");
}

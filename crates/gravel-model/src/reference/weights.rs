//! Lazy access to a checkpoint's weights, BF16 or NVFP4.

use std::path::Path;

use super::{Error, Shape};
use crate::nvfp4::{self, BLOCK_VALUES};
use crate::safetensors::{Dtype, SafetensorsIndex};

/// The prefix of the text decoder's tensors.
pub(crate) const TEXT_PREFIX: &str = "model.language_model.";

/// A tensor of any rank, converted to `f32`.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    /// The shape.
    pub shape: Vec<usize>,
    /// The values, in row-major order.
    pub data: Vec<f32>,
}

/// A dense `[rows, cols]` weight of a linear layer.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    /// Number of outputs.
    pub rows: usize,
    /// Number of inputs.
    pub cols: usize,
    /// The values, in row-major order.
    pub data: Vec<f32>,
}

impl Matrix {
    /// The matrix's rows.
    pub fn rows_iter(&self) -> impl Iterator<Item = &[f32]> {
        self.data.chunks_exact(self.cols)
    }
}

/// One routed expert's weights.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertWeights {
    /// `[width, hidden]`.
    pub gate: Matrix,
    /// `[width, hidden]`.
    pub up: Matrix,
    /// `[hidden, width]`.
    pub down: Matrix,
}

/// Where the model's weights come from. Experts, the embedding and the n-gram table are read
/// through this on demand, so the real model does not have to hold them in memory.
pub trait Weights: Sync {
    /// Reads a whole floating-point tensor.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor is missing, unreadable or not floating-point.
    fn tensor(&self, name: &str) -> Result<Tensor, Error>;

    /// Reads a whole integer tensor.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor is missing, unreadable or not `I64`.
    fn integers(&self, name: &str) -> Result<Vec<i64>, Error>;

    /// Reads one row of a 2-D floating-point tensor.
    ///
    /// # Errors
    ///
    /// Returns an error if the row cannot be read.
    fn row(&self, target: (&str, usize, &mut [f32])) -> Result<(), Error>;

    /// Reads one row of the n-gram table.
    ///
    /// # Errors
    ///
    /// Returns an error if the row cannot be read.
    fn ngram_row(&self, target: (usize, &mut [f32])) -> Result<(), Error>;

    /// Reads one routed expert, given its layer and index.
    ///
    /// # Errors
    ///
    /// Returns an error if the expert cannot be read.
    fn expert(&self, id: (usize, usize)) -> Result<ExpertWeights, Error>;

    /// Reads one routed expert's `input_scale` of gate, up and down, which only NVFP4 checkpoints have.
    ///
    /// # Errors
    ///
    /// Returns an error if the checkpoint has none, or they cannot be read.
    fn input_scales(&self, (layer, expert): (usize, usize)) -> Result<[f32; 3], Error> {
        Err(Error::Tensor {
            name: format!("layer {layer} expert {expert} input_scale"),
            reason: "these weights have no activation scales".to_owned(),
        })
    }
}

/// Decodes little-endian floats of a supported dtype.
fn decode_floats((name, dtype, bytes): (&str, Dtype, &[u8])) -> Result<Vec<f32>, Error> {
    match dtype {
        Dtype::Bf16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16))
            .collect()),
        Dtype::F32 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect()),
        other => Err(Error::Tensor {
            name: name.to_owned(),
            reason: format!("expected BF16 or F32, found {}", other.name()),
        }),
    }
}

/// Looks up a tensor's description.
fn describe<'a>(
    (index, name): (&'a SafetensorsIndex, &str),
) -> Result<&'a crate::safetensors::TensorInfo, Error> {
    index.tensor(name).ok_or_else(|| Error::Tensor {
        name: name.to_owned(),
        reason: "not in the checkpoint".to_owned(),
    })
}

/// Reads a whole tensor's bytes.
fn read_bytes((index, name): (&SafetensorsIndex, &str)) -> Result<Vec<u8>, Error> {
    let mut bytes = vec![0; describe((index, name))?.byte_len];
    index.read((name, &mut bytes))?;
    Ok(bytes)
}

/// Reads a whole floating-point tensor.
pub(crate) fn read_tensor((index, name): (&SafetensorsIndex, &str)) -> Result<Tensor, Error> {
    let info = describe((index, name))?;
    let bytes = read_bytes((index, name))?;
    Ok(Tensor {
        shape: info.shape.clone(),
        data: decode_floats((name, info.dtype, &bytes))?,
    })
}

/// Reads a whole `I64` tensor.
pub(crate) fn read_integers((index, name): (&SafetensorsIndex, &str)) -> Result<Vec<i64>, Error> {
    let info = describe((index, name))?;
    if info.dtype != Dtype::I64 {
        return Err(Error::Tensor {
            name: name.to_owned(),
            reason: format!("expected I64, found {}", info.dtype.name()),
        });
    }

    Ok(read_bytes((index, name))?
        .as_chunks::<8>()
        .0
        .iter()
        .map(|word| i64::from_le_bytes(*word))
        .collect())
}

/// Reads one row of a floating-point tensor.
fn read_row(
    (index, name, row, out): (&SafetensorsIndex, &str, usize, &mut [f32]),
) -> Result<(), Error> {
    let info = describe((index, name))?;
    let mut bytes = vec![0; out.len() * info.dtype.size()];
    index.read_range((name, row * bytes.len(), &mut bytes))?;
    out.copy_from_slice(&decode_floats((name, info.dtype, &bytes))?);
    Ok(())
}

/// The name of the n-gram embedding module in a checkpoint.
fn ngram_module(ple_layer: usize) -> String {
    format!("{TEXT_PREFIX}layers.{ple_layer}.ple.ple_embedding.ngram_embedding")
}

/// A checkpoint in the Hugging Face layout: BF16 or fp32 tensors throughout. The n-gram table is a
/// single tensor and the experts of a layer are one 3-D tensor each.
#[derive(Debug)]
pub struct PlainWeights {
    /// The checkpoint.
    index: SafetensorsIndex,
    /// The n-gram table's name.
    ngram_table: String,
    /// The model's dimensions.
    shape: Shape,
}

impl PlainWeights {
    /// Opens a checkpoint.
    ///
    /// # Errors
    ///
    /// Returns an error if the checkpoint cannot be opened.
    pub fn open((dir, shape): (&Path, &Shape)) -> Result<Self, Error> {
        Ok(Self {
            index: SafetensorsIndex::open(dir)?,
            ngram_table: format!("{}.weight", ngram_module(shape.ple_layer)),
            shape: shape.clone(),
        })
    }

    /// Reads part of a layer's 3-D expert tensor as a matrix.
    fn expert_block(
        &self,
        (name, first_row, rows, cols): (&str, usize, usize, usize),
    ) -> Result<Matrix, Error> {
        let mut data = vec![0.0; rows * cols];
        let info = describe((&self.index, name))?;
        let mut bytes = vec![0; data.len() * info.dtype.size()];
        self.index
            .read_range((name, first_row * cols * info.dtype.size(), &mut bytes))?;
        data.copy_from_slice(&decode_floats((name, info.dtype, &bytes))?);
        Ok(Matrix { rows, cols, data })
    }
}

impl Weights for PlainWeights {
    fn tensor(&self, name: &str) -> Result<Tensor, Error> {
        read_tensor((&self.index, name))
    }

    fn integers(&self, name: &str) -> Result<Vec<i64>, Error> {
        read_integers((&self.index, name))
    }

    fn row(&self, (name, row, out): (&str, usize, &mut [f32])) -> Result<(), Error> {
        read_row((&self.index, name, row, out))
    }

    fn ngram_row(&self, (row, out): (usize, &mut [f32])) -> Result<(), Error> {
        read_row((&self.index, &self.ngram_table, row, out))
    }

    fn expert(&self, (layer, expert): (usize, usize)) -> Result<ExpertWeights, Error> {
        let (width, hidden) = (self.shape.expert_width, self.shape.hidden);
        let module = format!("{TEXT_PREFIX}layers.{layer}.mlp.experts");
        let gate_up = format!("{module}.gate_up_proj");
        let down = format!("{module}.down_proj");
        Ok(ExpertWeights {
            gate: self.expert_block((&gate_up, expert * 2 * width, width, hidden))?,
            up: self.expert_block((&gate_up, expert * 2 * width + width, width, hidden))?,
            down: self.expert_block((&down, expert * hidden, hidden, width))?,
        })
    }
}

/// Expands NVFP4 codes: `e2m1(code) * ue4m3(block_scale) * global_scale`, `cols` values per row.
///
/// The reference reads the checkpoint directly, so the converter's scan of block scales does not
/// protect it: a byte the hardware would read differently is refused here.
fn decode_nvfp4(
    (module, codes, scales, global, cols): (&str, &[u8], &[u8], f32, usize),
) -> Result<Vec<f32>, Error> {
    let block_scales = scales
        .iter()
        .enumerate()
        .map(|(index, byte)| {
            nvfp4::decode_ue4m3(*byte).ok_or_else(|| Error::Tensor {
                name: module.to_owned(),
                reason: format!("block scale {index} is 0x{byte:02x}, not valid UE4M3"),
            })
        })
        .collect::<Result<Vec<f32>, Error>>()?;
    let row_codes = cols / 2;
    let row_scales = cols / BLOCK_VALUES;
    let mut values = Vec::with_capacity(codes.len() * 2);
    codes
        .chunks_exact(row_codes)
        .zip(block_scales.chunks_exact(row_scales))
        .flat_map(|(code_row, scale_row)| code_row.chunks(BLOCK_VALUES / 2).zip(scale_row))
        .for_each(|(block, scale)| {
            let table: [f32; 16] = std::array::from_fn(|code| {
                nvfp4::decode_e2m1(u8::try_from(code).unwrap_or_default()) * scale * global
            });
            values.extend(block.iter().flat_map(|byte| {
                let (first, second) = nvfp4::split_codes(*byte);
                [table[usize::from(first)], table[usize::from(second)]]
            }));
        });
    Ok(values)
}

/// The `RadixArk` NVFP4 checkpoint: experts are decoded on demand and n-gram rows are read from the
/// FP8 shards one at a time.
#[derive(Debug)]
pub struct Nvfp4Weights {
    /// The checkpoint.
    index: SafetensorsIndex,
    /// The FP8 shard names, in table order.
    shard_names: Vec<String>,
    /// The table row at which each shard starts, plus the total at the end.
    shard_starts: Vec<usize>,
    /// The n-gram table's scale.
    ngram_scale: f32,
}

impl Nvfp4Weights {
    /// Opens a checkpoint and reads its table layout.
    ///
    /// # Errors
    ///
    /// Returns an error if the checkpoint cannot be opened or its table is not FP8.
    pub fn open((dir, shape): (&Path, &Shape)) -> Result<Self, Error> {
        let index = SafetensorsIndex::open(dir)?;
        let module = ngram_module(shape.ple_layer);
        let shard_names: Vec<String> = (0..index.len())
            .map(|shard| format!("{module}.shard_{shard}.weight"))
            .take_while(|name| index.tensor(name).is_some())
            .collect();
        let mut shard_starts = vec![0];
        for name in &shard_names {
            let info = describe((&index, name))?;
            match (info.dtype, info.shape.as_slice()) {
                (Dtype::F8E4M3, [rows, values]) if *values == shape.ngram_row_values() => {
                    shard_starts.push(shard_starts[shard_starts.len() - 1] + rows);
                }
                _ => {
                    return Err(Error::Tensor {
                        name: name.clone(),
                        reason: format!("unexpected table shard {:?} {:?}", info.dtype, info.shape),
                    });
                }
            }
        }

        let scale = read_tensor((&index, &format!("{module}.weight_scale")))?;
        let ngram_scale = scale.data.first().copied().ok_or_else(|| Error::Tensor {
            name: format!("{module}.weight_scale"),
            reason: "empty".to_owned(),
        })?;
        Ok(Self {
            index,
            shard_names,
            shard_starts,
            ngram_scale,
        })
    }

    /// Decodes one of an expert's three projections.
    fn projection(&self, (module, rows, cols): (&str, usize, usize)) -> Result<Matrix, Error> {
        let codes = read_bytes((&self.index, &format!("{module}.weight")))?;
        let scales = read_bytes((&self.index, &format!("{module}.weight_scale")))?;
        let global = read_tensor((&self.index, &format!("{module}.weight_scale_2")))?;
        let global = global.data.first().copied().ok_or_else(|| Error::Tensor {
            name: format!("{module}.weight_scale_2"),
            reason: "empty".to_owned(),
        })?;
        let data = decode_nvfp4((module, &codes, &scales, global, cols))?;
        if data.len() == rows * cols {
            Ok(Matrix { rows, cols, data })
        } else {
            Err(Error::Tensor {
                name: module.to_owned(),
                reason: format!("decoded {} values, expected {rows}x{cols}", data.len()),
            })
        }
    }
}

impl Weights for Nvfp4Weights {
    fn tensor(&self, name: &str) -> Result<Tensor, Error> {
        read_tensor((&self.index, name))
    }

    fn integers(&self, name: &str) -> Result<Vec<i64>, Error> {
        read_integers((&self.index, name))
    }

    fn row(&self, (name, row, out): (&str, usize, &mut [f32])) -> Result<(), Error> {
        read_row((&self.index, name, row, out))
    }

    fn ngram_row(&self, (row, out): (usize, &mut [f32])) -> Result<(), Error> {
        let shard = self
            .shard_starts
            .partition_point(|start| *start <= row)
            .saturating_sub(1);
        let name = self.shard_names.get(shard).ok_or_else(|| Error::Tensor {
            name: "n-gram table".to_owned(),
            reason: format!("row {row} is outside the table"),
        })?;
        let mut bytes = vec![0; out.len()];
        let offset = (row - self.shard_starts[shard]) * out.len();
        self.index.read_range((name, offset, &mut bytes))?;
        out.iter_mut()
            .zip(&bytes)
            .for_each(|(value, byte)| *value = nvfp4::decode_e4m3(*byte) * self.ngram_scale);
        Ok(())
    }

    fn expert(&self, (layer, expert): (usize, usize)) -> Result<ExpertWeights, Error> {
        let module = format!("{TEXT_PREFIX}layers.{layer}.mlp.experts.{expert}");
        let gate = self.projection((&format!("{module}.gate_proj"), EXPERT_WIDTH, HIDDEN))?;
        let up = self.projection((&format!("{module}.up_proj"), EXPERT_WIDTH, HIDDEN))?;
        let down = self.projection((&format!("{module}.down_proj"), HIDDEN, EXPERT_WIDTH))?;
        Ok(ExpertWeights { gate, up, down })
    }

    fn input_scales(&self, (layer, expert): (usize, usize)) -> Result<[f32; 3], Error> {
        let module = format!("{TEXT_PREFIX}layers.{layer}.mlp.experts.{expert}");
        let read = |projection: &str| {
            let name = format!("{module}.{projection}.input_scale");
            let tensor = read_tensor((&self.index, &name))?;
            match tensor.data.as_slice() {
                [scale] if scale.is_finite() && *scale > 0.0 => Ok(*scale),
                other => Err(Error::Tensor {
                    name,
                    reason: format!("{other:?} is not one positive scale"),
                }),
            }
        };
        Ok([read("gate_proj")?, read("up_proj")?, read("down_proj")?])
    }
}

/// The real checkpoint's expert width; only it comes in NVFP4.
const EXPERT_WIDTH: usize = crate::geometry::EXPERT_INTERMEDIATE;
/// The real checkpoint's hidden size; only it comes in NVFP4.
const HIDDEN: usize = crate::geometry::HIDDEN;

#[cfg(test)]
mod tests {
    use super::decode_nvfp4;

    mod decode_nvfp4_values {
        use super::decode_nvfp4;

        #[test]
        fn expands_low_nibble_first_with_block_and_global_scales() {
            // Two blocks of 16 values: code 0x2 is 1.0, 0x7 is 6.0, 0xf is -6.0.
            let mut codes = vec![0x72u8; 8];
            codes.extend_from_slice(&[0x0fu8; 8]);
            // E4M3: 0x38 is 1.0 and 0x40 is 2.0.
            let values = decode_nvfp4(("test", &codes, &[0x38, 0x40], 0.5, 32)).unwrap();
            assert_eq!(values.len(), 32);
            assert!((values[0] - 0.5).abs() < f32::EPSILON);
            assert!((values[1] - 3.0).abs() < f32::EPSILON);
            assert!((values[16] + 6.0).abs() < f32::EPSILON);
            assert!(values[17].abs() < f32::EPSILON);
        }

        #[test]
        fn refuses_block_scales_the_hardware_reads_differently() {
            for byte in [0x7fu8, 0x80, 0xb8, 0xff] {
                let error = decode_nvfp4(("gate", &[0; 8], &[byte], 1.0, 16)).unwrap_err();
                let message = error.to_string();
                assert!(message.contains("gate"), "{message}");
                assert!(message.contains(&format!("0x{byte:02x}")), "{message}");
            }
        }

        #[test]
        fn accepts_the_largest_valid_block_scale() {
            let values = decode_nvfp4(("gate", &[0x02; 8], &[0x7e], 1.0, 16)).unwrap();
            assert!((values[0] - 448.0).abs() < f32::EPSILON);
        }
    }
}

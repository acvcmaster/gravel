//! One expert on the GPU end to end, in both execution paths.
//!
//! [`ExpertOnDevice`] holds the checkpoint's bytes; [`Batch`] holds the activations and every
//! intermediate buffer for up to one batch size. The two `queue_*` methods on [`Kernels`] issue the
//! whole expert: gate, up, `silu(gate) * up` and down.

use crate::fixture::{Expert, Projection};
use crate::params::{
    DownE2m1Params, DownFp4Params, EXPERT_HIDDEN, EXPERT_INPUT, GateUpE2m1Params, GateUpFp4Params,
    QuantizeF16Params, QuantizeF32Params,
};
use crate::{Kernels, Result};
use gravel_sys::cuda::{Context, CudaError, DeviceBuffer, Stream};

/// Bytes of one tile-major step.
pub const TILED_STEP_BYTES: usize = 144;

/// The shape of a weight matrix, for [`tile_weights`].
#[derive(Clone, Copy, Debug)]
pub struct WeightShape {
    /// Rows.
    pub rows: usize,
    /// Bytes of codes per row.
    pub row_bytes: usize,
    /// Bytes of block scales per row.
    pub scale_bytes: usize,
}

impl WeightShape {
    /// Gate or up.
    pub const GATE_UP: Self = Self {
        rows: EXPERT_HIDDEN,
        row_bytes: EXPERT_INPUT / 2,
        scale_bytes: EXPERT_INPUT / 16,
    };
    /// Down.
    pub const DOWN: Self = Self {
        rows: EXPERT_INPUT,
        row_bytes: EXPERT_HIDDEN / 2,
        scale_bytes: EXPERT_HIDDEN / 16,
    };
}

/// Rewrites a weight matrix from the checkpoint's row-major codes and scales into the tile-major
/// layout of `kernels/nvidia/sm_120/expert_tiled.cu`, without changing any byte's value. The result is exactly as
/// large as the input.
#[must_use]
pub fn tile_weights((codes, scales, shape): (&[u8], &[u8], WeightShape)) -> Vec<u8> {
    let tiles = shape.rows / 16;
    let steps = shape.scale_bytes;
    let mut out = vec![0u8; tiles * steps * TILED_STEP_BYTES];
    for (index, step_out) in out
        .as_chunks_mut::<TILED_STEP_BYTES>()
        .0
        .iter_mut()
        .enumerate()
    {
        let (tile, step) = (index / steps, index % steps);
        let (code_out, scale_out) = step_out.split_at_mut(128);
        for (thread, word) in code_out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let row = tile * 16 + (thread / 4) * 2;
            let offset = step * 8 + (thread % 4) * 2;
            word[..2].copy_from_slice(&codes[row * shape.row_bytes + offset..][..2]);
            word[2..].copy_from_slice(&codes[(row + 1) * shape.row_bytes + offset..][..2]);
        }

        for (row, byte) in scale_out.iter_mut().enumerate() {
            *byte = scales[(tile * 16 + row) * shape.scale_bytes + step];
        }
    }

    out
}

/// One weight matrix on the GPU.
#[derive(Debug)]
pub struct ProjectionOnDevice {
    /// Packed codes.
    pub codes: DeviceBuffer,
    /// Block scales.
    pub scales: DeviceBuffer,
    /// `weight_scale_2`.
    pub global: f32,
    /// `input_scale`.
    pub input_scale: f32,
}

impl ProjectionOnDevice {
    /// Uploads one weight matrix.
    fn upload(context: &Context, projection: &Projection) -> std::result::Result<Self, CudaError> {
        let codes = context.alloc(projection.codes.len())?;
        codes.write((0, projection.codes.as_slice()))?;
        let scales = context.alloc(projection.scales.len())?;
        scales.write((0, projection.scales.as_slice()))?;
        Ok(Self {
            codes,
            scales,
            global: projection.global,
            input_scale: projection.input_scale,
        })
    }
}

/// One expert on the GPU.
#[derive(Debug)]
pub struct ExpertOnDevice {
    /// `gate_proj`.
    pub gate: ProjectionOnDevice,
    /// `up_proj`.
    pub up: ProjectionOnDevice,
    /// `down_proj`.
    pub down: ProjectionOnDevice,
}

impl ExpertOnDevice {
    /// Uploads one expert.
    ///
    /// # Errors
    ///
    /// Fails if the card has no room or a copy fails.
    pub fn upload(context: &Context, expert: &Expert) -> std::result::Result<Self, CudaError> {
        Ok(Self {
            gate: ProjectionOnDevice::upload(context, &expert.gate)?,
            up: ProjectionOnDevice::upload(context, &expert.up)?,
            down: ProjectionOnDevice::upload(context, &expert.down)?,
        })
    }
}

/// Inputs, outputs and intermediates of one batch through one expert.
#[derive(Debug)]
pub struct Batch {
    /// Tokens in the batch.
    pub tokens: u32,
    /// FP16 activations, `[tokens, 2048]`.
    pub activations: DeviceBuffer,
    /// FP32 output of the expert, `[tokens, 2048]`.
    pub output: DeviceBuffer,
    /// FP32 gate output, `[tokens, 512]`, when tracing.
    pub trace_gate: DeviceBuffer,
    /// FP32 up output, `[tokens, 512]`, when tracing.
    pub trace_up: DeviceBuffer,
    /// FP16 `silu(gate) * up`, `[tokens, 512]`, decode shape.
    pub hidden_f16: DeviceBuffer,
    /// FP32 `silu(gate) * up`, `[tokens, 512]`, W4A4.
    pub hidden_f32: DeviceBuffer,
    /// Activation codes for gate, `[tokens, 1024]` bytes.
    pub gate_inputs: DeviceBuffer,
    /// Activation block scales for gate, `[tokens, 128]` bytes.
    pub gate_input_scales: DeviceBuffer,
    /// Activation codes for up, `[tokens, 1024]` bytes.
    pub up_inputs: DeviceBuffer,
    /// Activation block scales for up, `[tokens, 128]` bytes.
    pub up_input_scales: DeviceBuffer,
    /// Hidden codes for down, `[tokens, 256]` bytes.
    pub hidden_codes: DeviceBuffer,
    /// Hidden block scales for down, `[tokens, 32]` bytes.
    pub hidden_scales: DeviceBuffer,
}

impl Batch {
    /// Allocates every buffer of a batch and uploads its FP16 activations.
    ///
    /// # Errors
    ///
    /// Fails if the card has no room or the copy fails, or the token count does not fit `u32`.
    pub fn new(context: &Context, activations: &[u16]) -> std::result::Result<Self, CudaError> {
        let tokens = activations.len() / EXPERT_INPUT;
        let buffer = context.alloc(size_of_val(activations))?;
        buffer.write((0, activations))?;
        Ok(Self {
            tokens: u32::try_from(tokens).map_err(|_| CudaError::TooLarge(tokens))?,
            activations: buffer,
            output: context.alloc(tokens * EXPERT_INPUT * 4)?,
            trace_gate: context.alloc(tokens * EXPERT_HIDDEN * 4)?,
            trace_up: context.alloc(tokens * EXPERT_HIDDEN * 4)?,
            hidden_f16: context.alloc(tokens * EXPERT_HIDDEN * 2)?,
            hidden_f32: context.alloc(tokens * EXPERT_HIDDEN * 4)?,
            gate_inputs: context.alloc(tokens * EXPERT_INPUT / 2)?,
            gate_input_scales: context.alloc(tokens * EXPERT_INPUT / 16)?,
            up_inputs: context.alloc(tokens * EXPERT_INPUT / 2)?,
            up_input_scales: context.alloc(tokens * EXPERT_INPUT / 16)?,
            hidden_codes: context.alloc(tokens * EXPERT_HIDDEN / 2)?,
            hidden_scales: context.alloc(tokens * EXPERT_HIDDEN / 16)?,
        })
    }
}

/// Whether to write the gate and up outputs to the batch's trace buffers. Off in production and in
/// benchmarks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trace {
    /// Skip the copies.
    Off,
    /// Write them.
    On,
}

impl Kernels {
    /// Queues the whole expert in the decode shape: 2 launches.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses a launch.
    pub fn queue_expert_e2m1(
        &self,
        (stream, expert, batch, trace): (&Stream, &ExpertOnDevice, &Batch, Trace),
    ) -> Result<()> {
        let (trace_gate, trace_up) = match trace {
            Trace::Off => (0, 0),
            Trace::On => (batch.trace_gate.ptr().0, batch.trace_up.ptr().0),
        };
        self.gate_up_e2m1((
            stream,
            &GateUpE2m1Params {
                gate_codes: expert.gate.codes.ptr().0,
                gate_scales: expert.gate.scales.ptr().0,
                up_codes: expert.up.codes.ptr().0,
                up_scales: expert.up.scales.ptr().0,
                activations: batch.activations.ptr().0,
                hidden: batch.hidden_f16.ptr().0,
                trace_gate,
                trace_up,
                gate_global: expert.gate.global,
                up_global: expert.up.global,
                tokens: batch.tokens,
                reserved: 0,
            },
        ))?;
        self.down_e2m1((
            stream,
            &DownE2m1Params {
                codes: expert.down.codes.ptr().0,
                scales: expert.down.scales.ptr().0,
                hidden: batch.hidden_f16.ptr().0,
                output: batch.output.ptr().0,
                global: expert.down.global,
                tokens: batch.tokens,
            },
        ))
    }

    /// Queues the whole expert in W4A4: 4 launches, since block scales need all of a token's values
    /// and so quantization of the hidden layer cannot share the gate and up tiles.
    ///
    /// When gate and up have the same `input_scale`, as in most of the checkpoint, they share one
    /// quantized copy of the activations.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses a launch.
    pub fn queue_expert_fp4(
        &self,
        (stream, expert, batch, trace): (&Stream, &ExpertOnDevice, &Batch, Trace),
    ) -> Result<()> {
        let shared = expert.gate.input_scale.to_bits() == expert.up.input_scale.to_bits();
        let (second_codes, second_scales, up_inputs, up_input_scales) = if shared {
            (0, 0, &batch.gate_inputs, &batch.gate_input_scales)
        } else {
            (
                batch.up_inputs.ptr().0,
                batch.up_input_scales.ptr().0,
                &batch.up_inputs,
                &batch.up_input_scales,
            )
        };
        self.quantize_f16((
            stream,
            &QuantizeF16Params {
                input: batch.activations.ptr().0,
                codes: batch.gate_inputs.ptr().0,
                scales: batch.gate_input_scales.ptr().0,
                second_codes,
                second_scales,
                inverse_scale: expert.gate.input_scale.recip(),
                second_inverse_scale: expert.up.input_scale.recip(),
                values: 2048,
                reserved: 0,
            },
            batch.tokens,
        ))?;

        let (trace_gate, trace_up) = match trace {
            Trace::Off => (0, 0),
            Trace::On => (batch.trace_gate.ptr().0, batch.trace_up.ptr().0),
        };
        self.gate_up_fp4((
            stream,
            &GateUpFp4Params {
                gate_codes: expert.gate.codes.ptr().0,
                gate_scales: expert.gate.scales.ptr().0,
                up_codes: expert.up.codes.ptr().0,
                up_scales: expert.up.scales.ptr().0,
                gate_inputs: batch.gate_inputs.ptr().0,
                gate_input_scales: batch.gate_input_scales.ptr().0,
                up_inputs: up_inputs.ptr().0,
                up_input_scales: up_input_scales.ptr().0,
                hidden: batch.hidden_f32.ptr().0,
                trace_gate,
                trace_up,
                gate_factor: expert.gate.global * expert.gate.input_scale,
                up_factor: expert.up.global * expert.up.input_scale,
                tokens: batch.tokens,
                reserved: 0,
            },
        ))?;
        self.quantize_f32((
            stream,
            &QuantizeF32Params {
                input: batch.hidden_f32.ptr().0,
                codes: batch.hidden_codes.ptr().0,
                scales: batch.hidden_scales.ptr().0,
                inverse_scale: expert.down.input_scale.recip(),
                values: 512,
            },
            batch.tokens,
        ))?;
        self.down_fp4((
            stream,
            &DownFp4Params {
                codes: expert.down.codes.ptr().0,
                scales: expert.down.scales.ptr().0,
                inputs: batch.hidden_codes.ptr().0,
                input_scales: batch.hidden_scales.ptr().0,
                output: batch.output.ptr().0,
                factor: expert.down.global * expert.down.input_scale,
                tokens: batch.tokens,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::{TILED_STEP_BYTES, WeightShape, tile_weights};

    mod tile_weights_layout {
        use super::{TILED_STEP_BYTES, WeightShape, tile_weights};

        #[test]
        fn keeps_the_size_and_places_each_byte_where_the_kernel_reads_it() {
            let shape = WeightShape::DOWN;
            let codes: Vec<u8> = (0..shape.rows * shape.row_bytes)
                .map(|index| u8::try_from(index % 251).unwrap())
                .collect();
            let scales: Vec<u8> = (0..shape.rows * shape.scale_bytes)
                .map(|index| u8::try_from(index % 127).unwrap())
                .collect();
            let tiled = tile_weights((&codes, &scales, shape));
            assert_eq!(tiled.len(), codes.len() + scales.len());
            // Tile 3, step 5, thread 6: group 1, x 2, so rows 50 and 51 at byte 5 * 8 + 4.
            let word = &tiled[(3 * 32 + 5) * TILED_STEP_BYTES + 6 * 4..][..4];
            assert_eq!(word[0], codes[50 * 256 + 44]);
            assert_eq!(word[1], codes[50 * 256 + 45]);
            assert_eq!(word[2], codes[51 * 256 + 44]);
            assert_eq!(word[3], codes[51 * 256 + 45]);
            let scale = tiled[(3 * 32 + 5) * TILED_STEP_BYTES + 128 + 7];
            assert_eq!(scale, scales[55 * 32 + 5]);
        }
    }
}

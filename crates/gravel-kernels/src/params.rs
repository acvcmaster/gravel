//! The `#[repr(C)]` parameter structs of every kernel, and the C++ header generated from them.
//!
//! This file is the single source of truth: `build.rs` includes it to write `gravel_params.h`, and
//! the header's `static_assert`s make nvcc reject any disagreement on layout. Addresses are plain
//! `u64` so the build script needs no dependency; 0 stands for a null pointer.

use std::fmt::Write as _;

/// Input width of an expert's gate and up projections, and output width of its down projection.
pub const EXPERT_INPUT: usize = 2048;
/// Width of an expert's hidden layer.
pub const EXPERT_HIDDEN: usize = 512;
/// Bytes of codes in one row of an expert's gate or up projection.
pub const GATE_ROW_BYTES: usize = EXPERT_INPUT / 2;
/// Bytes of block scales in one row of an expert's gate or up projection.
pub const GATE_SCALE_BYTES: usize = EXPERT_INPUT / 16;
/// Bytes of codes in one row of an expert's down projection.
pub const DOWN_ROW_BYTES: usize = EXPERT_HIDDEN / 2;
/// Bytes of block scales in one row of an expert's down projection.
pub const DOWN_SCALE_BYTES: usize = EXPERT_HIDDEN / 16;

/// Bytes of one layer's record of the router ahead, in mapped host memory: the done word, the count, padding, and the
/// experts as bytes. See `moe::ahead`.
pub const AHEAD_RECORD_BYTES: usize = 512;
/// Where the experts of a record of the router ahead start.
pub const AHEAD_IDS_AT: usize = 16;
/// The most experts of each row that the router ahead lists.
pub const AHEAD_MOST: usize = 32;

/// One field of a parameter struct as C++ sees it.
#[derive(Clone, Copy, Debug)]
pub struct FieldLayout {
    /// The field name.
    pub name: &'static str,
    /// The C++ type.
    pub c_type: &'static str,
    /// The byte offset in the Rust struct.
    pub offset: usize,
}

/// One parameter struct as C++ sees it.
#[derive(Clone, Copy, Debug)]
pub struct StructLayout {
    /// The struct name.
    pub name: &'static str,
    /// The size of the Rust struct.
    pub size: usize,
    /// Its fields, in order.
    pub fields: &'static [FieldLayout],
}

/// Defines parameter structs together with their layout table.
macro_rules! param_structs {
    ($(
        $(#[doc = $doc:literal])*
        struct $name:ident {
            $(
                $(#[doc = $field_doc:literal])*
                $field:ident: $rust:ty => $c_type:literal,
            )*
        }
    )*) => {
        $(
            $(#[doc = $doc])*
            #[derive(Clone, Copy, Debug, Default, PartialEq)]
            #[repr(C)]
            pub struct $name {
                $(
                    $(#[doc = $field_doc])*
                    pub $field: $rust,
                )*
            }
        )*

        /// The layout of every parameter struct of this file.
        pub const STRUCTS: &[StructLayout] = &[$(
            StructLayout {
                name: stringify!($name),
                size: std::mem::size_of::<$name>(),
                fields: &[$(FieldLayout {
                    name: stringify!($field),
                    c_type: $c_type,
                    offset: std::mem::offset_of!($name, $field),
                },)*],
            },
        )*];
    };
}

// The build script includes this file by path, so each family names its file explicitly.
#[path = "params/arch.rs"]
pub mod arch;
#[path = "params/batch.rs"]
pub mod batch;
#[path = "params/dense.rs"]
pub mod dense;
#[path = "params/dflash.rs"]
pub mod dflash;
#[path = "params/gdn.rs"]
pub mod gdn;
#[path = "params/head.rs"]
pub mod head;
#[path = "params/hyper.rs"]
pub mod hyper;
#[path = "params/moe.rs"]
pub mod moe;
#[path = "params/mtp.rs"]
pub mod mtp;
#[path = "params/ple.rs"]
pub mod ple;
#[path = "params/qsa.rs"]
pub mod qsa;
#[path = "params/soak.rs"]
pub mod soak;
#[path = "params/vision.rs"]
pub mod vision;

/// The layouts of every kernel family, in header order.
pub const FAMILIES: &[&[StructLayout]] = &[
    STRUCTS,
    arch::STRUCTS,
    batch::STRUCTS,
    dense::STRUCTS,
    dflash::STRUCTS,
    gdn::STRUCTS,
    head::STRUCTS,
    hyper::STRUCTS,
    moe::STRUCTS,
    mtp::STRUCTS,
    ple::STRUCTS,
    qsa::STRUCTS,
    soak::STRUCTS,
    vision::STRUCTS,
];

param_structs! {
    /// Gate, up and the gated unit in the decode shape.
    struct GateUpE2m1Params {
        /// Gate codes, `[512, 1024]` bytes.
        gate_codes: u64 => "const unsigned char *",
        /// Gate block scales, `[512, 128]` bytes.
        gate_scales: u64 => "const unsigned char *",
        /// Up codes, `[512, 1024]` bytes.
        up_codes: u64 => "const unsigned char *",
        /// Up block scales, `[512, 128]` bytes.
        up_scales: u64 => "const unsigned char *",
        /// FP16 activations, `[tokens, 2048]`.
        activations: u64 => "const unsigned short *",
        /// FP16 output `silu(gate) * up`, `[tokens, 512]`.
        hidden: u64 => "unsigned short *",
        /// Optional FP32 copy of the gate output, `[tokens, 512]`; 0 to skip. Set both or neither.
        trace_gate: u64 => "float *",
        /// Optional FP32 copy of the up output, `[tokens, 512]`; 0 to skip.
        trace_up: u64 => "float *",
        /// Gate `weight_scale_2`.
        gate_global: f32 => "float",
        /// Up `weight_scale_2`.
        up_global: f32 => "float",
        /// Tokens in the batch.
        tokens: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// Down in the decode shape.
    struct DownE2m1Params {
        /// Down codes, `[2048, 256]` bytes.
        codes: u64 => "const unsigned char *",
        /// Down block scales, `[2048, 32]` bytes.
        scales: u64 => "const unsigned char *",
        /// FP16 input, `[tokens, 512]`.
        hidden: u64 => "const unsigned short *",
        /// FP32 output, `[tokens, 2048]`.
        output: u64 => "float *",
        /// Down `weight_scale_2`.
        global: f32 => "float",
        /// Tokens in the batch.
        tokens: u32 => "unsigned",
    }

    /// W4A4 quantization of FP16 activations, optionally for two `input_scale`s at once.
    struct QuantizeF16Params {
        /// FP16 input, `[tokens, values]`.
        input: u64 => "const unsigned short *",
        /// Output codes, `[tokens, values / 2]` bytes.
        codes: u64 => "unsigned char *",
        /// Output block scales, `[tokens, values / 16]` bytes.
        scales: u64 => "unsigned char *",
        /// Codes for the second scale, or 0 for none.
        second_codes: u64 => "unsigned char *",
        /// Block scales for the second scale.
        second_scales: u64 => "unsigned char *",
        /// `1 / input_scale`.
        inverse_scale: f32 => "float",
        /// `1 / input_scale` of the second scale.
        second_inverse_scale: f32 => "float",
        /// Values per token, a multiple of 512.
        values: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// W4A4 quantization of FP32 activations.
    struct QuantizeF32Params {
        /// FP32 input, `[tokens, values]`.
        input: u64 => "const float *",
        /// Output codes, `[tokens, values / 2]` bytes.
        codes: u64 => "unsigned char *",
        /// Output block scales, `[tokens, values / 16]` bytes.
        scales: u64 => "unsigned char *",
        /// `1 / input_scale`.
        inverse_scale: f32 => "float",
        /// Values per token, a multiple of 512.
        values: u32 => "unsigned",
    }

    /// Gate, up and the gated unit in W4A4.
    struct GateUpFp4Params {
        /// Gate codes, `[512, 1024]` bytes.
        gate_codes: u64 => "const unsigned char *",
        /// Gate block scales, `[512, 128]` bytes.
        gate_scales: u64 => "const unsigned char *",
        /// Up codes, `[512, 1024]` bytes.
        up_codes: u64 => "const unsigned char *",
        /// Up block scales, `[512, 128]` bytes.
        up_scales: u64 => "const unsigned char *",
        /// Activation codes for gate, `[tokens, 1024]` bytes.
        gate_inputs: u64 => "const unsigned char *",
        /// Activation block scales for gate, `[tokens, 128]` bytes.
        gate_input_scales: u64 => "const unsigned char *",
        /// Activation codes for up, `[tokens, 1024]` bytes.
        up_inputs: u64 => "const unsigned char *",
        /// Activation block scales for up, `[tokens, 128]` bytes.
        up_input_scales: u64 => "const unsigned char *",
        /// FP32 output `silu(gate) * up`, `[tokens, 512]`.
        hidden: u64 => "float *",
        /// Optional FP32 copy of the gate output, `[tokens, 512]`; 0 to skip. Set both or neither.
        trace_gate: u64 => "float *",
        /// Optional FP32 copy of the up output, `[tokens, 512]`; 0 to skip.
        trace_up: u64 => "float *",
        /// Gate `weight_scale_2 * input_scale`.
        gate_factor: f32 => "float",
        /// Up `weight_scale_2 * input_scale`.
        up_factor: f32 => "float",
        /// Tokens in the batch.
        tokens: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// Down in W4A4.
    struct DownFp4Params {
        /// Down codes, `[2048, 256]` bytes.
        codes: u64 => "const unsigned char *",
        /// Down block scales, `[2048, 32]` bytes.
        scales: u64 => "const unsigned char *",
        /// Activation codes, `[tokens, 256]` bytes.
        inputs: u64 => "const unsigned char *",
        /// Activation block scales, `[tokens, 32]` bytes.
        input_scales: u64 => "const unsigned char *",
        /// FP32 output, `[tokens, 2048]`.
        output: u64 => "float *",
        /// Down `weight_scale_2 * input_scale`.
        factor: f32 => "float",
        /// Tokens in the batch.
        tokens: u32 => "unsigned",
    }

    /// One launch over many experts: a device table of the per-expert parameter struct.
    struct GroupParams {
        /// The table of per-expert parameters.
        table: u64 => "const void *",
        /// Tiles of each expert; block `b` is tile `b % n` of expert `b / n`.
        tiles_per_expert: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// Gate and up of one tile in a measurement mode.
    struct ProbeParams {
        /// Gate codes.
        gate_codes: u64 => "const unsigned char *",
        /// Gate block scales.
        gate_scales: u64 => "const unsigned char *",
        /// Up codes.
        up_codes: u64 => "const unsigned char *",
        /// Up block scales.
        up_scales: u64 => "const unsigned char *",
        /// Activations of 8 tokens, FP16 or E2M1 by kernel.
        inputs: u64 => "const void *",
        /// Activation block scales of 8 tokens, for the FP4 kernels.
        input_scales: u64 => "const unsigned char *",
        /// Device memory that keeps results alive.
        sink: u64 => "unsigned *",
    }

    /// One expert of a tile-major group launch.
    struct TiledEntry {
        /// Tile-major gate weights.
        gate: u64 => "const unsigned char *",
        /// Tile-major up weights.
        up: u64 => "const unsigned char *",
        /// Tile-major down weights.
        down: u64 => "const unsigned char *",
        /// FP16 `silu(gate) * up`, `[8, 512]`.
        hidden: u64 => "unsigned short *",
        /// FP32 output, `[8, 2048]`.
        output: u64 => "float *",
        /// Gate `weight_scale_2`.
        gate_global: f32 => "float",
        /// Up `weight_scale_2`.
        up_global: f32 => "float",
        /// Down `weight_scale_2`.
        down_global: f32 => "float",
        /// Tokens this expert serves, at most 8.
        tokens: u32 => "unsigned",
        /// Which row of the shared activations each token reads.
        rows: [u32; 8] => "unsigned[8]",
    }

    /// One group launch of tile-major experts.
    struct TiledGroupParams {
        /// The table of experts.
        table: u64 => "const TiledEntry *",
        /// FP16 activations of the window, `[window, 2048]`.
        activations: u64 => "const unsigned short *",
    }

    /// One side of a row exchange through mapped host memory.
    struct RowEchoParams {
        /// Device memory holding the row to send.
        device_out: u64 => "const unsigned char *",
        /// Device memory receiving the other side's row.
        device_in: u64 => "unsigned char *",
        /// Host memory this side writes.
        host_out: u64 => "unsigned char *",
        /// Host memory this side reads.
        host_in: u64 => "const unsigned char *",
        /// The word this side rings.
        out_signal: u64 => "unsigned *",
        /// The word this side waits on.
        in_signal: u64 => "unsigned *",
        /// Receives `0xffffffff` on success, or the iteration that timed out.
        status: u64 => "unsigned *",
        /// Bytes sent per exchange.
        out_bytes: u32 => "unsigned",
        /// Bytes received per exchange.
        in_bytes: u32 => "unsigned",
        /// Exchanges to run.
        iterations: u32 => "unsigned",
        /// Reads to wait per exchange before giving up.
        spin_limit: u32 => "unsigned",
        /// Nonzero if this side sends first.
        initiator: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// One expert of a group measurement.
    struct LayoutEntry {
        /// Gate weights: row-major codes in the row-major kernels, whole tiled weights otherwise.
        gate: u64 => "const unsigned char *",
        /// Up weights, the same way.
        up: u64 => "const unsigned char *",
        /// Gate block scales, in the row-major kernels.
        gate_scales: u64 => "const unsigned char *",
        /// Up block scales, in the row-major kernels.
        up_scales: u64 => "const unsigned char *",
    }

    /// A group measurement over a table of [`LayoutEntry`].
    struct LayoutParams {
        /// The table.
        table: u64 => "const LayoutEntry *",
        /// Activations of 8 tokens, FP16 or E2M1 by kernel.
        inputs: u64 => "const void *",
        /// Activation block scales of 8 tokens, for the FP4 kernels.
        input_scales: u64 => "const unsigned char *",
        /// Device memory that keeps results alive, at least 2 KiB.
        sink: u64 => "unsigned *",
    }

    /// A device memory read pattern.
    struct DramReadParams {
        /// The buffer.
        base: u64 => "const void *",
        /// Device memory that keeps results alive, one word per thread.
        sink: u64 => "unsigned *",
        /// Bytes of the buffer each block walks in.
        span: u64 => "unsigned long long",
        /// Accesses per thread.
        iterations: u32 => "unsigned",
        /// Bytes per access: 4, 8 or 16.
        access_bytes: u32 => "unsigned",
        /// Bytes between one thread-slot's successive accesses.
        stride: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// A pointer chase.
    struct ChaseParams {
        /// The chain.
        base: u64 => "const void *",
        /// Device memory that keeps the result alive.
        sink: u64 => "unsigned long long *",
        /// Hops to take.
        hops: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// Touching a range.
    struct TouchParams {
        /// The range.
        base: u64 => "const void *",
        /// Device memory that keeps the load alive.
        sink: u64 => "unsigned *",
        /// Bytes between touches.
        stride: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// The parameters of the empty kernel, the same size as a typical expert launch.
    struct NoopParams {
        /// Unused; present so the launch copies a realistic struct.
        unused: [u64; 8] => "unsigned long long[8]",
    }

    /// Host-mapped memory traffic.
    struct HostTrafficParams {
        /// The mapped host region, 64 bytes per thread per block.
        region: u64 => "unsigned long long *",
        /// Device memory receiving read sums, so reads cannot be optimized out.
        sink: u64 => "unsigned long long *",
        /// Words in `sink`.
        sink_words: u32 => "unsigned",
        /// Nonzero to write the region instead of reading it.
        write: u32 => "unsigned",
        /// Bytes per access: 4, 8 or 16.
        access_bytes: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// One side of a memory ping-pong.
    struct DoorbellParams {
        /// The word this side waits on.
        request: u64 => "unsigned *",
        /// The word this side rings.
        reply: u64 => "unsigned *",
        /// Receives `0xffffffff` on success, or the iteration that timed out.
        status: u64 => "unsigned *",
        /// Round trips to run.
        iterations: u32 => "unsigned",
        /// Reads to wait per round trip before giving up.
        spin_limit: u32 => "unsigned",
        /// Nonzero if this side rings first.
        initiator: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }
}

/// Generates the text of `gravel_params.h`.
#[must_use]
pub fn generate_header() -> String {
    let mut text = String::from(
        "// Generated from crates/gravel-kernels/src/params.rs by build.rs. Do not edit.\n\
         #pragma once\n\n",
    );
    let constants = [
        ("GRAVEL_EXPERT_INPUT", EXPERT_INPUT),
        ("GRAVEL_EXPERT_HIDDEN", EXPERT_HIDDEN),
        ("GRAVEL_GATE_ROW_BYTES", GATE_ROW_BYTES),
        ("GRAVEL_GATE_SCALE_BYTES", GATE_SCALE_BYTES),
        ("GRAVEL_DOWN_ROW_BYTES", DOWN_ROW_BYTES),
        ("GRAVEL_DOWN_SCALE_BYTES", DOWN_SCALE_BYTES),
        ("GRAVEL_AHEAD_RECORD_BYTES", AHEAD_RECORD_BYTES),
        ("GRAVEL_AHEAD_IDS_AT", AHEAD_IDS_AT),
        ("GRAVEL_AHEAD_MOST", AHEAD_MOST),
    ];
    for (name, value) in constants {
        let _ = writeln!(text, "#define {name} {value}u");
    }

    for layout in FAMILIES.iter().copied().flatten() {
        let _ = writeln!(text, "\nstruct {} {{", layout.name);
        for field in layout.fields {
            match field.c_type.split_once('[') {
                Some((base, extent)) => {
                    let _ = writeln!(text, "  {base} {}[{extent};", field.name);
                }
                None => {
                    let _ = writeln!(text, "  {} {};", field.c_type, field.name);
                }
            }
        }

        let _ = writeln!(text, "}};");
        let _ = writeln!(
            text,
            "static_assert(sizeof({}) == {});",
            layout.name, layout.size
        );
        for field in layout.fields {
            let _ = writeln!(
                text,
                "static_assert(__builtin_offsetof({}, {}) == {});",
                layout.name, field.name, field.offset
            );
        }
    }

    text
}

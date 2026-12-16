//! The quantization recipe of a pack: how its routed experts, its n-gram table and its dense tensors are encoded, and so
//! which platforms run it (owner, 2026-12-16: "a pack per platform, with no emulation", `AGENTS.md`).
//!
//! The header of a pack of version 3 holds the recipe's code at offset 48. Versions 1 and 2 have no such field and are
//! [`Recipe::Nvfp4`]. The NVFP4 converter still writes version 2, so its packs are byte for byte as before; every other
//! recipe writes version 3. See `docs/pack-format.md`.

use crate::geometry::{EXPERT_INTERMEDIATE, HIDDEN};

/// Bytes of a page.
const PAGE: usize = 4096;

/// How a pack's weights are encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Recipe {
    /// `RadixArk/Qwen4-35B-A3B-NVFP4`: E2M1 codes with E4M3 scales per 16 values and an F32 global scale per tensor;
    /// the dense tensors BF16; the n-gram table FP8 E4M3 with one F32 scale. NVIDIA cards and the CPU mode on Linux.
    Nvfp4,
    /// `mlx-community/Qwen4-35B-A3B-4bit`: MLX's affine 4-bit, groups of 64 with a BF16 scale and bias, for the experts,
    /// the dense projections, the embedding, the head and the n-gram table; routers and norms BF16. Apple Silicon: MLX
    /// on the GPU and the CPU mode on macOS.
    MlxAffine4,
}

/// Where a pack is run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Runtime {
    /// An NVIDIA card.
    NvidiaCard,
    /// The Mac's GPU through MLX.
    AppleGpu,
    /// The CPU mode (`--gpu none`) of this build.
    Cpu,
}

impl Recipe {
    /// Every recipe this build knows.
    pub const ALL: [Self; 2] = [Self::Nvfp4, Self::MlxAffine4];

    /// The code stored in the header.
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Nvfp4 => 1,
            Self::MlxAffine4 => 2,
        }
    }

    /// The recipe of a stored code. Code 3 is taken by the AMD pack (int4 with group scales), which this build does
    /// not know yet.
    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|recipe| recipe.code() == code)
    }

    /// A short name, as `gravel convert --recipe` takes it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Nvfp4 => "nvfp4",
            Self::MlxAffine4 => "mlx-affine4",
        }
    }

    /// The platforms that run it, for messages.
    #[must_use]
    pub const fn platforms(self) -> &'static str {
        match self {
            Self::Nvfp4 => "NVIDIA cards and the CPU mode on Linux and Windows",
            Self::MlxAffine4 => "Apple Silicon Macs (MLX, and the CPU mode on macOS)",
        }
    }

    /// The recipe that a runtime of this build runs.
    #[must_use]
    pub const fn for_runtime(runtime: Runtime) -> Self {
        match runtime {
            Runtime::AppleGpu => Self::MlxAffine4,
            Runtime::Cpu if cfg!(target_os = "macos") => Self::MlxAffine4,
            Runtime::NvidiaCard | Runtime::Cpu => Self::Nvfp4,
        }
    }

    /// Why a runtime cannot run a pack of this recipe, or `None` if it can.
    #[must_use]
    pub fn refusal(self, runtime: Runtime) -> Option<String> {
        let wanted = Self::for_runtime(runtime);
        (wanted != self).then(|| {
            format!(
                "this pack's weights are {} ({}), which runs on {}; {} needs a pack of {} ({}); convert one with \
                 `gravel convert --recipe {}`",
                self.name(),
                self.code(),
                self.platforms(),
                runtime.describe(),
                wanted.name(),
                wanted.code(),
                wanted.name()
            )
        })
    }

    /// The pack version that holds this recipe: 2 for NVFP4 (no field, as before), 3 for the others.
    #[must_use]
    pub const fn pack_version(self) -> u32 {
        match self {
            Self::Nvfp4 => 2,
            Self::MlxAffine4 => 3,
        }
    }

    /// Bytes from one expert's blob to the next, a multiple of a page.
    #[must_use]
    pub const fn expert_stride(self) -> usize {
        match self {
            Self::Nvfp4 => 433 * PAGE,
            Self::MlxAffine4 => MlxExpert::BYTES,
        }
    }

    /// Bytes of one n-gram row in the table.
    #[must_use]
    pub const fn ngram_row_bytes(self) -> usize {
        match self {
            Self::Nvfp4 => 128,
            Self::MlxAffine4 => MLX_NGRAM_ROW_BYTES,
        }
    }

    /// N-gram rows in each page of the table; a row never straddles two pages.
    #[must_use]
    pub const fn ngram_rows_per_page(self) -> usize {
        PAGE / self.ngram_row_bytes()
    }

    /// The bytes of a table of `rows` rows: whole pages, the last one cut after its last row.
    #[must_use]
    pub const fn ngram_table_bytes(self, rows: usize) -> usize {
        let per_page = self.ngram_rows_per_page();
        (rows / per_page) * PAGE + (rows % per_page) * self.ngram_row_bytes()
    }

    /// Where row `row` starts in the table.
    #[must_use]
    pub const fn ngram_row_offset(self, row: u64) -> u64 {
        let per_page = self.ngram_rows_per_page() as u64;
        (row / per_page) * PAGE as u64 + (row % per_page) * self.ngram_row_bytes() as u64
    }
}

impl Runtime {
    /// What it is, for messages.
    #[must_use]
    pub const fn describe(self) -> &'static str {
        match self {
            Self::NvidiaCard => "an NVIDIA card",
            Self::AppleGpu => "the Mac's GPU",
            Self::Cpu if cfg!(target_os = "macos") => "the CPU mode on macOS",
            Self::Cpu => "the CPU mode",
        }
    }
}

/// Bytes of one n-gram row of [`Recipe::MlxAffine4`]: 128 four-bit codes, then two BF16 scales and two BF16 biases, one
/// of each per group of 64 values.
pub const MLX_NGRAM_ROW_BYTES: usize = 64 + 4 + 4;

/// The blob of one routed expert of [`Recipe::MlxAffine4`]: the checkpoint's bytes of the expert's slices of
/// `switch_mlp.{gate,up,down}_proj.{weight,scales,biases}`, in this order, every part starting on a page.
#[derive(Debug, Clone, Copy)]
pub struct MlxExpert;

impl MlxExpert {
    /// Values per group, each group with one scale and one bias.
    pub const GROUP: usize = 64;
    /// Codes of gate or up: `U32 [512, 2048 / 8]`.
    pub const GATE_UP_CODES: usize = EXPERT_INTERMEDIATE * HIDDEN / 2;
    /// Codes of down: `U32 [2048, 512 / 8]`.
    pub const DOWN_CODES: usize = HIDDEN * EXPERT_INTERMEDIATE / 2;
    /// Scales or biases of gate or up: `BF16 [512, 2048 / 64]`.
    pub const GATE_UP_GROUPS: usize = EXPERT_INTERMEDIATE * HIDDEN / Self::GROUP * 2;
    /// Scales or biases of down: `BF16 [2048, 512 / 64]`.
    pub const DOWN_GROUPS: usize = HIDDEN * EXPERT_INTERMEDIATE / Self::GROUP * 2;
    /// The whole blob: 432 pages.
    pub const BYTES: usize = 2 * Self::GATE_UP_CODES
        + Self::DOWN_CODES
        + 2 * (2 * Self::GATE_UP_GROUPS + Self::DOWN_GROUPS);

    /// The parts of the blob, in order, as (tensor suffix, projection, offset, bytes).
    #[must_use]
    pub fn parts() -> [(&'static str, &'static str, usize, usize); 9] {
        let mut offset = 0;
        let mut parts = [("", "", 0, 0); 9];
        let layout = [
            ("weight", "gate_proj", Self::GATE_UP_CODES),
            ("weight", "up_proj", Self::GATE_UP_CODES),
            ("weight", "down_proj", Self::DOWN_CODES),
            ("scales", "gate_proj", Self::GATE_UP_GROUPS),
            ("scales", "up_proj", Self::GATE_UP_GROUPS),
            ("scales", "down_proj", Self::DOWN_GROUPS),
            ("biases", "gate_proj", Self::GATE_UP_GROUPS),
            ("biases", "up_proj", Self::GATE_UP_GROUPS),
            ("biases", "down_proj", Self::DOWN_GROUPS),
        ];
        for (part, (suffix, projection, bytes)) in parts.iter_mut().zip(layout) {
            *part = (suffix, projection, offset, bytes);
            offset += bytes;
        }

        parts
    }
}

const _: () = {
    assert!(MlxExpert::BYTES == 432 * PAGE);
    assert!(MlxExpert::GATE_UP_GROUPS.is_multiple_of(PAGE));
    assert!(MlxExpert::DOWN_GROUPS.is_multiple_of(PAGE));
    assert!(PAGE / MLX_NGRAM_ROW_BYTES == 56);
};

#[cfg(test)]
mod tests {
    use super::{MlxExpert, Recipe, Runtime};

    mod codes {
        use super::Recipe;

        #[test]
        fn round_trip_and_leave_3_to_the_amd_pack() {
            for recipe in Recipe::ALL {
                assert_eq!(Recipe::from_code(recipe.code()), Some(recipe));
            }

            assert_eq!(Recipe::from_code(0), None);
            assert_eq!(Recipe::from_code(3), None);
        }
    }

    mod refusal {
        use super::{Recipe, Runtime};

        #[test]
        fn names_the_recipe_that_the_runtime_needs() {
            assert_eq!(Recipe::Nvfp4.refusal(Runtime::NvidiaCard), None);
            assert_eq!(Recipe::MlxAffine4.refusal(Runtime::AppleGpu), None);
            let card = Recipe::MlxAffine4.refusal(Runtime::NvidiaCard).unwrap();
            assert!(card.contains("--recipe nvfp4"), "{card}");
            let mac = Recipe::Nvfp4.refusal(Runtime::AppleGpu).unwrap();
            assert!(mac.contains("--recipe mlx-affine4"), "{mac}");
        }
    }

    mod layout {
        use super::{MlxExpert, Recipe};

        #[test]
        fn puts_every_mlx_part_on_a_page_and_fills_432_pages() {
            let parts = MlxExpert::parts();
            assert!(parts.iter().all(|(_, _, offset, _)| offset % 4096 == 0));
            let (_, _, offset, bytes) = parts[8];
            assert_eq!(offset + bytes, MlxExpert::BYTES);
            assert_eq!(Recipe::MlxAffine4.expert_stride(), 432 * 4096);
        }

        #[test]
        fn keeps_n_gram_rows_inside_pages() {
            let recipe = Recipe::MlxAffine4;
            assert_eq!(recipe.ngram_rows_per_page(), 56);
            assert_eq!(recipe.ngram_row_offset(55), 55 * 72);
            assert_eq!(recipe.ngram_row_offset(56), 4096);
            assert_eq!(recipe.ngram_table_bytes(57), 4096 + 72);
            assert_eq!(Recipe::Nvfp4.ngram_row_offset(33), 33 * 128);
            assert_eq!(Recipe::Nvfp4.ngram_table_bytes(64), 64 * 128);
        }
    }
}

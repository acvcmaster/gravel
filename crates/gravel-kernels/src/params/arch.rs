//! The parameter structs of the kernels that describe and check a kernel variant.

use super::{FieldLayout, StructLayout};

param_structs! {
    /// Where `arch_features` writes the features the variant was compiled with.
    struct ArchFeaturesParams {
        /// Receives one word: bit 0 is `GRAVEL_FP4_MMA`.
        features: u64 => "unsigned *",
    }

    /// One comparison of `emulation_check`: an emulated primitive against its instruction, over every input.
    struct EmulationCheckParams {
        /// Inputs that differ, one counter per check. See `arch::EmulationCheck`.
        counts: u64 => "unsigned long long *",
        /// The smallest input that differs, one word per check, left at `u64::MAX` if none.
        firsts: u64 => "unsigned long long *",
        /// Inputs of this check.
        inputs: u64 => "unsigned long long",
        /// The check, an index of `arch::EmulationCheck::ALL`.
        check: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }
}

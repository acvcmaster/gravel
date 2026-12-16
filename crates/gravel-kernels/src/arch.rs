//! The kernel variants of this build and the choice among them by compute capability. See
//! `docs/spec/gpu-archs.md`.
//!
//! `build.rs` compiles the units of `kernels/nvidia/common/` with each variant's `kernels/nvidia/<arch>/` and embeds
//! one cubin per variant and unit. A card runs the variant that [`Variant::for_context`] picks from the compute
//! capability its [`Context`] read once, when it was created. A card that no variant runs on is refused, with its
//! compute capability and the list.

use std::fmt;
use std::sync::OnceLock;

use gravel_sys::cuda::{Context, DeviceBuffer, Dims, Module, Vendor};

use crate::params::arch::{ArchFeaturesParams, EmulationCheckParams};
use crate::{KernelError, Result};

/// The variable that makes every card run one named variant instead of the best one, for checking the portable code
/// on a card that has a native variant. Unset in normal use.
pub const FORCE_VARIABLE: &str = "GRAVEL_KERNELS";

/// One set of sources compiled for one nvcc target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variant {
    /// The variant's name, such as `sm_120a`, usually also its nvcc target.
    pub name: &'static str,
    /// The directory under `kernels/nvidia/` that joins `common/`.
    pub sources: &'static str,
    /// The lowest compute capability the cubins run on.
    pub capability: (u32, u32),
    /// Whether the cubins run only on exactly [`Variant::capability`], as an `a` target's do.
    pub specific: bool,
    /// Whether the sources have the FP4 tensor core, which the W4A4 paths need.
    pub fp4_mma: bool,
    /// Whether the variant runs only when [`FORCE_VARIABLE`] names it: `sm_120_fp32`, the portable sources below
    /// `sm_80` built for the cards here, or AMD's `gfx11_fma`, which builds the FMA products of gfx10.3 for a gfx11
    /// card to tell a WMMA layout error from any other. Such a variant is never the best choice for a card.
    pub forced_only: bool,
    /// The oldest CUDA driver the cubins load on, as `cuDriverGetVersion` reports it: a driver of the CUDA major
    /// version that compiled them (13.0 for CUDA 13, NVIDIA's minor version compatibility), and never older than the
    /// entry points Gravel loads ([`gravel_sys::cuda::MIN_DRIVER_API`]). 0 for AMD variants.
    pub driver: u32,
    /// Whose cards it runs on. An AMD variant's capability is the one HIP reports for its gfx family: 10.3 for gfx1030
    /// to gfx1036, 11.0 and 11.5 for gfx11, 12.0 for gfx12 (`docs/spec/amd.md`).
    pub vendor: Vendor,
}

/// The cubins of one unit, one per variant of [`VARIANTS`], absent where the variant does not have the unit.
#[derive(Debug)]
pub struct KernelImage {
    /// The unit, the file name of its `.cu` without the extension.
    pub unit: &'static str,
    /// A cubin per variant, in the order of [`VARIANTS`].
    cubins: &'static [Option<&'static [u8]>],
}

include!(concat!(env!("OUT_DIR"), "/images.rs"));

impl Variant {
    /// Returns whether the cubins run on a card of this compute capability: the same, or for a variant that is
    /// not `specific`, a later minor version of the same major one.
    #[must_use]
    pub fn runs_on(&self, capability: (u32, u32)) -> bool {
        if self.specific {
            return capability == self.capability;
        }

        capability.0 == self.capability.0 && capability.1 >= self.capability.1
    }

    /// Picks the variant for a compute capability: the one [`FORCE_VARIABLE`] names if it is set, otherwise, among
    /// those not [`Variant::forced_only`], a `specific` variant before the others, then the highest minor version.
    ///
    /// # Errors
    ///
    /// Fails if no variant of this build runs on the card, or the forced one does not.
    pub fn pick(capability: (u32, u32)) -> Result<&'static Self> {
        Self::choose((capability, forced())).ok_or_else(|| KernelError::Unsupported {
            capability,
            forced: forced().map(str::to_owned),
            supported: supported(),
        })
    }

    /// Picks the variant for an AMD card, as [`Variant::pick`] does for NVIDIA's.
    ///
    /// # Errors
    ///
    /// Fails if no AMD variant of this build runs on the card, naming its gfx name.
    pub fn pick_amd((gfx, capability): (&str, (u32, u32))) -> Result<&'static Self> {
        Self::choose_for((Vendor::Amd, capability, forced())).ok_or_else(|| {
            KernelError::UnsupportedAmd {
                gfx: gfx.to_owned(),
                forced: forced().map(str::to_owned),
                supported: supported(),
            }
        })
    }

    /// The choice of [`Variant::pick`], with the forced name passed in.
    fn choose((capability, forced): ((u32, u32), Option<&str>)) -> Option<&'static Self> {
        Self::choose_for((Vendor::Nvidia, capability, forced))
    }

    /// The choice among one vendor's variants: the forced one if it runs, else, leaving out the forced-only ones, a
    /// `specific` variant before the others, then the highest minor version.
    fn choose_for(
        (vendor, capability, forced): (Vendor, (u32, u32), Option<&str>),
    ) -> Option<&'static Self> {
        let candidates = VARIANTS
            .iter()
            .filter(|variant| variant.vendor == vendor && variant.runs_on(capability))
            .filter(|variant| !variant.forced_only || forced == Some(variant.name));
        match forced {
            Some(name) => candidates
                .filter(|variant| variant.name == name)
                .max_by_key(|variant| variant.capability),
            None => candidates
                .filter(|variant| !variant.forced_only)
                .max_by_key(|variant| (variant.specific, variant.capability)),
        }
    }

    /// Picks the variant for the card of `context`, from the compute capability read when it was created.
    ///
    /// # Errors
    ///
    /// As [`Variant::pick`], or if the driver is older than [`Variant::driver`].
    pub fn for_context(context: &Context) -> Result<&'static Self> {
        match context.vendor() {
            Vendor::Nvidia => {
                let variant = Self::pick(context.compute_capability())?;
                variant.check_driver(gravel_sys::cuda::driver_version()?)?;
                Ok(variant)
            }
            Vendor::Amd => {
                let gfx = context.device().gfx_name()?.unwrap_or_default();
                Self::pick_amd((&gfx, context.compute_capability()))
            }
        }
    }

    /// Refuses a CUDA driver older than [`Variant::driver`].
    ///
    /// # Errors
    ///
    /// Fails if `found`, the driver's CUDA version, is older.
    pub fn check_driver(&self, found: u32) -> Result<()> {
        if found >= self.driver {
            return Ok(());
        }

        Err(KernelError::DriverTooOld {
            variant: self.name,
            found,
            needed: self.driver,
        })
    }

    /// The position of this variant in [`VARIANTS`].
    fn index(&self) -> Option<usize> {
        VARIANTS.iter().position(|variant| variant == self)
    }
}

impl fmt::Display for Variant {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (major, minor) = self.capability;
        if self.vendor == Vendor::Amd {
            let family = match self.capability {
                (10, 3) => "gfx1030 to gfx1036",
                (11, _) => "gfx1100 to gfx1103, gfx1150 to gfx1153",
                (12, _) => "gfx1200, gfx1201",
                _ => "",
            };
            write!(formatter, "{} (AMD {family}", self.name)?;
            if self.forced_only {
                write!(formatter, ", only when {FORCE_VARIABLE} names it")?;
            }

            if self.sources != self.name {
                write!(formatter, ", from the {} sources", self.sources)?;
            }

            return formatter.write_str(")");
        }

        let upper = if self.specific {
            String::new()
        } else {
            format!(" to {major}.x")
        };
        write!(
            formatter,
            "{} (compute capability {major}.{minor}{upper})",
            self.name
        )?;
        if self.sources != self.name.trim_end_matches('a') {
            write!(formatter, ", from the {} sources", self.sources)?;
        }

        if self.forced_only {
            write!(formatter, ", only with {FORCE_VARIABLE}")?;
        }

        Ok(())
    }
}

/// The variant named by [`FORCE_VARIABLE`], read once.
fn forced() -> Option<&'static str> {
    /// The value, read at the first pick.
    static FORCED: OnceLock<Option<String>> = OnceLock::new();
    FORCED
        .get_or_init(|| {
            std::env::var(FORCE_VARIABLE)
                .ok()
                .filter(|name| !name.is_empty())
        })
        .as_deref()
}

/// The variants of this build in words, for errors.
#[must_use]
pub fn supported() -> String {
    VARIANTS
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}

/// The variants of this build that have the FP4 tensor core, in words, for refusing the W4A4 paths elsewhere.
#[must_use]
pub fn fp4_supported() -> String {
    let list: Vec<String> = VARIANTS
        .iter()
        .filter(|variant| variant.fp4_mma)
        .map(ToString::to_string)
        .collect();
    if list.is_empty() {
        return "none in this build".to_owned();
    }

    list.join("; ")
}

/// Refuses the W4A4 paths (`--prompt-fp4`) on a card whose variant lacks the FP4 tensor core, with the card's compute
/// capability and the variants that have it. The owner's decision of 2026-12-15: no FP4 arithmetic without it, and
/// never silently off.
///
/// # Errors
///
/// Fails if the card has no variant, or its variant has no FP4 tensor core.
pub fn require_fp4(context: &Context) -> Result<()> {
    let variant = Variant::for_context(context)?;
    if variant.fp4_mma {
        return Ok(());
    }

    let (major, minor) = context.compute_capability();
    Err(KernelError::Invalid {
        kernel: "--prompt-fp4",
        reason: format!(
            "W4A4 needs the FP4 tensor core, and this card (compute capability {major}.{minor}, kernels {}) has none; \
             the variants with it are: {}",
            variant.name,
            fp4_supported()
        ),
    })
}

impl KernelImage {
    /// Returns the cubin for the card of `context`.
    ///
    /// # Errors
    ///
    /// Fails if no variant runs on the card, or the variant that does lacks this unit.
    pub fn cubin(&self, context: &Context) -> Result<&'static [u8]> {
        let variant = Variant::for_context(context)?;
        variant
            .index()
            .and_then(|index| self.cubins.get(index).copied().flatten())
            .ok_or(KernelError::MissingUnit {
                unit: self.unit,
                variant: variant.name,
            })
    }

    /// Loads the cubin for the card of `context`.
    ///
    /// # Errors
    ///
    /// As [`KernelImage::cubin`], or if the driver rejects the cubin.
    pub fn load(&self, context: &Context) -> Result<Module> {
        Ok(Module::load(context, self.cubin(context)?)?)
    }
}

/// The rate of the wall clock that AMD kernels time their waits with (`amd_memory.cuh`), in kHz.
pub const AMD_WALL_CLOCK_KHZ: u32 = 100_000;

/// Checks what an AMD card must have beyond a variant: the 100 MHz wall clock that the kernels' time limits assume. Does
/// nothing on an NVIDIA card.
///
/// # Errors
///
/// Fails if the card's wall clock runs at another rate, with the rate.
pub fn check_card(context: &Context) -> Result<()> {
    match context.device().wall_clock_khz()? {
        Some(rate) if rate != AMD_WALL_CLOCK_KHZ => Err(KernelError::Invalid {
            kernel: "wall clock",
            reason: format!(
                "this AMD card's wall clock runs at {rate} kHz, and the kernels' time limits assume {AMD_WALL_CLOCK_KHZ} kHz"
            ),
        }),
        _ => Ok(()),
    }
}

/// Runs `arch_features` and returns its word: bit 0 is the FP4 tensor core. A test compares it with
/// [`Variant::fp4_mma`].
///
/// # Errors
///
/// Fails if the module does not load or the driver refuses.
pub fn compiled_features(context: &Context) -> Result<u32> {
    let module = ARCH.load(context)?;
    let function = module.function("arch_features")?;
    let stream = context.stream()?;
    let out = context.alloc(size_of::<u32>())?;
    let params = ArchFeaturesParams {
        features: out.ptr().0,
    };
    let dims = Dims {
        blocks: 1,
        threads: 32,
        shared_bytes: 0,
    };
    stream.launch((&function, dims, &params))?;
    stream.sync()?;
    let mut word = [0u32];
    out.read((0, word.as_mut_slice()))?;
    Ok(word[0])
}

/// One comparison of an emulated primitive with its instruction, as `emulation_check.cu` runs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmulationCheck {
    /// What is compared.
    pub name: &'static str,
    /// Inputs: every input of the primitive.
    pub inputs: u64,
}

impl EmulationCheck {
    /// Every check, in the order of `agrees` in `emulation_check.cu`.
    pub const ALL: [Self; 9] = [
        Self {
            name: "E2M1 pair to FP16",
            inputs: 1 << 8,
        },
        Self {
            name: "E2M1 pair to BF16",
            inputs: 1 << 8,
        },
        Self {
            name: "E4M3 pair to FP16",
            inputs: 1 << 16,
        },
        Self {
            name: "E4M3 pair to BF16",
            inputs: 1 << 16,
        },
        Self {
            name: "BF16 pair add",
            inputs: 1 << 32,
        },
        Self {
            name: "BF16 pair multiply",
            inputs: 1 << 32,
        },
        Self {
            name: "FP32 to BF16 in integer arithmetic (below sm_80)",
            inputs: 1 << 32,
        },
        Self {
            name: "BF16 pair add through FP32 (below sm_80)",
            inputs: 1 << 32,
        },
        Self {
            name: "BF16 pair multiply through FP32 (below sm_80)",
            inputs: 1 << 32,
        },
    ];
}

/// What one check found: the inputs that differ and the smallest of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmulationResult {
    /// The check.
    pub check: EmulationCheck,
    /// Inputs where the emulated form gave other bits.
    pub differ: u64,
    /// The smallest such input, if any.
    pub first: Option<u64>,
}

/// Runs every [`EmulationCheck`] on a card whose variant has the `emulation_check` unit (`sm_120a`).
///
/// # Errors
///
/// Fails if the variant lacks the unit or the driver refuses.
pub fn emulation_check(context: &Context) -> Result<Vec<EmulationResult>> {
    let module = EMULATION_CHECK.load(context)?;
    let function = module.function("emulation_check")?;
    let stream = context.stream()?;
    let words = EmulationCheck::ALL.len();
    let counts = context.alloc(words * size_of::<u64>())?;
    let firsts = context.alloc(words * size_of::<u64>())?;
    counts.write((0, vec![0u64; words].as_slice()))?;
    firsts.write((0, vec![u64::MAX; words].as_slice()))?;
    let blocks = context.device().sm_count()?.max(1) * 8;
    for (check, entry) in (0u32..).zip(EmulationCheck::ALL) {
        let params = EmulationCheckParams {
            counts: counts.ptr().0,
            firsts: firsts.ptr().0,
            inputs: entry.inputs,
            check,
            reserved: 0,
        };
        let dims = Dims {
            blocks,
            threads: 256,
            shared_bytes: 0,
        };
        stream.launch((&function, dims, &params))?;
    }

    stream.sync()?;
    let read = |buffer: &DeviceBuffer| -> Result<Vec<u64>> {
        let mut out = vec![0u64; words];
        buffer.read((0, out.as_mut_slice()))?;
        Ok(out)
    };
    let (counts, firsts) = (read(&counts)?, read(&firsts)?);
    Ok(EmulationCheck::ALL
        .iter()
        .zip(counts.iter().zip(&firsts))
        .map(|(&check, (&differ, &first))| EmulationResult {
            check,
            differ,
            first: (first != u64::MAX).then_some(first),
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The variant of this build with that name, if it was built.
    fn built(name: &str) -> Option<&'static Variant> {
        VARIANTS.iter().find(|variant| variant.name == name)
    }

    mod runs_on {
        use super::*;

        #[test]
        fn a_specific_variant_runs_only_on_its_own_capability() {
            let variant = Variant {
                name: "sm_120a",
                sources: "sm_120",
                capability: (12, 0),
                specific: true,
                fp4_mma: true,
                forced_only: false,
                driver: 13_000,
                vendor: Vendor::Nvidia,
            };
            assert!(variant.runs_on((12, 0)));
            assert!(!variant.runs_on((12, 1)));
            assert!(!variant.runs_on((10, 0)));
        }

        #[test]
        fn a_plain_variant_runs_on_later_minors_of_its_major_only() {
            let variant = Variant {
                name: "sm_80",
                sources: "sm_80",
                capability: (8, 0),
                specific: false,
                fp4_mma: false,
                forced_only: false,
                driver: 13_000,
                vendor: Vendor::Nvidia,
            };
            assert!(variant.runs_on((8, 0)));
            assert!(variant.runs_on((8, 6)));
            assert!(variant.runs_on((8, 9)));
            assert!(!variant.runs_on((7, 5)));
            assert!(!variant.runs_on((9, 0)));
        }
    }

    mod choose {
        use super::*;

        #[test]
        fn blackwell_takes_the_specific_variant_before_the_portable_one() {
            if let Some(native) = built("sm_120a") {
                assert_eq!(Variant::choose(((12, 0), None)), Some(native));
            }

            if let Some(portable) = built("sm_120") {
                assert_eq!(Variant::choose(((12, 1), None)), Some(portable));
                assert_eq!(Variant::choose(((12, 0), Some("sm_120"))), Some(portable));
            }
        }

        #[test]
        fn ampere_and_ada_take_the_highest_minor_that_runs() {
            if let (Some(floor), Some(ada)) = (built("sm_80"), built("sm_89")) {
                assert_eq!(Variant::choose(((8, 6), None)), Some(floor));
                assert_eq!(Variant::choose(((8, 9), None)), Some(ada));
                assert_eq!(Variant::choose(((8, 9), Some("sm_80"))), Some(floor));
            }
        }

        #[test]
        fn pascal_volta_and_turing_take_the_portable_variants() {
            if let (Some(pascal), Some(volta)) = (built("sm_60"), built("sm_70")) {
                assert_eq!(Variant::choose(((6, 0), None)), Some(pascal));
                assert_eq!(Variant::choose(((6, 1), None)), Some(pascal));
                assert_eq!(Variant::choose(((7, 0), None)), Some(volta));
                assert_eq!(Variant::choose(((7, 2), None)), Some(volta));
            }

            if let Some(turing) = built("sm_75") {
                assert_eq!(Variant::choose(((7, 5), None)), Some(turing));
            }
        }

        #[test]
        fn the_coverage_variant_runs_only_when_forced() {
            if let Some(coverage) = built("sm_120_fp32") {
                assert!(coverage.forced_only);
                assert_ne!(Variant::choose(((12, 0), None)), Some(coverage));
                assert_ne!(Variant::choose(((12, 1), None)), Some(coverage));
                assert_eq!(
                    Variant::choose(((12, 0), Some("sm_120_fp32"))),
                    Some(coverage)
                );
                assert_eq!(Variant::choose(((7, 5), Some("sm_120_fp32"))), None);
            }

            assert_eq!(
                VARIANTS
                    .iter()
                    .filter(|variant| variant.vendor == Vendor::Nvidia && variant.forced_only)
                    .map(|variant| variant.name)
                    .collect::<Vec<_>>(),
                built("sm_120_fp32")
                    .map(|variant| variant.name)
                    .into_iter()
                    .collect::<Vec<_>>()
            );
        }

        #[test]
        fn amd_families_take_their_variant_and_never_an_nvidia_one() {
            if let Some(rdna2) = built("gfx10_3") {
                assert_eq!(
                    Variant::choose_for((Vendor::Amd, (10, 3), None)),
                    Some(rdna2)
                );
            }

            if let Some(rdna3) = built("gfx11") {
                assert_eq!(
                    Variant::choose_for((Vendor::Amd, (11, 0), None)),
                    Some(rdna3)
                );
                assert_eq!(
                    Variant::choose_for((Vendor::Amd, (11, 5), None)),
                    Some(rdna3)
                );
            }

            if let Some(fma) = built("gfx11_fma") {
                assert_eq!(
                    Variant::choose_for((Vendor::Amd, (11, 0), Some("gfx11_fma"))),
                    Some(fma)
                );
            }

            if let Some(rdna4) = built("gfx12") {
                assert_eq!(
                    Variant::choose_for((Vendor::Amd, (12, 0), None)),
                    Some(rdna4)
                );
            }

            assert_eq!(Variant::choose_for((Vendor::Amd, (10, 1), None)), None);
            assert_eq!(Variant::choose_for((Vendor::Amd, (9, 0), None)), None);
            assert!(
                Variant::choose(((12, 0), None))
                    .is_none_or(|variant| variant.vendor == Vendor::Nvidia)
            );
        }

        #[test]
        fn cards_without_a_variant_get_none() {
            assert_eq!(Variant::choose(((5, 2), None)), None);
            assert_eq!(Variant::choose(((3, 7), None)), None);
            assert_eq!(Variant::choose(((11, 0), None)), None);
            assert_eq!(Variant::choose(((12, 0), Some("sm_90"))), None);
        }
    }

    mod check_driver {
        use super::*;

        #[test]
        fn cuda_12_variants_need_12_8_and_cuda_13_ones_13_0() {
            for variant in VARIANTS
                .iter()
                .filter(|variant| variant.vendor == Vendor::Nvidia)
            {
                let needed = match variant.name {
                    "sm_60" | "sm_70" => 12_080,
                    _ => 13_000,
                };
                assert_eq!(variant.driver, needed, "{}", variant.name);
                assert!(variant.driver >= gravel_sys::cuda::MIN_DRIVER_API);
                assert!(variant.check_driver(needed).is_ok());
                let error = variant.check_driver(needed - 10).unwrap_err();
                assert!(matches!(error, KernelError::DriverTooOld { .. }));
                assert!(error.to_string().contains(variant.name), "{error}");
            }
        }
    }

    mod amd_code_objects {
        use super::*;

        /// Every unit, as `images.rs` lists them.
        fn units() -> Vec<&'static KernelImage> {
            vec![&ARCH, &DENSE, &GDN, &HEAD, &QSA_SELECT]
        }

        #[test]
        fn every_amd_code_object_names_its_kernels_parameter_sizes() {
            for image in units() {
                for (variant, object) in VARIANTS.iter().zip(image.cubins) {
                    let Some(object) = object.filter(|_| variant.vendor == Vendor::Amd) else {
                        continue;
                    };
                    let sizes =
                        gravel_sys::code_object::parameter_sizes(object).unwrap_or_else(|| {
                            panic!(
                                "{} of {} has no readable metadata",
                                image.unit, variant.name
                            )
                        });
                    assert!(!sizes.is_empty(), "{} of {}", image.unit, variant.name);
                    assert!(sizes.values().all(|&bytes| bytes > 0), "{sizes:?}");
                }
            }
        }

        #[test]
        fn the_arch_unit_takes_the_size_of_its_parameter_struct() {
            for (variant, object) in VARIANTS.iter().zip(ARCH.cubins) {
                if let Some(object) = object.filter(|_| variant.vendor == Vendor::Amd) {
                    let sizes = gravel_sys::code_object::parameter_sizes(object).unwrap();
                    assert_eq!(
                        sizes.get("arch_features"),
                        Some(&size_of::<ArchFeaturesParams>())
                    );
                }
            }
        }
    }

    mod supported {
        use super::*;

        #[test]
        fn lists_every_variant_with_its_capabilities() {
            let text = supported();
            for variant in VARIANTS {
                assert!(text.contains(variant.name), "{text}");
            }

            if built("sm_120").is_some() {
                assert!(
                    text.contains(
                        "sm_120 (compute capability 12.0 to 12.x), from the sm_80 sources"
                    ),
                    "{text}"
                );
            }

            if built("sm_70").is_some() {
                assert!(
                    text.contains("sm_70 (compute capability 7.0 to 7.x), from the sm_60 sources"),
                    "{text}"
                );
            }
        }
    }

    mod variants {
        use super::*;

        #[test]
        fn a_default_build_has_every_architecture() {
            if cfg!(target_os = "macos") {
                // No NVIDIA kernels are built for macOS (`docs/spec/macos.md`).
                assert_eq!(VARIANTS.len(), 0);
                return;
            }

            if option_env!("GRAVEL_CUDA_ARCHS").is_some() {
                return;
            }

            let names: Vec<&str> = VARIANTS
                .iter()
                .filter(|variant| variant.vendor == Vendor::Nvidia)
                .map(|variant| variant.name)
                .collect();
            assert_eq!(
                names,
                [
                    "sm_60",
                    "sm_70",
                    "sm_75",
                    "sm_80",
                    "sm_89",
                    "sm_90",
                    "sm_100",
                    "sm_120a",
                    "sm_120",
                    "sm_120_fp32"
                ]
            );
            let fp4: Vec<&str> = VARIANTS
                .iter()
                .filter(|variant| variant.fp4_mma)
                .map(|variant| variant.name)
                .collect();
            assert_eq!(fp4, ["sm_120a"]);
        }
    }

    mod kernel_image {
        use super::*;

        #[test]
        fn every_image_has_one_entry_per_variant_and_common_units_have_all() {
            for image in [&MOE, &MOE_WIDE, &EXPERT_TILED, &ARCH] {
                assert_eq!(image.cubins.len(), VARIANTS.len(), "{}", image.unit);
                assert!(image.cubins.iter().all(Option::is_some), "{}", image.unit);
            }

            assert_eq!(LIMIT_PROBE.cubins.len(), VARIANTS.len());
            for (variant, cubin) in VARIANTS.iter().zip(LIMIT_PROBE.cubins) {
                assert_eq!(
                    cubin.is_some(),
                    variant.name == "sm_120a",
                    "{}",
                    variant.name
                );
            }
        }
    }
}

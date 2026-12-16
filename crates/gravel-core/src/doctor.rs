//! Checks what the engine needs before it loads: the cards, the kernels, the pack, its drive, the RAM and the CPU.
//!
//! Every check uses the engine's own code and numbers where it has some, so that a machine that passes also loads.
//! Nothing is changed: a card gets a context and the kernels for a moment, and the rest is only read.

mod cpu;
mod suggest;

use std::path::Path;

use gravel_cpu::{ChoiceError, CpuChoice, KernelVariant, Topology};
use gravel_kernels::arch::Variant;
use gravel_metrics::units;
use gravel_model::geometry::EXPERTS_TOTAL;
use gravel_model::pack::{Pack, SectionKind};
use gravel_sys::cuda::{Device, device_count, driver_version};
use gravel_sys::direct_io::{DirectIoError, PAGE_SIZE, ensure_not_rotational};
use gravel_sys::nvml::Nvml;
use gravel_sys::pinned::{available_kib, locked_limit};

use crate::backend::PeerOptions;
use crate::decode::{DecodeError, EngineConfig, open_card, plan_cards, probe_card};
use crate::experts::store::ExpertShare;
use crate::ngram::{NgramConfig, TABLE_BYTES, TablePlace};
use crate::ram::{RamPlan, RamRequest};

pub use cpu::{CpuCheck, CpuSetup, CpuSuggestion, examine_cpu};
pub use suggest::{Asked, CardFacts, Choice, Suggestion, Wish, format_name};

/// What a check found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// The engine can use it.
    Good,
    /// Worth knowing, but not in the engine's way.
    Note,
    /// The engine cannot run like this.
    Bad,
}

/// One line of the report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finding {
    /// What was checked, in a word or two.
    pub subject: String,
    /// The outcome.
    pub verdict: Verdict,
    /// The numbers, or what is wrong.
    pub detail: String,
}

/// What to check.
#[derive(Clone, Copy, Debug)]
pub struct DoctorRequest<'a> {
    /// The pack, if there is one yet.
    pub pack: Option<&'a Path>,
    /// Whether to read the whole pack, about 48 GB, and compare every checksum.
    pub checksums: bool,
    /// What the engine would take of the RAM.
    pub ram: RamRequest,
    /// The configuration that should work. Without a card in it, all of them are looked at and one has to.
    pub wish: Wish<'a>,
}

/// Where findings go, as soon as they are known.
pub type Report<'a> = &'a mut dyn FnMut(Finding);

/// Makes a finding from a check that gives its numbers or fails.
fn judge<E: std::fmt::Display>((subject, result): (&str, Result<String, E>)) -> Finding {
    let (verdict, detail) = match result {
        Ok(detail) => (Verdict::Good, detail),
        Err(error) => (Verdict::Bad, error.to_string()),
    };
    Finding {
        subject: subject.to_owned(),
        verdict,
        detail,
    }
}

/// Looks at everything, and picks a configuration that loads. A failed check does not keep the others from running.
pub fn examine(request: &DoctorRequest<'_>, report: Report<'_>) -> Suggestion {
    let mut fix = Vec::new();
    let mut needed = |finding: Finding| {
        if finding.verdict == Verdict::Bad {
            fix.push(format!("{}: {}", finding.subject, finding.detail));
        }

        report(finding);
    };
    let available = available_kib() * 1024;
    needed(judge(("cpu layout", cpu_layout(&request.wish.base.cpus))));
    needed(judge(("cpu kernels", cpu_kernels())));
    let fitted = RamPlan::fit((&request.ram, available));
    let cached = fitted
        .as_ref()
        .is_ok_and(|plan| plan.share != ExpertShare::All);
    needed(judge(("ram", ram((&request.ram, available)))));
    needed(table((&request.ram, available)));
    let ngram = request.ram.ngram;
    if ngram.table == TablePlace::Ssd {
        needed(judge((
            "memlock limit",
            memlock((ngram.queue_depth * PAGE_SIZE, locked_limit())),
        )));
    }

    match request.pack {
        Some(path) => pack((path, request.checksums, ngram.table, cached), &mut needed),
        None => needed(Finding {
            subject: "pack".to_owned(),
            verdict: Verdict::Note,
            detail: "not checked: give one with --pack".to_owned(),
        }),
    }

    let driver = driver();
    let works = driver.is_ok();
    needed(judge(("driver", driver)));
    if works && let Some(peer) = request.wish.peer {
        let subject = format!("second card {}", peer.card);
        needed(judge((&subject, second_card((peer, &request.wish)))));
    }

    let cards = if works {
        cards(&request.wish, report)
    } else {
        Vec::new()
    };
    suggest::suggest((&cards, &request.wish, fix))
}

/// Where the engine's threads would run.
fn cpu_layout(cpus: &CpuChoice) -> Result<String, ChoiceError> {
    let engine = cpus.resolve()?;
    Ok(format!(
        "windows and missed experts on CPUs {:?}, swaps on {:?}, CPUs {:?} are left to the system",
        engine.pool,
        engine.swap,
        Topology::detect()?.reserved
    ))
}

/// Whether the CPU can run experts.
fn cpu_kernels() -> Result<String, &'static str> {
    if !KernelVariant::BASELINE.is_supported() {
        return Err(if cfg!(target_arch = "x86_64") {
            "this CPU lacks AVX2, FMA or F16C, which missed experts need"
        } else {
            "this CPU lacks NEON, which missed experts need"
        });
    }

    if KernelVariant::AvxVnni.is_supported() {
        return Ok("AVX2 with AVX-VNNI".to_owned());
    }

    Ok(if cfg!(target_arch = "x86_64") {
        "AVX2"
    } else {
        "NEON"
    }
    .to_owned())
}

/// Whether the RAM holds what the engine takes, and leaves something, and how many experts `--expert-ram` puts in it.
fn ram((request, available): (&RamRequest, u64)) -> Result<String, String> {
    let plan = RamPlan::fit((request, available)).map_err(|error| error.to_string())?;
    let others = [
        (plan.table, "the n-gram table"),
        (plan.cache, "the larger n-gram cache"),
        (plan.images, "what images may hold"),
    ];
    let others: Vec<String> = others
        .iter()
        .filter(|(bytes, _)| *bytes > 0)
        .map(|(bytes, what)| format!(", {what} takes {}", units::bytes(*bytes)))
        .collect();
    let others = others.concat();
    let experts = match plan.share {
        ExpertShare::All => format!(
            "all {} experts are in RAM",
            units::count(plan.experts as u64)
        ),
        ExpertShare::Cached(places) => format!(
            "{} of the {} experts are in RAM ({}), the rest are read from the SSD; the least that runs needs {}",
            units::count(places as u64),
            units::count(plan.experts as u64),
            units::bytes(ExpertShare::Cached(places).bytes(0) as u64),
            units::bytes(plan.least().needed())
        ),
    };
    Ok(format!(
        "{} are available, {experts}, the engine pins {}{others} and leaves {} free",
        units::bytes(available),
        units::bytes(plan.pinned()),
        units::bytes(plan.keep_free)
    ))
}

/// Where the n-gram table is, and whether it could be in RAM if it is not. [`ram`] judges whether it fits.
fn table((request, available): (&RamRequest, u64)) -> Finding {
    let ngram = request.ngram;
    let size = units::bytes(TABLE_BYTES as u64);
    let detail = match ngram.table {
        TablePlace::Ram => format!("in RAM, {size}, so no rows are read from the drive"),
        TablePlace::Ssd => {
            let in_ram = RamPlan::new(&RamRequest {
                ngram: NgramConfig {
                    table: TablePlace::Ram,
                    ..ngram
                },
                ..*request
            });
            let fits = if in_ram.check_against(available).is_ok() {
                "which would fit"
            } else {
                "which does not fit"
            };
            format!("on the drive of the pack. --ngram-table ram would take {size} of RAM, {fits}")
        }
    };
    Finding {
        subject: "n-gram table".to_owned(),
        verdict: Verdict::Note,
        detail,
    }
}

/// Whether the n-gram reads may register their buffers. The driver pins the experts itself, and they do not count
/// against the limit.
fn memlock((needed, limit): (usize, u64)) -> Result<String, String> {
    let needed = needed as u64;
    let limit_text = match limit {
        u64::MAX => "unlimited".to_owned(),
        _ => format!("{} KiB", limit / 1024),
    };
    let numbers = format!(
        "{limit_text}, the buffers of the n-gram reads take {} KiB",
        needed / 1024
    );
    if needed > limit {
        return Err(format!(
            "too low: {numbers}. Raise it with `ulimit -l` or in limits.conf"
        ));
    }

    Ok(numbers)
}

/// Looks at the cards, and returns those that the kernels load on.
fn cards(wish: &Wish<'_>, report: Report<'_>) -> Vec<CardFacts> {
    let mut found = Vec::new();
    let mut look = |ordinal| {
        let facts = card(ordinal);
        let result = facts.as_ref().map_err(Clone::clone);
        let finding = judge((
            &format!("card {ordinal}"),
            result.and_then(|facts| fits((facts, wish))),
        ));
        found.extend(facts);
        finding
    };
    if let Some(ordinal) = wish.card {
        report(look(ordinal));
        return found;
    }

    let count = match device_count() {
        Ok(count) => count,
        Err(error) => {
            report(judge(("cards", Err(error))));
            return found;
        }
    };
    let mut usable = Vec::new();
    for ordinal in 0..count {
        let mut finding = look(ordinal);
        // Another card may do.
        match finding.verdict {
            Verdict::Bad => finding.verdict = Verdict::Note,
            _ => usable.push(ordinal),
        }

        report(finding);
    }

    let verdict = if usable.is_empty() {
        Err("none of them can run the model like this".to_owned())
    } else {
        Ok(format!(
            "{} of {count} can run the model like this",
            usable.len()
        ))
    };
    report(judge(("cards", verdict)));
    found
}

/// The versions of the driver: NVIDIA's, else AMD's HIP runtime on a machine without NVIDIA's driver.
fn driver() -> Result<String, DecodeError> {
    let cuda = match driver_version() {
        Ok(cuda) => cuda,
        Err(error) => {
            let Ok(hip) = gravel_sys::cuda::hip_version() else {
                return Err(error.into());
            };
            return Ok(format!(
                "HIP runtime {}.{}.{}",
                hip / 10_000_000,
                hip / 100_000 % 100,
                hip % 100_000
            ));
        }
    };
    let driver = Nvml::init()?.driver_version()?;
    Ok(format!(
        "{driver}, with CUDA {}.{}",
        cuda / 1000,
        cuda % 1000 / 10
    ))
}

/// The driver and the cards, in one line.
///
/// # Errors
///
/// Fails if the driver does.
pub fn describe_machine() -> Result<String, DecodeError> {
    let cards = (0..device_count()?)
        .map(|ordinal| {
            let device = Device::get(ordinal)?;
            Ok(match device.gfx_name()? {
                Some(gfx) => format!("{ordinal}: {} ({gfx})", device.name()?),
                None => format!("{ordinal}: {}", device.name()?),
            })
        })
        .collect::<Result<Vec<_>, DecodeError>>()?;
    Ok(format!("driver {}, {}", driver()?, cards.join(", ")))
}

/// What a card is like, if it has the right architecture and loads the kernels.
fn card(ordinal: u32) -> Result<CardFacts, String> {
    let text = |error: DecodeError| error.to_string();
    let read = |ordinal| -> Result<_, DecodeError> {
        let device = Device::get(ordinal)?;
        Ok((device, device.name()?, device.compute_capability()?))
    };
    let (device, name, found) = read(ordinal).map_err(text)?;
    let gfx = device.gfx_name().map_err(|error| text(error.into()))?;
    match &gfx {
        Some(gfx) => Variant::pick_amd((gfx, found)).map(|_| ()),
        None => Variant::pick(found).and_then(|variant| {
            let version = driver_version()?;
            variant.check_driver(version)
        }),
    }
    .map_err(|error| format!("{name}: {error}"))?;

    let rest = || -> Result<_, DecodeError> {
        Ok((
            device.bus_width()?,
            device.sm_count()?,
            probe_card(&open_card(ordinal)?)?,
        ))
    };
    let (bus_width, sms, free) = rest().map_err(|error| format!("{name}: {error}"))?;
    Ok(CardFacts {
        ordinal,
        name,
        bus_width,
        sms,
        free,
    })
}

/// Whether a second card can run the experts that it would get.
fn second_card((peer, wish): (&PeerOptions, &Wish<'_>)) -> Result<String, String> {
    let facts = card(peer.card)?;
    let plan = || -> Result<_, DecodeError> {
        let config = EngineConfig {
            context: wish.context.value,
            format: wish.format.value,
            peer: Some(peer.open()?),
            ..wish.base.clone()
        };
        Ok(plan_cards((&open_card(wish.card.unwrap_or(0))?, &config))?.1)
    };
    let placement = plan().map_err(|error| format!("{}: {error}", facts.name))?;
    let held = placement.map_or(0, |placement| placement.peer);
    Ok(format!(
        "{}, the kernels load, {} are free, and it would hold {held} of {EXPERTS_TOTAL} experts",
        facts.name,
        units::bytes(facts.free as u64)
    ))
}

/// Whether a card holds the wanted configuration.
fn fits((facts, wish): (&CardFacts, &Wish<'_>)) -> Result<String, String> {
    let (context, format) = (wish.context.value, wish.format.value);
    let experts = suggest::experts((facts.free, context, format), wish.base)
        .map_err(|error| format!("{}: {error}", facts.name))?;
    Ok(format!(
        "{}, the kernels load, {} are free, which holds {experts} of {EXPERTS_TOTAL} experts with {} weights and a \
         context of {context} tokens",
        facts.name,
        units::bytes(facts.free as u64),
        format_name(format)
    ))
}

/// Judges the drive of the pack. While text is generated, only n-gram rows are read from it, so with the table in RAM any
/// drive will do.
fn drive((checked, table, cached): (Result<(), DirectIoError>, TablePlace, bool)) -> Finding {
    let mut finding = judge((
        "drive of the pack",
        checked.map(|()| "not rotational".to_owned()),
    ));
    if finding.verdict == Verdict::Bad && cached {
        finding.detail = format!(
            "{}. Not all experts fit in RAM, and the rest would be read from it while the model runs",
            finding.detail
        );
        return finding;
    }

    if finding.verdict == Verdict::Bad && table == TablePlace::Ram {
        finding.verdict = Verdict::Note;
        finding.detail = format!(
            "{}. The table would be in RAM here, so the drive will do, but the start is slow",
            finding.detail
        );
    }

    finding
}

/// Looks at the pack and at the drive it is on.
fn pack((path, checksums, table, cached): (&Path, bool, TablePlace, bool), report: Report<'_>) {
    report(drive((ensure_not_rotational(path), table, cached)));
    let pack = match Pack::open(path) {
        Ok(pack) => pack,
        Err(error) => {
            report(judge(("pack", Err(error))));
            return;
        }
    };
    let bytes = pack.sections().iter().map(|section| section.length).sum();
    report(judge::<&str>((
        "pack",
        Ok(format!(
            "the header and the directory are valid, {}, format version {}, the model {} of {}",
            units::bytes(bytes),
            pack.version(),
            pack.model_name().id(),
            pack.model_name().owned_by()
        )),
    )));
    if pack.recipe() != gravel_model::recipe::Recipe::Nvfp4 {
        report(Finding {
            subject: "pack weights".to_owned(),
            verdict: Verdict::Note,
            detail: format!(
                "{}, which runs on {}",
                pack.recipe().name(),
                pack.recipe().platforms()
            ),
        });
    }

    if !checksums {
        report(Finding {
            subject: "pack contents".to_owned(),
            verdict: Verdict::Note,
            detail: "not read: compare every checksum with --checksums".to_owned(),
        });
        return;
    }

    for section in pack.sections() {
        let result = pack
            .verify_section(section)
            .map(|()| format!("{} match their checksum", units::bytes(section.length)));
        report(judge((section_name(section.kind), result)));
    }
}

/// What a section holds, for display.
fn section_name(kind: SectionKind) -> &'static str {
    match kind {
        SectionKind::Experts => "experts",
        SectionKind::NgramTable => "n-gram table",
        SectionKind::NgramScale => "n-gram scale",
        SectionKind::Dense => "dense weights",
        SectionKind::Mtp => "mtp",
        SectionKind::Vision => "vision",
        SectionKind::Dflash => "dflash",
        SectionKind::Blobs => "tokenizer files",
        SectionKind::Directory => "directory",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ram::ExpertRam;

    /// What one slot takes by default.
    const REQUEST: RamRequest = RamRequest {
        experts: ExpertRam::Auto,
        layers: 40,
        snapshots: 4,
        ngram: NgramConfig::DEFAULT,
        drafter: 0,
        images: 0,
        keep_free: 2 << 30,
    };

    mod ram {
        use super::*;

        #[test]
        fn counts_what_has_to_stay_free() {
            let request = RamRequest {
                experts: ExpertRam::All,
                ..REQUEST
            };
            let needed = RamPlan::new(&request).needed();
            let fits = ram((&request, needed)).unwrap();
            assert!(!fits.contains("n-gram"), "{fits}");
            assert!(fits.contains("all 10,240 experts are in RAM"), "{fits}");
            let error = ram((&request, needed - 1)).unwrap_err();
            assert!(
                error.contains("1 B short") && error.contains("2.0 GiB that must stay free"),
                "{error}"
            );
        }

        #[test]
        fn says_how_many_experts_auto_puts_in_ram() {
            let detail = ram((&REQUEST, 12 << 30)).unwrap();
            assert!(
                detail.contains("of the 10,240 experts are in RAM")
                    && detail.contains("the least that runs needs"),
                "{detail}"
            );
        }

        #[test]
        fn counts_a_table_in_ram() {
            let mut request = RamRequest {
                experts: ExpertRam::All,
                ..REQUEST
            };
            let plan = RamPlan::new(&request);
            let on_ssd = plan.needed();
            assert!(ram((&request, on_ssd)).is_ok());
            request.ngram.table = TablePlace::Ram;
            let error = ram((&request, on_ssd)).unwrap_err();
            assert!(error.contains("19.1 GiB for the n-gram table"), "{error}");
        }
    }

    mod table {
        use super::*;

        #[test]
        fn says_whether_the_ram_would_hold_it() {
            let detail = |available| table((&REQUEST, available)).detail;
            assert!(detail(64 << 30).contains("which would fit"));
            assert!(detail(32 << 30).contains("which does not fit"));
        }

        #[test]
        fn needs_no_more_advice_in_ram() {
            let mut request = REQUEST;
            request.ngram.table = TablePlace::Ram;
            let detail = table((&request, 0)).detail;
            assert!(detail.starts_with("in RAM, 19.1 GiB"), "{detail}");
        }
    }

    mod drive {
        use super::*;

        #[test]
        fn may_be_rotational_only_if_the_table_is_in_ram() {
            let judged = |table: (TablePlace, bool)| {
                let rotational = DirectIoError::Rotational {
                    path: "p".into(),
                    device: "sda".to_owned(),
                };
                drive((Err(rotational), table.0, table.1)).verdict
            };
            assert_eq!(judged((TablePlace::Ssd, false)), Verdict::Bad);
            assert_eq!(judged((TablePlace::Ram, false)), Verdict::Note);
            assert_eq!(judged((TablePlace::Ram, true)), Verdict::Bad);
            assert_eq!(
                drive((Ok(()), TablePlace::Ram, false)).verdict,
                Verdict::Good
            );
        }
    }

    mod memlock {
        use super::*;

        #[test]
        fn compares_the_limit_with_the_buffers() {
            assert!(memlock((1 << 20, 1 << 20)).is_ok());
            assert!(
                memlock((1 << 20, u64::MAX))
                    .unwrap()
                    .starts_with("unlimited")
            );
            let error = memlock((1 << 20, 64 << 10)).unwrap_err();
            assert!(
                error.contains("64 KiB") && error.contains("1024 KiB"),
                "{error}"
            );
        }
    }

    mod pack {
        use super::*;

        #[test]
        fn reports_a_file_that_is_not_a_pack() {
            // In the build directory, because a temporary directory in RAM has no disk to check.
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
            let mut findings = Vec::new();
            pack((&path, true, TablePlace::Ssd, false), &mut |finding| {
                findings.push(finding);
            });
            let last = findings.last().unwrap();
            assert_eq!(
                (last.subject.as_str(), last.verdict),
                ("pack", Verdict::Bad)
            );
            assert_eq!(findings.len(), 2, "{findings:?}");
        }
    }
}

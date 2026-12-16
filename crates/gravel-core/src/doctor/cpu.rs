//! Whether the CPU mode, `--gpu none`, loads on this machine, and with which dense format.

use std::path::Path;

use gravel_cpu::{KernelVariant, Topology};
use gravel_kernels::dense::WeightFormat;
use gravel_metrics::units;
use gravel_sys::pinned::available_kib;

use super::{Finding, Report, Verdict, format_name, judge, pack};
use crate::backend::CardOptions;
use crate::cpu::{CpuError, CpuPlan, request};
use crate::decode::EngineConfig;
use crate::experts::store::ExpertShare;
use gravel_model::geometry::EXPERTS_TOTAL;

/// What to check.
#[derive(Clone, Copy, Debug)]
pub struct CpuCheck<'a> {
    /// The engine as the settings make it, without a card.
    pub options: &'a CardOptions,
    /// Whether the user chose the dense format.
    pub format_fixed: bool,
    /// The pack to check as well, and whether to compare its checksums. `None` if the checks of the cards do it.
    pub pack: Option<(&'a Path, bool)>,
}

/// A CPU mode that loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuSetup {
    /// Tokens of context.
    pub context: usize,
    /// The dense format.
    pub format: WeightFormat,
}

/// What the checks of the CPU mode found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CpuSuggestion {
    /// A setup that loads, and why it is the one.
    Fits {
        /// The setup.
        setup: CpuSetup,
        /// Why, one line each.
        reasons: Vec<String>,
    },
    /// Nothing loads, and what is in the way.
    Nothing {
        /// One line for each problem.
        fix: Vec<String>,
    },
}

/// The plan of the CPU mode in another dense format for what is available, with as many experts in RAM as
/// `--expert-ram` gives.
fn plan_as(
    ((options, format), available): ((&CardOptions, WeightFormat), u64),
) -> Result<CpuPlan, CpuError> {
    CpuPlan::fit((
        &request(&CardOptions {
            engine: EngineConfig {
                format,
                ..options.engine.clone()
            },
            ..options.clone()
        }),
        available,
    ))
}

/// The line of the RAM: what the plan takes and what is available.
fn ram_line((plan, available): (&CpuPlan, u64)) -> String {
    let table = match plan.table {
        0 => String::new(),
        bytes => format!(", the n-gram table {}", units::bytes(bytes)),
    };
    let share = match plan.share {
        ExpertShare::All => String::new(),
        ExpertShare::Cached(places) => format!(
            " ({} of {} in RAM, the rest read from the SSD; the least that runs takes {})",
            units::count(places as u64),
            units::count(EXPERTS_TOTAL as u64),
            units::bytes(plan.least().taken())
        ),
    };
    format!(
        "{} are available; the CPU mode takes {}: experts {}{share}, dense weights {}, KV cells {}{table}, and leaves {} \
         free",
        units::bytes(available),
        units::bytes(plan.taken()),
        units::bytes(plan.experts),
        units::bytes(plan.dense),
        units::bytes(plan.cells),
        units::bytes(plan.keep_free)
    )
}

/// Looks at what the CPU mode needs, and picks a dense format that loads.
pub fn examine_cpu(request: &CpuCheck<'_>, report: Report<'_>) -> CpuSuggestion {
    let mut fix = Vec::new();
    let mut needed = |finding: Finding| {
        if finding.verdict == Verdict::Bad {
            fix.push(format!("{}: {}", finding.subject, finding.detail));
        }

        report(finding);
    };
    let kernels = match (
        KernelVariant::BASELINE.is_supported(),
        cfg!(target_arch = "x86_64"),
    ) {
        (true, _) => {
            let vnni = if KernelVariant::AvxVnni.is_supported() {
                ", and AVX-VNNI for the experts"
            } else {
                ""
            };
            Ok(format!("{}{vnni}", KernelVariant::BASELINE.features()))
        }
        (false, true) => Err("this CPU lacks AVX2, FMA or F16C, which the CPU mode needs"),
        (false, false) => Err("this CPU lacks NEON, which the CPU mode needs"),
    };
    needed(judge(("cpu mode kernels", kernels)));
    let options = request.options;
    let threads = options.engine.cpus.resolve().map(|cpus| {
        let reserved = Topology::detect().map_or_else(|_| Vec::new(), |topology| topology.reserved);
        format!(
            "{} threads on performance cores, CPUs {}; CPUs {reserved:?} are left to the system",
            cpus.pool.len(),
            units::cpus(&cpus.pool)
        )
    });
    needed(judge(("cpu mode threads", threads)));
    let available = available_kib() * 1024;
    let asked = options.engine.format;
    let wanted = plan_as(((options, asked), available));
    let int8 = plan_as(((options, WeightFormat::Int8Rows), available));
    let setup = |format| CpuSetup {
        context: options.engine.context,
        format,
    };
    // BF16 with experts on the SSD fits where int8 with all of them in RAM would too, but every token then waits for reads:
    // int8 is chosen first when it keeps more experts in RAM, unless the format was given.
    let more_in_ram =
        |(wanted, int8): (&CpuPlan, &CpuPlan)| int8.experts_in_ram() > wanted.experts_in_ram();
    let (chosen, reasons, failure) = match (wanted, int8) {
        (Ok(wanted), Ok(int8)) if !request.format_fixed && more_in_ram((&wanted, &int8)) => (
            Some((setup(WeightFormat::Int8Rows), int8)),
            vec![format!(
                "--dense {} keeps only {} of {} experts in RAM; int8 rows keep {}",
                format_name(asked),
                units::count(wanted.experts_in_ram() as u64),
                units::count(EXPERTS_TOTAL as u64),
                units::count(int8.experts_in_ram() as u64)
            )],
            None,
        ),
        (Ok(wanted), _) => (Some((setup(asked), wanted)), Vec::new(), None),
        (Err(_), Ok(int8)) if !request.format_fixed => (
            Some((setup(WeightFormat::Int8Rows), int8)),
            vec![format!(
                "--dense {} does not fit in RAM; int8 rows fit",
                format_name(asked)
            )],
            None,
        ),
        (Err(error), _) => (None, Vec::new(), Some(error)),
    };
    if let Some((path, checksums)) = request.pack {
        let cached = chosen
            .as_ref()
            .is_some_and(|(_, plan)| plan.share != ExpertShare::All);
        pack(
            (path, checksums, options.engine.ngram.table, cached),
            &mut needed,
        );
    }

    if let Some(error) = failure {
        needed(Finding {
            subject: "cpu mode ram".to_owned(),
            verdict: Verdict::Bad,
            detail: error.to_string(),
        });
    }

    if let Some((_, plan)) = &chosen {
        needed(Finding {
            subject: "cpu mode ram".to_owned(),
            verdict: Verdict::Good,
            detail: ram_line((plan, available)),
        });
    }

    let chosen = chosen.map(|(setup, _)| setup);

    match chosen {
        Some(setup) if fix.is_empty() => CpuSuggestion::Fits { setup, reasons },
        _ => CpuSuggestion::Nothing { fix },
    }
}

#[cfg(test)]
mod tests {
    mod ram_line {
        use super::super::{CpuPlan, ram_line};

        #[test]
        fn gives_the_parts_and_the_table_only_in_ram() {
            let plan = CpuPlan {
                share: crate::experts::store::ExpertShare::All,
                asked: crate::ram::ExpertRam::Auto,
                experts: 1 << 30,
                dense: 2 << 30,
                cells: 3 << 20,
                state: 0,
                scratch: 0,
                table: 0,
                cache: 0,
                keep_free: 4 << 30,
            };
            let line = ram_line((&plan, 10 << 30));
            assert!(line.starts_with("10.0 GiB are available"), "{line}");
            assert!(
                line.contains("experts 1.0 GiB, dense weights 2.0 GiB"),
                "{line}"
            );
            assert!(!line.contains("n-gram"), "{line}");
            let table = CpuPlan {
                table: 5 << 30,
                ..plan
            };
            assert!(ram_line((&table, 0)).contains("the n-gram table 5.0 GiB"));
        }
    }
}

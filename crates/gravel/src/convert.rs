//! `gravel convert`: builds a pack, or checks the checkpoints.

use std::io::Write as _;
use std::time::{Duration, Instant};

use anyhow::Context as _;
use gravel_model::convert::{
    CheckpointDirs, ConvertParams, MlxConvertParams, Progress, Stage, convert, convert_mlx,
    scan_checkpoint, validate, validate_mlx,
};
use gravel_model::identity::ModelName;
use gravel_model::pack::ValueScan;

use crate::cli::{ConvertArgs, ConvertRecipe};

/// How often to report progress within a stage.
const REPORT_INTERVAL: Duration = Duration::from_secs(2);

/// Runs the command.
pub fn run(args: &ConvertArgs) -> anyhow::Result<()> {
    if args.recipe == ConvertRecipe::MlxAffine4 {
        return run_mlx(args);
    }

    let Some(dflash) = &args.dflash else {
        anyhow::bail!("--recipe nvfp4 needs --dflash");
    };
    let dirs = CheckpointDirs {
        checkpoint: &args.checkpoint,
        dflash,
    };
    let Some(output) = &args.output else {
        return check((dirs, args.full));
    };
    let model =
        ModelName::new((&args.model_id, &args.owned_by)).context("cannot name the model")?;
    let mut reporter = Reporter::default();
    let report = convert(ConvertParams {
        dirs,
        output,
        model: &model,
        progress: &mut |progress| {
            if let Some(line) = reporter.line((progress, Instant::now())) {
                tracing::info!("{line}");
            }
        },
    })
    .context("the conversion failed")?;
    print(&format!(
        "wrote {}: {} bytes in {:.1} s, the model {} of {}",
        output.display(),
        report.file_bytes,
        report.elapsed.as_secs_f64(),
        model.id(),
        model.owned_by()
    ))
}

/// Runs the command for a pack of MLX's affine 4-bit (`--recipe mlx-affine4`).
fn run_mlx(args: &ConvertArgs) -> anyhow::Result<()> {
    let Some(output) = &args.output else {
        let record = validate_mlx(&args.checkpoint).context("the checkpoint does not match")?;
        return print(&format!(
            "configuration and headers are valid: {} checkpoint tensors",
            record.checkpoint_tensors
        ));
    };
    let model =
        ModelName::new((&args.model_id, &args.owned_by)).context("cannot name the model")?;
    let mut reporter = Reporter::default();
    let report = convert_mlx(MlxConvertParams {
        checkpoint: &args.checkpoint,
        output,
        model: &model,
        progress: &mut |progress| {
            if let Some(line) = reporter.line((progress, Instant::now())) {
                tracing::info!("{line}");
            }
        },
    })
    .context("the conversion failed")?;
    print(&format!(
        "wrote {}: {} bytes in {:.1} s, the model {} of {}, weights mlx-affine4",
        output.display(),
        report.file_bytes,
        report.elapsed.as_secs_f64(),
        model.id(),
        model.owned_by()
    ))
}

/// Checks the checkpoints without writing.
fn check((dirs, full): (CheckpointDirs<'_>, bool)) -> anyhow::Result<()> {
    let record = validate(dirs).context("the checkpoints do not match")?;
    print(&format!(
        "configuration and headers are valid: {} checkpoint tensors, {} DFlash 2 tensors",
        record.checkpoint_tensors, record.dflash_tensors
    ))?;
    if !full {
        return Ok(());
    }

    tracing::info!("reading every expert scale and n-gram value");
    let scan = scan_checkpoint(dirs).context("the scan failed")?;
    scan.ensure_clean()
        .context("the checkpoint has values that cannot be used")?;
    print(&scan_summary(&scan))
}

/// Describes a clean scan.
fn scan_summary(scan: &ValueScan) -> String {
    let scales: u64 = [&scan.gate, &scan.up, &scan.down]
        .iter()
        .map(|projection| projection.block_scales.total())
        .sum();
    format!(
        "values are valid: {scales} block scales, {} n-gram values",
        scan.ngram.total()
    )
}

/// Prints a result to stdout.
fn print(line: &str) -> anyhow::Result<()> {
    writeln!(std::io::stdout().lock(), "{line}").context("cannot write to stdout")
}

/// Chooses which progress to report, as there is a callback for every copied chunk.
#[derive(Debug, Default)]
struct Reporter {
    /// The last report's stage and time.
    last: Option<(Stage, Instant)>,
}

impl Reporter {
    /// The line for this progress, if one is due: at each stage, and every few seconds within it.
    fn line(&mut self, (progress, now): (&Progress, Instant)) -> Option<String> {
        let due = self.last.is_none_or(|(stage, at)| {
            stage != progress.stage || now.duration_since(at) >= REPORT_INTERVAL
        });
        if !due {
            return None;
        }

        self.last = Some((progress.stage, now));
        Some(match progress.stage {
            Stage::Validating => "checking the checkpoints".to_owned(),
            Stage::Copying(section) => format!(
                "copying {section:?}: {}% of {} bytes",
                progress.bytes_done * 100 / progress.bytes_total.max(1),
                progress.bytes_total
            ),
            Stage::Finishing => "finishing and flushing to disk".to_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod line {
        use super::*;
        use gravel_model::pack::SectionKind;

        #[test]
        fn reports_stages_at_once_and_chunks_sometimes() {
            let mut reporter = Reporter::default();
            let start = Instant::now();
            let mut at = |(stage, done, seconds)| {
                let progress = Progress {
                    stage,
                    bytes_done: done,
                    bytes_total: 200,
                };
                reporter.line((&progress, start + Duration::from_secs(seconds)))
            };
            let experts = Stage::Copying(SectionKind::Experts);
            assert!(at((Stage::Validating, 0, 0)).is_some());
            assert!(at((experts, 0, 0)).is_some());
            assert_eq!(at((experts, 50, 1)), None);
            let line = at((experts, 100, 3)).unwrap();
            assert_eq!(line, "copying Experts: 50% of 200 bytes");
            assert!(at((Stage::Finishing, 200, 3)).is_some());
        }
    }
}

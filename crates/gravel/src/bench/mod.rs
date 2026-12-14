//! `gravel bench`: times fixed prompts on the engine in this process.
//!
//! The requests take the same way as those of `gravel serve`, through the [`Backend`], so what is measured is what a
//! client gets, without HTTP. Two settings are compared in the order A, B, B, A, with a new engine each time, so that a
//! slow change of the machine, such as its temperature, meets both alike.

mod report;
mod setting;
mod workload;

use std::io::{self, Write as _};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use anyhow::{Context as _, ensure};
use gravel_core::backend::{GpuProbe, Telemetry};
use gravel_metrics::Registry;
use gravel_server::Backend;
use gravel_settings::{SettingsError, Use};

use crate::cli::{BenchArgs, Workload};
use crate::failure::Failure;
use crate::source::load_engine;
use setting::Setting;
use workload::{Sample, measure};

/// How often to read the card's sensors while requests run.
const SENSOR_INTERVAL: Duration = Duration::from_millis(200);

/// One engine's part of a benchmark.
#[derive(Debug)]
struct Leg {
    /// The index of its setting.
    setting: usize,
    /// What every measured request took, in order.
    samples: Vec<(Workload, Sample)>,
    /// The card during those requests.
    sensors: Vec<Telemetry>,
}

/// What to run.
struct Plan {
    /// One setting, or two to compare.
    settings: Vec<Setting>,
    /// The workloads, in order.
    workloads: Vec<Workload>,
    /// Measured requests of each workload per engine.
    runs: u32,
    /// The most tokens of an answer.
    tokens: u32,
}

/// Everything the report needs.
#[derive(Debug)]
struct Results {
    /// What was built, from which commit.
    build: String,
    /// The driver and the cards.
    machine: String,
    /// One setting, or two that were compared.
    settings: Vec<Setting>,
    /// The workloads, in order.
    workloads: Vec<Workload>,
    /// Measured requests of each workload per engine.
    runs: u32,
    /// The most tokens of an answer.
    tokens: u32,
    /// The engines, in the order they ran.
    legs: Vec<Leg>,
}

/// What the benchmark needs of the machine.
trait Machine {
    /// Loads an engine.
    fn load(&mut self, setting: &Setting) -> anyhow::Result<Arc<dyn Backend>>;

    /// What reads the sensors of the setting's card, or of the main one of two.
    fn sensors(
        &self,
        setting: &Setting,
    ) -> anyhow::Result<Box<dyn Fn() -> Option<Telemetry> + Send + Sync>>;
}

/// This machine.
struct Local<'a>(&'a BenchArgs);

impl Machine for Local<'_> {
    fn load(&mut self, setting: &Setting) -> anyhow::Result<Arc<dyn Backend>> {
        let options = setting.resolved.settings.card((&self.0.pack, 1));
        load_engine((options, Arc::new(Registry::new())))
    }

    fn sensors(
        &self,
        setting: &Setting,
    ) -> anyhow::Result<Box<dyn Fn() -> Option<Telemetry> + Send + Sync>> {
        // The CPU mode has no card to read.
        let Some(card) = setting.resolved.settings.gpu.main else {
            return Ok(Box::new(|| None));
        };
        let probe = GpuProbe::open(card).context("cannot read the card's sensors")?;
        Ok(Box::new(move || probe.sample().ok()))
    }
}

/// What was built: a speed without its commit cannot be compared.
fn build() -> String {
    let profile = if cfg!(debug_assertions) {
        "a debug build, which is slow"
    } else {
        "a release build"
    };
    format!(
        "gravel {}, commit {}, {profile}, LTO {}",
        env!("CARGO_PKG_VERSION"),
        env!("GRAVEL_COMMIT"),
        env!("GRAVEL_LTO")
    )
}

/// Reads the settings to run from the arguments.
fn settings(args: &BenchArgs) -> Result<Vec<Setting>, Failure> {
    let usage = |error: SettingsError| Failure::Usage(error.to_string());
    let first = Setting::new(&args.settings).map_err(usage)?;
    first.resolved.check(Use::Alone).map_err(usage)?;
    if args.against.is_empty() {
        return Ok(vec![first]);
    }

    let second = args
        .against
        .iter()
        .try_fold(first.clone(), |setting, change| setting.with(change))
        .map_err(|error| Failure::Usage(format!("--against: {error}")))?;
    second
        .resolved
        .check(Use::Alone)
        .map_err(|error| Failure::Usage(format!("--against: {error}")))?;
    if second == first {
        return Err(Failure::Usage(format!(
            "--against changes nothing: both settings are {first}"
        )));
    }

    Ok(vec![first, second])
}

/// The settings' indexes in the order to run them.
fn order(settings: usize) -> &'static [usize] {
    if settings == 2 { &[0, 1, 1, 0] } else { &[0] }
}

/// Runs the requests of one engine.
fn run_leg(machine: &mut dyn Machine, (plan, index): (&Plan, usize)) -> anyhow::Result<Leg> {
    let setting = &plan.settings[index];
    let read = machine.sensors(setting)?;
    let backend = machine.load(setting)?;
    for workload in &plan.workloads {
        measure(&*backend, workload.request((0, plan.tokens)))
            .with_context(|| format!("the first {} request failed", workload.name()))?;
    }

    let sensors = Mutex::new(Vec::new());
    let done = AtomicBool::new(false);
    let samples = std::thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(Ordering::Relaxed) {
                let sample = read();
                sensors
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .extend(sample);
                std::thread::sleep(SENSOR_INTERVAL);
            }
        });
        let samples = (1..=plan.runs)
            .flat_map(|run| plan.workloads.iter().map(move |workload| (run, *workload)))
            .map(|(run, workload)| {
                let sample = measure(&*backend, workload.request((run, plan.tokens)))
                    .with_context(|| format!("request {run} of {} failed", workload.name()))?;
                let speed = sample.speed(workload).unwrap_or_default();
                tracing::info!("{setting}, {} {run}: {speed:.1} tok/s", workload.name());
                Ok((workload, sample))
            })
            .collect::<anyhow::Result<Vec<_>>>();
        done.store(true, Ordering::Relaxed);
        samples
    })?;
    Ok(Leg {
        setting: index,
        samples,
        sensors: sensors.into_inner().unwrap_or_else(PoisonError::into_inner),
    })
}

/// Runs every engine, one after the other.
fn run_legs(machine: &mut dyn Machine, plan: &Plan) -> anyhow::Result<Vec<Leg>> {
    order(plan.settings.len())
        .iter()
        .map(|index| run_leg(machine, (plan, *index)))
        .collect()
}

/// Runs the command.
pub fn run(args: &BenchArgs) -> anyhow::Result<()> {
    let plan = Plan {
        settings: settings(args)?,
        workloads: args.workloads.clone(),
        runs: args.runs,
        tokens: args.tokens,
    };
    ensure!(!plan.workloads.is_empty(), "there is no workload to run");
    let machine = gravel_core::doctor::describe_machine()?;
    let legs = run_legs(&mut Local(args), &plan)?;
    let results = Results {
        build: build(),
        machine,
        settings: plan.settings,
        workloads: plan.workloads,
        runs: plan.runs,
        tokens: plan.tokens,
        legs,
    };
    write!(io::stdout().lock(), "{}", report::render(&results))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gravel_server::mock::MockBackend;
    use gravel_settings::EngineOptions;

    /// A machine that answers with the mock and writes down what it was asked.
    #[derive(Default)]
    struct Fake {
        /// The settings that were loaded.
        loaded: Vec<Setting>,
        /// The engine loaded last.
        engine: Option<std::sync::Weak<dyn Backend>>,
    }

    impl Machine for Fake {
        fn load(&mut self, setting: &Setting) -> anyhow::Result<Arc<dyn Backend>> {
            let gone = self
                .engine
                .as_ref()
                .is_none_or(|last| last.strong_count() == 0);
            ensure!(gone, "the last engine is still loaded");
            self.loaded.push(setting.clone());
            let engine: Arc<dyn Backend> = Arc::new(MockBackend::new());
            self.engine = Some(Arc::downgrade(&engine));
            Ok(engine)
        }

        fn sensors(
            &self,
            _setting: &Setting,
        ) -> anyhow::Result<Box<dyn Fn() -> Option<Telemetry> + Send + Sync>> {
            Ok(Box::new(|| {
                Some(Telemetry {
                    memory_clock_mhz: 17_001,
                    power_limit_mw: 250_000,
                    ..Telemetry::default()
                })
            }))
        }
    }

    /// A plan with two settings.
    fn plan() -> Plan {
        let first = Setting::new(&EngineOptions::default()).unwrap();
        let second = first.clone().with("dense=int8").unwrap();
        Plan {
            settings: vec![first, second],
            workloads: vec![Workload::Prose, Workload::Prefill],
            runs: 2,
            tokens: 4,
        }
    }

    mod run_legs {
        use super::*;

        #[test]
        fn alternates_the_settings_with_a_new_engine_each_time() {
            let (mut machine, plan) = (Fake::default(), plan());
            let legs = run_legs(&mut machine, &plan).unwrap();
            let [a, b] = &plan.settings[..] else {
                panic!("not two settings");
            };
            let loaded: Vec<_> = machine.loaded.iter().collect();
            assert_eq!(loaded, [a, b, b, a]);
            for leg in &legs {
                let kinds: Vec<_> = leg.samples.iter().map(|(workload, _)| *workload).collect();
                let (prose, prefill) = (Workload::Prose, Workload::Prefill);
                assert_eq!(kinds, [prose, prefill, prose, prefill]);
            }
        }
    }

    mod render {
        use super::*;

        #[test]
        fn names_every_condition() {
            let plan = plan();
            let legs = run_legs(&mut Fake::default(), &plan).unwrap();
            let text = report::render(&Results {
                build: build(),
                machine: "a machine".to_owned(),
                settings: plan.settings,
                workloads: plan.workloads,
                runs: plan.runs,
                tokens: plan.tokens,
                legs,
            });
            for part in [
                env!("GRAVEL_COMMIT"),
                "a machine",
                "A: gpu=0 context=69632 dense=bf16",
                "B: gpu=0 context=69632 dense=int8",
                "A B B A",
                "memory 17001",
                "of 250 W",
                "prefill: ",
                "16500",
                "268",
            ] {
                assert!(text.contains(part), "no {part:?} in\n{text}");
            }
        }
    }

    mod settings {
        use super::*;

        /// The settings of a command line.
        fn of(against: &[&str]) -> Result<Vec<Setting>, Failure> {
            with((EngineOptions::default(), against))
        }

        /// The settings of a command line with options of the engine.
        fn with((options, against): (EngineOptions, &[&str])) -> Result<Vec<Setting>, Failure> {
            settings(&BenchArgs {
                pack: "p".into(),
                settings: options,
                against: against.iter().map(|text| (*text).to_owned()).collect(),
                workloads: Vec::new(),
                runs: 1,
                tokens: 1,
            })
        }

        #[test]
        fn refuses_settings_that_cannot_work_also_without_a_comparison() {
            let mut options = EngineOptions::default();
            let shares = gravel_settings::Setting::find("peer-alloc").unwrap();
            options.given.set((shares, "35,65")).unwrap();
            let refused = with((options, &[])).unwrap_err().to_string();
            assert!(refused.contains("--gpu MAIN,PEER"), "{refused}");
        }

        #[test]
        fn refuses_a_comparison_of_equals() {
            assert_eq!(of(&[]).unwrap().len(), 1);
            assert_eq!(of(&["dense=int8"]).unwrap().len(), 2);
            for bad in [
                &["dense=bf16"][..],
                &["nonsense"],
                &["peer-alloc=35,65"],
                &["drafter=mtp", "draft-tokens=7"],
            ] {
                assert!(matches!(of(bad), Err(Failure::Usage(_))), "{bad:?}");
            }
        }
    }
}

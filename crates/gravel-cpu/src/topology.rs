//! The CPU layout, read from sysfs on Linux and from `GetLogicalProcessorInformationEx` on Windows, and which threads
//! run where.
//!
//! The owner's rule, applied here and nowhere else: a thread that matters for speed runs on a P-core, and never
//! on the core that holds cpu0, because the system puts its own work there. [`Topology`] therefore lists that
//! core apart, so no caller can pin to it by accident, and [`Topology::engine`] hands out the rest.
//!
//! Only CPUs that the process was started with count, so a cpuset or `taskset` is obeyed: see [`allowed_cpus`].
//!
//! On Windows a logical CPU is numbered `64 * group + bit`, the cores of the highest `EfficiencyClass` are the P-cores
//! when the classes differ, all cores count as equally fast, and only the processor group of the calling thread counts
//! (all of a machine with up to 64 logical CPUs). See `docs/spec/windows.md`.
//!
//! On a hybrid Intel CPU the kernel lists the P-cores. On any other CPU every core counts as a performance core,
//! the fastest first by the maximum that the frequency driver reports. Only an i9-12900KS was measured. Unmeasured:
//!
//! - **Several L3 domains** (a Ryzen with two CCDs): the pool spreads over all of them, as if they were one.
//! - **Compact cores of the same kind** (Zen 5c): they count as performance cores, after the faster ones.
//! - **A hybrid CPU whose kernel does not list the kinds**, as in a virtual machine without performance counters:
//!   it looks like any other CPU, so its E-cores count as performance cores.
//! - **No second hardware threads**: the swap threads take a core from the pool. See [`Topology::engine`].

use std::path::Path;
use std::sync::OnceLock;

/// Hardware threads that the engine needs on performance cores other than the core of cpu0: one for the thread
/// that launches windows and one for the swap threads. This is what works at all, not what is fast.
const NEEDED: usize = 2;

/// The CPUs the process was started with, read before this crate pins any thread.
static ALLOWED: OnceLock<Vec<usize>> = OnceLock::new();

/// A failure reading or applying the CPU layout.
#[derive(Debug, thiserror::Error)]
pub enum TopologyError {
    /// A sysfs file could not be read.
    #[error("cannot read {path}: {source}")]
    Read {
        /// The file.
        path: String,
        /// The cause.
        source: std::io::Error,
    },
    /// A CPU list is not in the kernel's format.
    #[error("cannot parse the CPU list {0:?}")]
    BadList(String),
    /// The kernel did not say which CPUs the process may use.
    #[error("cannot read which CPUs this process may use: {0}")]
    Affinity(std::io::Error),
    /// Too few CPUs are left for the threads that matter for speed.
    #[error(
        "the engine needs {NEEDED} hardware threads on performance cores other than the core of CPU 0, one to run \
         windows and one to swap experts, but it can use {usable}: {online} CPUs are online, {performance} of them \
         on performance cores, the core of CPU 0 has {reserved} of the online CPUs, and the affinity of this \
         process (taskset, cpuset) allows {allowed} of the online CPUs"
    )]
    TooFew {
        /// Hardware threads the engine could pin to.
        usable: usize,
        /// Online CPUs.
        online: usize,
        /// Those on performance cores.
        performance: usize,
        /// Those on the core that holds cpu0.
        reserved: usize,
        /// Those the process may use.
        allowed: usize,
    },
    /// The kernel refused an affinity change.
    #[error("cannot pin to CPU {cpu}: {source}")]
    Pin {
        /// The CPU.
        cpu: usize,
        /// The cause.
        source: std::io::Error,
    },
}

/// The logical CPUs that this process may use, by kind. The core that holds cpu0 is in none of the lists but
/// `reserved`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Topology {
    /// The hardware threads of the core that holds cpu0, left to the system.
    pub reserved: Vec<usize>,
    /// The first usable hardware thread of each other P-core, the fastest cores first, then by number.
    pub performance: Vec<usize>,
    /// The second usable hardware thread of those cores that have one, in the same order.
    pub siblings: Vec<usize>,
    /// The other E-cores, the low-power ones included. Empty on a CPU that is not hybrid.
    pub efficiency: Vec<usize>,
}

/// What the system says about its CPUs, before the affinity of the process is applied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Census {
    /// The online logical CPUs.
    pub online: Vec<usize>,
    /// Those on performance cores.
    pub fast: Vec<usize>,
    /// The hardware threads of the core that holds cpu0.
    pub reserved: Vec<usize>,
    /// Each performance core but that one: its speed (the maximum frequency in kHz, 0 if unknown) and all its hardware
    /// threads, the first one first.
    pub cores: Vec<(u64, Vec<usize>)>,
}

impl Census {
    /// Reads the layout of this machine: sysfs on Linux, `GetLogicalProcessorInformationEx` on Windows.
    ///
    /// # Errors
    /// [`TopologyError`] if the system does not describe the CPU as expected.
    pub fn detect() -> Result<Self, TopologyError> {
        crate::platform::census()
    }

    /// Reads the layout under a sysfs `devices` directory.
    ///
    /// # Errors
    /// [`TopologyError`] if a file is missing or malformed. The lists of P-cores and E-cores may both be missing,
    /// because only hybrid CPUs have them.
    pub fn from_sysfs(root: &Path) -> Result<Self, TopologyError> {
        let cpu_dir = |cpu: usize| root.join(format!("system/cpu/cpu{cpu}"));
        let threads_of =
            |cpu: usize| read_list(&cpu_dir(cpu).join("topology/thread_siblings_list"));
        let online = read_list(&root.join("system/cpu/online"))?;
        let fast = performance_cpus(root, &online)?;
        let reserved = threads_of(0)?;
        let mut cores: Vec<(u64, Vec<usize>)> = Vec::new();
        for cpu in fast.iter().copied() {
            let threads = threads_of(cpu)?;
            let is_first = threads.iter().min() == Some(&cpu);
            if is_first && !reserved.contains(&cpu) {
                // Without a frequency driver all cores count as equally fast.
                let speed = std::fs::read_to_string(cpu_dir(cpu).join("cpufreq/cpuinfo_max_freq"))
                    .ok()
                    .and_then(|text| text.trim().parse().ok())
                    .unwrap_or(0);
                cores.push((speed, threads));
            }
        }

        Ok(Self {
            online,
            fast,
            reserved,
            cores,
        })
    }
}

/// Which CPUs the engine's threads are pinned to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineCpus {
    /// One P-core each for the thread that launches windows, which comes first, and the workers that help it
    /// with missed experts. This is what `PoolConfig::cpus` takes.
    pub pool: Vec<usize>,
    /// For the swap thread of each card. [`Self::swap_cpu`] picks from it.
    pub swap: Vec<usize>,
    /// Where threads that do light work belong: the reserved core and the E-cores.
    pub background: Vec<usize>,
}

impl EngineCpus {
    /// The CPU for the swap thread of a card. Cards share when there are more of them than CPUs.
    #[must_use]
    pub fn swap_cpu(&self, card: usize) -> Option<usize> {
        self.swap.iter().copied().cycle().nth(card)
    }
}

impl Topology {
    /// Reads the layout of this machine, as far as this process may use it.
    ///
    /// # Errors
    /// [`TopologyError`] if sysfs does not describe the CPU as expected, and [`TopologyError::TooFew`] if the
    /// engine cannot run on what there is.
    pub fn detect() -> Result<Self, TopologyError> {
        Self::from_census((&Census::detect()?, allowed_cpus()?))
    }

    /// Reads the layout under a sysfs `devices` directory, for a process that may use the `allowed` CPUs.
    ///
    /// # Errors
    /// [`TopologyError`] if a file is missing or malformed. The lists of P-cores and E-cores may both be missing,
    /// because only hybrid CPUs have them. [`TopologyError::TooFew`] if the engine cannot run on what there is.
    pub fn from_sysfs(root: &Path, allowed: &[usize]) -> Result<Self, TopologyError> {
        Self::from_census((&Census::from_sysfs(root)?, allowed))
    }

    /// The layout of a census, for a process that may use the `allowed` CPUs.
    ///
    /// # Errors
    /// [`TopologyError::TooFew`] if the engine cannot run on what there is.
    pub fn from_census((census, allowed): (&Census, &[usize])) -> Result<Self, TopologyError> {
        let usable = |cpus: &[usize]| -> Vec<usize> {
            cpus.iter()
                .copied()
                .filter(|cpu| allowed.contains(cpu))
                .collect()
        };
        let Census {
            online,
            fast,
            reserved,
            cores: all_cores,
        } = census;
        let mut cores: Vec<(u64, Vec<usize>)> = all_cores
            .iter()
            .map(|(speed, threads)| (*speed, usable(threads)))
            .filter(|(_, threads)| !threads.is_empty())
            .collect();
        cores.sort_by_key(|(speed, threads)| (std::cmp::Reverse(*speed), threads[0]));
        let found = cores.iter().map(|(_, threads)| threads.len()).sum();
        if found < NEEDED {
            return Err(TopologyError::TooFew {
                usable: found,
                online: online.len(),
                performance: fast.len(),
                reserved: reserved.len(),
                allowed: usable(online).len(),
            });
        }

        let efficiency = usable(online)
            .into_iter()
            .filter(|cpu| !fast.contains(cpu) && !reserved.contains(cpu))
            .collect();
        Ok(Self {
            reserved: usable(reserved),
            performance: cores.iter().map(|(_, threads)| threads[0]).collect(),
            siblings: cores
                .iter()
                .filter_map(|(_, threads)| threads.get(1).copied())
                .collect(),
            efficiency,
        })
    }

    /// Which CPUs the engine's threads are pinned to.
    ///
    /// The swap threads run on second hardware threads. If there are none, the pool gives up its last core, and
    /// the swap threads of all cards share it. The pool then has one core less, but a swap thread never takes the
    /// CPU from a worker that a window waits for. Which of the two costs less was not measured, for lack of such a
    /// machine.
    #[must_use]
    pub fn engine(&self) -> EngineCpus {
        let mut pool = self.performance.clone();
        // The second thread of the last pool cores. Measured with swaps running, it makes no difference to the
        // window time whether they share a core with the window thread or with a worker, and a core of their own
        // is worse, because the pool loses it.
        let mut swap: Vec<usize> = self.siblings.iter().rev().copied().collect();
        if swap.is_empty() {
            swap.extend(pool.pop());
        }

        EngineCpus {
            pool,
            swap,
            background: [self.reserved.clone(), self.efficiency.clone()].concat(),
        }
    }

    /// Every CPU the process may use, for work that may use the whole machine, such as loading.
    #[must_use]
    pub fn all(&self) -> Vec<usize> {
        [
            self.reserved.as_slice(),
            &self.performance,
            &self.siblings,
            &self.efficiency,
        ]
        .concat()
    }
}

/// The online CPUs on performance cores: the kernel's list on a hybrid CPU, and all of them on any other.
fn performance_cpus(root: &Path, online: &[usize]) -> Result<Vec<usize>, TopologyError> {
    let core = read_kind(&root.join("cpu_core"))?;
    let atom = read_kind(&root.join("cpu_atom"))?;
    Ok(match (core, atom) {
        (Some(core), _) => core
            .into_iter()
            .filter(|cpu| online.contains(cpu))
            .collect(),
        (None, Some(_)) => Vec::new(),
        (None, None) => online.to_vec(),
    })
}

/// Reads the CPUs of one kind of core, or `None` if the kernel does not know the kind. A directory without a
/// readable list is an error.
fn read_kind(directory: &Path) -> Result<Option<Vec<usize>>, TopologyError> {
    let exists = directory
        .try_exists()
        .map_err(|source| TopologyError::Read {
            path: directory.display().to_string(),
            source,
        })?;
    exists
        .then(|| read_list(&directory.join("cpus")))
        .transpose()
}

/// Reads and parses a CPU list file.
fn read_list(path: &Path) -> Result<Vec<usize>, TopologyError> {
    let text = std::fs::read_to_string(path).map_err(|source| TopologyError::Read {
        path: path.display().to_string(),
        source,
    })?;
    parse_cpu_list(text.trim())
}

/// Parses the kernel's list format, such as `0-3,8,10-11`.
///
/// # Errors
/// [`TopologyError::BadList`] on anything else.
pub fn parse_cpu_list(text: &str) -> Result<Vec<usize>, TopologyError> {
    let bad = || TopologyError::BadList(text.to_owned());
    let mut cpus = Vec::new();
    for part in text.split(',').filter(|part| !part.is_empty()) {
        match part.split_once('-') {
            Some((first, last)) => {
                let first: usize = first.parse().map_err(|_| bad())?;
                let last: usize = last.parse().map_err(|_| bad())?;
                cpus.extend(first..=last);
            }
            None => cpus.push(part.parse().map_err(|_| bad())?),
        }
    }

    Ok(cpus)
}

/// The CPUs this process may use, as its affinity was before this crate pinned any thread.
///
/// The kernel keeps an affinity per thread, and a new thread inherits it. So the first call, which the first pin
/// makes if nothing else did, sees what the process was started with, and later calls repeat that answer, even on
/// a thread that was pinned since.
///
/// # Errors
/// [`TopologyError::Affinity`] if the kernel does not say.
pub fn allowed_cpus() -> Result<&'static [usize], TopologyError> {
    if let Some(cpus) = ALLOWED.get() {
        return Ok(cpus);
    }

    let cpus = current_affinity()?;
    Ok(ALLOWED.get_or_init(|| cpus))
}

/// The CPUs the calling thread may use now.
fn current_affinity() -> Result<Vec<usize>, TopologyError> {
    crate::platform::current_affinity()
}

/// Pins the calling thread to one logical CPU.
///
/// # Errors
/// [`TopologyError::Pin`] if the kernel refuses, for example because a cgroup excludes the CPU.
pub fn pin_current_thread(cpu: usize) -> Result<(), TopologyError> {
    confine_current_thread(&[cpu])
}

/// Lets the calling thread, and the threads it starts from now on, run only on these logical CPUs. On Windows a new
/// thread does not inherit this, and the CPUs must be in one processor group.
///
/// # Errors
/// [`TopologyError::Pin`] with the first CPU of the list if the kernel refuses, and [`TopologyError::Affinity`]
/// if it does not say what the affinity was before.
pub fn confine_current_thread(cpus: &[usize]) -> Result<(), TopologyError> {
    // Remember the affinity of the process before this changes it for the thread.
    allowed_cpus()?;
    crate::platform::set_affinity(cpus)
}

#[cfg(test)]
mod tests {
    use super::{Topology, parse_cpu_list};
    use std::path::PathBuf;

    mod parse_cpu_list_format {
        use super::parse_cpu_list;

        #[test]
        fn expands_ranges_and_singles() {
            assert_eq!(parse_cpu_list("0-2,8,10-11").unwrap(), [0, 1, 2, 8, 10, 11]);
        }

        #[test]
        fn rejects_garbage() {
            assert!(parse_cpu_list("0-x").is_err());
        }
    }

    /// The affinity of a process that nobody limited.
    const EVERY_CPU: [usize; 64] = {
        let mut cpus = [0; 64];
        let mut cpu = 0;
        while cpu < cpus.len() {
            cpus[cpu] = cpu;
            cpu += 1;
        }

        cpus
    };

    /// A P-core: its hardware threads and its speed in kHz.
    type Core<'a> = (&'a [usize], u64);

    /// Writes a fake `/sys/devices`.
    fn fake_sysfs((name, p_cores, e_cores): (&str, &[Core<'_>], &[usize])) -> PathBuf {
        let root = std::env::temp_dir().join(format!("gravel-{name}-{}", std::process::id()));
        drop(std::fs::remove_dir_all(&root));
        let write = |path: PathBuf, text: String| {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        };
        let join = |cpus: &[usize]| {
            let text: Vec<String> = cpus.iter().map(ToString::to_string).collect();
            text.join(",")
        };
        let mut all: Vec<usize> = p_cores
            .iter()
            .flat_map(|(threads, _)| threads.iter().copied())
            .collect();
        all.sort_unstable();
        write(root.join("cpu_core/cpus"), join(&all));
        write(root.join("cpu_atom/cpus"), join(e_cores));
        all.extend(e_cores);
        write(root.join("system/cpu/online"), join(&all));
        let single: Vec<[usize; 1]> = e_cores.iter().map(|cpu| [*cpu]).collect();
        let cores = p_cores
            .iter()
            .map(|(threads, speed)| (*threads, *speed))
            .chain(single.iter().map(|cpu| (cpu.as_slice(), 4_000_000)));
        for (threads, speed) in cores {
            for cpu in threads {
                let dir = root.join(format!("system/cpu/cpu{cpu}"));
                write(dir.join("topology/thread_siblings_list"), join(threads));
                write(dir.join("cpufreq/cpuinfo_max_freq"), speed.to_string());
            }
        }

        root
    }

    /// Writes a fake `/sys/devices` of a CPU that is not hybrid.
    fn fake_uniform((name, cores): (&str, &[Core<'_>])) -> PathBuf {
        let root = fake_sysfs((name, cores, &[]));
        std::fs::remove_dir_all(root.join("cpu_core")).unwrap();
        std::fs::remove_dir_all(root.join("cpu_atom")).unwrap();
        root
    }

    mod performance_cpus_kinds {
        use super::super::{TopologyError, performance_cpus};
        use super::{fake_sysfs, fake_uniform};

        #[test]
        fn are_all_online_cpus_without_the_hybrid_lists() {
            let root = fake_uniform(("kinds-uniform", &[(&[0], 1), (&[1], 1)]));
            assert_eq!(performance_cpus(&root, &[0, 1]).unwrap(), [0, 1]);
            std::fs::remove_dir_all(root).unwrap();
        }

        #[test]
        fn leave_out_the_e_cores_if_only_those_are_listed() {
            let root = fake_sysfs(("kinds-atom", &[], &[0, 1]));
            std::fs::remove_dir_all(root.join("cpu_core")).unwrap();
            assert_eq!(performance_cpus(&root, &[0, 1]).unwrap(), [0; 0]);
            std::fs::remove_dir_all(root).unwrap();
        }

        #[test]
        fn work_without_a_list_of_e_cores() {
            let root = fake_sysfs(("kinds-core", &[(&[0, 1], 1), (&[2, 3], 1)], &[]));
            std::fs::remove_dir_all(root.join("cpu_atom")).unwrap();
            let cpus = performance_cpus(&root, &[0, 1, 2, 3]).unwrap();
            assert_eq!(cpus, [0, 1, 2, 3]);
            std::fs::remove_dir_all(root).unwrap();
        }

        #[test]
        fn are_an_error_if_a_list_exists_but_is_unusable() {
            let root = fake_sysfs(("kinds-bad", &[(&[0, 1], 1)], &[2]));
            for kind in ["cpu_core", "cpu_atom"] {
                let file = root.join(kind).join("cpus");
                let good = std::fs::read_to_string(&file).unwrap();
                std::fs::write(&file, "nonsense").unwrap();
                let error = performance_cpus(&root, &[0, 1, 2]).unwrap_err();
                assert!(matches!(error, TopologyError::BadList(_)), "{error}");
                std::fs::remove_file(&file).unwrap();
                let error = performance_cpus(&root, &[0, 1, 2]).unwrap_err();
                assert!(matches!(error, TopologyError::Read { .. }), "{error}");
                std::fs::write(&file, good).unwrap();
            }

            std::fs::remove_dir_all(root).unwrap();
        }
    }

    mod from_sysfs_layouts {
        use super::super::TopologyError;
        use super::{Core, EVERY_CPU, Topology, fake_sysfs, fake_uniform};

        /// The cores of an i9-12900KS.
        const I9_12900KS: [Core<'static>; 8] = [
            (&[0, 1], 5_200_000),
            (&[2, 3], 5_200_000),
            (&[4, 5], 5_200_000),
            (&[6, 7], 5_200_000),
            (&[8, 9], 5_200_000),
            (&[10, 11], 5_200_000),
            (&[12, 13], 5_500_000),
            (&[14, 15], 5_500_000),
        ];
        /// Its E-cores.
        const I9_12900KS_E: [usize; 8] = [16, 17, 18, 19, 20, 21, 22, 23];

        /// Checks what the engine gets on an i9-12900KS.
        fn check_i9_12900ks(topology: &Topology) {
            assert_eq!(topology.reserved, [0, 1]);
            assert_eq!(topology.performance, [12, 14, 2, 4, 6, 8, 10]);
            assert_eq!(topology.siblings, [13, 15, 3, 5, 7, 9, 11]);
            assert_eq!(topology.efficiency, I9_12900KS_E);
            let engine = topology.engine();
            assert_eq!(engine.pool, [12, 14, 2, 4, 6, 8, 10]);
            assert_eq!(engine.swap, [11, 9, 7, 5, 3, 15, 13]);
            assert_eq!(engine.background, [0, 1, 16, 17, 18, 19, 20, 21, 22, 23]);
        }

        #[test]
        fn gives_an_i9_12900ks_what_was_measured_there() {
            let root = fake_sysfs(("i9-12900ks", &I9_12900KS, &I9_12900KS_E));
            check_i9_12900ks(&Topology::from_sysfs(&root, &EVERY_CPU).unwrap());
            std::fs::remove_dir_all(root).unwrap();
        }

        #[test]
        fn uses_all_cores_but_core_0_of_an_intel_cpu_that_is_not_hybrid() {
            // As an i7-11700K numbers them: the second threads come after all first ones.
            let threads: Vec<[usize; 2]> = (0..8).map(|core| [core, core + 8]).collect();
            let cores: Vec<Core<'_>> = threads
                .iter()
                .map(|threads| (threads.as_slice(), 5_000_000))
                .collect();
            let root = fake_uniform(("uniform", &cores));
            let topology = Topology::from_sysfs(&root, &EVERY_CPU).unwrap();
            assert_eq!(topology.reserved, [0, 8]);
            assert_eq!(topology.efficiency, [0; 0]);
            let engine = topology.engine();
            assert_eq!(engine.pool, [1, 2, 3, 4, 5, 6, 7]);
            assert_eq!(engine.swap, [15, 14, 13, 12, 11, 10, 9]);
            std::fs::remove_dir_all(root).unwrap();
        }

        #[test]
        fn spreads_over_both_ccds_of_a_ryzen() {
            // Two CCDs of eight cores, where the first one clocks higher.
            let threads: Vec<[usize; 2]> = (0..16).map(|core| [core, core + 16]).collect();
            let cores: Vec<Core<'_>> = threads
                .iter()
                .map(|threads| {
                    let speed = if threads[0] < 8 { 5_700_000 } else { 5_400_000 };
                    (threads.as_slice(), speed)
                })
                .collect();
            let root = fake_uniform(("two-ccds", &cores));
            let topology = Topology::from_sysfs(&root, &EVERY_CPU).unwrap();
            assert_eq!(topology.reserved, [0, 16]);
            let engine = topology.engine();
            assert_eq!(engine.pool, (1..16).collect::<Vec<_>>());
            assert_eq!(engine.swap, (17..32).rev().collect::<Vec<_>>());
            std::fs::remove_dir_all(root).unwrap();
        }

        #[test]
        fn gives_the_swap_threads_a_core_of_the_pool_without_second_threads() {
            // Six P-cores, eight E-cores and two low-power ones, which the kernel may list in neither kind.
            let cores: [Core<'_>; 6] = [
                (&[0], 5_000_000),
                (&[1], 5_000_000),
                (&[2], 5_200_000),
                (&[3], 5_200_000),
                (&[4], 5_000_000),
                (&[5], 5_000_000),
            ];
            let e_cores: Vec<usize> = (6..16).collect();
            let root = fake_sysfs(("no-smt", &cores, &e_cores));
            for listed in ["6-15", "6-13"] {
                std::fs::write(root.join("cpu_atom/cpus"), listed).unwrap();
                let topology = Topology::from_sysfs(&root, &EVERY_CPU).unwrap();
                assert_eq!(topology.efficiency, e_cores);
                assert_eq!(topology.siblings, [0; 0]);
                let engine = topology.engine();
                assert_eq!(engine.pool, [2, 3, 1, 4]);
                assert_eq!(engine.swap, [5]);
                assert_eq!(engine.swap_cpu(0), Some(5));
                assert_eq!(engine.swap_cpu(1), Some(5), "the second card has no CPU");
            }

            std::fs::remove_dir_all(root).unwrap();
        }

        #[test]
        fn obeys_an_affinity_that_excludes_some_cpus() {
            let root = fake_sysfs(("affinity", &I9_12900KS, &I9_12900KS_E));
            // Without cpu0, the first thread of one core, the second of another and some whole cores.
            let topology = Topology::from_sysfs(&root, &[1, 3, 4, 6, 7, 16]).unwrap();
            assert_eq!(topology.reserved, [1]);
            assert_eq!(topology.performance, [3, 4, 6]);
            assert_eq!(topology.siblings, [7]);
            assert_eq!(topology.efficiency, [16]);
            let mut all = topology.all();
            all.sort_unstable();
            assert_eq!(all, [1, 3, 4, 6, 7, 16]);
            std::fs::remove_dir_all(root).unwrap();
        }

        #[test]
        fn runs_on_the_two_threads_of_one_core() {
            let root = fake_uniform(("smallest", &[(&[0, 1], 1), (&[2, 3], 1)]));
            let engine = Topology::from_sysfs(&root, &EVERY_CPU).unwrap().engine();
            assert_eq!((engine.pool, engine.swap), (vec![2], vec![3]));
            std::fs::remove_dir_all(root).unwrap();
        }

        #[test]
        fn refuses_a_cpu_with_too_few_cores() {
            let root = fake_uniform(("too-few", &[(&[0], 1), (&[1], 1)]));
            let error = Topology::from_sysfs(&root, &EVERY_CPU).unwrap_err();
            assert!(
                matches!(
                    error,
                    TopologyError::TooFew {
                        usable: 1,
                        online: 2,
                        performance: 2,
                        reserved: 1,
                        allowed: 2,
                    }
                ),
                "{error}"
            );
            std::fs::remove_dir_all(root).unwrap();
        }

        #[test]
        fn refuses_an_affinity_that_leaves_only_core_0_and_e_cores() {
            let root = fake_sysfs(("only-slow", &I9_12900KS, &I9_12900KS_E));
            let error = Topology::from_sysfs(&root, &[0, 1, 16, 17]).unwrap_err();
            assert!(
                matches!(
                    error,
                    TopologyError::TooFew {
                        usable: 0,
                        online: 24,
                        performance: 16,
                        reserved: 2,
                        allowed: 4,
                    }
                ),
                "{error}"
            );
            let text = error.to_string();
            assert!(text.contains("needs 2 hardware threads"), "{text}");
            assert!(text.contains("can use 0"), "{text}");
            std::fs::remove_dir_all(root).unwrap();
        }

        #[test]
        fn leaves_out_the_core_of_cpu_0_and_puts_the_fastest_first() {
            let root = fake_sysfs((
                "adjacent",
                &[
                    (&[0, 1], 5_500),
                    (&[2, 3], 5_200),
                    (&[4, 5], 5_200),
                    (&[6, 7], 5_500),
                ],
                &[8, 9],
            ));
            let topology = Topology::from_sysfs(&root, &EVERY_CPU).unwrap();
            assert_eq!(topology.reserved, [0, 1]);
            assert_eq!(topology.performance, [6, 2, 4]);
            assert_eq!(topology.siblings, [7, 3, 5]);
            assert_eq!(topology.efficiency, [8, 9]);
            std::fs::remove_dir_all(root).unwrap();
        }

        #[test]
        fn finds_the_second_thread_of_cpu_0_in_another_numbering() {
            let root = fake_sysfs((
                "apart",
                &[
                    (&[0, 4], 5_000),
                    (&[1, 5], 5_000),
                    (&[2, 6], 5_000),
                    (&[3, 7], 5_000),
                ],
                &[8],
            ));
            let topology = Topology::from_sysfs(&root, &EVERY_CPU).unwrap();
            assert_eq!(topology.reserved, [0, 4]);
            assert_eq!(topology.performance, [1, 2, 3]);
            assert_eq!(topology.siblings, [5, 6, 7]);
            std::fs::remove_dir_all(root).unwrap();
        }

        #[test]
        fn never_gives_an_engine_thread_core_0_or_an_e_core() {
            let root = fake_sysfs((
                "engine",
                &[(&[0, 1], 5_500), (&[2, 3], 5_200), (&[4, 5], 5_300)],
                &[6, 7],
            ));
            let topology = Topology::from_sysfs(&root, &EVERY_CPU).unwrap();
            let engine = topology.engine();
            for cpu in engine.pool.iter().chain(&engine.swap) {
                assert!((2..6).contains(cpu), "cpu{cpu}");
                assert!(!engine.background.contains(cpu));
            }

            assert_eq!(
                engine.pool[0], 4,
                "the window thread is not on the fastest core"
            );
            assert_eq!(engine.background, [0, 1, 6, 7]);
            let mut all = topology.all();
            all.sort_unstable();
            assert_eq!(all, [0, 1, 2, 3, 4, 5, 6, 7]);
            std::fs::remove_dir_all(root).unwrap();
        }

        #[test]
        #[ignore = "reads this machine's sysfs, which must be an i9-12900KS"]
        fn sees_seven_usable_p_cores_and_eight_e_cores() {
            check_i9_12900ks(&Topology::detect().unwrap());
        }
    }

    mod confine {
        use super::super::{allowed_cpus, confine_current_thread, current_affinity};

        #[test]
        #[cfg_attr(
            target_os = "macos",
            ignore = "macOS has no thread affinity; a thread asks for a class of cores instead"
        )]
        fn does_not_change_what_the_process_may_use() {
            std::thread::spawn(|| {
                let before = current_affinity().unwrap();
                let last = before[before.len() - 1];
                confine_current_thread(&[last]).unwrap();
                assert_eq!(current_affinity().unwrap(), [last]);
                assert_eq!(allowed_cpus().unwrap(), before);
            })
            .join()
            .unwrap();
        }

        #[test]
        fn an_empty_list_is_refused() {
            assert!(confine_current_thread(&[]).is_err());
        }
    }
}

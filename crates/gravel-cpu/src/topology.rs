//! The CPU layout, read from sysfs, and which threads run where.
//!
//! The owner's rule, applied here and nowhere else: a thread that matters for speed runs on a P-core, and never
//! on the core that holds cpu0, because the system puts its own work there. [`Topology`] therefore lists that
//! core apart, so no caller can pin to it by accident, and [`Topology::engine`] hands out the rest.
//!
//! On a hybrid Intel CPU the kernel lists the P-cores. On any other CPU every core counts as a performance core,
//! the fastest first by the maximum that the frequency driver reports. Only an i9-12900KS was measured. Unmeasured:
//!
//! - **Several L3 domains** (a Ryzen with two CCDs): the pool spreads over all of them, as if they were one.
//! - **Compact cores of the same kind** (Zen 5c): they count as performance cores, after the faster ones.
//! - **A hybrid CPU whose kernel does not list the kinds**, as in a virtual machine without performance counters:
//!   it looks like any other CPU, so its E-cores count as performance cores.

use std::path::Path;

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
    /// The kernel refused an affinity change.
    #[error("cannot pin to CPU {cpu}: {source}")]
    Pin {
        /// The CPU.
        cpu: usize,
        /// The cause.
        source: std::io::Error,
    },
}

/// The logical CPUs of this machine, by kind. The core that holds cpu0 is in none of the lists but `reserved`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Topology {
    /// The hardware threads of the core that holds cpu0, left to the system.
    pub reserved: Vec<usize>,
    /// The first hardware thread of each other P-core, the fastest cores first, then by number.
    pub performance: Vec<usize>,
    /// The second hardware thread of each of those cores, in the same order.
    pub siblings: Vec<usize>,
    /// The other E-cores, the low-power ones included. Empty on a CPU that is not hybrid.
    pub efficiency: Vec<usize>,
}

/// Which CPUs the engine's threads are pinned to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineCpus {
    /// One P-core each for the thread that launches windows, which comes first, and the workers that help it
    /// with missed experts. This is what `PoolConfig::cpus` takes.
    pub pool: Vec<usize>,
    /// For the swap thread of each card.
    pub swap: Vec<usize>,
    /// Where threads that do light work belong: the reserved core and the E-cores.
    pub background: Vec<usize>,
}

impl Topology {
    /// Reads the layout of this machine.
    ///
    /// # Errors
    /// [`TopologyError`] if sysfs does not describe the CPU as expected.
    pub fn detect() -> Result<Self, TopologyError> {
        Self::from_sysfs(Path::new("/sys/devices"))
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
            if threads.iter().min() == Some(&cpu) && !reserved.contains(&cpu) {
                // Without a frequency driver all cores count as equally fast.
                let speed = std::fs::read_to_string(cpu_dir(cpu).join("cpufreq/cpuinfo_max_freq"))
                    .ok()
                    .and_then(|text| text.trim().parse().ok())
                    .unwrap_or(0);
                cores.push((speed, threads));
            }
        }

        cores.sort_by_key(|(speed, threads)| (std::cmp::Reverse(*speed), threads[0]));
        let efficiency = online
            .into_iter()
            .filter(|cpu| !fast.contains(cpu) && !reserved.contains(cpu))
            .collect();
        Ok(Self {
            reserved,
            performance: cores.iter().map(|(_, threads)| threads[0]).collect(),
            siblings: cores
                .iter()
                .filter_map(|(_, threads)| threads.get(1).copied())
                .collect(),
            efficiency,
        })
    }

    /// Which CPUs the engine's threads are pinned to.
    #[must_use]
    pub fn engine(&self) -> EngineCpus {
        EngineCpus {
            pool: self.performance.clone(),
            // The second thread of the last pool cores. Measured with swaps running, it makes no difference to
            // the window time whether they share a core with the window thread or with a worker, and a core of
            // their own is worse, because the pool loses it.
            swap: self.siblings.iter().rev().copied().collect(),
            background: [self.reserved.clone(), self.efficiency.clone()].concat(),
        }
    }

    /// Every CPU, for work that may use the whole machine, such as loading.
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

/// Pins the calling thread to one logical CPU.
///
/// # Errors
/// [`TopologyError::Pin`] if the kernel refuses, for example because a cgroup excludes the CPU.
pub fn pin_current_thread(cpu: usize) -> Result<(), TopologyError> {
    confine_current_thread(&[cpu])
}

/// Lets the calling thread, and the threads it starts from now on, run only on these logical CPUs.
///
/// # Errors
/// [`TopologyError::Pin`] with the first CPU of the list if the kernel refuses.
pub fn confine_current_thread(cpus: &[usize]) -> Result<(), TopologyError> {
    // SAFETY: an all-zero `cpu_set_t` is a valid empty set.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    for cpu in cpus {
        // SAFETY: `CPU_SET` checks the index against the size of the set and writes inside it.
        unsafe { libc::CPU_SET(*cpu, &mut set) };
    }

    // SAFETY: the pointer and size describe the local set, and pid 0 is the calling thread.
    let status =
        unsafe { libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &raw const set) };
    if status != 0 {
        return Err(TopologyError::Pin {
            cpu: cpus.first().copied().unwrap_or_default(),
            source: std::io::Error::last_os_error(),
        });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Topology, parse_cpu_list};
    use std::path::{Path, PathBuf};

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
        use super::{Path, Topology, fake_sysfs};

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
            let topology = Topology::from_sysfs(&root).unwrap();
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
            let topology = Topology::from_sysfs(&root).unwrap();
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
            let topology = Topology::from_sysfs(&root).unwrap();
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
            let topology = Topology::from_sysfs(Path::new("/sys/devices")).unwrap();
            assert_eq!(topology.reserved, [0, 1]);
            assert_eq!(topology.performance, [12, 14, 2, 4, 6, 8, 10]);
            assert_eq!(topology.siblings, [13, 15, 3, 5, 7, 9, 11]);
            assert_eq!(topology.efficiency, [16, 17, 18, 19, 20, 21, 22, 23]);
        }
    }

    mod confine {
        use super::super::confine_current_thread;

        #[test]
        fn an_empty_list_is_refused() {
            assert!(confine_current_thread(&[]).is_err());
        }
    }
}

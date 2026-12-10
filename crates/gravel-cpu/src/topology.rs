//! The hybrid CPU layout, read from sysfs, and the order in which threads take cores.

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
    /// More threads were requested than the policy has cores for.
    #[error("{requested} threads requested, but {order:?} offers {available} CPUs")]
    TooManyThreads {
        /// Threads requested.
        requested: usize,
        /// CPUs the policy offers.
        available: usize,
        /// The policy.
        order: CoreOrder,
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

/// The order in which threads take logical CPUs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreOrder {
    /// P-core first threads, then P-core siblings. Never an E-core.
    PerformanceOnly,
    /// P-core first threads, then E-cores, then P-core siblings.
    PhysicalFirst,
    /// E-cores only.
    EfficiencyOnly,
}

/// The logical CPUs of this machine, by kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Topology {
    /// The first hardware thread of each P-core.
    pub performance: Vec<usize>,
    /// The second hardware thread of each P-core.
    pub siblings: Vec<usize>,
    /// The E-cores.
    pub efficiency: Vec<usize>,
}

impl Topology {
    /// Reads the layout of this machine.
    ///
    /// # Errors
    /// [`TopologyError`] if sysfs does not describe a hybrid CPU as expected.
    pub fn detect() -> Result<Self, TopologyError> {
        Self::from_sysfs(Path::new("/sys/devices"))
    }

    /// Reads the layout under a sysfs `devices` directory.
    ///
    /// # Errors
    /// [`TopologyError`] if a file is missing or malformed.
    pub fn from_sysfs(root: &Path) -> Result<Self, TopologyError> {
        let core_cpus = read_list(&root.join("cpu_core/cpus"))?;
        let efficiency = read_list(&root.join("cpu_atom/cpus"))?;
        let mut performance = Vec::new();
        let mut siblings = Vec::new();
        for cpu in core_cpus {
            let path = root.join(format!("system/cpu/cpu{cpu}/topology/thread_siblings_list"));
            let thread_group = read_list(&path)?;
            match thread_group.iter().min() {
                Some(first) if *first == cpu => performance.push(cpu),
                _ => siblings.push(cpu),
            }
        }

        Ok(Self {
            performance,
            siblings,
            efficiency,
        })
    }

    /// The first `threads` logical CPUs of an order. The caller's thread takes the first.
    ///
    /// # Errors
    /// [`TopologyError::TooManyThreads`] rather than a silently smaller set.
    pub fn cpus_for(
        &self,
        (order, threads): (CoreOrder, usize),
    ) -> Result<Vec<usize>, TopologyError> {
        let mut cpus = match order {
            CoreOrder::PerformanceOnly => {
                [self.performance.clone(), self.siblings.clone()].concat()
            }
            CoreOrder::PhysicalFirst => [
                self.performance.clone(),
                self.efficiency.clone(),
                self.siblings.clone(),
            ]
            .concat(),
            CoreOrder::EfficiencyOnly => self.efficiency.clone(),
        };
        if threads > cpus.len() {
            return Err(TopologyError::TooManyThreads {
                requested: threads,
                available: cpus.len(),
                order,
            });
        }

        cpus.truncate(threads);
        Ok(cpus)
    }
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
    // SAFETY: an all-zero `cpu_set_t` is a valid empty set.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: `CPU_SET` checks the index against the size of the set and writes inside it.
    unsafe { libc::CPU_SET(cpu, &mut set) };
    // SAFETY: the pointer and size describe the local set, and pid 0 is the calling thread.
    let status =
        unsafe { libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &raw const set) };
    if status != 0 {
        return Err(TopologyError::Pin {
            cpu,
            source: std::io::Error::last_os_error(),
        });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{CoreOrder, Topology, TopologyError, parse_cpu_list};
    use std::path::Path;

    /// A layout like the i9-12900KS.
    fn layout() -> Topology {
        Topology {
            performance: vec![0, 2, 4, 6],
            siblings: vec![1, 3, 5, 7],
            efficiency: vec![8, 9],
        }
    }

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

    mod cpus_for_order {
        use super::{CoreOrder, TopologyError, layout};

        #[test]
        fn physical_first_prefers_e_cores_over_siblings() {
            let cpus = layout().cpus_for((CoreOrder::PhysicalFirst, 7)).unwrap();
            assert_eq!(cpus, [0, 2, 4, 6, 8, 9, 1]);
        }

        #[test]
        fn performance_only_never_uses_an_e_core() {
            let cpus = layout().cpus_for((CoreOrder::PerformanceOnly, 8)).unwrap();
            assert_eq!(cpus, [0, 2, 4, 6, 1, 3, 5, 7]);
        }

        #[test]
        fn refuses_rather_than_shrinks() {
            let result = layout().cpus_for((CoreOrder::EfficiencyOnly, 3));
            assert!(matches!(result, Err(TopologyError::TooManyThreads { .. })));
        }
    }

    mod from_sysfs_machine {
        use super::{Path, Topology};

        #[test]
        #[ignore = "reads this machine's sysfs, which must be an i9-12900KS"]
        fn sees_eight_p_cores_with_siblings_and_eight_e_cores() {
            let topology = Topology::from_sysfs(Path::new("/sys/devices")).unwrap();
            assert_eq!(topology.performance, [0, 2, 4, 6, 8, 10, 12, 14]);
            assert_eq!(topology.siblings, [1, 3, 5, 7, 9, 11, 13, 15]);
            assert_eq!(topology.efficiency, [16, 17, 18, 19, 20, 21, 22, 23]);
        }
    }
}

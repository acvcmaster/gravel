//! Which CPUs the engine's threads use, if the user chooses some of them.
//!
//! The rule of [`super::topology`] holds for a choice too: only performance cores, and never the core of CPU 0. A choice
//! that breaks it is refused, not corrected.

use std::path::Path;

use crate::topology::{Census, EngineCpus, Topology, TopologyError, allowed_cpus};

/// What the user chose. The default leaves everything to [`Topology::engine`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CpuChoice {
    /// The logical CPUs for the pinned threads, or all that the rule allows.
    pub cpus: Option<Vec<usize>>,
    /// Threads that run windows and missed experts, the one that launches windows included, or one for each core.
    pub threads: Option<usize>,
}

/// A choice that cannot be honoured.
#[derive(Debug, thiserror::Error)]
pub enum ChoiceError {
    /// The layout is unknown, or too small without any choice.
    #[error(transparent)]
    Topology(#[from] TopologyError),
    /// Chosen CPUs that no thread of the engine may use.
    #[error(
        "the engine's threads cannot run on CPUs {refused:?}: they run only on performance cores, and never on the core \
         of CPU 0, which is left to the system with CPUs {reserved:?}. Choose from {usable:?}"
    )]
    Refused {
        /// Those CPUs.
        refused: Vec<usize>,
        /// The CPUs of the core that is left to the system, as far as this process may use them.
        reserved: Vec<usize>,
        /// What may be chosen.
        usable: Vec<usize>,
    },
    /// Too few CPUs.
    #[error(
        "CPUs {0:?} are too few: the engine needs 2, one to run windows and one to swap experts"
    )]
    TooFew(Vec<usize>),
    /// A list of CPUs on a system that cannot pin threads to chosen CPUs (macOS on Apple Silicon).
    #[error(
        "this system cannot pin threads to chosen CPUs, so --cpus cannot be honoured; leave it out, and the engine runs \
         one thread on each performance core but one"
    )]
    NoAffinity,
    /// More threads than cores, or none.
    #[error(
        "{asked} threads for windows and missed experts, but there are 1 to {most} with one on each core"
    )]
    Threads {
        /// What was chosen.
        asked: usize,
        /// The most there can be.
        most: usize,
    },
}

impl CpuChoice {
    /// The CPUs of the engine's threads on this machine.
    ///
    /// # Errors
    ///
    /// [`ChoiceError`] if the layout is unknown or the choice cannot be honoured.
    pub fn resolve(&self) -> Result<EngineCpus, ChoiceError> {
        if crate::platform::NO_AFFINITY && self.cpus.is_some() {
            return Err(ChoiceError::NoAffinity);
        }

        self.resolve_with((&Census::detect()?, allowed_cpus()?))
    }

    /// As [`Self::resolve`], for a sysfs `devices` directory and a process that may use the `allowed` CPUs.
    ///
    /// # Errors
    ///
    /// As [`Self::resolve`].
    pub fn resolve_in(
        &self,
        (root, allowed): (&Path, &[usize]),
    ) -> Result<EngineCpus, ChoiceError> {
        self.resolve_with((&Census::from_sysfs(root)?, allowed))
    }

    /// As [`Self::resolve`], for a census of the machine and a process that may use the `allowed` CPUs.
    ///
    /// # Errors
    ///
    /// As [`Self::resolve`].
    pub fn resolve_with(
        &self,
        (census, allowed): (&Census, &[usize]),
    ) -> Result<EngineCpus, ChoiceError> {
        let whole = Topology::from_census((census, allowed))?;
        let mut cpus = match &self.cpus {
            None => whole.engine(),
            Some(chosen) => {
                let mut usable = [whole.performance.as_slice(), &whole.siblings].concat();
                usable.sort_unstable();
                let refused: Vec<usize> = chosen
                    .iter()
                    .copied()
                    .filter(|cpu| !usable.contains(cpu))
                    .collect();
                if !refused.is_empty() {
                    return Err(ChoiceError::Refused {
                        refused,
                        reserved: whole.reserved,
                        usable,
                    });
                }

                if chosen.len() < 2 {
                    return Err(ChoiceError::TooFew(chosen.clone()));
                }

                // Light work stays where it would be without a choice.
                EngineCpus {
                    background: whole.engine().background,
                    ..Topology::from_census((census, chosen))?.engine()
                }
            }
        };
        if let Some(asked) = self.threads {
            let most = cpus.pool.len();
            if asked == 0 || asked > most {
                return Err(ChoiceError::Threads { asked, most });
            }

            cpus.pool.truncate(asked);
        }

        Ok(cpus)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::{ChoiceError, CpuChoice, EngineCpus};

    /// Writes a `/sys/devices` with performance cores of two threads, 0 and 1, 2 and 3 and so on, and then efficiency
    /// cores.
    fn machine((name, cores, efficiency): (&str, usize, usize)) -> PathBuf {
        let root =
            std::env::temp_dir().join(format!("gravel-choice-{name}-{}", std::process::id()));
        drop(std::fs::remove_dir_all(&root));
        let write = |path: PathBuf, text: String| {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        };
        let fast = 2 * cores;
        let last = fast + efficiency - 1;
        write(root.join("cpu_core/cpus"), format!("0-{}", fast - 1));
        write(root.join("cpu_atom/cpus"), format!("{fast}-{last}"));
        write(root.join("system/cpu/online"), format!("0-{last}"));
        for cpu in 0..=last {
            let first = cpu / 2 * 2;
            let threads = if cpu < fast {
                format!("{first}-{}", first + 1)
            } else {
                cpu.to_string()
            };
            let file = format!("system/cpu/cpu{cpu}/topology/thread_siblings_list");
            write(root.join(file), threads);
        }

        root
    }

    /// Resolves a choice on a machine with 4 performance cores and 4 efficiency cores.
    fn resolve((name, choice): (&str, CpuChoice)) -> Result<EngineCpus, ChoiceError> {
        let root = machine((name, 4, 4));
        let allowed: Vec<usize> = (0..12).collect();
        let resolved = choice.resolve_in((&root, &allowed));
        std::fs::remove_dir_all(root).unwrap();
        resolved
    }

    /// A choice of CPUs.
    fn only(cpus: &[usize]) -> CpuChoice {
        CpuChoice {
            cpus: Some(cpus.to_vec()),
            threads: None,
        }
    }

    mod resolve_choice {
        use super::*;

        #[test]
        fn changes_nothing_by_default() {
            let cpus = resolve(("default", CpuChoice::default())).unwrap();
            assert_eq!((cpus.pool, cpus.swap), (vec![2, 4, 6], vec![7, 5, 3]));
            assert_eq!(cpus.background, [0, 1, 8, 9, 10, 11]);
        }

        #[test]
        fn uses_only_the_chosen_cpus_for_pinned_threads() {
            let cpus = resolve(("some", only(&[2, 3, 6]))).unwrap();
            assert_eq!((cpus.pool, cpus.swap), (vec![2, 6], vec![3]));
            assert_eq!(cpus.background, [0, 1, 8, 9, 10, 11]);
            // Without a second thread of a core, the last core goes to the swaps.
            let cpus = resolve(("firsts", only(&[2, 4, 6]))).unwrap();
            assert_eq!((cpus.pool, cpus.swap), (vec![2, 4], vec![6]));
            // A second thread alone stands for its core.
            let cpus = resolve(("second", only(&[3, 4]))).unwrap();
            assert_eq!((cpus.pool, cpus.swap), (vec![3], vec![4]));
        }

        #[test]
        fn refuses_the_core_of_cpu_0_and_efficiency_cores() {
            for (name, bad) in [("zero", 0), ("sibling", 1), ("efficiency", 8), ("none", 99)] {
                let error = resolve((name, only(&[2, bad, 4]))).unwrap_err();
                let ChoiceError::Refused {
                    refused, usable, ..
                } = error
                else {
                    panic!("{name}: {error}");
                };
                assert_eq!((refused, usable), (vec![bad], vec![2, 3, 4, 5, 6, 7]));
            }
        }

        #[test]
        fn refuses_a_single_cpu() {
            let error = resolve(("single", only(&[2]))).unwrap_err();
            assert!(matches!(error, ChoiceError::TooFew(_)), "{error}");
        }

        #[test]
        fn limits_the_threads_to_the_cores() {
            let with = |threads| CpuChoice {
                threads: Some(threads),
                ..CpuChoice::default()
            };
            let cpus = resolve(("threads", with(1))).unwrap();
            assert_eq!((cpus.pool, cpus.swap), (vec![2], vec![7, 5, 3]));
            for asked in [0, 4] {
                let error = resolve(("too-many", with(asked))).unwrap_err();
                assert!(
                    matches!(error, ChoiceError::Threads { most: 3, .. }),
                    "{error}"
                );
            }
        }
    }
}

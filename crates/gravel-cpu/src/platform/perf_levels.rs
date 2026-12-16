//! The census of an Apple Silicon CPU from its performance levels (`sysctl hw.perflevel*`), in plain Rust so that it is
//! tested on every system.
//!
//! macOS has no thread affinity on Apple Silicon and does not number its cores for programs, so the numbers here are the
//! engine's own: the performance cores first, `0..performance`, then the efficiency cores. Apple's cores have one
//! hardware thread each. CPU 0 is then a performance core, and the census leaves it to the system as on the other
//! systems, so the engine gets one thread on each performance core but one (`docs/spec/macos.md`).

#![cfg_attr(
    not(target_os = "macos"),
    allow(dead_code, reason = "used by the macOS side, tested everywhere")
)]

use crate::topology::Census;

/// The census of a CPU with `performance` cores of the fastest level and `efficiency` cores of the others.
pub(crate) fn census_of_levels((performance, efficiency): (usize, usize)) -> Census {
    let online: Vec<usize> = (0..performance + efficiency).collect();
    let fast: Vec<usize> = (0..performance).collect();
    Census {
        online,
        reserved: fast.iter().copied().take(1).collect(),
        cores: fast.iter().skip(1).map(|cpu| (0, vec![*cpu])).collect(),
        fast,
    }
}

/// Whether every CPU of a list is an efficiency core, in the numbering of [`census_of_levels`].
pub(crate) fn only_efficiency((cpus, performance): (&[usize], usize)) -> bool {
    !cpus.is_empty() && cpus.iter().all(|cpu| *cpu >= performance)
}

#[cfg(test)]
mod tests {
    use super::{census_of_levels, only_efficiency};
    use crate::topology::Topology;

    mod census {
        use super::{Topology, census_of_levels};

        #[test]
        fn gives_the_engine_every_performance_core_but_cpu_0_and_never_an_efficiency_core() {
            // An M1: 4 performance and 4 efficiency cores.
            let census = census_of_levels((4, 4));
            assert_eq!(census.online, (0..8).collect::<Vec<_>>());
            let allowed: Vec<usize> = (0..8).collect();
            let topology = Topology::from_census((&census, &allowed)).unwrap();
            let engine = topology.engine();
            assert_eq!(topology.reserved, [0]);
            assert_eq!(topology.efficiency, [4, 5, 6, 7]);
            assert!(
                engine
                    .pool
                    .iter()
                    .chain(&engine.swap)
                    .all(|cpu| (1..4).contains(cpu))
            );
        }

        #[test]
        fn refuses_a_cpu_with_too_few_performance_cores() {
            let census = census_of_levels((2, 4));
            let allowed: Vec<usize> = (0..6).collect();
            assert!(Topology::from_census((&census, &allowed)).is_err());
        }

        #[test]
        fn treats_a_cpu_of_one_level_as_all_performance_cores() {
            let census = census_of_levels((8, 0));
            assert_eq!(census.fast.len(), 8);
            assert_eq!(census.cores.len(), 7);
        }
    }

    mod efficiency_lists {
        use super::only_efficiency;

        #[test]
        fn are_lists_of_efficiency_cores_only() {
            assert!(only_efficiency((&[4, 7], 4)));
            assert!(!only_efficiency((&[3, 4], 4)));
            assert!(!only_efficiency((&[], 4)));
        }
    }
}

//! The processor records of Windows and the layout made from them, in plain Rust without Windows, so that their tests
//! run on Linux too.

#![cfg_attr(
    not(windows),
    allow(dead_code, reason = "used by the Windows side, and tested everywhere")
)]

use crate::topology::Census;

/// Logical CPUs in a processor group, the bits of its affinity mask.
pub(crate) const GROUP_CPUS: usize = 64;
/// `RelationProcessorCore`.
const RELATION_PROCESSOR_CORE: u32 = 0;
/// Bytes of a `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` before its `PROCESSOR_RELATIONSHIP`.
const RECORD_HEADER: usize = 8;
/// Offset of `EfficiencyClass` in a record.
const EFFICIENCY_AT: usize = RECORD_HEADER + 1;
/// Offset of `GroupCount` in a record.
const GROUP_COUNT_AT: usize = RECORD_HEADER + 22;
/// Offset of the first `GROUP_AFFINITY` in a record.
const GROUP_MASKS_AT: usize = RECORD_HEADER + 24;
/// Bytes of one `GROUP_AFFINITY`: the mask, the group and padding.
const GROUP_AFFINITY_BYTES: usize = 16;

/// One physical core, as Windows describes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CoreRecord {
    /// `EfficiencyClass`: higher is faster. All zero on a CPU that is not hybrid.
    pub(crate) efficiency: u8,
    /// Its logical CPUs, numbered `64 * group + bit`, in order.
    pub(crate) threads: Vec<usize>,
}

/// The logical CPUs of an affinity mask in a group.
pub(crate) fn cpus_of_mask((group, mask): (u16, u64)) -> Vec<usize> {
    (0..GROUP_CPUS)
        .filter(|bit| mask & (1 << bit) != 0)
        .map(|bit| usize::from(group) * GROUP_CPUS + bit)
        .collect()
}

/// The group and affinity mask of logical CPUs, or `None` if the list is empty or spans groups.
pub(crate) fn mask_of_cpus(cpus: &[usize]) -> Option<(u16, u64)> {
    let group = cpus.first()? / GROUP_CPUS;
    if cpus.iter().any(|cpu| cpu / GROUP_CPUS != group) {
        return None;
    }

    let mask = cpus
        .iter()
        .fold(0u64, |mask, cpu| mask | (1 << (cpu % GROUP_CPUS)));
    Some((u16::try_from(group).ok()?, mask))
}

/// Reads a little-endian number of `N` bytes at `at`.
fn bytes_at<const N: usize>(buffer: &[u8], at: usize) -> Option<[u8; N]> {
    buffer.get(at..at + N)?.try_into().ok()
}

/// The cores in a buffer that `GetLogicalProcessorInformationEx(RelationProcessorCore, ...)` filled, in its order.
/// `None` if a record is cut short or claims to be smaller than its contents.
pub(crate) fn parse_cores(buffer: &[u8]) -> Option<Vec<CoreRecord>> {
    let mut cores = Vec::new();
    let mut at = 0;
    while at < buffer.len() {
        let relation = u32::from_le_bytes(bytes_at(buffer, at)?);
        let size = u32::from_le_bytes(bytes_at(buffer, at + 4)?) as usize;
        let record = buffer.get(at..at.checked_add(size)?)?;
        if relation == RELATION_PROCESSOR_CORE {
            let efficiency = *record.get(EFFICIENCY_AT)?;
            let groups = usize::from(u16::from_le_bytes(bytes_at(record, GROUP_COUNT_AT)?));
            let mut threads = Vec::new();
            for index in 0..groups {
                let entry = GROUP_MASKS_AT + index * GROUP_AFFINITY_BYTES;
                let mask = u64::from_le_bytes(bytes_at(record, entry)?);
                let group = u16::from_le_bytes(bytes_at(record, entry + 8)?);
                threads.extend(cpus_of_mask((group, mask)));
            }

            threads.sort_unstable();
            cores.push(CoreRecord {
                efficiency,
                threads,
            });
        }

        if size == 0 {
            return None;
        }

        at += size;
    }

    Some(cores)
}

/// The census of a machine from its cores. The P-cores are those of the highest efficiency class; if all cores have
/// the same class, all are. All count as equally fast.
pub(crate) fn census_of(cores: &[CoreRecord]) -> Census {
    let mut online: Vec<usize> = cores
        .iter()
        .flat_map(|core| core.threads.iter().copied())
        .collect();
    online.sort_unstable();
    let fastest = cores.iter().map(|core| core.efficiency).max().unwrap_or(0);
    let is_fast = |core: &&CoreRecord| core.efficiency == fastest;
    let mut fast: Vec<usize> = cores
        .iter()
        .filter(is_fast)
        .flat_map(|core| core.threads.iter().copied())
        .collect();
    fast.sort_unstable();
    let reserved = cores
        .iter()
        .find(|core| core.threads.contains(&0))
        .map_or_else(Vec::new, |core| core.threads.clone());
    let others = cores
        .iter()
        .filter(is_fast)
        .filter(|core| !core.threads.is_empty() && !core.threads.contains(&0))
        .map(|core| (0, core.threads.clone()))
        .collect();
    Census {
        online,
        fast,
        reserved,
        cores: others,
    }
}

#[cfg(test)]
mod tests {
    use super::{GROUP_AFFINITY_BYTES, GROUP_MASKS_AT};

    /// A `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` of a core with these group masks.
    fn core_record((efficiency, masks): (u8, &[(u16, u64)])) -> Vec<u8> {
        let size = GROUP_MASKS_AT + masks.len().max(1) * GROUP_AFFINITY_BYTES;
        let mut record = vec![0u8; size];
        record[4..8].copy_from_slice(&u32::try_from(size).unwrap().to_le_bytes());
        record[8] = u8::from(masks.iter().map(|(_, mask)| mask.count_ones()).sum::<u32>() > 1);
        record[9] = efficiency;
        record[30..32].copy_from_slice(&u16::try_from(masks.len()).unwrap().to_le_bytes());
        for (index, (group, mask)) in masks.iter().enumerate() {
            let at = GROUP_MASKS_AT + index * GROUP_AFFINITY_BYTES;
            record[at..at + 8].copy_from_slice(&mask.to_le_bytes());
            record[at + 8..at + 10].copy_from_slice(&group.to_le_bytes());
        }

        record
    }

    /// The records of a hybrid CPU like an i9-12900KS as Windows numbers it: eight P-cores with two threads each,
    /// then eight E-cores, P-cores of class 1 and E-cores of class 0.
    fn hybrid() -> Vec<u8> {
        let p_cores = (0..8u64).map(|core| (1u8, vec![(0u16, 0b11u64 << (2 * core))]));
        let e_cores = (16..24u64).map(|cpu| (0u8, vec![(0u16, 1u64 << cpu)]));
        p_cores
            .chain(e_cores)
            .flat_map(|(class, masks)| core_record((class, &masks)))
            .collect()
    }

    mod parse_cores {
        use super::super::{CoreRecord, parse_cores};
        use super::{core_record, hybrid};

        #[test]
        fn reads_the_class_and_threads_of_each_core() {
            let cores = parse_cores(&hybrid()).unwrap();
            assert_eq!(cores.len(), 16);
            assert_eq!(
                cores[0],
                CoreRecord {
                    efficiency: 1,
                    threads: vec![0, 1]
                }
            );
            assert_eq!(
                cores[15],
                CoreRecord {
                    efficiency: 0,
                    threads: vec![23]
                }
            );
        }

        #[test]
        fn numbers_cpus_of_a_second_group_after_the_first() {
            let cores = parse_cores(&core_record((0, &[(1, 0b101)]))).unwrap();
            assert_eq!(cores[0].threads, [64, 66]);
        }

        #[test]
        fn skips_other_relations_and_refuses_cut_records() {
            let mut buffer = core_record((0, &[(0, 0b1)]));
            buffer[0] = 2;
            buffer.extend(core_record((0, &[(0, 0b10)])));
            let cores = parse_cores(&buffer).unwrap();
            assert_eq!(cores.len(), 1);
            assert_eq!(cores[0].threads, [1]);
            buffer.truncate(buffer.len() - 3);
            assert_eq!(parse_cores(&buffer), None);
            let mut empty = core_record((0, &[(0, 1)]));
            empty[4..8].fill(0);
            assert_eq!(parse_cores(&empty), None);
        }
    }

    mod masks {
        use super::super::{cpus_of_mask, mask_of_cpus};

        #[test]
        fn round_trip_within_a_group_and_refuse_two_groups() {
            assert_eq!(cpus_of_mask((0, 0b1010)), [1, 3]);
            assert_eq!(mask_of_cpus(&[1, 3]), Some((0, 0b1010)));
            assert_eq!(mask_of_cpus(&[65, 64]), Some((1, 0b11)));
            assert_eq!(mask_of_cpus(&[63, 64]), None);
            assert_eq!(mask_of_cpus(&[]), None);
            assert_eq!(cpus_of_mask((0, u64::MAX)).len(), 64);
        }
    }

    mod census_of {
        use super::super::{CoreRecord, census_of, parse_cores};
        use super::hybrid;
        use crate::topology::Topology;

        #[test]
        fn gives_a_hybrid_cpu_its_p_cores_without_core_0() {
            let census = census_of(&parse_cores(&hybrid()).unwrap());
            assert_eq!(census.online, (0..24).collect::<Vec<_>>());
            assert_eq!(census.fast, (0..16).collect::<Vec<_>>());
            assert_eq!(census.reserved, [0, 1]);
            let all: Vec<usize> = (0..64).collect();
            let topology = Topology::from_census((&census, &all)).unwrap();
            assert_eq!(topology.reserved, [0, 1]);
            assert_eq!(topology.performance, [2, 4, 6, 8, 10, 12, 14]);
            assert_eq!(topology.siblings, [3, 5, 7, 9, 11, 13, 15]);
            assert_eq!(topology.efficiency, (16..24).collect::<Vec<_>>());
            let engine = topology.engine();
            assert!(
                engine
                    .pool
                    .iter()
                    .chain(&engine.swap)
                    .all(|cpu| (2..16).contains(cpu))
            );
        }

        #[test]
        fn counts_every_core_of_a_cpu_that_is_not_hybrid() {
            let cores: Vec<CoreRecord> = (0..4)
                .map(|core| CoreRecord {
                    efficiency: 0,
                    threads: vec![core, core + 4],
                })
                .collect();
            let census = census_of(&cores);
            assert_eq!(census.fast, (0..8).collect::<Vec<_>>());
            assert_eq!(census.reserved, [0, 4]);
            let topology = Topology::from_census((&census, &[0, 1, 2, 3, 4, 5, 6, 7])).unwrap();
            assert_eq!(topology.performance, [1, 2, 3]);
            assert_eq!(topology.siblings, [5, 6, 7]);
            assert_eq!(topology.efficiency, [0; 0]);
        }

        #[test]
        fn leaves_core_0_out_even_when_it_is_an_e_core() {
            let cores = [
                CoreRecord {
                    efficiency: 0,
                    threads: vec![0],
                },
                CoreRecord {
                    efficiency: 1,
                    threads: vec![1, 2],
                },
                CoreRecord {
                    efficiency: 1,
                    threads: vec![3, 4],
                },
            ];
            let census = census_of(&cores);
            assert_eq!(census.reserved, [0]);
            let topology = Topology::from_census((&census, &[0, 1, 2, 3, 4])).unwrap();
            assert_eq!(topology.performance, [1, 3]);
            assert_eq!(topology.efficiency, [0; 0]);
        }
    }
}

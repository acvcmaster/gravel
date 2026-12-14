//! Which ring slots hold the experts that a card lacks, while a prompt goes through it layer by layer.
//!
//! The ring is a run of slots after those that [`super::residency`] manages. A pass copies every expert of a
//! layer that is not resident into it, just before that layer runs, and the next layers overwrite them in turn.
//! Who goes where is fixed before the pass starts, so one table serves all of it: the entries of a layer are read
//! only while that layer runs.
//!
//! With a second card that runs its own experts in the pass, only what neither card holds is copied. The experts of the
//! peer stay missing from the table, and the main card's plan sends their rows to the peer.

use super::ExpertId;
use gravel_kernels::moe::NOT_RESIDENT;
use gravel_model::geometry::EXPERTS_PER_LAYER;

/// The fewest slots of a ring, so that any layer fits, even one with nothing resident.
pub const MIN_RING: usize = EXPERTS_PER_LAYER;

/// One copy into the ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingCopy {
    /// The expert.
    pub expert: ExpertId,
    /// The slot, counted as the residency table does.
    pub slot: u32,
    /// The layer that used the slot last in this pass. The copy must wait until it has run.
    pub after: Option<usize>,
}

/// Where the ring's slots are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring {
    /// The first slot.
    pub first: u32,
    /// How many there are, at least [`MIN_RING`].
    pub slots: u32,
}

/// The copies of one pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RingPlan {
    /// The residency table for the pass, `[layers][256]`. Only the experts that the peer runs are missing.
    pub table: Vec<u32>,
    /// The copies of each layer. Within a layer `after` never decreases.
    pub layers: Vec<Vec<RingCopy>>,
}

impl RingPlan {
    /// Plans a pass over the layers that `published` has, the table `[layers][256]` that is in force.
    #[must_use]
    pub fn new((published, ring): (&[u32], Ring)) -> Self {
        Self::beside((published, None, ring))
    }

    /// Plans a pass in which a peer runs the experts that it holds and the main card lacks. `peer` is the peer's table
    /// `[layers][256]` as the main card's kernels see it, or `None` without a peer.
    #[must_use]
    pub fn beside((published, peer, ring): (&[u32], Option<&[u32]>, Ring)) -> Self {
        let on_peer = |at: usize| {
            peer.is_some_and(|peer| peer.get(at).is_some_and(|slot| *slot != NOT_RESIDENT))
        };
        let mut table = published.to_vec();
        let mut last_user = vec![None; ring.slots as usize];
        let mut next = 0usize;
        let layers = table
            .chunks_mut(EXPERTS_PER_LAYER)
            .enumerate()
            .map(|(layer, entries)| {
                entries
                    .iter_mut()
                    .enumerate()
                    .filter(|(index, slot)| {
                        **slot == NOT_RESIDENT && !on_peer(layer * EXPERTS_PER_LAYER + index)
                    })
                    .filter_map(|(index, entry)| {
                        let expert = ExpertId::new((layer, index))?;
                        let place = next % last_user.len();
                        next += 1;
                        let slot = ring.first + u32::try_from(place).ok()?;
                        *entry = slot;
                        Some(RingCopy {
                            expert,
                            slot,
                            after: last_user[place].replace(layer),
                        })
                    })
                    .collect()
            })
            .collect();
        Self { table, layers }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod new {
        use super::*;

        /// A ring after 1,000 other slots.
        const RING: Ring = Ring {
            first: 1000,
            slots: 300,
        };

        /// A table of layers in which the first experts are resident, as many as given.
        fn table(resident: &[usize]) -> Vec<u32> {
            resident
                .iter()
                .flat_map(|count| {
                    (0..EXPERTS_PER_LAYER).map(
                        move |expert| {
                            if expert < *count { 7 } else { NOT_RESIDENT }
                        },
                    )
                })
                .collect()
        }

        #[test]
        fn gives_every_missing_expert_a_slot_and_leaves_the_others() {
            let published = table(&[100, 256, 0]);
            let plan = RingPlan::new((&published, RING));
            let counts: Vec<usize> = plan.layers.iter().map(Vec::len).collect();
            assert_eq!(counts, [156, 0, 256]);
            assert!(!plan.table.contains(&NOT_RESIDENT));
            for (before, after) in published.iter().zip(&plan.table) {
                assert!(*before == NOT_RESIDENT || before == after);
            }
        }

        #[test]
        fn never_gives_two_experts_of_a_layer_the_same_slot() {
            let plan = RingPlan::new((&table(&[0; 5]), RING));
            for copies in &plan.layers {
                let mut slots: Vec<u32> = copies.iter().map(|copy| copy.slot).collect();
                slots.sort_unstable();
                slots.dedup();
                assert_eq!(slots.len(), EXPERTS_PER_LAYER);
                assert!(slots.iter().all(|slot| (1000..1300).contains(slot)));
            }
        }

        #[test]
        fn copies_nothing_that_the_peer_holds_and_leaves_it_missing() {
            let published = table(&[100, 0]);
            let peer: Vec<u32> = (0..2 * EXPERTS_PER_LAYER)
                .map(|at| {
                    if at % EXPERTS_PER_LAYER < 200 {
                        3
                    } else {
                        NOT_RESIDENT
                    }
                })
                .collect();
            let plan = RingPlan::beside((&published, Some(&peer), RING));
            let counts: Vec<usize> = plan.layers.iter().map(Vec::len).collect();
            assert_eq!(counts, [56, 56]);
            for (layer, entries) in plan.table.chunks(EXPERTS_PER_LAYER).enumerate() {
                let resident = [100, 0][layer];
                for (expert, slot) in entries.iter().enumerate() {
                    let missing = expert >= resident && expert < 200;
                    assert_eq!(*slot == NOT_RESIDENT, missing, "{layer} {expert}");
                }
            }

            assert_eq!(
                RingPlan::beside((&published, None, RING)),
                RingPlan::new((&published, RING))
            );
        }

        #[test]
        fn a_copy_waits_for_the_last_layer_that_used_its_slot() {
            let plan = RingPlan::new((&table(&[56, 106, 200, 0]), RING));
            let mut user = std::collections::HashMap::new();
            for (layer, copies) in plan.layers.iter().enumerate() {
                for copy in copies {
                    assert_eq!(copy.after, user.insert(copy.slot, layer));
                }

                assert!(copies.is_sorted_by_key(|copy| copy.after));
            }
        }
    }
}

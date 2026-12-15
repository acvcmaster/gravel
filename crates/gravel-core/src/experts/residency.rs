//! Which expert sits in which slot of one card.
//!
//! A slot is never overwritten while a window that may read it is running. Three facts give that:
//!
//! - A few slots are spare, so an expert is copied into a slot that the table does not name.
//! - The table changes only at a boundary between windows. Publishing an expert and evicting its victim happen
//!   in the same change.
//! - The victim's slot is reused only once every window launched before that change has finished.
//!
//! [`Residency::begin_window`] and [`Residency::end_window`] do this for one thread. When another thread
//! prepares the table, it calls [`Residency::propose`] first and [`Residency::adopt`] once the window thread
//! has put the table in force.

use super::ExpertId;
use super::policy::Heat;
use gravel_kernels::moe::NOT_RESIDENT;
use gravel_model::geometry::EXPERTS_TOTAL;
use std::collections::VecDeque;

/// What a slot holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    /// Nothing that anyone reads.
    Free,
    /// A copy in progress, not in the table.
    Loading(ExpertId),
    /// An expert in the table.
    Resident(ExpertId),
    /// An expert that left the table, still readable by windows launched before that.
    Retiring,
}

/// A copy to make.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Load {
    /// The expert.
    pub expert: ExpertId,
    /// The slot to copy it into.
    pub slot: u32,
}

/// A slot count that cannot work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{slots} slots with {spares} spare leave no room for experts, or exceed the table")]
pub struct SlotCountError {
    /// Slots of the card.
    pub slots: usize,
    /// Slots kept free for copies.
    pub spares: usize,
}

/// The slots of one card and the table that its kernels read.
#[derive(Clone, Debug)]
pub struct Residency {
    /// Every slot.
    slots: Vec<Slot>,
    /// The slot of each expert, as the device reads it.
    table: Vec<u32>,
    /// Whether each expert is being copied in.
    loading: Vec<bool>,
    /// How many experts the table may name.
    capacity: usize,
    /// Experts the table names.
    resident: usize,
    /// Windows launched.
    launched: u64,
    /// Windows finished.
    finished: u64,
    /// Copies that landed and wait for a boundary.
    landed: Vec<Load>,
    /// Copies that landed and are not wanted after all: their slots leave with the next proposal.
    discarded: Vec<Load>,
    /// The free slots, the next one to use last.
    free: Vec<u32>,
    /// Slots that left the proposed table, which is not in force yet.
    leaving: Vec<u32>,
    /// The retiring slots with their count of launches, oldest first.
    retiring: VecDeque<(u64, u32)>,
    /// Experts being copied in or landed and not yet published.
    on_the_way: usize,
    /// Whether each expert was already seen while planning. All false between calls.
    seen: Vec<bool>,
}

impl Residency {
    /// An empty card with this many slots, of which `spares` stay free for copies.
    ///
    /// # Errors
    ///
    /// Fails if no slot is left for an expert, or if the count does not fit the table.
    pub fn new((slots, spares): (usize, usize)) -> Result<Self, SlotCountError> {
        let count = match u32::try_from(slots) {
            Ok(count) if spares < slots => count,
            _ => return Err(SlotCountError { slots, spares }),
        };
        Ok(Self {
            slots: vec![Slot::Free; slots],
            table: vec![NOT_RESIDENT; EXPERTS_TOTAL],
            loading: vec![false; EXPERTS_TOTAL],
            capacity: (slots - spares).min(EXPERTS_TOTAL),
            resident: 0,
            launched: 0,
            finished: 0,
            landed: Vec::new(),
            discarded: Vec::new(),
            free: (0..count).rev().collect(),
            leaving: Vec::new(),
            retiring: VecDeque::new(),
            on_the_way: 0,
            seen: vec![false; EXPERTS_TOTAL],
        })
    }

    /// The table, `[40][256]`, as the device must see it from the next window on.
    #[must_use]
    pub fn table(&self) -> &[u32] {
        &self.table
    }

    /// Experts the table names.
    #[must_use]
    pub fn resident(&self) -> usize {
        self.resident
    }

    /// Experts the table may name.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Keeps `spares` slots free for copies from now on, as [`Self::new`] does. With more than before, the next proposal
    /// evicts the coldest residents until the table fits.
    ///
    /// # Errors
    ///
    /// Fails, and changes nothing, if no slot would be left for an expert.
    pub fn set_spares(&mut self, spares: usize) -> Result<(), SlotCountError> {
        let slots = self.slots.len();
        if spares >= slots {
            return Err(SlotCountError { slots, spares });
        }

        self.capacity = (slots - spares).min(EXPERTS_TOTAL);
        Ok(())
    }

    /// Slots that a copy could start into now.
    #[must_use]
    pub fn free_slots(&self) -> usize {
        self.free.len()
    }

    /// Whether the table names an expert.
    #[must_use]
    pub fn is_resident(&self, id: ExpertId) -> bool {
        self.table[id.index()] != NOT_RESIDENT
    }

    /// The windows launched and not finished.
    #[must_use]
    pub fn running(&self) -> u64 {
        self.launched - self.finished
    }

    /// Takes a free slot for an expert, to be copied in now. Returns `None` if the expert is already
    /// resident or on its way, or if no slot is free.
    pub fn start_load(&mut self, expert: ExpertId) -> Option<Load> {
        if self.is_resident(expert) || self.loading[expert.index()] {
            return None;
        }

        let slot = self.free.pop()?;
        self.slots[slot as usize] = Slot::Loading(expert);
        self.loading[expert.index()] = true;
        self.on_the_way += 1;
        Some(Load { expert, slot })
    }

    /// Records that a copy landed. The expert enters the table at the next boundary.
    pub fn finish_load(&mut self, load: Load) {
        debug_assert_eq!(self.slots[load.slot as usize], Slot::Loading(load.expert));
        self.landed.push(load);
    }

    /// Gives up a copy that landed and is not in the table yet: its slot leaves with the next proposal, as an evicted
    /// one does, because a running window may have found it through an entry written beside the table. Returns false if
    /// the expert has no such copy.
    pub fn discard(&mut self, expert: ExpertId) -> bool {
        let Some(at) = self.landed.iter().position(|load| load.expert == expert) else {
            return false;
        };
        let load = self.landed.swap_remove(at);
        self.discarded.push(load);
        true
    }

    /// Records that a copy landed that is not wanted after all, as [`Self::finish_load`] and [`Self::discard`] do.
    pub fn finish_unwanted(&mut self, load: Load) {
        debug_assert_eq!(self.slots[load.slot as usize], Slot::Loading(load.expert));
        self.discarded.push(load);
    }

    /// The boundary before a launch: publishes landed copies, each evicting the coldest resident if the
    /// card is full. Returns how many entries of the table changed, which must then be uploaded on the
    /// window's stream before the window.
    pub fn begin_window(&mut self, heat: &Heat) -> usize {
        let changed = self.propose(heat);
        self.adopt(self.launched);
        self.launched += 1;
        changed
    }

    /// Records that the oldest running window finished, and frees the slots that only it and earlier
    /// windows could still read.
    pub fn end_window(&mut self) {
        debug_assert!(self.finished < self.launched);
        self.finish_window();
    }

    /// Changes the table as [`Self::begin_window`] does, but keeps every slot that left it closed until
    /// [`Self::adopt`]. Make no second proposal before that. Returns how many entries changed.
    pub fn propose(&mut self, heat: &Heat) -> usize {
        debug_assert!(self.leaving.is_empty(), "the last proposal is not in force");
        let mut changed = 0;
        let evictions = (self.resident + self.landed.len()).saturating_sub(self.capacity);
        for (slot, expert) in self.coldest((heat, evictions)) {
            self.slots[slot as usize] = Slot::Retiring;
            self.leaving.push(slot);
            self.table[expert.index()] = NOT_RESIDENT;
            self.resident -= 1;
            changed += 1;
        }

        for load in std::mem::take(&mut self.discarded) {
            self.slots[load.slot as usize] = Slot::Retiring;
            self.leaving.push(load.slot);
            self.loading[load.expert.index()] = false;
            self.on_the_way -= 1;
            changed += 1;
        }

        for load in std::mem::take(&mut self.landed) {
            self.slots[load.slot as usize] = Slot::Resident(load.expert);
            self.table[load.expert.index()] = load.slot;
            self.loading[load.expert.index()] = false;
            self.on_the_way -= 1;
            self.resident += 1;
            changed += 1;
        }

        changed
    }

    /// Records that the proposed table is in force for every window after the first `launched`. The slots
    /// that left it become free once those have finished.
    pub fn adopt(&mut self, launched: u64) {
        for slot in self.leaving.drain(..) {
            self.retiring.push_back((launched, slot));
        }

        self.release();
    }

    /// As [`Self::end_window`], for a thread that does not count launches.
    pub fn finish_window(&mut self) {
        self.finished += 1;
        self.release();
    }

    /// Frees the retiring slots that no running window can read.
    fn release(&mut self) {
        while let Some((launched, slot)) = self.retiring.front().copied() {
            if launched > self.finished {
                return;
            }

            self.retiring.pop_front();
            self.slots[slot as usize] = Slot::Free;
            self.free.push(slot);
        }
    }

    /// The experts to copy in now, hottest first: those of `candidates` that are neither resident nor on
    /// their way, and hotter than the resident each would replace. At most `limit`, and at most as many
    /// as there are free slots.
    pub fn plan(&mut self, (heat, candidates, limit): (&Heat, &[ExpertId], usize)) -> Vec<Load> {
        let mut wanted: Vec<(f64, ExpertId)> = Vec::new();
        for id in candidates {
            let known = self.is_resident(*id) || self.loading[id.index()];
            if !known && !std::mem::replace(&mut self.seen[id.index()], true) {
                wanted.push((heat.score(*id), *id));
            }
        }

        for (_, id) in &wanted {
            self.seen[id.index()] = false;
        }

        let limit = limit.min(self.free.len()).min(wanted.len());
        if limit == 0 {
            return Vec::new();
        }

        let hottest = |left: &(f64, ExpertId), right: &(f64, ExpertId)| {
            right.0.total_cmp(&left.0).then(left.1.cmp(&right.1))
        };
        if limit < wanted.len() {
            wanted.select_nth_unstable_by(limit, hottest);
            wanted.truncate(limit);
        }

        wanted.sort_unstable_by(hottest);
        let room = self
            .capacity
            .saturating_sub(self.resident + self.on_the_way);
        // Copies already on their way will evict the coldest first.
        let pending = (self.resident + self.on_the_way).saturating_sub(self.capacity);
        let victims = self.coldest((heat, pending + limit.saturating_sub(room)));
        let worthwhile = wanted
            .iter()
            .enumerate()
            .take_while(|(index, (score, _))| {
                *index < room
                    || victims
                        .get(pending + index - room)
                        .is_some_and(|(_, victim)| *score > heat.score(*victim))
            })
            .count();
        wanted
            .iter()
            .take(worthwhile)
            .filter_map(|(_, expert)| self.start_load(*expert))
            .collect()
    }

    /// The score of the coldest resident, if there is one.
    #[must_use]
    pub fn coldest_score(&self, heat: &Heat) -> Option<f64> {
        self.coldest((heat, 1))
            .first()
            .map(|(_, expert)| heat.score(*expert))
    }

    /// The `count` coldest residents with their slots, coldest first.
    fn coldest(&self, (heat, count): (&Heat, usize)) -> Vec<(u32, ExpertId)> {
        if count == 0 {
            return Vec::new();
        }

        let mut residents: Vec<(f64, u32, ExpertId)> = (0..)
            .zip(&self.slots)
            .filter_map(|(slot, state)| match state {
                Slot::Resident(expert) => Some((heat.score(*expert), slot, *expert)),
                _ => None,
            })
            .collect();
        let order = |left: &(f64, u32, ExpertId), right: &(f64, u32, ExpertId)| {
            left.0.total_cmp(&right.0).then(left.2.cmp(&right.2))
        };
        let count = count.min(residents.len());
        if count < residents.len() {
            residents.select_nth_unstable_by(count, order);
            residents.truncate(count);
        }

        residents.sort_unstable_by(order);
        residents
            .into_iter()
            .map(|(_, slot, expert)| (slot, expert))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{Load, NOT_RESIDENT, Residency};
    use crate::experts::ExpertId;
    use crate::experts::policy::{Heat, Policy};

    /// Expert `index` of layer 0.
    fn id(index: usize) -> ExpertId {
        ExpertId::new((0, index)).unwrap()
    }

    /// A full card of 3 residents, experts 0 to 2, and 1 spare slot, with expert 0 the coldest.
    fn full_card() -> (Residency, Heat) {
        let mut residency = Residency::new((4, 1)).unwrap();
        let mut heat = Heat::new(Policy::Lru);
        for index in 0..3 {
            heat.advance(1);
            heat.touch(id(index));
            let load = residency.start_load(id(index)).unwrap();
            residency.finish_load(load);
        }

        residency.begin_window(&heat);
        residency.end_window();
        (residency, heat)
    }

    mod new {
        use super::Residency;

        #[test]
        fn refuses_a_card_without_room_for_experts() {
            assert!(Residency::new((4, 4)).is_err());
            assert!(Residency::new((0, 0)).is_err());
            assert_eq!(Residency::new((20_000, 4)).unwrap().capacity(), 10_240);
        }
    }

    mod discard {
        use super::{full_card, id};

        #[test]
        fn frees_the_slot_only_after_the_windows_that_may_read_it() {
            let (mut residency, heat) = full_card();
            // A window runs that may read the entry written beside the table.
            residency.begin_window(&heat);
            let load = residency.start_load(id(9)).unwrap();
            residency.finish_load(load);
            assert!(residency.discard(id(9)));
            assert!(!residency.discard(id(9)));
            assert_eq!(residency.begin_window(&heat), 1);
            assert!(!residency.is_resident(id(9)));
            assert_eq!(residency.resident(), 3);
            assert_eq!(residency.free_slots(), 0);
            residency.end_window();
            assert_eq!(residency.free_slots(), 1);
            // It can be copied again, and given up on landing.
            let again = residency.start_load(id(9)).unwrap();
            residency.finish_unwanted(again);
            residency.begin_window(&heat);
            assert!(!residency.is_resident(id(9)));
        }
    }

    mod coldest_score {
        use super::{Heat, Policy, Residency, full_card, id};

        #[test]
        fn is_the_score_of_the_least_recent_resident_and_none_on_an_empty_card() {
            let (residency, heat) = full_card();
            assert_eq!(residency.coldest_score(&heat), Some(heat.score(id(0))));
            assert!(heat.score(id(0)) < heat.score(id(1)));
            let empty = Residency::new((4, 1)).unwrap();
            assert_eq!(empty.coldest_score(&Heat::new(Policy::Lru)), None);
        }
    }

    mod set_spares {
        use super::{NOT_RESIDENT, full_card, id};

        #[test]
        fn evicts_the_coldest_at_the_next_proposal_and_keeps_the_slots_free() {
            let (mut residency, mut heat) = full_card();
            assert!(residency.set_spares(4).is_err());
            assert_eq!(residency.capacity(), 3);
            residency.set_spares(2).unwrap();
            assert_eq!(residency.capacity(), 2);
            heat.advance(1);
            heat.touch(id(9));
            let load = residency.start_load(id(9)).unwrap();
            residency.finish_load(load);
            // Expert 9 enters, and the two coldest leave to fit 2.
            assert_eq!(residency.begin_window(&heat), 3);
            assert_eq!(residency.resident(), 2);
            assert_eq!(residency.table()[0], NOT_RESIDENT);
            assert_eq!(residency.table()[1], NOT_RESIDENT);
            residency.end_window();
            assert_eq!(residency.free_slots(), 2);
        }
    }

    mod swaps {
        use super::{NOT_RESIDENT, full_card, id};

        #[test]
        fn a_landed_expert_enters_at_the_boundary_and_the_coldest_leaves() {
            let (mut residency, mut heat) = full_card();
            heat.advance(1);
            heat.touch(id(9));
            let loads = residency.plan((&heat, &[id(9)], 8));
            assert_eq!(loads.len(), 1);
            residency.finish_load(loads[0]);
            assert!(!residency.is_resident(id(9)), "published before a boundary");
            assert_eq!(residency.begin_window(&heat), 2);
            assert_eq!(residency.table()[9], loads[0].slot);
            assert_eq!(residency.table()[0], NOT_RESIDENT);
            assert_eq!(residency.resident(), 3);
        }

        #[test]
        fn a_victims_slot_stays_closed_until_every_earlier_window_finished() {
            let (mut residency, mut heat) = full_card();
            residency.begin_window(&heat);
            residency.begin_window(&heat);
            heat.advance(1);
            heat.touch(id(9));
            let load = residency.plan((&heat, &[id(9)], 8))[0];
            residency.finish_load(load);
            residency.begin_window(&heat);
            heat.advance(1);
            heat.touch(id(10));
            // Two windows that saw expert 0 are still running.
            assert!(residency.start_load(id(10)).is_none());
            residency.end_window();
            assert!(residency.start_load(id(10)).is_none());
            residency.end_window();
            assert!(residency.start_load(id(10)).is_some());
        }

        #[test]
        fn an_expert_colder_than_every_resident_is_not_copied() {
            let (mut residency, heat) = full_card();
            assert_eq!(residency.plan((&heat, &[id(9)], 8)), []);
        }

        #[test]
        fn duplicates_residents_and_experts_on_their_way_are_skipped() {
            let (mut residency, mut heat) = full_card();
            heat.advance(1);
            heat.touch(id(9));
            let candidates = [id(9), id(9), id(1)];
            assert_eq!(residency.plan((&heat, &candidates, 8)).len(), 1);
            assert_eq!(residency.plan((&heat, &[id(9)], 8)), []);
        }
    }

    mod property {
        use super::{ExpertId, Heat, Load, NOT_RESIDENT, Policy, Residency};
        use std::collections::VecDeque;

        /// As below, with the planner on another thread: it learns of finished windows and of an adopted
        /// table late, by any number of steps, while the window thread goes on.
        #[test]
        fn a_planner_that_learns_late_never_overwrites_a_readable_slot() {
            let mut state = 0x5851_f42d_4c95_7f2du64;
            let mut next = |limit: usize| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                usize::try_from(state % limit as u64).unwrap()
            };
            let mut residency = Residency::new((40, 6)).unwrap();
            let mut heat = Heat::new(Policy::Decayed { half_life: 20.0 });
            let mut contents: Vec<Option<ExpertId>> = vec![None; 40];
            // The window thread.
            let mut published = residency.table().to_vec();
            let mut windows: VecDeque<Vec<u32>> = VecDeque::new();
            let mut launched = 0;
            // What is on its way between the threads.
            let mut proposal: Option<Vec<u32>> = None;
            let mut adopted: Option<u64> = None;
            let mut finished = 0;
            // The planner.
            let mut copies: Vec<Load> = Vec::new();
            let mut is_proposed = false;
            let mut adoptions = 0;
            for _ in 0..40_000 {
                match next(7) {
                    0 if windows.len() < 3 => {
                        if let Some(table) = proposal.take() {
                            published = table;
                            adopted = Some(launched);
                            adoptions += 1;
                        }

                        launched += 1;
                        windows.push_back(published.clone());
                    }
                    1 if windows.pop_front().is_some() => finished += 1,
                    2 => {
                        if let Some(launched) = adopted.take() {
                            residency.adopt(launched);
                            is_proposed = false;
                        }
                    }
                    3 if finished > 0 => {
                        finished -= 1;
                        residency.finish_window();
                        heat.advance(1);
                        let used: Vec<ExpertId> = (0..8)
                            .filter_map(|_| ExpertId::new((next(2), next(40))))
                            .collect();
                        for id in &used {
                            heat.touch(*id);
                        }

                        for load in residency.plan((&heat, &used, 4)) {
                            contents[load.slot as usize] = Some(load.expert);
                            copies.push(load);
                        }
                    }
                    4 if !copies.is_empty() => {
                        let at = next(copies.len());
                        residency.finish_load(copies.swap_remove(at));
                    }
                    5 if !is_proposed && residency.propose(&heat) > 0 => {
                        proposal = Some(residency.table().to_vec());
                        is_proposed = true;
                    }
                    _ => {}
                }

                for table in windows.iter().chain([&published]) {
                    for expert in ExpertId::all().take(512) {
                        let slot = table[expert.index()];
                        if slot != NOT_RESIDENT {
                            assert_eq!(contents[slot as usize], Some(expert));
                        }
                    }
                }
            }

            assert!(adoptions > 1000, "the run hardly swapped: {adoptions}");
        }

        /// Simulates the card: windows read the slots their table names for as long as they run, and
        /// copies overwrite slots at once. No window may ever see a slot change or a wrong expert.
        #[test]
        fn no_running_window_sees_a_slot_overwritten() {
            let mut state = 0x9e37_79b9_7f4a_7c15u64;
            let mut next = |limit: usize| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                usize::try_from(state % limit as u64).unwrap()
            };
            for policy in [Policy::Lru, Policy::Decayed { half_life: 20.0 }] {
                let mut residency = Residency::new((40, 6)).unwrap();
                let mut heat = Heat::new(policy);
                let mut contents: Vec<Option<ExpertId>> = vec![None; 40];
                let mut windows: VecDeque<Vec<u32>> = VecDeque::new();
                let mut copies: Vec<Load> = Vec::new();
                let mut published = 0;
                for _ in 0..20_000 {
                    match next(4) {
                        0 if windows.len() < 3 => {
                            published += residency.begin_window(&heat);
                            windows.push_back(residency.table().to_vec());
                        }
                        1 if !windows.is_empty() => {
                            windows.pop_front();
                            residency.end_window();
                        }
                        2 if !copies.is_empty() => {
                            let at = next(copies.len());
                            residency.finish_load(copies.swap_remove(at));
                        }
                        _ => {
                            heat.advance(1);
                            let used: Vec<ExpertId> = (0..8)
                                .filter_map(|_| ExpertId::new((next(2), next(40))))
                                .collect();
                            for id in &used {
                                heat.touch(*id);
                            }

                            for load in residency.plan((&heat, &used, 4)) {
                                contents[load.slot as usize] = Some(load.expert);
                                copies.push(load);
                            }
                        }
                    }

                    for table in &windows {
                        for expert in ExpertId::all().take(512) {
                            let slot = table[expert.index()];
                            if slot != NOT_RESIDENT {
                                assert_eq!(contents[slot as usize], Some(expert));
                            }
                        }
                    }

                    let named = residency
                        .table()
                        .iter()
                        .filter(|slot| **slot != NOT_RESIDENT)
                        .count();
                    assert_eq!(named, residency.resident());
                    assert!(named <= residency.capacity());
                }

                assert!(published > 1000, "the run hardly swapped: {published}");
            }
        }
    }
}

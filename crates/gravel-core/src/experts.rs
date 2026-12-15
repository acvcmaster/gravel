//! The routed experts outside the kernels: where each one lives, and who runs it.
//!
//! - [`store`]: the experts in RAM, laid out as VRAM slots: all 10,240 pinned, or the hottest in a [`cache`].
//! - [`cache`]: as many experts as fit in RAM, the rest read from the pack on the SSD.
//! - [`residency`]: which expert sits in which slot of one card, and the table the device reads.
//! - [`ring`]: slots that a prompt streams the missing experts through.
//! - [`policy`]: which experts deserve a slot, from the routes of past windows.
//! - [`predict`]: which experts a window will use, guessed from its tokens before it starts.
//! - [`card`]: one card's slots, its swaps on their own thread and stream, and its table upload.
//! - [`service`]: runs what a card misses on the CPU and answers its mailbox.
//! - [`placement`]: how many experts each tier gets.
//! - [`peer`]: a second card that runs only experts.
//! - [`peer_pass`]: its share of prompt passes.
//! - [`tiers`]: the main card and the peer behind the calls for one card.
//! - [`counters`]: what happened, for the metrics.
//! - [`trace`]: the routes of every window, recorded for offline replays.
//!
//! # With a second card
//!
//! The store belongs to no card: any card copies from it. Everything else about a card is one
//! [`card::CardTier`], so a peer is a second one with its own slots, table and swaps, which also knows what the
//! main card holds. The main card's kernels split a window's experts between the cards and the CPU. The design is in
//! `docs/spec/peer-mode.md`.

pub mod cache;
pub mod card;
pub mod counters;
pub mod peer;
pub mod peer_pass;
pub mod placement;
pub mod policy;
pub mod predict;
pub mod residency;
pub mod ring;
pub mod service;
pub mod store;
mod swapper;
pub mod tiers;
pub mod trace;

use gravel_model::geometry::{EXPERTS_PER_LAYER, EXPERTS_TOTAL, LAYERS};

/// One of the model's routed experts, as `layer * 256 + expert`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertId(u16);

impl ExpertId {
    /// The expert at a layer and an index within it, or `None` if either is out of range.
    #[must_use]
    pub fn new((layer, expert): (usize, usize)) -> Option<Self> {
        if layer >= LAYERS || expert >= EXPERTS_PER_LAYER {
            return None;
        }

        u16::try_from(layer * EXPERTS_PER_LAYER + expert)
            .ok()
            .map(Self)
    }

    /// The position among all experts, also its position in the residency table.
    #[must_use]
    pub fn index(self) -> usize {
        usize::from(self.0)
    }

    /// The layer.
    #[must_use]
    pub fn layer(self) -> usize {
        self.index() / EXPERTS_PER_LAYER
    }

    /// The index within the layer.
    #[must_use]
    pub fn expert(self) -> usize {
        self.index() % EXPERTS_PER_LAYER
    }

    /// Every expert, layer by layer.
    pub fn all() -> impl Iterator<Item = Self> {
        (0..LAYERS)
            .flat_map(|layer| (0..EXPERTS_PER_LAYER).map(move |expert| (layer, expert)))
            .filter_map(Self::new)
    }

    /// A placement order that gives every layer the same share: expert 0 of each layer, then expert 1,
    /// and so on. This is the placement without knowledge of the text.
    #[must_use]
    pub fn interleaved() -> Vec<Self> {
        (0..EXPERTS_PER_LAYER)
            .flat_map(|expert| (0..LAYERS).map(move |layer| (layer, expert)))
            .filter_map(Self::new)
            .collect()
    }
}

const _: () = assert!(EXPERTS_TOTAL <= u16::MAX as usize);

#[cfg(test)]
mod tests {
    use super::ExpertId;

    mod expert_id {
        use super::ExpertId;

        #[test]
        fn round_trips_through_layer_and_expert() {
            let id = ExpertId::new((39, 255)).unwrap();
            assert_eq!((id.index(), id.layer(), id.expert()), (10_239, 39, 255));
            assert!(ExpertId::new((40, 0)).is_none());
            assert!(ExpertId::new((0, 256)).is_none());
        }

        #[test]
        fn interleaves_layers_and_covers_every_expert_once() {
            let mut order = ExpertId::interleaved();
            assert_eq!(order[1], ExpertId::new((1, 0)).unwrap());
            order.sort();
            assert!(order.into_iter().eq(ExpertId::all()));
        }
    }
}

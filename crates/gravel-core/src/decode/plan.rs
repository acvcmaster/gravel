//! What goes where in the card's memory.
//!
//! Everything but the expert slots has a size known from the configuration, so the plan is made before
//! anything is loaded, and a configuration that does not fit is refused with the numbers.

use gravel_kernels::dense::{LinearShape, WeightFormat};
use gravel_kernels::head::{HEAD_SHAPE, logits_bytes, scratch_bytes as head_scratch};
use gravel_kernels::hyper::{HyperWeights, scratch_bytes as hyper_scratch};
use gravel_kernels::moe::SLOT_STRIDE;
use gravel_kernels::moe::wide::WideScratch;
use gravel_kernels::params::batch::BATCH_ROWS;
use gravel_kernels::{gdn, ple};
use gravel_metrics::units;
use gravel_metrics::{Align, Table};
use gravel_model::geometry::{EXPERTS_TOTAL, HIDDEN, STREAM_WIDTH};
use std::fmt;

use super::WINDOW_ROWS;
use super::prompt::PromptSize;
use super::weights::{Hyper, is_qsa};
use super::window::PLACES_BEFORE;

/// Bytes of one QSA layer's cells and compressed keys, per token of context.
const QSA_TOKEN_BYTES: usize = 2 * 1024 + 64;
/// Bytes of one QSA layer's ring of raw indexer keys.
const QSA_RING_BYTES: usize = 2048 * 256;
/// QSA rounds its capacity up to a multiple of this.
const QSA_CAPACITY_STEP: usize = 64;

/// What the plan depends on.
#[derive(Clone, Copy, Debug)]
pub struct PlanRequest {
    /// Bytes free on the card, with the driver context and the kernels already loaded.
    pub free: usize,
    /// How dense weights are stored.
    pub format: WeightFormat,
    /// Tokens of context of each sequence.
    pub context: usize,
    /// Sequences that can run at once. Each has its own state and KV.
    pub sequences: usize,
    /// Bytes to leave free.
    pub reserve: usize,
    /// Expert slots, or as many as fit.
    pub slots: Option<usize>,
    /// Slots that stay spare for copies. At least one more is needed.
    pub spares: usize,
    /// Layers, from the first.
    pub layers: usize,
    /// The prompt path, if there is one.
    pub prompt: Option<PromptSize>,
    /// Bytes of the drafter, if there is one.
    pub drafter: usize,
}

/// The sizes, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryPlan {
    /// Bytes free before loading.
    pub free: usize,
    /// Dense weights, without the embedding, which stays in RAM.
    pub dense: usize,
    /// GDN and n-gram state of every sequence.
    pub state: usize,
    /// Cells and indexer keys of the QSA layers, of every sequence.
    pub kv: usize,
    /// Window buffers.
    pub window: usize,
    /// The prompt path's buffers and its ring of expert slots.
    pub prompt: usize,
    /// The drafter's weights, state and buffers.
    pub drafter: usize,
    /// Left free, for graphs, the rounding of allocations and other programs.
    pub reserve: usize,
    /// Expert slots, spares included.
    pub slots: usize,
    /// Tokens of context of each sequence.
    pub context: usize,
    /// Sequences that can run at once.
    pub sequences: usize,
}

/// A configuration that does not fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "the card has {} free, but needs {}, {} more: {} of dense weights, {} of state, {} of KV for {} x {} tokens, {} of \
     window buffers, {} for the prompt path, {} for the drafter, {} of reserve and {} expert slots of {}",
    units::mib(*free as u64),
    units::mib(*needed as u64),
    units::mib(needed.saturating_sub(*free) as u64),
    units::mib(*dense as u64),
    units::mib(*state as u64),
    units::mib(*kv as u64),
    sequences,
    units::count(*context as u64),
    units::mib(*window as u64),
    units::mib(*prompt as u64),
    units::mib(*drafter as u64),
    units::mib(*reserve as u64),
    units::count(*slots as u64),
    units::mib(SLOT_STRIDE as u64)
)]
pub struct PlanError {
    /// Bytes free.
    pub free: usize,
    /// Bytes needed in all.
    pub needed: usize,
    /// Dense weights.
    pub dense: usize,
    /// GDN and n-gram state.
    pub state: usize,
    /// KV.
    pub kv: usize,
    /// Tokens of context of each sequence.
    pub context: usize,
    /// Sequences that can run at once.
    pub sequences: usize,
    /// Window buffers.
    pub window: usize,
    /// The prompt path.
    pub prompt: usize,
    /// The drafter.
    pub drafter: usize,
    /// Reserve.
    pub reserve: usize,
    /// The slots asked for, or the fewest that work.
    pub slots: usize,
}

/// Bytes of the dense weights of the first `layers` layers, the n-gram block, the mixer and the head.
fn dense_bytes((format, layers): (WeightFormat, usize)) -> usize {
    let linear = |rows, cols| LinearShape { rows, cols }.device_bytes(format);
    let around = Hyper::device_bytes((HyperWeights::DOWN_AND_INJECT, format));
    let experts = (256 + 1) * HIDDEN * 2 + 2 * linear(512, 2048) + linear(2048, 512);
    let gdn = linear(12_352, 2048) + linear(2048, 4096) + (8192 * 4 + 32 + 32 + 128) * 2;
    let qsa = linear(9856, 2048) + linear(2048, 4096) + (2 * 256 + 2 * 128) * 2;
    let per_layer = (0..layers)
        .map(|layer| 2 * around + experts + if is_qsa(layer) { qsa } else { gdn })
        .sum::<usize>();
    let ple = ((STREAM_WIDTH + HIDDEN) * HIDDEN + 3 * STREAM_WIDTH + STREAM_WIDTH * 4) * 2;
    let mixer = Hyper::device_bytes((HyperWeights::DOWN_OF_MIXER, format));
    per_layer + ple + mixer + HEAD_SHAPE.device_bytes(format)
}

/// Bytes per row of what a GDN layer leaves for its commit.
const GDN_ROW: usize = gdn::PROJECTED * 2 + gdn::GATED * 2 + gdn::GATED * 4 + gdn::HEADS * 4;
/// Bytes per row of the n-gram block's window.
const PLE_ROW: usize = (HIDDEN + 2 * STREAM_WIDTH) * 2 + (STREAM_WIDTH + HIDDEN) * 4;
/// Bytes per row of the expert block's scratch.
const MOE_ROW: usize =
    8 * (2 + 4 + 16 + 16 + 512 * 2 + HIDDEN * 4) + 512 * 2 + HIDDEN * 4 + 512 + 4;
/// Rows that QSA scores at once.
const QSA_SCORED: usize = 64;

/// Bytes of the QSA layers' workspace.
fn qsa_bytes((rows, context): (usize, usize)) -> usize {
    4_230_000 + rows * 39_300 + rows.min(QSA_SCORED) * context
}

/// Bytes of the prompt path: its buffers and its slots.
fn prompt_bytes((size, context): (PromptSize, usize)) -> usize {
    let rows = size.chunk;
    let count = u32::try_from(rows).unwrap_or(u32::MAX);
    size.pass * (STREAM_WIDTH * 2 + 4)
        + (size.pass + PLACES_BEFORE) * size_of::<[u32; 3]>()
        + rows * (2 * HIDDEN * 2 + 8 + gdn::GATED * 2 + GDN_ROW + PLE_ROW)
        + hyper_scratch(count)
        + qsa_bytes((rows, context))
        + EXPERTS_TOTAL * 4
        + size.ring * SLOT_STRIDE
        + prompt_expert_bytes(size)
}

/// Bytes of the prompt path's expert blocks: the wide kernels' scratch, which serves chunks too, and the input, injection
/// weights and output of a group of [`PromptSize::expert_rows`] rows.
fn prompt_expert_bytes(size: PromptSize) -> usize {
    let rows = size.expert_rows();
    WideScratch::bytes((rows, size.fp4)) + rows * (2 * HIDDEN * 2 + 8)
}

/// The most rows of a window of an engine with this many sequences.
pub(super) const fn window_rows(sequences: usize) -> usize {
    if sequences > 1 {
        BATCH_ROWS
    } else {
        WINDOW_ROWS
    }
}

/// Bytes that a mixed window needs beside those of its rows: the partial sums of attention for twice the rows,
/// and the rows that get a token.
const MIXED: usize = 4_230_000 + BATCH_ROWS * HIDDEN * 2;

/// Bytes of the buffers a window works in.
fn window_bytes((context, layers, sequences): (usize, usize, usize)) -> usize {
    let rows = window_rows(sequences);
    let count = u32::try_from(rows).unwrap_or(u32::MAX);
    let gdn_layers = (0..layers).filter(|layer| !is_qsa(*layer)).count();
    let qsa = if gdn_layers < layers {
        qsa_bytes((rows, context))
    } else {
        0
    };
    let blocks = rows * (STREAM_WIDTH * 2 + 2 * HIDDEN * 2 + 8);
    blocks
        + logits_bytes(count)
        + head_scratch(count)
        + hyper_scratch(count)
        + rows * gdn::GATED * 2
        + gdn_layers * rows * GDN_ROW
        + rows * (PLE_ROW + MOE_ROW)
        + EXPERTS_TOTAL * 4
        + qsa
        + if sequences > 1 { MIXED } else { 0 }
}

impl MemoryPlan {
    /// Makes the plan.
    ///
    /// # Errors
    ///
    /// Fails with the sizes if the slots asked for, or the fewest that work, do not fit.
    pub fn new(request: &PlanRequest) -> Result<Self, PlanError> {
        let layers = request.layers;
        let qsa_layers = (0..layers).filter(|layer| is_qsa(*layer)).count();
        let cells = request.context.next_multiple_of(QSA_CAPACITY_STEP);
        let dense = dense_bytes((request.format, layers));
        let sequences = request.sequences;
        let state = sequences
            * ((layers - qsa_layers) * (gdn::STATE_BYTES + gdn::HISTORY_BYTES)
                + ple::HISTORY_ROWS * STREAM_WIDTH * 2);
        let kv = sequences * qsa_layers * (cells * QSA_TOKEN_BYTES + QSA_RING_BYTES);
        let window = window_bytes((request.context, layers, sequences));
        let prompt = request
            .prompt
            .map_or(0, |size| prompt_bytes((size, request.context)));
        let drafter = request.drafter;
        let fixed = dense + state + kv + window + prompt + drafter + request.reserve;
        let wanted = request.slots.unwrap_or(request.spares + 1);
        let needed = fixed + wanted * SLOT_STRIDE;
        if needed > request.free || wanted <= request.spares {
            return Err(PlanError {
                free: request.free,
                needed: needed.max(fixed + (request.spares + 1) * SLOT_STRIDE),
                dense,
                state,
                kv,
                context: request.context,
                sequences,
                window,
                prompt,
                drafter,
                reserve: request.reserve,
                slots: wanted.max(request.spares + 1),
            });
        }

        // More slots than experts and spares would never be used.
        let fitting = (request.free - fixed) / SLOT_STRIDE;
        let slots = request
            .slots
            .unwrap_or(fitting.min(EXPERTS_TOTAL + request.spares));
        Ok(Self {
            free: request.free,
            dense,
            state,
            kv,
            window,
            prompt,
            drafter,
            reserve: request.reserve,
            slots,
            context: request.context,
            sequences,
        })
    }

    /// Bytes of the expert slots.
    #[must_use]
    pub fn slot_bytes(&self) -> usize {
        self.slots * SLOT_STRIDE
    }

    /// Bytes nothing is planned for: less than one slot, unless the slots were configured.
    #[must_use]
    pub fn unused(&self) -> usize {
        self.free
            - (self.dense
                + self.state
                + self.kv
                + self.window
                + self.prompt
                + self.drafter
                + self.reserve
                + self.slot_bytes())
    }
}

impl MemoryPlan {
    /// The plan as a table in MiB, whose rows add up to what was free. `card` names the card in the heading, such as
    /// `card 0, NVIDIA GeForce RTX 5070`.
    #[must_use]
    pub fn table(&self, card: &str) -> Table {
        let mib = |bytes: usize| units::mib(bytes as u64);
        let mut table = Table::new((
            format!("VRAM of {card}: {} free", mib(self.free)),
            &[Align::Left, Align::Right, Align::Left],
        ));
        let sequences = match self.sequences {
            1 => "1 sequence".to_owned(),
            many => format!("{many} sequences"),
        };
        let rows = [
            ("dense weights", self.dense, String::new()),
            ("GDN and n-gram state", self.state, String::new()),
            (
                "KV",
                self.kv,
                format!(
                    "for {sequences} of {} tokens",
                    units::count(self.context as u64)
                ),
            ),
            ("window buffers", self.window, String::new()),
            ("prompt path", self.prompt, String::new()),
            ("drafter", self.drafter, String::new()),
            ("reserve", self.reserve, String::new()),
            (
                "expert slots",
                self.slot_bytes(),
                format!("{} slots", units::count(self.slots as u64)),
            ),
            ("unused", self.unused(), String::new()),
        ];
        for (name, bytes, note) in rows {
            table.row([name.to_owned(), mib(bytes), note]);
        }

        table
    }
}

impl fmt::Display for MemoryPlan {
    /// The table of [`MemoryPlan::table`], for a card without a name.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.table("the card").fmt(formatter)
    }
}

#[cfg(test)]
mod tests {
    use super::{MemoryPlan, PlanRequest, WeightFormat};

    /// The 5060 Ti, whole model.
    const REQUEST: PlanRequest = PlanRequest {
        free: 15_700 << 20,
        format: WeightFormat::Bf16,
        context: 8192,
        sequences: 1,
        reserve: 512 << 20,
        slots: None,
        spares: 64,
        layers: 40,
        prompt: None,
        drafter: 0,
    };

    mod new {
        use super::{MemoryPlan, PlanRequest, REQUEST, WeightFormat};
        use gravel_kernels::moe::SLOT_STRIDE;

        #[test]
        fn dense_weights_match_the_contracts_budget() {
            let bf16 = MemoryPlan::new(&REQUEST).unwrap().dense;
            assert!((4_600_000_000..4_800_000_000).contains(&bf16), "{bf16}");
            let int8 = PlanRequest {
                format: WeightFormat::Int8Rows,
                ..REQUEST
            };
            let int8 = MemoryPlan::new(&int8).unwrap().dense;
            assert!((2_300_000_000..2_600_000_000).contains(&int8), "{int8}");
        }

        #[test]
        fn slots_fill_what_is_left() {
            let plan = MemoryPlan::new(&REQUEST).unwrap();
            assert!(plan.unused() < SLOT_STRIDE);
            assert!((5000..6500).contains(&plan.slots), "{}", plan.slots);
        }

        #[test]
        fn a_drafter_takes_its_bytes_from_the_slots() {
            let with = |drafter| MemoryPlan::new(&PlanRequest { drafter, ..REQUEST });
            let (none, some) = (with(0).unwrap(), with(100 * SLOT_STRIDE).unwrap());
            assert_eq!(none.slots - some.slots, 100);
            assert_eq!(none.unused(), some.unused());
            let error = with(16_000 << 20).unwrap_err();
            assert!(error.to_string().contains("for the drafter"), "{error}");
        }

        #[test]
        fn a_configured_slot_count_is_kept_or_refused() {
            let with = |slots| {
                MemoryPlan::new(&PlanRequest {
                    slots: Some(slots),
                    ..REQUEST
                })
            };
            assert_eq!(with(100).unwrap().slots, 100);
            let refused = with(9000).unwrap_err();
            assert_eq!(refused.slots, 9000);
            assert!(refused.needed > refused.free);
            assert!(with(64).is_err(), "no slot beside the spares");
        }

        #[test]
        fn a_context_that_leaves_no_slots_is_refused_with_the_numbers() {
            let error = MemoryPlan::new(&PlanRequest {
                context: 1 << 20,
                ..REQUEST
            })
            .unwrap_err();
            assert!(error.kv > 20_000_000_000);
            assert!(
                error.to_string().contains("1 x 1,048,576 tokens"),
                "{error}"
            );
        }

        #[test]
        fn every_sequence_takes_its_whole_state_from_the_expert_slots() {
            let with = |sequences| {
                MemoryPlan::new(&PlanRequest {
                    sequences,
                    ..REQUEST
                })
            };
            let (one, four) = (with(1).unwrap(), with(4).unwrap());
            assert_eq!((four.kv, four.state), (4 * one.kv, 4 * one.state));
            assert!(four.window > one.window);
            let taken = four.kv + four.state + four.window - one.kv - one.state - one.window;
            let lost = one.slots - four.slots;
            assert!(lost.abs_diff(taken / SLOT_STRIDE) <= 1, "{lost} slots");
        }

        #[test]
        fn sequences_that_do_not_fit_are_refused_with_the_numbers() {
            let error = MemoryPlan::new(&PlanRequest {
                context: 65_536,
                sequences: 8,
                ..REQUEST
            })
            .unwrap_err();
            assert!(error.needed > error.free);
            assert!(error.to_string().contains("8 x 65,536 tokens"), "{error}");
        }
    }

    mod six_gigabyte_card {
        use super::super::super::prompt::PromptSize;
        use super::{MemoryPlan, PlanRequest, REQUEST, WeightFormat};

        /// A card of 6 GB (6,144 MiB), such as a GTX 1060 or an RTX 2060, with the default settings: 32,768 tokens,
        /// BF16 dense weights, the prompt path with passes of 4,096 tokens, 512 MiB of reserve and the 64 spare slots
        /// of 32 copies a window. Free memory is assumed to be 5,500 MiB once the driver's context and the kernels are
        /// loaded (unmeasured: no such card here; the 5070 had 11,121 MiB of 12,227 free).
        const DEFAULTS: PlanRequest = PlanRequest {
            free: 5_500 << 20,
            context: 32_768,
            prompt: Some(PromptSize {
                chunk: 512,
                pass: 4096,
                ring: 288,
                shortest: 1,
                fp4: false,
            }),
            ..REQUEST
        };

        #[test]
        fn the_defaults_are_refused_with_the_numbers() {
            let error = MemoryPlan::new(&DEFAULTS).unwrap_err();
            println!("{error}");
            assert!(error.needed > error.free);
            assert!(error.to_string().contains("of dense weights"), "{error}");
        }

        #[test]
        fn int8_dense_weights_fit_with_hundreds_of_expert_slots() {
            let plan = MemoryPlan::new(&PlanRequest {
                format: WeightFormat::Int8Rows,
                ..DEFAULTS
            })
            .unwrap();
            println!("{plan}");
            assert!((300..1500).contains(&plan.slots), "{}", plan.slots);
        }
    }

    /// A plan of a 5070 with a drafter, from the bytes of a real start.
    fn drafting_5070() -> MemoryPlan {
        let mib = |tenths: usize| tenths * (1 << 20) / 10;
        let mut plan = MemoryPlan {
            free: 0,
            dense: mib(22_648),
            state: mib(615),
            kv: mib(6650),
            window: mib(215),
            prompt: mib(6957),
            drafter: mib(5837),
            reserve: 512 << 20,
            slots: 3734,
            context: 32_768,
            sequences: 1,
        };
        plan.free = plan.dense
            + plan.state
            + plan.kv
            + plan.window
            + plan.prompt
            + plan.drafter
            + plan.reserve
            + plan.slot_bytes()
            + mib(11);
        plan
    }

    mod table {
        use super::drafting_5070;

        #[test]
        fn names_the_card_and_lines_up_mib_that_add_up() {
            let table = drafting_5070().table("card 0, NVIDIA GeForce RTX 5070");
            println!("{table}");
            assert_eq!(
                table.lines(),
                [
                    "VRAM of card 0, NVIDIA GeForce RTX 5070: 11,121.0 MiB free",
                    "  dense weights         2,264.8 MiB",
                    "  GDN and n-gram state     61.5 MiB",
                    "  KV                      665.0 MiB  for 1 sequence of 32,768 tokens",
                    "  window buffers           21.5 MiB",
                    "  prompt path             695.7 MiB",
                    "  drafter                 583.7 MiB",
                    "  reserve                 512.0 MiB",
                    "  expert slots          6,315.7 MiB  3,734 slots",
                    "  unused                    1.1 MiB",
                ]
            );
        }

        #[test]
        fn counts_several_sequences() {
            let plan = super::MemoryPlan {
                sequences: 4,
                ..drafting_5070()
            };
            assert!(
                plan.to_string()
                    .contains("for 4 sequences of 32,768 tokens")
            );
            assert!(plan.to_string().starts_with("VRAM of the card: "));
        }
    }
}

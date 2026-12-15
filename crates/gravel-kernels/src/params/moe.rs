//! The parameter structs of the expert block.

use super::{FieldLayout, StructLayout};

param_structs! {
    /// The device addresses of one layer's miss mailbox. The layout is in `moe::mailbox`.
    struct MailboxAddresses {
        /// The request line.
        request: u64 => "unsigned *",
        /// The reply line.
        reply: u64 => "unsigned *",
        /// The fault line.
        fault: u64 => "unsigned *",
        /// The missed entries.
        entries: u64 => "unsigned *",
        /// The inputs of rows with misses.
        inputs: u64 => "unsigned short *",
        /// The host's partial sums.
        partial: u64 => "const float *",
    }

    /// One evaluation of a resident expert for one row.
    struct MoeRun {
        /// The window row.
        row: u32 => "unsigned",
        /// The expert's place among the row's experts in ascending order, 0 to 7.
        rank: u32 => "unsigned",
        /// The router's weight.
        weight: f32 => "float",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// Up to 8 runs of one resident expert: what one set of tiles computes.
    struct MoeJob {
        /// The expert's slot.
        slot: u32 => "unsigned",
        /// The first run.
        first: u32 => "unsigned",
        /// Runs, 1 to 8.
        rows: u32 => "unsigned",
        /// The expert within the layer, for debugging.
        expert: u32 => "unsigned",
    }

    /// What the plan found.
    struct MoePlan {
        /// Jobs on this card.
        jobs: u32 => "unsigned",
        /// Evaluations posted to the host.
        misses: u32 => "unsigned",
        /// On a peer, the blocks of its reply that are done.
        replied: u32 => "unsigned",
    }

    /// One card's addresses of one layer's exchange with the other card. The layout is in `moe::peer`.
    struct PeerAddresses {
        /// On the main card, this layer's row of the peer's residency table, `[256]`; 0 if there is no peer.
        residency: u64 => "const unsigned *",
        /// The doorbell: the window, then 16 bits of runs and 16 bits of jobs.
        doorbell: u64 => "unsigned long long *",
        /// The reply line: the window, then a status.
        reply: u64 => "unsigned *",
        /// Times in nanoseconds. The main card's: doorbell, start of its wait, end of its wait. The peer's:
        /// doorbell seen, reply.
        times: u64 => "unsigned long long *",
        /// The peer's jobs.
        jobs: u64 => "MoeJob *",
        /// The peer's runs, `[rows * 8]`.
        runs: u64 => "MoeRun *",
        /// What the peer computed, FP32: `[rows, 2048]`, or `[rows, 8, 2048]` with `outputs` set.
        partial: u64 => "float *",
        /// In this card's own memory: the last window in which the other card was late.
        late: u64 => "unsigned *",
        /// Longest wait of the main card for the peer in nanoseconds.
        deadline_ns: u64 => "unsigned long long",
        /// Whether the peer sends every expert's output instead of their sum.
        outputs: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
        /// The mailbox that asks the host for the peer's share. Its entries and inputs are also the peer's.
        fallback: MailboxAddresses => "MailboxAddresses",
    }

    /// One layer's expert block. Every kernel of the block takes this struct.
    struct MoeParams {
        /// Block input, BF16 `[rows, 2048]`.
        x: u64 => "const unsigned short *",
        /// Block output, BF16 `[rows, 2048]`.
        y: u64 => "unsigned short *",
        /// Router weights, BF16 `[256, 2048]`, row-major.
        router: u64 => "const unsigned short *",
        /// Shared expert gate, tile-major as in `kernels/nvidia/common/dense_tile.cuh`, BF16 or int8; 0 on a peer, which
        /// does not run the shared expert.
        shared_gate_weights: u64 => "const unsigned char *",
        /// Shared expert up, in the same format.
        shared_up_weights: u64 => "const unsigned char *",
        /// Shared expert down, in the same format.
        shared_down_weights: u64 => "const unsigned char *",
        /// Row scales of the int8 gate, `[512]`; 0 says that the shared expert is BF16.
        shared_gate_scales: u64 => "const float *",
        /// Row scales of the int8 up, `[512]`.
        shared_up_scales: u64 => "const float *",
        /// Row scales of the int8 down, `[2048]`.
        shared_down_scales: u64 => "const float *",
        /// Weights of the shared expert's switch, BF16 `[2048]`.
        shared_switch: u64 => "const unsigned short *",
        /// The expert slots.
        slots: u64 => "const unsigned char *",
        /// This layer's residency row, `[256]`.
        residency: u64 => "const unsigned *",
        /// The window number.
        window: u64 => "const unsigned *",
        /// Optional mapped host memory for the chosen experts, `u16 [rows, 8]`; 0 for none.
        report: u64 => "unsigned short *",
        /// Optional FP32 copy of this card's partial sum, `[rows, 2048]`; 0 for none.
        partial: u64 => "float *",
        /// Scratch: chosen experts in ascending order, `[rows, 8]`.
        experts: u64 => "unsigned short *",
        /// Scratch: their weights, `[rows, 8]`.
        weights: u64 => "float *",
        /// Scratch: bit `r` of a row is set if its expert of rank `r` runs on this card, `[rows]`.
        resident: u64 => "unsigned *",
        /// Scratch: what the plan found.
        plan: u64 => "MoePlan *",
        /// Scratch: jobs.
        jobs: u64 => "MoeJob *",
        /// Scratch: runs, grouped by expert, `[rows * 8]`.
        runs: u64 => "MoeRun *",
        /// Scratch: gated hidden values of each run, BF16 `[rows * 8, 512]`.
        hidden: u64 => "unsigned short *",
        /// Scratch: weighted expert outputs, FP32 `[rows, 8, 2048]`.
        outputs: u64 => "float *",
        /// Scratch: the shared expert's hidden values, BF16 `[rows, 512]`.
        shared_hidden: u64 => "unsigned short *",
        /// Scratch: the shared expert's output before its switch, FP32 `[rows, 2048]`.
        shared_output: u64 => "float *",
        /// Scratch: router logits, BF16 `[rows, 256]`.
        logits: u64 => "unsigned short *",
        /// FP4 scratch, only for the `_fp4` kernels, else 0: each run's input as NVFP4 codes, `[rows * 8, 1024]`.
        fp4_inputs: u64 => "unsigned char *",
        /// FP4 scratch: their block scales, E4M3 `[rows * 8, 128]`.
        fp4_input_scales: u64 => "unsigned char *",
        /// FP4 scratch: each run's gated hidden values as NVFP4 codes, `[rows * 8, 256]`.
        fp4_hidden: u64 => "unsigned char *",
        /// FP4 scratch: their block scales, E4M3 `[rows * 8, 32]`.
        fp4_hidden_scales: u64 => "unsigned char *",
        /// The layer's miss mailbox.
        mailbox: MailboxAddresses => "MailboxAddresses",
        /// The layer's exchange with the other card, all 0 without one.
        peer: PeerAddresses => "PeerAddresses",
        /// Longest wait for the host in nanoseconds, or on a peer for the main card.
        timeout_ns: u64 => "unsigned long long",
        /// Rows in the window.
        rows: u32 => "unsigned",
        /// The layer, for the host.
        layer: u32 => "unsigned",
        /// Slots in `slots`; a residency entry at or above this is a miss.
        slot_count: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// The router of the next layer on this layer's expert input: its best experts for each row, for the host to copy in
    /// early. The record's layout is in `moe::ahead`.
    struct MoeAheadParams {
        /// This layer's expert input, BF16 `[rows, 2048]`.
        x: u64 => "const unsigned short *",
        /// The next layer's router, BF16 `[256, 2048]`, row-major.
        router: u64 => "const unsigned short *",
        /// Scratch: the logits, FP32 `[rows, 256]`.
        logits: u64 => "float *",
        /// Scratch: blocks that have written their logits, 0 between launches.
        arrived: u64 => "unsigned *",
        /// The window number.
        window: u64 => "const unsigned *",
        /// This layer's record in mapped host memory.
        record: u64 => "unsigned *",
        /// Rows in the window.
        rows: u32 => "unsigned",
        /// The best experts of each row that the record lists, 1 to 32.
        best: u32 => "unsigned",
        /// The layer whose input this is.
        layer: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// The routed experts of a prompt pass in wide tiles, `kernels/nvidia/common/moe_wide.cu`.
    struct MoeWideParams {
        /// The block's parameters for the pass's rows. Its `jobs` receive the tasks of up to 64 runs, and its
        /// `report` stays 0, because the route kernel would report every row.
        block: MoeParams => "MoeParams",
        /// Scratch: each expert's runs in the pass, `[256]`, then the number of tasks.
        counts: u64 => "unsigned *",
        /// Mapped host memory for the chosen experts of the reported rows, `u16 [report_rows, 8]`, or 0.
        report: u64 => "unsigned short *",
        /// The first reported row.
        report_first: u32 => "unsigned",
        /// Rows reported.
        report_rows: u32 => "unsigned",
    }

    /// Rearranging one expert into a slot.
    struct MoeTileParams {
        /// The expert as in the pack: codes, scales and scalars, in device memory.
        payload: u64 => "const unsigned char *",
        /// The slot.
        slot: u64 => "unsigned char *",
    }
}

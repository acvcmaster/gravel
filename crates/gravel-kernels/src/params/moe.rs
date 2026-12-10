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
}

//! The miss mailboxes: how a layer asks the host for the experts it does not hold.
//!
//! One mailbox per layer, in host memory mapped for the card. The device writes the missed
//! `(row, expert, weight)` entries and the block inputs of the rows that need them, then the request
//! word. The host writes the partial sums, then the reply word. Both words hold the window number,
//! are written last with release order, and are read with acquire order.
//!
//! A layer without misses writes nothing and waits for nothing, so the host cannot count requests: it
//! watches the request word of every layer until the window is done.
//!
//! # Layout of one mailbox
//!
//! Offsets are from [`MailboxLayout`], for a fixed capacity of `rows` window rows.
//!
//! | Offset | Writer | Content |
//! |---|---|---|
//! | 0 | device | `u32` request window, `u32` rows in the window, `u32` entries, `u32` layer |
//! | 64 | host | `u32` reply window, `u32` status |
//! | 128 | device | `u32` fault window, `u32` fault code |
//! | 192 | device | entries, `[8 * rows]` of `(u16 row, u16 expert, f32 weight)` |
//! | next | device | inputs, BF16 `[rows, 2048]`; only rows named by an entry are valid |
//! | next | host | partial, FP32 `[rows, 2048]`; the device reads only rows named by an entry |
//!
//! # Rules
//!
//! - Window numbers are never 0 and differ from the one before, so stale words never match.
//! - Entries are grouped by expert in ascending order, and by row within an expert.
//! - The host replies even when it fails, with a nonzero status, so a failure is not a timeout.
//! - The host computes an expert as `kernels/nvidia/sm_120/moe.cu` does, or a token would change when its expert moves
//!   between tiers: gate, up, `silu(gate)` and their product are each rounded to BF16, and the output of
//!   down, its product with the weight and the sum stay FP32. Changing this means changing both sides.
//! - After a fault the window's results are invalid, and the host must have finished or abandoned
//!   its work on that mailbox before the next window starts.

use crate::params::{EXPERT_INPUT, moe::MailboxAddresses};
use gravel_sys::cuda::{CudaError, DevicePtr, HostView};
use std::sync::atomic::Ordering;

/// Routed experts selected per row.
const PER_ROW: usize = 8;
/// Offset of the reply line.
const REPLY: usize = 64;
/// Offset of the fault line.
const FAULT: usize = 128;
/// Offset of the entries.
const ENTRIES: usize = 192;
/// Alignment of the arrays.
const ALIGN: usize = 64;
/// The status of a successful reply.
pub const STATUS_OK: u32 = 0;

/// Why the device gave up on a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// The reply word did not arrive in time.
    Timeout,
    /// The host replied with this nonzero status.
    Host(u32),
}

/// One missed expert evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MissEntry {
    /// The window row.
    pub row: u16,
    /// The expert within the layer.
    pub expert: u16,
    /// The router's weight for it.
    pub weight: f32,
}

/// A request as the host reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    /// The window number.
    pub window: u32,
    /// Rows in the window.
    pub rows: u32,
    /// Entries to run.
    pub entries: u32,
}

/// Offsets of the mailboxes for a capacity of window rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MailboxLayout {
    /// Window rows a mailbox has room for.
    rows: usize,
}

impl MailboxLayout {
    /// Creates the layout for windows of up to `rows` rows.
    #[must_use]
    pub const fn new(rows: usize) -> Self {
        Self { rows }
    }

    /// Returns the window rows a mailbox has room for.
    #[must_use]
    pub const fn rows(self) -> usize {
        self.rows
    }

    /// Returns the offset of the inputs.
    #[must_use]
    pub const fn inputs(self) -> usize {
        (ENTRIES + self.rows * PER_ROW * 8).next_multiple_of(ALIGN)
    }

    /// Returns the offset of the partial sums.
    #[must_use]
    pub const fn partial(self) -> usize {
        (self.inputs() + self.rows * EXPERT_INPUT * 2).next_multiple_of(ALIGN)
    }

    /// Returns the distance between two layers' mailboxes.
    #[must_use]
    pub const fn stride(self) -> usize {
        (self.partial() + self.rows * EXPERT_INPUT * 4).next_multiple_of(4096)
    }

    /// Returns the device addresses of a layer's mailbox, given the device's address of the region.
    #[must_use]
    pub fn addresses(self, (region, layer): (DevicePtr, usize)) -> MailboxAddresses {
        let base = region.offset(layer * self.stride());
        MailboxAddresses {
            request: base.0,
            reply: base.offset(REPLY).0,
            fault: base.offset(FAULT).0,
            entries: base.offset(ENTRIES).0,
            inputs: base.offset(self.inputs()).0,
            partial: base.offset(self.partial()).0,
        }
    }
}

/// The host's side of one layer's mailbox.
#[derive(Clone, Copy, Debug)]
pub struct Mailbox<'a> {
    /// The region holding every layer's mailbox.
    view: &'a HostView,
    /// Its layout.
    layout: MailboxLayout,
    /// Where this layer's mailbox starts.
    base: usize,
}

impl<'a> Mailbox<'a> {
    /// Opens a layer's mailbox.
    #[must_use]
    pub fn new((view, layout, layer): (&'a HostView, MailboxLayout, usize)) -> Self {
        Self {
            view,
            layout,
            base: layer * layout.stride(),
        }
    }

    /// Returns the request if the device has posted one for `window`. Everything the device wrote
    /// before it is visible afterwards.
    #[must_use]
    pub fn request(&self, window: u32) -> Option<Request> {
        let word = |offset: usize| self.view.atomic_u32(self.base + offset);
        (word(0).load(Ordering::Acquire) == window).then(|| Request {
            window,
            rows: word(4).load(Ordering::Relaxed),
            entries: word(8).load(Ordering::Relaxed),
        })
    }

    /// Copies the first `out.len()` entries of a request.
    ///
    /// # Errors
    ///
    /// Fails if `out` is longer than the mailbox's capacity.
    pub fn entries(&self, out: &mut [MissEntry]) -> Result<(), CudaError> {
        let capacity = self.layout.rows * PER_ROW;
        if out.len() > capacity {
            return Err(CudaError::OutOfBounds {
                offset: 0,
                bytes: out.len() * 8,
                capacity: capacity * 8,
            });
        }

        out.iter_mut().enumerate().try_for_each(|(index, entry)| {
            let mut raw = [0u32; 2];
            self.view
                .read((self.base + ENTRIES + index * 8, &mut raw))?;
            let [row_low, row_high, expert_low, expert_high] = raw[0].to_le_bytes();
            *entry = MissEntry {
                row: u16::from_le_bytes([row_low, row_high]),
                expert: u16::from_le_bytes([expert_low, expert_high]),
                weight: f32::from_bits(raw[1]),
            };
            Ok(())
        })
    }

    /// Copies a row's block input as BF16 bits.
    ///
    /// # Errors
    ///
    /// Fails if `out` runs past the mailbox's rows.
    pub fn input(&self, (row, out): (usize, &mut [u16])) -> Result<(), CudaError> {
        self.check_row((row, out.len()))?;
        let offset = self.base + self.layout.inputs() + row * EXPERT_INPUT * 2;
        self.view.read((offset, out))
    }

    /// Writes a row's partial sum.
    ///
    /// # Errors
    ///
    /// Fails if `values` runs past the mailbox's rows.
    pub fn write_partial(&self, (row, values): (usize, &[f32])) -> Result<(), CudaError> {
        self.check_row((row, values.len()))?;
        let offset = self.base + self.layout.partial() + row * EXPERT_INPUT * 4;
        self.view.write((offset, values))
    }

    /// Publishes the partial sums written before this call.
    pub fn reply(&self, (window, status): (u32, u32)) {
        let word = |offset: usize| self.view.atomic_u32(self.base + offset);
        word(REPLY + 4).store(status, Ordering::Relaxed);
        word(REPLY).store(window, Ordering::Release);
    }

    /// Returns why the device gave up on this layer in `window`, if it did. Meaningful once the
    /// window's stream is idle.
    #[must_use]
    pub fn fault(&self, window: u32) -> Option<Fault> {
        let word = |offset: usize| self.view.atomic_u32(self.base + offset);
        if word(FAULT).load(Ordering::Acquire) != window {
            return None;
        }

        match word(FAULT + 4).load(Ordering::Relaxed) {
            0 => Some(Fault::Timeout),
            status => Some(Fault::Host(status)),
        }
    }

    /// Checks that a row lies in the mailbox and a slice in the row.
    fn check_row(&self, (row, values): (usize, usize)) -> Result<(), CudaError> {
        if row < self.layout.rows && values <= EXPERT_INPUT {
            return Ok(());
        }

        Err(CudaError::OutOfBounds {
            offset: row,
            bytes: values,
            capacity: self.layout.rows,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Fault, Mailbox, MailboxLayout, MissEntry};
    use gravel_sys::cuda::{Context, Device, DevicePtr};

    mod layout {
        use super::{DevicePtr, MailboxLayout};

        #[test]
        fn places_every_part_aligned_and_without_overlap() {
            for rows in [1, 8, 1024] {
                let layout = MailboxLayout::new(rows);
                assert!(layout.inputs() >= 192 + rows * 64);
                assert!(layout.partial() >= layout.inputs() + rows * 4096);
                assert!(layout.stride() >= layout.partial() + rows * 8192);
                let second = layout.addresses((DevicePtr(0), 1));
                let base = layout.stride() as u64;
                assert_eq!(second.request, base);
                assert_eq!(second.reply, base + 64);
                assert_eq!(second.partial % 64, 0);
            }
        }
    }

    mod mailbox {
        use super::{Context, Device, Fault, Mailbox, MailboxLayout, MissEntry};

        #[test]
        #[ignore = "needs a GPU"]
        fn reads_back_what_the_device_side_would_write() {
            let context = Context::new(&Device::get(0).unwrap()).unwrap();
            let layout = MailboxLayout::new(2);
            let host = context.alloc_mapped_host(2 * layout.stride()).unwrap();
            host.view()
                .write((0, vec![0u8; host.view().len()].as_slice()))
                .unwrap();
            let mailbox = Mailbox::new((host.view(), layout, 1));
            assert!(mailbox.request(5).is_none());
            let base = layout.stride();
            host.view()
                .write((base + 192, &[(7u32 << 16) | 1, 0.5f32.to_bits()]))
                .unwrap();
            host.view().write((base, &[5u32, 2, 1, 1])).unwrap();
            assert_eq!(mailbox.request(5).unwrap().entries, 1);
            assert!(mailbox.request(4).is_none());
            let mut entries = [MissEntry {
                row: 0,
                expert: 0,
                weight: 0.0,
            }];
            mailbox.entries(&mut entries).unwrap();
            assert_eq!(
                entries[0],
                MissEntry {
                    row: 1,
                    expert: 7,
                    weight: 0.5
                }
            );
            assert!(mailbox.write_partial((2, &[0.0])).is_err());
            assert!(mailbox.fault(5).is_none());
            host.view().write((base + 128, &[5u32, 3])).unwrap();
            assert_eq!(mailbox.fault(5), Some(Fault::Host(3)));
        }
    }
}

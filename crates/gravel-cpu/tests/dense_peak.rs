//! The memory that [`DenseMatrix::read`] takes beyond the matrix itself, measured by a counting allocator.
//!
//! This is the only test of this program, so nothing else allocates while it measures.

#![allow(clippy::unwrap_used, reason = "a test")]
#![allow(
    clippy::too_many_arguments,
    reason = "the shims that `#[global_allocator]` generates have the signatures of the allocator's interface"
)]
#![allow(
    unsafe_code,
    reason = "a global allocator that counts, around the system's"
)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use gravel_cpu::dense::PIECE_BYTES;
use gravel_cpu::{DenseFormat, DenseMatrix, ExpertError};

/// The system's allocator, counting what is held and the most that was.
struct Counting;

/// Bytes held now.
static HELD: AtomicUsize = AtomicUsize::new(0);
/// The most bytes held since the last reset.
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes to the system's allocator with the same arguments; the counters do not change what it does.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let held = HELD.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
        PEAK.fetch_max(held, Ordering::Relaxed);
        // SAFETY: the caller keeps the contract of `GlobalAlloc::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        HELD.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: the caller keeps the contract of `GlobalAlloc::dealloc`.
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[global_allocator]
/// The allocator of this test program.
static ALLOCATOR: Counting = Counting;

/// Bytes held at the peak of `make`, beyond what was held before it, and what its result holds.
fn peak_of(make: impl FnOnce() -> DenseMatrix) -> (usize, usize) {
    let before = HELD.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let matrix = make();
    let peak = PEAK.load(Ordering::Relaxed) - before;
    (peak, matrix.bytes())
}

#[test]
fn takes_at_most_one_piece_beyond_the_matrix_in_either_format() {
    // 64 MiB of BF16 values: a copy of them would be 32 pieces.
    let (rows, cols) = (4096, 8192);
    for format in [DenseFormat::Bf16, DenseFormat::Int8Rows] {
        let (peak, kept) = peak_of(|| {
            DenseMatrix::read((rows, cols, format), |(first, piece)| {
                // Some bytes from the "disk": the reader of a pack holds a piece of them.
                let bytes = vec![u8::try_from(first % 251).unwrap(); piece.len() * 2];
                for (value, pair) in piece.iter_mut().zip(bytes.as_chunks::<2>().0) {
                    *value = u16::from_le_bytes(*pair) & 0x3fff;
                }

                Ok::<(), ExpertError>(())
            })
            .unwrap()
        });
        // The matrix, one piece of `u16` for int8 and the piece of bytes of the reader, and a little more.
        let bound = kept + 2 * PIECE_BYTES + 4096;
        assert!(
            peak <= bound,
            "{format:?}: {peak} bytes at the peak for a matrix of {kept}, more than {bound}"
        );
    }
}

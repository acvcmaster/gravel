//! Safe parallel loops over disjoint chunks of buffers, for the row-wise work of the CPU mode.

use crate::partial::Shared;
use crate::pool::{Item, WorkerPool};

/// A buffer and the width of its chunks.
pub type Chunks<'a, T> = (&'a mut [T], usize);

impl WorkerPool {
    /// Runs `body(index, chunk)` for every chunk of `width` elements of `data`, on the pool. The caller joins the work.
    ///
    /// # Panics
    ///
    /// If `width` is 0 or does not divide the length, or to continue a panic of `body`.
    pub fn each_chunk<T: Send, F: Fn(usize, &mut [T]) + Sync>(
        &mut self,
        (data, width, body): (&mut [T], usize, &F),
    ) {
        assert!(
            width > 0 && data.len().is_multiple_of(width),
            "chunks of {width}"
        );
        let count = data.len() / width;
        let shared = Shared::new(data);
        self.run((count, &|item: Item| {
            // SAFETY: each item has its own chunk, and the data stays borrowed until `run` returns.
            let chunk = unsafe { shared.range((item.index * width, width)) };
            body(item.index, chunk);
        }));
    }

    /// Runs `body(index, (first chunk, second chunk))` for the chunks of two buffers with as many chunks each, on the pool.
    ///
    /// # Panics
    ///
    /// If a width is 0, does not divide its buffer, or the buffers have different numbers of chunks, or to continue a
    /// panic of `body`.
    pub fn each_chunk_pair<A: Send, B: Send, F: Fn(usize, (&mut [A], &mut [B])) + Sync>(
        &mut self,
        (first, second, body): (Chunks<'_, A>, Chunks<'_, B>, &F),
    ) {
        let ((first, first_width), (second, second_width)) = (first, second);
        assert!(first_width > 0 && first.len().is_multiple_of(first_width));
        assert!(second_width > 0 && second.len().is_multiple_of(second_width));
        let count = first.len() / first_width;
        assert_eq!(count, second.len() / second_width, "as many chunks in both");
        let (first, second) = (Shared::new(first), Shared::new(second));
        self.run((count, &|item: Item| {
            // SAFETY: each item has its own chunk of each buffer, and both stay borrowed until `run` returns.
            let one = unsafe { first.range((item.index * first_width, first_width)) };
            // SAFETY: as above.
            let other = unsafe { second.range((item.index * second_width, second_width)) };
            body(item.index, (one, other));
        }));
    }
}

#[cfg(test)]
mod tests {
    use crate::pool::{PoolConfig, WorkerPool};
    use std::time::Duration;

    /// A pool of three unpinned threads.
    fn pool() -> WorkerPool {
        WorkerPool::new(&PoolConfig {
            threads: 3,
            cpus: Vec::new(),
            pin_caller: false,
            spin: Duration::from_millis(1),
        })
        .unwrap()
    }

    mod each_chunk {
        use super::pool;

        #[test]
        fn gives_each_chunk_its_index() {
            let mut data = vec![0usize; 12];
            pool().each_chunk((&mut data, 3, &|index, chunk: &mut [usize]| {
                chunk.fill(index);
            }));
            assert_eq!(data, [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]);
        }
    }

    mod each_chunk_pair {
        use super::pool;

        #[test]
        fn pairs_the_chunks_of_the_same_index() {
            let mut first = vec![0u32; 4];
            let mut second = vec![0.0f32; 6];
            pool().each_chunk_pair(((&mut first, 2), (&mut second, 3), &|index,
                                                                         (a, b): (
                &mut [u32],
                &mut [f32],
            )| {
                a.fill(u32::try_from(index).unwrap());
                b.fill(f32::from(u8::try_from(index).unwrap()) + 0.5);
            }));
            assert_eq!(first, [0, 0, 1, 1]);
            assert_eq!(second, [0.5, 0.5, 0.5, 1.5, 1.5, 1.5]);
        }
    }
}

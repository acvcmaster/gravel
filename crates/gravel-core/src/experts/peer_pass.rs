//! The peer's share of prompt passes: it runs the experts that it holds on the rows of each chunk that are routed to
//! them, while the main card runs its own. See "Prompts" in `docs/spec/peer-mode.md`.
//!
//! The exchange is that of decode windows (`gravel_kernels::moe::peer`): the main card's `moe_plan_peer` rings, the peer
//! fetches, runs [`gravel_kernels::moe::MoeKernels::experts`] and replies, and `moe_combine_peer` waits only for rows that
//! have work there. What differs:
//!
//! - **One part of the regions for the whole pass,** sized for a chunk. The exchanges of a pass follow each other: the
//!   main card plans a chunk only after it has combined the one before, so after the peer has replied to it.
//! - **Each exchange has a number of its own,** which the doorbell and the reply carry in place of the window, since the
//!   part is used again at once. Numbers count up from pass to pass, never 0, and are written to both cards before a pass.
//! - **No CPU behind it.** The host does not serve mailboxes during a pass, so an exchange that misses the deadline ends
//!   with a fault on the fallback mailbox, the pass fails, and passes stop using the peer. Windows still do.

use super::peer::PeerError;
use gravel_kernels::moe::mailbox::Mailbox;
use gravel_kernels::moe::peer::{
    PeerKernels, PeerLayout, PeerLink, PeerRegions, PeerWork, ReplyForm,
};
use gravel_kernels::moe::{MoeFp4Scratch, MoeScratch};
use gravel_kernels::params::moe::MoeParams;
use gravel_model::geometry::HIDDEN;
use gravel_sys::cuda::{Context, CudaError, DeviceBuffer, DevicePtr, MappedHost, Stream};
use std::time::Duration;

/// The shape of the prompt passes that a peer takes part in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassShape {
    /// Rows of a chunk, 1 to 1,024.
    pub chunk: usize,
    /// Exchanges of a pass at most: its chunks times the layers.
    pub exchanges: usize,
    /// Whether the routed experts run on the FP4 tensor core, as the main card's do in passes.
    pub fp4: bool,
}

impl PassShape {
    /// Bytes on the peer: the scratch of the kernels for a chunk, its inputs and the numbers.
    #[must_use]
    pub fn bytes(self) -> usize {
        let fp4 = if self.fp4 {
            MoeFp4Scratch::bytes(self.chunk)
        } else {
            0
        };
        MoeScratch::bytes(self.chunk) + fp4 + self.chunk * HIDDEN * 2 + (self.exchanges + 1) * 4
    }
}

/// What the main card's pass needs to give the peer its share.
#[derive(Clone, Copy, Debug)]
pub struct PassLink {
    /// For [`PeerLink::attach_in`] with part 0.
    pub link: PeerLink,
    /// The main card's numbers of the pass's exchanges, `u32 [exchanges]`: exchange `e` takes the word at `4 * e` as its
    /// window.
    pub numbers: DevicePtr,
}

impl PassLink {
    /// Makes an expert block of a pass use the peer, as exchange `exchange` of the pass.
    ///
    /// # Errors
    ///
    /// Fails if the block has more rows than a chunk.
    pub fn attach(
        &self,
        (params, exchange): (&mut MoeParams, usize),
    ) -> gravel_kernels::Result<()> {
        params.window = self.numbers.offset(exchange * 4).0;
        self.link.attach_in((params, 0))
    }
}

/// How a [`PassSide`] is made.
pub(super) struct PassSetup<'a> {
    /// The peer.
    pub context: &'a Context,
    /// The main card.
    pub main: &'a Context,
    /// The passes.
    pub shape: PassShape,
    /// What the peer sends back.
    pub form: ReplyForm,
    /// The peer's table as the main card sees it, `u32 [layers, 256]`.
    pub residency: DevicePtr,
    /// How long the main card waits for an exchange.
    pub deadline: Duration,
    /// How long the peer waits for a doorbell.
    pub limit: Duration,
}

/// The peer's buffers for passes, and what the main card has of them.
pub(super) struct PassSide {
    /// Scratch of the kernels for a chunk.
    scratch: MoeScratch,
    /// Scratch of the FP4 kernels, if passes use them.
    fp4: Option<MoeFp4Scratch>,
    /// The inputs of a chunk, BF16 `[chunk, 2048]`.
    inputs: DeviceBuffer,
    /// `u32`: the number of each exchange of a pass, then the last one in which the main card was late.
    numbers: DeviceBuffer,
    /// The main card's numbers, and the last one in which the peer was late.
    main_numbers: DeviceBuffer,
    /// The exchange region, one part, which only the kernels use.
    _exchange: MappedHost,
    /// The fallback mailbox, one part, through which the inputs travel.
    fallback: MappedHost,
    /// The peer's addresses of both.
    regions: PeerRegions,
    /// What the main card needs.
    link: PassLink,
    /// The shape of the passes.
    shape: PassShape,
    /// How long the peer waits for a doorbell.
    limit: Duration,
    /// The number of the next exchange, never 0.
    next: u32,
}

/// Zeroed host memory, mapped for both cards.
fn mapped((context, bytes): (&Context, usize)) -> Result<MappedHost, CudaError> {
    let memory = context.alloc_mapped_host(bytes)?;
    memory.view().write((0, vec![0u8; bytes].as_slice()))?;
    Ok(memory)
}

/// Zeroed memory on a card.
fn zeroed((context, bytes): (&Context, usize)) -> Result<DeviceBuffer, CudaError> {
    let buffer = context.alloc(bytes)?;
    buffer.write((0, vec![0u8; bytes].as_slice()))?;
    Ok(buffer)
}

/// The numbers of the exchanges of one pass, which its kernels use as their window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassNumbers {
    /// The first.
    pub first: u32,
    /// How many.
    pub count: usize,
}

impl PassNumbers {
    /// Each of them, in the order of the exchanges.
    pub fn each(self) -> impl Iterator<Item = u32> {
        (0..self.count).map(move |index| number_after((self.first, index)))
    }
}

/// The number `index` places after `first`, skipping 0.
fn number_after((first, index): (u32, usize)) -> u32 {
    let mut number = first;
    for _ in 0..index {
        number = number.wrapping_add(1).max(1);
    }

    number
}

impl PassSide {
    /// Allocates the buffers on both cards and the regions in RAM.
    pub fn new(setup: &PassSetup<'_>) -> Result<Self, PeerError> {
        let PassSetup {
            context,
            main,
            shape,
            ..
        } = *setup;
        let layout = PeerLayout::new((shape.chunk, setup.form));
        let exchange = mapped((context, layout.stride()))?;
        let fallback = mapped((context, layout.fallback().stride()))?;
        let regions_of = |card: &Context| -> Result<PeerRegions, CudaError> {
            Ok(PeerRegions {
                exchange: card.device_pointer(exchange.view())?,
                fallback: card.device_pointer(fallback.view())?,
            })
        };
        let words = (shape.exchanges + 1) * 4;
        let main_numbers = zeroed((main, words))?;
        let link = PassLink {
            link: PeerLink {
                residency: setup.residency,
                late: main_numbers.ptr().offset(shape.exchanges * 4),
                regions: regions_of(main)?,
                layout,
                deadline: setup.deadline,
            },
            numbers: main_numbers.ptr(),
        };
        Ok(Self {
            scratch: MoeScratch::new(context, shape.chunk)?,
            fp4: shape
                .fp4
                .then(|| MoeFp4Scratch::new(context, shape.chunk))
                .transpose()?,
            inputs: context.alloc(shape.chunk * HIDDEN * 2)?,
            numbers: zeroed((context, words))?,
            main_numbers,
            regions: regions_of(context)?,
            _exchange: exchange,
            fallback,
            link,
            shape,
            limit: setup.limit,
            next: 1,
        })
    }

    /// What the main card needs.
    pub fn link(&self) -> PassLink {
        self.link
    }

    /// Numbers the exchanges of a pass and writes the numbers to both cards, each on the given stream.
    pub fn begin(
        &mut self,
        (main, peer, count): (&Stream, &Stream, usize),
    ) -> Result<PassNumbers, CudaError> {
        if count > self.shape.exchanges {
            return Err(CudaError::TooLarge(count));
        }

        let numbers = PassNumbers {
            first: self.next,
            count,
        };
        let words: Vec<u32> = numbers.each().collect();
        self.next = number_after((self.next, count));
        main.write((&self.main_numbers, 0, words.as_slice()))?;
        peer.write((&self.numbers, 0, words.as_slice()))?;
        Ok(numbers)
    }

    /// Queues the peer's side of one exchange: the wait for its doorbell, the experts of a chunk of `rows` rows of a
    /// layer, and the reply.
    pub fn queue(
        &self,
        (stream, kernels, (slots, exchange, rows, layer)): (
            &Stream,
            &PeerKernels,
            (&DeviceBuffer, usize, usize, usize),
        ),
    ) -> Result<(), PeerError> {
        let small = |value: usize| u32::try_from(value).map_err(|_| CudaError::TooLarge(value));
        // Part 0 of the regions serves every layer.
        let mut params = PeerKernels::params(&PeerWork {
            slots,
            scratch: &self.scratch,
            inputs: self.inputs.ptr(),
            window: self.numbers.ptr().offset(exchange * 4),
            late: self.numbers.ptr().offset(self.shape.exchanges * 4),
            regions: self.regions,
            layout: self.link.link.layout,
            limit: self.limit,
            layer: 0,
            rows: small(rows)?,
        })?;
        params.layer = small(layer)?;
        if let Some(fp4) = &self.fp4 {
            fp4.attach(&mut params)?;
        }

        Ok(kernels.exchange((stream, &params, self.fp4.is_some()))?)
    }

    /// How many exchanges of a pass the main card gave up on, once both cards are idle.
    pub fn late(&self, numbers: PassNumbers) -> usize {
        let mailbox = Mailbox::new((self.fallback.view(), self.link.link.layout.fallback(), 0));
        numbers
            .each()
            .filter(|number| mailbox.fault(*number).is_some())
            .count()
    }
}

#[cfg(test)]
mod tests {
    mod number_after {
        use super::super::number_after;

        #[test]
        fn counts_up_and_skips_zero() {
            assert_eq!(number_after((5, 0)), 5);
            assert_eq!(number_after((5, 3)), 8);
            assert_eq!(number_after((u32::MAX - 1, 3)), 2);
        }
    }

    mod bytes {
        use super::super::PassShape;
        use gravel_kernels::moe::{MoeFp4Scratch, MoeScratch};

        #[test]
        fn add_the_fp4_scratch_only_with_fp4() {
            let shape = PassShape {
                chunk: 512,
                exchanges: 320,
                fp4: false,
            };
            let plain = shape.bytes();
            assert_eq!(plain, MoeScratch::bytes(512) + 512 * 4096 + 321 * 4);
            let fp4 = PassShape { fp4: true, ..shape }.bytes();
            assert_eq!(fp4 - plain, MoeFp4Scratch::bytes(512));
        }
    }
}

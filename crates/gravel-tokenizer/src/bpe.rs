//! The BPE vocabulary and the merge loop.
//!
//! The merge order is the one of `tiktoken`: repeatedly merge the adjacent pair with the lowest
//! rank, leftmost first. No allocation happens per merge: the working memory lives in [`Scratch`].

use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Pieces up to this many bytes use the linear scan; longer ones use the heap.
const SCAN_LIMIT: usize = 128;

/// The rank of a pair that is not in the vocabulary.
const NO_RANK: u32 = u32::MAX;

/// Bits of a table slot that hold the token id.
const ID_BITS: u32 = 18;

/// Mask of the id bits.
const ID_MASK: u32 = (1 << ID_BITS) - 1;

/// The value of an empty table slot.
const EMPTY_SLOT: u32 = u32::MAX;

/// The bits of a hash, shifted down by 8, that a slot stores above the id.
const TAG_BITS: u64 = 0xFFFC_0000;

/// Base-2 logarithm of the number of table slots, for a load factor below one half.
const TABLE_BITS: u32 = 19;

/// One part of a piece during the linear scan.
#[derive(Clone, Copy)]
struct Part {
    /// Byte offset where this part starts.
    start: usize,
    /// Rank of this part joined to the next one.
    pair: u32,
    /// Token of this part alone.
    token: u32,
}

/// One part of a piece during the heap merge. Its index is the byte offset where it starts.
#[derive(Clone, Copy)]
struct Node {
    /// Index of the previous live node.
    prev: usize,
    /// Index of the next live node, which is also where this part ends.
    next: usize,
    /// Rank of this part joined to the next one.
    pair: u32,
    /// Token of this part alone, or [`NO_RANK`] once merged into its left neighbour.
    token: u32,
}

/// Reusable working memory for the merge loop.
#[derive(Default)]
pub(crate) struct Scratch {
    /// Parts for the linear scan.
    parts: Vec<Part>,
    /// Nodes for the heap merge.
    nodes: Vec<Node>,
    /// Candidate merges as `(rank, node)`, lowest rank then leftmost first.
    heap: BinaryHeap<Reverse<(u32, usize)>>,
}

/// Hashes a token. The result is good in its high bits.
#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    /// Odd multiplier from the golden ratio.
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut hash = (bytes.len() as u64).wrapping_mul(K);
    let (chunks, rest) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        hash = (hash.rotate_left(5) ^ u64::from_le_bytes(chunk)).wrapping_mul(K);
    }

    let mut word = [0_u8; 8];
    word[..rest.len()].copy_from_slice(rest);
    hash = (hash.rotate_left(5) ^ u64::from_le_bytes(word)).wrapping_mul(K);
    (hash ^ (hash >> 32)).wrapping_mul(K)
}

/// The token table: bytes by id, and an open-addressing index from bytes to id.
pub(crate) struct Vocab {
    /// All token bytes.
    blob: Vec<u8>,
    /// `(offset, length)` of each token in `blob`. An absent token has length zero.
    spans: Vec<(u32, u32)>,
    /// Hash table of base tokens. A slot holds the id, with hash bits above it to reject most
    /// mismatches without touching `blob`.
    slots: Vec<u32>,
    /// Length of the longest base token.
    max_len: usize,
    /// Token of each single byte.
    byte_tokens: [u32; 256],
    /// Token of each two-byte string, or [`NO_RANK`]: the most frequent merge lookups, and in a
    /// script's clustered bytes they stay in cache.
    pair_tokens: Vec<u32>,
}

impl Vocab {
    /// Builds the table from token bytes and spans, of which the base tokens are below `base_end`.
    /// Returns `None` if a single byte has no token.
    pub(crate) fn new(blob: Vec<u8>, (spans, base_end): (Vec<(u32, u32)>, u32)) -> Option<Self> {
        let mut vocab = Self {
            blob,
            spans,
            slots: vec![EMPTY_SLOT; 1 << TABLE_BITS],
            max_len: 0,
            byte_tokens: [NO_RANK; 256],
            pair_tokens: vec![NO_RANK; 1 << 16],
        };
        (0..base_end).for_each(|id| vocab.insert(id));
        vocab
            .byte_tokens
            .iter()
            .all(|&t| t != NO_RANK)
            .then_some(vocab)
    }

    /// Adds a base token to the index, unless it is absent.
    fn insert(&mut self, id: u32) {
        let key = self.token_bytes(id);
        if key.is_empty() {
            return;
        }

        let (len, first, second) = (key.len(), key[0], key.get(1).copied());
        let hash = hash_bytes(key);
        self.max_len = self.max_len.max(len);
        if len == 1 {
            self.byte_tokens[usize::from(first)] = id;
        }

        if let (2, Some(second)) = (len, second) {
            self.pair_tokens[usize::from(first) << 8 | usize::from(second)] = id;
        }

        let mask = (1_usize << TABLE_BITS) - 1;
        let mut at = (hash >> (64 - TABLE_BITS)) as usize;
        while self.slots[at] != EMPTY_SLOT {
            at = (at + 1) & mask;
        }

        self.slots[at] = Self::tag(hash) | id;
    }

    /// Returns the hash bits stored in a slot.
    #[inline]
    fn tag(hash: u64) -> u32 {
        ((hash >> 8) & TAG_BITS) as u32
    }

    /// Returns the bytes of a token; empty if the token is absent.
    #[inline]
    pub(crate) fn token_bytes(&self, id: u32) -> &[u8] {
        match self.spans.get(id as usize) {
            Some(&(offset, len)) => &self.blob[offset as usize..(offset + len) as usize],
            None => &[],
        }
    }

    /// Returns the number of token ids.
    pub(crate) fn id_count(&self) -> usize {
        self.spans.len()
    }

    /// Finds the base token with exactly these bytes.
    #[inline]
    pub(crate) fn get(&self, key: &[u8]) -> Option<u32> {
        if key.len() > self.max_len {
            return None;
        }

        let hash = hash_bytes(key);
        let tag = Self::tag(hash);
        let mask = (1_usize << TABLE_BITS) - 1;
        let mut at = (hash >> (64 - TABLE_BITS)) as usize;
        loop {
            let slot = self.slots[at];
            if slot == EMPTY_SLOT {
                return None;
            }

            if slot & !ID_MASK == tag && self.token_bytes(slot & ID_MASK) == key {
                return Some(slot & ID_MASK);
            }

            at = (at + 1) & mask;
        }
    }

    /// Returns the rank of a byte range, or [`NO_RANK`].
    #[inline]
    fn rank(&self, bytes: &[u8]) -> u32 {
        if let &[first, second] = bytes {
            return self.pair_tokens[usize::from(first) << 8 | usize::from(second)];
        }

        self.get(bytes).unwrap_or(NO_RANK)
    }

    /// Appends the tokens of one piece of text.
    #[inline]
    pub(crate) fn encode_piece(&self, (piece, scratch, out): (&[u8], &mut Scratch, &mut Vec<u32>)) {
        if let Some(token) = self.get(piece) {
            out.push(token);
            return;
        }

        if piece.len() <= SCAN_LIMIT {
            self.merge_by_scan((piece, scratch, out));
            return;
        }

        self.merge_by_heap((piece, scratch, out));
    }

    /// Merges a short piece, scanning for the lowest rank at every step.
    fn merge_by_scan(&self, (piece, scratch, out): (&[u8], &mut Scratch, &mut Vec<u32>)) {
        let parts = &mut scratch.parts;
        parts.clear();
        parts.extend(piece.iter().enumerate().map(|(at, &byte)| {
            Part {
                start: at,
                pair: piece
                    .get(at..at + 2)
                    .map_or(NO_RANK, |pair| self.rank(pair)),
                token: self.byte_tokens[usize::from(byte)],
            }
        }));
        parts.push(Part {
            start: piece.len(),
            pair: NO_RANK,
            token: NO_RANK,
        });
        loop {
            let (mut lowest, mut at) = (NO_RANK, 0);
            for (index, part) in parts.iter().enumerate() {
                if part.pair < lowest {
                    (lowest, at) = (part.pair, index);
                }
            }

            if lowest == NO_RANK {
                break;
            }

            parts[at].token = lowest;
            parts.remove(at + 1);
            let start = parts[at].start;
            parts[at].pair = parts
                .get(at + 2)
                .map_or(NO_RANK, |end| self.rank(&piece[start..end.start]));
            if at > 0 {
                let before = parts[at - 1].start;
                let end = parts[at + 1].start;
                parts[at - 1].pair = self.rank(&piece[before..end]);
            }
        }

        out.extend(parts[..parts.len() - 1].iter().map(|part| part.token));
    }

    /// Merges a long piece with a linked list and a heap of candidates.
    fn merge_by_heap(&self, (piece, scratch, out): (&[u8], &mut Scratch, &mut Vec<u32>)) {
        let Scratch { nodes, heap, .. } = scratch;
        let len = piece.len();
        nodes.clear();
        heap.clear();
        nodes.extend(piece.iter().enumerate().map(|(at, &byte)| {
            Node {
                prev: at.wrapping_sub(1),
                next: at + 1,
                pair: piece
                    .get(at..at + 2)
                    .map_or(NO_RANK, |pair| self.rank(pair)),
                token: self.byte_tokens[usize::from(byte)],
            }
        }));
        heap.extend(
            nodes
                .iter()
                .enumerate()
                .filter(|(_, node)| node.pair != NO_RANK)
                .map(|(at, node)| Reverse((node.pair, at))),
        );
        while let Some(Reverse((rank, at))) = heap.pop() {
            // A merge leaves stale entries behind. A rank identifies its bytes, so a live node
            // with the same rank is the same candidate.
            if nodes[at].token == NO_RANK || nodes[at].pair != rank {
                continue;
            }

            let gone = nodes[at].next;
            let next = nodes[gone].next;
            nodes[gone].token = NO_RANK;
            nodes[at].token = rank;
            nodes[at].next = next;
            if next < len {
                nodes[next].prev = at;
                let pair = self.rank(&piece[at..nodes[next].next]);
                nodes[at].pair = pair;
                if pair != NO_RANK {
                    heap.push(Reverse((pair, at)));
                }
            } else {
                nodes[at].pair = NO_RANK;
            }

            if at > 0 {
                let before = nodes[at].prev;
                let pair = self.rank(&piece[before..next]);
                nodes[before].pair = pair;
                if pair != NO_RANK {
                    heap.push(Reverse((pair, before)));
                }
            }
        }

        out.extend(
            nodes
                .iter()
                .filter(|node| node.token != NO_RANK)
                .map(|node| node.token),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a vocabulary of all single bytes (ids 0 to 255) followed by `extra`.
    fn vocab(extra: &[&[u8]]) -> Vocab {
        let mut blob: Vec<u8> = (0..=255).collect();
        let mut spans: Vec<(u32, u32)> = (0..256).map(|at| (at, 1)).collect();
        for token in extra {
            let offset = u32::try_from(blob.len()).unwrap();
            spans.push((offset, u32::try_from(token.len()).unwrap()));
            blob.extend_from_slice(token);
        }

        let end = u32::try_from(spans.len()).unwrap();
        Vocab::new(blob, (spans, end)).unwrap()
    }

    /// Runs both merge paths on `piece` and checks that they agree.
    fn merged(vocab: &Vocab, piece: &[u8]) -> Vec<u32> {
        let (mut scan, mut heap, mut scratch) = (Vec::new(), Vec::new(), Scratch::default());
        vocab.merge_by_scan((piece, &mut scratch, &mut scan));
        vocab.merge_by_heap((piece, &mut scratch, &mut heap));
        assert_eq!(scan, heap);
        scan
    }

    mod new {
        use super::*;

        #[test]
        fn refuses_a_vocabulary_without_all_bytes() {
            assert!(Vocab::new(vec![b'a'], (vec![(0, 1)], 1)).is_none());
        }
    }

    mod get {
        use super::*;

        #[test]
        fn finds_only_exact_tokens() {
            let table = vocab(&[b"abc", b"a much longer token than eight bytes"]);
            assert_eq!(table.get(b"abc"), Some(256));
            assert_eq!(
                table.get(b"a much longer token than eight bytes"),
                Some(257)
            );
            assert_eq!(table.get(b"ab"), None);
            assert_eq!(table.get(b"a"), Some(97));
            assert_eq!(
                table.get(b"far too long for any token in this table at all"),
                None
            );
        }
    }

    mod merge {
        use super::*;

        #[test]
        fn lowest_rank_goes_first() {
            let table = vocab(&[b"bc", b"ab"]);
            assert_eq!(merged(&table, b"abc"), [97, 256]);
        }

        #[test]
        fn equal_ranks_merge_leftmost_first() {
            let table = vocab(&[b"aa"]);
            assert_eq!(merged(&table, b"aaa"), [256, 97]);
            assert_eq!(merged(&table, b"aaaa"), [256, 256]);
        }

        #[test]
        fn merged_parts_merge_again() {
            let table = vocab(&[b"ab", b"cd", b"abcd", b"abcde"]);
            assert_eq!(merged(&table, b"abcde"), [259]);
        }

        #[test]
        fn both_paths_agree_on_pseudorandom_pieces() {
            let table = vocab(&[
                b"ab", b"ba", b"aa", b"abb", b"baa", b"aab", b"abab", b"bb", b"aaaa",
            ]);
            let mut state = 12345_u32;
            for size in 1..300 {
                let piece: Vec<u8> = (0..size)
                    .map(|_| {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        if state >> 31 == 0 { b'a' } else { b'b' }
                    })
                    .collect();
                merged(&table, &piece);
            }
        }
    }
}

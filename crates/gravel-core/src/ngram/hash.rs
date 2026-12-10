//! The n-gram hash: from a token and its context to rows of the table.

use gravel_model::geometry::{EOS_TOKEN, NGRAM_HEAD_SIZES, NGRAM_HEADS, NGRAM_MULTIPLIERS};

/// Rows one n-gram contributes. Its heads differ only in their prime, so all of them are read together.
pub const GRAM_ROWS: usize = NGRAM_HEADS / TOKEN_GRAMS;
/// N-grams of each token: the one of 2 tokens and the one of 3.
pub const TOKEN_GRAMS: usize = 2;

/// The first row of each head: the sum of the sizes before it.
const HEAD_OFFSETS: [u64; NGRAM_HEADS] = head_offsets();

/// Computes [`HEAD_OFFSETS`].
const fn head_offsets() -> [u64; NGRAM_HEADS] {
    let mut offsets = [0; NGRAM_HEADS];
    let mut head = 1;
    while head < NGRAM_HEADS {
        offsets[head] = offsets[head - 1] + NGRAM_HEAD_SIZES[head - 1];
        head += 1;
    }

    offsets
}

/// The two tokens before a position, as the hash sees them.
///
/// Tokens before the start of the sequence are EOS, and an EOS hides everything before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramContext {
    /// The token two back.
    older: u32,
    /// The token one back.
    newer: u32,
}

impl NgramContext {
    /// The context of a sequence's first token.
    pub const START: Self = Self {
        older: EOS_TOKEN,
        newer: EOS_TOKEN,
    };

    /// The context after a sequence of tokens that started at [`Self::START`]. Only the last two
    /// tokens matter, so a tail of the sequence gives the same result if it has at least two.
    #[must_use]
    pub fn after(tokens: &[u32]) -> Self {
        let tail = &tokens[tokens.len().saturating_sub(2)..];
        tail.iter()
            .fold(Self::START, |context, token| context.then(*token))
    }

    /// The context of the position after `token`.
    #[must_use]
    pub const fn then(self, token: u32) -> Self {
        // The token that was one back is now two back, and an EOS at the new position hides it.
        let older = if token == EOS_TOKEN {
            EOS_TOKEN
        } else {
            self.newer
        };
        Self {
            older,
            newer: token,
        }
    }

    /// The n-grams that end at `token`, shortest first. `token` must be inside the vocabulary.
    #[must_use]
    pub const fn grams(self, token: u32) -> [Gram; TOKEN_GRAMS] {
        let pair =
            (token as u64 * NGRAM_MULTIPLIERS[0]) ^ (self.newer as u64 * NGRAM_MULTIPLIERS[1]);
        let triple = pair ^ (self.older as u64 * NGRAM_MULTIPLIERS[2]);
        [Gram(pair << 1), Gram(triple << 1 | 1)]
    }
}

/// One n-gram, identified by the value that decides its [`GRAM_ROWS`] rows.
///
/// The low bit is the block of heads and the rest is the hash before the modulo. That hash stays below
/// 2^63 for every token of the vocabulary, so equal values mean equal rows, with no false matches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Gram(u64);

impl Gram {
    /// The identifying value.
    #[must_use]
    pub const fn key(self) -> u64 {
        self.0
    }

    /// The table rows, in head order.
    #[must_use]
    pub fn rows(self) -> [u64; GRAM_ROWS] {
        let mix = self.0 >> 1;
        let first = if self.0 & 1 == 0 { 0 } else { GRAM_ROWS };
        std::array::from_fn(|head| {
            HEAD_OFFSETS[first + head] + mix % NGRAM_HEAD_SIZES[first + head]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{EOS_TOKEN, NgramContext};
    use gravel_model::geometry::{NGRAM_MULTIPLIERS, VOCAB};
    use gravel_model::reference::{NgramHash, Shape};

    /// The reference's hash, with the fields the hash needs taken from the checkpoint's config.
    fn reference() -> NgramHash {
        let json = serde_json::json!({
            "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10_000_000},
            "head_dim": 256, "eos_token_id": 248_044, "layer_types": ["linear_attention"],
            "ple_layer_ids": [2], "output_gate_type": "sigmoid", "hidden_act": "silu",
            "dtype": "bfloat16", "vocab_size": 248_320, "hidden_size": 2048, "hc_count": 4,
            "hc_lowrank": 256, "rms_norm_eps": 1e-6, "linear_num_key_heads": 16,
            "linear_num_value_heads": 32, "linear_key_head_dim": 128,
            "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
            "num_attention_heads": 16, "num_key_value_heads": 2, "indexer_n_heads": 4,
            "indexer_head_dim": 128, "indexer_budget": 2048, "indexer_compress_ratio": 4,
            "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512, "ple_embed_dim": 2048,
            "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 8,
            "ngram_vocab_size_base": 10_000_000, "make_ngram_vocab_size_divisible_by": 512,
        });
        NgramHash::new(&Shape::from_json(&json).unwrap())
    }

    /// The production rows of one token.
    fn rows((context, token): (NgramContext, u32)) -> Vec<usize> {
        context
            .grams(token)
            .iter()
            .flat_map(|gram| gram.rows())
            .map(|row| usize::try_from(row).unwrap())
            .collect()
    }

    mod context_and_rows {
        use super::{EOS_TOKEN, NgramContext, VOCAB, reference, rows};

        /// Runs a sequence through both, the reference with the raw previous tokens as its state
        /// holds them.
        fn compare(tokens: &[u32]) {
            let hash = reference();
            let mut raw = vec![EOS_TOKEN; 2];
            let mut context = NgramContext::START;
            for (position, token) in tokens.iter().enumerate() {
                assert_eq!(
                    rows((context, *token)),
                    hash.rows((&raw, *token)),
                    "position {position} of {tokens:?}"
                );
                assert_eq!(context, NgramContext::after(&tokens[..position]));
                raw.remove(0);
                raw.push(*token);
                context = context.then(*token);
            }
        }

        #[test]
        fn match_the_reference_for_every_placement_of_eos() {
            // Every choice of EOS or an ordinary token over 8 positions, the first ones included.
            for mask in 0u32..256 {
                let tokens: Vec<u32> = (0..8)
                    .map(|bit| match mask >> bit & 1 {
                        0 => 1000 + bit * 37,
                        _ => EOS_TOKEN,
                    })
                    .collect();
                compare(&tokens);
            }
        }

        #[test]
        fn match_the_reference_on_random_tokens_and_the_vocabulary_edges() {
            let mut state = 0x9e37_79b9_7f4a_7c15u64;
            let vocab = u64::try_from(VOCAB).unwrap();
            let mut tokens: Vec<u32> = (0..20_000)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    u32::try_from(state % vocab).unwrap()
                })
                .collect();
            let last = u32::try_from(VOCAB).unwrap() - 1;
            tokens.extend([0, 0, 0, last, last, last, 0, last, EOS_TOKEN, 0]);
            compare(&tokens);
        }
    }

    #[test]
    fn keys_do_not_overflow_for_any_token_of_the_vocabulary() {
        let largest = u64::try_from(VOCAB).unwrap() - 1;
        for multiplier in NGRAM_MULTIPLIERS {
            assert!(largest.checked_mul(multiplier).unwrap() < 1 << 63);
        }
    }

    #[test]
    #[ignore = "needs the real checkpoint"]
    fn constants_match_the_checkpoint_buffers() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/Qwen4-35B-A3B-NVFP4");
        let shape = Shape::from_dir(&dir).unwrap();
        let weights = gravel_model::reference::Nvfp4Weights::open((&dir, &shape)).unwrap();
        // `verify` ties the reference to the checkpoint, and the tests above tie this to the reference.
        NgramHash::new(&shape)
            .verify((&weights, "model.language_model.layers.1.ple.ple_embedding."))
            .unwrap();
    }
}

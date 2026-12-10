//! The n-gram hash: multipliers, head sizes and table rows.

use super::{Error, Shape, Weights};

/// `SplitMix64`'s increment.
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
/// `SplitMix64`'s first multiplier.
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
/// `SplitMix64`'s second multiplier.
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;

/// One `SplitMix64` output.
fn splitmix64(input: u64) -> u64 {
    let value = input.wrapping_add(SPLITMIX_GAMMA);
    let value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    let value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

/// `_build_layer_multipliers` for the PLE layer of index 0.
fn multipliers(shape: &Shape) -> Vec<u64> {
    let vocab = u64::try_from(shape.vocab).unwrap_or(u64::MAX).max(1);
    let half_bound = ((i64::MAX.unsigned_abs() / vocab) / 2).max(1);
    let base_seed = shape.seed;
    (1..=u64::try_from(shape.ngram_size).unwrap_or(0))
        .map(|index| {
            let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(index));
            2 * (splitmix64(value) % half_bound) + 1
        })
        .collect()
}

/// Trial division, as `_is_prime` does.
fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }

    if value.is_multiple_of(2) {
        return value == 2;
    }

    (3..)
        .step_by(2)
        .take_while(|divisor| divisor * divisor <= value)
        .all(|divisor| !value.is_multiple_of(divisor))
}

/// `count` consecutive primes starting at `start`.
fn primes_from((start, count): (u64, usize)) -> Vec<u64> {
    (start..)
        .filter(|value| is_prime(*value))
        .take(count)
        .collect()
}

/// Maps a token and its context to n-gram table rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramHash {
    /// One multiplier per context position.
    multipliers: Vec<u64>,
    /// Each head's size.
    sizes: Vec<u64>,
    /// Each head's first row.
    offsets: Vec<u64>,
    /// Heads per n-gram length.
    heads_per_ngram: usize,
    /// The token that ends a segment and pads the context.
    eos: u32,
}

impl NgramHash {
    /// Computes the hash parameters from the config.
    #[must_use]
    pub fn new(shape: &Shape) -> Self {
        let sizes = primes_from((shape.ngram_base, shape.ngram_heads()));
        let offsets = sizes
            .iter()
            .scan(0, |total, size| {
                let offset = *total;
                *total += *size;
                Some(offset)
            })
            .collect();
        Self {
            multipliers: multipliers(shape),
            sizes,
            offsets,
            heads_per_ngram: shape.heads_per_ngram,
            eos: shape.eos,
        }
    }

    /// Rows in the table, padded to the divisor.
    #[must_use]
    pub fn table_rows(&self, divisor: u64) -> u64 {
        self.sizes.iter().sum::<u64>().div_ceil(divisor) * divisor
    }

    /// Checks the computed parameters against the checkpoint's buffers.
    ///
    /// # Errors
    ///
    /// Returns an error if a buffer cannot be read or differs.
    pub fn verify(&self, (weights, prefix): (&dyn Weights, &str)) -> Result<(), Error> {
        [
            ("layer_multipliers", &self.multipliers),
            ("ngram_heads_vocab_sizes", &self.sizes),
            ("ngram_heads_offsets", &self.offsets),
        ]
        .into_iter()
        .try_for_each(|(buffer, values)| {
            let name = format!("{prefix}{buffer}");
            let stored = weights.integers(&name)?;
            let computed: Vec<i64> = values
                .iter()
                .filter_map(|value| i64::try_from(*value).ok())
                .collect();
            if computed == stored {
                Ok(())
            } else {
                Err(Error::Derived {
                    name,
                    computed,
                    stored,
                })
            }
        })
    }

    /// The rows of one token. `context` holds the preceding tokens, oldest first, and is as long
    /// as the longest n-gram's context; it is EOS-filled at the start of a sequence.
    ///
    /// The token `s` back is replaced by EOS if any of the `s` positions before the current one
    /// holds EOS, which is what `_shift_right_ignore_eos` computes.
    #[must_use]
    pub fn rows(&self, (context, token): (&[u32], u32)) -> Vec<usize> {
        let shifted: Vec<u64> = std::iter::once(token)
            .chain((1..=context.len()).map(|back| {
                let window = &context[context.len() - back..];
                if window.contains(&self.eos) {
                    self.eos
                } else {
                    window[0]
                }
            }))
            .map(u64::from)
            .collect();
        let products: Vec<u64> = shifted
            .iter()
            .zip(&self.multipliers)
            .map(|(token, multiplier)| token.wrapping_mul(*multiplier))
            .collect();
        self.sizes
            .chunks_exact(self.heads_per_ngram)
            .zip(self.offsets.chunks_exact(self.heads_per_ngram))
            .enumerate()
            .flat_map(|(block, (sizes, offsets))| {
                let mix = products[..block + 2]
                    .iter()
                    .fold(0, |mixed, product| mixed ^ product);
                sizes.iter().zip(offsets).map(move |(size, offset)| {
                    usize::try_from(offset + mix % size).unwrap_or(usize::MAX)
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{NgramHash, Shape, is_prime, multipliers, primes_from};

    /// The real model's shape, for the values the spec records.
    fn real_shape() -> Shape {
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
        Shape::from_json(&json).unwrap()
    }

    mod multipliers_values {
        use super::{multipliers, real_shape};

        #[test]
        fn match_the_values_recorded_in_the_spec() {
            assert_eq!(
                multipliers(&real_shape()),
                vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
            );
        }
    }

    mod is_prime_values {
        use super::is_prime;

        #[test]
        fn classifies_small_values() {
            let primes: Vec<u64> = (0..20).filter(|value| is_prime(*value)).collect();
            assert_eq!(primes, vec![2, 3, 5, 7, 11, 13, 17, 19]);
        }
    }

    mod primes_from_values {
        use super::primes_from;

        #[test]
        fn lists_the_primes_recorded_in_the_spec() {
            assert_eq!(
                primes_from((10_000_000, 3)),
                vec![10_000_019, 10_000_079, 10_000_103]
            );
        }
    }

    mod table_rows_value {
        use super::{NgramHash, real_shape};

        #[test]
        fn matches_the_real_table() {
            assert_eq!(NgramHash::new(&real_shape()).table_rows(512), 160_003_584);
        }
    }

    mod rows_context {
        use super::{NgramHash, real_shape};

        /// The real model's EOS.
        const EOS: u32 = 248_044;

        #[test]
        fn treats_an_eos_after_the_older_token_as_cutting_it_off() {
            let hash = NgramHash::new(&real_shape());
            assert_eq!(hash.rows((&[7, EOS], 9)), hash.rows((&[EOS, EOS], 9)));
        }

        #[test]
        fn keeps_the_newer_token_after_an_older_eos() {
            let hash = NgramHash::new(&real_shape());
            assert_eq!(hash.rows((&[EOS, 8], 9)), hash.rows((&[EOS, 8], 9)));
            assert_ne!(hash.rows((&[EOS, 8], 9))[0], hash.rows((&[EOS, EOS], 9))[0]);
        }

        #[test]
        fn yields_one_row_per_head_within_its_head_range() {
            let hash = NgramHash::new(&real_shape());
            let rows = hash.rows((&[5, 6], 7));
            assert_eq!(rows.len(), 16);
            assert!(rows.iter().all(|row| *row < 160_003_584));
        }
    }
}

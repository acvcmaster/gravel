//! Parity of the embedding, the output head and token selection with exact computations.
//!
//! # Tolerances
//!
//! Logits: the bound of `tests/parity_dense.rs`. Ranks and tokens: equal to a full sort by logit and
//! then id, and to the same arithmetic in `f64`. Probabilities: 1e-6, since the kernel computes in
//! `f64` and rounds to FP32 once. Sampled frequencies: a chi-squared test with fixed seeds.

#![allow(clippy::unwrap_used, reason = "tests fail by panicking")]
#![allow(clippy::print_stdout, reason = "tests report their measured errors")]

mod dense_support;

use dense_support::{Card, PREFIX, TOKENS, cards, collect_final, fetch, real, to_bf16, vectors};
use gravel_kernels::dense::{DenseKernels, Linear, RowRange, Uploader, WeightFormat};
use gravel_kernels::fixture::{Rng, bf16_bits_to_f32, f32_to_bf16_bits};
use gravel_kernels::head::{
    Candidates, HEAD_SHAPE, HeadKernels, INVALID_TOKEN, Logits, Lookup, Sampling, Selection,
    SupportLayout, VOCAB, logits_bytes, scratch_bytes,
};
use gravel_model::geometry;
use gravel_sys::cuda::{DeviceBuffer, DevicePtr};

/// The vocabulary size as a length.
const WORDS: usize = VOCAB as usize;
/// Values of a hidden vector.
const HIDDEN: usize = 2048;
/// The unit roundoff of FP32.
const FP32_ROUNDOFF: f64 = 1.0 / 16_777_216.0;

/// A card with the kernels.
struct Head {
    /// The card.
    card: Card,
    /// The linear layers.
    dense: DenseKernels,
    /// The kernels.
    kernels: HeadKernels,
}

/// Opens both cards.
fn heads() -> Vec<Head> {
    cards()
        .into_iter()
        .map(|card| {
            let dense = DenseKernels::load(&card.context).unwrap();
            Head {
                kernels: HeadKernels::load((&card.context, &dense)).unwrap(),
                dense,
                card,
            }
        })
        .collect()
}

/// One selection's results.
struct Chosen {
    /// The token of each row.
    tokens: Vec<u32>,
    /// The candidates' probabilities, row by row.
    probabilities: Vec<f32>,
}

impl Head {
    /// Uploads the real output head.
    fn upload(&self, (bytes, format): (&[u8], WeightFormat)) -> (DeviceBuffer, Linear) {
        let buffer = self
            .card
            .context
            .alloc(HEAD_SHAPE.device_bytes(format))
            .unwrap();
        let weight = Linear::at((buffer.ptr(), HEAD_SHAPE, format)).unwrap();
        let uploader = Uploader::new((&self.card.context, &self.dense, 64 << 20)).unwrap();
        let range = RowRange {
            weight,
            first_row: 0,
            bytes,
        };
        uploader.upload((&self.card.stream, &range)).unwrap();
        (buffer, weight)
    }

    /// Computes logits.
    fn logits(&self, (head, hidden, rows): (Linear, &[u16], usize)) -> (DeviceBuffer, Vec<u16>) {
        let hidden = self.card.store(&hidden[..rows * HIDDEN]);
        let count = u32::try_from(rows).unwrap();
        let logits = self.card.context.alloc(logits_bytes(count)).unwrap();
        let request = Logits {
            head,
            hidden: hidden.ptr(),
            logits: logits.ptr(),
            rows: count,
        };
        self.kernels.logits((&self.card.stream, &request)).unwrap();
        self.card.stream.sync().unwrap();
        let values = fetch((&logits, rows * WORDS));
        (logits, values)
    }

    /// Selects a token for each of `uniforms`, over stored logits.
    fn select(
        &self,
        (logits, sampling, uniforms, candidates): (DevicePtr, Sampling, &[f32], &[u32]),
    ) -> Chosen {
        let rows = u32::try_from(uniforms.len()).unwrap();
        let per_row = candidates.len() / uniforms.len();
        let uniforms = self.card.store(uniforms);
        let tokens = self.card.store(&vec![7u32; rows as usize + 4]);
        let ids = self.card.store(&[candidates, &[0]].concat());
        let probabilities = self.card.store(&vec![-1f32; candidates.len() + 4]);
        let scratch = self.card.context.alloc(scratch_bytes(rows)).unwrap();
        let selection = Selection {
            logits,
            sampling,
            uniforms: uniforms.ptr(),
            tokens: tokens.ptr(),
            candidates: (per_row > 0).then(|| Candidates {
                ids: ids.ptr(),
                probabilities: probabilities.ptr(),
                per_row: u32::try_from(per_row).unwrap(),
            }),
            scratch: scratch.ptr(),
            rows,
        };
        self.kernels
            .select((&self.card.stream, &selection))
            .unwrap();
        self.card.stream.sync().unwrap();
        let mut tokens: Vec<u32> = fetch((&tokens, rows as usize + 4));
        assert!(tokens[rows as usize..].iter().all(|token| *token == 7));
        tokens.truncate(rows as usize);
        let mut values: Vec<f32> = fetch((&probabilities, candidates.len() + 4));
        assert!(
            values[candidates.len()..]
                .iter()
                .all(|value| value.to_bits() == (-1f32).to_bits())
        );
        values.truncate(candidates.len());
        Chosen {
            tokens,
            probabilities: values,
        }
    }
}

/// The 64 best ids of a row and their logits, by a full sort.
fn ranked(row: &[u16]) -> Vec<(u32, f64)> {
    let mut all: Vec<(u32, f32)> = (0u32..)
        .zip(row.iter().map(|bits| bf16_bits_to_f32(*bits) + 0.0))
        .collect();
    all.sort_by(|left, right| right.1.total_cmp(&left.1).then(left.0.cmp(&right.0)));
    all.truncate(64);
    all.into_iter()
        .map(|(id, value)| (id, f64::from(value)))
        .collect()
}

/// The exact sampling distribution: kept ids in rank order with their probabilities.
fn distribution((best, sampling): (&[(u32, f64)], Sampling)) -> Vec<(u32, f64)> {
    if sampling.temperature == 0.0 {
        return vec![(best[0].0, 1.0)];
    }

    let top = &best[..sampling.top_k as usize];
    let weights: Vec<f64> = top
        .iter()
        .map(|(_, value)| ((value - best[0].1) / f64::from(sampling.temperature)).exp())
        .collect();
    let all: f64 = weights.iter().sum();
    let mut before = 0.0;
    let mut kept = Vec::new();
    for ((id, _), weight) in top.iter().zip(weights) {
        if !kept.is_empty() && before >= f64::from(sampling.top_p) * all {
            break;
        }

        kept.push((*id, weight));
        before += weight;
    }

    kept.into_iter()
        .map(|(id, weight)| (id, weight / before))
        .collect()
}

/// The token a random number picks, in exact arithmetic.
fn pick((kept, uniform): (&[(u32, f64)], f32)) -> u32 {
    let mut reached = 0.0;
    for (id, probability) in kept {
        reached += probability;
        if f64::from(uniform) < reached {
            return *id;
        }
    }

    kept[kept.len() - 1].0
}

/// Settings from greedy to nearly unfiltered.
fn settings() -> Vec<Sampling> {
    let make = |temperature, top_k, top_p| Sampling {
        temperature,
        top_k,
        top_p,
    };
    vec![
        Sampling::GREEDY,
        make(0.6, 20, 0.95),
        make(1.0, 64, 1.0),
        make(1.5, 64, 0.8),
        make(0.05, 3, 0.5),
        make(5.0, 1, 1.0),
    ]
}

/// Checks tokens and probabilities of some rows against the exact distribution.
fn check_rows((head, label, rows): (&Head, &str, &[Vec<u16>])) {
    let logits = head.card.store(&rows.concat());
    let best: Vec<_> = rows.iter().map(|row| ranked(row)).collect();
    // All the ranks, and three ids that are normally not among them.
    let candidates: Vec<u32> = best
        .iter()
        .flat_map(|best| best.iter().map(|(id, _)| *id).chain([0, 77, VOCAB - 1]))
        .collect();
    let mut rng = Rng::new(9);
    for sampling in settings() {
        let kept: Vec<_> = best
            .iter()
            .map(|best| distribution((best, sampling)))
            .collect();
        for round in 0..20 {
            let uniforms: Vec<f32> = rows
                .iter()
                .map(|_| match round {
                    0 => 0.0,
                    1 => 1.0 - f32::EPSILON / 2.0,
                    _ => rng.uniform(),
                })
                .collect();
            let chosen = head.select((logits.ptr(), sampling, &uniforms, &candidates));
            for (row, kept) in kept.iter().enumerate() {
                let expected = pick((kept, uniforms[row]));
                assert_eq!(
                    chosen.tokens[row], expected,
                    "{label} {sampling:?} row {row} u={}",
                    uniforms[row]
                );
                for (id, actual) in candidates[row * 67..][..67]
                    .iter()
                    .zip(&chosen.probabilities[row * 67..])
                {
                    let wanted = kept
                        .iter()
                        .find(|(kept, _)| kept == id)
                        .map_or(0.0, |(_, probability)| *probability);
                    assert!(
                        (f64::from(*actual) - wanted).abs() <= 1e-6,
                        "{label} {sampling:?} row {row} id {id}: {actual}, not {wanted}"
                    );
                }
            }
        }
    }
}

/// A row of random logits with many equal values, as BF16 has.
fn random_row(seed: u64) -> Vec<u16> {
    let mut rng = Rng::new(seed);
    (0..WORDS)
        .map(|_| f32_to_bf16_bits(rng.normal() * 3.0))
        .collect()
}

#[test]
#[ignore = "needs both GPUs"]
fn selection_is_exact_on_ties_signs_and_places() {
    let mut rows = vec![random_row(1), random_row(2)];
    // Everything equal: the 64 lowest ids must win.
    rows.push(vec![0x3f80; WORDS]);
    // Both zeros are the same value.
    rows.push(
        (0..WORDS)
            .map(|id| if id % 3 == 0 { 0x8000 } else { 0 })
            .collect(),
    );
    // All negative.
    rows.push(
        (0..WORDS)
            .map(|id| 0xc000 + u16::try_from(id % 97).unwrap())
            .collect(),
    );
    // The best are the last ids, so every chunk but one is useless.
    let mut last = vec![0xc000; WORDS];
    last[WORDS - 70..].fill(0x4100);
    last[WORDS - 1] = 0x4200;
    rows.push(last);
    // A tie across chunks that does not fit: 40 better ones, then one equal value in every 1000 ids.
    let mut spread = vec![0xc000; WORDS];
    (0..WORDS).step_by(1000).for_each(|id| spread[id] = 0x4000);
    spread[200_000..200_040].fill(0x4100);
    rows.push(spread);
    // -infinity everywhere but a few places.
    let mut few = vec![0xff80; WORDS];
    few[12_345] = 0x3f80;
    few[5] = 0x3f00;
    rows.push(few);
    for head in heads() {
        check_rows((&head, &head.card.name, &rows));
        check_rows((&head, "one row", &rows[..1]));
        check_rows((
            &head,
            "large",
            &[rows.clone(), rows.clone(), rows.clone()].concat(),
        ));
    }

    assert_eq!(WORDS, geometry::VOCAB);
}

#[test]
#[ignore = "needs both GPUs"]
fn unusable_rows_and_random_numbers_give_the_invalid_token() {
    let mut nan = random_row(3);
    nan[100_000] = 0x7fc0;
    let mut negative_nan = random_row(3);
    negative_nan[100_000] = 0xffc1;
    let mut infinite = random_row(3);
    infinite[9] = 0x7f80;
    let sampling = settings()[1];
    for head in heads() {
        for row in [&nan, &negative_nan, &infinite, &vec![0xff80; WORDS]] {
            let logits = head.card.store(row);
            for sampling in [Sampling::GREEDY, sampling] {
                let chosen = head.select((logits.ptr(), sampling, &[0.5], &[1]));
                assert_eq!(chosen.tokens, [INVALID_TOKEN]);
                assert!(chosen.probabilities[0].abs() < f32::EPSILON);
            }
        }

        let logits = head.card.store(&random_row(3));
        for uniform in [-0.1, 1.0, f32::NAN] {
            let chosen = head.select((logits.ptr(), sampling, &[uniform], &[]));
            assert_eq!(chosen.tokens, [INVALID_TOKEN]);
        }
    }
}

/// A row of plausible real logits: long-tailed, with a few likely tokens.
fn peaked_row() -> Vec<u16> {
    let mut row = random_row(4);
    for (index, id) in [5usize, 900, 4097, 77_777, 150_000, 248_319]
        .iter()
        .enumerate()
    {
        row[*id] = f32_to_bf16_bits(13.0 - 0.4 * f32::from(u8::try_from(index).unwrap()));
    }

    row
}

#[test]
#[ignore = "needs both GPUs"]
fn sampled_frequencies_follow_the_exact_distribution() {
    const ROWS: usize = 256;
    const LAUNCHES: usize = 1000;
    let row = peaked_row();
    let best = ranked(&row);
    for head in heads() {
        let logits = head.card.store(&row.repeat(ROWS));
        for (index, sampling) in settings().into_iter().enumerate().skip(1) {
            let kept = distribution((&best, sampling));
            let mut counts = vec![0u32; kept.len()];
            let mut rng = Rng::new(100 + index as u64);
            for _ in 0..LAUNCHES {
                let uniforms: Vec<f32> = (0..ROWS).map(|_| rng.uniform()).collect();
                for token in head.select((logits.ptr(), sampling, &uniforms, &[])).tokens {
                    let rank = kept.iter().position(|(id, _)| *id == token);
                    counts[rank.expect("a token outside the distribution")] += 1;
                }
            }

            #[expect(clippy::cast_precision_loss, reason = "the counts are small")]
            let draws = (ROWS * LAUNCHES) as f64;
            let squared: f64 = kept
                .iter()
                .zip(&counts)
                .map(|((_, probability), count)| {
                    let wanted = probability * draws;
                    (f64::from(*count) - wanted).powi(2) / wanted
                })
                .sum();
            #[expect(clippy::cast_precision_loss, reason = "at most 63")]
            let freedom = (kept.len() - 1) as f64;
            println!(
                "{} {sampling:?}: {} kept, chi-squared {squared:.1} with {freedom} degrees of freedom over {draws} draws",
                head.card.name,
                kept.len()
            );
            // About 5 standard deviations above the mean; a wrong distribution gives thousands.
            assert!(squared <= freedom + 5.0 * (2.0 * freedom).sqrt() + 1e-9);
            let smallest = kept.iter().fold(1.0, |low: f64, (_, p)| low.min(*p));
            assert!(smallest * draws > 5.0, "a rank is too rare for the test");
        }
    }
}

/// Exact sums and their magnitudes of one row of the head for every token, as the format stores it.
#[expect(clippy::cast_possible_truncation, reason = "codes are within i8")]
fn exact_row((row, tokens, format): (&[f32], &[Vec<f64>], WeightFormat)) -> Vec<(f64, f64)> {
    let scale = row.iter().fold(0f32, |most, value| most.max(value.abs())) / 127.0;
    let weights: Vec<f64> = row
        .iter()
        .map(|value| match format {
            WeightFormat::Bf16 => f64::from(*value),
            WeightFormat::Int8Rows => {
                let code = (value / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
                f64::from(code) * f64::from(scale)
            }
        })
        .collect();
    tokens
        .iter()
        .map(|token| {
            weights
                .iter()
                .zip(token)
                .fold((0.0, 0.0), |(sum, mass), (w, x)| {
                    (sum + w * x, mass + (w * x).abs())
                })
        })
        .collect()
}

#[test]
#[ignore = "needs both GPUs and the checkpoint"]
fn real_logits_match_the_exact_sums_and_select_exactly() {
    let found = collect_final();
    let case = &found.cases[found.cases.len() - 1];
    assert_eq!(case.name, "lm_head");
    let tokens: Vec<Vec<f64>> = vectors((&case.inputs, HIDDEN))
        .map(|token| token.iter().map(|value| f64::from(*value)).collect())
        .collect();
    let hidden = to_bf16(&case.inputs);
    let heads = heads();
    for format in [WeightFormat::Bf16, WeightFormat::Int8Rows] {
        let rows: Vec<&[f32]> = case.matrix.rows_iter().collect();
        let expected: Vec<Vec<(f64, f64)>> = std::thread::scope(|scope| {
            let jobs: Vec<_> = rows
                .chunks(WORDS.div_ceil(12))
                .map(|part| {
                    let tokens = &tokens;
                    scope.spawn(move || {
                        part.iter()
                            .map(|row| exact_row((row, tokens, format)))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            jobs.into_iter()
                .flat_map(|job| job.join().unwrap())
                .collect()
        });
        for head in &heads {
            let (_weight, linear) = head.upload((&case.bytes, format));
            for count in [1, 3, 8, TOKENS] {
                let (_logits, actual) = head.logits((linear, &hidden, count));
                let mut off = 0usize;
                for (index, bits) in actual.iter().enumerate() {
                    let (token, id) = (index / WORDS, index % WORDS);
                    let (sum, mass) = expected[id][token];
                    let allowed = 146.0 * FP32_ROUNDOFF * mass;
                    #[expect(clippy::cast_possible_truncation, reason = "BF16 is compared")]
                    let [low, middle, high] = [sum - allowed, sum, sum + allowed]
                        .map(|value| f32_to_bf16_bits(value as f32));
                    let value = bf16_bits_to_f32(*bits);
                    assert!(
                        bf16_bits_to_f32(low) <= value && value <= bf16_bits_to_f32(high),
                        "{format:?} token {token} id {id}: {value}, not {sum}"
                    );
                    off += usize::from(*bits != middle);
                }

                println!(
                    "{} {format:?} T={count}: {off} of {} logits are not the rounded exact sum",
                    head.card.name,
                    actual.len()
                );
                let rows: Vec<Vec<u16>> = vectors((&actual, WORDS)).map(<[u16]>::to_vec).collect();
                if count == 8 {
                    check_rows((head, "real logits", &rows));
                }
            }
        }
    }
}

#[test]
#[ignore = "needs both GPUs and the checkpoint"]
fn embedding_rows_reach_every_stream_and_bad_ids_give_nan() {
    let bytes = real().bytes(&format!("{PREFIX}embed_tokens.weight"));
    let mut ids = real().ids.clone();
    ids.extend([0, VOCAB - 1, VOCAB, INVALID_TOKEN]);
    for head in heads() {
        let table = head.card.store(&bytes);
        let streams = head.card.context.alloc(ids.len() * 8192 * 2).unwrap();
        let stored = head.card.store(&ids);
        let lookup = Lookup {
            table: table.ptr(),
            ids: stored.ptr(),
            streams: streams.ptr(),
            tokens: u32::try_from(ids.len()).unwrap(),
        };
        head.kernels.embed((&head.card.stream, &lookup)).unwrap();
        head.card.stream.sync().unwrap();
        let streams: Vec<u16> = fetch((&streams, ids.len() * 8192));
        for (id, token) in ids.iter().zip(vectors((&streams, 8192))) {
            let expected: Vec<u16> = match *id {
                id if id < VOCAB => bytes[id as usize * HIDDEN * 2..][..HIDDEN * 2]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| u16::from_le_bytes(*pair))
                    .collect(),
                _ => vec![0x7fc0; HIDDEN],
            };
            assert!(
                vectors((token, HIDDEN)).all(|stream| stream == expected),
                "id {id}"
            );
        }
    }
}

#[test]
#[ignore = "needs both GPUs"]
fn parameter_structs_have_the_compiled_sizes() {
    for head in heads() {
        for (function, size) in head.kernels.param_sizes() {
            assert_eq!(function.param_bytes(), size, "{}", function.name());
        }
    }
}

/// The distribution that a row is sampled from: temperature, top-k, top-p, in `f64`.
fn ranked_distribution((logits, sampling): (&[f32], Sampling)) -> Vec<(u32, f32, f64)> {
    let mut ranked: Vec<(u32, f32)> = (0..).zip(logits.iter().copied()).collect();
    ranked.sort_by(|left, right| right.1.total_cmp(&left.1));
    ranked.truncate(SupportLayout::RANKS);
    let temperature = f64::from(sampling.temperature);
    let weights: Vec<f64> = ranked
        .iter()
        .take(sampling.top_k as usize)
        .map(|(_, logit)| (f64::from(logit - ranked[0].1) / temperature).exp())
        .collect();
    let limit = f64::from(sampling.top_p) * weights.iter().sum::<f64>();
    let mut total = 0.0;
    let kept = weights
        .iter()
        .take_while(|weight| {
            let keeps = total == 0.0 || total < limit;
            total += if keeps { **weight } else { 0.0 };
            keeps
        })
        .count();
    let probability = |rank: usize| {
        if rank < kept {
            weights[rank] / total
        } else {
            0.0
        }
    };
    ranked
        .iter()
        .enumerate()
        .map(|(rank, (id, logit))| (*id, *logit, probability(rank)))
        .collect()
}

#[test]
#[ignore = "needs a GPU"]
fn the_support_is_the_distribution_that_tokens_come_from() {
    let head = heads().remove(0);
    let mut rng = Rng::new(11);
    let rows = 3;
    let mut bits: Vec<u16> = (0..rows * WORDS)
        .map(|_| f32_to_bf16_bits(rng.normal() * 3.0))
        .collect();
    // A row without a usable logit.
    bits[2 * WORDS + 5] = f32_to_bf16_bits(f32::NAN);
    let logits = head.card.store(&bits);
    let uniforms = head.card.store(&vec![0.3f32; rows]);
    let tokens = head.card.store(&vec![0u32; rows]);
    let count = u32::try_from(rows).unwrap();
    let scratch = head.card.context.alloc(scratch_bytes(count)).unwrap();
    let support = head
        .card
        .store(&vec![7u32; (rows + 1) * SupportLayout::WORDS]);
    for sampling in [
        (1.0, 20, 0.95),
        (0.6, 64, 1.0),
        (2.0, 5, 0.5),
        (0.0, 20, 0.95),
    ]
    .map(|(temperature, top_k, top_p)| Sampling {
        temperature,
        top_k,
        top_p,
    }) {
        let selection = Selection {
            logits: logits.ptr(),
            sampling,
            uniforms: uniforms.ptr(),
            tokens: tokens.ptr(),
            candidates: None,
            scratch: scratch.ptr(),
            rows: count,
        };
        head.kernels
            .select((&head.card.stream, &selection))
            .unwrap();
        head.card.stream.sync().unwrap();
        let plain: Vec<u32> = fetch((&tokens, rows));
        head.kernels
            .select_and_report((&head.card.stream, &selection, support.ptr()))
            .unwrap();
        head.card.stream.sync().unwrap();
        assert_eq!(
            fetch::<u32>((&tokens, rows)),
            plain,
            "reporting changed a choice"
        );
        let words: Vec<u32> = fetch((&support, (rows + 1) * SupportLayout::WORDS));
        assert!(
            words[rows * SupportLayout::WORDS..]
                .iter()
                .all(|word| *word == 7)
        );
        for row in 0..rows - 1 {
            let values: Vec<f32> = bits[row * WORDS..][..WORDS]
                .iter()
                .map(|bits| bf16_bits_to_f32(*bits))
                .collect();
            let found = &words[row * SupportLayout::WORDS..][..SupportLayout::WORDS];
            let mut kept = 0;
            for (rank, (id, logit, probability)) in ranked_distribution((&values, sampling))
                .into_iter()
                .enumerate()
            {
                assert_eq!(found[SupportLayout::IDS + rank], id, "rank {rank}");
                assert_eq!(found[SupportLayout::LOGITS + rank], logit.to_bits());
                let reported =
                    f64::from(f32::from_bits(found[SupportLayout::PROBABILITIES + rank]));
                let expected = match (sampling.temperature > 0.0, rank) {
                    (true, _) => probability,
                    (false, 0) => 1.0,
                    (false, _) => 0.0,
                };
                assert!(
                    (reported - expected).abs() < 1e-6,
                    "rank {rank}: {reported}, {expected}"
                );
                kept += u32::from(expected > 0.0);
            }

            assert_eq!(found[0], kept, "{sampling:?}");
        }

        assert_eq!(
            words[2 * SupportLayout::WORDS],
            0,
            "a broken row keeps nothing"
        );
    }
}

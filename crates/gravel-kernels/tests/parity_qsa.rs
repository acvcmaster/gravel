//! Parity of the sparse attention kernels with `gravel_model::reference`, on both cards.

#![allow(clippy::unwrap_used, reason = "tests fail by panicking")]
#![allow(clippy::print_stdout, reason = "tests report their measured errors")]

mod qsa_support;

use std::collections::BTreeSet;

use gravel_kernels::dense::WeightFormat;
use gravel_kernels::fixture::{Rng, bf16_bits_to_f32, f32_to_bf16_bits};
use gravel_kernels::qsa::{BUDGET, INPUT_ROWS, Limits, State, Window};
use gravel_model::reference::{QsaState, bf16_round};
use qsa_support::{
    CELL, Expected, Fixture, HIDDEN, INDEX_DIM, Sequence, cards, parallel, read, ulps, upload,
    values, zero_weights,
};

/// The distance between two rows relative to the second one, in root mean square.
fn distance((actual, expected): (&[f32], &[f32])) -> f32 {
    let error: f32 = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    let energy: f32 = expected.iter().map(|value| value * value).sum();
    (error / energy).sqrt()
}

/// The mean and the largest of a list of distances.
fn mean_and_worst(values: &[f32]) -> (f32, f32) {
    #[expect(clippy::cast_precision_loss, reason = "a run is short")]
    let mean = values.iter().sum::<f32>() / values.len() as f32;
    (mean, values.iter().copied().fold(0.0, f32::max))
}

#[test]
#[ignore = "needs both cards"]
fn parameter_sizes_match_the_compiled_kernels() {
    for card in cards() {
        for (function, size) in card.kernels.param_sizes() {
            assert_eq!(function.param_bytes(), size, "{}", function.name());
        }
    }
}

/// The limit of FP32's relative rounding error.
const FP32_ROUNDOFF: f64 = 1.0 / 16_777_216.0;

/// Scores for one selection test, by name.
fn score_patterns(groups: usize) -> Vec<(&'static str, Vec<f32>)> {
    let mut rng = Rng::new(groups as u64);
    let mut values = |make: &mut dyn FnMut(&mut Rng, usize) -> f32| -> Vec<f32> {
        (0..groups).map(|group| make(&mut rng, group)).collect()
    };
    #[expect(clippy::cast_precision_loss, reason = "the indices are small")]
    let rows = vec![
        ("spread", values(&mut |rng, _| 5.0 + rng.normal())),
        ("half zero", values(&mut |rng, _| rng.normal().max(0.0))),
        (
            "nearly all zero",
            values(&mut |rng, _| if rng.uniform() < 0.01 { 1.0 } else { 0.0 }),
        ),
        ("all equal", values(&mut |_, _| 2.5)),
        (
            "8 distinct values",
            values(&mut |rng, _| (rng.uniform() * 8.0).floor()),
        ),
        (
            "adjacent floats",
            values(&mut |_, group| {
                f32::from_bits(0x4120_0000 + u32::try_from(group * 7919 % groups / 2).unwrap())
            }),
        ),
        (
            "all magnitudes",
            values(&mut |rng, _| (rng.uniform() * 160.0 - 80.0).exp()),
        ),
        ("rising", values(&mut |_, group| group as f32)),
        ("falling", values(&mut |_, group| (groups - group) as f32)),
    ];
    rows
}

/// The 512 best groups, the lowest index winning ties, in ascending order.
fn best_groups(scores: &[f32]) -> Vec<u32> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|left, right| {
        scores[*right]
            .total_cmp(&scores[*left])
            .then(left.cmp(right))
    });
    order.truncate(BUDGET);
    order.sort_unstable();
    order
        .into_iter()
        .map(|group| u32::try_from(group).unwrap())
        .collect()
}

#[test]
#[ignore = "needs both cards"]
fn selection_matches_a_sort_for_hard_scores() {
    for card in cards() {
        let layer = upload((&card, WeightFormat::Bf16, &zero_weights()));
        for groups in [
            513usize, 514, 600, 1024, 2048, 5003, 16_384, 65_537, 262_144,
        ] {
            let patterns = score_patterns(groups + 8);
            let limits = Limits {
                rows: 9,
                context: groups * 4 + 64,
            };
            let mut sequence = Sequence::unfilled((&card, &layer, limits));
            // Row 3 is the first to see one more group, so the rows see different counts.
            sequence.count = groups * 4;
            let count = u32::try_from(sequence.count).unwrap();
            sequence.position.write((0, &[count])).unwrap();
            let stride = (limits.context / 4).next_multiple_of(256);
            for (row, (_, scores)) in patterns.iter().enumerate() {
                let target = &sequence.workspace.scores;
                target.write((row * stride * 4, scores)).unwrap();
            }

            let window = sequence.window(9);
            card.kernels
                .choose((&card.stream, &window, (0, 9)))
                .unwrap();
            card.stream.sync().unwrap();
            let counts = read::<u32>((&sequence.workspace.selected_count, 0, 9));
            let selected = read::<u32>((&sequence.workspace.selected, 0, 9 * BUDGET));
            assert_eq!(counts, vec![512; 9]);
            for (row, (name, scores)) in patterns.iter().enumerate() {
                let visible = (sequence.count + row + 1) / 4;
                assert!(
                    selected[row * BUDGET..][..BUDGET] == best_groups(&scores[..visible]),
                    "{}: {name} over {visible} groups",
                    card.name
                );
            }
        }
    }
}

/// Group scores computed in FP64 from the BF16 values a side used, with a bound on what FP32 may add.
struct ExactScores {
    /// The scores, without the division by `sqrt(128)`.
    scores: Vec<f64>,
    /// For each score, how far an FP32 tensor core sum may be from it.
    bounds: Vec<f64>,
}

impl ExactScores {
    /// Scores every group for one row's 4 query heads.
    fn new((queries, compressed): (&[f32], &[f32])) -> Self {
        let mut scores = Vec::new();
        let mut bounds = Vec::new();
        for key in compressed.as_chunks::<INDEX_DIM>().0 {
            let mut score = 0.0;
            let mut mass = 0.0;
            for query in queries.as_chunks::<INDEX_DIM>().0 {
                let mut head = 0.0f64;
                for (q, k) in query.iter().zip(key) {
                    let product = f64::from(*q) * f64::from(*k);
                    head += product;
                    mass += product.abs();
                }

                score += head.max(0.0);
            }

            scores.push(score);
            // 8 tile steps of up to 18 internal roundings, and 3 additions of heads.
            bounds.push(FP32_ROUNDOFF * 29.0 * mass);
        }

        Self { scores, bounds }
    }

    /// Whether `picked` is a top 512 up to rounding: no group left out can beat one that was kept. Equal
    /// keys give equal scores whatever the rounding, so among those the lowest index must win.
    fn allows(&self, (picked, compressed): (&BTreeSet<usize>, &[f32])) -> bool {
        let left_out = (0..self.scores.len()).filter(|group| !picked.contains(group));
        let weakest = picked
            .iter()
            .map(|group| self.scores[*group] + self.bounds[*group])
            .fold(f64::INFINITY, f64::min);
        let cut = picked
            .iter()
            .map(|group| self.scores[*group] - self.bounds[*group])
            .fold(f64::INFINITY, f64::min);
        let key = |group: usize| &compressed[group * INDEX_DIM..][..INDEX_DIM];
        left_out
            .filter(|group| self.scores[*group] + self.bounds[*group] >= cut)
            .all(|group| {
                self.scores[group] - self.bounds[group] <= weakest
                    && picked
                        .iter()
                        .filter(|kept| **kept > group)
                        .all(|kept| key(*kept) != key(group))
            })
    }
}

/// How selections compared over a run, with every difference accounted for.
#[derive(Default)]
struct Accounts {
    /// Rows that had more than 512 groups to choose from.
    contested: usize,
    /// Rows whose selection differs from the reference's.
    different: usize,
    /// Groups that differ where both sides scored identical inputs.
    rounding: usize,
    /// Groups that differ where a query or compressed key value was one ulp away.
    upstream: usize,
    /// Rows whose indexer queries differ from the reference's anywhere.
    changed_queries: usize,
}

/// What a card produced for one row.
struct Record {
    /// The row's position.
    position: usize,
    /// The output.
    output: Vec<f32>,
    /// The indexer queries.
    queries: Vec<f32>,
    /// The attended cells.
    cells: BTreeSet<usize>,
}

/// The compressed keys of both sides.
struct CompressedKeys<'a> {
    /// The card's.
    ours: &'a [f32],
    /// The reference's.
    theirs: &'a [f32],
}

impl Accounts {
    /// Compares one row's selection.
    fn check((record, expected, keys): (&Record, &Expected, &CompressedKeys<'_>)) -> Self {
        let Record {
            position,
            queries,
            cells,
            ..
        } = record;
        let row = position - expected.start;
        let visible = (position + 1) / 4;
        let mut accounts = Self::default();
        if visible <= BUDGET {
            assert_eq!(*cells, expected.cells[row], "position {position}");
            return accounts;
        }

        accounts.contested = 1;
        let groups = |cells: &BTreeSet<usize>| -> BTreeSet<usize> {
            cells
                .iter()
                .filter(|cell| **cell < visible * 4)
                .map(|cell| cell / 4)
                .collect()
        };
        let (ours, theirs) = (groups(cells), groups(&expected.cells[row]));
        assert_eq!((ours.len(), theirs.len()), (BUDGET, BUDGET));
        let tail = |cells: &BTreeSet<usize>| cells.range(visible * 4..).count();
        assert_eq!(
            tail(cells),
            tail(&expected.cells[row]),
            "position {position}: the incomplete group"
        );
        let own_keys = &keys.ours[..visible * INDEX_DIM];
        let reference_keys = &keys.theirs[..visible * INDEX_DIM];
        let changed = queries
            .iter()
            .zip(&expected.queries[row])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        accounts.changed_queries = usize::from(changed > 0);
        let exact = ExactScores::new((queries, own_keys));
        assert!(
            exact.allows((&ours, own_keys)),
            "position {position}: not a top 512 of its own scores"
        );
        if ours == theirs {
            return accounts;
        }

        let reference = ExactScores::new((&expected.queries[row], reference_keys));
        assert!(
            reference.allows((&theirs, reference_keys)),
            "position {position}: the reference's own selection"
        );
        accounts.different = 1;
        let differing: Vec<usize> = ours.symmetric_difference(&theirs).copied().collect();
        let key = |keys: &[f32], group: usize| keys[group * INDEX_DIM..][..INDEX_DIM].to_vec();
        let changed_keys = differing
            .iter()
            .filter(|group| key(own_keys, **group) != key(reference_keys, **group))
            .count();
        for group in &differing {
            let side = if ours.contains(group) {
                "kernel"
            } else {
                "reference"
            };
            println!(
                "  position {position}: group {group} only in the {side}, score {:.6} here and {:.6} in the \
                 reference, FP32 bound {:.1e}; {changed} query values and {changed_keys} of these keys differ",
                exact.scores[*group], reference.scores[*group], exact.bounds[*group]
            );
        }

        if changed + changed_keys == 0 {
            accounts.rounding = differing.len();
        } else {
            accounts.upstream = differing.len();
        }

        accounts
    }

    /// Adds another row's counts.
    fn add(self, other: &Self) -> Self {
        Self {
            contested: self.contested + other.contested,
            different: self.different + other.different,
            rounding: self.rounding + other.rounding,
            upstream: self.upstream + other.upstream,
            changed_queries: self.changed_queries + other.changed_queries,
        }
    }
}

impl std::fmt::Display for Accounts {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "{} rows with a choice, {} differ: {} groups by score rounding, {} by a changed input; {} rows \
             have a changed query",
            self.contested, self.different, self.rounding, self.upstream, self.changed_queries
        )
    }
}

/// Window sizes that start at every position of a group.
const SIZES: [usize; 10] = [1, 2, 3, 4, 5, 6, 7, 8, 37, 1];

/// Runs every input from `start` through a sequence and compares each row with the reference.
///
/// Checks the selection exactly, the state value by value, and the output against `limit`, the largest
/// allowed root mean square distance of a row from the reference relative to the row.
fn compare_run(
    (fixture, expected, sequence, sizes, limit): (
        &Fixture,
        &Expected,
        &mut Sequence<'_>,
        &[usize],
        f32,
    ),
) {
    let start = sequence.count;
    let total = start + expected.outputs.len();
    let mut records = Vec::new();
    let mut sizes = sizes.iter().cycle();
    while sequence.count < total {
        let rows = (*sizes.next().unwrap()).min(total - sequence.count);
        let inputs: Vec<Vec<f32>> = (0..rows)
            .map(|row| fixture.input(sequence.count + row).clone())
            .collect();
        let outputs = sequence.run(&inputs);
        let attended = sequence.attended(rows);
        for (row, (output, cells)) in outputs.iter().zip(attended).enumerate() {
            records.push(Record {
                position: sequence.count + row,
                output: values(output),
                queries: sequence.index_queries(row),
                cells,
            });
        }

        sequence.count += rows;
    }

    let keys = CompressedKeys {
        ours: &sequence.compressed(total / 4),
        theirs: &expected.state.compressed,
    };
    let accounts = parallel((&records, |record: &Record| {
        Accounts::check((record, expected, &keys))
    }))
    .iter()
    .fold(Accounts::default(), Accounts::add);
    let rows = records.iter().zip(&expected.outputs);
    // A row that selects other cells may differ by as much as those cells weigh, so it is listed apart.
    let (same, other): (Vec<_>, Vec<_>) = rows
        .clone()
        .map(|(record, reference)| {
            let same = record.cells == expected.cells[record.position - start];
            (same, distance((&record.output, reference)))
        })
        .partition(|(same, _)| *same);
    let [distances, reselected] = [same, other].map(|rows| {
        rows.into_iter()
            .map(|(_, distance)| distance)
            .collect::<Vec<f32>>()
    });
    let equal: usize = rows
        .map(|(record, reference)| {
            let pairs = record.output.iter().zip(reference);
            pairs.filter(|(a, b)| a.to_bits() == b.to_bits()).count()
        })
        .sum();
    let (mean, worst) = mean_and_worst(&distances);
    println!(
        "{} layer {} in {:?}, positions {start} to {total}: {accounts}; output rows differ by {mean:.1e} on average \
         and {worst:.1e} at most, rows with other cells by {:.1e} at most, {equal} of {} values equal",
        sequence.card.name,
        fixture.index,
        fixture.format,
        mean_and_worst(&reselected).1,
        records.len() * HIDDEN
    );
    assert!(worst <= limit, "worst row {worst:.1e} is over {limit:.1e}");
    compare_state((fixture, sequence, &expected.state));
}

/// How far an FP32 projection of an input row may be from the exact sum, as a fraction of that sum.
///
/// The bound is one FP32 rounding of the total magnitude for each of the 128 steps of 16 columns and for
/// the 18 additions inside a step. It exceeds one BF16 step only where the terms nearly cancel.
fn projection_slack((weights, input): (&[f32], &[f32])) -> f64 {
    let (mut sum, mut mass) = (0.0f64, 0.0f64);
    for (weight, value) in weights.iter().zip(input) {
        let product = f64::from(*weight) * f64::from(*value);
        sum += product;
        mass += product.abs();
    }

    146.0 * FP32_ROUNDOFF * mass / sum.abs()
}

/// What one array of the state holds.
#[derive(Clone, Copy)]
struct StateArray {
    /// Its name.
    name: &'static str,
    /// Dimensions per head.
    dim: usize,
    /// Dimensions the rotary embedding changed.
    rotated: usize,
    /// The index of its projection in `Fixture::raw`, unless a value comes from several rows.
    projection: Option<(usize, usize)>,
}

/// Compares every cell, every compressed key and the incomplete group with the reference.
fn compare_state((fixture, sequence, expected): (&Fixture, &Sequence<'_>, &QsaState)) {
    let [keys, values, compressed] = sequence.cells(sequence.count);
    let group_start = sequence.count / 4 * 4;
    let pending: Vec<u16> = (group_start..sequence.count)
        .flat_map(|position| sequence.raw_key(position))
        .collect();
    let array = |name, dim, rotated, projection| StateArray {
        name,
        dim,
        rotated,
        projection,
    };
    compare_array((
        fixture,
        array("keys", 256, 64, Some((1, 2))),
        &keys,
        &expected.keys,
    ));
    compare_array((
        fixture,
        array("values", 256, 0, Some((2, 2))),
        &values,
        &expected.values,
    ));
    compare_array((
        fixture,
        array("compressed keys", 128, 64, None),
        &compressed,
        &expected.compressed,
    ));
    compare_array((
        fixture,
        array("incomplete group", 128, 0, None),
        &pending,
        &expected.pending,
    ));
}

/// Compares one array of the state. A value is one step away if the exact sum before it was next to a
/// midpoint, and further only where something nearly cancelled, which must be shown.
fn compare_array((fixture, array, ours, theirs): (&Fixture, StateArray, &[u16], &[f32])) {
    let StateArray {
        name,
        dim,
        rotated,
        projection,
    } = array;
    assert_eq!(ours.len(), theirs.len(), "{name}");
    let mut changed = 0;
    let mut single = 0;
    for (head, (ours, theirs)) in ours
        .chunks_exact(dim)
        .zip(theirs.chunks_exact(dim))
        .enumerate()
    {
        let largest = theirs
            .iter()
            .fold(0.0f32, |most, value| most.max(value.abs()));
        for at in 0..dim {
            let step = ulps((ours[at], f32_to_bf16_bits(theirs[at])));
            changed += usize::from(step > 0);
            single += usize::from(step == 1);
            if step <= 1 {
                continue;
            }

            let allowed = match projection {
                // One step of one of the 4 averaged keys, which can be larger than their mean and is then
                // shared by the rotation's two outputs.
                None => largest / 64.0,
                // One step of either input of the rotation, and its own roundings.
                Some(_) if at < rotated => {
                    theirs[at].hypot(theirs[(at + rotated / 2) % rotated]) / 64.0
                }
                Some((tensor, heads)) => {
                    let row = head % heads * dim + at;
                    let weights = fixture.weights((tensor, row));
                    let input = fixture.input(head / heads);
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "a bound needs no precision"
                    )]
                    let slack = projection_slack((&weights, input)) as f32;
                    // The slack, then one BF16 rounding before the norm and one after.
                    theirs[at].abs() * (slack + 1.0 / 64.0)
                }
            };
            let error = (bf16_bits_to_f32(ours[at]) - theirs[at]).abs();
            assert!(
                error <= allowed,
                "{name}: head {head} dim {at} is {step} ulps and {error:.1e} away, {allowed:.1e} allowed"
            );
        }
    }

    println!(
        "  {name}: {changed} of {} values differ, {single} of them by one ulp",
        ours.len()
    );
    // Up to 0.023% of the values that come from one row were seen to differ. A compressed key comes from 4
    // rows, and the rotation hands a change to a second value.
    let per_thousand = if projection.is_some() { 1 } else { 4 };
    assert!(
        changed * 1000 <= ours.len() * per_thousand,
        "{name}: too many values next to a midpoint"
    );
}

/// Compares the gated attention output of one row of the last window with exact sums over the kernel's
/// own inputs. Returns the largest error as a fraction of what the arithmetic allows.
///
/// The kernel rounds each score to BF16 as the reference does, and each weight to BF16 relative to its
/// lane's largest one, which is off by at most 2^-8 of itself. Everything else is FP32.
fn attention_error((sequence, row, cells): (&Sequence<'_>, usize, &[Vec<u16>; 3])) -> f64 {
    let workspace = &sequence.workspace;
    let exact = |bits: u16| f64::from(bf16_bits_to_f32(bits));
    let queries = read::<u16>((&workspace.queries, row * 4096, 4096));
    let projected = read::<u16>((&workspace.projected, row * INPUT_ROWS, 8192));
    let gated = read::<u16>((&workspace.gated, row * 4096, 4096));
    let [keys, values, _] = cells;
    let cells: Vec<usize> = sequence.attended(row + 1)[row].iter().copied().collect();
    let heads: Vec<usize> = (0..16).collect();
    let one_head = |head: &usize| {
        let mut worst = 0.0f64;
        let query = &queries[head * 256..][..256];
        let at = |cell: usize| (cell * 2 + head / 8) * 256;
        let mut scores = Vec::new();
        let mut doubts = Vec::new();
        for cell in &cells {
            let (mut sum, mut mass) = (0.0f64, 0.0f64);
            for (q, k) in query.iter().zip(&keys[at(*cell)..][..256]) {
                let product = exact(*q) * exact(*k);
                sum += product;
                mass += product.abs();
            }

            // How far the rounded score can be from this one, if FP32 falls on the other side of a midpoint.
            let slack = 34.0 * FP32_ROUNDOFF * mass;
            #[expect(clippy::cast_possible_truncation, reason = "rounding is the intent")]
            let rounded = |value: f64| f64::from(bf16_round(value as f32));
            scores.push(rounded(sum) / 16.0);
            doubts.push((rounded(sum + slack) - rounded(sum - slack)) / 16.0);
        }

        let largest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let powers: Vec<f64> = scores.iter().map(|score| (score - largest).exp()).collect();
        let total: f64 = powers.iter().sum();
        let doubt: f64 = powers
            .iter()
            .zip(&doubts)
            .map(|(power, doubt)| power / total * doubt.exp_m1())
            .sum();
        for dim in 0..256 {
            let (mut sum, mut mass, mut moved) = (0.0, 0.0, 0.0);
            for ((cell, power), doubt) in cells.iter().zip(&powers).zip(&doubts) {
                let term = power / total * exact(values[at(*cell) + dim]);
                sum += term;
                mass += term.abs();
                moved += term.abs() * doubt.exp_m1();
            }

            let gate = exact(projected[head * 512 + 256 + dim]);
            let open = 1.0 / (1.0 + (-gate).exp());
            let half_ulp = 1.0 / 256.0;
            let attention = mass * (half_ulp + 1e-5) + moved + sum.abs() * doubt;
            // Roundings of the attention output, the sigmoid and the product.
            let allowed = open * (attention + sum.abs() * 3.1 * half_ulp) + 1e-30;
            let error = (exact(gated[head * 256 + dim]) - sum * open).abs();
            worst = worst.max(error / allowed);
        }

        worst
    };
    parallel((&heads, one_head)).into_iter().fold(0.0, f64::max)
}

#[test]
#[ignore = "needs both cards and the checkpoint"]
fn attention_matches_exact_sums_over_its_own_inputs() {
    const TOKENS: usize = 2600;
    for index in [3, 39] {
        let fixture = Fixture::load((index, TOKENS));
        for card in cards() {
            let layer = fixture.upload(&card);
            let limits = Limits {
                rows: 300,
                context: TOKENS,
            };
            let mut sequence = Sequence::new((&card, &layer, limits));
            let mut worst = 0.0f64;
            // Windows of 1 to 8 rows at every position of a group, and long ones.
            for rows in [
                1, 2, 3, 4, 5, 6, 7, 8, 300, 8, 300, 300, 300, 300, 300, 300, 7, 300, 8,
            ] {
                sequence.run(&fixture.inputs[sequence.count..sequence.count + rows]);
                let cells = sequence.cells(sequence.count + rows);
                for row in [0, rows / 2, rows - 1] {
                    worst = worst.max(attention_error((&sequence, row, &cells)));
                }

                sequence.count += rows;
            }

            println!(
                "{} layer {index}: worst error {worst:.3} of what is allowed",
                card.name
            );
            assert!(worst <= 1.0);
        }
    }
}

/// The largest distance allowed between an output row and the reference's, relative to the row.
///
/// The reference's own BF16 rounding moves a row by up to 1.6e-2 from the same block in FP32, on these
/// inputs (layers 3, 19 and 39, 700 tokens). A kernel that rounds in other places should stay within
/// that.
const ROW_LIMIT: f32 = 1.6e-2;

/// Tokens of the run that goes through every window size.
const WINDOWS_TOKENS: usize = 420;
/// Tokens of the run that has far more groups than a row may select.
const LONG_TOKENS: usize = 5000;

/// The layers of that run: three in BF16, and one of them in int8 too.
fn windows_fixtures() -> Vec<Fixture> {
    [
        (3, WeightFormat::Bf16),
        (19, WeightFormat::Bf16),
        (39, WeightFormat::Bf16),
        (39, WeightFormat::Int8Rows),
    ]
    .map(|(index, format)| Fixture::load_as((index, WINDOWS_TOKENS, format)))
    .into()
}

/// The reference over [`LONG_TOKENS`] tokens of two layers.
fn long_runs() -> Vec<(Fixture, Expected)> {
    parallel((&[3usize, 39][..], |index: &usize| {
        let fixture = Fixture::load((*index, LONG_TOKENS));
        let expected = fixture.run((QsaState::default(), LONG_TOKENS));
        (fixture, expected)
    }))
}

#[test]
#[ignore = "needs the checkpoint; run it alone and without a card before the others, about 3 minutes"]
fn reference_runs_are_prepared() {
    for fixture in windows_fixtures() {
        fixture.run((QsaState::default(), WINDOWS_TOKENS));
    }

    assert_eq!(long_runs().len(), 2);
    assert_eq!(stretched_runs().len(), STRETCHED.len());
}

#[test]
#[ignore = "needs both cards and the checkpoint"]
fn windows_of_every_size_match_the_reference() {
    for fixture in windows_fixtures() {
        let expected = fixture.run((QsaState::default(), WINDOWS_TOKENS));
        for card in cards() {
            let layer = fixture.upload(&card);
            let limits = Limits {
                rows: 64,
                context: 512,
            };
            let mut sequence = Sequence::new((&card, &layer, limits));
            compare_run((&fixture, &expected, &mut sequence, &SIZES, ROW_LIMIT));
        }
    }
}

#[test]
#[ignore = "needs both cards and the checkpoint"]
fn selection_matches_the_reference_over_5000_tokens() {
    let runs = long_runs();
    for card in cards() {
        for (fixture, expected) in &runs {
            let layer = fixture.upload(&card);
            let limits = Limits {
                rows: 1024,
                context: LONG_TOKENS,
            };
            let mut sequence = Sequence::new((&card, &layer, limits));
            let sizes = [1, 2, 3, 4, 5, 6, 7, 8, 65, 300, 8, 8, 8, 1024];
            compare_run((fixture, expected, &mut sequence, &sizes, ROW_LIMIT));
        }
    }
}

/// A state of `count` tokens made from a real one by repeating its cells and compressed keys. Half of the
/// repeats are scaled by a random factor near 1, the others are exact copies, whose groups tie.
fn stretched((real, count): (&QsaState, usize)) -> QsaState {
    let mut rng = Rng::new(11);
    let groups = real.count / 4;
    let mut state = QsaState {
        count,
        ..QsaState::default()
    };
    for group in 0..count.div_ceil(4) {
        let from = group % groups;
        let factor = if group >= groups && rng.uniform() < 0.5 {
            1.0 + 0.2 * (rng.uniform() - 0.5)
        } else {
            1.0
        };
        let scaled = |values: &[f32]| -> Vec<f32> {
            values
                .iter()
                .map(|value| bf16_round(value * factor))
                .collect()
        };
        let cells = from * 4 * CELL..(from * 4 + 4) * CELL;
        state.keys.extend(scaled(&real.keys[cells.clone()]));
        state.values.extend(scaled(&real.values[cells]));
        if group < count / 4 {
            let key = from * INDEX_DIM..(from + 1) * INDEX_DIM;
            state.compressed.extend(scaled(&real.compressed[key]));
        }
    }

    state.keys.truncate(count * CELL);
    state.values.truncate(count * CELL);
    state
}

/// Positions at which the long contexts start. The kernels are tested from a whole group, because the
/// incomplete one needs raw keys that a stretched state does not have.
const STRETCHED: [usize; 2] = [65_532, 262_140];
/// Rows run at each of them.
const STRETCHED_ROWS: usize = 24;

/// A layer, and the reference over [`STRETCHED_ROWS`] rows from each stretched state.
fn stretched_runs() -> Vec<(Fixture, QsaState, Expected)> {
    const REAL: usize = 2400;
    STRETCHED
        .iter()
        .map(|count| {
            let fixture = Fixture::load((3, REAL));
            let real = fixture.run((QsaState::default(), REAL)).state;
            let start = stretched((&real, *count));
            let expected = fixture.run((start.clone(), STRETCHED_ROWS));
            (fixture, start, expected)
        })
        .collect()
}

#[test]
#[ignore = "needs both cards and the checkpoint"]
fn selection_matches_the_reference_at_long_contexts() {
    for (fixture, start, expected) in stretched_runs() {
        for card in cards() {
            let layer = fixture.upload(&card);
            let limits = Limits {
                rows: 8,
                context: start.count + 64,
            };
            let mut sequence = Sequence::new((&card, &layer, limits));
            sequence.restore(&start);
            let sizes = [3, 8, 1, 6, 6];
            compare_run((&fixture, &expected, &mut sequence, &sizes, ROW_LIMIT));
        }
    }
}

/// Asserts that two sequences hold bitwise the same committed state.
fn assert_same_state((left, right): (&Sequence<'_>, &Sequence<'_>)) {
    let count = left.count;
    assert_eq!(count, right.count);
    for (name, (a, b)) in ["keys", "values", "compressed keys"]
        .iter()
        .zip(left.cells(count).iter().zip(&right.cells(count)))
    {
        assert!(a == b, "{name} differ at count {count}");
    }

    for position in count / 4 * 4..count {
        assert_eq!(left.raw_key(position), right.raw_key(position));
    }
}

#[test]
#[ignore = "needs both cards and the checkpoint"]
fn commit_of_any_count_equals_single_steps() {
    const TOKENS: usize = 2600;
    let fixture = Fixture::load((3, TOKENS));
    for card in cards() {
        let layer = fixture.upload(&card);
        for start in [0usize, 1800] {
            let limits = Limits {
                rows: 900,
                context: TOKENS,
            };
            let mut windows = Sequence::new((&card, &layer, limits));
            let mut steps = Sequence::new((&card, &layer, limits));
            for sequence in [&mut windows, &mut steps] {
                while sequence.count < start {
                    sequence.run(&fixture.inputs[sequence.count..sequence.count + 900]);
                    sequence.count += 900;
                }
            }

            // Every window size with every accepted count takes 72 rounds, so this passes through them a few
            // times, each from another position of a group.
            let mut round = 0usize;
            while windows.count + 8 < TOKENS.min(start + 420) {
                let rows = round / 9 % 8 + 1;
                let accepted = round % 9 % (rows + 1);
                let count = windows.count;
                // Rejected rows hold other tokens, as wrong drafts do.
                let draft: Vec<Vec<f32>> = (0..rows)
                    .map(|row| {
                        let wrong = usize::from(row >= accepted) * 1000;
                        fixture.inputs[(count + row + wrong) % TOKENS].clone()
                    })
                    .collect();
                let outputs = windows.run(&draft);
                windows.count += accepted;
                for output in &outputs[..accepted] {
                    let single = steps.run(&fixture.inputs[steps.count..=steps.count]);
                    assert!(single[0] == *output, "round {round} at {}", steps.count);
                    steps.count += 1;
                }

                assert_same_state((&windows, &steps));
                round += 1;
            }

            println!(
                "{}: {round} rounds from {start} to {}",
                card.name, windows.count
            );
        }
    }
}

#[test]
#[ignore = "needs both cards and the checkpoint"]
fn truncated_sequences_repeat_the_same_outputs() {
    const TOKENS: usize = 3000;
    let fixture = Fixture::load((3, TOKENS));
    for card in cards() {
        let layer = fixture.upload(&card);
        let limits = Limits {
            rows: 8,
            context: TOKENS,
        };
        let mut sequence = Sequence::new((&card, &layer, limits));
        let mut outputs = Vec::new();
        while sequence.count < TOKENS {
            outputs.extend(sequence.run(&fixture.inputs[sequence.count..sequence.count + 8]));
            sequence.count += 8;
        }

        // Partial groups within reach of the ring, the furthest one it allows, and a whole group far back.
        for count in [2999, 2342, 953, 400] {
            assert!(State::can_truncate((count, TOKENS)), "{count}");
            sequence.count = count;
            let again = sequence.run(&fixture.inputs[count..(count + 8).min(TOKENS)]);
            for (row, output) in again.iter().enumerate() {
                assert!(
                    *output == outputs[count + row],
                    "{}: {count} + {row}",
                    card.name
                );
            }
        }

        assert!(!State::can_truncate((950, TOKENS)));
    }
}

#[test]
#[ignore = "needs both cards and the checkpoint"]
fn a_captured_graph_repeats_the_direct_launches() {
    const TOKENS: usize = 2600;
    const START: usize = 1800;
    let fixture = Fixture::load((3, TOKENS));
    for card in cards() {
        let layer = fixture.upload(&card);
        let limits = Limits {
            rows: 900,
            context: TOKENS,
        };
        let mut direct = Sequence::new((&card, &layer, limits));
        let mut captured = Sequence::new((&card, &layer, limits));
        for sequence in [&mut direct, &mut captured] {
            while sequence.count < START {
                sequence.run(&fixture.inputs[sequence.count..sequence.count + 900]);
                sequence.count += 900;
            }
        }

        // One graph for every position: only the bound has to cover the longest one.
        let window = Window {
            bound: TOKENS,
            ..captured.window(8)
        };
        let stream = &card.stream;
        let capture = stream.begin_capture().unwrap();
        card.kernels.rotations((stream, &window)).unwrap();
        card.kernels.forward((stream, &window)).unwrap();
        let graph = capture.end().unwrap().instantiate().unwrap();
        // Steps of 5 rows start windows at every position of a group, across the first contested row.
        while direct.count + 8 < TOKENS {
            let rows = &fixture.inputs[direct.count..direct.count + 8];
            let expected = direct.run(rows);
            captured.load(rows);
            stream.launch_graph(&graph).unwrap();
            assert!(
                captured.outputs(8) == expected,
                "{} at {}",
                card.name,
                direct.count
            );
            direct.count += 5;
            captured.count += 5;
        }

        assert_same_state((&direct, &captured));
    }
}

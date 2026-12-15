//! Choosing a token from logits, as `head_sample` does on a card (`kernels/head.cu`): the best 64 by logit, the lowest
//! id first among equal ones; at temperature 0 the best; otherwise weights `exp((l - l_best) / T)` in `f64` over the
//! top `k`, cut by top `p`, and the token where the uniform falls.

use gravel_kernels::head::Sampling;

/// Ranks that are kept at most, `MAX_TOP_K` of the cards.
const RANKS: usize = 64;

/// The best `count` logits as `(logit, id)`, best first.
fn best((logits, count): (&[f32], usize)) -> Vec<(f32, u32)> {
    let mut ranked: Vec<(f32, u32)> = Vec::with_capacity(count + 1);
    let better = |left: (f32, u32), right: (f32, u32)| {
        left.0.total_cmp(&right.0).then(right.1.cmp(&left.1)) == std::cmp::Ordering::Greater
    };
    for (id, logit) in logits.iter().enumerate() {
        let entry = (*logit, u32::try_from(id).unwrap_or(u32::MAX));
        if ranked.len() == count && !better(entry, ranked[count - 1]) {
            continue;
        }

        let at = ranked.partition_point(|other| better(*other, entry));
        ranked.insert(at, entry);
        ranked.truncate(count);
    }

    ranked
}

/// The token for these logits, or `None` if they are not finite.
pub(super) fn choose((logits, sampling, uniform): (&[f32], Sampling, f32)) -> Option<u32> {
    if logits.iter().any(|logit| !logit.is_finite()) {
        return None;
    }

    let top_k = (sampling.top_k as usize).clamp(1, RANKS);
    let ranked = best((logits, top_k));
    let (best_logit, best_id) = *ranked.first()?;
    if sampling.temperature == 0.0 {
        return Some(best_id);
    }

    let weights: Vec<f64> = ranked
        .iter()
        .map(|(logit, _)| {
            ((f64::from(*logit) - f64::from(best_logit)) / f64::from(sampling.temperature)).exp()
        })
        .collect();
    let all: f64 = weights.iter().sum();
    let limit = f64::from(sampling.top_p) * all;
    let mut total = 0.0;
    let mut kept = 0;
    while kept < weights.len() && (kept == 0 || total < limit) {
        total += weights[kept];
        kept += 1;
    }

    if !(0.0..1.0).contains(&uniform) {
        return None;
    }

    let target = f64::from(uniform) * total;
    let mut reached = 0.0;
    for (weight, (_, id)) in weights.iter().zip(&ranked).take(kept) {
        reached += weight;
        if target < reached {
            return Some(*id);
        }
    }

    Some(ranked[kept - 1].1)
}

#[cfg(test)]
mod tests {
    use super::{Sampling, choose};

    mod choose {
        use super::*;

        #[test]
        fn takes_the_best_and_the_lowest_id_on_ties_at_temperature_0() {
            let logits = [1.0, 3.0, 2.0, 3.0];
            assert_eq!(choose((&logits, Sampling::GREEDY, 0.5)), Some(1));
            assert_eq!(choose((&[1.0, f32::NAN], Sampling::GREEDY, 0.5)), None);
        }

        #[test]
        fn samples_by_weight_within_top_k_and_top_p() {
            // Weights 1, 1/e, 1/e^2 at temperature 1.
            let logits = [0.0, 2.0, 1.0, 0.0, -5.0];
            let sampling = Sampling {
                temperature: 1.0,
                top_k: 3,
                top_p: 1.0,
            };
            let first = 1.0 / (1.0 + (-1.0f32).exp() + (-2.0f32).exp());
            assert_eq!(choose((&logits, sampling, 0.0)), Some(1));
            assert_eq!(choose((&logits, sampling, first - 0.01)), Some(1));
            assert_eq!(choose((&logits, sampling, first + 0.01)), Some(2));
            // Ties among the third rank: id 0 before id 3.
            assert_eq!(choose((&logits, sampling, 0.999)), Some(0));
            // A small top-p keeps only the first.
            let narrow = Sampling {
                top_p: 0.1,
                ..sampling
            };
            assert_eq!(choose((&logits, narrow, 0.999)), Some(1));
            assert_eq!(choose((&logits, sampling, 1.0)), None);
        }
    }
}

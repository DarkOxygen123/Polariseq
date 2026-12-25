//! Gene-set enrichment: preranked GSEA and over-representation analysis.
//!
//! - [`enrichment_score`]: the weighted Kolmogorov-Smirnov running sum of
//!   Subramanian et al. 2005 (PNAS 102:15545).
//! - [`gsea_prerank`]: the score, its normalized score and its p-value for
//!   many gene sets on one ranking.
//! - [`ora_test`]: the upper tail of the hypergeometric distribution.
//!
//! # The null and the p-values
//!
//! The null of a set of `k` genes is the score of random sets of `k` genes.
//! With `permutations` such sets, the normalized score is the score over the
//! mean of the null scores of its sign, and the p-value is
//! `(as extreme + 1) / (same sign + 1)`. Where the multilevel estimate has the
//! smaller expected error, it replaces that p-value: adaptive multilevel
//! splitting (Korotkevich et al., bioRxiv 060012). Random sets
//! are split at their median score again and again, the upper half is copied
//! and moved by Metropolis gene swaps that stay above the level, and the
//! level probabilities are multiplied. The rule that chooses between the two
//! estimates and the two expected errors are those of fgsea 1.38.0 (MIT).
//!
//! # Ties and reproducibility
//!
//! The score reads positions in the ranking. Genes with equal statistics stay
//! in the order the caller gave them, and another order of them can give
//! another score.
//!
//! Random numbers are seeded by `seed`, the set size and the sign. So the
//! result of a set does not depend on the other sets, their order or the
//! number of threads.

// Formula-style names (n, k, m, w, p, h, t) follow the references; exact
// float comparisons (ties, zeros) are deliberate.
#![allow(
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp
)]

use std::collections::BTreeMap;

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use thiserror::Error;

/// Why an input was refused.
#[derive(Debug, Error, PartialEq, Eq)]
#[error("{0}")]
pub struct EnrichmentError(pub String);

fn refuse<T>(why: impl Into<String>) -> Result<T, EnrichmentError> {
    Err(EnrichmentError(why.into()))
}

/// Options of [`gsea_prerank`].
#[derive(Debug, Clone, Copy)]
pub struct GseaOptions {
    /// The power of `|statistic|` that weighs a gene of a set.
    pub exponent: f64,
    /// Random gene sets per set size.
    pub permutations: usize,
    /// Seed of the random sets.
    pub seed: u64,
    /// The smallest p-value estimated. Below it the p-value is `eps`.
    pub eps: f64,
}

impl Default for GseaOptions {
    fn default() -> Self {
        Self {
            exponent: 1.0,
            permutations: 1000,
            seed: 0,
            eps: 1e-50,
        }
    }
}

/// One value per gene set.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GseaResult {
    /// Enrichment score.
    pub es: Vec<f64>,
    /// Normalized enrichment score; NaN when no null score has the sign.
    pub nes: Vec<f64>,
    /// P-value, never 0; NaN when no null score has the sign.
    pub p_value: Vec<f64>,
    /// Expected error of `log2(p_value)`; NaN where not estimated.
    pub log2err: Vec<f64>,
    /// Position in the ranking of the extreme of the running sum.
    pub peak: Vec<i64>,
}

// ── the enrichment score ──────────────────────────────────────────────────

/// The score of a set in a ranking, and the position of the extreme.
///
/// `weights` holds `|statistic|^exponent` for every gene in ranking order and
/// `set` the positions of the set, increasing, with `0 < set.len() <
/// weights.len()`. The running sum rises by `weight / total weight of the set`
/// at a gene of the set and falls by `1 / (genes outside the set)` at any
/// other. The score is its largest deviation from zero, and 0 when the largest
/// rise and the largest fall are equal. A set whose weights are all zero is
/// weighed evenly. The arithmetic is that of `fgsea::calcGseaStat`.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn enrichment_score(weights: &[f64], set: &[u32]) -> (f64, u32) {
    let m = set.len();
    let outside = (weights.len() - m) as f64;
    let total: f64 = set.iter().map(|&i| weights[i as usize]).sum();
    let even = total == 0.0;
    let mut sum = 0.0;
    let (mut max, mut at_max) = (f64::NEG_INFINITY, 0);
    let (mut min, mut at_min) = (f64::INFINITY, 0);
    for (j, &pos) in set.iter().enumerate() {
        let missed = (pos as usize - j) as f64 / outside;
        let (top, bottom) = if even {
            let top = (j + 1) as f64 / m as f64 - missed;
            (top, top - 1.0 / m as f64)
        } else {
            let w = weights[pos as usize];
            sum += w;
            let top = sum / total - missed;
            (top, top - w / total)
        };
        if top > max {
            (max, at_max) = (top, pos);
        }
        if bottom < min {
            (min, at_min) = (bottom, pos);
        }
    }
    if max == -min {
        (0.0, at_max)
    } else if max > -min {
        (max, at_max)
    } else {
        (min, at_min)
    }
}

// ── random gene sets ──────────────────────────────────────────────────────

/// Draws sets of `k` of `n` genes, each set equally likely.
struct Sampler {
    taken: Vec<bool>,
}

impl Sampler {
    fn new(n: usize) -> Self {
        Self {
            taken: vec![false; n],
        }
    }

    /// Fills `set` with `k` positions, increasing.
    #[allow(clippy::cast_possible_truncation)]
    fn draw(&mut self, rng: &mut ChaCha8Rng, k: usize, set: &mut Vec<u32>) {
        let n = self.taken.len();
        set.clear();
        // Above half of the genes, draw those left out.
        let drawn = k.min(n - k);
        while set.len() < drawn {
            let g = rng.random_range(0..n as u32);
            if !self.taken[g as usize] {
                self.taken[g as usize] = true;
                set.push(g);
            }
        }
        if drawn == k {
            set.sort_unstable();
            for &g in set.iter() {
                self.taken[g as usize] = false;
            }
        } else {
            set.clear();
            for (g, taken) in self.taken.iter_mut().enumerate() {
                if !std::mem::take(taken) {
                    set.push(g as u32);
                }
            }
        }
    }
}

/// The generator of one set size and use: 0 the permutations, 1 and 2 the
/// multilevel chains of positive and negative scores.
fn generator(seed: u64, size: usize, purpose: u64) -> ChaCha8Rng {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    rng.set_stream((size as u64) * 4 + purpose);
    rng
}

// ── the simple estimate ───────────────────────────────────────────────────

/// The scores of the random sets of one size.
struct Null {
    /// Increasing.
    scores: Vec<f64>,
    mean_up: f64,
    mean_down: f64,
}

impl Null {
    fn new(weights: &[f64], k: usize, permutations: usize, seed: u64) -> Self {
        let mut rng = generator(seed, k, 0);
        let mut sampler = Sampler::new(weights.len());
        let mut set = Vec::with_capacity(k);
        let mut scores: Vec<f64> = (0..permutations)
            .map(|_| {
                sampler.draw(&mut rng, k, &mut set);
                enrichment_score(weights, &set).0
            })
            .collect();
        scores.sort_by(f64::total_cmp);
        let mean = |side: &[f64]| side.iter().map(|x| x.abs()).sum::<f64>() / side.len() as f64;
        let mean_up = mean(&scores[scores.partition_point(|&x| x < 0.0)..]);
        let mean_down = mean(&scores[..scores.partition_point(|&x| x <= 0.0)]);
        Self {
            scores,
            mean_up,
            mean_down,
        }
    }

    /// Of the null scores with the sign of `es`: how many there are, how many
    /// are at least as extreme, and their mean size.
    fn side(&self, es: f64) -> (usize, usize, f64) {
        let s = &self.scores;
        if es >= 0.0 {
            let same = s.len() - s.partition_point(|&x| x < 0.0);
            let extreme = s.len() - s.partition_point(|&x| x < es * (1.0 - TIE));
            (same, extreme.min(same), self.mean_up)
        } else {
            let same = s.partition_point(|&x| x <= 0.0);
            let extreme = s.partition_point(|&x| x <= es * (1.0 - TIE));
            (same, extreme.min(same), self.mean_down)
        }
    }
}

/// Scores that differ by less than this, relatively, are equal: two sets can
/// reach one score by different sums.
const TIE: f64 = 1e-12;

/// `ψ'(a) − ψ'(b)` for integers `0 < a <= b`: `Σ_{a <= j < b} 1/j²`.
#[allow(clippy::cast_precision_loss)]
fn trigamma_difference(a: usize, b: usize) -> f64 {
    (a..b).rev().map(|j| 1.0 / (j as f64 * j as f64)).sum()
}

/// `ψ(c + 1) − ψ(z + 1)` for integers `c <= z`: `−Σ_{c < j <= z} 1/j`.
#[allow(clippy::cast_precision_loss)]
fn digamma_difference(c: usize, z: usize) -> f64 {
    -(c + 1..=z).rev().map(|j| 1.0 / j as f64).sum::<f64>()
}

// ── the multilevel estimate ───────────────────────────────────────────────

/// Random sets per level. Odd, so the median is one of them.
const SAMPLES: usize = 101;
/// The rank of the median among `SAMPLES`, from 0.
const MEDIAN: usize = SAMPLES / 2;
/// Accepted swaps per level are `SAMPLES × max(size, this)`.
const MIN_SWAPS: usize = 10;
/// Proposed swaps per level stop at this multiple of the accepted target.
const PROPOSALS_PER_SWAP: usize = 100;
/// Levels that may pass without one set above the median before giving up.
const STALLS: usize = 20;

/// Expected error of the multilevel `log2(p)`.
fn multilevel_error(p: f64) -> f64 {
    let levels = (1.0 - p.log2()).floor();
    (levels * trigamma_difference(MEDIAN + 1, SAMPLES + 1)).sqrt() / std::f64::consts::LN_2
}

/// What a chain found for one score.
#[derive(Clone, Copy)]
struct Tail {
    /// `ln P(score of a random set >= the score)`.
    ln_p: f64,
    /// Whether the chain reached the score.
    reached: bool,
}

/// Random sets and their scores.
struct Population {
    sets: Vec<Vec<u32>>,
    scores: Vec<f64>,
}

impl Population {
    /// Moves every set by swaps of one gene for one gene outside it, keeping
    /// a swap when the score stays above `level`.
    #[allow(clippy::cast_possible_truncation)]
    fn mix(&mut self, rng: &mut ChaCha8Rng, weights: &[f64], level: f64, moved: &mut Vec<u32>) {
        let k = self.sets[0].len();
        let outside = (weights.len() - k) as u32;
        let wanted = SAMPLES * k.max(MIN_SWAPS);
        let (mut accepted, mut proposed) = (0, 0);
        while accepted < wanted && proposed < wanted * PROPOSALS_PER_SWAP {
            for (set, score) in self.sets.iter_mut().zip(&mut self.scores) {
                proposed += 1;
                let out = rng.random_range(0..k as u32) as usize;
                // The `r`-th gene outside the set, and where it goes in it.
                let r = rng.random_range(0..outside);
                let (mut lo, mut hi) = (0, k);
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if set[mid] - mid as u32 <= r {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                let new = r + lo as u32;
                moved.clear();
                if out < lo {
                    moved.extend_from_slice(&set[..out]);
                    moved.extend_from_slice(&set[out + 1..lo]);
                    moved.push(new);
                    moved.extend_from_slice(&set[lo..]);
                } else {
                    moved.extend_from_slice(&set[..lo]);
                    moved.push(new);
                    moved.extend_from_slice(&set[lo..out]);
                    moved.extend_from_slice(&set[out + 1..]);
                }
                let es = enrichment_score(weights, moved).0;
                if es > level {
                    std::mem::swap(set, moved);
                    *score = es;
                    accepted += 1;
                }
            }
        }
    }
}

/// The tail probability of every score of `targets` (positive, increasing)
/// among sets of `k` genes. A target's result depends on the levels up to it
/// only, so not on the other targets.
///
/// Splitting stops when the probability falls below `ln_floor`; the targets
/// not yet reached get the probability of the last level.
fn multilevel(
    weights: &[f64],
    k: usize,
    targets: &[f64],
    mut rng: ChaCha8Rng,
    ln_floor: f64,
) -> Vec<Tail> {
    let mut sampler = Sampler::new(weights.len());
    let mut pop = Population {
        sets: (0..SAMPLES).map(|_| Vec::with_capacity(k)).collect(),
        scores: vec![0.0; SAMPLES],
    };
    for (set, score) in pop.sets.iter_mut().zip(&mut pop.scores) {
        sampler.draw(&mut rng, k, set);
        *score = enrichment_score(weights, set).0;
    }
    let mut found = Vec::with_capacity(targets.len());
    let mut moved = Vec::with_capacity(k);
    let mut ln_level = 0.0;
    let mut stalls = 0;
    loop {
        let mut order: Vec<usize> = (0..SAMPLES).collect();
        order.sort_by(|&a, &b| pop.scores[a].total_cmp(&pop.scores[b]));
        let median = pop.scores[order[MEDIAN]];
        while let Some(&target) = targets.get(found.len()) {
            let low = target * (1.0 - TIE);
            if median < low {
                break;
            }
            let at_least = pop.scores.iter().filter(|&&x| x >= low).count();
            found.push(Tail {
                ln_p: ln_level + digamma_difference(at_least, SAMPLES),
                reached: true,
            });
        }
        if found.len() == targets.len() {
            return found;
        }
        // Strictly above the median, ties aside.
        let level = median + median.abs() * TIE;
        let kept: Vec<usize> = order
            .iter()
            .copied()
            .filter(|&i| pop.scores[i] > level)
            .collect();
        if ln_level < ln_floor || (kept.is_empty() && stalls == STALLS) {
            let rest = Tail {
                ln_p: ln_level,
                reached: false,
            };
            found.resize(targets.len(), rest);
            return found;
        }
        if kept.is_empty() {
            // The upper half is tied at the median: move at or above it.
            stalls += 1;
            pop.mix(&mut rng, weights, median - median.abs() * TIE, &mut moved);
            continue;
        }
        stalls = 0;
        ln_level += digamma_difference(kept.len(), SAMPLES);
        let sets = (0..SAMPLES)
            .map(|i| pop.sets[kept[i % kept.len()]].clone())
            .collect();
        let scores = (0..SAMPLES)
            .map(|i| pop.scores[kept[i % kept.len()]])
            .collect();
        pop = Population { sets, scores };
        pop.mix(&mut rng, weights, level, &mut moved);
    }
}

// ── preranked GSEA ────────────────────────────────────────────────────────

/// The sets as increasing positions, checked.
fn check_sets(n: usize, offsets: &[i64], genes: &[u32]) -> Result<Vec<Vec<u32>>, EnrichmentError> {
    if offsets.first() != Some(&0) || offsets.last().copied() != i64::try_from(genes.len()).ok() {
        return refuse("set_offsets must start at 0 and end at the number of set genes");
    }
    offsets
        .windows(2)
        .enumerate()
        .map(|(i, w)| {
            let (Ok(a), Ok(b)) = (usize::try_from(w[0]), usize::try_from(w[1])) else {
                return refuse("set_offsets must not be negative");
            };
            if b < a || b > genes.len() {
                return refuse("set_offsets must not decrease or pass the number of set genes");
            }
            let mut set = genes[a..b].to_vec();
            set.sort_unstable();
            if set.is_empty() || set.len() >= n {
                return refuse(format!(
                    "set {i} has {} genes; a set has at least 1 and fewer than the {n} ranked",
                    set.len()
                ));
            }
            if set[set.len() - 1] as usize >= n {
                return refuse(format!(
                    "set {i} has a position outside the {n} ranked genes"
                ));
            }
            if set.windows(2).any(|p| p[0] == p[1]) {
                return refuse(format!("set {i} holds a gene twice"));
            }
            Ok(set)
        })
        .collect()
}

/// The weight of every gene.
fn weigh(stats: &[f64], exponent: f64) -> Result<Vec<f64>, EnrichmentError> {
    if stats.len() < 2 || u32::try_from(stats.len()).is_err() {
        return refuse("there must be at least 2 ranked genes and fewer than 2^32");
    }
    if stats.iter().any(|x| !x.is_finite()) {
        return refuse("every statistic must be finite");
    }
    if stats.windows(2).any(|p| p[0] < p[1]) {
        return refuse("the statistics must be in descending order");
    }
    if !(exponent >= 0.0 && exponent.is_finite()) {
        return refuse("exponent must be 0 or more and finite");
    }
    let weights: Vec<f64> = stats
        .iter()
        .map(|x| {
            if exponent == 1.0 {
                x.abs()
            } else {
                x.abs().powf(exponent)
            }
        })
        .collect();
    if !weights.iter().sum::<f64>().is_finite() {
        return refuse("the statistics raised to the exponent overflow");
    }
    Ok(weights)
}

/// Preranked GSEA of the sets `genes[offsets[i]..offsets[i + 1]]`, positions
/// in the ranking `stats` (descending).
///
/// # Errors
/// [`EnrichmentError`] for a ranking that is not finite and descending, a set
/// that is empty, holds every gene, holds a gene twice or one outside the
/// ranking, or an option out of its range.
#[allow(clippy::cast_precision_loss)]
pub fn gsea_prerank(
    stats: &[f64],
    offsets: &[i64],
    genes: &[u32],
    opts: &GseaOptions,
) -> Result<GseaResult, EnrichmentError> {
    let weights = weigh(stats, opts.exponent)?;
    let sets = check_sets(stats.len(), offsets, genes)?;
    if opts.permutations == 0 {
        return refuse("permutations must be at least 1");
    }
    if !(0.0..=1.0).contains(&opts.eps) {
        return refuse("eps must be between 0 and 1");
    }
    let m = sets.len();
    let observed: Vec<(f64, u32)> = sets
        .par_iter()
        .map(|s| enrichment_score(&weights, s))
        .collect();

    let mut nulls: BTreeMap<usize, Option<Null>> = sets.iter().map(|s| (s.len(), None)).collect();
    nulls.par_iter_mut().for_each(|(&k, null)| {
        *null = Some(Null::new(&weights, k, opts.permutations, opts.seed));
    });

    let mut out = GseaResult {
        es: observed.iter().map(|o| o.0).collect(),
        nes: vec![f64::NAN; m],
        p_value: vec![f64::NAN; m],
        log2err: vec![f64::NAN; m],
        peak: observed.iter().map(|o| i64::from(o.1)).collect(),
    };
    // Sets for the multilevel estimate, by size and sign: (set, |score|).
    let mut deep: BTreeMap<(usize, bool), Vec<(usize, f64)>> = BTreeMap::new();
    // The share of the random sets with the sign of each set's score.
    let mut shares = vec![0.0; m];
    let trials = opts.permutations as f64 + 1.0;
    for (i, &(es, _)) in observed.iter().enumerate() {
        let k = sets[i].len();
        let Some(Some(null)) = nulls.get(&k) else {
            unreachable!("every size has a null");
        };
        let (same, extreme, mean) = null.side(es);
        if same == 0 {
            continue;
        }
        if mean > 0.0 {
            out.nes[i] = es / mean;
        }
        out.p_value[i] = (extreme + 1) as f64 / (same + 1) as f64;
        out.log2err[i] = trigamma_difference(extreme + 1, same + 1).sqrt() / std::f64::consts::LN_2;
        shares[i] = (same + 1) as f64 / trials;
        if es != 0.0 && multilevel_error((extreme + 1) as f64 / trials) < out.log2err[i] {
            deep.entry((k, es < 0.0)).or_default().push((i, es.abs()));
        }
    }

    // A negative score is the positive score of the reversed ranking.
    let reversed: Vec<f64> = if deep.keys().any(|&(_, down)| down) {
        weights.iter().rev().copied().collect()
    } else {
        Vec::new()
    };
    let eps = opts.eps.max(f64::MIN_POSITIVE);
    let tails: Vec<Vec<(usize, Tail)>> = deep
        .into_iter()
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|((k, down), mut members)| {
            members.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
            let targets: Vec<f64> = members.iter().map(|x| x.1).collect();
            // The share of a sign belongs to the size, so every member has it.
            let floor = eps.ln() + shares[members[0].0].ln();
            let rng = generator(opts.seed, k, if down { 2 } else { 1 });
            let w = if down { &reversed } else { &weights };
            let found = multilevel(w, k, &targets, rng, floor);
            members.iter().map(|x| x.0).zip(found).collect()
        })
        .collect();
    for (i, tail) in tails.into_iter().flatten() {
        let p = (tail.ln_p - shares[i].ln()).exp().min(1.0);
        out.p_value[i] = p;
        out.log2err[i] = if tail.reached {
            multilevel_error(p.max(eps))
        } else {
            f64::NAN
        };
    }
    for (p, err) in out.p_value.iter_mut().zip(&mut out.log2err) {
        if *p < eps {
            (*p, *err) = (eps, f64::NAN);
        }
    }
    Ok(out)
}

// ── over-representation ───────────────────────────────────────────────────

/// `a + b` and what that sum lost (Knuth's two-sum).
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let back = sum - a;
    (sum, (a - (sum - back)) + (b - back))
}

/// `ln i!` for `i` up to `n`, each as a sum of two floats: the logarithms
/// added with their rounding errors kept, so a difference of two entries is
/// accurate to their size and not to the size of `ln n!`.
struct LnFactorials(Vec<(f64, f64)>);

impl LnFactorials {
    #[allow(clippy::cast_precision_loss)]
    fn new(n: usize) -> Self {
        let mut table = Vec::with_capacity(n + 1);
        let (mut hi, mut lo) = (0.0_f64, 0.0_f64);
        table.push((hi, lo));
        for i in 1..=n {
            let x = (i as f64).ln();
            let (sum, lost) = two_sum(hi, x);
            lo += lost;
            hi = sum;
            table.push((hi, lo));
        }
        Self(table)
    }

    /// `ln C(n, k)` as a sum of two floats. The entries can be far larger than
    /// the result, so the subtractions keep their rounding errors too.
    fn ln_choose(&self, n: usize, k: usize) -> (f64, f64) {
        let (a, b, c) = (self.0[n], self.0[k], self.0[n - k]);
        let (s, e) = two_sum(a.0, -b.0);
        let (t, f) = two_sum(s, -c.0);
        (t, e + f + ((a.1 - b.1) - c.1))
    }
}

/// `P(X >= overlap)` for `X` the genes of a set of `size` among `selected`
/// drawn from `background`.
#[allow(clippy::cast_precision_loss)]
fn upper_tail(
    table: &LnFactorials,
    overlap: usize,
    size: usize,
    selected: usize,
    background: usize,
) -> f64 {
    let lowest = (size + selected).saturating_sub(background);
    let highest = size.min(selected);
    if overlap <= lowest {
        return 1.0;
    }
    let mode = ((selected as f64 + 1.0) * (size as f64 + 1.0) / (background as f64 + 2.0)) as usize;
    // Sum the side of the mode that `overlap` is on: its terms fall from the
    // first one, so the sum needs no cancellation.
    let above = overlap > mode;
    let first = if above { overlap } else { overlap - 1 };
    let x = table.ln_choose(size, first);
    let y = table.ln_choose(background - size, selected - first);
    let z = table.ln_choose(background, selected);
    let (s, e) = two_sum(x.0, y.0);
    let (t, f) = two_sum(s, -z.0);
    let ln_first = t + (e + f + ((x.1 + y.1) - z.1));
    let (mut x, mut term, mut sum) = (first, 1.0_f64, 1.0_f64);
    while term > sum * 1e-18 && x != if above { highest } else { lowest } {
        // p(x + 1) / p(x), or its inverse going down from x.
        let y = if above { x } else { x - 1 };
        let ratio = ((size - y) as f64 * (selected - y) as f64)
            / ((y + 1) as f64 * (background + y + 1 - size - selected) as f64);
        term *= if above { ratio } else { 1.0 / ratio };
        sum += term;
        x = if above { x + 1 } else { x - 1 };
    }
    let tail = (ln_first + sum.ln()).exp();
    if above {
        tail.min(1.0)
    } else {
        (1.0 - tail).clamp(0.0, 1.0)
    }
}

/// The hypergeometric over-representation p-value of each gene set:
/// `P(X >= overlap)`, as R's `phyper(overlap - 1, size, background - size,
/// selected, lower.tail = FALSE)`.
///
/// # Errors
/// [`EnrichmentError`] when the arrays differ in length, a count is larger
/// than the background, or an overlap is larger than its set or the selection.
pub fn ora_test(
    overlap: &[u64],
    set_size: &[u64],
    selected: u64,
    background: u64,
) -> Result<Vec<f64>, EnrichmentError> {
    if overlap.len() != set_size.len() {
        return refuse("overlap and set_size must have one value per set");
    }
    if background > 10_000_000 {
        return refuse("the background is a number of genes, at most 10 million");
    }
    if selected > background {
        return refuse("more genes are selected than the background holds");
    }
    for (i, (&x, &k)) in overlap.iter().zip(set_size).enumerate() {
        if k > background {
            return refuse(format!("set {i} is larger than the background"));
        }
        if x > k || x > selected {
            return refuse(format!(
                "set {i}: the overlap is larger than the set or the selection"
            ));
        }
    }
    // All are at most 10 million, so they fit a usize.
    #[allow(clippy::cast_possible_truncation)]
    let (selected, background) = (selected as usize, background as usize);
    let table = LnFactorials::new(background);
    #[allow(clippy::cast_possible_truncation)]
    let p = overlap
        .par_iter()
        .zip(set_size)
        .map(|(&x, &k)| upper_tail(&table, x as usize, k as usize, selected, background))
        .collect();
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every set of `k` of `n` positions.
    fn every_set(n: u32, k: usize) -> Vec<Vec<u32>> {
        if k == 0 {
            return vec![Vec::new()];
        }
        (0..n)
            .flat_map(|last| {
                every_set(last, k - 1).into_iter().map(move |mut s| {
                    s.push(last);
                    s
                })
            })
            .collect()
    }

    fn ranking(n: u32) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let x = 2.0 - 4.0 * f64::from(i) / f64::from(n - 1);
                x * x * x.signum() + 0.013
            })
            .collect()
    }

    fn run(stats: &[f64], sets: &[Vec<u32>], opts: &GseaOptions) -> GseaResult {
        let mut offsets = vec![0_i64];
        let mut genes = Vec::new();
        for s in sets {
            genes.extend_from_slice(s);
            offsets.push(genes.len() as i64);
        }
        gsea_prerank(stats, &offsets, &genes, opts).unwrap()
    }

    #[test]
    fn the_score_of_a_small_ranking() {
        // Weights 3, 2, 1, 1, 2; set {0, 2}: total 4, three genes outside.
        let w = [3.0, 2.0, 1.0, 1.0, 2.0];
        let (es, peak) = enrichment_score(&w, &[0, 2]);
        assert!((es - 0.75).abs() < 1e-15, "{es}");
        assert_eq!(peak, 0);
        let (es, peak) = enrichment_score(&w, &[3, 4]);
        assert!((es + 1.0).abs() < 1e-15, "{es}");
        assert_eq!(peak, 3);
        // Equal rise and fall give 0.
        assert_eq!(enrichment_score(&[1.0; 3], &[1]).0, 0.0);
        // No weight: the genes of the set count evenly.
        assert_eq!(enrichment_score(&[0.0; 4], &[0, 1]), (1.0, 1));
    }

    #[test]
    fn swaps_leave_the_sets_uniform_above_the_level() {
        let w: Vec<f64> = ranking(12).iter().map(|x| x.abs()).collect();
        let level = 0.4;
        let allowed: Vec<Vec<u32>> = every_set(12, 3)
            .into_iter()
            .filter(|s| enrichment_score(&w, s).0 > level)
            .collect();
        let start = allowed[0].clone();
        let mut pop = Population {
            scores: vec![enrichment_score(&w, &start).0; SAMPLES],
            sets: vec![start; SAMPLES],
        };
        let mut rng = generator(1, 3, 1);
        let mut moved = Vec::new();
        let mut seen: BTreeMap<Vec<u32>, usize> = BTreeMap::new();
        let rounds = 400;
        for _ in 0..rounds {
            pop.mix(&mut rng, &w, level, &mut moved);
            for s in &pop.sets {
                *seen.entry(s.clone()).or_default() += 1;
            }
        }
        assert_eq!(seen.len(), allowed.len());
        let each = (rounds * SAMPLES) as f64 / allowed.len() as f64;
        for (s, &count) in &seen {
            assert!((count as f64 / each - 1.0).abs() < 0.2, "{s:?}: {count}");
        }
    }

    #[test]
    fn multilevel_p_is_the_exact_p() {
        // 20 genes, sets of 5: 15504 sets. The top five are one of them.
        let stats = ranking(20);
        let w: Vec<f64> = stats.iter().map(|x| x.abs()).collect();
        let all: Vec<f64> = every_set(20, 5)
            .iter()
            .map(|s| enrichment_score(&w, s).0)
            .collect();
        let positive = all.iter().filter(|&&x| x >= 0.0).count() as f64;
        for set in [vec![0, 1, 2, 3, 4], vec![0, 1, 3, 5, 8]] {
            let es = enrichment_score(&w, &set).0;
            let exact = all.iter().filter(|&&x| x >= es * (1.0 - TIE)).count() as f64 / positive;
            let seeds = 30;
            let mean: f64 = (0..seeds)
                .map(|seed| {
                    let opts = GseaOptions {
                        seed,
                        ..GseaOptions::default()
                    };
                    run(&stats, std::slice::from_ref(&set), &opts).p_value[0].ln()
                })
                .sum::<f64>()
                / seeds as f64;
            assert!((mean - exact.ln()).abs() < 0.25, "{mean} {}", exact.ln());
        }
    }

    #[test]
    fn a_set_does_not_depend_on_the_others() {
        let stats = ranking(300);
        let sets = vec![
            (0..20).collect::<Vec<u32>>(),
            (280..300).collect(),
            (0..300).step_by(17).collect(),
            (0..12).chain(100..108).collect(),
        ];
        let opts = GseaOptions::default();
        let all = run(&stats, &sets, &opts);
        assert!(all.p_value[0] < 1e-10 && all.es[0] > 0.9);
        assert!(all.p_value[1] < 1e-10 && all.es[1] < -0.9);
        for (i, set) in sets.iter().enumerate() {
            let one = run(&stats, std::slice::from_ref(set), &opts);
            assert_eq!(one.p_value[0].to_bits(), all.p_value[i].to_bits(), "{i}");
            assert_eq!(one.nes[0].to_bits(), all.nes[i].to_bits(), "{i}");
        }
    }

    #[test]
    fn a_p_value_below_eps_is_eps() {
        let stats = ranking(300);
        let set: Vec<u32> = (0..20).collect();
        let opts = GseaOptions {
            eps: 1e-6,
            ..GseaOptions::default()
        };
        let r = run(&stats, std::slice::from_ref(&set), &opts);
        assert_eq!(r.p_value[0], 1e-6);
        assert!(r.log2err[0].is_nan());
    }

    #[test]
    fn the_hypergeometric_tail_is_the_sum_of_its_terms() {
        let (size, selected, background) = (7_u64, 9, 20);
        let choose = |n: u64, k: u64| (0..k).map(|i| (n - i) as f64 / (k - i) as f64).product();
        let overlap: Vec<u64> = (0..=7).collect();
        let p = ora_test(&overlap, &[size; 8], selected, background).unwrap();
        for (&x, &got) in overlap.iter().zip(&p) {
            let want: f64 = (x..=size)
                .map(|i| {
                    let a: f64 = choose(size, i);
                    let b: f64 = choose(background - size, selected - i);
                    let c: f64 = choose(background, selected);
                    a * b / c
                })
                .sum();
            assert!((got / want - 1.0).abs() < 1e-13, "{x}: {got} {want}");
        }
    }

    #[test]
    fn bad_input_is_refused() {
        let o = GseaOptions::default();
        let stats = [3.0, 2.0, 1.0];
        assert!(gsea_prerank(&[1.0, 2.0], &[0, 1], &[0], &o).is_err());
        assert!(gsea_prerank(&[f64::NAN, 2.0], &[0, 1], &[0], &o).is_err());
        assert!(gsea_prerank(&stats, &[0, 0], &[], &o).is_err());
        assert!(gsea_prerank(&stats, &[0, 3], &[0, 1, 2], &o).is_err());
        assert!(gsea_prerank(&stats, &[0, 2], &[1, 1], &o).is_err());
        assert!(gsea_prerank(&stats, &[0, 1], &[3], &o).is_err());
        assert!(gsea_prerank(&stats, &[0, 2], &[1], &o).is_err());
        assert!(ora_test(&[2], &[1], 5, 10).is_err());
        assert!(ora_test(&[1], &[11], 5, 10).is_err());
    }
}

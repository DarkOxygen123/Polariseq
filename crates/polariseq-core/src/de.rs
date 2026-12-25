//! Differential expression: the marker genes of each group.
//!
//! Each group is compared with all other cells, or with one reference group,
//! gene by gene, with Welch's t-test or the Wilcoxon rank-sum test, as
//! Scanpy's `rank_genes_groups(method="t-test" | "wilcoxon")`.
//!
//! The t-test needs only per-gene, per-group sums, squared sums and nonzero
//! counts, made in one pass over the rows (`cluster_stats_blocks`). The
//! Wilcoxon test needs ranks: [`wilcoxon_rank_sums`] holds and sorts only the
//! stored values of a run of genes at a time, the unstored zeros being one run
//! of ties, so the matrix can stay in its file.

use std::sync::{Mutex, PoisonError};

use rayon::prelude::*;

use crate::matrix::CsrMatrix;
use crate::preprocess::{cluster_stats_blocks, ClusterStats};
use crate::rowblocks::RowBlocks;
use crate::rsvd::chunk_rows;

/// Errors from differential expression.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum DeError {
    /// Empty matrix or labels.
    #[error("empty input: {n_cells} cells, {n_genes} genes, {n_groups} groups")]
    EmptyInput {
        /// Cell count.
        n_cells: usize,
        /// Gene count.
        n_genes: usize,
        /// Group count.
        n_groups: usize,
    },
    /// Label array length mismatch.
    #[error("labels length ({n_labels}) != n_cells ({n_cells})")]
    LabelMismatch {
        /// Label array length.
        n_labels: usize,
        /// Expected cell count.
        n_cells: usize,
    },
    /// The reference is not one of the groups.
    #[error("reference group {reference} is not below the {n_groups} groups")]
    BadReference {
        /// The reference asked for.
        reference: usize,
        /// Group count.
        n_groups: usize,
    },
}

/// Per-group DE results, sorted by descending score.
#[derive(Debug, Clone)]
pub struct GroupDeResult {
    /// Group (cluster) ID.
    pub group_id: u32,
    /// Gene indices sorted by descending |score|. Into `var_names`.
    pub gene_indices: Vec<usize>,
    /// The test statistic: Welch's t, or the Wilcoxon z (positive = higher in the group).
    pub scores: Vec<f32>,
    /// log2 fold change of the unlogged means, as Scanpy computes it.
    pub logfoldchanges: Vec<f32>,
    /// Raw two-sided p-values. `f64`, not `f32`, deliberately: a
    /// strong marker's p-value is routinely below f32's smallest normal
    /// (~1.2e-38) — pbmc3k's top gene is 1.9e-187 — so storing these as
    /// `f32` flushes every significant gene to exactly 0 and throws away the
    /// ordering that makes the column worth reporting.
    pub pvals: Vec<f64>,
    /// Benjamini-Hochberg adjusted p-values. `f64` for the same reason.
    pub pvals_adj: Vec<f64>,
    /// Fraction of cells in this group expressing each gene.
    pub pts: Vec<f32>,
}

impl GroupDeResult {
    /// An empty result for a group too small to test.
    fn empty(group_id: u32) -> Self {
        Self {
            group_id,
            gene_indices: Vec::new(),
            scores: Vec::new(),
            logfoldchanges: Vec::new(),
            pvals: Vec::new(),
            pvals_adj: Vec::new(),
            pts: Vec::new(),
        }
    }
}

/// Complete DE result for all groups.
#[derive(Debug, Clone)]
pub struct DeResult {
    /// Results per group.
    pub groups: Vec<GroupDeResult>,
    /// Number of genes tested.
    pub n_genes: usize,
    /// Number of cells.
    pub n_cells: usize,
}

/// Run differential expression: each cluster vs all others.
///
/// For each gene g and cluster c, computes Welch's t-test comparing
/// expression of g in cells of cluster c vs all other cells.
///
/// # Errors
/// Returns [`DeError`] on invalid input.
pub fn rank_genes_groups(
    data: &CsrMatrix,
    labels: &[u32],
    n_groups: usize,
) -> Result<DeResult, DeError> {
    let (n_cells, n_genes) = data.shape();
    if n_cells == 0 || n_genes == 0 || n_groups == 0 {
        return Err(DeError::EmptyInput {
            n_cells,
            n_genes,
            n_groups,
        });
    }
    if labels.len() != n_cells {
        return Err(DeError::LabelMismatch {
            n_labels: labels.len(),
            n_cells,
        });
    }

    // ── Phase 1: accumulate per-gene per-cluster statistics ───────────
    // For each gene g and cluster c:
    //   sum[g][c]     = sum of expression values
    //   sq_sum[g][c]  = sum of *squared* expression values
    //   count[g][c]   = number of cells with nonzero expression
    // Also track per-cluster cell counts.
    //
    // The sum of squares is what makes the variance a variance. Without it
    // there is no second moment to compute one from, and an earlier version
    // of this function tried to fake one from `sum^2 / count` — which is not
    // a second moment at all, and inflated the standard error enough to drive
    // every p-value to ~0.5 (measured on pbmc3k: top marker t = 0.465,
    // p = 0.64, where scanpy reports t = 33.4, p = 1.9e-187).

    //
    // The statistics come from `cluster_stats_blocks`, the kernel the
    // out-of-core path streams from a file, with partials folded in block
    // order: the result no longer depends on how rayon split the rows, and
    // the two paths share every step after the matrix is read.
    let stats = cluster_stats_blocks(data, labels, n_groups);

    // ── Phase 2: compute t-statistics per gene per group ───────────────
    rank_genes_groups_from_stats(&stats, None)
}

/// The test [`rank_genes_groups_blocks`] runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Welch's t-test.
    TTest,
    /// The Wilcoxon rank-sum test.
    Wilcoxon {
        /// Correct the variance for tied values.
        tie_correct: bool,
    },
}

/// Rank the genes of every group of a matrix read in blocks of rows, with
/// `method`, against the rest or a `reference` group: per-group statistics in
/// one pass, then, for the Wilcoxon test, the rank sums (one more pass per run
/// of genes that fits in `max_entries` values). Cells labelled `>= n_groups`
/// take no part; `gene_keep` is as in [`rank_genes_groups_from_stats`].
///
/// # Errors
/// Returns [`DeError`] for a label array shorter than the matrix, an empty
/// input, or a reference that is not a group.
pub fn rank_genes_groups_blocks(
    src: &dyn RowBlocks,
    labels: &[u32],
    n_groups: usize,
    method: Method,
    reference: Option<usize>,
    gene_keep: Option<&[bool]>,
    max_entries: usize,
) -> Result<DeResult, DeError> {
    if labels.len() != src.n_rows() {
        return Err(DeError::LabelMismatch {
            n_labels: labels.len(),
            n_cells: src.n_rows(),
        });
    }
    if let Some(r) = reference {
        if r >= n_groups {
            return Err(DeError::BadReference {
                reference: r,
                n_groups,
            });
        }
    }
    let stats = cluster_stats_blocks(src, labels, n_groups);
    match method {
        Method::TTest => rank_genes_groups_test(&stats, gene_keep, DeTest::TTest, reference),
        Method::Wilcoxon { tie_correct } => {
            let ranks = wilcoxon_rank_sums(src, labels, &stats, reference, gene_keep, max_entries);
            let test = DeTest::Wilcoxon {
                ranks: &ranks,
                tie_correct,
            };
            rank_genes_groups_test(&stats, gene_keep, test, reference)
        }
    }
}

/// Welch's t-test for every group from per-cluster statistics: the second stage
/// of [`rank_genes_groups`], shared with the out-of-core path, which reads the
/// same statistics from a file.
///
/// `gene_keep` restricts the test to a subset of genes, as if the others had
/// been removed from the matrix (`filter_genes`), and the Benjamini-Hochberg
/// adjustment then counts only the genes tested. Gene indices in the result
/// refer to the genes of `stats`. The cells are those with a label below
/// `stats.n_clusters`, the others having been left out when the statistics were
/// made.
///
/// # Errors
/// Returns [`DeError::EmptyInput`] when no cell, gene or group is left.
pub fn rank_genes_groups_from_stats(
    stats: &ClusterStats,
    gene_keep: Option<&[bool]>,
) -> Result<DeResult, DeError> {
    rank_genes_groups_test(stats, gene_keep, DeTest::TTest, None)
}

/// The test that ranks the genes.
#[derive(Debug, Clone, Copy)]
pub enum DeTest<'a> {
    /// Welch's t-test (Welch 1947), as Scanpy's `method="t-test"`: p-values
    /// from Student's t on the Welch-Satterthwaite degrees of freedom.
    TTest,
    /// The Wilcoxon rank-sum test (Mann and Whitney 1947), as Scanpy's
    /// `method="wilcoxon"`: the normal approximation of the rank sum, from rank
    /// sums made by [`wilcoxon_rank_sums`] with the same `reference`.
    Wilcoxon {
        /// The rank sums.
        ranks: &'a RankSums,
        /// Shrink the variance for tied values (Scanpy's `tie_correct`).
        tie_correct: bool,
    },
}

/// Rank every gene for every group with `test`, against all other cells
/// (`reference = None`) or against the cells of one group.
///
/// Scores, p-values and fold changes are Scanpy's: a score that cannot be
/// computed (a gene constant in both sets of cells) is 0 with p-value 1, and
/// the log fold change is `log2((expm1(mean_in) + 1e-9) / (expm1(mean_out) +
/// 1e-9))` of the log-normalized means. Every tested gene stays in the result,
/// so the Benjamini-Hochberg adjustment counts them all. The reference group
/// itself, and any group with fewer than two cells (or compared with fewer
/// than two), gets an empty result.
///
/// # Errors
/// Returns [`DeError::EmptyInput`] when no cell, gene or group is left, and
/// [`DeError::BadReference`] when `reference` is not a group.
pub fn rank_genes_groups_test(
    stats: &ClusterStats,
    gene_keep: Option<&[bool]>,
    test: DeTest<'_>,
    reference: Option<usize>,
) -> Result<DeResult, DeError> {
    let n_groups = stats.n_clusters;
    let n_cells: usize = stats.cluster_sizes.iter().map(|&s| s as usize).sum();
    let kept: Vec<usize> = match gene_keep {
        Some(keep) => (0..stats.n_genes).filter(|&g| keep[g]).collect(),
        None => (0..stats.n_genes).collect(),
    };
    if n_cells == 0 || kept.is_empty() || n_groups == 0 {
        return Err(DeError::EmptyInput {
            n_cells,
            n_genes: kept.len(),
            n_groups,
        });
    }
    if let Some(r) = reference {
        if r >= n_groups {
            return Err(DeError::BadReference {
                reference: r,
                n_groups,
            });
        }
    }
    let groups = (0..n_groups)
        .map(|g| de_for_group(g, stats, &kept, test, reference))
        .collect();
    Ok(DeResult {
        groups,
        n_genes: kept.len(),
        n_cells,
    })
}

/// One group against its reference, for every gene in `kept`.
#[allow(clippy::many_single_char_names)] // g, k, n, t, z as in the formulas
fn de_for_group(
    g: usize,
    stats: &ClusterStats,
    kept: &[usize],
    test: DeTest<'_>,
    reference: Option<usize>,
) -> GroupDeResult {
    let k = stats.n_clusters;
    let size = |c: usize| f64::from(stats.cluster_sizes[c]);
    let n_in = size(g);
    let n_out = match reference {
        Some(r) => size(r),
        None => (0..k).map(size).sum::<f64>() - n_in,
    };
    if reference == Some(g) || n_in < 2.0 || n_out < 2.0 {
        return GroupDeResult::empty(g as u32);
    }

    // (gene, score, log2 fold change, p-value, fraction expressing)
    let mut rows: Vec<(usize, f64, f64, f64, f64)> = Vec::with_capacity(kept.len());
    for &gene in kept {
        let at = |v: &[f64], c: usize| v[gene * k + c];
        let rest = |v: &[f64]| match reference {
            Some(r) => at(v, r),
            None => v[gene * k..(gene + 1) * k].iter().sum::<f64>() - at(v, g),
        };
        let (s_in, s_out) = (at(&stats.sums, g), rest(&stats.sums));
        let (m_in, m_out) = (s_in / n_in, s_out / n_out);
        let lfc = ((m_in.exp_m1() + 1e-9) / (m_out.exp_m1() + 1e-9)).log2();
        let pts = f64::from(stats.counts[gene * k + g]) / n_in;

        let (score, pval) = match test {
            DeTest::TTest => {
                // Sample variances over every cell, zeros included: a zero
                // adds nothing to Σx or Σx² but counts towards n, so the
                // sparse moments need no correction. `max(0.0)` guards the
                // cancellation when every value is the same.
                let (q_in, q_out) = (at(&stats.sq_sums, g), rest(&stats.sq_sums));
                let v_in = ((q_in - n_in * m_in * m_in) / (n_in - 1.0)).max(0.0);
                let v_out = ((q_out - n_out * m_out * m_out) / (n_out - 1.0)).max(0.0);
                let (a, b) = (v_in / n_in, v_out / n_out);
                let se = (a + b).sqrt();
                if se < 1e-12 {
                    (0.0, 1.0)
                } else {
                    let t = (m_in - m_out) / se;
                    let df = (a + b) * (a + b) / (a * a / (n_in - 1.0) + b * b / (n_out - 1.0));
                    (t, crate::pseudobulk::t_two_sided(t, df))
                }
            }
            DeTest::Wilcoxon { ranks, tie_correct } => {
                let n = n_in + n_out;
                let coef = if tie_correct {
                    1.0 - ranks.ties[gene * k + g] / (n * n * n - n)
                } else {
                    1.0
                };
                let sd = (coef * n_in * n_out * (n + 1.0) / 12.0).sqrt();
                let z = (ranks.sums[gene * k + g] - n_in * (n + 1.0) / 2.0) / sd;
                if z.is_finite() {
                    (z, (2.0 * normal_sf(z.abs())).min(1.0))
                } else {
                    (0.0, 1.0)
                }
            }
        };
        rows.push((gene, score, lfc, pval, pts));
    }

    // Highest score first; ties keep gene order.
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    let pvals: Vec<f64> = rows.iter().map(|r| r.3).collect();
    let pvals_adj = benjamini_hochberg(&pvals);
    GroupDeResult {
        group_id: g as u32,
        gene_indices: rows.iter().map(|r| r.0).collect(),
        scores: rows.iter().map(|r| r.1 as f32).collect(),
        logfoldchanges: rows.iter().map(|r| r.2 as f32).collect(),
        pvals,
        pvals_adj,
        pts: rows.iter().map(|r| r.4 as f32).collect(),
    }
}

/// Rank sums for the Wilcoxon test, made by [`wilcoxon_rank_sums`]. Both are
/// flattened as `gene * n_groups + group`.
#[derive(Debug, Clone)]
pub struct RankSums {
    /// The sum of the ranks of each group's cells. Against the rest, the ranks
    /// are over every labelled cell; against a reference, over the group's and
    /// the reference's cells only.
    pub sums: Vec<f64>,
    /// `Σ(t³ − t)` over the runs of tied values in that ranking, for the tie
    /// correction.
    pub ties: Vec<f64>,
}

/// Default bound on the nonzero values held at once by [`wilcoxon_rank_sums`]:
/// 2^25 values of 8 bytes, 256 MiB.
pub const RANK_SUM_ENTRIES: usize = 1 << 25;

/// Wilcoxon rank sums of every gene for every group, with the matrix read in
/// blocks of rows, so it may stay in its file.
///
/// Ranks are mid-ranks: tied values share the mean of their positions, as
/// `scipy.stats.rankdata` gives them. The zeros a sparse row leaves out are
/// one run of ties, placed between the negative and the positive values, so
/// only the stored values are ever held and sorted. Genes are taken in runs
/// whose stored values (counted in `stats.counts`) fit in `max_entries`; each
/// run costs one pass over the matrix, so a larger bound means fewer passes.
///
/// Cells labelled `>= stats.n_clusters` take no part. With a `reference`, each
/// group is ranked with the reference's cells alone, as Scanpy does.
///
/// # Panics
/// Panics if `labels` has fewer entries than the matrix has rows.
#[must_use]
pub fn wilcoxon_rank_sums(
    src: &dyn RowBlocks,
    labels: &[u32],
    stats: &ClusterStats,
    reference: Option<usize>,
    gene_keep: Option<&[bool]>,
    max_entries: usize,
) -> RankSums {
    let (n_rows, n_genes, k) = (src.n_rows(), src.n_cols(), stats.n_clusters);
    assert!(labels.len() >= n_rows, "one label per row");
    let kept = |j: usize| gene_keep.is_none_or(|keep| keep[j]);
    let stored = |j: usize| -> usize {
        if kept(j) {
            stats.counts[j * k..(j + 1) * k]
                .iter()
                .map(|&c| c as usize)
                .sum()
        } else {
            0
        }
    };
    let sizes: Vec<f64> = stats.cluster_sizes.iter().map(|&s| f64::from(s)).collect();
    let mut out = RankSums {
        sums: vec![0.0; n_genes * k],
        ties: vec![0.0; n_genes * k],
    };

    let mut start = 0;
    while start < n_genes {
        let (mut end, mut held) = (start, 0);
        while end < n_genes && (end == start || held + stored(end) <= max_entries) {
            held += stored(end);
            end += 1;
        }
        if (start..end).any(kept) {
            let width = end - start;
            let buckets: Mutex<Vec<Vec<(f32, u32)>>> = Mutex::new(
                (start..end)
                    .map(|j| Vec::with_capacity(stored(j)))
                    .collect(),
            );
            src.for_each_block(chunk_rows(n_rows), &|off, blk| {
                let mut local: Vec<Vec<(f32, u32)>> = vec![Vec::new(); width];
                for i in 0..blk.n_rows {
                    let label = labels[off + i];
                    if label as usize >= k {
                        continue;
                    }
                    let (a, b) = (blk.indptr[i] as usize, blk.indptr[i + 1] as usize);
                    for (&c, &v) in blk.indices[a..b].iter().zip(&blk.data[a..b]) {
                        let c = c as usize;
                        if (start..end).contains(&c) && v != 0.0 && kept(c) {
                            local[c - start].push((v, label));
                        }
                    }
                }
                let mut all = buckets.lock().unwrap_or_else(PoisonError::into_inner);
                for (dst, part) in all.iter_mut().zip(local) {
                    dst.extend(part);
                }
            });
            let buckets = buckets.into_inner().unwrap_or_else(PoisonError::into_inner);
            let done: Vec<(Vec<f64>, Vec<f64>)> = buckets
                .into_par_iter()
                .map(|mut values| {
                    // A total order, so the sums do not depend on block order.
                    values.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                    gene_rank_sums(&values, &sizes, reference)
                })
                .collect();
            for (offset, (sums, ties)) in done.into_iter().enumerate() {
                let at = (start + offset) * k;
                out.sums[at..at + k].copy_from_slice(&sums);
                out.ties[at..at + k].copy_from_slice(&ties);
            }
        }
        start = end;
    }
    out
}

/// Rank sums and tie sums of one gene, from its stored values sorted by value.
fn gene_rank_sums(
    values: &[(f32, u32)],
    sizes: &[f64],
    reference: Option<usize>,
) -> (Vec<f64>, Vec<f64>) {
    let k = sizes.len();
    let mut stored = vec![0.0_f64; k];
    for &(_, l) in values {
        stored[l as usize] += 1.0;
    }
    let zeros: Vec<f64> = sizes.iter().zip(&stored).map(|(n, s)| n - s).collect();
    let mut sums = vec![0.0_f64; k];
    let mut ties = vec![0.0_f64; k];
    match reference {
        None => {
            let t = rank_walk(values, &zeros, &mut sums);
            ties.fill(t);
        }
        Some(r) => {
            for g in (0..k).filter(|&g| g != r) {
                let pair: Vec<(f32, u32)> = values
                    .iter()
                    .copied()
                    .filter(|&(_, l)| l as usize == g || l as usize == r)
                    .collect();
                let mut z = vec![0.0_f64; k];
                z[g] = zeros[g];
                z[r] = zeros[r];
                let mut s = vec![0.0_f64; k];
                ties[g] = rank_walk(&pair, &z, &mut s);
                sums[g] = s[g];
            }
        }
    }
    (sums, ties)
}

/// Add each value's mid-rank to its label's sum, with `zeros[l]` unstored
/// zeros of label `l` placed as one tied run before the first positive value.
/// Returns `Σ(t³ − t)` over the tied runs.
#[allow(clippy::float_cmp)] // a tie is exact equality, as in a sort
fn rank_walk(values: &[(f32, u32)], zeros: &[f64], sums: &mut [f64]) -> f64 {
    let n_zero: f64 = zeros.iter().sum();
    let (mut pos, mut tie, mut placed) = (1.0_f64, 0.0_f64, false);
    let place = |pos: &mut f64, tie: &mut f64, sums: &mut [f64]| {
        if n_zero > 0.0 {
            let mid = *pos + (n_zero - 1.0) / 2.0;
            for (s, z) in sums.iter_mut().zip(zeros) {
                *s += mid * z;
            }
            *tie += n_zero * n_zero * n_zero - n_zero;
            *pos += n_zero;
        }
    };
    let mut i = 0;
    while i < values.len() {
        let v = values[i].0;
        if !placed && v > 0.0 {
            place(&mut pos, &mut tie, sums);
            placed = true;
        }
        let mut j = i + 1;
        while j < values.len() && values[j].0 == v {
            j += 1;
        }
        let t = (j - i) as f64;
        let mid = pos + (t - 1.0) / 2.0;
        for &(_, l) in &values[i..j] {
            sums[l as usize] += mid;
        }
        tie += t * t * t - t;
        pos += t;
        i = j;
    }
    if !placed {
        place(&mut pos, &mut tie, sums);
    }
    tie
}

/// Benjamini–Hochberg adjusted p-values, returned in the same order as `pvals`.
fn benjamini_hochberg(pvals: &[f64]) -> Vec<f64> {
    let n_tests = pvals.len();
    let mut order: Vec<usize> = (0..n_tests).collect();
    order.sort_by(|&a, &b| {
        pvals[a]
            .partial_cmp(&pvals[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Step-up from the largest p-value, enforcing monotonicity.
    let mut bh = vec![1.0_f64; n_tests];
    for i in (0..n_tests).rev() {
        let rank = (i + 1) as f64;
        bh[i] = (pvals[order[i]] * n_tests as f64 / rank).min(1.0);
        if i + 1 < n_tests {
            bh[i] = bh[i].min(bh[i + 1]);
        }
    }

    // Map back from rank order to input order.
    let mut adjusted = vec![1.0_f64; n_tests];
    for (rank, &orig) in order.iter().enumerate() {
        adjusted[orig] = bh[rank];
    }
    adjusted
}

/// Standard normal CDF approximation (Abramowitz & Stegun 7.1.26).
/// Upper-tail probability `P(Z > x)`, computed directly rather than as
/// `1 - cdf(x)`.
///
/// Computing the tail by subtraction is what makes a differential-expression
/// table saturate: a marker with `z = 33` has `cdf(z) = 1.0` in f64, so
/// `1 - cdf` is exactly 0 and every strong gene reports `p = 0`,
/// indistinguishable from every other strong gene.
///
/// Two regimes, because no single cheap formula covers both:
///
/// - `x < 2`: the Abramowitz-Stegun 26.2.17 rational approximation, accurate
///   to ~7.5e-8 *absolute* — negligible against values of 0.023 and up.
/// - `x >= 2`: the Mills-ratio continued fraction
///   `phi(x) / (x + 1/(x + 2/(x + 3/(x + ...))))`, which is accurate in
///   *relative* terms all the way down. Verified against scipy: relative
///   error below 1.2e-13 from x = 2 to x = 33.37, where it returns
///   1.868e-244 rather than underflowing.
///
/// The rational approximation cannot be used in the tail at any depth: its
/// error floor of 7.5e-8 already dwarfs the true value by x = 5.3.
fn normal_sf(x: f64) -> f64 {
    if x < 0.0 {
        return 1.0 - normal_sf(-x);
    }
    let phi = 0.398_942_280_401_432_7 * (-x * x / 2.0).exp();
    if x >= 2.0 {
        // Evaluated backwards from the deepest term; 60 levels is far past
        // convergence for x >= 2 and costs nothing at this call frequency.
        let mut cf = 0.0_f64;
        for k in (1..=60).rev() {
            cf = f64::from(k) / (x + cf);
        }
        return phi / (x + cf);
    }
    let t = 1.0 / (1.0 + 0.231_641_9 * x);
    phi * t
        * (0.319_381_530
            + t * (-0.356_563_782 + t * (1.781_477_937 + t * (-1.821_255_978 + t * 1.330_274_429))))
}

#[cfg(test)]
#[allow(clippy::many_single_char_names, clippy::float_cmp)] // k, n, z as in the formulas; ties are exact
mod tests {
    use super::*;

    /// Ranking from statistics restricted to a gene subset equals ranking
    /// the matrix with the other genes removed. The out-of-core path streams
    /// statistics for every gene of the file and drops the genes quality
    /// control removed; it must give the in-memory answer exactly.
    #[test]
    fn ranking_from_stats_with_a_gene_mask_equals_ranking_the_subset() {
        let (nrows, ncols, k) = (600, 23, 3_usize);
        let labels: Vec<u32> = (0..nrows).map(|i| (i % k) as u32).collect();
        let mut dense = vec![0.0_f32; nrows * ncols];
        for i in 0..nrows {
            for j in 0..ncols {
                if (i + j) % 3 != 0 {
                    let marker = if j % k == labels[i] as usize {
                        2.0
                    } else {
                        0.0
                    };
                    dense[i * ncols + j] = ((i * 7 + j * 13) % 11) as f32 * 0.3 + marker;
                }
            }
        }
        let m = CsrMatrix::from_dense_row_major(&dense, nrows, ncols);
        let keep: Vec<bool> = (0..ncols).map(|j| j % 5 != 2).collect();
        let kept: Vec<usize> = (0..ncols).filter(|&j| keep[j]).collect();
        let want = rank_genes_groups(&m.select_cols_mask(&keep).unwrap(), &labels, k).unwrap();
        let stats = cluster_stats_blocks(&m, &labels, k);
        let got = rank_genes_groups_from_stats(&stats, Some(&keep)).unwrap();
        assert_eq!((got.n_genes, got.n_cells), (want.n_genes, want.n_cells));
        for (g, w) in got.groups.iter().zip(&want.groups) {
            let mapped: Vec<usize> = w.gene_indices.iter().map(|&i| kept[i]).collect();
            assert_eq!(g.gene_indices, mapped);
            assert_eq!(g.scores, w.scores);
            assert_eq!(g.pvals_adj, w.pvals_adj);
        }
    }

    /// The t-statistic must match the analytic Welch value on data whose
    /// moments are known by hand.
    ///
    /// This is the test that would have caught the original defect. The
    /// variance was being faked from `sum^2 / count` — no sum of squares was
    /// ever accumulated — which inflated the standard error by roughly
    /// sqrt(n) and drove every p-value to ~0.5. On pbmc3k the top marker
    /// scored t = 0.465 (p = 0.64) where scanpy reported t = 33.4
    /// (p = 1.9e-187). Nothing in the suite noticed, because every assertion
    /// only checked the *sign* and the *ordering* of the scores, both of
    /// which survive an arbitrary positive rescaling of the denominator.
    #[test]
    fn welch_t_matches_the_analytic_value() {
        // Gene 0: group A = [4, 4, 4, 4], group B = [1, 1, 1, 1].
        // Both variances are 0, so add one different value per group to make
        // them nonzero and hand-computable:
        //   A = [4, 4, 4, 2]  mean 3.5  var = ((3*0.25)+2.25)/3 = 1.0
        //   B = [1, 1, 1, 3]  mean 1.5  var = 1.0
        //   se = sqrt(1/4 + 1/4) = 0.7071..., t = (3.5 - 1.5) / se = 2.828...
        let values: [f32; 8] = [4.0, 4.0, 4.0, 2.0, 1.0, 1.0, 1.0, 3.0];
        let mut indptr = vec![0_u32];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for &v in &values {
            indices.push(0_u32);
            data.push(v);
            indptr.push(data.len() as u32);
        }
        let m = CsrMatrix::new(indptr, indices, data, 8, 1).unwrap();
        let labels = [0_u32, 0, 0, 0, 1, 1, 1, 1];

        let res = rank_genes_groups(&m, &labels, 2).unwrap();
        let g0 = &res.groups[0];
        assert_eq!(g0.gene_indices[0], 0);

        let expected = 2.0 / (0.5_f64).sqrt(); // 2.8284...
        assert!(
            (f64::from(g0.scores[0]) - expected).abs() < 1e-4,
            "t = {} but Welch says {expected}",
            g0.scores[0]
        );
    }

    /// A strong effect must not report `p = 0`.
    ///
    /// Two ways this used to happen and both are guarded here: computing the
    /// tail as `1 - cdf` (which saturates once cdf rounds to 1.0), and
    /// storing the result in `f32` (whose smallest normal is ~1.2e-38, while
    /// a real marker reaches 1e-187). Either one collapses every significant
    /// gene to the same value and destroys the ordering.
    #[test]
    fn extreme_significance_does_not_flush_to_zero() {
        // z = 30 is the magnitude a real marker reaches on pbmc3k.
        let p = 2.0 * normal_sf(30.0);
        assert!(p > 0.0, "tail underflowed to zero");
        assert!(p < 1e-190, "tail is implausibly large: {p}");
        assert!(
            p < f64::from(f32::MIN_POSITIVE),
            "this value is below f32's range ({p:e}); storing it as f32 \
             would flush it to zero"
        );
    }

    /// The two regimes must agree where they meet, and both must match
    /// known values. Reference figures are scipy's `norm.sf`.
    #[test]
    fn survival_function_matches_known_values() {
        // Straddle the crossover and check the step is no larger than the
        // function's own slope over that interval. A fixed tolerance would
        // be arbitrary: sf falls by phi(2) * dx = 1.08e-4 across [1.999,
        // 2.001] on its own, so any honest test has to allow that much.
        let (below, above) = (normal_sf(1.999), normal_sf(2.001));
        let phi_2 = 0.398_942_280_401_432_7 * (-2.0_f64).exp();
        let slope_change = phi_2 * 0.002;
        assert!(below > above, "sf must decrease: {below:e} then {above:e}");
        assert!(
            (below - above) < 1.5 * slope_change,
            "step at the x=2 crossover ({:e}) exceeds the function's own \
             change over the interval ({slope_change:e})",
            below - above
        );
        for &(x, want) in &[
            (1.0_f64, 1.586_552_5e-1),
            (3.0, 1.349_898_0e-3),
            (5.0, 2.866_515_7e-7),
            (8.0, 6.220_960_6e-16),
            (30.0, 4.906_714e-198),
        ] {
            let got = normal_sf(x);
            assert!(
                (got - want).abs() / want < 1e-6,
                "sf({x}) = {got:e}, want {want:e}"
            );
        }
    }

    fn make_matrix() -> CsrMatrix {
        // 6 cells × 4 genes, 2 clusters.
        // Cluster 0 (cells 0-2): high expression of gene 0.
        // Cluster 1 (cells 3-5): high expression of gene 1.
        // Genes 2,3: uniform (no DE).
        let data = vec![
            5.0_f32, 1.0, 1.0, 1.0, // cell 0 (cluster 0)
            6.0, 1.0, 1.0, 0.0, // cell 1 (cluster 0)
            4.0, 2.0, 0.0, 1.0, // cell 2 (cluster 0)
            1.0, 5.0, 1.0, 1.0, // cell 3 (cluster 1)
            1.0, 6.0, 1.0, 0.0, // cell 4 (cluster 1)
            2.0, 4.0, 0.0, 1.0, // cell 5 (cluster 1)
        ];
        let indptr = vec![0, 4, 8, 12, 16, 20, 24];
        let indices: Vec<u32> = (0..24).map(|i| (i % 4) as u32).collect();
        CsrMatrix::new(indptr, indices, data, 6, 4).unwrap()
    }

    #[test]
    fn finds_marker_genes() {
        let data = make_matrix();
        let labels = vec![0, 0, 0, 1, 1, 1];
        let result = rank_genes_groups(&data, &labels, 2).unwrap();

        assert_eq!(result.groups.len(), 2);

        // Cluster 0: gene 0 should be top marker (highest in cluster 0).
        let g0 = &result.groups[0];
        assert_eq!(g0.gene_indices[0], 0, "gene 0 should be top for cluster 0");
        assert!(g0.scores[0] > 0.0, "upregulated");

        // Cluster 1: gene 1 should be top marker.
        let g1 = &result.groups[1];
        assert_eq!(g1.gene_indices[0], 1, "gene 1 should be top for cluster 1");
        assert!(g1.scores[0] > 0.0, "upregulated");
    }

    #[test]
    fn logfoldchange_direction() {
        let data = make_matrix();
        let labels = vec![0, 0, 0, 1, 1, 1];
        let result = rank_genes_groups(&data, &labels, 2).unwrap();

        let g0 = &result.groups[0];
        // Gene 0 is upregulated in cluster 0 → positive LFC.
        let gene0_pos = g0.gene_indices.iter().position(|&g| g == 0).unwrap();
        assert!(g0.logfoldchanges[gene0_pos] > 0.0);

        // Gene 1 is downregulated in cluster 0 → negative LFC.
        let gene1_pos = g0.gene_indices.iter().position(|&g| g == 1).unwrap();
        assert!(g0.logfoldchanges[gene1_pos] < 0.0);
    }

    #[test]
    fn pvals_in_range() {
        let data = make_matrix();
        let labels = vec![0, 0, 0, 1, 1, 1];
        let result = rank_genes_groups(&data, &labels, 2).unwrap();
        for g in &result.groups {
            for &p in &g.pvals {
                assert!((0.0..=1.0).contains(&p), "pval {p} out of range");
            }
        }
    }

    #[test]
    fn bh_is_monotone_and_bounded() {
        let p = vec![0.01, 0.04, 0.03, 0.5, 0.001];
        let adj = benjamini_hochberg(&p);
        assert_eq!(adj.len(), 5);
        assert!(adj.iter().all(|&a| (0.0..=1.0).contains(&a)));
        // Adjusted values never fall below raw values.
        for (raw, a) in p.iter().zip(&adj) {
            assert!(a >= raw, "adjusted {a} < raw {raw}");
        }
        // Smallest raw p keeps the smallest adjusted p.
        assert!(adj[4] <= adj[0] && adj[0] <= adj[2] && adj[2] <= adj[1]);
    }

    #[test]
    fn rejects_mismatched_labels() {
        let data = make_matrix();
        let labels = vec![0, 0, 1]; // wrong length
        assert!(rank_genes_groups(&data, &labels, 2).is_err());
    }

    /// Mid-ranks of `x` by a full sort: the reference for the streamed ranks.
    fn mid_ranks(x: &[f64]) -> (Vec<f64>, f64) {
        let mut order: Vec<usize> = (0..x.len()).collect();
        order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
        let (mut ranks, mut ties) = (vec![0.0; x.len()], 0.0);
        let mut i = 0;
        while i < order.len() {
            let mut j = i + 1;
            while j < order.len() && x[order[j]] == x[order[i]] {
                j += 1;
            }
            let t = (j - i) as f64;
            for &o in &order[i..j] {
                ranks[o] = (i + j + 1) as f64 / 2.0;
            }
            ties += t * t * t - t;
            i = j;
        }
        (ranks, ties)
    }

    /// A matrix with negative values, explicit zeros, ties and markers.
    fn tied_matrix(nrows: usize, ncols: usize, k: usize) -> (Vec<f32>, Vec<u32>) {
        let labels: Vec<u32> = (0..nrows).map(|i| ((i * 7) % k) as u32).collect();
        let mut dense = vec![0.0_f32; nrows * ncols];
        for i in 0..nrows {
            for j in 0..ncols {
                let r = (i * 31 + j * 17) % 13;
                if r < 6 {
                    // Few distinct values, so ties are common; some negative.
                    let marker = if j % k == labels[i] as usize {
                        1.5
                    } else {
                        0.0
                    };
                    dense[i * ncols + j] = (r as f32 - 1.0) * 0.5 + marker;
                }
            }
        }
        (dense, labels)
    }

    /// The streamed rank sums equal ranking every value, zeros included, by a
    /// full sort: against the rest and against a reference, with the genes
    /// split into many runs, and with a gene mask.
    #[test]
    fn streamed_rank_sums_equal_a_full_sort() {
        let (nrows, ncols, k) = (90, 11, 3_usize);
        let (dense, mut labels) = tied_matrix(nrows, ncols, k);
        labels[5] = k as u32; // left out
        let m = CsrMatrix::from_dense_row_major(&dense, nrows, ncols);
        let keep: Vec<bool> = (0..ncols).map(|j| j != 4).collect();
        let stats = cluster_stats_blocks(&m, &labels, k);
        for reference in [None, Some(1)] {
            for budget in [1, 40, RANK_SUM_ENTRIES] {
                let got = wilcoxon_rank_sums(&m, &labels, &stats, reference, Some(&keep), budget);
                for j in (0..ncols).filter(|&j| keep[j]) {
                    for g in (0..k).filter(|&g| Some(g) != reference) {
                        let cells: Vec<usize> = (0..nrows)
                            .filter(|&i| {
                                let l = labels[i] as usize;
                                l < k && reference.is_none_or(|r| l == g || l == r)
                            })
                            .collect();
                        let x: Vec<f64> = cells
                            .iter()
                            .map(|&i| f64::from(dense[i * ncols + j]))
                            .collect();
                        let (ranks, ties) = mid_ranks(&x);
                        let want: f64 = cells
                            .iter()
                            .zip(&ranks)
                            .filter(|(&i, _)| labels[i] as usize == g)
                            .map(|(_, r)| r)
                            .sum();
                        assert_eq!(
                            got.sums[j * k + g],
                            want,
                            "gene {j} group {g} {reference:?}"
                        );
                        assert_eq!(got.ties[j * k + g], ties, "gene {j} group {g} ties");
                    }
                }
            }
        }
    }

    /// Two groups with no overlap: the Mann-Whitney z is at its extreme, the
    /// group's rank sum is n(n+1)/2 + n·m, and the scores mirror each other.
    #[test]
    fn wilcoxon_z_of_separated_groups() {
        let data: Vec<f32> = vec![4.0, 5.0, 6.0, 7.0, 1.0, 2.0, 3.0];
        let m = CsrMatrix::from_dense_row_major(&data, 7, 1);
        let labels = [0, 0, 0, 0, 1, 1, 1];
        let method = Method::Wilcoxon { tie_correct: false };
        let r = rank_genes_groups_blocks(&m, &labels, 2, method, None, None, 8).unwrap();
        // R_0 = 4+5+6+7 = 22; E = 4·8/2 = 16; sd = sqrt(4·3·8/12).
        let z = (22.0 - 16.0) / (4.0_f64 * 3.0 * 8.0 / 12.0).sqrt();
        assert!((f64::from(r.groups[0].scores[0]) - z).abs() < 1e-6);
        assert!((f64::from(r.groups[1].scores[0]) + z).abs() < 1e-6);
        assert!((r.groups[0].pvals[0] - 2.0 * normal_sf(z)).abs() < 1e-15);
    }

    /// The t-test p-value is Student's t on Welch's degrees of freedom, and
    /// the fold change is Scanpy's, of the unlogged means.
    #[test]
    fn t_test_uses_welch_df_and_scanpy_fold_change() {
        let data: Vec<f32> = vec![2.0, 2.5, 3.5, 1.0, 0.5, 0.0, 1.5, 0.25];
        let m = CsrMatrix::from_dense_row_major(&data, 8, 1);
        let labels = [0, 0, 0, 1, 1, 1, 1, 1];
        let r = rank_genes_groups_blocks(&m, &labels, 2, Method::TTest, None, None, 8).unwrap();
        let (x, y) = ([2.0, 2.5, 3.5], [1.0, 0.5, 0.0, 1.5, 0.25]);
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let var = |v: &[f64]| {
            let m = mean(v);
            v.iter().map(|a| (a - m) * (a - m)).sum::<f64>() / (v.len() - 1) as f64
        };
        let (a, b) = (var(&x) / 3.0, var(&y) / 5.0);
        let t = (mean(&x) - mean(&y)) / (a + b).sqrt();
        let df = (a + b).powi(2) / (a * a / 2.0 + b * b / 4.0);
        let g = &r.groups[0];
        assert!((f64::from(g.scores[0]) - t).abs() < 1e-5);
        assert!((g.pvals[0] - crate::pseudobulk::t_two_sided(t, df)).abs() < 1e-12);
        let lfc = ((mean(&x).exp_m1() + 1e-9) / (mean(&y).exp_m1() + 1e-9)).log2();
        assert!((f64::from(g.logfoldchanges[0]) - lfc).abs() < 1e-5);
    }

    /// A reference outside the groups is refused.
    #[test]
    fn refuses_a_reference_that_is_not_a_group() {
        let m = make_matrix();
        let labels = [0, 0, 0, 1, 1, 1];
        let err = rank_genes_groups_blocks(&m, &labels, 2, Method::TTest, Some(2), None, 8);
        assert!(matches!(err, Err(DeError::BadReference { .. })));
    }
}

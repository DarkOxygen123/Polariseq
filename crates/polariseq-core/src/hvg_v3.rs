//! Gene selection by the variance of standardized counts (Seurat v3; Stuart et
//! al. 2019), computed as Scanpy's `flavor="seurat_v3"` computes it.
//!
//! Within each batch, a degree-2 LOESS of `log10(variance)` on `log10(mean)`
//! over the genes that vary gives each gene an expected standard deviation
//! `σ̂`. Counts are capped at `mean + σ̂ √n`, and the variance of the capped
//! counts around the gene's mean, over `σ̂²`, is the gene's normalized
//! variance. Genes are ranked by it within each batch, and the ranks are
//! combined across batches by their median and by the number of batches in
//! which a gene is in the top `n_top_genes`.
//!
//! Everything needs two passes over the raw counts: one for each batch's
//! count, sum and sum of squares per gene ([`batch_moments_blocks`] with no
//! cap), and one for the same sums of the capped counts. With a batch key,
//! Scanpy takes each batch's mean and variance from Welford's update instead
//! of the sums, and so does the first pass when asked ([`Welford`]). The LOESS and the
//! ranking work on per-gene vectors only.

use std::collections::BTreeMap;
use std::sync::Mutex;

use crate::loess::{loess_quadratic, LoessError};
use crate::rowblocks::RowBlocks;

/// Per batch and gene: cell count, sum and sum of squares of the counts,
/// optionally capped. Indexed `batch * n_genes + gene`.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchMoments {
    /// Number of batches.
    pub n_batches: usize,
    /// Number of genes.
    pub n_genes: usize,
    /// Cells in each batch.
    pub cells: Vec<u64>,
    /// Sum of the (capped) counts.
    pub sum: Vec<f64>,
    /// Sum of the squared (capped) counts.
    pub sumsq: Vec<f64>,
    /// The same cells' uncapped counts as Scanpy's `aggregate` accumulates
    /// them, when asked for ([`BatchMoments::with_welford`]).
    pub welford: Option<Welford>,
}

/// Each batch's mean and variance per gene computed as Scanpy's
/// `aggregate` computes them: Welford's update over the nonzero counts in
/// row order, then merged with the zeros. Scanpy's `seurat_v3` takes the
/// batch means and variances from there whenever a batch key is given.
///
/// The result differs from `sum / n` only in the last bits, but the LOESS
/// fit is not continuous in ties of `log10(mean)`: integer counts make many
/// genes share a mean exactly, Welford's rounding splits those ties, and the
/// fit moves by up to 1e-3. Matching Scanpy's batch selection therefore
/// needs these operations in this order. Indexed `batch * n_genes + gene`.
#[derive(Debug, Clone, PartialEq)]
pub struct Welford {
    /// Nonzero counts seen.
    pub nnz: Vec<u64>,
    /// Running mean of the nonzero counts.
    pub mean: Vec<f64>,
    /// Running sum of squared deviations of the nonzero counts.
    pub m2: Vec<f64>,
}

impl Welford {
    fn zeros(len: usize) -> Self {
        Self {
            nnz: vec![0; len],
            mean: vec![0.0; len],
            m2: vec![0.0; len],
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn update(&mut self, at: usize, x: f64) {
        let n = self.nnz[at] + 1;
        self.nnz[at] = n;
        let m = self.mean[at];
        let delta = x - m;
        let m = m + delta / n as f64;
        self.mean[at] = m;
        self.m2[at] += delta * (x - m);
    }

    /// Mean and sample variance (`n - 1`) of entry `at` over `cells` cells,
    /// the zeros included.
    #[allow(clippy::cast_precision_loss)]
    fn mean_var(&self, at: usize, cells: u64) -> (f64, f64) {
        let (nz, mut mean, mut var) = (self.nnz[at], self.mean[at], self.m2[at]);
        let zeros = cells - nz;
        if zeros > 0 && nz > 0 {
            let a = mean;
            mean = a * nz as f64 / cells as f64;
            var += a * a * nz as f64 * zeros as f64 / cells as f64;
        }
        var /= cells as f64;
        let n = cells as f64;
        var *= n / (n - 1.0);
        (mean, var)
    }

    fn select(&self, n_batches: usize, n_genes: usize, genes: &[u32]) -> Self {
        let k = genes.len();
        let mut out = Self::zeros(n_batches * k);
        for b in 0..n_batches {
            for (t, &g) in genes.iter().enumerate() {
                let (to, from) = (b * k + t, b * n_genes + g as usize);
                out.nnz[to] = self.nnz[from];
                out.mean[to] = self.mean[from];
                out.m2[to] = self.m2[from];
            }
        }
        out
    }
}

impl BatchMoments {
    /// Empty sums.
    #[must_use]
    pub fn zeros(n_batches: usize, n_genes: usize) -> Self {
        Self {
            n_batches,
            n_genes,
            cells: vec![0; n_batches],
            sum: vec![0.0; n_batches * n_genes],
            sumsq: vec![0.0; n_batches * n_genes],
            welford: None,
        }
    }

    /// Empty sums that also keep [`Welford`] moments of the uncapped counts.
    /// Rows must then be added in row order.
    #[must_use]
    pub fn with_welford(n_batches: usize, n_genes: usize) -> Self {
        let mut out = Self::zeros(n_batches, n_genes);
        out.welford = Some(Welford::zeros(n_batches * n_genes));
        out
    }

    /// Add one cell of `batch` with nonzero counts `vals` at genes `cols`,
    /// each capped at `cap[batch * n_genes + gene]` when a cap is given.
    /// A cell whose batch is `n_batches` or more is skipped.
    pub fn add_row(&mut self, batch: u32, cols: &[u32], vals: &[f32], cap: Option<&[f64]>) {
        let b = batch as usize;
        if b >= self.n_batches {
            return;
        }
        self.cells[b] += 1;
        let base = b * self.n_genes;
        for (&c, &x) in cols.iter().zip(vals) {
            let at = base + c as usize;
            let mut x = f64::from(x);
            if let Some(w) = &mut self.welford {
                w.update(at, x);
            }
            if let Some(cap) = cap {
                x = x.min(cap[at]);
            }
            self.sum[at] += x;
            self.sumsq[at] += x * x;
        }
    }

    /// Fold `other` into `self`.
    ///
    /// # Panics
    /// Panics if the two cover different batches or genes, or either keeps
    /// [`Welford`] moments, which depend on row order and cannot be merged
    /// exactly.
    pub fn merge(&mut self, other: &Self) {
        assert_eq!(
            (self.n_batches, self.n_genes),
            (other.n_batches, other.n_genes),
            "moments of different shapes"
        );
        assert!(
            self.welford.is_none() && other.welford.is_none(),
            "Welford moments cannot be merged"
        );
        for (a, b) in self.cells.iter_mut().zip(&other.cells) {
            *a += b;
        }
        for (a, b) in self.sum.iter_mut().zip(&other.sum) {
            *a += b;
        }
        for (a, b) in self.sumsq.iter_mut().zip(&other.sumsq) {
            *a += b;
        }
    }

    /// Keep the given genes, in that order.
    #[must_use]
    pub fn select_genes(&self, genes: &[u32]) -> Self {
        let k = genes.len();
        let mut out = Self::zeros(self.n_batches, k);
        out.cells.clone_from(&self.cells);
        for b in 0..self.n_batches {
            for (t, &g) in genes.iter().enumerate() {
                out.sum[b * k + t] = self.sum[b * self.n_genes + g as usize];
                out.sumsq[b * k + t] = self.sumsq[b * self.n_genes + g as usize];
            }
        }
        out.welford = self
            .welford
            .as_ref()
            .map(|w| w.select(self.n_batches, self.n_genes, genes));
        out
    }
}

/// One block's sums, for only the batches its rows hold, and with Welford
/// moments its kept rows' entries, to be applied in row order.
#[derive(Default)]
struct Part {
    sums: Vec<(u32, u64, Vec<f64>, Vec<f64>)>,
    batch: Vec<u32>,
    ptr: Vec<usize>,
    cols: Vec<u32>,
    vals: Vec<f32>,
}

/// [`BatchMoments`] over the rows of `src`, `batch[i]` being row `i`'s batch,
/// with [`Welford`] moments too when `welford` is set. Blocks are folded in
/// row order, so the sums do not depend on the thread count.
///
/// # Panics
/// Panics if `batch` does not have one entry per row, `cap` one entry per
/// batch and gene, or both `cap` and `welford` are given.
#[must_use]
#[allow(clippy::many_single_char_names)]
pub fn batch_moments_blocks(
    src: &dyn RowBlocks,
    batch: &[u32],
    n_batches: usize,
    cap: Option<&[f64]>,
    welford: bool,
) -> BatchMoments {
    struct State {
        next: usize,
        waiting: BTreeMap<usize, (usize, Part)>,
        acc: BatchMoments,
    }
    let (n, g) = (src.n_rows(), src.n_cols());
    assert_eq!(batch.len(), n, "one batch per row");
    if let Some(cap) = cap {
        assert_eq!(cap.len(), n_batches * g, "one cap per batch and gene");
        assert!(!welford, "Welford moments are of the uncapped counts");
    }
    let state = Mutex::new(State {
        next: 0,
        waiting: BTreeMap::new(),
        acc: if welford {
            BatchMoments::with_welford(n_batches, g)
        } else {
            BatchMoments::zeros(n_batches, g)
        },
    });
    src.for_each_block(8_192, &|off, blk| {
        let mut part = Part::default();
        if welford {
            part.ptr.push(0);
        }
        for i in 0..blk.n_rows {
            let b = batch[off + i];
            if (b as usize) >= n_batches {
                continue;
            }
            let k = if let Some(k) = part.sums.iter().position(|p| p.0 == b) {
                k
            } else {
                part.sums.push((b, 0, vec![0.0; g], vec![0.0; g]));
                part.sums.len() - 1
            };
            let (_, cells, s, q) = &mut part.sums[k];
            *cells += 1;
            let base = b as usize * g;
            let (lo, hi) = (blk.indptr[i] as usize, blk.indptr[i + 1] as usize);
            if welford {
                part.batch.push(b);
                part.cols.extend_from_slice(&blk.indices[lo..hi]);
                part.vals.extend_from_slice(&blk.data[lo..hi]);
                part.ptr.push(part.cols.len());
            }
            for (&c, &x) in blk.indices[lo..hi].iter().zip(&blk.data[lo..hi]) {
                let mut x = f64::from(x);
                if let Some(cap) = cap {
                    x = x.min(cap[base + c as usize]);
                }
                s[c as usize] += x;
                q[c as usize] += x * x;
            }
        }
        let mut st = state.lock().expect("moments poisoned");
        st.waiting.insert(off, (blk.n_rows, part));
        loop {
            let next = st.next;
            let Some((rows, part)) = st.waiting.remove(&next) else {
                break;
            };
            if let Some(w) = &mut st.acc.welford {
                for (r, &b) in part.batch.iter().enumerate() {
                    let base = b as usize * g;
                    let (lo, hi) = (part.ptr[r], part.ptr[r + 1]);
                    for (&c, &x) in part.cols[lo..hi].iter().zip(&part.vals[lo..hi]) {
                        w.update(base + c as usize, f64::from(x));
                    }
                }
            }
            for (b, cells, s, q) in part.sums {
                let base = b as usize * g;
                st.acc.cells[b as usize] += cells;
                for (a, v) in st.acc.sum[base..base + g].iter_mut().zip(&s) {
                    *a += v;
                }
                for (a, v) in st.acc.sumsq[base..base + g].iter_mut().zip(&q) {
                    *a += v;
                }
            }
            st.next = next + rows;
        }
    });
    let st = state.into_inner().expect("moments poisoned");
    assert!(st.waiting.is_empty(), "blocks did not cover the rows");
    st.acc
}

/// Each batch's mean, expected standard deviation and count cap per gene,
/// indexed `batch * n_genes + gene`. Batches with no cells are left out of
/// the selection (`present` is false for them).
#[derive(Debug, Clone, PartialEq)]
pub struct SeuratV3Curves {
    /// Number of genes.
    pub n_genes: usize,
    /// Whether the batch has cells.
    pub present: Vec<bool>,
    /// Mean count.
    pub mean: Vec<f64>,
    /// Expected standard deviation from the LOESS trend (1 for genes that
    /// do not vary in the batch).
    pub reg_std: Vec<f64>,
    /// `mean + reg_std · √cells`: counts above it are capped.
    pub cap: Vec<f64>,
}

/// Why the selection cannot be made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SeuratV3Error {
    /// A batch holds a single cell, so its variances are undefined.
    OneCellBatch(usize),
    /// The LOESS fit of a batch failed.
    Loess(usize, LoessError),
}

impl std::fmt::Display for SeuratV3Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OneCellBatch(b) => write!(
                f,
                "batch {b} has a single cell, so its gene variances are undefined"
            ),
            Self::Loess(b, e) => write!(f, "the mean-variance fit of batch {b} failed: {e}"),
        }
    }
}

impl std::error::Error for SeuratV3Error {}

/// Mean and sample variance (`n - 1`) from cell count, sum and sum of
/// squares; a variance below zero from rounding is 0.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn mean_var(cells: u64, sum: f64, sumsq: f64) -> (f64, f64) {
    let n = cells as f64;
    let mean = sum / n;
    let var = ((sumsq - sum * mean) / (n - 1.0)).max(0.0);
    (mean, var)
}

/// The LOESS trend of each batch from the uncapped moments.
///
/// # Errors
/// [`SeuratV3Error`] when a batch holds one cell or its fit fails.
#[allow(clippy::cast_precision_loss)]
pub fn seurat_v3_curves(m: &BatchMoments, span: f64) -> Result<SeuratV3Curves, SeuratV3Error> {
    let g = m.n_genes;
    let mut out = SeuratV3Curves {
        n_genes: g,
        present: m.cells.iter().map(|&c| c > 0).collect(),
        mean: vec![0.0; m.n_batches * g],
        reg_std: vec![1.0; m.n_batches * g],
        cap: vec![f64::INFINITY; m.n_batches * g],
    };
    for b in 0..m.n_batches {
        let cells = m.cells[b];
        if cells == 0 {
            continue;
        }
        if cells == 1 {
            return Err(SeuratV3Error::OneCellBatch(b));
        }
        let base = b * g;
        let mut varying = Vec::new();
        let (mut lx, mut ly) = (Vec::new(), Vec::new());
        for j in 0..g {
            let (mean, var) = match &m.welford {
                Some(w) => w.mean_var(base + j, cells),
                None => mean_var(cells, m.sum[base + j], m.sumsq[base + j]),
            };
            out.mean[base + j] = mean;
            if var > 0.0 {
                varying.push(j);
                lx.push(mean.log10());
                ly.push(var.log10());
            }
        }
        if !varying.is_empty() {
            let fit = loess_quadratic(&lx, &ly, span).map_err(|e| SeuratV3Error::Loess(b, e))?;
            for (&j, f) in varying.iter().zip(fit) {
                out.reg_std[base + j] = 10f64.powf(f).sqrt();
            }
        }
        let root = (cells as f64).sqrt();
        for j in 0..g {
            out.cap[base + j] = out.reg_std[base + j] * root + out.mean[base + j];
        }
    }
    Ok(out)
}

/// The Seurat v3 selection and the per-gene values Scanpy reports.
#[derive(Debug, Clone, PartialEq)]
pub struct HvgSeuratV3 {
    /// `true` for the selected genes.
    pub mask: Vec<bool>,
    /// Mean count over all cells with a batch.
    pub means: Vec<f64>,
    /// Sample variance of the counts over the same cells.
    pub variances: Vec<f64>,
    /// Normalized variance, averaged over the batches.
    pub variances_norm: Vec<f64>,
    /// Median rank over the batches where the gene ranks in the top
    /// `n_top_genes` (`NaN` where it does in none). 0 is the most variable.
    pub rank: Vec<f32>,
    /// Batches in which the gene ranks in the top `n_top_genes`.
    pub nbatches: Vec<u32>,
    /// Number of genes selected.
    pub n_hvg: usize,
}

/// Rank genes and select `n_top_genes` from the uncapped moments `raw`, the
/// trends, and the capped moments `capped`. With `paper`, genes are ordered
/// by the number of batches first and the median rank second
/// (`flavor="seurat_v3_paper"`); otherwise the other way round.
///
/// # Panics
/// Panics if the three inputs cover different batches or genes.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn hvg_seurat_v3(
    raw: &BatchMoments,
    curves: &SeuratV3Curves,
    capped: &BatchMoments,
    n_top_genes: usize,
    paper: bool,
) -> HvgSeuratV3 {
    let g = raw.n_genes;
    assert_eq!(curves.n_genes, g, "curves of another gene set");
    assert_eq!(capped.n_genes, g, "capped moments of another gene set");
    assert_eq!(
        capped.n_batches, raw.n_batches,
        "capped moments of other batches"
    );

    // Overall mean and variance over every cell with a batch.
    let mut total = BatchMoments::zeros(1, g);
    for b in 0..raw.n_batches {
        total.cells[0] += raw.cells[b];
        for j in 0..g {
            total.sum[j] += raw.sum[b * g + j];
            total.sumsq[j] += raw.sumsq[b * g + j];
        }
    }
    let (means, variances): (Vec<f64>, Vec<f64>) = (0..g)
        .map(|j| mean_var(total.cells[0], total.sum[j], total.sumsq[j]))
        .unzip();

    let batches: Vec<usize> = (0..raw.n_batches).filter(|&b| curves.present[b]).collect();
    let mut norm_sum = vec![0.0_f64; g];
    let mut ranking = BatchRanking::new(g, n_top_genes);
    for &b in &batches {
        let base = b * g;
        let n = capped.cells[b] as f64;
        let ngv: Vec<f64> = (0..g)
            .map(|j| {
                let mean = curves.mean[base + j];
                let sd = curves.reg_std[base + j];
                (n * mean * mean + capped.sumsq[base + j] - 2.0 * capped.sum[base + j] * mean)
                    / ((n - 1.0) * sd * sd)
            })
            .collect();
        for (s, v) in norm_sum.iter_mut().zip(&ngv) {
            *s += v;
        }
        ranking.add_batch(&ngv);
    }
    let k = batches.len().max(1) as f64;
    let variances_norm: Vec<f64> = norm_sum.iter().map(|s| s / k).collect();
    let Ranked {
        mask,
        rank,
        nbatches,
        n_hvg,
    } = ranking.finish(paper);
    HvgSeuratV3 {
        mask,
        means,
        variances,
        variances_norm,
        rank,
        nbatches,
        n_hvg,
    }
}

/// Scanpy's combination of per-batch gene scores: in each batch the genes are
/// ranked by score (0 is the largest), and a gene keeps the ranks at which it
/// made the top `n_top_genes`.
pub(crate) struct BatchRanking {
    n_top_genes: usize,
    order: Vec<usize>,
    ranks: Vec<Vec<f32>>,
    nbatches: Vec<u32>,
}

/// The combined selection of a [`BatchRanking`].
pub(crate) struct Ranked {
    pub(crate) mask: Vec<bool>,
    /// Median rank over the batches where the gene made the top (NaN if none).
    pub(crate) rank: Vec<f32>,
    pub(crate) nbatches: Vec<u32>,
    pub(crate) n_hvg: usize,
}

impl BatchRanking {
    pub(crate) fn new(n_genes: usize, n_top_genes: usize) -> Self {
        Self {
            n_top_genes,
            order: (0..n_genes).collect(),
            ranks: vec![Vec::new(); n_genes],
            nbatches: vec![0; n_genes],
        }
    }

    /// Rank one batch's scores. NaN ranks last and gene order breaks ties.
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn add_batch(&mut self, score: &[f64]) {
        self.order
            .sort_by(|&p, &q| descending_nan_last(score[p], score[q]));
        for (r, &j) in self.order.iter().enumerate() {
            if r < self.n_top_genes {
                self.nbatches[j] += 1;
                self.ranks[j].push(r as f32);
            }
        }
        self.order.sort_unstable();
    }

    /// The top `n_top_genes` by median rank, then number of batches; with
    /// `batches_first`, by number of batches, then median rank.
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn finish(mut self, batches_first: bool) -> Ranked {
        let rank: Vec<f32> = self
            .ranks
            .iter_mut()
            .map(|r| {
                if r.is_empty() {
                    return f32::NAN;
                }
                r.sort_by(f32::total_cmp);
                let m = r.len();
                if m % 2 == 1 {
                    r[m / 2]
                } else {
                    ((f64::from(r[m / 2 - 1]) + f64::from(r[m / 2])) / 2.0) as f32
                }
            })
            .collect();
        let nbatches = self.nbatches;
        let by_rank = |p: usize, q: usize| ascending_nan_last(rank[p], rank[q]);
        let by_batches = |p: usize, q: usize| nbatches[q].cmp(&nbatches[p]);
        let mut order = self.order;
        order.sort_by(|&p, &q| {
            if batches_first {
                by_batches(p, q).then_with(|| by_rank(p, q))
            } else {
                by_rank(p, q).then_with(|| by_batches(p, q))
            }
        });
        let mut mask = vec![false; rank.len()];
        for &j in order.iter().take(self.n_top_genes) {
            mask[j] = true;
        }
        let n_hvg = mask.iter().filter(|&&s| s).count();
        Ranked {
            mask,
            rank,
            nbatches,
            n_hvg,
        }
    }
}

fn descending_nan_last(a: f64, b: f64) -> std::cmp::Ordering {
    match (a.is_nan(), b.is_nan()) {
        (false, false) => b.total_cmp(&a),
        (a_nan, b_nan) => a_nan.cmp(&b_nan),
    }
}

fn ascending_nan_last(a: f32, b: f32) -> std::cmp::Ordering {
    match (a.is_nan(), b.is_nan()) {
        (false, false) => a.total_cmp(&b),
        (a_nan, b_nan) => a_nan.cmp(&b_nan),
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp, clippy::cast_precision_loss)]
mod tests {
    use super::*;
    use crate::matrix::CsrMatrix;

    fn toy(n: usize, g: usize) -> (CsrMatrix, Vec<f32>) {
        // Gene j has mean about j/4 and overdispersion growing with j; gene 0
        // never appears.
        let mut dense = vec![0.0_f32; n * g];
        let mut s = 12_345_u64;
        for i in 0..n {
            for j in 1..g {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let u = (s >> 33) as f64 / f64::from(1_u32 << 31);
                let lam = j as f64 / 4.0 * if u < 0.1 { 1.0 + j as f64 / 10.0 } else { 0.9 };
                dense[i * g + j] = (lam * u * 2.0).floor() as f32;
            }
        }
        (CsrMatrix::from_dense_row_major(&dense, n, g), dense)
    }

    #[test]
    fn block_sums_match_row_by_row() {
        let (m, dense) = toy(20_000, 30);
        let batch: Vec<u32> = (0..20_000).map(|i| (i % 3) as u32).collect();
        let got = batch_moments_blocks(&m, &batch, 2, None, false);
        let mut want = BatchMoments::zeros(2, 30);
        for i in 0..20_000 {
            let row = &dense[i * 30..(i + 1) * 30];
            let cols: Vec<u32> = (0..30).filter(|&j| row[j as usize] != 0.0).collect();
            let vals: Vec<f32> = cols.iter().map(|&j| row[j as usize]).collect();
            want.add_row(batch[i], &cols, &vals, None);
        }
        assert_eq!(got, want);
        assert_eq!(got.cells, vec![6_667, 6_667]);
    }

    #[test]
    fn welford_blocks_match_row_by_row_and_the_sums() {
        let (m, dense) = toy(20_000, 30);
        let batch: Vec<u32> = (0..20_000).map(|i| (i % 3) as u32).collect();
        let got = batch_moments_blocks(&m, &batch, 2, None, true);
        let mut want = BatchMoments::with_welford(2, 30);
        for i in 0..20_000 {
            let row = &dense[i * 30..(i + 1) * 30];
            let cols: Vec<u32> = (0..30).filter(|&j| row[j as usize] != 0.0).collect();
            let vals: Vec<f32> = cols.iter().map(|&j| row[j as usize]).collect();
            want.add_row(batch[i], &cols, &vals, None);
        }
        assert_eq!(got, want);
        let w = got.welford.as_ref().unwrap();
        for at in 0..60 {
            let (wm, wv) = w.mean_var(at, got.cells[at / 30]);
            let (sm, sv) = mean_var(got.cells[at / 30], got.sum[at], got.sumsq[at]);
            assert!((wm - sm).abs() <= 1e-12 * sm.abs().max(1.0), "mean {at}");
            assert!((wv - sv).abs() <= 1e-9 * sv.abs().max(1.0), "var {at}");
        }
        let kept = got.select_genes(&[3, 1]);
        assert_eq!(kept.welford.as_ref().unwrap().nnz[1], w.nnz[1]);
        assert_eq!(kept.welford.as_ref().unwrap().m2[2], w.m2[33]);
    }

    #[test]
    fn selects_the_requested_number_and_ranks_them_first() {
        let (m, _) = toy(3_000, 60);
        let batch = vec![0_u32; 3_000];
        let raw = batch_moments_blocks(&m, &batch, 1, None, false);
        let curves = seurat_v3_curves(&raw, 0.3).unwrap();
        let capped = batch_moments_blocks(&m, &batch, 1, Some(&curves.cap), false);
        let out = hvg_seurat_v3(&raw, &curves, &capped, 10, false);
        assert_eq!(out.n_hvg, 10);
        for j in 0..60 {
            assert_eq!(out.mask[j], !out.rank[j].is_nan());
        }
        assert!(!out.mask[0], "a gene with no counts is never selected");
        assert_eq!(out.variances_norm[0], 0.0);
        let best = (0..60).max_by(|&a, &b| out.variances_norm[a].total_cmp(&out.variances_norm[b]));
        assert_eq!(out.rank[best.unwrap()], 0.0);
    }

    #[test]
    fn one_cell_batch_is_an_error() {
        let (m, _) = toy(50, 10);
        let mut batch = vec![0_u32; 50];
        batch[7] = 1;
        let raw = batch_moments_blocks(&m, &batch, 2, None, false);
        assert_eq!(
            seurat_v3_curves(&raw, 0.3),
            Err(SeuratV3Error::OneCellBatch(1))
        );
    }

    #[test]
    fn median_rank_averages_the_middle_two() {
        // Two batches where gene 2 is first in one and third in the other.
        let mut raw = BatchMoments::zeros(2, 3);
        raw.cells = vec![10, 10];
        let curves = SeuratV3Curves {
            n_genes: 3,
            present: vec![true, true],
            mean: vec![0.0; 6],
            reg_std: vec![1.0; 6],
            cap: vec![f64::INFINITY; 6],
        };
        let mut capped = BatchMoments::zeros(2, 3);
        capped.cells = vec![10, 10];
        capped.sumsq = vec![1.0, 2.0, 3.0, 3.0, 2.0, 1.0];
        let out = hvg_seurat_v3(&raw, &curves, &capped, 3, false);
        assert_eq!(out.rank, vec![1.0, 1.0, 1.0]);
        assert_eq!(out.nbatches, vec![2, 2, 2]);
        let out = hvg_seurat_v3(&raw, &curves, &capped, 1, false);
        assert_eq!(out.nbatches, vec![1, 0, 1]);
        assert!(out.rank[1].is_nan());
        assert_eq!(out.n_hvg, 1);
    }
}

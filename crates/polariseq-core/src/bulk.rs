//! Bulk RNA-seq from a table of counts, with the numbers of edgeR and limma.
//!
//! All matrices are row-major, samples × genes (counts) or samples ×
//! coefficients (design). Library sizes are always given by the caller;
//! nothing here derives them.
//!
//! - [`expression_filter`]: edgeR's `filterByExpr`, by group or by design.
//! - [`tmm`]: TMM normalization factors.
//! - [`log_cpm`]: edgeR's `cpm(log = TRUE)`.
//! - [`fit`]: a linear model for each gene and empirical Bayes moderation,
//!   either by voom (Law, Chen, Shi & Smyth 2014, Genome Biology 15:R29) or
//!   by limma-trend; contrasts and the moderated F of all contrasts together.
//! - [`r_lowess`]: the lowess smoother as R's `lowess` computes it.
//!
//! The expression filter, TMM, the log CPM, the variance priors and the
//! special functions are those of [`crate::pseudobulk`].
//!
//! # Contrasts
//!
//! With a contrast `c` and a gene's weights `W`, the standard error is
//! `sqrt(c' (X'WX)⁻¹ c × s²)` with that gene's own `W`: the number a refit
//! gives when the design is rewritten so that the contrast is one of its
//! coefficients. limma's `contrasts.fit` approximates this when there are
//! weights and the design is not orthogonal (its help page says so), so it can
//! differ from these numbers. The moderated F is exact in the same sense.

// Formula-style names (n, g, p, m, x, y, w) follow the references; exact
// float comparisons (ties, zeros) are deliberate.
#![allow(
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp,
    clippy::needless_range_loop
)]

use rayon::prelude::*;

use crate::design::{FitError, RANK};
use crate::pseudobulk::{
    filter_genes, inc_beta, log2_cpm, moderate, p_adjust_bh, smallest_group, t_two_sided,
    tmm_factors_any, LinearFit, PseudobulkOptions,
};

/// R's default tolerance for the rank of a QR decomposition: a column whose
/// part orthogonal to the earlier ones is smaller than this, relative to its
/// own length, adds nothing.
const RANK_TOL: f64 = 1e-7;

fn unfit<T>(why: impl Into<String>) -> Result<T, FitError> {
    Err(FitError::Unfit(why.into()))
}

/// The counts and library sizes must have the stated shape and be usable.
fn check_counts(counts: &[f64], n: usize, g: usize, lib: &[f64]) -> Result<(), FitError> {
    if n == 0 || g == 0 {
        return unfit("the count table is empty");
    }
    if counts.len() != n * g {
        return unfit(format!(
            "the count table holds {} values, not {n} × {g}",
            counts.len()
        ));
    }
    if lib.len() != n {
        return unfit(format!("{} library sizes for {n} samples", lib.len()));
    }
    if counts.iter().any(|v| !v.is_finite()) {
        return unfit("counts must be finite");
    }
    if counts.iter().any(|&v| v < 0.0) {
        return unfit("counts must not be negative");
    }
    if lib.iter().any(|v| !v.is_finite()) {
        return unfit("library sizes must be finite");
    }
    if let Some(i) = lib.iter().position(|&v| v <= 0.0) {
        return unfit(format!(
            "sample {i} has a library size of {}; it must be positive",
            lib[i]
        ));
    }
    Ok(())
}

/// The design must be `n × p` and finite.
fn check_design(design: &[f64], n: usize, p: usize) -> Result<(), FitError> {
    if p == 0 {
        return unfit("the design has no columns");
    }
    if design.len() != n * p {
        return unfit(format!(
            "the design holds {} values, not {n} samples × {p} coefficients",
            design.len()
        ));
    }
    if design.iter().any(|v| !v.is_finite()) {
        return unfit("the design must be finite");
    }
    Ok(())
}

/// The columns of a row-major `n × p` matrix.
fn columns_of(x: &[f64], n: usize, p: usize) -> Vec<Vec<f64>> {
    (0..p)
        .map(|j| (0..n).map(|i| x[i * p + j]).collect())
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Orthonormalize `columns` in order by modified Gram-Schmidt (each projection
/// applied twice), leaving out those that add nothing. Returns the orthonormal
/// vectors and the indices of the columns that gave them.
fn orthonormal(columns: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<usize>) {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut used = Vec::new();
    for (j, column) in columns.iter().enumerate() {
        let norm = dot(column, column).sqrt();
        let mut v = column.clone();
        for _ in 0..2 {
            for q in &basis {
                let r = dot(q, &v);
                for (a, b) in v.iter_mut().zip(q) {
                    *a -= r * b;
                }
            }
        }
        let rest = dot(&v, &v).sqrt();
        if rest > RANK_TOL * norm {
            for a in &mut v {
                *a /= rest;
            }
            basis.push(v);
            used.push(j);
        }
    }
    (basis, used)
}

// ── filter, TMM, log CPM ─────────────────────────────────────────────────

/// What tells the expression filter the smallest group of samples.
#[derive(Debug, Clone, Copy)]
pub enum Samples<'a> {
    /// One group code per sample.
    Groups(&'a [u32]),
    /// A design matrix, `n × p`, row-major.
    Design {
        /// The values.
        x: &'a [f64],
        /// Coefficients.
        p: usize,
    },
}

/// The smallest group size a design implies: one over the largest leverage
/// (edgeR's help page of `filterByExpr`). A value that differs from a whole
/// number only by rounding is that number.
fn smallest_from_design(x: &[f64], n: usize, p: usize) -> Result<f64, FitError> {
    check_design(x, n, p)?;
    let (basis, _) = orthonormal(&columns_of(x, n, p));
    let highest = (0..n)
        .map(|i| basis.iter().map(|q| q[i] * q[i]).sum::<f64>())
        .fold(0.0, f64::max);
    if highest <= 0.0 {
        return unfit("the design is all zeros");
    }
    let size = 1.0 / highest;
    let whole = size.round();
    Ok(if (size - whole).abs() <= 1e-8 * size {
        whole
    } else {
        size
    })
}

/// edgeR's `filterByExpr` (Chen, Lun & Smyth 2016): which genes are expressed
/// in enough samples to be tested. `opts.prior_count` is not used.
///
/// # Errors
/// Returns why the inputs cannot be used.
pub fn expression_filter(
    counts: &[f64],
    n: usize,
    g: usize,
    lib: &[f64],
    samples: Samples<'_>,
    opts: &PseudobulkOptions,
) -> Result<Vec<bool>, FitError> {
    check_counts(counts, n, g, lib)?;
    let smallest = match samples {
        Samples::Groups(group) => {
            if group.len() != n {
                return unfit(format!("{} group codes for {n} samples", group.len()));
            }
            smallest_group(group)
        }
        Samples::Design { x, p } => smallest_from_design(x, n, p)?,
    };
    Ok(filter_genes(counts, n, g, lib, smallest, opts))
}

/// TMM normalization factors (Robinson & Oshlack 2010), one per sample, with a
/// geometric mean of 1.
///
/// # Errors
/// Returns why the inputs cannot be used.
pub fn tmm(counts: &[f64], n: usize, g: usize, lib: &[f64]) -> Result<Vec<f64>, FitError> {
    check_counts(counts, n, g, lib)?;
    Ok(tmm_factors_any(counts, n, g, lib))
}

/// edgeR's `cpm(log = TRUE)`: log2 counts per million, `n × g`, the prior
/// count scaled to each library size. `lib` is the effective library size.
///
/// # Errors
/// Returns why the inputs cannot be used.
pub fn log_cpm(
    counts: &[f64],
    n: usize,
    g: usize,
    lib: &[f64],
    prior_count: f64,
) -> Result<Vec<f64>, FitError> {
    check_counts(counts, n, g, lib)?;
    if !prior_count.is_finite() || prior_count < 0.0 {
        return unfit("the prior count must be zero or more");
    }
    Ok(log2_cpm(counts, n, g, lib, prior_count))
}

// ── lowess ───────────────────────────────────────────────────────────────

/// The local line of Cleveland's lowess at `xs`, over the neighbourhood that
/// starts at `left` and reaches at least to `right`. `None` when every weight
/// is zero. After Cleveland's `lowest` (netlib, public domain).
fn local_fit(
    x: &[f64],
    y: &[f64],
    xs: f64,
    left: usize,
    right: usize,
    robust: &[f64],
    w: &mut [f64],
) -> Option<f64> {
    let n = x.len();
    let range = x[n - 1] - x[0];
    let h = (xs - x[left]).max(x[right] - xs);
    let (h9, h1) = (0.999 * h, 0.001 * h);
    let mut total = 0.0;
    let mut end = left;
    while end < n {
        let j = end;
        w[j] = 0.0;
        let r = (x[j] - xs).abs();
        if r <= h9 {
            w[j] = if r <= h1 {
                1.0
            } else {
                (1.0 - (r / h).powi(3)).powi(3)
            };
            w[j] *= robust[j];
            total += w[j];
        } else if x[j] > xs {
            break;
        }
        end += 1;
    }
    if total <= 0.0 {
        return None;
    }
    let w = &mut w[left..end];
    let x = &x[left..end];
    for v in w.iter_mut() {
        *v /= total;
    }
    if h > 0.0 {
        let centre = dot(w, x);
        let slope = xs - centre;
        let spread: f64 = w.iter().zip(x).map(|(v, a)| v * (a - centre).powi(2)).sum();
        if spread.sqrt() > 0.001 * range {
            let slope = slope / spread;
            for (v, a) in w.iter_mut().zip(x) {
                *v *= slope * (a - centre) + 1.0;
            }
        }
    }
    Some(dot(w, &y[left..end]))
}

/// Cleveland's lowess (1979) on `x` sorted ascending: local lines with tricube
/// weights over the `⌊f × n⌋` nearest points, then `iter` robustifying passes
/// with bisquare weights; points closer than `delta` to the last one fitted
/// are interpolated. The passes stop early when six times the median absolute
/// residual is below 1e-7 of the mean absolute residual, a limit measured from
/// the output of R's `lowess` (its help page says "effectively zero").
fn lowess_sorted(x: &[f64], y: &[f64], f: f64, iter: usize, delta: f64) -> Vec<f64> {
    let n = x.len();
    if n < 2 {
        return y.to_vec();
    }
    // 1e-7 keeps a product such as 0.29 × 100 from falling below 29.
    let window = ((f * n as f64 + 1e-7).floor() as usize).clamp(2, n);
    let mut fitted = vec![0.0; n];
    let mut robust = vec![1.0; n];
    let mut w = vec![0.0; n];
    for pass in 0..=iter {
        let (mut left, mut right) = (0, window - 1);
        // The first point not yet fitted, and the last one fitted.
        let mut i = 0;
        let mut last: Option<usize> = None;
        loop {
            while right < n - 1 && x[i] - x[left] > x[right + 1] - x[i] {
                left += 1;
                right += 1;
            }
            fitted[i] = local_fit(x, y, x[i], left, right, &robust, &mut w).unwrap_or(y[i]);
            if let Some(l) = last {
                if l + 1 < i {
                    let width = x[i] - x[l];
                    for j in l + 1..i {
                        let a = (x[j] - x[l]) / width;
                        fitted[j] = a * fitted[i] + (1.0 - a) * fitted[l];
                    }
                }
            }
            let mut done = i;
            let cut = x[done] + delta;
            let mut next = done + 1;
            while next < n {
                if x[next] > cut {
                    break;
                }
                if x[next] == x[done] {
                    fitted[next] = fitted[done];
                    done = next;
                }
                next += 1;
            }
            last = Some(done);
            if done >= n - 1 {
                break;
            }
            i = (done + 1).max(next - 1);
        }
        if pass == iter {
            break;
        }
        let residual: Vec<f64> = y.iter().zip(&fitted).map(|(a, b)| (a - b).abs()).collect();
        let mean = residual.iter().sum::<f64>() / n as f64;
        let mut sorted = residual.clone();
        sorted.sort_by(f64::total_cmp);
        let six_mad = 3.0 * (sorted[n / 2] + sorted[n - 1 - n / 2]);
        if six_mad < 1e-7 * mean {
            break;
        }
        let (c9, c1) = (0.999 * six_mad, 0.001 * six_mad);
        for (v, &r) in robust.iter_mut().zip(&residual) {
            *v = if r <= c1 {
                1.0
            } else if r <= c9 {
                (1.0 - (r / six_mad).powi(2)).powi(2)
            } else {
                0.0
            };
        }
    }
    fitted
}

/// R's `lowess(x, y, f, iter, delta)`: returns `x` sorted and the smoothed
/// values at them. R's defaults are `f = 2/3`, `iter = 3` and, when `delta` is
/// `None`, 1 % of the range of `x`. All values must be finite.
///
/// # Panics
/// If `x` and `y` differ in length.
#[must_use]
pub fn r_lowess(
    x: &[f64],
    y: &[f64],
    f: f64,
    iter: usize,
    delta: Option<f64>,
) -> (Vec<f64>, Vec<f64>) {
    assert_eq!(x.len(), y.len(), "one y per x");
    let mut order: Vec<usize> = (0..x.len()).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let sx: Vec<f64> = order.iter().map(|&i| x[i]).collect();
    let sy: Vec<f64> = order.iter().map(|&i| y[i]).collect();
    let delta = delta.unwrap_or_else(|| match (sx.first(), sx.last()) {
        (Some(lo), Some(hi)) => 0.01 * (hi - lo),
        _ => 0.0,
    });
    let fitted = lowess_sorted(&sx, &sy, f, iter, delta);
    (sx, fitted)
}

/// A curve through sorted points, read by linear interpolation and constant
/// beyond the ends.
struct Curve {
    x: Vec<f64>,
    y: Vec<f64>,
}

impl Curve {
    /// Points of equal `x` become one, with the mean of their `y`.
    fn new(x: &[f64], y: &[f64]) -> Self {
        let (mut ux, mut uy) = (Vec::new(), Vec::new());
        let mut i = 0;
        while i < x.len() {
            let mut j = i + 1;
            while j < x.len() && x[j] == x[i] {
                j += 1;
            }
            ux.push(x[i]);
            uy.push(y[i..j].iter().sum::<f64>() / (j - i) as f64);
            i = j;
        }
        Self { x: ux, y: uy }
    }

    fn at(&self, v: f64) -> f64 {
        let k = self.x.partition_point(|&a| a <= v);
        if k == 0 {
            return self.y[0];
        }
        if k == self.x.len() {
            return self.y[k - 1];
        }
        let a = (v - self.x[k - 1]) / (self.x[k] - self.x[k - 1]);
        self.y[k - 1] + a * (self.y[k] - self.y[k - 1])
    }
}

// ── least squares ────────────────────────────────────────────────────────

/// One gene's (weighted) least squares, as the QR decomposition of
/// `sqrt(W) X`.
struct Qr {
    p: usize,
    /// `R`, `p × p` row-major, upper triangular.
    r: Vec<f64>,
    /// `Q' sqrt(W) y`, the first `p` entries.
    z: Vec<f64>,
    /// Residual sum of squares.
    rss: f64,
}

impl Qr {
    /// By modified Gram-Schmidt with `y` carried along as a last column, which
    /// is backward stable for least squares (Björck 1967). `None` when a
    /// column is linearly dependent on the earlier ones.
    fn new(columns: &[Vec<f64>], y: &[f64], weights: Option<&[f64]>) -> Option<Self> {
        let p = columns.len();
        let root: Option<Vec<f64>> = weights.map(|w| w.iter().map(|v| v.sqrt()).collect());
        let scaled = |v: &[f64]| -> Vec<f64> {
            match &root {
                Some(s) => v.iter().zip(s).map(|(a, b)| a * b).collect(),
                None => v.to_vec(),
            }
        };
        let mut q: Vec<Vec<f64>> = columns.iter().map(|c| scaled(c)).collect();
        let mut rest = scaled(y);
        let mut r = vec![0.0_f64; p * p];
        let mut z = vec![0.0; p];
        for k in 0..p {
            let length = dot(&q[k], &q[k]).sqrt();
            // Length of the column before the earlier ones were taken out.
            let whole =
                (length * length + (0..k).map(|i| r[i * p + k].powi(2)).sum::<f64>()).sqrt();
            if !length.is_finite() || length <= RANK_TOL * whole {
                return None;
            }
            r[k * p + k] = length;
            let (head, tail) = q.split_at_mut(k + 1);
            let qk = &mut head[k];
            for a in qk.iter_mut() {
                *a /= length;
            }
            for (offset, column) in tail.iter_mut().enumerate() {
                let along = dot(qk, column);
                r[k * p + k + 1 + offset] = along;
                for (a, b) in column.iter_mut().zip(qk.iter()) {
                    *a -= along * b;
                }
            }
            z[k] = dot(qk, &rest);
            for (a, b) in rest.iter_mut().zip(qk.iter()) {
                *a -= z[k] * b;
            }
        }
        let rss = dot(&rest, &rest);
        Some(Self { p, r, z, rss })
    }

    /// The coefficients, solving `R β = z`.
    fn coefficients(&self) -> Vec<f64> {
        let p = self.p;
        let mut beta = vec![0.0; p];
        for i in (0..p).rev() {
            let s: f64 = (i + 1..p).map(|k| self.r[i * p + k] * beta[k]).sum();
            beta[i] = (self.z[i] - s) / self.r[i * p + i];
        }
        beta
    }

    /// `u = R⁻ᵀ c`: then `c'β = u'z` and `c' (X'WX)⁻¹ c = u'u`.
    fn contrast(&self, c: &[f64]) -> Vec<f64> {
        let p = self.p;
        let mut u = vec![0.0; p];
        for i in 0..p {
            let s: f64 = (0..i).map(|k| self.r[k * p + i] * u[k]).sum();
            u[i] = (c[i] - s) / self.r[i * p + i];
        }
        u
    }
}

// ── the F distribution's upper tail ──────────────────────────────────────

/// `P(X > x)` for chi-square `X` on `k` (a whole number of) degrees of
/// freedom: `Q(k/2, x/2)`, from `Q(1/2, h) = erfc(√h)` or `Q(1, h) = e⁻ʰ` by
/// `Q(a + 1, h) = Q(a, h) + hᵃ e⁻ʰ / Γ(a + 1)` (DLMF 8.4.6, 8.4.8, 8.8.6).
fn chi_square_upper(x: f64, k: usize) -> f64 {
    let h = x / 2.0;
    if h <= 0.0 {
        return 1.0;
    }
    let (mut q, mut a) = if k % 2 == 1 {
        (libm::erfc(h.sqrt()), 0.5)
    } else {
        ((-h).exp(), 1.0)
    };
    while a < k as f64 / 2.0 {
        q += (a * h.ln() - h - libm::lgamma(a + 1.0)).exp();
        a += 1.0;
    }
    q.min(1.0)
}

/// `P(F > f)` on `df1` and `df2` degrees of freedom; `df2` may be infinite.
fn f_upper(f: f64, df1: usize, df2: f64) -> f64 {
    if f.is_nan() || df2.is_nan() {
        return f64::NAN;
    }
    let r = df1 as f64;
    if df2.is_infinite() {
        return chi_square_upper(r * f, df1);
    }
    let total = df2 + r * f;
    inc_beta(df2 / 2.0, r / 2.0, df2 / total, r * f / total)
}

// ── the fit ──────────────────────────────────────────────────────────────

/// How the variance's dependence on the mean is handled.
#[derive(Debug, Clone, Copy)]
pub enum Method {
    /// voom: observation weights from the mean-variance trend of the log
    /// counts, smoothed with this lowess span.
    Voom {
        /// Share of the genes in each local fit.
        span: f64,
    },
    /// limma-trend: log CPM with this prior count, and the variance prior
    /// follows mean expression.
    Trend {
        /// Prior count of the log CPM.
        prior_count: f64,
    },
}

/// voom's mean-variance trend, one value per gene.
#[derive(Debug, Clone)]
pub struct VoomTrend {
    /// Average log2 count.
    pub x: Vec<f64>,
    /// Square root of the residual standard deviation.
    pub y: Vec<f64>,
    /// The lowess curve at `x`. A gene with no count in any sample takes no
    /// part in the curve; its value is read from it all the same.
    pub fit: Vec<f64>,
}

/// What [`fit`] found. `log_fc`, `t`, `p_value`, `adj_p_value` and `se` are
/// genes × comparisons, row-major; the other vectors have one value per gene.
#[derive(Debug, Clone)]
pub struct BulkFit {
    /// log2 fold change of each contrast.
    pub log_fc: Vec<f64>,
    /// Moderated t.
    pub t: Vec<f64>,
    /// Two-sided p-value on `df_total` degrees of freedom.
    pub p_value: Vec<f64>,
    /// Benjamini-Hochberg adjusted p-value, over the genes, per comparison.
    pub adj_p_value: Vec<f64>,
    /// Standard error of the log fold change, moderated.
    pub se: Vec<f64>,
    /// Moderated F of all contrasts together.
    pub f: Vec<f64>,
    /// Its p-value, on the contrasts' rank and `df_prior + df_residual`
    /// degrees of freedom, as limma's `F.p.value`.
    pub f_p_value: Vec<f64>,
    /// Benjamini-Hochberg adjusted F p-value.
    pub f_adj_p_value: Vec<f64>,
    /// Mean of the log values over the samples (limma's `AveExpr`).
    pub ave_expr: Vec<f64>,
    /// Moderated residual variance.
    pub s2_post: Vec<f64>,
    /// Prior variance.
    pub s2_prior: Vec<f64>,
    /// Residual degrees of freedom.
    pub df_residual: f64,
    /// The prior's degrees of freedom; may be infinite.
    pub df_prior: f64,
    /// Degrees of freedom of the moderated t.
    pub df_total: f64,
    /// The mean-variance trend, with [`Method::Voom`].
    pub trend: Option<VoomTrend>,
}

/// voom: the log counts per million, their weights and the trend.
fn voom(
    counts: &[f64],
    n: usize,
    g: usize,
    lib: &[f64],
    columns: &[Vec<f64>],
    span: f64,
) -> Result<(Vec<f64>, Vec<f64>, VoomTrend), FitError> {
    let p = columns.len();
    let y: Vec<f64> = (0..n)
        .flat_map(|i| {
            (0..g).map(move |j| ((counts[i * g + j] + 0.5) / (lib[i] + 1.0) * 1e6).log2())
        })
        .collect();
    let log_lib = lib.iter().map(|l| (l + 1.0).log2()).sum::<f64>() / n as f64;
    let offset = log_lib - 1e6_f64.log2();
    // Without weights first: each gene's mean and residual spread.
    let first: Vec<(f64, f64, Vec<f64>)> = (0..g)
        .into_par_iter()
        .map(|j| {
            let yj: Vec<f64> = (0..n).map(|i| y[i * g + j]).collect();
            let qr = Qr::new(columns, &yj, None)?;
            let mean = yj.iter().sum::<f64>() / n as f64;
            let sd = (qr.rss / (n - p) as f64).sqrt();
            Some((mean + offset, sd.sqrt(), qr.coefficients()))
        })
        .collect::<Option<_>>()
        .ok_or_else(|| FitError::Unfit(RANK.into()))?;
    let x: Vec<f64> = first.iter().map(|v| v.0).collect();
    let root_sd: Vec<f64> = first.iter().map(|v| v.1).collect();
    // A gene counted in no sample says nothing about the trend.
    let counted: Vec<usize> = (0..g)
        .filter(|&j| (0..n).any(|i| counts[i * g + j] > 0.0))
        .collect();
    if counted.is_empty() {
        return unfit("every count is zero");
    }
    let (sx, sy): (Vec<f64>, Vec<f64>) = counted.iter().map(|&j| (x[j], root_sd[j])).unzip();
    let (lx, ly) = r_lowess(&sx, &sy, span, 3, None);
    let curve = Curve::new(&lx, &ly);
    // Each observation's weight: the inverse of the variance the trend gives
    // at its fitted count.
    let weights: Vec<f64> = (0..n)
        .flat_map(|i| {
            let (first, curve) = (&first, &curve);
            (0..g).map(move |j| {
                let fitted: f64 = (0..p).map(|k| columns[k][i] * first[j].2[k]).sum();
                let count = fitted.exp2() * 1e-6 * (lib[i] + 1.0);
                curve.at(count.log2()).powi(4).recip()
            })
        })
        .collect();
    if weights.iter().any(|w| !w.is_finite() || *w <= 0.0) {
        return unfit("the mean-variance trend reaches zero, so weights cannot be formed");
    }
    let fit = x.iter().map(|&v| curve.at(v)).collect();
    let trend = VoomTrend { x, y: root_sd, fit };
    Ok((y, weights, trend))
}

/// One gene's part of the result.
struct Gene {
    log_fc: Vec<f64>,
    /// `sqrt(c' (X'WX)⁻¹ c)` per contrast.
    unscaled: Vec<f64>,
    s2: f64,
    /// Sum of squares the independent contrasts explain.
    explained: f64,
}

/// A linear model for each gene, the contrasts `contrasts` (`p × m`,
/// row-major) of its coefficients, and empirical Bayes moderation (Smyth
/// 2004). `lib` is the effective library size.
///
/// # Errors
/// Returns why a fit is impossible: unusable counts, library sizes or
/// shapes, fewer than 3 genes, a design that is not of full rank or leaves no
/// residual degrees of freedom, or a contrast of zeros.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn fit(
    counts: &[f64],
    n: usize,
    g: usize,
    lib: &[f64],
    design: &[f64],
    p: usize,
    contrasts: &[f64],
    m: usize,
    method: Method,
) -> Result<BulkFit, FitError> {
    check_counts(counts, n, g, lib)?;
    check_design(design, n, p)?;
    if g < 3 {
        return unfit(format!("{g} genes: at least 3 are needed"));
    }
    if m == 0 || contrasts.len() != p * m {
        return unfit(format!(
            "the contrasts hold {} values, not {p} coefficients × {m} comparisons",
            contrasts.len()
        ));
    }
    if contrasts.iter().any(|v| !v.is_finite()) {
        return unfit("the contrasts must be finite");
    }
    let contrast: Vec<Vec<f64>> = columns_of(contrasts, p, m);
    if let Some(k) = contrast.iter().position(|c| c.iter().all(|&v| v == 0.0)) {
        return unfit(format!("contrast {k} is all zeros"));
    }
    let columns = columns_of(design, n, p);
    if orthonormal(&columns).1.len() < p {
        return unfit(RANK);
    }
    if n <= p {
        return unfit(format!(
            "no residual degrees of freedom: {n} samples for {p} coefficients"
        ));
    }
    let df = (n - p) as f64;

    let (y, weights, trend) = match method {
        Method::Voom { span } => {
            if !span.is_finite() || span <= 0.0 {
                return unfit("the lowess span must be positive");
            }
            let (y, w, trend) = voom(counts, n, g, lib, &columns, span)?;
            (y, Some(w), Some(trend))
        }
        Method::Trend { prior_count } => (log_cpm(counts, n, g, lib, prior_count)?, None, None),
    };
    if y.iter().any(|v| !v.is_finite()) {
        return unfit("a log value is not finite; use a prior count above zero");
    }

    // The contrasts that carry the F: a set of independent ones.
    let independent = orthonormal(&contrast).1;
    let rank = independent.len();

    let genes: Vec<Gene> = (0..g)
        .into_par_iter()
        .map(|j| {
            let yj: Vec<f64> = (0..n).map(|i| y[i * g + j]).collect();
            let wj: Option<Vec<f64>> = weights
                .as_ref()
                .map(|w| (0..n).map(|i| w[i * g + j]).collect());
            let qr = Qr::new(&columns, &yj, wj.as_deref())?;
            let u: Vec<Vec<f64>> = contrast.iter().map(|c| qr.contrast(c)).collect();
            let chosen: Vec<Vec<f64>> = independent.iter().map(|&k| u[k].clone()).collect();
            let (basis, used) = orthonormal(&chosen);
            if used.len() < rank {
                return None;
            }
            Some(Gene {
                log_fc: u.iter().map(|v| dot(v, &qr.z)).collect(),
                unscaled: u.iter().map(|v| dot(v, v).sqrt()).collect(),
                s2: qr.rss / df,
                explained: basis.iter().map(|q| dot(q, &qr.z).powi(2)).sum(),
            })
        })
        .collect::<Option<_>>()
        .ok_or_else(|| FitError::Unfit(RANK.into()))?;

    let ave_expr: Vec<f64> = (0..g)
        .map(|j| (0..n).map(|i| y[i * g + j]).sum::<f64>() / n as f64)
        .collect();
    let linear = LinearFit {
        coefficients: Vec::new(),
        s2: genes.iter().map(|v| v.s2).collect(),
        unscaled: Vec::new(),
        df,
    };
    let covariate = match method {
        Method::Voom { .. } => None,
        Method::Trend { .. } => Some(ave_expr.as_slice()),
    };
    let moderation = moderate(&linear, covariate);

    let log_fc: Vec<f64> = genes.iter().flat_map(|v| v.log_fc.clone()).collect();
    let se: Vec<f64> = genes
        .iter()
        .zip(&moderation.s2_post)
        .flat_map(|(v, s2)| v.unscaled.iter().map(move |u| u * s2.sqrt()))
        .collect();
    let t: Vec<f64> = log_fc.iter().zip(&se).map(|(b, s)| b / s).collect();
    let p_value: Vec<f64> = t
        .par_iter()
        .map(|&v| t_two_sided(v, moderation.df_total))
        .collect();
    let mut adj_p_value = vec![0.0; g * m];
    for k in 0..m {
        let column: Vec<f64> = (0..g).map(|j| p_value[j * m + k]).collect();
        for (j, v) in p_adjust_bh(&column).into_iter().enumerate() {
            adj_p_value[j * m + k] = v;
        }
    }
    let f: Vec<f64> = genes
        .iter()
        .zip(&moderation.s2_post)
        .map(|(v, s2)| v.explained / rank as f64 / s2)
        .collect();
    let f_df2 = moderation.df_prior + df;
    let f_p_value: Vec<f64> = f.par_iter().map(|&v| f_upper(v, rank, f_df2)).collect();
    let f_adj_p_value = p_adjust_bh(&f_p_value);

    Ok(BulkFit {
        log_fc,
        t,
        p_value,
        adj_p_value,
        se,
        f,
        f_p_value,
        f_adj_p_value,
        ave_expr,
        s2_post: moderation.s2_post,
        s2_prior: moderation.s2_prior,
        df_residual: df,
        df_prior: moderation.df_prior,
        df_total: moderation.df_total,
        trend,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Case {
        x: &'static [f64],
        y: &'static [f64],
        f: f64,
        iter: usize,
        delta: Option<f64>,
        /// R's `lowess(x, y, f, iter, delta)$y`.
        want: &'static [f64],
    }

    #[rustfmt::skip]
    // R's values are kept as R printed them; some happen to be near pi.
    #[allow(
        clippy::unreadable_literal,
        clippy::excessive_precision,
        clippy::approx_constant
    )]
    const R_LOWESS: &[Case] = &[
    // ties
    Case {
        x: &[4.0, 1.0, 2.0, 2.0, 2.0, 3.0, 5.0, 5.0, 6.0, 7.0, 7.0, 7.0, 8.0, 9.0, 10.0, 10.0],
        y: &[3.1000000000000001, 1.2, 2.2000000000000002, 1.8999999999999999, 2.6000000000000001, 9.5, 4.0999999999999996, 3.7999999999999998, 4.4000000000000004, 5.2000000000000002, -3.0, 5.0, 5.9000000000000004, 6.0999999999999996, 7.4000000000000004, 6.7999999999999998],
        f: 0.5,
        iter: 3,
        delta: None,
        want: &[1.3785326488502319, 2.0902370783148707, 2.0902370783148707, 2.0902370783148707, 2.6539148251863107, 3.1000000000000001, 3.8661300092592268, 3.8661300092592268, 4.489560474743814, 5.1201981336231084, 5.1201981336231084, 5.1201981336231084, 5.7097452872588397, 6.3720079400677054, 7.0102090090255729, 7.0102090090255729],
    },
    // ties, R's defaults
    Case {
        x: &[4.0, 1.0, 2.0, 2.0, 2.0, 3.0, 5.0, 5.0, 6.0, 7.0, 7.0, 7.0, 8.0, 9.0, 10.0, 10.0],
        y: &[3.1000000000000001, 1.2, 2.2000000000000002, 1.8999999999999999, 2.6000000000000001, 9.5, 4.0999999999999996, 3.7999999999999998, 4.4000000000000004, 5.2000000000000002, -3.0, 5.0, 5.9000000000000004, 6.0999999999999996, 7.4000000000000004, 6.7999999999999998],
        f: 0.66666666666666663,
        iter: 3,
        delta: None,
        want: &[1.4432795906603366, 2.0606487068628461, 2.0606487068628461, 2.0606487068628461, 2.6811825536773823, 3.2861552839227555, 3.8486759211145336, 3.8486759211145336, 4.4952509284970121, 5.113127267512434, 5.113127267512434, 5.113127267512434, 5.7259361479005113, 6.3752000497035279, 7.0133470145309094, 7.0133470145309094],
    },
    // delta skips points
    Case {
        x: &[0.0, 0.02, 0.070000000000000007, 0.080000000000000002, 0.78000000000000003, 0.80000000000000004, 0.84999999999999998, 0.85999999999999999, 1.5600000000000001, 1.5800000000000001, 1.6299999999999999, 1.6399999999999999, 2.3399999999999999, 2.3599999999999999, 2.4100000000000001, 2.4199999999999999, 3.1200000000000001, 3.1400000000000001, 3.1899999999999999, 3.2000000000000002, 3.8999999999999999, 3.9199999999999999, 3.9700000000000002, 3.98, 4.6799999999999997],
        y: &[-0.20000000000000001, 0.070000000000000007, 0.37, -0.02, 0.80300000000000005, 0.51700000000000002, 0.80100000000000005, 1.0580000000000001, 0.90000000000000002, 1.1000000000000001, 0.79800000000000004, 1.048, 1.018, 0.60399999999999998, 0.76800000000000002, 0.46100000000000002, 0.071999999999999995, 0.30199999999999999, -0.14799999999999999, 0.042000000000000003, -0.88800000000000001, -0.65200000000000002, -0.437, -0.84399999999999997, -0.89900000000000002],
        f: 0.40000000000000002,
        iter: 2,
        delta: Some(0.5),
        want: &[-0.0012122896167179587, 0.01824283155359421, 0.066880634479374645, 0.076608195064530718, 0.75021190585947506, 0.76732611451871524, 0.81011163616681547, 0.81866874049643557, 0.96093950795876582, 0.95964358627679536, 0.95640378207186916, 0.95575582123088387, 0.73025474026368986, 0.7137606631304978, 0.6725254702975173, 0.66427843173092149, 0.10128900473791642, 0.079344056207890881, 0.024481684882827266, 0.013509210617814252, -0.57410158862175587, -0.58730941713865414, -0.62032898843090023, -0.6269329026893492, -1.0824330120235564],
    },
    // no robustifying
    Case {
        x: &[0.0, 0.02, 0.070000000000000007, 0.080000000000000002, 0.78000000000000003, 0.80000000000000004, 0.84999999999999998, 0.85999999999999999, 1.5600000000000001, 1.5800000000000001, 1.6299999999999999, 1.6399999999999999, 2.3399999999999999, 2.3599999999999999, 2.4100000000000001, 2.4199999999999999, 3.1200000000000001, 3.1400000000000001, 3.1899999999999999, 3.2000000000000002, 3.8999999999999999, 3.9199999999999999, 3.9700000000000002, 3.98, 4.6799999999999997],
        y: &[-0.20000000000000001, 0.070000000000000007, 0.37, -0.02, 0.80300000000000005, 0.51700000000000002, 0.80100000000000005, 1.0580000000000001, 0.90000000000000002, 1.1000000000000001, 0.79800000000000004, 1.048, 1.018, 0.60399999999999998, 0.76800000000000002, 0.46100000000000002, 0.071999999999999995, 0.30199999999999999, -0.14799999999999999, 0.042000000000000003, -0.88800000000000001, -0.65200000000000002, -0.437, -0.84399999999999997, -0.89900000000000002],
        f: 0.40000000000000002,
        iter: 0,
        delta: Some(0.0),
        want: &[0.0079865629092525509, 0.027189242583214895, 0.07519901341446325, 0.084805440612093316, 0.74895799842888466, 0.76740775180391196, 0.81664428102681208, 0.81916650458215778, 0.96093946730783031, 0.96229249043460019, 0.95737459218347365, 0.95584151104804438, 0.73862413889072742, 0.73148974890110341, 0.67613024965548252, 0.66835203265145227, 0.10388422894255948, 0.089186874744364944, 0.027266613737349229, 0.015675497580521437, -0.58128249740846227, -0.59449972884049263, -0.62771218482847169, -0.63438111059495328, -1.0893412859442442],
    },
    // window a rounding below a whole number
    Case {
        x: &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0, 40.0, 41.0, 42.0, 43.0, 44.0, 45.0, 46.0, 47.0, 48.0, 49.0, 50.0],
        y: &[0.59999999999999998, 1.514, 2.2320000000000002, 1.8, 2.4359999999999999, 2.149, 2.9460000000000002, 2.4279999999999999, 3.1000000000000001, 3.6619999999999999, 3.117, 3.6640000000000001, 3.306, 4.0419999999999998, 3.4729999999999999, 4.0999999999999996, 4.6230000000000002, 4.0430000000000001, 4.5590000000000002, 4.1719999999999997, 4.883, 4.29, 4.8959999999999999, 5.399, 4.7999999999999998, 5.2990000000000004, 4.8959999999999999, 5.5919999999999996, 4.9850000000000003, 5.577, 6.0679999999999996, 5.4569999999999999, 5.9450000000000003, 5.5309999999999997, 6.2160000000000002, 5.5999999999999996, 6.1829999999999998, 6.6639999999999997, 6.0449999999999999, 6.5250000000000004, 6.1029999999999998, 6.7809999999999997, 6.157, 6.7329999999999997, 7.2080000000000002, 6.5819999999999999, 7.056, 6.6280000000000001, 7.2999999999999998, 6.6710000000000003],
        f: 0.57999999999999996,
        iter: 1,
        delta: Some(0.0),
        want: &[1.5244255275583285, 1.6951698331366192, 1.8647243530779121, 2.0331927448591247, 2.2006391951402535, 2.3671529562501332, 2.5328092871846377, 2.69770110631812, 2.8618763981336408, 3.0253986434687747, 3.1882718312791525, 3.3503313902343863, 3.5111575149805345, 3.6694167306702372, 3.8217707534080438, 3.9575419287889106, 4.0880856831562316, 4.2133309640229841, 4.3343758378143402, 4.4517047646454539, 4.5660108796961216, 4.6773082137394759, 4.7862782847873016, 4.8924354084625419, 4.9954093897469365, 5.0960395704225707, 5.1945891489965703, 5.2915572754932674, 5.3867895383112376, 5.4807873154543705, 5.5729223804257062, 5.6627206009900837, 5.7509316944376776, 5.8377535045852866, 5.9236210041975959, 6.0083268470704789, 6.0894302308324422, 6.1679068514058244, 6.2450874662881306, 6.321584381626117, 6.397648990892665, 6.4733941674554147, 6.5489110790814395, 6.6242342218155512, 6.6994175341699576, 6.7744701355034671, 6.8493274616133757, 6.9239348272534329, 6.9982271816968851, 7.0721740749425548],
    },
    // early stop
    Case {
        x: &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0],
        y: &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 100.0],
        f: 0.5,
        iter: 3,
        delta: None,
        want: &[1.0000000000000016, 2.0000000000000009, 3.0, 3.9999999999999996, 5.0000000000000009, 6.0, 7.0, 8.0000000000000018, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 14.999999999999998, 17.606100153503309, 26.906944108643202, 36.977326702181387, 47.304042099118568, 58.309822393486286],
    },
    ];

    #[test]
    fn lowess_is_r_s() {
        for (k, case) in R_LOWESS.iter().enumerate() {
            let (x, got) = r_lowess(case.x, case.y, case.f, case.iter, case.delta);
            assert!(x.windows(2).all(|w| w[0] <= w[1]));
            for (i, (g, w)) in got.iter().zip(case.want).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-10 * w.abs(),
                    "case {k}, point {i}: {g} against R's {w}"
                );
            }
        }
    }
}

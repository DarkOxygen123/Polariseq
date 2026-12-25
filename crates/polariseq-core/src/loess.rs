//! LOESS with one predictor and local quadratics, as the netlib `loess`
//! library of Cleveland, Grosse and Shyu (1992) computes it with its default
//! surface (`surface = "interpolate"`, `cell = 0.2`, `family = "gaussian"`).
//!
//! That library sits behind R's `loess` and scikit-misc's `skmisc.loess`,
//! which Scanpy's `seurat_v3` gene selection calls. It does not fit a local
//! regression at every point. It splits the range of `x` into cells holding at
//! most `floor(n · span · cell)` points, fits a local quadratic at each cell
//! boundary (the vertices), keeping its value and slope, and joins the
//! vertices with cubic Hermite pieces. [`loess_quadratic`] does the same:
//!
//! - the bounding box is the range of `x` widened by 0.5 % on each side
//!   (`ehg126`);
//! - a cell with more than `fc` points is split at the median point, ties
//!   going with the upper half (`ehg124`, with its 2006 tie fix);
//! - at each vertex the `q = floor(n · span)` nearest points are fitted by
//!   least squares with tricube weights, solved through the pseudo-inverse
//!   that `ehg127` uses (singular values below `100 ε · σ_max` are dropped);
//! - each point's value is the Hermite cubic of its cell (`ehg128`).
//!
//! With one predictor the result does not depend on the order of the input.

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp
)]

use std::fmt;

/// `cell` in loess: cells hold at most `floor(n · span · cell)` points.
const CELL: f64 = 0.2;

/// Why a LOESS fit could not be made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoessError {
    /// `x` and `y` differ in length.
    LengthMismatch,
    /// `floor(n · span)` is zero, or the local fits have no spread in `x`.
    SpanTooSmall,
    /// A value of `x` or `y` is not finite.
    NotFinite,
}

impl fmt::Display for LoessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch => write!(f, "x and y differ in length"),
            Self::SpanTooSmall => write!(f, "span is too small for the number of points"),
            Self::NotFinite => write!(f, "x and y must be finite"),
        }
    }
}

impl std::error::Error for LoessError {}

/// Fitted values of a degree-2 LOESS of `y` on `x`, in the input order.
///
/// # Errors
/// [`LoessError`] when the lengths differ, a value is not finite, or the span
/// leaves no point in a local fit.
pub fn loess_quadratic(x: &[f64], y: &[f64], span: f64) -> Result<Vec<f64>, LoessError> {
    let n = x.len();
    if y.len() != n {
        return Err(LoessError::LengthMismatch);
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    if x.iter().chain(y).any(|v| !v.is_finite()) {
        return Err(LoessError::NotFinite);
    }
    // nf = min(n, floor(n * span + 1e-5)), as loess_workspace sets it.
    let q = ((n as f64 * span + 1e-5).floor() as usize).min(n);
    if q == 0 {
        return Err(LoessError::SpanTooSmall);
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]).then(a.cmp(&b)));
    let xs: Vec<f64> = order.iter().map(|&i| x[i]).collect();
    let ys: Vec<f64> = order.iter().map(|&i| y[i]).collect();

    let fc = (n as f64 * (span * CELL)).floor() as usize;
    let vertices = kd_vertices(&xs, fc);
    let mut fits = Vec::with_capacity(vertices.len());
    for &v in &vertices {
        fits.push(local_quadratic(&xs, &ys, v, q)?);
    }

    let mut out = vec![0.0; n];
    for (i, &z) in x.iter().enumerate() {
        // The cell [v0, v1] holding z; a point on a vertex takes its value.
        let k = vertices
            .partition_point(|&v| v < z)
            .clamp(1, vertices.len() - 1);
        let (v0, v1) = (vertices[k - 1], vertices[k]);
        let ((g0, s0), (g1, s1)) = (fits[k - 1], fits[k]);
        let w = v1 - v0;
        let h = (z - v0) / w;
        let phi0 = (1.0 - h).powi(2) * (1.0 + 2.0 * h);
        let phi1 = h * h * (3.0 - 2.0 * h);
        let psi0 = h * (1.0 - h).powi(2);
        let psi1 = h * h * (h - 1.0);
        out[i] = phi0 * g0 + phi1 * g1 + (psi0 * s0 + psi1 * s1) * w;
    }
    Ok(out)
}

/// The vertices of loess's k-d tree over sorted `xs`: the widened bounding
/// box and every split, in ascending order.
fn kd_vertices(xs: &[f64], fc: usize) -> Vec<f64> {
    let n = xs.len();
    let (lo, hi) = (xs[0], xs[n - 1]);
    let mu = 0.005 * (hi - lo).max(1e-10 * lo.abs().max(hi.abs()) + 1e-30);
    let mut vertices = vec![lo - mu, hi + mu];
    // Limits of the tree's storage: nvmax = ncmax = max(200, n).
    let cap = n.max(200);
    // Cells in the order the Fortran visits them: (l, u, lower, upper), with
    // l > u for an empty cell.
    let mut cells: Vec<(isize, isize, f64, f64)> = vec![(0, n as isize - 1, lo - mu, hi + mu)];
    let mut p = 0;
    while p < cells.len() {
        let (l, u, vlo, vhi) = cells[p];
        p += 1;
        let count = u - l + 1;
        if count <= fc as isize
            || cap < cells.len() + 2
            || (cap as f64) < vertices.len() as f64 + 1.0
        {
            continue;
        }
        let mut m = (l + u) / 2;
        // All ties go with the upper cell: look for the nearest m (m, m+1,
        // m-1, m+2, ...) with x[m] != x[m+1].
        let mut offset: isize = 0;
        loop {
            let at = m + offset;
            if at >= u || at < l {
                break;
            }
            if xs[at as usize] == xs[at as usize + 1] {
                offset = -offset;
                if offset >= 0 {
                    offset += 1;
                }
            } else {
                m = at;
                break;
            }
        }
        let split = xs[m as usize];
        if split == vlo || split == vhi {
            continue;
        }
        cells.push((l, m, vlo, split));
        cells.push((m + 1, u, split, vhi));
        vertices.push(split);
    }
    vertices.sort_by(f64::total_cmp);
    vertices.dedup();
    vertices
}

/// Value and slope at `at` of the tricube-weighted least-squares quadratic
/// over the `q` points of sorted `xs` nearest to it (`ehg127`).
fn local_quadratic(xs: &[f64], ys: &[f64], at: f64, q: usize) -> Result<(f64, f64), LoessError> {
    let n = xs.len();
    // The q nearest points form a window of the sorted values.
    let mut a = xs.partition_point(|&v| v < at);
    let mut b = a;
    while b - a < q {
        let left = (a > 0).then(|| at - xs[a - 1]);
        let right = (b < n).then(|| xs[b] - at);
        match (left, right) {
            (Some(l), Some(r)) if l <= r => a -= 1,
            (Some(_), None) => a -= 1,
            _ => b += 1,
        }
    }
    let rho = xs[a..b]
        .iter()
        .map(|&v| (v - at) * (v - at))
        .fold(0.0_f64, f64::max);
    if rho <= 0.0 {
        return Err(LoessError::SpanTooSmall);
    }
    // Rows w·[1, d, d²] and w·y, with w the square root of the tricube weight.
    let mut design: Vec<[f64; 3]> = Vec::with_capacity(q);
    let mut eta: Vec<f64> = Vec::with_capacity(q);
    for (&xv, &yv) in xs[a..b].iter().zip(&ys[a..b]) {
        let d = xv - at;
        let r = ((d * d) / rho).sqrt();
        let w = (1.0 - r * r * r).powi(3).sqrt();
        design.push([w, w * d, w * d * d]);
        eta.push(w * yv);
    }
    let coef = least_squares_pinv(&mut design, &mut eta);
    Ok((coef[0], coef[1]))
}

/// Least squares of `eta` on the three columns of `design`, as `ehg127`
/// solves it: columns scaled to unit length, Householder QR, then the
/// pseudo-inverse of `R` from its singular values, dropping those at or below
/// `100 ε · σ_max`. Both inputs are overwritten.
fn least_squares_pinv(design: &mut [[f64; 3]], eta: &mut [f64]) -> [f64; 3] {
    let rows = design.len();
    let mut norms = [1.0_f64; 3];
    for (j, norm) in norms.iter_mut().enumerate() {
        let s = design.iter().map(|r| r[j] * r[j]).sum::<f64>().sqrt();
        if s > 0.0 {
            for r in design.iter_mut() {
                r[j] /= s;
            }
            *norm = s;
        }
    }
    // Householder QR; eta becomes Q^T eta.
    let k = 3.min(rows);
    for j in 0..k {
        let alpha = design[j..].iter().map(|r| r[j] * r[j]).sum::<f64>().sqrt();
        if alpha == 0.0 {
            continue;
        }
        let alpha = if design[j][j] > 0.0 { -alpha } else { alpha };
        let mut v: Vec<f64> = design[j..].iter().map(|r| r[j]).collect();
        v[0] -= alpha;
        let vv: f64 = v.iter().map(|t| t * t).sum();
        if vv == 0.0 {
            continue;
        }
        for c in j..3 {
            let dot: f64 = v.iter().zip(&design[j..]).map(|(a, r)| a * r[c]).sum();
            let f = 2.0 * dot / vv;
            for (a, r) in v.iter().zip(design[j..].iter_mut()) {
                r[c] -= f * a;
            }
        }
        let dot: f64 = v.iter().zip(&eta[j..]).map(|(a, e)| a * e).sum();
        let f = 2.0 * dot / vv;
        for (a, e) in v.iter().zip(eta[j..].iter_mut()) {
            *e -= f * a;
        }
    }
    // R (upper triangular, k × 3) and c = the first k entries of Q^T eta.
    let mut r = [[0.0_f64; 3]; 3];
    let mut c = [0.0_f64; 3];
    for i in 0..k {
        for j in i..3 {
            r[i][j] = design[i][j];
        }
        c[i] = eta[i];
    }
    // One-sided Jacobi SVD of R: rotate columns until orthogonal.
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..60 {
        let mut rotated = false;
        for p in 0..3 {
            for qq in p + 1..3 {
                let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
                for row in &r {
                    alpha += row[p] * row[p];
                    beta += row[qq] * row[qq];
                    gamma += row[p] * row[qq];
                }
                if gamma.abs() <= f64::EPSILON * (alpha * beta).sqrt() || gamma == 0.0 {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let t = if zeta == 0.0 { 1.0 } else { t };
                let cs = 1.0 / (1.0 + t * t).sqrt();
                let sn = cs * t;
                for row in &mut r {
                    let (a, b) = (row[p], row[qq]);
                    row[p] = cs * a - sn * b;
                    row[qq] = sn * a + cs * b;
                }
                for row in &mut v {
                    let (a, b) = (row[p], row[qq]);
                    row[p] = cs * a - sn * b;
                    row[qq] = sn * a + cs * b;
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let sigma: [f64; 3] =
        std::array::from_fn(|j| r.iter().map(|row| row[j] * row[j]).sum::<f64>().sqrt());
    let tol = sigma.iter().fold(0.0_f64, |a, &s| a.max(s)) * (100.0 * f64::EPSILON);
    let mut beta = [0.0_f64; 3];
    for j in 0..3 {
        if sigma[j] > tol {
            // u_j = R v_j / σ_j, already held in column j of the rotated R.
            let uc: f64 = (0..3).map(|i| r[i][j] * c[i]).sum::<f64>() / (sigma[j] * sigma[j]);
            for i in 0..3 {
                beta[i] += v[i][j] * uc;
            }
        }
    }
    for (b, n) in beta.iter_mut().zip(norms) {
        *b /= n;
    }
    beta
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;

    #[test]
    fn reproduces_a_quadratic_exactly() {
        let x: Vec<f64> = (0..400).map(|i| f64::from(i) * 0.05 - 7.0).collect();
        let y: Vec<f64> = x.iter().map(|&v| 0.3 * v * v - 1.2 * v + 4.0).collect();
        let fit = loess_quadratic(&x, &y, 0.3).unwrap();
        for (f, t) in fit.iter().zip(&y) {
            assert!((f - t).abs() < 1e-9, "{f} vs {t}");
        }
    }

    #[test]
    fn does_not_depend_on_input_order() {
        let x: Vec<f64> = (0..997)
            .map(|i| (f64::from(i) * 0.731).sin() * 3.0)
            .collect();
        let y: Vec<f64> = x.iter().map(|&v| v.cos() + 0.1 * v).collect();
        let a = loess_quadratic(&x, &y, 0.3).unwrap();
        let rev_x: Vec<f64> = x.iter().rev().copied().collect();
        let rev_y: Vec<f64> = y.iter().rev().copied().collect();
        let b = loess_quadratic(&rev_x, &rev_y, 0.3).unwrap();
        for (p, q) in a.iter().zip(b.iter().rev()) {
            assert!((p - q).abs() < 1e-12);
        }
    }

    #[test]
    fn ties_go_with_the_upper_cell() {
        // Many equal values: the tree must still split and the fit stay finite.
        let mut x = vec![1.0; 120];
        x.extend((0..480).map(|i| 1.0 + f64::from(i) / 100.0));
        let y: Vec<f64> = x.iter().map(|&v| v * v).collect();
        let fit = loess_quadratic(&x, &y, 0.3).unwrap();
        assert!(fit.iter().all(|v| v.is_finite()));
        let verts = {
            let mut xs = x.clone();
            xs.sort_by(f64::total_cmp);
            kd_vertices(&xs, (600.0 * 0.06_f64).floor() as usize)
        };
        assert!(verts.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn rejects_bad_input() {
        assert_eq!(
            loess_quadratic(&[1.0], &[1.0, 2.0], 0.3),
            Err(LoessError::LengthMismatch)
        );
        assert_eq!(
            loess_quadratic(&[1.0, 2.0], &[1.0, 2.0], 0.3),
            Err(LoessError::SpanTooSmall)
        );
        assert_eq!(
            loess_quadratic(&[1.0, f64::NAN, 3.0], &[1.0, 2.0, 3.0], 1.0),
            Err(LoessError::NotFinite)
        );
    }
}

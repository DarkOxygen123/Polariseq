//! Analytic Pearson residuals (Lause, Berens & Kobak 2021, Genome Biology),
//! computed as Scanpy's `experimental.pp` functions compute them.
//!
//! For a count `x` of gene `j` in cell `i`, the expected count is
//! `mu = gene_sum[j] * cell_total[i] / total` and the residual is
//! `(x - mu) / sqrt(mu + mu^2 / theta)`, clipped to `[-clip, clip]`.
//!
//! Gene selection ranks genes by the variance of the residuals within each
//! batch. The dense residual matrix is never built. A zero count's residual
//! depends only on the cell's total, so the sums over an all-zero matrix come
//! from genes x distinct totals, and each stored count then adds the
//! difference between its residual and the zero's. Two passes over the counts
//! are needed: one for the gene sums and cell totals, one for the stored
//! counts.
//!
//! Where a gene or a cell has no counts, `mu` is zero and the residual is
//! taken as zero.

use std::collections::BTreeMap;
use std::sync::Mutex;

use rayon::prelude::*;

use crate::hvg_v3::{mean_var, BatchMoments, BatchRanking, Ranked};
use crate::rowblocks::RowBlocks;
use crate::rsvd::CsrRef;

/// A source gene that takes no part.
pub const NOT_KEPT: u32 = u32::MAX;

/// What one pass calls on every block: the block's first row and its rows.
pub type Visit<'a> = dyn Fn(usize, CsrRef<'_>) + Sync + 'a;

/// Which rows and genes of the source take part.
#[derive(Debug, Clone, Copy)]
pub struct Selection<'a> {
    /// The batch of each source row; `n_batches` or more means the row is out.
    pub batch: &'a [u32],
    /// Number of batches.
    pub n_batches: usize,
    /// Each source gene's position among the kept genes, or [`NOT_KEPT`].
    pub place: &'a [u32],
    /// Number of kept genes.
    pub n_genes: usize,
}

/// The settings of the residuals.
#[derive(Debug, Clone, Copy)]
pub struct Residuals {
    /// Negative binomial overdispersion, above zero (infinity is Poisson).
    pub theta: f64,
    /// Largest absolute residual; `None` is the square root of the number of
    /// cells (of the batch, when selecting genes).
    pub clip: Option<f64>,
}

#[inline]
fn residual(x: f64, mu: f64, theta: f64, clip: f64) -> f64 {
    if mu > 0.0 {
        ((x - mu) / (mu + mu * mu / theta).sqrt()).clamp(-clip, clip)
    } else {
        0.0
    }
}

/// Apply each block's partial result in row order, whatever order the blocks
/// arrive in, so sums do not depend on the thread count.
fn pass<P, A, E>(
    scan: &mut impl FnMut(&Visit<'_>) -> Result<(), E>,
    part: impl Fn(usize, CsrRef<'_>) -> P + Sync,
    acc: A,
    apply: impl Fn(&mut A, P) + Sync,
) -> Result<A, E>
where
    P: Send,
    A: Send,
{
    struct State<P, A> {
        next: usize,
        waiting: BTreeMap<usize, (usize, P)>,
        acc: A,
    }
    let state = Mutex::new(State {
        next: 0,
        waiting: BTreeMap::new(),
        acc,
    });
    scan(&|off, blk| {
        let rows = blk.n_rows;
        if rows == 0 {
            return;
        }
        let p = part(off, blk);
        let mut s = state.lock().expect("a pass over the counts panicked");
        s.waiting.insert(off, (rows, p));
        loop {
            let next = s.next;
            let Some((rows, p)) = s.waiting.remove(&next) else {
                break;
            };
            s.next += rows;
            apply(&mut s.acc, p);
        }
    })?;
    let s = state.into_inner().expect("a pass over the counts panicked");
    Ok(s.acc)
}

/// The first pass: each batch's gene sums, and each row's total over the kept
/// genes.
struct Sums {
    moments: BatchMoments,
    /// One per source row, in row order (zero for rows that are out).
    totals: Vec<f64>,
    /// Whether every kept count is a non-negative integer.
    integers: bool,
}

struct SumsPart {
    sums: Vec<(u32, u64, Vec<f64>, Vec<f64>)>,
    totals: Vec<f64>,
    integers: bool,
}

#[allow(clippy::many_single_char_names)]
fn first_pass<E>(
    scan: &mut impl FnMut(&Visit<'_>) -> Result<(), E>,
    sel: Selection<'_>,
) -> Result<Sums, E> {
    let g = sel.n_genes;
    pass(
        scan,
        |off, blk| {
            let mut part = SumsPart {
                sums: Vec::new(),
                totals: vec![0.0; blk.n_rows],
                integers: true,
            };
            for i in 0..blk.n_rows {
                let b = sel.batch[off + i];
                if b as usize >= sel.n_batches {
                    continue;
                }
                let k = part.sums.iter().position(|p| p.0 == b).unwrap_or_else(|| {
                    part.sums.push((b, 0, vec![0.0; g], vec![0.0; g]));
                    part.sums.len() - 1
                });
                let (_, cells, sum, sumsq) = &mut part.sums[k];
                *cells += 1;
                let (lo, hi) = (blk.indptr[i] as usize, blk.indptr[i + 1] as usize);
                for (&c, &x) in blk.indices[lo..hi].iter().zip(&blk.data[lo..hi]) {
                    let j = sel.place[c as usize];
                    if j == NOT_KEPT {
                        continue;
                    }
                    part.integers &= x >= 0.0 && x.fract() == 0.0;
                    let x = f64::from(x);
                    part.totals[i] += x;
                    sum[j as usize] += x;
                    sumsq[j as usize] += x * x;
                }
            }
            part
        },
        Sums {
            moments: BatchMoments::zeros(sel.n_batches, g),
            totals: Vec::with_capacity(sel.batch.len()),
            integers: true,
        },
        |acc, part| {
            for (b, cells, sum, sumsq) in part.sums {
                let base = b as usize * g;
                acc.moments.cells[b as usize] += cells;
                for (a, v) in acc.moments.sum[base..base + g].iter_mut().zip(sum) {
                    *a += v;
                }
                for (a, v) in acc.moments.sumsq[base..base + g].iter_mut().zip(sumsq) {
                    *a += v;
                }
            }
            acc.totals.extend(part.totals);
            acc.integers &= part.integers;
        },
    )
}

/// What a residual depends on, once the first pass is done.
struct Model<'a> {
    /// Gene sums, `n_batches x n_genes`.
    gene_sum: &'a [f64],
    /// Each source row's total.
    totals: &'a [f64],
    /// Each batch's total count.
    grand: &'a [f64],
    /// Each batch's clip.
    clip: &'a [f64],
    theta: f64,
}

/// Sums of `r` and `r^2` per batch and gene as if every count were zero, from
/// each batch's distinct cell totals (as bits) and how many cells have each.
#[allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
fn zero_sums(
    model: &Model<'_>,
    sel: Selection<'_>,
    distinct: &[BTreeMap<u64, u64>],
) -> (Vec<f64>, Vec<f64>) {
    let g = sel.n_genes;
    let mut sum_r = vec![0.0_f64; sel.n_batches * g];
    let mut sum_r2 = vec![0.0_f64; sel.n_batches * g];
    for (b, totals) in distinct.iter().enumerate() {
        let cells: Vec<(f64, f64)> = totals
            .iter()
            .map(|(&t, &k)| (f64::from_bits(t), k as f64))
            .collect();
        let base = b * g;
        sum_r[base..base + g]
            .par_iter_mut()
            .zip(sum_r2[base..base + g].par_iter_mut())
            .enumerate()
            .for_each(|(j, (s, q))| {
                let gene = model.gene_sum[base + j];
                for &(t, k) in &cells {
                    let mu = gene * t / model.grand[b];
                    let r = residual(0.0, mu, model.theta, model.clip[b]);
                    *s += k * r;
                    *q += k * r * r;
                }
            });
    }
    (sum_r, sum_r2)
}

/// The second pass: replace each stored count's zero residual with its own.
#[allow(clippy::many_single_char_names)]
fn add_stored<E>(
    scan: &mut impl FnMut(&Visit<'_>) -> Result<(), E>,
    model: &Model<'_>,
    sel: Selection<'_>,
    zero: (Vec<f64>, Vec<f64>),
) -> Result<(Vec<f64>, Vec<f64>), E> {
    let g = sel.n_genes;
    pass(
        scan,
        |off, blk| {
            let mut part: Vec<(u32, Vec<f64>, Vec<f64>)> = Vec::new();
            for i in 0..blk.n_rows {
                let b = sel.batch[off + i];
                if b as usize >= sel.n_batches {
                    continue;
                }
                let k = part.iter().position(|p| p.0 == b).unwrap_or_else(|| {
                    part.push((b, vec![0.0; g], vec![0.0; g]));
                    part.len() - 1
                });
                let (_, s, q) = &mut part[k];
                let b = b as usize;
                let t = model.totals[off + i];
                let (lo, hi) = (blk.indptr[i] as usize, blk.indptr[i + 1] as usize);
                for (&c, &x) in blk.indices[lo..hi].iter().zip(&blk.data[lo..hi]) {
                    let j = sel.place[c as usize];
                    if j == NOT_KEPT || x == 0.0 {
                        continue;
                    }
                    let j = j as usize;
                    let mu = model.gene_sum[b * g + j] * t / model.grand[b];
                    let r = residual(f64::from(x), mu, model.theta, model.clip[b]);
                    let r0 = residual(0.0, mu, model.theta, model.clip[b]);
                    s[j] += r - r0;
                    q[j] += r * r - r0 * r0;
                }
            }
            part
        },
        zero,
        |(sum_r, sum_r2), part| {
            for (b, s, q) in part {
                let base = b as usize * g;
                for (a, v) in sum_r[base..base + g].iter_mut().zip(s) {
                    *a += v;
                }
                for (a, v) in sum_r2[base..base + g].iter_mut().zip(q) {
                    *a += v;
                }
            }
        },
    )
}

/// Residual variances of every kept gene, batch by batch, and the selection.
#[derive(Debug, Clone)]
pub struct HvgPearson {
    /// The selected genes.
    pub mask: Vec<bool>,
    /// Each gene's mean count over every cell with a batch.
    pub means: Vec<f64>,
    /// Its sample variance (`n - 1`).
    pub variances: Vec<f64>,
    /// The population variance of its residuals, averaged over batches.
    pub residual_variances: Vec<f64>,
    /// Median rank over the batches where it made the top (NaN if none).
    pub rank: Vec<f32>,
    /// Number of batches in which it made the top.
    pub nbatches: Vec<u32>,
    /// Number of selected genes.
    pub n_hvg: usize,
    /// Whether every kept count is a non-negative integer.
    pub integers: bool,
}

/// Highly variable genes by the variance of their analytic Pearson residuals
/// (Scanpy's `flavor="pearson_residuals"`). `scan` is called twice, and must
/// call its argument once on every block of the `sel.batch.len()` source rows,
/// in any order.
///
/// # Errors
/// As `scan` does.
///
/// # Panics
/// Panics if the blocks do not cover every row.
#[allow(clippy::cast_precision_loss)]
pub fn hvg_pearson<E>(
    mut scan: impl FnMut(&Visit<'_>) -> Result<(), E>,
    sel: Selection<'_>,
    set: Residuals,
    n_top_genes: usize,
) -> Result<HvgPearson, E> {
    let g = sel.n_genes;
    let first = first_pass(&mut scan, sel)?;
    let Sums {
        moments,
        totals,
        integers,
    } = first;
    assert_eq!(totals.len(), sel.batch.len(), "one total per row");

    // Per batch: the clip, the total count, and the cells' distinct totals.
    let clip: Vec<f64> = moments
        .cells
        .iter()
        .map(|&n| set.clip.unwrap_or_else(|| (n as f64).sqrt()))
        .collect();
    let mut distinct: Vec<BTreeMap<u64, u64>> = vec![BTreeMap::new(); sel.n_batches];
    for (&b, &t) in sel.batch.iter().zip(&totals) {
        if (b as usize) < sel.n_batches {
            *distinct[b as usize].entry(t.to_bits()).or_insert(0) += 1;
        }
    }
    let grand: Vec<f64> = (0..sel.n_batches)
        .map(|b| moments.sum[b * g..(b + 1) * g].iter().sum())
        .collect();

    let model = Model {
        gene_sum: &moments.sum,
        totals: &totals,
        grand: &grand,
        clip: &clip,
        theta: set.theta,
    };
    let zero = zero_sums(&model, sel, &distinct);
    let (sum_r, sum_r2) = add_stored(&mut scan, &model, sel, zero)?;

    let mut ranking = BatchRanking::new(g, n_top_genes);
    let mut var_sum = vec![0.0_f64; g];
    let mut present = 0_usize;
    for (b, &n_cells) in moments.cells.iter().enumerate() {
        if n_cells == 0 {
            continue;
        }
        present += 1;
        let n = n_cells as f64;
        let base = b * g;
        let var: Vec<f64> = (0..g)
            .map(|j| {
                let mean = sum_r[base + j] / n;
                (sum_r2[base + j] / n - mean * mean).max(0.0)
            })
            .collect();
        for (s, v) in var_sum.iter_mut().zip(&var) {
            *s += v;
        }
        ranking.add_batch(&var);
    }
    let residual_variances = var_sum.iter().map(|s| s / present.max(1) as f64).collect();

    let cells: u64 = moments.cells.iter().sum();
    let (means, variances) = (0..g)
        .map(|j| {
            let (mut sum, mut sumsq) = (0.0, 0.0);
            for b in 0..sel.n_batches {
                sum += moments.sum[b * g + j];
                sumsq += moments.sumsq[b * g + j];
            }
            mean_var(cells, sum, sumsq)
        })
        .unzip();

    // Scanpy orders by the number of batches first.
    let Ranked {
        mask,
        rank,
        nbatches,
        n_hvg,
    } = ranking.finish(true);
    Ok(HvgPearson {
        mask,
        means,
        variances,
        residual_variances,
        rank,
        nbatches,
        n_hvg,
        integers,
    })
}

/// The clipped residuals of every count of `src` as a dense row-major matrix
/// (cells x genes), with the sums taken over `src` itself. Also says whether
/// every count is a non-negative integer.
///
/// # Panics
/// Panics if the blocks of `src` do not cover every row.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn pearson_residuals(src: &dyn RowBlocks, set: Residuals) -> (Vec<f32>, bool) {
    // Rows per block, so that the blocks in flight stay small beside the result.
    const ROWS: usize = 1_024;
    let (n, g) = (src.n_rows(), src.n_cols());
    let batch = vec![0_u32; n];
    let place: Vec<u32> = (0..g as u32).collect();
    let sel = Selection {
        batch: &batch,
        n_batches: 1,
        place: &place,
        n_genes: g,
    };
    let mut scan = |visit: &Visit<'_>| -> Result<(), std::convert::Infallible> {
        src.for_each_block(ROWS, visit);
        Ok(())
    };
    let Sums {
        moments,
        totals,
        integers,
    } = match first_pass(&mut scan, sel) {
        Ok(s) => s,
        Err(never) => match never {},
    };
    assert_eq!(totals.len(), n, "one total per row");
    let grand: f64 = moments.sum.iter().sum();
    let clip = set.clip.unwrap_or_else(|| (n as f64).sqrt());

    let out = Mutex::new(vec![0.0_f32; n * g]);
    src.for_each_block(ROWS, &|off, blk| {
        let mut local = vec![0.0_f32; blk.n_rows * g];
        let mut row = vec![0.0_f64; g];
        for (i, dense) in local.chunks_exact_mut(g.max(1)).enumerate() {
            let t = totals[off + i];
            row.fill(0.0);
            let (lo, hi) = (blk.indptr[i] as usize, blk.indptr[i + 1] as usize);
            for (&c, &x) in blk.indices[lo..hi].iter().zip(&blk.data[lo..hi]) {
                row[c as usize] += f64::from(x);
            }
            for ((v, &x), &gene) in dense.iter_mut().zip(&row).zip(&moments.sum) {
                *v = residual(x, gene * t / grand, set.theta, clip) as f32;
            }
        }
        let at = off * g;
        out.lock().expect("a residual block panicked")[at..at + local.len()]
            .copy_from_slice(&local);
    });
    (
        out.into_inner().expect("a residual block panicked"),
        integers,
    )
}

#[cfg(test)]
#[allow(clippy::float_cmp, clippy::cast_precision_loss)]
mod tests {
    use super::*;
    use crate::matrix::CsrMatrix;

    const N: usize = 3_000;
    const G: usize = 40;

    /// Counts with gene 0 never seen, gene 1 absent from batch 1, row 5 empty
    /// and many repeated cell totals.
    fn toy() -> (CsrMatrix, Vec<f32>, Vec<u32>) {
        let batch: Vec<u32> = (0..N).map(|i| (i % 3) as u32).collect();
        let mut dense = vec![0.0_f32; N * G];
        let mut s = 12_345_u64;
        for i in 0..N {
            for j in 1..G {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let u = (s >> 33) as f64 / f64::from(1_u32 << 31);
                if i != 5 && !(j == 1 && batch[i] == 1) && u < 0.4 {
                    dense[i * G + j] = (u * u * j as f64 * 8.0).floor() as f32;
                }
            }
        }
        (CsrMatrix::from_dense_row_major(&dense, N, G), dense, batch)
    }

    /// The residuals of the given rows over the given genes, from the formula.
    fn brute(dense: &[f32], rows: &[usize], genes: &[usize], set: Residuals) -> Vec<Vec<f64>> {
        let total: Vec<f64> = rows
            .iter()
            .map(|&i| genes.iter().map(|&j| f64::from(dense[i * G + j])).sum())
            .collect();
        let gene: Vec<f64> = genes
            .iter()
            .map(|&j| rows.iter().map(|&i| f64::from(dense[i * G + j])).sum())
            .collect();
        let grand: f64 = gene.iter().sum();
        let clip = set.clip.unwrap_or((rows.len() as f64).sqrt());
        genes
            .iter()
            .zip(&gene)
            .map(|(&j, &sum)| {
                rows.iter()
                    .zip(&total)
                    .map(|(&i, &t)| {
                        residual(
                            f64::from(dense[i * G + j]),
                            sum * t / grand,
                            set.theta,
                            clip,
                        )
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn streamed_variances_match_the_dense_formula() {
        let (m, dense, batch) = toy();
        // Every third gene left out, so the totals are over the kept genes.
        let genes: Vec<usize> = (0..G).filter(|j| j % 3 != 2).collect();
        let mut place = vec![NOT_KEPT; G];
        for (t, &j) in genes.iter().enumerate() {
            place[j] = t as u32;
        }
        let sel = Selection {
            batch: &batch,
            n_batches: 3,
            place: &place,
            n_genes: genes.len(),
        };
        for set in [
            Residuals {
                theta: 100.0,
                clip: None,
            },
            Residuals {
                theta: 2.0,
                clip: Some(1.5),
            },
            Residuals {
                theta: f64::INFINITY,
                clip: Some(f64::INFINITY),
            },
        ] {
            let got = hvg_pearson(
                |visit: &Visit<'_>| -> Result<(), ()> {
                    m.for_each_block(256, visit);
                    Ok(())
                },
                sel,
                set,
                10,
            )
            .unwrap();
            let mut want = vec![0.0_f64; genes.len()];
            for b in 0..3 {
                let rows: Vec<usize> = (0..N).filter(|&i| batch[i] == b).collect();
                for (w, r) in want.iter_mut().zip(brute(&dense, &rows, &genes, set)) {
                    let mean = r.iter().sum::<f64>() / r.len() as f64;
                    *w += r.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / r.len() as f64 / 3.0;
                }
            }
            for (j, (a, w)) in got.residual_variances.iter().zip(&want).enumerate() {
                assert!((a - w).abs() <= 1e-11 * w.abs(), "gene {j}: {a} vs {w}");
            }
            assert_eq!(got.n_hvg, 10);
            assert!(got.integers);
        }
    }

    #[test]
    fn stored_zeros_change_nothing() {
        let (m, dense, batch) = toy();
        let all = CsrMatrix {
            data: dense.clone(),
            indices: (0..N).flat_map(|_| 0..G as u32).collect(),
            indptr: (0..=N).map(|i| (i * G) as u32).collect(),
            nrows: N,
            ncols: G,
        };
        let place: Vec<u32> = (0..G as u32).collect();
        let sel = Selection {
            batch: &batch,
            n_batches: 3,
            place: &place,
            n_genes: G,
        };
        let set = Residuals {
            theta: 100.0,
            clip: None,
        };
        let run = |m: &CsrMatrix| {
            hvg_pearson(
                |visit: &Visit<'_>| -> Result<(), ()> {
                    m.for_each_block(512, visit);
                    Ok(())
                },
                sel,
                set,
                10,
            )
            .unwrap()
        };
        assert_eq!(run(&m).residual_variances, run(&all).residual_variances);
    }

    #[test]
    fn dense_residuals_match_the_formula() {
        let (m, dense, _) = toy();
        let set = Residuals {
            theta: 10.0,
            clip: None,
        };
        let (got, integers) = pearson_residuals(&m, set);
        assert!(integers);
        let rows: Vec<usize> = (0..N).collect();
        let genes: Vec<usize> = (0..G).collect();
        for (j, col) in brute(&dense, &rows, &genes, set).iter().enumerate() {
            for (i, &w) in col.iter().enumerate() {
                assert_eq!(got[i * G + j], w as f32, "cell {i} gene {j}");
            }
        }
    }
}

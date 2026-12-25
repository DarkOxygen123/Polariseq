//! Seurat v3 gene selection over the raw counts, wherever they are held: the
//! in-memory matrix while it is still raw, the on-disk store's raw counts, or
//! the source files of an in-memory analysis already normalized.

use numpy::{IntoPyArray, PyReadonlyArray1};
use polariseq_core::hvg_v3::{
    batch_moments_blocks, hvg_seurat_v3 as select, seurat_v3_curves, BatchMoments,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::disk::PyDiskMatrix;
use crate::sparse::PySparseMatrix;

/// Where the counts are read and which of their genes are kept.
enum Source<'a> {
    Matrix(&'a Bound<'a, PyAny>),
    Files {
        paths: Vec<String>,
        maps: Vec<Vec<u32>>,
        n_cols: usize,
    },
}

/// Batch moments of the counts in the source's own gene space, each count
/// capped at `cap` (in that space) when given, with Welford moments when
/// `welford` is set.
fn moments(
    py: Python<'_>,
    src: &Source<'_>,
    batch: &[u32],
    n_batches: usize,
    cap: Option<&[f64]>,
    welford: bool,
    block_rows: usize,
) -> PyResult<BatchMoments> {
    match src {
        Source::Matrix(m) => {
            if let Ok(s) = m.cast::<PySparseMatrix>() {
                let s = s.borrow();
                let inner = &s.inner;
                if inner.nrows != batch.len() {
                    return Err(PyValueError::new_err(format!(
                        "{} batches for {} rows",
                        batch.len(),
                        inner.nrows
                    )));
                }
                return Ok(
                    py.detach(|| batch_moments_blocks(inner, batch, n_batches, cap, welford))
                );
            }
            if let Ok(d) = m.cast::<PyDiskMatrix>() {
                let d = d.borrow();
                let dm: &PyDiskMatrix = &d;
                return py
                    .detach(|| {
                        dm.raw_view(|v| {
                            if v.n_rows() == batch.len() {
                                Ok(batch_moments_blocks(v, batch, n_batches, cap, welford))
                            } else {
                                Err(format!("{} batches for {} rows", batch.len(), v.n_rows()))
                            }
                        })
                    })
                    .map_err(PyValueError::new_err);
            }
            Err(PyTypeError::new_err(
                "the counts come from a SparseMatrix, a DiskMatrix or a list of files",
            ))
        }
        Source::Files {
            paths,
            maps,
            n_cols,
        } => py
            .detach(|| {
                polariseq_io::merge::batch_moments(
                    paths, maps, *n_cols, batch, n_batches, cap, welford, block_rows,
                )
            })
            .map_err(|e| PyValueError::new_err(e.to_string())),
    }
}

/// Highly variable genes by Seurat v3's normalized variance (Scanpy's
/// `flavor="seurat_v3"`, or `"seurat_v3_paper"` with `paper=True`), from raw
/// counts in two passes. `batch[i]` is the batch of the source's row `i`
/// (rows with a batch of `n_batches` or more take no part). With
/// `welford`, each batch's mean and variance come from Welford's update in
/// row order, as Scanpy computes them whenever a batch key is given. For files,
/// `cols` names the kept genes in the files' gene space. Returns `mask`,
/// `means`, `variances`, `variances_norm`, `highly_variable_rank` and
/// `highly_variable_nbatches`, one entry per kept gene.
#[pyfunction]
#[pyo3(signature = (source, batch, n_batches, n_top_genes, *, span=0.3, paper=false, welford=false, cols=None, gene_maps=None, n_cols=None, block_rows=16_384))]
#[allow(clippy::too_many_arguments)]
pub fn hvg_seurat_v3<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    batch: PyReadonlyArray1<'py, u32>,
    n_batches: usize,
    n_top_genes: usize,
    span: f64,
    paper: bool,
    welford: bool,
    cols: Option<PyReadonlyArray1<'py, u32>>,
    gene_maps: Option<Vec<PyReadonlyArray1<'py, u32>>>,
    n_cols: Option<usize>,
    block_rows: usize,
) -> PyResult<Bound<'py, PyDict>> {
    if !(span > 0.0 && span.is_finite()) {
        return Err(PyValueError::new_err("span must be a positive number"));
    }
    let batch = batch.as_slice()?;
    let src = if let Ok(paths) = source.extract::<Vec<String>>() {
        let maps: Vec<Vec<u32>> = gene_maps
            .ok_or_else(|| PyValueError::new_err("reading files needs gene_maps"))?
            .iter()
            .map(|m| m.as_slice().map(<[u32]>::to_vec))
            .collect::<Result<_, _>>()?;
        let n_cols = n_cols.ok_or_else(|| PyValueError::new_err("reading files needs n_cols"))?;
        Source::Files {
            paths,
            maps,
            n_cols,
        }
    } else {
        Source::Matrix(source)
    };
    let cols: Option<Vec<u32>> = cols
        .map(|c| c.as_slice().map(<[u32]>::to_vec))
        .transpose()?;
    let full = moments(py, &src, batch, n_batches, None, welford, block_rows)?;
    if let Some(c) = &cols {
        if let Some(&bad) = c.iter().find(|&&j| j as usize >= full.n_genes) {
            return Err(PyValueError::new_err(format!(
                "gene {bad} is outside the source's {} genes",
                full.n_genes
            )));
        }
    }
    let raw = match &cols {
        Some(c) => full.select_genes(c),
        None => full.clone(),
    };
    let curves = seurat_v3_curves(&raw, span).map_err(|e| PyValueError::new_err(e.to_string()))?;
    // The caps in the source's gene space; genes not kept are not capped.
    let cap = match &cols {
        Some(c) => {
            let (g, k) = (full.n_genes, c.len());
            let mut cap = vec![f64::INFINITY; n_batches * g];
            for b in 0..n_batches {
                for (t, &j) in c.iter().enumerate() {
                    cap[b * g + j as usize] = curves.cap[b * k + t];
                }
            }
            cap
        }
        None => curves.cap.clone(),
    };
    drop(full);
    let mut capped = moments(py, &src, batch, n_batches, Some(&cap), false, block_rows)?;
    if let Some(c) = &cols {
        capped = capped.select_genes(c);
    }
    let out = py.detach(|| select(&raw, &curves, &capped, n_top_genes, paper));
    let d = PyDict::new(py);
    d.set_item("mask", out.mask.into_pyarray(py))?;
    d.set_item("means", out.means.into_pyarray(py))?;
    d.set_item("variances", out.variances.into_pyarray(py))?;
    d.set_item("variances_norm", out.variances_norm.into_pyarray(py))?;
    d.set_item("highly_variable_rank", out.rank.into_pyarray(py))?;
    d.set_item("highly_variable_nbatches", out.nbatches.into_pyarray(py))?;
    d.set_item("n_hvg", out.n_hvg)?;
    Ok(d)
}

/// Fitted values of a degree-2 LOESS of `y` on `x` (the netlib `loess`
/// interpolation surface that R and scikit-misc use by default).
#[pyfunction]
#[pyo3(signature = (x, y, span=0.3))]
pub fn loess_fit<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    span: f64,
) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
    let (x, y) = (x.as_slice()?, y.as_slice()?);
    polariseq_core::loess::loess_quadratic(x, y, span)
        .map(|v| v.into_pyarray(py))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

//! Gene selection over the raw counts (Seurat v3, analytic Pearson residuals),
//! wherever they are held: the in-memory matrix while it is still raw, the
//! on-disk store's raw counts, or the source files of an in-memory analysis
//! already normalized. Also the dense Pearson residuals of the current matrix.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1};
use polariseq_core::hvg_pearson::{
    hvg_pearson, pearson_residuals as residuals, Residuals, Selection, Visit, NOT_KEPT,
};
use polariseq_core::hvg_v3::{
    batch_moments_blocks, hvg_seurat_v3 as select, seurat_v3_curves, BatchMoments,
};
use polariseq_core::rowblocks::RowBlocks;
use polariseq_core::rsvd::CsrRef;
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

/// The source of counts named by a Python argument: a list of files, with their
/// gene maps and merged width, or a matrix.
fn source<'a>(
    source: &'a Bound<'a, PyAny>,
    gene_maps: Option<Vec<PyReadonlyArray1<'_, u32>>>,
    n_cols: Option<usize>,
) -> PyResult<Source<'a>> {
    let Ok(paths) = source.extract::<Vec<String>>() else {
        return Ok(Source::Matrix(source));
    };
    let maps: Vec<Vec<u32>> = gene_maps
        .ok_or_else(|| PyValueError::new_err("reading files needs gene_maps"))?
        .iter()
        .map(|m| m.as_slice().map(<[u32]>::to_vec))
        .collect::<Result<_, _>>()?;
    let n_cols = n_cols.ok_or_else(|| PyValueError::new_err("reading files needs n_cols"))?;
    Ok(Source::Files {
        paths,
        maps,
        n_cols,
    })
}

/// Run `f` on the in-memory or on-disk matrix `m`, without the interpreter lock.
fn with_rows<T: Send>(
    py: Python<'_>,
    m: &Bound<'_, PyAny>,
    f: impl FnOnce(&dyn RowBlocks) -> PyResult<T> + Send,
) -> PyResult<T> {
    if let Ok(s) = m.cast::<PySparseMatrix>() {
        let s = s.borrow();
        let inner = &s.inner;
        return py.detach(|| f(inner));
    }
    if let Ok(d) = m.cast::<PyDiskMatrix>() {
        let d = d.borrow();
        let dm: &PyDiskMatrix = &d;
        return py.detach(|| dm.raw_view(f));
    }
    Err(PyTypeError::new_err(
        "the counts come from a SparseMatrix, a DiskMatrix or a list of files",
    ))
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
    let src = self::source(source, gene_maps, n_cols)?;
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

/// Each source gene's position among the kept genes `cols` (every gene when
/// `None`), and the number kept.
fn places(cols: Option<&[u32]>, n_cols: usize) -> PyResult<(Vec<u32>, usize)> {
    let Some(cols) = cols else {
        return Ok(((0..n_cols).map(|j| j as u32).collect(), n_cols));
    };
    let mut place = vec![NOT_KEPT; n_cols];
    for (t, &j) in cols.iter().enumerate() {
        let slot = place.get_mut(j as usize).ok_or_else(|| {
            PyValueError::new_err(format!("gene {j} is outside the source's {n_cols} genes"))
        })?;
        *slot = t as u32;
    }
    Ok((place, cols.len()))
}

fn check_residuals(theta: f64, clip: Option<f64>) -> PyResult<Residuals> {
    // Written to also refuse NaN.
    if theta.is_nan() || theta <= 0.0 {
        return Err(PyValueError::new_err("theta must be above 0"));
    }
    if clip.is_some_and(|c| c.is_nan() || c < 0.0) {
        return Err(PyValueError::new_err("clip must be 0 or more, or None"));
    }
    Ok(Residuals { theta, clip })
}

/// One pass over the files' counts, block by block in row order.
fn scan_files(
    paths: &[String],
    maps: &[Vec<u32>],
    n_cols: usize,
    n_rows: usize,
    block_rows: usize,
    visit: &Visit<'_>,
) -> PyResult<()> {
    let mut off = 0_usize;
    let mut indptr: Vec<u32> = Vec::new();
    let mut too_many = false;
    let read = polariseq_io::merge::for_each_block(
        paths,
        maps,
        n_cols,
        block_rows,
        |data, indices, lens| {
            if off + lens.len() > n_rows {
                too_many = true;
                return Ok(());
            }
            indptr.clear();
            indptr.push(0);
            let mut at = 0_u32;
            for &l in lens {
                at += l;
                indptr.push(at);
            }
            visit(
                off,
                CsrRef {
                    data,
                    indices,
                    indptr: &indptr,
                    n_rows: lens.len(),
                    n_cols,
                },
            );
            off += lens.len();
            Ok(())
        },
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    if too_many || read != n_rows {
        return Err(PyValueError::new_err(format!(
            "{n_rows} batches for the files' {read} rows"
        )));
    }
    Ok(())
}

/// Highly variable genes by the variance of their analytic Pearson residuals
/// (Scanpy's `flavor="pearson_residuals"`), from raw counts in two passes.
/// The arguments are as for [`hvg_seurat_v3`]. Returns `mask`, `means`,
/// `variances`, `residual_variances`, `highly_variable_rank` and
/// `highly_variable_nbatches`, one entry per kept gene, with `n_hvg` and
/// `integers` (every count is a non-negative integer).
#[pyfunction]
#[pyo3(signature = (source, batch, n_batches, n_top_genes, *, theta=100.0, clip=None, cols=None, gene_maps=None, n_cols=None, block_rows=16_384))]
#[allow(clippy::too_many_arguments)]
pub fn hvg_pearson_residuals<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    batch: PyReadonlyArray1<'py, u32>,
    n_batches: usize,
    n_top_genes: usize,
    theta: f64,
    clip: Option<f64>,
    cols: Option<PyReadonlyArray1<'py, u32>>,
    gene_maps: Option<Vec<PyReadonlyArray1<'py, u32>>>,
    n_cols: Option<usize>,
    block_rows: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let set = check_residuals(theta, clip)?;
    let batch = batch.as_slice()?;
    let cols: Option<Vec<u32>> = cols
        .map(|c| c.as_slice().map(<[u32]>::to_vec))
        .transpose()?;
    let out = match self::source(source, gene_maps, n_cols)? {
        Source::Matrix(m) => with_rows(py, m, |src| {
            if src.n_rows() != batch.len() {
                return Err(PyValueError::new_err(format!(
                    "{} batches for {} rows",
                    batch.len(),
                    src.n_rows()
                )));
            }
            let (place, n_genes) = places(cols.as_deref(), src.n_cols())?;
            let sel = Selection {
                batch,
                n_batches,
                place: &place,
                n_genes,
            };
            hvg_pearson(
                |visit: &Visit<'_>| -> PyResult<()> {
                    src.for_each_block(block_rows, visit);
                    Ok(())
                },
                sel,
                set,
                n_top_genes,
            )
        })?,
        Source::Files {
            paths,
            maps,
            n_cols,
        } => py.detach(|| {
            let (place, n_genes) = places(cols.as_deref(), n_cols)?;
            let sel = Selection {
                batch,
                n_batches,
                place: &place,
                n_genes,
            };
            hvg_pearson(
                |visit: &Visit<'_>| {
                    scan_files(&paths, &maps, n_cols, batch.len(), block_rows, visit)
                },
                sel,
                set,
                n_top_genes,
            )
        })?,
    };
    let d = PyDict::new(py);
    d.set_item("mask", out.mask.into_pyarray(py))?;
    d.set_item("means", out.means.into_pyarray(py))?;
    d.set_item("variances", out.variances.into_pyarray(py))?;
    d.set_item(
        "residual_variances",
        out.residual_variances.into_pyarray(py),
    )?;
    d.set_item("highly_variable_rank", out.rank.into_pyarray(py))?;
    d.set_item("highly_variable_nbatches", out.nbatches.into_pyarray(py))?;
    d.set_item("n_hvg", out.n_hvg)?;
    d.set_item("integers", out.integers)?;
    Ok(d)
}

/// The clipped analytic Pearson residuals of every count of a `SparseMatrix` or
/// `DiskMatrix` (its raw counts) as a dense float32 array, cells x genes, and
/// whether every count is a non-negative integer.
#[pyfunction]
#[pyo3(signature = (source, *, theta=100.0, clip=None))]
pub fn pearson_residuals<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    theta: f64,
    clip: Option<f64>,
) -> PyResult<(Bound<'py, PyArray2<f32>>, bool)> {
    let set = check_residuals(theta, clip)?;
    let (shape, data, integers) = with_rows(py, source, |src| {
        let shape = (src.n_rows(), src.n_cols());
        let (data, integers) = residuals(src, set);
        Ok((shape, data, integers))
    })?;
    let array =
        Array2::from_shape_vec(shape, data).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((array.into_pyarray(py), integers))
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

//! Gene-set enrichment: the two functions `ps.tl.gsea` and `ps.tl.ora` call.
//!
//! Gene sets cross as one array of positions and the offsets of the sets in it.

use numpy::{IntoPyArray, PyReadonlyArray1};
use polariseq_core::enrichment::{self, EnrichmentError, GseaOptions};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn copy<T: numpy::Element + Copy>(a: &PyReadonlyArray1<'_, T>) -> Vec<T> {
    a.as_array().iter().copied().collect()
}

fn value_error(e: EnrichmentError) -> PyErr {
    PyValueError::new_err(e.0)
}

/// Preranked GSEA. `stats` is in descending order; the genes of set `i` are
/// `set_genes[set_offsets[i]:set_offsets[i + 1]]`, positions in `stats`.
///
/// Returns arrays with one value per set: `es`, `nes`, `p_value`, `log2err`
/// (NaN where not estimated) and `peak`, the position of the extreme of the
/// running sum. Equal statistics keep the order given.
#[pyfunction]
#[pyo3(signature = (stats, set_offsets, set_genes, *, exponent=1.0, permutations=1000, seed=0,
    eps=1e-50))]
#[allow(clippy::too_many_arguments)]
pub fn gsea_prerank<'py>(
    py: Python<'py>,
    stats: PyReadonlyArray1<'py, f64>,
    set_offsets: PyReadonlyArray1<'py, i64>,
    set_genes: PyReadonlyArray1<'py, u32>,
    exponent: f64,
    permutations: usize,
    seed: u64,
    eps: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let stats = copy(&stats);
    let offsets = copy(&set_offsets);
    let genes = copy(&set_genes);
    let opts = GseaOptions {
        exponent,
        permutations,
        seed,
        eps,
    };
    let r = py
        .detach(|| enrichment::gsea_prerank(&stats, &offsets, &genes, &opts))
        .map_err(value_error)?;

    let d = PyDict::new(py);
    d.set_item("es", r.es.into_pyarray(py))?;
    d.set_item("nes", r.nes.into_pyarray(py))?;
    d.set_item("p_value", r.p_value.into_pyarray(py))?;
    d.set_item("log2err", r.log2err.into_pyarray(py))?;
    d.set_item("peak", r.peak.into_pyarray(py))?;
    Ok(d)
}

/// The hypergeometric P(X >= overlap) of each set: `selected` genes drawn from
/// `background`, of which `overlap` are among the set's `set_size`.
#[pyfunction]
pub fn ora_test<'py>(
    py: Python<'py>,
    overlap: PyReadonlyArray1<'py, u64>,
    set_size: PyReadonlyArray1<'py, u64>,
    selected: u64,
    background: u64,
) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
    let overlap = copy(&overlap);
    let size = copy(&set_size);
    let p = py
        .detach(|| enrichment::ora_test(&overlap, &size, selected, background))
        .map_err(value_error)?;
    Ok(p.into_pyarray(py))
}

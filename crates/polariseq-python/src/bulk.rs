//! Bulk RNA-seq from a table of counts: the four functions `ps.bulk` calls.
//!
//! Matrices cross as `float64` arrays, samples × genes (counts) or samples ×
//! coefficients (design). Library sizes are always passed in.

use numpy::{IntoPyArray, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use polariseq_core::bulk::{self, Method, Samples};
use polariseq_core::design::FitError;
use polariseq_core::pseudobulk::PseudobulkOptions;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// A matrix copied row by row, whatever its memory layout, with its shape.
struct Matrix {
    values: Vec<f64>,
    rows: usize,
    cols: usize,
}

fn matrix(a: &PyReadonlyArray2<'_, f64>) -> Matrix {
    let view = a.as_array();
    let (rows, cols) = view.dim();
    Matrix {
        values: view.iter().copied().collect(),
        rows,
        cols,
    }
}

fn vector(a: &PyReadonlyArray1<'_, f64>) -> Vec<f64> {
    a.as_array().iter().copied().collect()
}

fn value_error(e: FitError) -> PyErr {
    match e {
        FitError::Unfit(why) => PyValueError::new_err(why),
        FitError::Design(d) => PyValueError::new_err(format!("{d:?}")),
    }
}

/// The design or contrasts must have this many rows.
fn check_rows(m: &Matrix, rows: usize, what: &str, of: &str) -> PyResult<()> {
    if m.rows == rows {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!(
            "{what} has {} rows for {rows} {of}",
            m.rows
        )))
    }
}

/// edgeR's `filterByExpr`: which genes to keep. Give exactly one of `group`
/// (a code per sample) and `design`.
#[pyfunction]
#[pyo3(signature = (counts, *, lib_size, group=None, design=None, min_count=10.0,
    min_total_count=15.0, large_n=10.0, min_prop=0.7))]
#[allow(clippy::too_many_arguments)]
pub fn bulk_filter<'py>(
    py: Python<'py>,
    counts: PyReadonlyArray2<'py, f64>,
    lib_size: PyReadonlyArray1<'py, f64>,
    group: Option<PyReadonlyArray1<'py, u32>>,
    design: Option<PyReadonlyArray2<'py, f64>>,
    min_count: f64,
    min_total_count: f64,
    large_n: f64,
    min_prop: f64,
) -> PyResult<Bound<'py, numpy::PyArray1<bool>>> {
    let y = matrix(&counts);
    let lib = vector(&lib_size);
    let group: Option<Vec<u32>> = group.map(|a| a.as_array().iter().copied().collect());
    let design = design.map(|a| matrix(&a));
    let samples = match (&group, &design) {
        (Some(g), None) => Samples::Groups(g),
        (None, Some(x)) => {
            check_rows(x, y.rows, "the design", "samples")?;
            Samples::Design {
                x: &x.values,
                p: x.cols,
            }
        }
        _ => {
            return Err(PyValueError::new_err(
                "give exactly one of group and design",
            ))
        }
    };
    let opts = PseudobulkOptions {
        min_count,
        min_total_count,
        large_n,
        min_prop,
        ..PseudobulkOptions::default()
    };
    let keep = py
        .detach(|| bulk::expression_filter(&y.values, y.rows, y.cols, &lib, samples, &opts))
        .map_err(value_error)?;
    Ok(keep.into_pyarray(py))
}

/// TMM normalization factors, one per sample, with a geometric mean of 1.
#[pyfunction]
#[pyo3(signature = (counts, *, lib_size))]
pub fn bulk_tmm<'py>(
    py: Python<'py>,
    counts: PyReadonlyArray2<'py, f64>,
    lib_size: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
    let y = matrix(&counts);
    let lib = vector(&lib_size);
    let factors = py
        .detach(|| bulk::tmm(&y.values, y.rows, y.cols, &lib))
        .map_err(value_error)?;
    Ok(factors.into_pyarray(py))
}

/// edgeR's `cpm(log = TRUE)`, samples × genes. `lib_size` is the effective
/// one (library size × factor).
#[pyfunction]
#[pyo3(signature = (counts, *, lib_size, prior_count=2.0))]
pub fn bulk_log_cpm<'py>(
    py: Python<'py>,
    counts: PyReadonlyArray2<'py, f64>,
    lib_size: PyReadonlyArray1<'py, f64>,
    prior_count: f64,
) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
    let y = matrix(&counts);
    let lib = vector(&lib_size);
    let values = py
        .detach(|| bulk::log_cpm(&y.values, y.rows, y.cols, &lib, prior_count))
        .map_err(value_error)?;
    values.into_pyarray(py).reshape([y.rows, y.cols])
}

/// The linear model of every gene, the contrasts of its coefficients and the
/// empirical Bayes moderation, by `method` "voom" or "trend". `lib_size` is
/// the effective one; `design` is samples × coefficients; `contrasts` is
/// coefficients × comparisons. `prior_count` is used by "trend" only and
/// `span` by "voom" only.
#[pyfunction]
#[pyo3(signature = (counts, *, lib_size, design, contrasts, method="voom", prior_count=3.0,
    span=0.5))]
#[allow(clippy::too_many_arguments)]
pub fn bulk_fit<'py>(
    py: Python<'py>,
    counts: PyReadonlyArray2<'py, f64>,
    lib_size: PyReadonlyArray1<'py, f64>,
    design: PyReadonlyArray2<'py, f64>,
    contrasts: PyReadonlyArray2<'py, f64>,
    method: &str,
    prior_count: f64,
    span: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let method = match method {
        "voom" => Method::Voom { span },
        "trend" => Method::Trend { prior_count },
        other => {
            return Err(PyValueError::new_err(format!(
                "method is \"voom\" or \"trend\", not {other:?}"
            )))
        }
    };
    let y = matrix(&counts);
    let lib = vector(&lib_size);
    let x = matrix(&design);
    let c = matrix(&contrasts);
    check_rows(&x, y.rows, "the design", "samples")?;
    check_rows(&c, x.cols, "the contrast matrix", "coefficients")?;
    let (genes, comparisons) = (y.cols, c.cols);
    let fit = py
        .detach(|| {
            bulk::fit(
                &y.values, y.rows, y.cols, &lib, &x.values, x.cols, &c.values, c.cols, method,
            )
        })
        .map_err(value_error)?;

    let d = PyDict::new(py);
    let table = |v: Vec<f64>| v.into_pyarray(py).reshape([genes, comparisons]);
    d.set_item("log_fc", table(fit.log_fc)?)?;
    d.set_item("t", table(fit.t)?)?;
    d.set_item("p_value", table(fit.p_value)?)?;
    d.set_item("adj_p_value", table(fit.adj_p_value)?)?;
    d.set_item("se", table(fit.se)?)?;
    d.set_item("f", fit.f.into_pyarray(py))?;
    d.set_item("f_p_value", fit.f_p_value.into_pyarray(py))?;
    d.set_item("f_adj_p_value", fit.f_adj_p_value.into_pyarray(py))?;
    d.set_item("ave_expr", fit.ave_expr.into_pyarray(py))?;
    d.set_item("df_residual", fit.df_residual)?;
    d.set_item("df_prior", fit.df_prior)?;
    d.set_item("df_total", fit.df_total)?;
    d.set_item("s2_post", fit.s2_post.into_pyarray(py))?;
    d.set_item("s2_prior", fit.s2_prior.into_pyarray(py))?;
    if let Some(trend) = fit.trend {
        d.set_item("trend_x", trend.x.into_pyarray(py))?;
        d.set_item("trend_y", trend.y.into_pyarray(py))?;
        d.set_item("trend_fit", trend.fit.into_pyarray(py))?;
    }
    Ok(d)
}

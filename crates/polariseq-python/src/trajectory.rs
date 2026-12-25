//! Trajectories: what `ps.tl.diffmap`, `dpt`, `paga`, `graph_pseudotime` and
//! `cluster_connectivity` call.
//!
//! The graphs cross as the three arrays of a CSR matrix and are read in place,
//! except by the two older functions, which take a copy.

use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2};
use polariseq_core::backend::NeighborGraph;
use polariseq_core::trajectory::{self, Csr, GroupMatrix, TrajectoryError};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn error(e: TrajectoryError) -> PyErr {
    match e {
        TrajectoryError::NotConverged { .. } => PyRuntimeError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

/// The diffusion map of a symmetric connectivity graph: `embedding`
/// (`n_obs × n_comps`, `f32`), `eigenvalues` (decreasing, `f32`),
/// `components` (the connected component of each cell) and `n_components`.
#[pyfunction]
pub fn diffusion_map<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, u32>,
    indices: PyReadonlyArray1<'py, u32>,
    data: PyReadonlyArray1<'py, f32>,
    n_comps: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let graph = Csr {
        indptr: indptr.as_slice()?,
        indices: indices.as_slice()?,
        data: data.as_slice()?,
    };
    let (result, embedding) = py
        .detach(|| {
            trajectory::diffusion_map(graph, n_comps, seed).map(|r| {
                let embedding: Vec<f32> = r.embedding.iter().map(|&x| x as f32).collect();
                (r, embedding)
            })
        })
        .map_err(error)?;
    let n_obs = result.components.len();
    let eigenvalues: Vec<f32> = result.eigenvalues.iter().map(|&x| x as f32).collect();
    let dict = PyDict::new(py);
    dict.set_item(
        "embedding",
        crate::flat_to_pyarray2(py, embedding, n_obs, result.n_comps)?,
    )?;
    dict.set_item("eigenvalues", eigenvalues.into_pyarray(py))?;
    dict.set_item("components", result.components.into_pyarray(py))?;
    dict.set_item("n_components", result.n_components)?;
    Ok(dict)
}

/// Diffusion pseudotime from `root` on the first `n_dcs` components. The
/// connectivities give the connected components. Returns `pseudotime`,
/// `n_reachable` and `n_unscaled` (see the core's `DptResult`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn diffusion_pseudotime<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, u32>,
    indices: PyReadonlyArray1<'py, u32>,
    data: PyReadonlyArray1<'py, f32>,
    embedding: PyReadonlyArray2<'py, f32>,
    eigenvalues: PyReadonlyArray1<'py, f32>,
    n_dcs: usize,
    root: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let graph = Csr {
        indptr: indptr.as_slice()?,
        indices: indices.as_slice()?,
        data: data.as_slice()?,
    };
    let embedding = embedding
        .as_slice()
        .map_err(|_| PyValueError::new_err("the diffusion map must be one C-ordered array"))?;
    let eigenvalues = eigenvalues.as_slice()?;
    let result = py
        .detach(|| {
            let (components, _) = trajectory::connected_components(graph)?;
            trajectory::diffusion_pseudotime(embedding, eigenvalues, &components, n_dcs, root)
        })
        .map_err(error)?;
    let n_reachable = result.pseudotime.iter().filter(|x| x.is_finite()).count();
    let dict = PyDict::new(py);
    dict.set_item("pseudotime", result.pseudotime.into_pyarray(py))?;
    dict.set_item("n_reachable", n_reachable)?;
    dict.set_item("n_unscaled", result.n_unscaled)?;
    Ok(dict)
}

fn set_matrix(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
    name: &str,
    matrix: GroupMatrix,
) -> PyResult<()> {
    dict.set_item(
        name,
        (
            matrix.indptr.into_pyarray(py),
            matrix.indices.into_pyarray(py),
            matrix.data.into_pyarray(py),
        ),
    )
}

/// PAGA connectivities and their spanning tree from a directed neighbor graph:
/// `connectivities` and `tree` as `(indptr, indices, data)`, and `group_sizes`.
#[pyfunction]
pub fn paga<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, u32>,
    indices: PyReadonlyArray1<'py, u32>,
    labels: PyReadonlyArray1<'py, u32>,
    n_groups: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let (indptr, indices) = (indptr.as_slice()?, indices.as_slice()?);
    let labels = labels.as_slice()?;
    let result = py
        .detach(|| trajectory::paga(indptr, indices, labels, n_groups))
        .map_err(error)?;
    let dict = PyDict::new(py);
    set_matrix(py, &dict, "connectivities", result.connectivities)?;
    set_matrix(py, &dict, "tree", result.tree)?;
    dict.set_item("group_sizes", result.group_sizes)?;
    Ok(dict)
}

fn neighbor_graph(
    indptr: &PyReadonlyArray1<'_, u32>,
    indices: &PyReadonlyArray1<'_, u32>,
    data: &PyReadonlyArray1<'_, f32>,
    n_obs: usize,
) -> PyResult<NeighborGraph> {
    Ok(NeighborGraph {
        indptr: indptr.as_slice()?.to_vec(),
        indices: indices.as_slice()?.to_vec(),
        data: data.as_slice()?.to_vec(),
        n_obs,
    })
}

/// Shortest-path distance from a root cell over the neighbor graph.
#[pyfunction]
pub fn graph_pseudotime<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, u32>,
    indices: PyReadonlyArray1<'py, u32>,
    data: PyReadonlyArray1<'py, f32>,
    n_obs: usize,
    root: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let graph = neighbor_graph(&indptr, &indices, &data, n_obs)?;
    let result = py
        .detach(|| trajectory::graph_pseudotime(&graph, root))
        .map_err(error)?;
    let dict = PyDict::new(py);
    dict.set_item("pseudotime", result.pseudotime.into_pyarray(py))?;
    dict.set_item("root", result.root)?;
    dict.set_item("n_reachable", result.n_reachable)?;
    Ok(dict)
}

/// Edges between each pair of clusters, per cell of the two.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn cluster_connectivity<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, u32>,
    indices: PyReadonlyArray1<'py, u32>,
    data: PyReadonlyArray1<'py, f32>,
    n_obs: usize,
    labels: PyReadonlyArray1<'py, u32>,
    n_clusters: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let graph = neighbor_graph(&indptr, &indices, &data, n_obs)?;
    let labels = labels.as_slice()?;
    let result = py
        .detach(|| trajectory::cluster_connectivity(&graph, labels, n_clusters))
        .map_err(error)?;
    let dict = PyDict::new(py);
    dict.set_item("connectivities", result.connectivities.into_pyarray(py))?;
    dict.set_item("n_clusters", result.n_clusters)?;
    dict.set_item("cluster_sizes", result.cluster_sizes)?;
    Ok(dict)
}

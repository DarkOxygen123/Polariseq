//! Trajectories: diffusion maps, diffusion pseudotime, PAGA, and two simpler
//! graph measures.
//!
//! These follow developmental progressions and the relations between cell
//! populations. All of them work on the neighbor graph.
//!
//! - [`diffusion_map`]: the diffusion map of Coifman and Lafon (*Appl. Comput.
//!   Harmon. Anal.* 21, 5-30, 2006), with their density normalisation.
//! - [`diffusion_pseudotime`]: diffusion pseudotime (Haghverdi et al., *Nat.
//!   Methods* 13, 845-848, 2016), without branch detection.
//! - [`paga`]: PAGA's connectivity of groups of cells and its spanning tree
//!   (Wolf et al., *Genome Biol.* 20, 59, 2019).
//! - [`graph_pseudotime`] and [`cluster_connectivity`]: a shortest-path
//!   distance from a root and a count of edges between clusters.
//!
//! The first three give what Scanpy's `diffmap`, `dpt` and `paga` give on the
//! same graph, and follow its definitions where the papers leave a choice (the
//! symmetric transition matrix, the 0.9994 rule of the pseudotime, the v1.2
//! connectivity). Scanpy is BSD-3-Clause; see `THIRD_PARTY_NOTICES.md`.

// Graph code reads naturally with (i, j, k, s, e, w) — the textbook names.
#![allow(clippy::many_single_char_names)]

use crate::backend::NeighborGraph;
use faer::Mat;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

/// Errors from trajectory analysis.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum TrajectoryError {
    /// Empty graph.
    #[error("empty graph")]
    EmptyGraph,
    /// Root cell index out of bounds.
    #[error("root cell {root} out of bounds for {n_obs} cells")]
    RootOutOfBounds {
        /// Requested root.
        root: usize,
        /// Number of cells.
        n_obs: usize,
    },
    /// The arrays do not describe a graph the computation accepts.
    #[error("{0}")]
    InvalidGraph(String),
    /// Cells with no edge of positive weight: a random walk cannot leave them.
    #[error(
        "{count} cells have no neighbor in the connectivities (the first is cell {first}); \
         a diffusion map needs every cell linked to another"
    )]
    IsolatedCells {
        /// How many such cells.
        count: usize,
        /// The first of them.
        first: usize,
    },
    /// The number of components asked for does not fit the graph.
    #[error("n_comps={n_comps} must be at least 2 and smaller than the number of cells, {n_obs}")]
    BadComponents {
        /// Components asked for.
        n_comps: usize,
        /// Number of cells.
        n_obs: usize,
    },
    /// The eigensolver did not reach its tolerance.
    #[error(
        "the eigensolver did not converge: {converged} of {wanted} eigenpairs of a connected \
         component of {cells} cells after {products} matrix products"
    )]
    NotConverged {
        /// Cells in the component being solved.
        cells: usize,
        /// Pairs wanted.
        wanted: usize,
        /// Pairs that had converged.
        converged: usize,
        /// Matrix products spent.
        products: usize,
    },
    /// The root's connected component has no eigenvector of its own among
    /// those used, so every pseudotime in it would be meaningless.
    #[error(
        "none of the first {n_dcs} diffusion components varies within the root's connected \
         component (the graph has {n_components} components); use more components"
    )]
    NoComponentForRoot {
        /// Diffusion components used.
        n_dcs: usize,
        /// Connected components of the graph.
        n_components: usize,
    },
    /// A group label outside `0..n_groups`.
    #[error("a group label is out of range for {n_groups} groups")]
    BadLabel {
        /// Number of groups.
        n_groups: usize,
    },
    /// More groups than a dense group-by-group count can hold.
    #[error("{n_groups} groups: PAGA summarises clusters and takes at most {max}")]
    TooManyGroups {
        /// Number of groups.
        n_groups: usize,
        /// The limit.
        max: usize,
    },
}

/// The arrays of a square CSR matrix, borrowed.
#[derive(Debug, Clone, Copy)]
pub struct Csr<'a> {
    /// Row pointers, `n_obs + 1` long.
    pub indptr: &'a [u32],
    /// Column of each entry.
    pub indices: &'a [u32],
    /// Value of each entry.
    pub data: &'a [f32],
}

impl Csr<'_> {
    fn n(&self) -> usize {
        self.indptr.len().saturating_sub(1)
    }

    fn row(&self, i: usize) -> std::ops::Range<usize> {
        self.indptr[i] as usize..self.indptr[i + 1] as usize
    }
}

/// `indptr` is a monotone set of row pointers into `indices`, whose entries are
/// all below `n`.
fn check_structure(indptr: &[u32], indices: &[u32], n: usize) -> Result<(), TrajectoryError> {
    let bad = |m: &str| Err(TrajectoryError::InvalidGraph(m.to_string()));
    if n == 0 {
        return Err(TrajectoryError::EmptyGraph);
    }
    if indptr.len() != n + 1 || indptr[0] != 0 || indptr[n] as usize != indices.len() {
        return bad("the graph's indptr does not match its number of cells and entries");
    }
    if indptr.windows(2).any(|w| w[0] > w[1]) {
        return bad("the graph's indptr decreases");
    }
    if indices.par_iter().any(|&j| j as usize >= n) {
        return bad("the graph names a cell that does not exist");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Shortest-path pseudotime and edge-count connectivity
// ---------------------------------------------------------------------------

/// Result of [`graph_pseudotime`].
#[derive(Debug, Clone)]
pub struct PseudotimeResult {
    /// Pseudotime value for each cell (0 = root, increasing = later).
    pub pseudotime: Vec<f32>,
    /// The root cell index used.
    pub root: usize,
    /// Number of cells reachable from root.
    pub n_reachable: usize,
}

/// Each cell's shortest-path distance from a root cell (Dijkstra), over the
/// k-nearest-neighbor graph made symmetric, with its distances as edge
/// lengths.
///
/// The distances are divided by the largest, so the root is at 0 and the
/// farthest reachable cell at 1. Unreachable cells get `f32::INFINITY`. This is
/// a graph distance. Diffusion pseudotime is [`diffusion_pseudotime`].
///
/// # Errors
/// Returns [`TrajectoryError`] for invalid input.
pub fn graph_pseudotime(
    graph: &NeighborGraph,
    root: usize,
) -> Result<PseudotimeResult, TrajectoryError> {
    let n = graph.n_obs;
    if n == 0 {
        return Err(TrajectoryError::EmptyGraph);
    }
    if root >= n {
        return Err(TrajectoryError::RootOutOfBounds { root, n_obs: n });
    }

    // Symmetrize the kNN graph (it's directed: cell i's neighbor j may not have i).
    let mut adj: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
    for i in 0..n {
        let (s, e) = (graph.indptr[i] as usize, graph.indptr[i + 1] as usize);
        for k in s..e {
            let j = graph.indices[k] as usize;
            let w = graph.data[k];
            adj[i].push((j, w));
            adj[j].push((i, w)); // add reverse edge
        }
    }

    // Dijkstra from root. Use f32::to_bits() as the priority key (IEEE 754
    // bit patterns preserve ordering for non-negative floats, which all
    // distances are).
    let mut dist = vec![f32::INFINITY; n];
    dist[root] = 0.0;
    let mut visited = vec![false; n];
    let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::new();
    heap.push(Reverse((0.0_f32.to_bits(), root)));

    while let Some(Reverse((d_bits, u))) = heap.pop() {
        if visited[u] {
            continue;
        }
        visited[u] = true;
        let d = f32::from_bits(d_bits);

        for &(v, w) in &adj[u] {
            let new_dist = d + w;
            if new_dist < dist[v] {
                dist[v] = new_dist;
                heap.push(Reverse((new_dist.to_bits(), v)));
            }
        }
    }

    // Normalize to [0, 1] for interpretability.
    let max_dist = dist
        .iter()
        .filter(|d| d.is_finite())
        .fold(0.0_f32, |a, b| a.max(*b));
    if max_dist > 0.0 {
        for d in &mut dist {
            if d.is_finite() {
                *d /= max_dist;
            }
        }
    }

    let n_reachable = dist.iter().filter(|d| d.is_finite()).count();

    Ok(PseudotimeResult {
        pseudotime: dist,
        root,
        n_reachable,
    })
}

/// Result of [`cluster_connectivity`].
#[derive(Debug, Clone)]
pub struct ClusterConnectivityResult {
    /// `n_clusters × n_clusters` connectivity matrix (row-major).
    pub connectivities: Vec<f32>,
    /// Number of clusters.
    pub n_clusters: usize,
    /// Number of cells in each cluster.
    pub cluster_sizes: Vec<usize>,
}

/// How strongly the neighbor graph links each pair of clusters: the number of
/// edges between the two, counted in both directions, divided by the number of
/// cells in them. The diagonal is 1. PAGA, which compares the edges with the
/// number expected by chance, is [`paga`].
///
/// # Errors
/// Returns [`TrajectoryError`] for invalid input.
pub fn cluster_connectivity(
    graph: &NeighborGraph,
    labels: &[u32],
    n_clusters: usize,
) -> Result<ClusterConnectivityResult, TrajectoryError> {
    let n = graph.n_obs;
    if n == 0 || labels.len() != n {
        return Err(TrajectoryError::EmptyGraph);
    }

    // Count edges between each pair of clusters.
    let mut edges = vec![0u64; n_clusters * n_clusters];
    let mut sizes = vec![0usize; n_clusters];

    for &l in labels {
        if (l as usize) < n_clusters {
            sizes[l as usize] += 1;
        }
    }

    for i in 0..n {
        let ci = labels[i] as usize;
        let (s, e) = (graph.indptr[i] as usize, graph.indptr[i + 1] as usize);
        for k in s..e {
            let cj = labels[graph.indices[k] as usize] as usize;
            if ci < n_clusters && cj < n_clusters {
                edges[ci * n_clusters + cj] += 1;
            }
        }
    }

    // connectivity[i][j] = (edges i to j + edges j to i) / (size_i + size_j)
    let mut connectivities = vec![0.0f32; n_clusters * n_clusters];
    for i in 0..n_clusters {
        for j in 0..n_clusters {
            if i == j {
                connectivities[i * n_clusters + j] = 1.0;
                continue;
            }
            let e = edges[i * n_clusters + j] + edges[j * n_clusters + i];
            let denom = (sizes[i] + sizes[j]) as f32;
            if denom > 0.0 {
                connectivities[i * n_clusters + j] = e as f32 / denom;
            }
        }
    }

    Ok(ClusterConnectivityResult {
        connectivities,
        n_clusters,
        cluster_sizes: sizes,
    })
}

// ---------------------------------------------------------------------------
// PAGA
// ---------------------------------------------------------------------------

/// The most groups [`paga`] takes: its edge counts are a dense group-by-group
/// table.
pub const PAGA_MAX_GROUPS: usize = 10_000;

/// A sparse group-by-group matrix in CSR form.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupMatrix {
    /// Row pointers, `n_groups + 1` long.
    pub indptr: Vec<u32>,
    /// Column of each entry, increasing within a row.
    pub indices: Vec<u32>,
    /// Value of each entry.
    pub data: Vec<f64>,
}

impl GroupMatrix {
    fn from_rows(rows: Vec<Vec<(u32, f64)>>) -> Self {
        let mut indptr = Vec::with_capacity(rows.len() + 1);
        indptr.push(0);
        let (mut indices, mut data) = (Vec::new(), Vec::new());
        for row in rows {
            for (j, v) in row {
                indices.push(j);
                data.push(v);
            }
            indptr.push(indices.len() as u32);
        }
        Self {
            indptr,
            indices,
            data,
        }
    }
}

/// Result of [`paga`].
#[derive(Debug, Clone)]
pub struct PagaResult {
    /// Symmetric connectivities in `(0, 1]`; pairs with no edge are absent, as
    /// is the diagonal.
    pub connectivities: GroupMatrix,
    /// The spanning forest of largest connectivity, each edge stored once at
    /// `(i, j)` with `i < j`.
    pub tree: GroupMatrix,
    /// Number of cells in each group.
    pub group_sizes: Vec<usize>,
}

fn find(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        parent[i as usize] = parent[parent[i as usize] as usize];
        i = parent[i as usize];
    }
    i
}

/// PAGA connectivities (version 1.2) between groups of cells, on the directed
/// k-nearest-neighbor graph (every stored entry is one edge; the values are not
/// used).
///
/// With `n` cells, `n_i` of them in group `i` and `e_i` edges leaving cells of
/// group `i`, the connectivity of `i` and `j` is the number of edges between
/// them, in either direction, over the number expected if edges fell at random,
/// `(e_i n_j + e_j n_i) / (n - 1)`, and at most 1. The tree is the minimum
/// spanning forest of `1 / connectivity`; among equal weights the pair with the
/// smaller group numbers is taken first.
///
/// # Errors
/// Returns [`TrajectoryError`] for malformed arrays, labels out of range or
/// more than [`PAGA_MAX_GROUPS`] groups.
pub fn paga(
    indptr: &[u32],
    indices: &[u32],
    labels: &[u32],
    n_groups: usize,
) -> Result<PagaResult, TrajectoryError> {
    let n = labels.len();
    check_structure(indptr, indices, n)?;
    if n_groups > PAGA_MAX_GROUPS {
        return Err(TrajectoryError::TooManyGroups {
            n_groups,
            max: PAGA_MAX_GROUPS,
        });
    }
    if labels.iter().any(|&l| l as usize >= n_groups) {
        return Err(TrajectoryError::BadLabel { n_groups });
    }
    let k = n_groups;
    let mut sizes = vec![0_usize; k];
    // counts[a * k + b]: edges from a cell of group a to a cell of group b.
    let mut counts = vec![0_u64; k * k];
    let mut leaving = vec![0_u64; k];
    for i in 0..n {
        let a = labels[i] as usize;
        sizes[a] += 1;
        let (s, e) = (indptr[i] as usize, indptr[i + 1] as usize);
        leaving[a] += (e - s) as u64;
        for &j in &indices[s..e] {
            counts[a * k + labels[j as usize] as usize] += 1;
        }
    }

    let mut rows: Vec<Vec<(u32, f64)>> = vec![Vec::new(); k];
    let mut pairs: Vec<(f64, u32, u32)> = Vec::new();
    for i in 0..k {
        for j in (i + 1)..k {
            let between = counts[i * k + j] + counts[j * k + i];
            if between == 0 {
                continue;
            }
            let expected = (leaving[i] as f64 * sizes[j] as f64
                + leaving[j] as f64 * sizes[i] as f64)
                / (n as f64 - 1.0);
            let c = if expected == 0.0 {
                1.0
            } else {
                (between as f64 / expected).min(1.0)
            };
            rows[i].push((j as u32, c));
            rows[j].push((i as u32, c));
            pairs.push((c, i as u32, j as u32));
        }
    }
    for row in &mut rows {
        row.sort_unstable_by_key(|&(j, _)| j);
    }

    // Kruskal: largest connectivity (smallest inverse) first.
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
    let mut parent: Vec<u32> = (0..k as u32).collect();
    let mut tree: Vec<Vec<(u32, f64)>> = vec![Vec::new(); k];
    for (c, i, j) in pairs {
        let (a, b) = (find(&mut parent, i), find(&mut parent, j));
        if a != b {
            parent[a as usize] = b;
            tree[i as usize].push((j, c));
        }
    }
    for row in &mut tree {
        row.sort_unstable_by_key(|&(j, _)| j);
    }

    Ok(PagaResult {
        connectivities: GroupMatrix::from_rows(rows),
        tree: GroupMatrix::from_rows(tree),
        group_sizes: sizes,
    })
}

// ---------------------------------------------------------------------------
// Diffusion map
// ---------------------------------------------------------------------------

/// A component up to this many cells is solved with a dense decomposition.
const DENSE_MAX: usize = 128;
/// Smallest Lanczos basis.
const BASIS_MIN: usize = 48;
/// A Ritz pair has converged when `‖T v − θ v‖` is at most this (`‖T‖ = 1`).
const TOLERANCE: f64 = 1e-11;
/// Restarts before a component is given up as not converged.
const MAX_RESTARTS: usize = 2000;
/// Elements per task in the vector kernels: fixed, so that sums do not depend
/// on the number of threads.
const CHUNK: usize = 8192;
/// The relative difference allowed between `K[i, j]` and `K[j, i]`.
const SYMMETRY_TOLERANCE: f32 = 1e-6;

/// Result of [`diffusion_map`].
#[derive(Debug, Clone)]
pub struct DiffusionResult {
    /// Eigenvectors, `n_obs × n_comps` row-major, unit length.
    pub embedding: Vec<f64>,
    /// Number of components.
    pub n_comps: usize,
    /// Eigenvalues, decreasing.
    pub eigenvalues: Vec<f64>,
    /// Connected component of each cell, numbered by first cell.
    pub components: Vec<u32>,
    /// Number of connected components.
    pub n_components: usize,
}

/// Connected components of a symmetric graph over its entries of positive
/// weight, numbered in the order of their first cell.
///
/// # Errors
/// Returns [`TrajectoryError`] for malformed arrays.
pub fn connected_components(graph: Csr<'_>) -> Result<(Vec<u32>, usize), TrajectoryError> {
    let n = graph.n();
    check_structure(graph.indptr, graph.indices, n)?;
    if graph.data.len() != graph.indices.len() {
        return Err(TrajectoryError::InvalidGraph(
            "the graph's data and indices differ in length".to_string(),
        ));
    }
    let mut parent: Vec<u32> = (0..n as u32).collect();
    for i in 0..n {
        for e in graph.row(i) {
            if graph.data[e] > 0.0 {
                let a = find(&mut parent, i as u32);
                let b = find(&mut parent, graph.indices[e]);
                if a != b {
                    // The smaller cell stays the root, so roots are first cells.
                    parent[a.max(b) as usize] = a.min(b);
                }
            }
        }
    }
    let mut label = vec![0_u32; n];
    let mut count = 0_u32;
    for i in 0..n {
        let r = find(&mut parent, i as u32) as usize;
        if r == i {
            label[i] = count;
            count += 1;
        } else {
            label[i] = label[r];
        }
    }
    Ok((label, count as usize))
}

/// Rows sorted by column without repeats, weights finite and not negative, and
/// `K[i, j] = K[j, i]`.
fn check_weights(graph: Csr<'_>) -> Result<(), TrajectoryError> {
    let n = graph.n();
    check_structure(graph.indptr, graph.indices, n)?;
    if graph.data.len() != graph.indices.len() {
        return Err(TrajectoryError::InvalidGraph(
            "the graph's data and indices differ in length".to_string(),
        ));
    }
    if graph.data.par_iter().any(|&w| !w.is_finite() || w < 0.0) {
        return Err(TrajectoryError::InvalidGraph(
            "the connectivities hold a negative or non-finite weight".to_string(),
        ));
    }
    if (0..n)
        .into_par_iter()
        .any(|i| graph.indices[graph.row(i)].windows(2).any(|w| w[0] >= w[1]))
    {
        return Err(TrajectoryError::InvalidGraph(
            "the connectivities' rows must be sorted by column, with no repeated entry".to_string(),
        ));
    }
    let symmetric = (0..n).into_par_iter().all(|i| {
        graph.row(i).all(|e| {
            let j = graph.indices[e] as usize;
            let w = graph.data[e];
            let row = graph.row(j);
            let back = match graph.indices[row.clone()].binary_search(&(i as u32)) {
                Ok(at) => graph.data[row.start + at],
                Err(_) => 0.0,
            };
            (w - back).abs() <= SYMMETRY_TOLERANCE * w.max(back)
        })
    });
    if !symmetric {
        return Err(TrajectoryError::InvalidGraph(
            "the connectivities are not symmetric".to_string(),
        ));
    }
    Ok(())
}

fn dot_serial(a: &[f64], b: &[f64]) -> f64 {
    // Four partial sums: vectorizable, and the same order on every run.
    let mut s = [0.0_f64; 4];
    let (ca, cb) = (a.chunks_exact(4), b.chunks_exact(4));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for l in 0..4 {
            s[l] += x[l] * y[l];
        }
    }
    let mut r = (s[0] + s[1]) + (s[2] + s[3]);
    for (x, y) in ra.iter().zip(rb) {
        r += x * y;
    }
    r
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let parts: Vec<f64> = a
        .par_chunks(CHUNK)
        .zip(b.par_chunks(CHUNK))
        .map(|(x, y)| dot_serial(x, y))
        .collect();
    parts.iter().sum()
}

fn scale(v: &mut [f64], by: f64) {
    v.par_chunks_mut(CHUNK)
        .for_each(|c| c.iter_mut().for_each(|x| *x *= by));
}

/// Remove from `w` its parts along the orthonormal `basis`, adding the removed
/// coefficients to `coef`.
fn project_out(w: &mut [f64], basis: &[&[f64]], coef: &mut [f64]) {
    let c: Vec<f64> = basis.par_iter().map(|q| dot_serial(q, w)).collect();
    w.par_chunks_mut(CHUNK).enumerate().for_each(|(at, part)| {
        let (start, end) = (at * CHUNK, at * CHUNK + part.len());
        for (q, &k) in basis.iter().zip(&c) {
            for (x, &y) in part.iter_mut().zip(&q[start..end]) {
                *x -= k * y;
            }
        }
    });
    for (total, k) in coef.iter_mut().zip(c) {
        *total += k;
    }
}

/// The symmetric transition matrix of one connected component,
/// `T = diag(s) K diag(s)`, applied from the connectivities `K` themselves.
struct Operator<'a> {
    graph: Csr<'a>,
    /// The component's cells, increasing.
    cells: &'a [u32],
    /// Position of each cell of the dataset within its component.
    local: &'a [u32],
    /// `1 / (q_i z_i)`, over the whole dataset.
    s: &'a [f64],
}

impl Operator<'_> {
    fn len(&self) -> usize {
        self.cells.len()
    }

    /// `y = T x`: each row is one sum, so the result does not depend on the
    /// threads.
    fn apply(&self, x: &[f64], y: &mut [f64]) {
        y.par_iter_mut()
            .zip(self.cells.par_iter())
            .with_min_len(512)
            .for_each(|(out, &i)| {
                let i = i as usize;
                let mut sum = 0.0;
                for e in self.graph.row(i) {
                    let w = f64::from(self.graph.data[e]);
                    if w > 0.0 {
                        let j = self.graph.indices[e] as usize;
                        sum += w * self.s[j] * x[self.local[j] as usize];
                    }
                }
                *out = self.s[i] * sum;
            });
    }
}

/// An eigenpair of a component.
struct Pair {
    value: f64,
    vector: Vec<f64>,
}

/// Largest magnitude first; of two equal magnitudes, the positive one.
fn by_magnitude(a: f64, b: f64) -> Ordering {
    b.abs().total_cmp(&a.abs()).then(b.total_cmp(&a))
}

/// All eigenpairs of a small component by a dense decomposition, without the
/// stationary one; the `want` of largest magnitude.
fn dense_pairs(op: &Operator<'_>, stationary: &[f64], want: usize) -> Option<Vec<Pair>> {
    let n = op.len();
    let mut m = Mat::<f64>::zeros(n, n);
    for (a, &i) in op.cells.iter().enumerate() {
        let i = i as usize;
        for e in op.graph.row(i) {
            let j = op.graph.indices[e] as usize;
            let w = f64::from(op.graph.data[e]);
            if w > 0.0 {
                m[(a, op.local[j] as usize)] = op.s[i] * w * op.s[j];
            }
        }
    }
    // The stationary eigenvalue 1 is moved to −2, below every other (they lie
    // in [−1, 1]), so it cannot mix with an eigenvalue close to 1.
    for a in 0..n {
        for b in 0..n {
            m[(a, b)] -= 3.0 * stationary[a] * stationary[b];
        }
    }
    // Both triangles are read as one.
    for a in 0..n {
        for b in 0..a {
            let v = 0.5 * (m[(a, b)] + m[(b, a)]);
            m[(a, b)] = v;
            m[(b, a)] = v;
        }
    }
    let eig = m.as_ref().self_adjoint_eigen(faer::Side::Lower).ok()?;
    let (values, vectors) = (eig.S(), eig.U());
    // Ascending: the first is the moved stationary pair.
    let mut order: Vec<usize> = (1..n).collect();
    order.sort_by(|&a, &b| by_magnitude(values[a], values[b]).then(a.cmp(&b)));
    order.truncate(want);
    Some(
        order
            .into_iter()
            .map(|c| Pair {
                value: values[c],
                vector: (0..n).map(|r| vectors[(r, c)]).collect(),
            })
            .collect(),
    )
}

/// A random unit vector orthogonal to `against`.
fn fresh_vector(rng: &mut ChaCha8Rng, n: usize, against: &[&[f64]]) -> Vec<f64> {
    let mut v: Vec<f64> = (0..n).map(|_| rng.random::<f64>() - 0.5).collect();
    let mut unused = vec![0.0; against.len()];
    for _ in 0..2 {
        project_out(&mut v, against, &mut unused);
    }
    let norm = dot(&v, &v).sqrt();
    scale(&mut v, 1.0 / norm);
    v
}

/// Replace the first `keep` vectors of `basis` by `basis[..m] · u[:, order]`, a
/// block of rows at a time, so no second basis is held.
fn rotate(basis: &mut [Vec<f64>], u: &Mat<f64>, order: &[usize], m: usize) {
    const BLOCK: usize = 512;
    let n = basis[0].len();
    let mut columns: Vec<_> = basis[..m].iter_mut().map(|v| v.chunks_mut(BLOCK)).collect();
    let blocks: Vec<Vec<&mut [f64]>> = (0..n.div_ceil(BLOCK))
        .map(|_| {
            columns
                .iter_mut()
                .map(|c| c.next().unwrap_or_default())
                .collect()
        })
        .collect();
    blocks.into_par_iter().for_each(|mut block| {
        let rows = block[0].len();
        let mut out = vec![0.0_f64; order.len() * rows];
        for (new, &c) in order.iter().enumerate() {
            let target = &mut out[new * rows..(new + 1) * rows];
            for (old, column) in block.iter().enumerate() {
                let k = u[(old, c)];
                for (x, &y) in target.iter_mut().zip(column.iter()) {
                    *x += k * y;
                }
            }
        }
        for (new, column) in block.iter_mut().take(order.len()).enumerate() {
            column.copy_from_slice(&out[new * rows..(new + 1) * rows]);
        }
    });
}

/// The `want` eigenpairs of largest magnitude of the operator, orthogonal to
/// `deflated`, by thick-restart Lanczos with full reorthogonalization. At most
/// `basis_size + 1` vectors are held besides `deflated`.
fn lanczos(
    op: &Operator<'_>,
    deflated: &[&[f64]],
    want: usize,
    basis_size: usize,
    rng: &mut ChaCha8Rng,
    products: &mut usize,
) -> Result<Vec<Pair>, TrajectoryError> {
    let n = op.len();
    let m = basis_size;
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(m + 1);
    basis.push(fresh_vector(rng, n, deflated));
    let mut h = Mat::<f64>::zeros(m, m);
    let mut from = 0;
    let mut converged = 0;
    let mut w = vec![0.0_f64; n];
    for _ in 0..MAX_RESTARTS {
        let mut beta = 0.0;
        for j in from..m {
            op.apply(&basis[j], &mut w);
            *products += 1;
            let against: Vec<&[f64]> = deflated
                .iter()
                .copied()
                .chain(basis[..=j].iter().map(Vec::as_slice))
                .collect();
            let mut coef = vec![0.0; against.len()];
            // Classical Gram-Schmidt, twice.
            for _ in 0..2 {
                project_out(&mut w, &against, &mut coef);
            }
            for i in 0..=j {
                let v = coef[deflated.len() + i];
                h[(i, j)] = v;
                h[(j, i)] = v;
            }
            beta = dot(&w, &w).sqrt();
            let next = if beta > 1e-12 {
                let mut v = w.clone();
                scale(&mut v, 1.0 / beta);
                v
            } else {
                // The vectors so far span an invariant subspace: go on from a
                // new direction.
                beta = 0.0;
                fresh_vector(rng, n, &against)
            };
            drop(against);
            if basis.len() > j + 1 {
                basis[j + 1] = next;
            } else {
                basis.push(next);
            }
        }

        let eig = h
            .as_ref()
            .self_adjoint_eigen(faer::Side::Lower)
            .map_err(|_| TrajectoryError::NotConverged {
                cells: n,
                wanted: want,
                converged,
                products: *products,
            })?;
        let values: Vec<f64> = (0..m).map(|i| eig.S()[i]).collect();
        let u = Mat::from_fn(m, m, |i, j| eig.U()[(i, j)]);
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| by_magnitude(values[a], values[b]).then(a.cmp(&b)));
        // The residual of Ritz pair c is |β · u[m−1, c]|.
        converged = order[..want]
            .iter()
            .filter(|&&c| (beta * u[(m - 1, c)]).abs() <= TOLERANCE)
            .count();
        if converged == want {
            rotate(&mut basis, &u, &order[..want], m);
            basis.truncate(want);
            return Ok(order[..want]
                .iter()
                .zip(basis)
                .map(|(&c, mut vector)| {
                    let norm = dot(&vector, &vector).sqrt();
                    scale(&mut vector, 1.0 / norm);
                    Pair {
                        value: values[c],
                        vector,
                    }
                })
                .collect());
        }
        // Keep the best Ritz vectors and the last Lanczos vector, and go on.
        let keep = (want + (m - want) / 2).min(m - 1);
        rotate(&mut basis, &u, &order[..keep], m);
        basis.swap(keep, m);
        basis.truncate(keep + 1);
        h = Mat::<f64>::zeros(m, m);
        for (i, &c) in order[..keep].iter().enumerate() {
            h[(i, i)] = values[c];
        }
        from = keep;
    }
    Err(TrajectoryError::NotConverged {
        cells: n,
        wanted: want,
        converged,
        products: *products,
    })
}

/// The `want` eigenpairs of largest magnitude of a component, the stationary
/// one left out.
///
/// A Lanczos run from one start vector sees one direction of each eigenspace,
/// so a repeated eigenvalue can be found once only. After the first run the
/// pairs found are deflated and another run, from a new start, looks for the
/// largest that remains, until it is no larger than those held.
fn component_pairs(
    op: &Operator<'_>,
    stationary: &[f64],
    want: usize,
    seed: u64,
) -> Result<Vec<Pair>, TrajectoryError> {
    let n = op.len();
    if n <= DENSE_MAX.max(3 * want + 30) {
        return dense_pairs(op, stationary, want).ok_or(TrajectoryError::NotConverged {
            cells: n,
            wanted: want,
            converged: 0,
            products: 0,
        });
    }
    let basis = (2 * want + 20).max(BASIS_MIN);
    let mut rng =
        ChaCha8Rng::seed_from_u64(seed ^ 0xd1ff_0000_5eed_0001 ^ (u64::from(op.cells[0]) << 1));
    let mut products = 0;
    let mut found = lanczos(op, &[stationary], want, basis, &mut rng, &mut products)?;
    // Each pass adds one pair larger than the smallest held, so `want` passes
    // suffice and one more finds nothing.
    for _ in 0..=want {
        let deflated: Vec<&[f64]> = std::iter::once(stationary)
            .chain(found.iter().map(|p| p.vector.as_slice()))
            .collect();
        let extra = lanczos(op, &deflated, 1, basis, &mut rng, &mut products)?.remove(0);
        drop(deflated);
        let smallest = found.last().map_or(0.0, |p| p.value.abs());
        if extra.value.abs() <= smallest + 100.0 * TOLERANCE {
            return Ok(found);
        }
        found.push(extra);
        found.sort_by(|a, b| by_magnitude(a.value, b.value));
        found.truncate(want);
    }
    Err(TrajectoryError::NotConverged {
        cells: n,
        wanted: want,
        converged: found.len(),
        products,
    })
}

/// The sign rule: the entry of largest magnitude (the first, if several) is
/// positive.
fn fix_sign(v: &mut [f64]) {
    let mut at = 0;
    for (i, x) in v.iter().enumerate() {
        if x.abs() > v[at].abs() {
            at = i;
        }
    }
    if v[at] < 0.0 {
        for x in v.iter_mut() {
            *x = -*x;
        }
    }
}

/// The diffusion map of a symmetric neighbor graph `K` (the fuzzy
/// connectivities of `pp.neighbors`).
///
/// With `q` the row sums of `K`, the density-normalised kernel is `K'ij =
/// Kij / (qi qj)`, and with `z` the square roots of the row sums of `K'` the
/// symmetric transition matrix is `Tij = K'ij / (zi zj)`. The result holds the
/// `n_comps` eigenpairs of `T` of largest magnitude, listed by decreasing
/// eigenvalue, as Scanpy lists them.
///
/// `T` has one eigenvalue 1 per connected component, with eigenvector `z` on
/// that component and 0 elsewhere. These are written down exactly, in the order
/// of the components' first cells, and are removed from the solver, which works
/// one component at a time. So a disconnected graph gives its eigenvalues with
/// their multiplicities. If there are at least `n_comps` components, only these
/// stationary vectors are returned, for the first `n_comps` of them.
///
/// The solver is Lanczos with full reorthogonalization and thick restarts, in
/// `f64`, applying `T` from `K` without building it. It holds at most
/// `max(2 n_comps + 20, 48) + 1` work vectors and `n_comps` found ones, each
/// no longer than the component solved, and `n_comps` vectors per component for
/// the pooled result. Components of at most `max(128, 3 n_comps + 30)` cells
/// are decomposed densely. The result does not depend on the number of
/// threads. Each eigenvector's entry of largest magnitude is positive. Where
/// eigenvalues are equal, their eigenvectors are one orthonormal basis among
/// many.
///
/// # Errors
/// Returns [`TrajectoryError`] for a malformed or asymmetric graph, a cell
/// without neighbors, an `n_comps` outside `2..n_obs`, or an eigensolver that
/// does not converge.
pub fn diffusion_map(
    graph: Csr<'_>,
    n_comps: usize,
    seed: u64,
) -> Result<DiffusionResult, TrajectoryError> {
    let n = graph.n();
    check_weights(graph)?;
    if n_comps < 2 || n_comps >= n {
        return Err(TrajectoryError::BadComponents { n_comps, n_obs: n });
    }

    let q: Vec<f64> = (0..n)
        .into_par_iter()
        .map(|i| graph.data[graph.row(i)].iter().map(|&w| f64::from(w)).sum())
        .collect();
    let isolated = q.iter().filter(|&&x| x == 0.0).count();
    if isolated > 0 {
        return Err(TrajectoryError::IsolatedCells {
            count: isolated,
            first: q.iter().position(|&x| x == 0.0).unwrap_or(0),
        });
    }
    // z_i² = Σ_j K_ij / (q_i q_j).
    let z: Vec<f64> = (0..n)
        .into_par_iter()
        .map(|i| {
            let sum: f64 = graph
                .row(i)
                .map(|e| f64::from(graph.data[e]) / q[graph.indices[e] as usize])
                .sum();
            (sum / q[i]).sqrt()
        })
        .collect();
    let s: Vec<f64> = q.iter().zip(&z).map(|(a, b)| 1.0 / (a * b)).collect();

    let (components, n_components) = connected_components(graph)?;
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); n_components];
    let mut local = vec![0_u32; n];
    for i in 0..n {
        let c = components[i] as usize;
        local[i] = members[c].len() as u32;
        members[c].push(i as u32);
    }
    let stationary = |c: usize| -> Vec<f64> {
        let mut v: Vec<f64> = members[c].iter().map(|&i| z[i as usize]).collect();
        let norm = dot(&v, &v).sqrt();
        scale(&mut v, 1.0 / norm);
        v
    };

    // (eigenvalue, is stationary, component, rank in the component, vector).
    let mut pool: Vec<(f64, bool, usize, usize, Vec<f64>)> = Vec::new();
    for c in 0..n_components.min(n_comps) {
        pool.push((1.0, true, c, 0, stationary(c)));
    }
    // A stationary pair is never smaller than another, so each component can
    // add at most the places the stationary ones leave.
    let room = n_comps.saturating_sub(n_components);
    if room > 0 {
        for (c, cells) in members.iter().enumerate() {
            let want = room.min(cells.len() - 1);
            if want == 0 {
                continue;
            }
            let op = Operator {
                graph,
                cells,
                local: &local,
                s: &s,
            };
            let found = component_pairs(&op, &stationary(c), want, seed)?;
            for (rank, pair) in found.into_iter().enumerate() {
                pool.push((pair.value.clamp(-1.0, 1.0), false, c, rank, pair.vector));
            }
            // Only the best `n_comps` can be returned.
            pool.sort_by(|a, b| {
                (b.0.abs().total_cmp(&a.0.abs()))
                    .then(b.1.cmp(&a.1))
                    .then(b.0.total_cmp(&a.0))
                    .then((a.2, a.3).cmp(&(b.2, b.3)))
            });
            pool.truncate(n_comps);
        }
    }
    // Decreasing eigenvalue, the stationary pairs first.
    pool.sort_by(|a, b| {
        (b.0.total_cmp(&a.0))
            .then(b.1.cmp(&a.1))
            .then((a.2, a.3).cmp(&(b.2, b.3)))
    });

    let k = pool.len();
    let mut embedding = vec![0.0_f64; n * k];
    let mut eigenvalues = Vec::with_capacity(k);
    for (col, (value, _, c, _, mut vector)) in pool.into_iter().enumerate() {
        eigenvalues.push(value);
        fix_sign(&mut vector);
        for (&i, x) in members[c].iter().zip(vector) {
            embedding[i as usize * k + col] = x;
        }
    }
    Ok(DiffusionResult {
        embedding,
        n_comps: k,
        eigenvalues,
        components,
        n_components,
    })
}

// ---------------------------------------------------------------------------
// Diffusion pseudotime
// ---------------------------------------------------------------------------

/// Eigenvalues from this one up are not rescaled by `λ / (1 − λ)`: Scanpy's
/// rule, which allows for eigenvalues stored as `f32`.
const DPT_UNSCALED_FROM: f64 = 0.9994;

/// Result of [`diffusion_pseudotime`].
#[derive(Debug, Clone, PartialEq)]
pub struct DptResult {
    /// Pseudotime of each cell, from 0 at the root to 1; infinity for a cell
    /// in another connected component.
    pub pseudotime: Vec<f32>,
    /// Non-stationary components of the root's connected component whose
    /// eigenvalue is at least 0.9994, and so were not rescaled.
    pub n_unscaled: usize,
}

/// Diffusion pseudotime from `root`, on the first `n_dcs` components of a
/// diffusion map.
///
/// The squared distance of cell `i` from the root `r` is the sum, over the
/// components with eigenvalue `λ < 0.9994`, of `(λ / (1 − λ) · (v_r − v_i))²`,
/// plus, over the others, of `(v_r − v_i)²`. Cells in another connected
/// component than the root get infinity; the distances are divided by the
/// largest finite one.
///
/// The threshold is Scanpy's. It is meant for the stationary eigenvalues, but
/// it also catches a non-stationary one that close to 1, as a long thin
/// trajectory has. That component then weighs far less than the paper's
/// definition gives it, and the order can be wrong.
///
/// `embedding` is `n_obs × n_comps` row-major and `components` the connected
/// component of each cell, both as [`diffusion_map`] gives them.
///
/// # Errors
/// Returns [`TrajectoryError`] for a root out of range, inconsistent lengths,
/// or no component among the first `n_dcs` that varies within the root's
/// connected component.
pub fn diffusion_pseudotime(
    embedding: &[f32],
    eigenvalues: &[f32],
    components: &[u32],
    n_dcs: usize,
    root: usize,
) -> Result<DptResult, TrajectoryError> {
    let n = components.len();
    let k = eigenvalues.len();
    if n == 0 {
        return Err(TrajectoryError::EmptyGraph);
    }
    if root >= n {
        return Err(TrajectoryError::RootOutOfBounds { root, n_obs: n });
    }
    if embedding.len() != n * k || n_dcs < 2 || n_dcs > k {
        return Err(TrajectoryError::InvalidGraph(format!(
            "n_dcs={n_dcs} must be from 2 to the {k} diffusion components, over {n} cells"
        )));
    }
    let home = components[root];
    let at_root: Vec<f64> = (0..n_dcs)
        .map(|c| f64::from(embedding[root * k + c]))
        .collect();
    let weight: Vec<f64> = eigenvalues[..n_dcs]
        .iter()
        .map(|&v| {
            let l = f64::from(v);
            if l < DPT_UNSCALED_FROM {
                l / (1.0 - l)
            } else {
                1.0
            }
        })
        .collect();

    // A component's stationary vector is one of those that are not zero on it;
    // at least one more is needed for the distances to mean anything.
    let supported: Vec<usize> = (0..n_dcs)
        .filter(|&c| {
            (0..n)
                .into_par_iter()
                .any(|i| components[i] == home && embedding[i * k + c] != 0.0)
        })
        .collect();
    if supported.len() < 2 {
        let n_components = components.iter().max().map_or(0, |&m| m as usize + 1);
        return Err(TrajectoryError::NoComponentForRoot {
            n_dcs,
            n_components,
        });
    }

    let mut distance: Vec<f64> = (0..n)
        .into_par_iter()
        .map(|i| {
            if components[i] != home {
                return f64::INFINITY;
            }
            (0..n_dcs)
                .map(|c| {
                    let d = weight[c] * (at_root[c] - f64::from(embedding[i * k + c]));
                    d * d
                })
                .sum::<f64>()
                .sqrt()
        })
        .collect();
    let largest = distance
        .iter()
        .filter(|d| d.is_finite())
        .fold(0.0_f64, |a, &b| a.max(b));
    if largest > 0.0 {
        for d in &mut distance {
            if d.is_finite() {
                *d /= largest;
            }
        }
    }
    let unscaled = supported
        .iter()
        .filter(|&&c| f64::from(eigenvalues[c]) >= DPT_UNSCALED_FROM)
        .count();
    Ok(DptResult {
        pseudotime: distance.into_iter().map(|d| d as f32).collect(),
        // One of them is the stationary component.
        n_unscaled: unscaled.saturating_sub(1),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A symmetric CSR graph, owned.
    struct G {
        indptr: Vec<u32>,
        indices: Vec<u32>,
        data: Vec<f32>,
    }

    impl G {
        fn from_edges(n: usize, edges: &[(usize, usize, f32)]) -> Self {
            let mut rows: Vec<std::collections::BTreeMap<u32, f32>> =
                vec![std::collections::BTreeMap::new(); n];
            for &(a, b, w) in edges {
                rows[a].insert(b as u32, w);
                rows[b].insert(a as u32, w);
            }
            let mut indptr = vec![0_u32];
            let (mut indices, mut data) = (Vec::new(), Vec::new());
            for row in rows {
                for (j, w) in row {
                    indices.push(j);
                    data.push(w);
                }
                indptr.push(indices.len() as u32);
            }
            Self {
                indptr,
                indices,
                data,
            }
        }

        fn csr(&self) -> Csr<'_> {
            Csr {
                indptr: &self.indptr,
                indices: &self.indices,
                data: &self.data,
            }
        }

        fn n(&self) -> usize {
            self.indptr.len() - 1
        }

        /// The transition matrix, built densely from its definition.
        fn transition(&self) -> Mat<f64> {
            let n = self.n();
            let mut k = Mat::<f64>::zeros(n, n);
            for i in 0..n {
                for e in self.csr().row(i) {
                    k[(i, self.indices[e] as usize)] = f64::from(self.data[e]);
                }
            }
            let q: Vec<f64> = (0..n).map(|i| (0..n).map(|j| k[(i, j)]).sum()).collect();
            let kq = Mat::from_fn(n, n, |i, j| k[(i, j)] / (q[i] * q[j]));
            let z: Vec<f64> = (0..n)
                .map(|i| (0..n).map(|j| kq[(i, j)]).sum::<f64>().sqrt())
                .collect();
            Mat::from_fn(n, n, |i, j| kq[(i, j)] / (z[i] * z[j]))
        }
    }

    /// `count` points in the unit square, each joined to its 8 nearest, offset
    /// by `first`.
    fn cloud(first: usize, count: usize, seed: u64) -> Vec<(usize, usize, f32)> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let p: Vec<(f64, f64)> = (0..count)
            .map(|_| (rng.random::<f64>(), rng.random::<f64>()))
            .collect();
        let mut edges = Vec::new();
        for i in 0..count {
            let mut d: Vec<(f64, usize)> = (0..count)
                .filter(|&j| j != i)
                .map(|j| ((p[i].0 - p[j].0).hypot(p[i].1 - p[j].1), j))
                .collect();
            d.sort_by(|a, b| a.0.total_cmp(&b.0));
            for &(dist, j) in d.iter().take(8) {
                edges.push((first + i, first + j, (-dist * 10.0).exp() as f32));
            }
        }
        edges
    }

    fn chain(first: usize, count: usize) -> Vec<(usize, usize, f32)> {
        (0..count - 1)
            .map(|i| (first + i, first + i + 1, 1.0))
            .collect()
    }

    /// A ring joining each cell to its neighbors one and two steps away, so
    /// that every eigenvalue but the first comes twice.
    fn ring(first: usize, count: usize) -> Vec<(usize, usize, f32)> {
        (0..count)
            .flat_map(|i| {
                [
                    (first + i, first + (i + 1) % count, 1.0),
                    (first + i, first + (i + 2) % count, 1.0),
                ]
            })
            .collect()
    }

    /// Compare with a dense decomposition of the definition: the same
    /// eigenvalues, and vectors that are orthonormal eigenvectors.
    fn check_against_dense(g: &G, n_comps: usize) -> DiffusionResult {
        let n = g.n();
        let r = diffusion_map(g.csr(), n_comps, 0).unwrap();
        let t = g.transition();
        let all = t.as_ref().self_adjoint_eigen(faer::Side::Lower).unwrap();
        let mut expected: Vec<f64> = (0..n).map(|i| all.S()[i]).collect();
        expected.sort_by(|a, b| by_magnitude(*a, *b));
        expected.truncate(n_comps);
        expected.sort_by(|a, b| b.total_cmp(a));
        assert_eq!(r.n_comps, n_comps);
        for (got, want) in r.eigenvalues.iter().zip(&expected) {
            assert!(
                (got - want).abs() < 1e-10,
                "{:?} {expected:?}",
                r.eigenvalues
            );
        }
        let column =
            |c: usize| -> Vec<f64> { (0..n).map(|i| r.embedding[i * n_comps + c]).collect() };
        for (c, &eigenvalue) in r.eigenvalues.iter().enumerate() {
            let v = column(c);
            for (i, x) in v.iter().enumerate() {
                let tv: f64 = (0..n).map(|j| t[(i, j)] * v[j]).sum();
                assert!(
                    (tv - eigenvalue * x).abs() < 1e-8,
                    "column {c} is no eigenvector at cell {i}"
                );
            }
            for d in 0..=c {
                let p: f64 = v.iter().zip(column(d)).map(|(a, b)| a * b).sum();
                let want = if c == d { 1.0 } else { 0.0 };
                assert!((p - want).abs() < 1e-8, "columns {c} and {d}: {p}");
            }
            let at = v.iter().enumerate().fold(
                0,
                |best, (i, x)| if x.abs() > v[best].abs() { i } else { best },
            );
            assert!(v[at] > 0.0, "sign rule, column {c}");
        }
        r
    }

    #[test]
    fn diffusion_map_of_a_small_graph_matches_its_definition() {
        let g = G::from_edges(60, &cloud(0, 60, 1));
        check_against_dense(&g, 10);
    }

    #[test]
    fn lanczos_matches_a_dense_decomposition() {
        let g = G::from_edges(500, &cloud(0, 500, 2));
        let r = check_against_dense(&g, 15);
        assert_eq!(r.eigenvalues[0].to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn a_disconnected_graph_keeps_every_eigenvalue_one() {
        let mut edges = cloud(0, 300, 3);
        edges.extend(cloud(300, 200, 4));
        edges.extend(cloud(500, 40, 5));
        edges.extend(chain(540, 2));
        let g = G::from_edges(542, &edges);
        let r = check_against_dense(&g, 12);
        assert_eq!(r.n_components, 4);
        assert_eq!(&r.eigenvalues[..4], &[1.0; 4]);
        assert!(r.eigenvalues[4] < 1.0);
        // Every vector lives on one component, exactly.
        for c in 0..12 {
            let on: std::collections::BTreeSet<u32> = (0..542)
                .filter(|&i| r.embedding[i * 12 + c] != 0.0)
                .map(|i| r.components[i])
                .collect();
            assert_eq!(on.len(), 1, "column {c}: {on:?}");
        }
    }

    #[test]
    fn more_components_than_asked_for_gives_stationary_vectors() {
        let edges: Vec<_> = (0..5).flat_map(|c| chain(c * 4, 4)).collect();
        let g = G::from_edges(20, &edges);
        let r = diffusion_map(g.csr(), 3, 0).unwrap();
        assert_eq!(r.n_components, 5);
        assert_eq!(r.eigenvalues, vec![1.0; 3]);
    }

    #[test]
    fn two_identical_components_give_equal_pairs() {
        let one = cloud(0, 200, 6);
        let mut edges = one.clone();
        edges.extend(one.iter().map(|&(a, b, w)| (a + 200, b + 200, w)));
        let g = G::from_edges(400, &edges);
        let r = check_against_dense(&g, 10);
        for pair in r.eigenvalues.chunks(2) {
            assert!((pair[0] - pair[1]).abs() < 1e-10, "{:?}", r.eigenvalues);
        }
    }

    #[test]
    fn repeated_eigenvalues_within_a_component_are_all_found() {
        // The dense path and the Lanczos path.
        check_against_dense(&G::from_edges(90, &ring(0, 90)), 9);
        let r = check_against_dense(&G::from_edges(300, &ring(0, 300)), 9);
        for pair in r.eigenvalues[1..].chunks(2) {
            assert!((pair[0] - pair[1]).abs() < 1e-10, "{:?}", r.eigenvalues);
        }
    }

    #[test]
    fn three_identical_branches_give_their_repeated_eigenvalues() {
        // A star of three equal chains: each difference of two branches is an
        // eigenvector, so eigenvalues come twice.
        let mut edges = Vec::new();
        for b in 0..3 {
            edges.push((0, 1 + b * 60, 1.0));
            edges.extend(chain(1 + b * 60, 60));
        }
        check_against_dense(&G::from_edges(181, &edges), 8);
    }

    #[test]
    fn the_same_bytes_for_any_number_of_threads() {
        // Long enough that the vector kernels run in several pieces.
        let n = 3 * CHUNK + 17;
        let edges: Vec<_> = (0..n)
            .flat_map(|i| {
                [1_usize, 2, 137]
                    .into_iter()
                    .map(move |d| (i, (i + d) % n, 1.0 / (d as f32).sqrt()))
            })
            .collect();
        let g = G::from_edges(n, &edges);
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| diffusion_map(g.csr(), 4, 0).unwrap())
        };
        let (a, b) = (run(1), run(8));
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a.eigenvalues), bits(&b.eigenvalues));
        assert_eq!(bits(&a.embedding), bits(&b.embedding));
    }

    fn pseudotime_from(g: &G, root: usize, n_dcs: usize) -> Vec<f32> {
        let r = diffusion_map(g.csr(), n_dcs.max(5), 0).unwrap();
        let v: Vec<f32> = r.embedding.iter().map(|&x| x as f32).collect();
        let e: Vec<f32> = r.eigenvalues.iter().map(|&x| x as f32).collect();
        diffusion_pseudotime(&v, &e, &r.components, n_dcs, root)
            .unwrap()
            .pseudotime
    }

    fn increasing(t: &[f32], cells: impl Iterator<Item = usize>) -> bool {
        let along: Vec<f32> = cells.map(|i| t[i]).collect();
        along.windows(2).all(|w| w[0] < w[1])
    }

    // The distances are taken on eigenvectors of the symmetric matrix, which
    // carry the square root of each cell's weight. Cells whose weight differs
    // from their neighbors' (tips and branch points) can therefore be out of
    // order by a step, so the order is asked of the cells away from them.
    // The trajectories are short enough that no eigenvalue but the first
    // reaches `DPT_UNSCALED_FROM`.

    #[test]
    fn pseudotime_follows_a_line() {
        let g = G::from_edges(60, &chain(0, 60));
        let t = pseudotime_from(&g, 0, 10);
        assert_eq!(t[0], 0.0);
        assert!(increasing(&t, 2..57), "{t:?}");
        assert!(t[57..].iter().all(|&x| x > t[45]), "{t:?}");
    }

    #[test]
    fn pseudotime_runs_out_along_both_arms_of_a_y() {
        // A stem of 40 cells, then arms of 30 and 20 from its end.
        let mut edges = chain(0, 40);
        edges.push((39, 40, 1.0));
        edges.extend(chain(40, 30));
        edges.push((39, 70, 1.0));
        edges.extend(chain(70, 20));
        let g = G::from_edges(90, &edges);
        let t = pseudotime_from(&g, 0, 10);
        assert!(increasing(&t, 2..37), "{t:?}");
        assert!(increasing(&t, 42..67), "{t:?}");
        assert!(increasing(&t, 72..87), "{t:?}");
        assert!(t[42] > t[36] && t[72] > t[36], "{t:?}");
        assert!(t[67] > t[87], "{t:?}");
    }

    #[test]
    fn eigenvalues_from_0_9994_are_not_rescaled() {
        // Three cells; the columns are made up, not eigenvectors.
        let embedding = [0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.5, -0.5, -0.5];
        let eigenvalues = [1.0, 0.9995, 0.5];
        let r = diffusion_pseudotime(&embedding, &eigenvalues, &[0, 0, 0], 3, 0).unwrap();
        assert_eq!(r.n_unscaled, 1);
        let t = r.pseudotime;
        // λ/(1−λ) is 1 for the third; the first two are taken as they are.
        let one = (0.5_f64.powi(2) + 0.5_f64.powi(2)).sqrt();
        let two = (1.0_f64 + 1.0).sqrt();
        assert!((f64::from(t[1]) - one / two).abs() < 1e-7, "{t:?}");
        assert_eq!((t[0], t[2]), (0.0, 1.0));
    }

    #[test]
    fn pseudotime_runs_both_ways_round_a_ring() {
        let g = G::from_edges(200, &ring(0, 200));
        let t = pseudotime_from(&g, 0, 11);
        assert!(increasing(&t, 0..=100));
        for i in 1..100 {
            assert!(
                (t[i] - t[200 - i]).abs() < 1e-4,
                "{i}: {} {}",
                t[i],
                t[200 - i]
            );
        }
    }

    #[test]
    fn pseudotime_is_infinite_off_the_root_component() {
        let mut edges = chain(0, 30);
        edges.extend(chain(30, 20));
        let g = G::from_edges(50, &edges);
        let t = pseudotime_from(&g, 0, 6);
        assert!(t[..30].iter().all(|x| x.is_finite()));
        assert!(t[30..].iter().all(|x| x.is_infinite()));
    }

    #[test]
    fn pseudotime_refuses_a_component_without_a_vector_of_its_own() {
        let mut edges = chain(0, 100);
        edges.extend(chain(100, 3));
        let g = G::from_edges(103, &edges);
        let r = diffusion_map(g.csr(), 5, 0).unwrap();
        let v: Vec<f32> = r.embedding.iter().map(|&x| x as f32).collect();
        let e: Vec<f32> = r.eigenvalues.iter().map(|&x| x as f32).collect();
        // Of the first three, two are stationary and one belongs to the long
        // chain.
        let short = diffusion_pseudotime(&v, &e, &r.components, 3, 101);
        assert_eq!(
            short,
            Err(TrajectoryError::NoComponentForRoot {
                n_dcs: 3,
                n_components: 2
            })
        );
    }

    #[test]
    fn graphs_a_diffusion_map_cannot_use_are_refused() {
        let g = G::from_edges(5, &chain(0, 4));
        assert_eq!(
            diffusion_map(g.csr(), 2, 0).unwrap_err(),
            TrajectoryError::IsolatedCells { count: 1, first: 4 }
        );
        let g = G::from_edges(4, &chain(0, 4));
        for n_comps in [1, 4, 9] {
            assert_eq!(
                diffusion_map(g.csr(), n_comps, 0).unwrap_err(),
                TrajectoryError::BadComponents { n_comps, n_obs: 4 }
            );
        }
        let lopsided = Csr {
            indptr: &[0, 1, 2, 3],
            indices: &[1, 0, 0],
            data: &[1.0, 1.0, 1.0],
        };
        assert!(matches!(
            diffusion_map(lopsided, 2, 0),
            Err(TrajectoryError::InvalidGraph(m)) if m.contains("symmetric")
        ));
        let unsorted = Csr {
            indptr: &[0, 2, 3, 4],
            indices: &[2, 1, 0, 0],
            data: &[1.0; 4],
        };
        assert!(matches!(
            diffusion_map(unsorted, 2, 0),
            Err(TrajectoryError::InvalidGraph(m)) if m.contains("sorted")
        ));
        let negative = Csr {
            indptr: &[0, 1, 2],
            indices: &[1, 0],
            data: &[-1.0, -1.0],
        };
        assert!(diffusion_map(negative, 2, 0).is_err());
    }

    #[test]
    fn paga_compares_edges_with_chance() {
        // Three groups of 3, 3 and 2 cells. Directed edges, one entry each.
        let labels = [0, 0, 0, 1, 1, 1, 2, 2];
        let rows: [&[u32]; 8] = [
            &[1, 2],
            &[0, 3],
            &[0, 1],
            &[4, 2],
            &[3, 5],
            &[4, 6],
            &[7, 0],
            &[6, 5],
        ];
        let mut indptr = vec![0_u32];
        let mut indices = Vec::new();
        for r in rows {
            indices.extend_from_slice(r);
            indptr.push(indices.len() as u32);
        }
        let r = paga(&indptr, &indices, &labels, 3).unwrap();
        // Leaving: 6, 6, 4 edges. Between: (0,1) 2, (0,2) 1, (1,2) 2.
        let expected = |a: f64, na: f64, b: f64, nb: f64| (a * nb + b * na) / 7.0;
        let c01 = 2.0 / expected(6.0, 3.0, 6.0, 3.0);
        let c02 = 1.0 / expected(6.0, 3.0, 4.0, 2.0);
        let c12 = 2.0 / expected(6.0, 3.0, 4.0, 2.0);
        assert_eq!(r.group_sizes, vec![3, 3, 2]);
        assert_eq!(r.connectivities.indptr, vec![0, 2, 4, 6]);
        assert_eq!(r.connectivities.indices, vec![1, 2, 0, 2, 0, 1]);
        assert_eq!(r.connectivities.data, vec![c01, c02, c01, c12, c02, c12]);
        // c12 > c01 > c02, so the tree drops (0, 2).
        assert!(c12 > c01 && c01 > c02);
        assert_eq!(r.tree.indptr, vec![0, 1, 2, 2]);
        assert_eq!(r.tree.indices, vec![1, 2]);
        assert_eq!(r.tree.data, vec![c01, c12]);
    }

    #[test]
    fn paga_refuses_labels_out_of_range() {
        let err = paga(&[0, 1, 2], &[1, 0], &[0, 2], 2).unwrap_err();
        assert_eq!(err, TrajectoryError::BadLabel { n_groups: 2 });
    }

    fn make_linear_graph(n: usize) -> NeighborGraph {
        // 0 -> 1 -> 2 -> ... -> n-1 (a linear chain)
        let mut indptr = vec![0u32];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for i in 0..n {
            if i + 1 < n {
                indices.push((i + 1) as u32);
                data.push(1.0);
            }
            indptr.push(indices.len() as u32);
        }
        NeighborGraph {
            indptr,
            indices,
            data,
            n_obs: n,
        }
    }

    #[test]
    fn graph_pseudotime_linear_chain() {
        let graph = make_linear_graph(10);
        let result = graph_pseudotime(&graph, 0).unwrap();
        assert_eq!(result.pseudotime[0], 0.0);
        assert_eq!(result.pseudotime[9], 1.0);
        assert_eq!(result.n_reachable, 10);
        for i in 1..10 {
            assert!(result.pseudotime[i] > result.pseudotime[i - 1]);
        }
    }

    #[test]
    fn graph_pseudotime_from_middle() {
        let graph = make_linear_graph(11);
        let result = graph_pseudotime(&graph, 5).unwrap();
        assert_eq!(result.pseudotime[5], 0.0);
        assert!((result.pseudotime[0] - result.pseudotime[10]).abs() < 1e-5);
    }

    #[test]
    fn cluster_connectivity_counts_edges_between_clusters() {
        let graph = make_linear_graph(6);
        let r = cluster_connectivity(&graph, &[0, 0, 0, 1, 1, 1], 2).unwrap();
        assert_eq!(r.cluster_sizes, vec![3, 3]);
        assert_eq!(r.connectivities, vec![1.0, 1.0 / 6.0, 1.0 / 6.0, 1.0]);
    }
}

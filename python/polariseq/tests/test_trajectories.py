"""Diffusion map, diffusion pseudotime, PAGA and the two graph summaries.

The eigenpairs are checked against a dense ``numpy.linalg.eigh`` of the
transition matrix written here from its definition; the rest against Scanpy on
the same graph, and against made-up data whose order is known.
"""

from __future__ import annotations

import warnings

import numpy as np
import polariseq as ps
import pytest


def analysis(points: np.ndarray, **kw):
    """An analysis whose neighbor graph is built on ``points``."""
    a = ps.AnnData(np.zeros((len(points), 1), dtype=np.float32))
    a.obsm["X_pca"] = np.ascontiguousarray(points, dtype=np.float32)
    ps.pp.neighbors(a, n_neighbors=15, **kw)
    return a


def curve(t: np.ndarray, noise: float, seed: int = 1) -> np.ndarray:
    base = np.stack([np.sin(3 * t + k * 0.3) * 3 for k in range(10)], axis=1)
    return base + np.random.default_rng(seed).normal(0, noise, base.shape)


def clusters(n: int, seed: int = 1) -> np.ndarray:
    """Overlapping groups: a connected graph with no long trajectory."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 2.5, (6, 10))
    return centres[rng.integers(0, 6, n)] + rng.normal(0, 1.6, (n, 10))


def apart(seed: int = 1) -> np.ndarray:
    """Three clouds far from each other: three connected components."""
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.normal(0, 1, (m, 10)) + off
                           for m, off in ((350, 0), (230, 60), (120, -60))])


def transition(k) -> np.ndarray:
    """Coifman and Lafon's density correction, then the symmetric transition matrix."""
    k = k.toarray().astype(np.float64)
    q = k.sum(axis=1)
    k = k / np.outer(q, q)
    z = np.sqrt(k.sum(axis=1))
    return k / np.outer(z, z)


def dense_pairs(a, n_comps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Of all dense eigenpairs, the ``n_comps`` of largest absolute value, listed
    decreasing; and the whole spectrum with its vectors."""
    w, v = np.linalg.eigh(transition(a.obsp["connectivities"]))
    largest = np.argsort(-np.abs(w))[:n_comps]
    return w[largest[np.argsort(-w[largest])]], w, v


def outside_eigenspace(x: np.ndarray, evals: np.ndarray, w: np.ndarray, v: np.ndarray) -> float:
    """The largest part of a column of ``x`` outside the dense eigenspace of its
    eigenvalue (so a sign, or a rotation among equal eigenvalues, costs nothing)."""
    worst = 0.0
    for column, value in zip(x.T.astype(np.float64), evals, strict=True):
        basis = v[:, np.abs(w - value) < 1e-5]
        worst = max(worst, np.abs(column - basis @ (basis.T @ column)).max())
    return worst


# ── diffusion map ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("points", [clusters(700), apart()], ids=["connected", "three components"])
def test_diffmap_matches_a_dense_solver(points) -> None:
    a = analysis(points)
    ps.tl.diffmap(a)
    x, evals = a.obsm["X_diffmap"], a.uns["diffmap_evals"]
    assert x.dtype == evals.dtype == np.float32 and x.shape == (a.n_obs, 15)
    assert np.all(np.diff(evals) <= 0)
    want, w, v = dense_pairs(a, 15)
    # float32 keeps an eigenvalue near 1 to 6e-8.
    np.testing.assert_allclose(evals, want, atol=2e-7)
    assert outside_eigenspace(x, evals, w, v) < 1e-6
    for column in x.T:
        assert column[np.argmax(np.abs(column))] > 0, "the sign rule"
    again = analysis(points)
    ps.tl.diffmap(again)
    assert again.obsm["X_diffmap"].tobytes() == x.tobytes()


def test_diffmap_refuses_what_it_cannot_do() -> None:
    a = analysis(clusters(60))
    with pytest.raises(ValueError, match="n_comps"):
        ps.tl.diffmap(a, n_comps=60)
    with pytest.raises(ValueError, match="n_comps"):
        ps.tl.diffmap(a, n_comps=1)
    k = a.obsp["connectivities"].tolil()
    k[3, :] = 0
    k[:, 3] = 0
    a.obsp["connectivities"] = k.tocsr()
    with pytest.raises(ValueError, match="no neighbor"):
        ps.tl.diffmap(a)


def test_diffmap_warns_when_every_component_is_stationary() -> None:
    a = analysis(apart())
    with pytest.warns(UserWarning, match="3 connected components"):
        ps.tl.diffmap(a, n_comps=3)


# ── against Scanpy on the same graph ─────────────────────────────────────────


@pytest.mark.parametrize("points", [clusters(700), curve(np.linspace(0, 1, 700), 0.15), apart()],
                         ids=["clusters", "line", "three components"])
def test_agrees_with_scanpy(points) -> None:
    sc = pytest.importorskip("scanpy")
    pytest.importorskip("igraph")
    a = analysis(points)
    ps.tl.leiden(a)
    s = a.to_anndata()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ps.tl.diffmap(a)
        ps.tl.dpt(a, root=0)
        ps.tl.paga(a)
        sc.tl.diffmap(s, n_comps=15)
        s.uns["iroot"] = 0
        sc.tl.dpt(s)
        sc.tl.paga(s, groups="leiden")
    np.testing.assert_allclose(a.uns["diffmap_evals"], s.uns["diffmap_evals"], atol=2e-7)

    ours, theirs = a.obs["dpt_pseudotime"], np.asarray(s.obs["dpt_pseudotime"])
    finite = np.isfinite(ours)
    np.testing.assert_array_equal(finite, np.isfinite(theirs))
    # Both start from float32 eigenpairs, whose rounding the weight
    # eval / (1 - eval), up to 1,700, magnifies: 2e-5 was the largest measured.
    np.testing.assert_allclose(ours[finite], theirs[finite], atol=1e-4)

    for key in ("connectivities", "connectivities_tree"):
        mine, scanpys = a.uns["paga"][key].toarray(), s.uns["paga"][key].toarray()
        if key == "connectivities_tree":  # the direction a tree edge is stored in is arbitrary
            mine, scanpys = np.maximum(mine, mine.T), np.maximum(scanpys, scanpys.T)
        np.testing.assert_allclose(mine, scanpys, atol=1e-12)


# ── pseudotime ───────────────────────────────────────────────────────────────


def test_dpt_orders_a_line() -> None:
    t = np.linspace(0, 1, 120)
    a = analysis(curve(t, 0.02))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no eigenvalue near the threshold, nothing unreachable
        ps.tl.dpt(a, root=0)
    time = a.obs["dpt_pseudotime"]
    assert time.dtype == np.float32 and time[0] == 0 and time.max() == 1
    # The ends can be a step out of order: an eigenvector carries the root of a
    # cell's weight, which is small there (the same in Scanpy).
    assert np.all(np.diff(time[10:110]) > 0)
    assert a.uns["iroot"] == 0 and a.uns["dpt"] == {"n_dcs": 10, "root": 0, "n_reachable": 120}


def test_dpt_orders_a_branching_and_a_ring() -> None:
    step = np.arange(40) / 40
    trunk = np.stack([step, 0 * step], axis=1)
    up = np.stack([1 + 0.7 * step[:30], 0.7 * step[:30]], axis=1)
    down = np.stack([1 + 0.7 * step[:20], -0.7 * step[:20]], axis=1)
    y = analysis(np.concatenate([trunk, up, down]) * 10)
    ps.tl.dpt(y, root=0)
    time = y.obs["dpt_pseudotime"]
    for arm in (np.arange(5, 40), np.arange(45, 65), np.arange(75, 87)):
        assert np.all(np.diff(time[arm]) > 0), arm[0]
    assert time[40:70].max() > time[39] and time[70:].max() > time[39]

    angle = 2 * np.pi * np.arange(100) / 100
    ring = analysis(np.stack([np.cos(angle), np.sin(angle)], axis=1) * 10)
    ps.tl.dpt(ring, root=0)
    time = ring.obs["dpt_pseudotime"]
    assert np.all(np.diff(time[:50]) > 0) and np.all(np.diff(time[51:]) < 0)


def test_dpt_warns_on_a_long_trajectory() -> None:
    a = analysis(curve(np.linspace(0, 1, 3000), 0.15))
    with pytest.warns(UserWarning, match="0.9994"):
        ps.tl.dpt(a, root=0)


def test_dpt_in_another_component_is_infinite() -> None:
    a = analysis(apart())
    with pytest.warns(UserWarning, match="350 of 700 cells are in another"):
        ps.tl.dpt(a, root=0)
    time = a.obs["dpt_pseudotime"]
    assert np.all(np.isfinite(time[:350])) and np.all(np.isinf(time[350:]))
    assert a.uns["dpt"]["n_reachable"] == 350


def test_dpt_root() -> None:
    a = analysis(clusters(100))
    with pytest.raises(ValueError, match="no root cell"):
        ps.tl.dpt(a)
    assert "X_diffmap" not in a.obsm
    for bad in (100, -1, 2.0, True, "nobody"):
        with pytest.raises(ValueError, match="dpt:"):
            ps.tl.dpt(a, root=bad)
    ps.tl.dpt(a, root=a.obs_names[7])
    assert a.uns["iroot"] == 7 and a.obs["dpt_pseudotime"][7] == 0
    first = a.obs["dpt_pseudotime"].copy()
    ps.tl.dpt(a)  # uns['iroot']
    np.testing.assert_array_equal(a.obs["dpt_pseudotime"], first)
    with pytest.raises(ValueError, match="n_dcs"):
        ps.tl.dpt(a, n_dcs=1)
    with pytest.raises(ValueError, match="holds 15 components"):
        ps.tl.dpt(a, n_dcs=20)


def test_dpt_does_not_use_the_map_of_an_older_graph() -> None:
    points = clusters(300)
    a = analysis(points)
    ps.tl.diffmap(a, n_comps=12, seed=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ps.tl.dpt(a, root=0)
    ps.pp.neighbors(a, n_neighbors=30)
    with pytest.warns(UserWarning, match="neighbor graph has changed"):
        ps.tl.dpt(a)
    assert a.obsm["X_diffmap"].shape[1] == 12 and a.uns["diffmap"]["seed"] == 3
    fresh = analysis(points)
    ps.pp.neighbors(fresh, n_neighbors=30)
    ps.tl.diffmap(fresh, n_comps=12, seed=3)
    ps.tl.dpt(fresh, root=0)
    np.testing.assert_array_equal(a.obs["dpt_pseudotime"], fresh.obs["dpt_pseudotime"])

    del a.uns["diffmap"]  # a map from elsewhere
    with pytest.warns(UserWarning, match="not made by ps.tl.diffmap"):
        ps.tl.dpt(a)


# ── PAGA ─────────────────────────────────────────────────────────────────────


def by_hand():
    """Three groups of three cells and a handmade directed graph."""
    sp = pytest.importorskip("scipy.sparse")
    edges = [(0, 1), (1, 0), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (6, 7), (7, 8),
             (2, 3), (3, 2), (5, 6)]
    rows, columns = zip(*edges, strict=True)
    a = ps.AnnData(np.zeros((9, 1), dtype=np.float32))
    a.obsp["distances"] = sp.csr_matrix((np.ones(12, np.float32), (rows, columns)), shape=(9, 9))
    a.obs["g"] = np.repeat([0, 1, 2], 3)
    return a


def test_paga_by_hand() -> None:
    a = by_hand()
    ps.tl.paga(a, groupby="g")
    # Outgoing edges: 5, 5 and 2; 3 cells each. Expected edges between two groups
    # are (e_i n_j + e_j n_i) / 8; found are 2, 1 and 0.
    want = np.array([[0, 8 / 15, 0], [8 / 15, 0, 8 / 21], [0, 8 / 21, 0]])
    np.testing.assert_allclose(a.uns["paga"]["connectivities"].toarray(), want, atol=1e-12)
    tree = a.uns["paga"]["connectivities_tree"].toarray()
    np.testing.assert_allclose(tree, np.triu(want), atol=1e-12)
    assert a.uns["paga"]["groups"] == a.uns["paga"]["groupby"] == "g"
    assert list(a.uns["paga"]["cluster_sizes"]) == list(a.uns["g_sizes"]) == [3, 3, 3]


@pytest.mark.parametrize("column", [
    ["b10", "b2", "a", "b10", "b2", "a", "B1", "b2", "a"],
    [10, 2, 1, 10, 2, 1, 3, 2, 1],
    [10.0, 2.0, 1.0, 10.0, 2.0, 1.0, 3.0, 2.0, 1.0],
])
def test_paga_orders_groups_as_scanpy_does(column) -> None:
    anndata = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")
    a = by_hand()
    a.obs["g"] = np.asarray(column)
    ps.tl.paga(a, groupby="g")
    if isinstance(column[0], str):
        # AnnData makes text columns categorical in this order.
        theirs = anndata.AnnData(np.zeros((9, 1), np.float32),
                                 obs=pd.DataFrame({"g": column}, index=[str(i) for i in range(9)]))
        theirs.strings_to_categoricals()
        order = list(theirs.obs["g"].cat.categories)
    else:
        order = sorted(set(column))
    sizes = [column.count(group) for group in order]
    assert list(a.uns["paga"]["cluster_sizes"]) == sizes
    exported = a.to_anndata()
    assert list(exported.obs["g"].cat.categories) == [str(g) for g in order]


def test_paga_keeps_a_categorical_columns_categories() -> None:
    pd = pytest.importorskip("pandas")
    a = by_hand()
    a.obs["g"] = pd.Categorical(np.repeat(["z", "y", "x"], 3), categories=["z", "none", "y", "x"])
    ps.tl.paga(a, groupby="g")
    assert list(a.uns["paga"]["cluster_sizes"]) == [3, 0, 3, 3]
    matrix = a.uns["paga"]["connectivities"].toarray()
    assert matrix.shape == (4, 4) and not matrix[1].any()
    assert matrix[0, 2] == pytest.approx(8 / 15)


def test_paga_refuses_missing_values_and_fractions() -> None:
    a = by_hand()
    a.obs["g"] = np.arange(9) / 2
    with pytest.raises(ValueError, match="fractions"):
        ps.tl.paga(a, groupby="g")
    a.obs["g"] = np.array([np.nan] + [1.0] * 8)
    with pytest.raises(ValueError, match="missing values"):
        ps.tl.paga(a, groupby="g")


# ── the graph summaries ──────────────────────────────────────────────────────


def test_graph_pseudotime_and_cluster_connectivity() -> None:
    a = by_hand()
    ps.tl.graph_pseudotime(a, root=0)
    time = a.obs["graph_pseudotime"]
    assert time[0] == 0 and time.max() == 1 and "dpt_pseudotime" not in a.obs
    assert a.uns["graph_pseudotime"] == {"root": 0, "n_reachable": 9}
    ps.tl.cluster_connectivity(a, groupby="g")
    matrix = a.uns["cluster_connectivity"]["connectivities"]
    # 2 edges between groups 0 and 1, over their 6 cells.
    assert matrix[0, 1] == matrix[1, 0] == pytest.approx(2 / 6)
    assert np.all(np.diag(matrix) == 1) and "paga" not in a.uns


# ── saving and exporting ─────────────────────────────────────────────────────


def results(a) -> dict:
    return {
        "diffmap": a.obsm["X_diffmap"],
        "evals": a.uns["diffmap_evals"],
        "dpt": np.asarray(a.obs["dpt_pseudotime"]),
        "paga": a.uns["paga"]["connectivities"].toarray(),
        "tree": a.uns["paga"]["connectivities_tree"].toarray(),
    }


def assert_same(got, want: dict) -> None:
    for key, value in results(got).items():
        np.testing.assert_array_equal(value, want[key], err_msg=key)


def plot_on(exported) -> None:
    """Scanpy's plots run on an export as it is."""
    sc = pytest.importorskip("scanpy")
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Positions are given because scanpy's own layout needs igraph, an optional package.
        n_groups = exported.uns["paga"]["connectivities"].shape[0]
        angle = 2 * np.pi * np.arange(n_groups) / n_groups
        sc.pl.paga(exported, pos=np.column_stack([np.cos(angle), np.sin(angle)]), show=False)
        sc.pl.diffmap(exported, color="dpt_pseudotime", show=False)
    plt.close("all")


def test_save_and_export(proj, tmp_path) -> None:
    anndata = pytest.importorskip("anndata")
    a = analysis(clusters(300))
    ps.tl.leiden(a)
    a.obs["kind"] = np.array(["t2", "t10", "b"])[np.asarray(a.obs["leiden"]) % 3]
    ps.tl.dpt(a, root=5)
    ps.tl.paga(a)
    want = results(a)

    a.save("trajectory")
    back = ps.load(proj.path, "trajectory")
    assert_same(back, want)
    assert back.uns["iroot"] == 5
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the loaded graph is the same one
        ps.tl.dpt(back)
    assert_same(back, want)

    exported = a.to_anndata()
    assert_same(exported, want)
    plot_on(exported)

    a.write_h5ad(tmp_path / "trajectory.h5ad")
    read = anndata.read_h5ad(tmp_path / "trajectory.h5ad")
    assert_same(read, want)
    assert read.uns["iroot"] == 5 and read.uns["paga"]["groups"] == "leiden"
    plot_on(read)

    ps.tl.paga(a, groupby="kind")  # names, not numbers
    a.write_h5ad(tmp_path / "kind.h5ad")
    read = anndata.read_h5ad(tmp_path / "kind.h5ad")
    assert list(read.obs["kind"].cat.categories) == ["b", "t2", "t10"]
    plot_on(read)


def test_export_of_a_categorical_clustering() -> None:
    pd = pytest.importorskip("pandas")
    a = analysis(clusters(100))
    a.obs["leiden"] = pd.Categorical(np.arange(100) % 3)
    assert list(a.to_anndata().obs["leiden"].cat.categories) == [0, 1, 2]

"""Analytic Pearson residuals against ``scanpy.experimental.pp``: the same selected genes, residual
variances and ranks from the raw counts, with and without batches, in memory, out of core and after
the matrix has been normalized; and the same dense residuals and PCA.

One intended difference: with ``clip=None`` and a ``batch_key``, Scanpy clips every batch at the square
root of the first batch's cell count. Each batch here is clipped at its own, so the batched
comparisons with Scanpy pass an explicit clip."""

import warnings

import numpy as np
import polariseq as ps
import pytest

FIXTURE = "tests/data/medium_10kx2k.h5ad"
N_TOP = 400


def _batches(n: int) -> np.ndarray:
    """Three batches of unequal size, fixed so every run sees the same split."""
    rng = np.random.default_rng(7)
    return rng.choice(np.array(["a", "b", "c"]), size=n, p=[0.5, 0.3, 0.2])


def _reference():
    """The fixture as an AnnData for Scanpy."""
    pytest.importorskip("scanpy")
    return ps.read_h5ad(FIXTURE, mode="memory").to_anndata()


def _scanpy_hvg(ref, batch: bool, n_top: int = N_TOP, **kw):
    pd = pytest.importorskip("pandas")
    from scanpy.experimental.pp import highly_variable_genes

    if batch:
        ref.obs["batch"] = pd.Categorical(_batches(ref.n_obs))
        kw["batch_key"] = "batch"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        highly_variable_genes(ref, n_top_genes=n_top, flavor="pearson_residuals", **kw)
    return ref.var


def _ours(batch: bool, mode: str = "memory", normalize: bool = False, n_top: int = N_TOP, **kw):
    a = ps.read_h5ad(FIXTURE, mode=mode)
    if batch:
        a.obs["batch"] = _batches(a.n_obs)
    if normalize:
        ps.pp.normalize_total(a, target_sum=1e4)
        ps.pp.log1p(a)
    ps.pp.highly_variable_genes(a, n_top_genes=n_top, flavor="pearson_residuals",
                                batch_key="batch" if batch else None, **kw)
    return a


def _same(var, ref, batch: bool, n_top: int = N_TOP) -> None:
    for key in ("means", "variances", "residual_variances"):
        np.testing.assert_allclose(var[key], ref[key], rtol=1e-9, atol=1e-12, err_msg=key)
    hv = np.asarray(var["highly_variable"], dtype=bool)
    hv_ref = np.asarray(ref["highly_variable"], dtype=bool)
    assert hv.sum() == hv_ref.sum() == n_top
    np.testing.assert_array_equal(hv, hv_ref)
    np.testing.assert_array_equal(var["highly_variable_rank"], ref["highly_variable_rank"])
    for key in ("highly_variable_nbatches", "highly_variable_intersection"):
        if batch:
            np.testing.assert_array_equal(var[key], ref[key], err_msg=key)
        else:
            assert key not in var


SETTINGS = {
    "default": {},
    "theta10": {"theta": 10.0},
    "poisson": {"theta": np.inf},
    "clip5": {"theta": 100.0, "clip": 5.0},
}


@pytest.mark.parametrize("name", SETTINGS)
def test_genes_match_scanpy(name) -> None:
    kw = SETTINGS[name]
    _same(_ours(False, **kw).var, _scanpy_hvg(_reference(), False, **kw), False)


@pytest.mark.parametrize("kw", [{"clip": 40.0}, {"theta": 10.0, "clip": 5.0}], ids=["clip40", "theta10"])
def test_batched_genes_match_scanpy(kw) -> None:
    a = _ours(True, **kw)
    _same(a.var, _scanpy_hvg(_reference(), True, **kw), True)
    assert a.uns["hvg"] == {"flavor": "pearson_residuals", "n_top_genes": N_TOP,
                            "theta": kw.get("theta", 100.0), "clip": kw["clip"], "batch_key": "batch"}


@pytest.mark.parametrize("batch", [False, True], ids=["one", "three"])
def test_out_of_core_matches_scanpy(proj, batch) -> None:
    kw = {"clip": 40.0} if batch else {}
    ref = _scanpy_hvg(_reference(), batch, **kw)
    _same(_ours(batch, mode="out-of-core", **kw).var, ref, batch)


@pytest.mark.parametrize("batch", [False, True], ids=["one", "three"])
def test_after_normalizing_the_counts_are_read_from_the_file(batch) -> None:
    kw = {"clip": 40.0} if batch else {}
    ref = _scanpy_hvg(_reference(), batch, **kw)
    _same(_ours(batch, normalize=True, **kw).var, ref, batch)


def test_after_filtering_the_file_is_read_for_the_kept_cells_and_genes() -> None:
    """Cell totals are over the genes kept in the analysis, as Scanpy sees them."""
    from scanpy.experimental.pp import highly_variable_genes

    a = ps.read_h5ad(FIXTURE, mode="memory")
    keep_cells = np.arange(a.n_obs) % 5 != 0
    keep_genes = np.arange(a.n_vars) % 3 != 0
    a = a[keep_cells, keep_genes]
    ref = a.to_anndata()
    highly_variable_genes(ref, n_top_genes=N_TOP, flavor="pearson_residuals")
    ps.pp.normalize_total(a)
    ps.pp.highly_variable_genes(a, n_top_genes=N_TOP, flavor="pearson_residuals")
    _same(a.var, ref.var, False)


def test_default_clip_is_each_batchs_own() -> None:
    """``clip=None`` with batches equals running each batch alone with clip=sqrt(its cells)."""
    ref = _reference()
    labels = _batches(ref.n_obs)
    parts = []
    for b in ("a", "b", "c"):
        one = ref[labels == b].copy()
        parts.append(np.asarray(_scanpy_hvg(one, False, clip=np.sqrt(one.n_obs))["residual_variances"]))
    parts = np.array(parts)
    a = _ours(True)
    np.testing.assert_allclose(a.var["residual_variances"], parts.mean(axis=0), rtol=1e-9)
    ranks = np.argsort(np.argsort(-parts, axis=1), axis=1)
    np.testing.assert_array_equal(a.var["highly_variable_nbatches"], (ranks < N_TOP).sum(axis=0))
    assert a.uns["hvg"]["clip"] is None


def _with_gaps():
    """Counts in three batches where one gene is absent from one batch and one from every cell."""
    rng = np.random.default_rng(11)
    counts = rng.poisson(rng.gamma(0.5, 2.0, size=80), size=(600, 80)).astype(np.float32)
    labels = np.array(["a", "b", "c"])[np.arange(600) % 3]
    counts[labels == "b", 4] = 0
    counts[:, 9] = 0
    return counts, labels


def test_a_gene_absent_from_a_batch_matches_scanpy(tmp_path) -> None:
    anndata = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")
    sparse = pytest.importorskip("scipy.sparse")
    from scanpy.experimental.pp import highly_variable_genes

    counts, labels = _with_gaps()
    ref = anndata.AnnData(sparse.csr_matrix(counts))
    ref.obs["batch"] = pd.Categorical(labels)
    highly_variable_genes(ref, n_top_genes=30, flavor="pearson_residuals", batch_key="batch", clip=10.0)
    a = ps.AnnData(counts.copy())
    a.obs["batch"] = labels
    ps.pp.highly_variable_genes(a, n_top_genes=30, flavor="pearson_residuals", batch_key="batch",
                                clip=10.0)
    _same(a.var, ref.var, True, n_top=30)
    assert a.var["residual_variances"][9] == 0


def test_a_cell_with_no_counts_has_zero_residuals() -> None:
    """Scanpy divides 0 by 0 there and gives NaN; here the residual is 0 and the cell still counts."""
    counts, _ = _with_gaps()
    counts[3] = 0
    a = ps.AnnData(counts.copy())
    ps.pp.highly_variable_genes(a, n_top_genes=30, flavor="pearson_residuals")
    assert np.isfinite(a.var["residual_variances"]).all()
    ps.pp.normalize_pearson_residuals(a)
    assert np.isfinite(a.X).all()
    assert not a.X[3].any()
    assert not a.X[:, 9].any()


def _selected(mode: str, dtype=np.float64, **kw):
    """Ours with the top genes kept and turned into residuals, and Scanpy's residuals of the same.

    Scanpy does its arithmetic in the dtype of X, so ``dtype=float64`` gives its exact values."""
    from scanpy.experimental.pp import normalize_pearson_residuals

    ref = _reference()
    a = ps.read_h5ad(FIXTURE, mode=mode)
    ps.pp.highly_variable_genes(a, n_top_genes=N_TOP, flavor="pearson_residuals", subset=True)
    hv = np.asarray(_scanpy_hvg(ref, False)["highly_variable"], dtype=bool)
    ref = ref[:, hv].copy()
    ref.X = ref.X.astype(dtype)
    normalize_pearson_residuals(ref, **kw)
    ps.pp.normalize_pearson_residuals(a, **kw)
    return a, ref


@pytest.mark.parametrize("kw", [{}, {"theta": 10.0, "clip": 3.0}, {"theta": np.inf}],
                         ids=["default", "theta10-clip3", "poisson"])
def test_residuals_match_scanpy(kw) -> None:
    a, ref = _selected("memory", **kw)
    assert a.X.dtype == np.float32
    assert a.X.shape == ref.X.shape
    # The exact values rounded to float32: at most one unit in the last place apart.
    np.testing.assert_array_max_ulp(a.X, np.asarray(ref.X, dtype=np.float32), maxulp=1)
    assert a.uns["pearson_residuals_normalization"] == {
        "theta": kw.get("theta", 100.0), "clip": kw.get("clip"), "computed_on": "adata.X"}


def test_residuals_match_scanpy_on_float32_counts() -> None:
    """On float32 counts Scanpy rounds mu and the variance to float32 on the way, which is a few
    units in the last place; ours are computed in float64 and rounded once."""
    a, ref = _selected("memory", dtype=np.float32)
    np.testing.assert_allclose(a.X, ref.X, rtol=5e-7, atol=0)


@pytest.mark.parametrize("mode", ["memory", "out-of-core"])
def test_pca_on_the_residuals_matches_scanpy(mode, proj) -> None:
    sc = pytest.importorskip("scanpy")
    a, ref = _selected(mode)
    np.testing.assert_array_max_ulp(a.X, np.asarray(ref.X, dtype=np.float32), maxulp=1)
    ref.X = np.asarray(ref.X, dtype=np.float32)
    ps.pp.pca(a, n_components=10)
    sc.pp.pca(ref, n_comps=10, svd_solver="arpack")
    np.testing.assert_allclose(a.uns["pca"]["variance_ratio"], ref.uns["pca"]["variance_ratio"],
                               rtol=1e-4)
    ours, theirs = np.asarray(a.obsm["X_pca"]), ref.obsm["X_pca"]
    agree = np.abs(np.sum(ours * theirs, axis=0)) / (
        np.linalg.norm(ours, axis=0) * np.linalg.norm(theirs, axis=0))
    assert agree.min() > 0.9999


def test_residuals_are_not_taken_for_counts(tmp_path) -> None:
    a = ps.read_h5ad(FIXTURE, mode="memory")
    ps.pp.normalize_pearson_residuals(a)
    with pytest.raises(ValueError, match="raw counts"):
        ps.pp.normalize_pearson_residuals(a)
    with pytest.raises(ValueError, match="raw counts"):
        ps.pp.scrublet(a)
    before = np.array(a.X)
    for step in (ps.pp.normalize_total, ps.pp.log1p, ps.pp.renormalize):
        with pytest.raises(ValueError, match="Pearson residuals"):
            step(a)
    np.testing.assert_array_equal(a.X, before)
    # Gene selection goes back to the counts in the file.
    ps.pp.highly_variable_genes(a, n_top_genes=N_TOP, flavor="pearson_residuals")
    _same(a.var, _scanpy_hvg(_reference(), False), False)


def test_normalized_input_is_refused() -> None:
    a = ps.read_h5ad(FIXTURE, mode="memory")
    ps.pp.normalize_total(a)
    with pytest.raises(ValueError, match="raw counts"):
        ps.pp.normalize_pearson_residuals(a)
    counts, _ = _with_gaps()
    b = ps.AnnData(counts)
    ps.pp.normalize_total(b)
    with pytest.raises(ValueError, match="raw counts"):
        ps.pp.highly_variable_genes(b, n_top_genes=20, flavor="pearson_residuals")


def test_non_integers_warn() -> None:
    counts, _ = _with_gaps()
    for step in (lambda a: ps.pp.highly_variable_genes(a, n_top_genes=20, flavor="pearson_residuals"),
                 ps.pp.normalize_pearson_residuals):
        with pytest.warns(UserWarning, match="raw counts"):
            step(ps.AnnData(counts * 0.5))


def test_a_matrix_over_the_budget_is_refused(proj) -> None:
    a = ps.read_h5ad(FIXTURE, mode="memory")
    size = a.n_obs * a.n_vars * 4
    ps.set_budget(ram_gb=0.5 * size / 2**30)
    with pytest.raises(MemoryError, match="Select genes first"):
        ps.pp.normalize_pearson_residuals(a)
    ps.set_budget(ram_gb=2 * size / 2**30)
    with pytest.warns(ps.BudgetWarning):
        ps.pp.normalize_pearson_residuals(a)


@pytest.mark.parametrize(("kw", "message"), [
    ({"theta": 0}, "theta"), ({"theta": -1.0}, "theta"), ({"theta": np.nan}, "theta"),
    ({"clip": -1.0}, "clip"), ({"clip": np.nan}, "clip"), ({"span": 0.3}, "span"),
    ({"min_cells": 3}, "min_cells"), ({"n_bins": 20}, "n_bins"),
])
def test_bad_arguments(kw, message) -> None:
    a = ps.read_h5ad(FIXTURE, mode="memory")
    with pytest.raises(ValueError, match=message):
        ps.pp.highly_variable_genes(a, n_top_genes=50, flavor="pearson_residuals", **kw)
    if set(kw) <= {"theta", "clip"}:
        with pytest.raises(ValueError, match=message):
            ps.pp.normalize_pearson_residuals(a, **kw)


@pytest.mark.parametrize("flavor", ["seurat", "seurat_v3", "scarf"])
@pytest.mark.parametrize("kw", [{"theta": 100.0}, {"clip": 5.0}], ids=["theta", "clip"])
def test_theta_and_clip_belong_to_pearson_residuals(flavor, kw) -> None:
    a = ps.read_h5ad(FIXTURE, mode="memory")
    with pytest.raises(ValueError, match="theta and clip"):
        ps.pp.highly_variable_genes(a, n_top_genes=50, flavor=flavor, **kw)

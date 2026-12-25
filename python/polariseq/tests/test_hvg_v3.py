"""``flavor="seurat_v3"`` in ``ps.pp.highly_variable_genes`` against Scanpy's: the same genes, ranks
and normalized variances from the raw counts, with and without batches, in memory, out of core and
after the matrix has been normalized.

Ranks may differ only between genes whose normalized variances tie within a batch: Scanpy ranks with
numpy's unstable argsort, whose order among equal values depends on the platform's sort routine.
Integer counts make such ties common (two genes with the same counts in a batch tie exactly)."""

import numpy as np
import polariseq as ps
import pytest

FIXTURE = "tests/data/medium_10kx2k.h5ad"
N_TOP = 400


def _batches(n: int) -> np.ndarray:
    """Three batches of unequal size, fixed so every run sees the same split."""
    rng = np.random.default_rng(7)
    return rng.choice(np.array(["a", "b", "c"]), size=n, p=[0.5, 0.3, 0.2])


def _scanpy(flavor: str, batch: bool):
    sc = pytest.importorskip("scanpy")
    pd = pytest.importorskip("pandas")
    pytest.importorskip("skmisc")
    ref = ps.read_h5ad(FIXTURE, mode="memory").to_anndata()
    kw = {}
    if batch:
        ref.obs["batch"] = pd.Categorical(_batches(ref.n_obs))
        kw["batch_key"] = "batch"
    sc.pp.highly_variable_genes(ref, n_top_genes=N_TOP, flavor=flavor, **kw)
    return ref.var


def _ours(flavor: str, batch: bool, mode: str = "memory", normalize: bool = False):
    a = ps.read_h5ad(FIXTURE, mode=mode)
    if batch:
        a.obs["batch"] = _batches(a.n_obs)
    if normalize:
        ps.pp.normalize_total(a, target_sum=1e4)
        ps.pp.log1p(a)
    ps.pp.highly_variable_genes(a, n_top_genes=N_TOP, flavor=flavor,
                                batch_key="batch" if batch else None)
    return a


def _tied_genes(batch: bool) -> np.ndarray:
    """Genes whose normalized variance in some batch is within 1e-12 of another gene's, computed
    the way Scanpy computes it, from public functions only."""
    pd = pytest.importorskip("pandas")
    from scanpy.get import aggregate
    from skmisc.loess import loess

    ref = ps.read_h5ad(FIXTURE, mode="memory").to_anndata()
    labels = _batches(ref.n_obs) if batch else np.zeros(ref.n_obs, dtype=int)
    ref.obs["k"] = pd.Categorical(labels)
    agg = aggregate(ref, by="k", func=["mean", "var"])
    x = ref.X.tocsr()
    tied = np.zeros(ref.n_vars, dtype=bool)
    for b in np.unique(labels):
        row = np.flatnonzero(np.asarray(agg.obs["k"] == b))[0]
        mean = np.asarray(agg.layers["mean"][row]).ravel()
        var = np.asarray(agg.layers["var"][row]).ravel()
        fit, varying = np.zeros(ref.n_vars), var > 0
        model = loess(np.log10(mean[varying]), np.log10(var[varying]), span=0.3, degree=2)
        model.fit()
        fit[varying] = model.outputs.fitted_values
        sd = np.sqrt(10**fit)
        xb = x[labels == b]
        n = xb.shape[0]
        capped = np.minimum(xb.data.astype(np.float64), (sd * np.sqrt(n) + mean)[xb.indices])
        total = np.bincount(xb.indices, weights=capped, minlength=ref.n_vars)
        square = np.bincount(xb.indices, weights=capped**2, minlength=ref.n_vars)
        ngv = (n * mean**2 + square - 2 * total * mean) / ((n - 1) * sd**2)
        order = np.argsort(ngv)
        close = np.abs(np.diff(ngv[order])) <= 1e-12 * np.abs(ngv[order][1:])
        tied[order[1:][close]] = tied[order[:-1][close]] = True
    return tied


def _same(a, ref, batch: bool) -> None:
    var = a.var
    hv = np.asarray(var["highly_variable"], dtype=bool)
    hv_ref = np.asarray(ref["highly_variable"], dtype=bool)
    assert hv.sum() == hv_ref.sum() == N_TOP
    assert np.array_equal(hv, hv_ref)
    for key in ("means", "variances"):
        np.testing.assert_allclose(var[key], ref[key], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(var["variances_norm"], ref["variances_norm"], rtol=1e-12, atol=1e-15)
    rank, rank_ref = np.asarray(var["highly_variable_rank"]), np.asarray(ref["highly_variable_rank"])
    assert np.array_equal(np.isnan(rank), np.isnan(rank_ref))
    differ = ~np.isnan(rank) & (rank != rank_ref)
    if differ.any():
        assert np.abs(rank - rank_ref)[differ].max() <= 1
        loose = np.flatnonzero(differ & ~_tied_genes(batch))
        assert loose.size == 0, f"genes {loose[:10]} rank differently without a tie"
    if batch:
        np.testing.assert_array_equal(var["highly_variable_nbatches"], ref["highly_variable_nbatches"])
    else:
        assert "highly_variable_nbatches" not in var


CASES = [("seurat_v3", False), ("seurat_v3", True), ("seurat_v3_paper", False), ("seurat_v3_paper", True)]


@pytest.mark.parametrize(("flavor", "batch"), CASES, ids=[f"{f}-batch{int(b)}" for f, b in CASES])
def test_every_gene_matches_scanpy(flavor, batch) -> None:
    ref = _scanpy(flavor, batch)
    a = _ours(flavor, batch)
    _same(a, ref, batch)
    assert a.uns["hvg"]["flavor"] == flavor
    assert a.uns["hvg"].get("batch_key") == ("batch" if batch else None)


def test_out_of_core_matches_scanpy(proj) -> None:
    ref = _scanpy("seurat_v3", True)
    _same(_ours("seurat_v3", True, mode="out-of-core"), ref, True)


def test_after_normalizing_the_counts_are_read_from_the_file() -> None:
    ref = _scanpy("seurat_v3", False)
    _same(_ours("seurat_v3", False, normalize=True), ref, False)


def test_subset_and_include() -> None:
    a = ps.read_h5ad(FIXTURE, mode="memory")
    ps.pp.highly_variable_genes(a, n_top_genes=50, flavor="seurat_v3")
    low = [str(a.var_names[i]) for i in np.argsort(np.asarray(a.var["variances_norm"]))[:2]]
    b = ps.read_h5ad(FIXTURE, mode="memory")
    ps.pp.highly_variable_genes(b, n_top_genes=50, flavor="seurat_v3", include=low, subset=True)
    assert b.n_vars == 52
    assert set(low) <= set(map(str, b.var_names))
    assert b.uns["hvg"]["include_added"] == low


def test_bad_arguments() -> None:
    a = ps.read_h5ad(FIXTURE, mode="memory")
    with pytest.raises(ValueError, match="min_cells"):
        ps.pp.highly_variable_genes(a, n_top_genes=50, flavor="seurat_v3", min_cells=3)
    with pytest.raises(ValueError, match="batch_key"):
        ps.pp.highly_variable_genes(a, n_top_genes=50, flavor="seurat", batch_key="x")
    with pytest.raises(ValueError, match="span"):
        ps.pp.highly_variable_genes(a, n_top_genes=50, flavor="seurat_v3", span=0.0)
    with pytest.raises((KeyError, ValueError), match="nope"):
        ps.pp.highly_variable_genes(a, n_top_genes=50, flavor="seurat_v3", batch_key="nope")


def test_one_cell_batch_is_refused() -> None:
    a = ps.read_h5ad(FIXTURE, mode="memory")
    b = np.array(["a"] * a.n_obs, dtype=object)
    b[0] = "lonely"
    a.obs["batch"] = b
    with pytest.raises(ValueError, match="'lonely'.*one cell"):
        ps.pp.highly_variable_genes(a, n_top_genes=50, flavor="seurat_v3", batch_key="batch")


def test_normalized_matrix_without_a_file_is_refused() -> None:
    counts = ps.read_h5ad(FIXTURE, mode="memory").X.to_scipy().toarray().astype(np.float32)
    b = ps.AnnData(counts)
    ps.pp.normalize_total(b, target_sum=1e4)
    with pytest.raises(ValueError, match="raw counts"):
        ps.pp.highly_variable_genes(b, n_top_genes=50, flavor="seurat_v3")


def test_loess_fit_matches_skmisc() -> None:
    skmisc = pytest.importorskip("skmisc.loess")
    from polariseq._polariseq import loess_fit

    rng = np.random.default_rng(3)
    x = np.sort(rng.uniform(-2, 3, 800))
    y = np.sin(x) + 0.3 * rng.normal(size=x.size)
    x[100:140] = x[100]  # ties
    model = skmisc.loess(x, y, span=0.3, degree=2)
    model.fit()
    np.testing.assert_allclose(np.asarray(loess_fit(x, y, 0.3)), model.outputs.fitted_values,
                               rtol=0, atol=1e-10)

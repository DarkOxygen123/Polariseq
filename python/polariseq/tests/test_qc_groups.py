"""Quality metrics by gene group (mitochondrial, ribosomal, haemoglobin) and MAD outlier filtering."""

import numpy as np
import pandas as pd
import polariseq as ps
import pytest
import scipy.sparse as sp

MITO = ["MT-CO1", "MT-ND1", "mt-Nd2"]  # human and mouse spellings
RIBO = ["RPS3", "RPL10A", "RPLP0", "RPSA", "Rpl13", "RPS4X"]
HB = ["HBB", "HBA1", "Hbb-bs", "Hba-a1"]
LOOKALIKES = ["RPS6KA1", "Rps6kb1", "MRPL12", "MRPS5", "HBEGF", "HBP1", "HBS1L", "MTOR"]
GENES = MITO + RIBO + HB + LOOKALIKES + [f"G{i}" for i in range(30)]


def _counts(seed: int = 0, n: int = 200) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.poisson(rng.uniform(0.5, 6.0, size=len(GENES)), size=(n, len(GENES))).astype(np.float32)


def _share(X: np.ndarray, names: list[str]) -> np.ndarray:
    cols = [GENES.index(g) for g in names]
    return X[:, cols].sum(axis=1) / X.sum(axis=1) * 100


def _make(kind: str, X: np.ndarray, tmp_path):
    if kind == "dense":
        return ps.AnnData(X=X.copy(), var_names=GENES)
    a = ps.AnnData(X=ps.SparseMatrix.from_scipy(sp.csr_matrix(X)), var_names=GENES,
                   obs_names=[f"c{i}" for i in range(X.shape[0])])
    if kind == "sparse":
        return a
    path = tmp_path / "groups.h5ad"
    a.write_h5ad(path)
    return ps.read_h5ad(str(path), mode="out-of-core")


def test_the_default_patterns_take_the_group_and_leave_the_lookalikes() -> None:
    assert [g for g, m in zip(GENES, ps._mito_mask(GENES, "MT-"), strict=True) if m] == MITO
    assert [g for g, m in zip(GENES, ps._name_mask(GENES, ps.RIBO_PATTERN), strict=True) if m] == RIBO
    assert [g for g, m in zip(GENES, ps._name_mask(GENES, ps.HB_PATTERN), strict=True) if m] == HB
    assert ps._name_mask(["G1", "G2"], ps.HB_PATTERN) is None
    assert ps._mito_mask(GENES, None) is None


@pytest.mark.parametrize("kind", ["dense", "sparse", "out-of-core"])
def test_group_shares_equal_the_counts_by_hand(proj, tmp_path, kind) -> None:
    X = _counts()
    a = _make(kind, X, tmp_path)
    ps.pp.calculate_qc_metrics(a)
    for col, names in [("pct_counts_mt", MITO), ("pct_counts_ribo", RIBO), ("pct_counts_hb", HB)]:
        np.testing.assert_allclose(np.asarray(a.obs[col], dtype=np.float64), _share(X, names),
                                   rtol=1e-5, err_msg=col)
    np.testing.assert_array_equal(np.asarray(a.obs["n_counts"]), X.sum(axis=1))
    np.testing.assert_array_equal(np.asarray(a.obs["n_genes"]), (X > 0).sum(axis=1))


def test_a_pattern_of_none_writes_no_share(proj, tmp_path) -> None:
    a = _make("sparse", _counts(), tmp_path)
    ps.pp.calculate_qc_metrics(a, ribo_pattern=None, hb_pattern=None)
    assert "pct_counts_mt" in a.obs
    assert "pct_counts_ribo" not in a.obs and "pct_counts_hb" not in a.obs


def _two_batches(seed: int = 1, n: int = 100):
    """Batch a near 1,000 counts per cell, batch b near 8,000, and one cell of a as deep as b."""
    rng = np.random.default_rng(seed)
    depth = np.r_[np.full(n, 1.0), np.full(n, 8.0)] * rng.lognormal(0, 0.1, size=2 * n)
    depth[0] = 8.0
    X = rng.poisson(np.outer(depth, np.full(len(GENES), 1000 / len(GENES)))).astype(np.float32)
    return X, np.repeat(["a", "b"], n)


def _far(v: np.ndarray, nmads: float, upper_only: bool = False) -> np.ndarray:
    """scater's isOutlier with type both (or higher): beyond nmads x 1.4826 x MAD of the median."""
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med))
    if mad == 0:
        return np.zeros(len(v), dtype=bool)
    return ((v - med) if upper_only else np.abs(v - med)) > nmads * mad


def test_mad_outliers_follow_the_scaled_mad_rule(proj, tmp_path) -> None:
    X = _counts(n=300)
    X[5] = np.floor(X[5] * 0.1)  # a nearly empty cell
    a = _make("sparse", X, tmp_path)
    ps.pp.calculate_qc_metrics(a)
    a.obs["idx"] = np.arange(a.n_obs)
    far = (_far(np.log1p(X.sum(axis=1).astype(np.float64)), 2.5)
           | _far(np.log1p((X > 0).sum(axis=1).astype(np.float64)), 2.5)
           | _far(_share(X, MITO), 2.5, upper_only=True))
    assert far[5] and 0 < far.sum() < 30
    ps.pp.filter_cells(a, nmads=2.5)
    np.testing.assert_array_equal(np.asarray(a.obs["idx"]), np.flatnonzero(~far))


def test_batch_key_judges_each_cell_within_its_batch(proj, tmp_path) -> None:
    X, batch = _two_batches()
    whole, per_batch = _make("sparse", X, tmp_path), _make("sparse", X, tmp_path)
    for a in (whole, per_batch):
        a.obs["batch"] = pd.Categorical(batch)
        a.obs["idx"] = np.arange(a.n_obs)
        ps.pp.calculate_qc_metrics(a)
    ps.pp.filter_cells(whole, nmads=3)
    ps.pp.filter_cells(per_batch, nmads=3, batch_key="batch")
    assert 0 in np.asarray(whole.obs["idx"])  # as deep as batch b, so ordinary among all cells
    assert 0 not in np.asarray(per_batch.obs["idx"])  # eight times its own batch's depth


def test_mt_share_is_judged_on_its_upper_side_only(proj, tmp_path) -> None:
    X, _ = _two_batches()
    mt = [GENES.index(g) for g in MITO]
    X[:, mt] = 0
    X[:100, mt] = 1  # batch a has a little mitochondrial signal, b none at all
    X[1, mt] = 200  # a dying cell
    a = _make("sparse", X, tmp_path)
    a.obs["batch"] = pd.Categorical(np.repeat(["a", "b"], 100))
    a.obs["idx"] = np.arange(a.n_obs)
    ps.pp.calculate_qc_metrics(a)
    ps.pp.filter_cells(a, nmads=3, batch_key="batch")
    kept = np.asarray(a.obs["idx"])
    assert 1 not in kept
    assert 0 not in kept  # removed for its depth, as in the test above
    assert len(kept) >= 190


def test_bad_mad_arguments_are_refused(proj, tmp_path) -> None:
    a = _make("sparse", _counts(), tmp_path)
    ps.pp.calculate_qc_metrics(a)
    with pytest.raises(ValueError, match="batch_key needs nmads"):
        ps.pp.filter_cells(a, batch_key="batch")
    with pytest.raises(ValueError, match="above 0"):
        ps.pp.filter_cells(a, nmads=0)
    with pytest.raises(KeyError, match="nope"):
        ps.pp.filter_cells(a, nmads=3, batch_key="nope")

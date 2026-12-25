"""``ps.tl.score_genes`` against ``scanpy.tl.score_genes``: same bins, same draws, same scores."""

import numpy as np
import polariseq as ps
import pytest

FIXTURE = "tests/data/medium_10kx2k.h5ad"
SETS = (
    ["gene_3", "gene_17", "gene_400", "gene_1999"],  # spread over the expression range
    ["gene_5"],
    [f"gene_{i}" for i in range(100, 160)],  # more genes than one bin holds
)


def _log_normalized():
    a = ps.read_h5ad(FIXTURE, mode="memory")
    ps.pp.normalize_total(a, target_sum=1e4)
    ps.pp.log1p(a)
    return a


@pytest.mark.parametrize("ctrl_as_ref", [True, False])
@pytest.mark.parametrize("genes", SETS, ids=["spread", "one", "sixty"])
def test_scores_match_scanpy(genes, ctrl_as_ref) -> None:
    sc = pytest.importorskip("scanpy")
    a = _log_normalized()
    ref = a.to_anndata()
    ref.X = ref.X.astype(np.float64)  # scanpy 1.11 sums 32-bit input in 32 bits, off by 1e-7
    ps.tl.score_genes(a, genes, score_name="s", ctrl_as_ref=ctrl_as_ref, seed=7)
    sc.tl.score_genes(ref, genes, score_name="s", ctrl_as_ref=ctrl_as_ref, random_state=7)
    np.testing.assert_allclose(np.asarray(a.obs["s"], dtype=np.float64),
                               ref.obs["s"].to_numpy(), rtol=1e-6, atol=1e-9)


def test_dense_and_sparse_give_the_same_scores() -> None:
    a = _log_normalized()
    d = ps.AnnData(X=np.asarray(a.X.to_scipy().toarray()), var_names=list(a.var_names))
    genes = SETS[0]
    ps.tl.score_genes(a, genes, score_name="s")
    ps.tl.score_genes(d, genes, score_name="s")
    np.testing.assert_allclose(np.asarray(a.obs["s"]), np.asarray(d.obs["s"]), rtol=1e-9, atol=1e-12)


def test_controls_follow_expression_not_chance() -> None:
    # The most expressed genes, scored against controls of similar expression, sit at most half as
    # far from zero as against controls drawn from all genes (what score_genes did before 0.2.3).
    a = _log_normalized()
    means = np.asarray(a.X.mean(axis=0)).ravel()
    top_idx = np.argsort(means)[-20:]
    ps.tl.score_genes(a, [a.var_names[i] for i in top_idx], score_name="s")
    matched_gap = abs(float(np.mean(a.obs["s"])))
    unmatched_gap = means[top_idx].mean() - np.delete(means, top_idx).mean()
    assert matched_gap < 0.5 * unmatched_gap  # 0.28 on this fixture


def test_seed_is_reproducible_and_matters() -> None:
    a = _log_normalized()
    genes = SETS[0]
    ps.tl.score_genes(a, genes, score_name="x", seed=1)
    ps.tl.score_genes(a, genes, score_name="y", seed=1)
    ps.tl.score_genes(a, genes, score_name="z", seed=2)
    np.testing.assert_array_equal(np.asarray(a.obs["x"]), np.asarray(a.obs["y"]))
    assert not np.array_equal(np.asarray(a.obs["x"]), np.asarray(a.obs["z"]))


@pytest.mark.parametrize("kw", [{"n_bins": 1}, {"ctrl_size": 0}])
def test_bad_arguments_are_refused(kw) -> None:
    a = _log_normalized()
    with pytest.raises(ValueError, match="score_genes"):
        ps.tl.score_genes(a, SETS[0], **kw)

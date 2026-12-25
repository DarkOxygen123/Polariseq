"""``ps.tl.rank_genes_groups`` against ``scanpy.tl.rank_genes_groups``: the same statistic, p-value,
adjusted p-value, log fold change and expressing share for every gene, by either test, against the
rest or against one group."""

import numpy as np
import polariseq as ps
import pytest
from polariseq._polariseq import rank_genes_groups as _rank

FIXTURE = "tests/data/medium_10kx2k.h5ad"
FIELDS = ("scores", "pvals", "pvals_adj", "logfoldchanges", "pts")


def _grouped():
    """The fixture log-normalized, with four groups that differ in depth, so many genes separate them."""
    a = ps.read_h5ad(FIXTURE, mode="memory")
    depth = np.asarray(a.X.to_scipy().sum(axis=1)).ravel()
    ps.pp.normalize_total(a, target_sum=1e4)
    ps.pp.log1p(a)
    cuts = np.quantile(depth, [0.25, 0.5, 0.75])
    a.obs["grp"] = np.digitize(depth, cuts).astype(str)
    return a


def _by_gene(res: dict, group: str) -> dict:
    """``{field: {gene: value}}`` for one group of a stored ranking (Scanpy's or ours)."""
    scanpy = "names" in res
    names = [str(n) for n in res["names"][group]] if scanpy else res[group]["names"]
    out = {}
    for f in FIELDS:
        if scanpy and f == "pts":  # Scanpy keeps the shares as a gene-indexed table
            vals = res["pts"][group].reindex(names)
        else:
            vals = res[f][group] if scanpy else res[group][f]
        out[f] = dict(zip(names, np.asarray(vals, dtype=np.float64), strict=True))
    return out


CASES = [
    ("wilcoxon", False, "rest"),
    ("wilcoxon", True, "rest"),
    ("wilcoxon", False, "1"),
    ("wilcoxon", True, "1"),
    ("t-test", False, "rest"),
    ("t-test", False, "1"),
]


@pytest.mark.parametrize(("method", "tie_correct", "reference"), CASES,
                         ids=[f"{m}-tie{int(t)}-{r}" for m, t, r in CASES])
def test_every_gene_matches_scanpy(method, tie_correct, reference) -> None:
    sc = pytest.importorskip("scanpy")
    pd = pytest.importorskip("pandas")
    a = _grouped()
    ref = a.to_anndata()
    ref.obs["grp"] = pd.Categorical(ref.obs["grp"].astype(str))
    n = a.n_vars
    ps.tl.rank_genes_groups(a, groupby="grp", method=method, tie_correct=tie_correct,
                            reference=reference, n_genes=n)
    kw = {"tie_correct": tie_correct} if method == "wilcoxon" else {}
    sc.tl.rank_genes_groups(ref, "grp", method=method, reference=reference, n_genes=n, pts=True, **kw)
    ours, theirs = a.uns["rank_genes_groups"], ref.uns["rank_genes_groups"]
    groups = list(theirs["names"].dtype.names)
    assert sorted(ours) == sorted(groups)
    for g in groups:
        got, want = _by_gene(ours, g), _by_gene(theirs, g)
        assert set(got["scores"]) == set(want["scores"]), g
        genes = sorted(want["scores"])
        for f in FIELDS:
            w = np.array([want[f][x] for x in genes])
            o = np.array([got[f][x] for x in genes])
            np.testing.assert_allclose(o, w, rtol=2e-4, atol=1e-6, err_msg=f"{method} {g} {f}")
    assert a.uns["rank_genes_groups_params"]["method"] == method


def test_the_streamed_rank_sums_do_not_depend_on_the_budget() -> None:
    """Wilcoxon ranks are summed over runs of genes small enough for the budget; a budget that forces
    one gene at a time must give the same result as one that holds the whole matrix."""
    a = _grouped()
    names, codes = np.unique(np.asarray(a.obs["grp"]), return_inverse=True)
    labels = codes.astype(np.uint32)
    k = len(names)
    whole = _rank(a.X, labels, k, method="wilcoxon")
    tiny = _rank(a.X, labels, k, method="wilcoxon", max_entries=1)
    for g, h in zip(whole["groups"], tiny["groups"], strict=True):
        np.testing.assert_array_equal(g["gene_indices"], h["gene_indices"])
        np.testing.assert_array_equal(g["scores"], h["scores"])


def test_against_a_group_the_other_groups_take_no_part() -> None:
    """With a reference group, a group left out of ``groups`` neither appears nor changes the others."""
    a = _grouped()
    ps.tl.rank_genes_groups(a, groupby="grp", method="wilcoxon", reference="0", n_genes=a.n_vars)
    full = a.uns["rank_genes_groups"]["2"]
    ps.tl.rank_genes_groups(a, groupby="grp", method="wilcoxon", reference="0", groups=["2"],
                            n_genes=a.n_vars)
    assert list(a.uns["rank_genes_groups"]) == ["2"]
    one = a.uns["rank_genes_groups"]["2"]
    assert one["names"] == full["names"]
    np.testing.assert_array_equal(one["scores"], full["scores"])


def test_markers_filters_by_fold_change_share_and_p() -> None:
    a = _grouped()
    ps.tl.rank_genes_groups(a, groupby="grp", method="wilcoxon", n_genes=200)
    full = ps.get.markers(a, n=200)
    lfc, pct, p = full["logfoldchange"].median(), full["pct"].median(), full["pval_adj"].quantile(0.75)
    want = full[(full["logfoldchange"] >= lfc) & (full["pct"] >= pct) & (full["pval_adj"] <= p)]
    got = ps.get.markers(a, n=200, min_logfoldchange=lfc, min_pct=pct, max_pval_adj=p)
    assert 0 < len(got) < len(full)
    # The same genes in the same order, each keeping its place in the full ranking.
    assert got.reset_index(drop=True).equals(want.reset_index(drop=True))
    top = ps.get.markers(a, n=3, min_logfoldchange=lfc)
    assert top.groupby("group").size().max() <= 3


def test_an_unknown_method_is_refused() -> None:
    a = _grouped()
    with pytest.raises(ValueError, match="wilcoxon"):
        ps.tl.rank_genes_groups(a, groupby="grp", method="logreg")

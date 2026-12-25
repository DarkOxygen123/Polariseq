"""Gene-set enrichment: ``ps.gene_sets``, ``tl.gsea``, ``tl.ora`` and their plots.

The compiled parts (the running sum, the null and the hypergeometric tail) are
checked against fgsea and scipy in ``test_enrichment_native.py``. These tests
cover what the Python side decides: which table is read how, which questions are
refused, and that the answer on planted data is the planted one.
"""

from __future__ import annotations

import gzip
import itertools
import warnings

import numpy as np
import polariseq as ps
import pytest
from polariseq import plotting

pd = pytest.importorskip("pandas")
stats = pytest.importorskip("scipy.stats")

UP = "HALLMARK_INTERFERON_ALPHA_RESPONSE"
DOWN = "HALLMARK_MYOGENESIS"
TRUE_LABELS = ["control", "treated"] * 4

# 200 genes G0..G199 with a statistic that falls from 5 to -5
GENES = [f"G{i}" for i in range(200)]
SETS = {"top": GENES[:20], "middle": GENES[90:110], "bottom": GENES[180:]}
STAT = np.linspace(5.0, -5.0, 200)
PADJ = np.r_[np.full(15, 0.001), np.full(170, 0.5), np.full(15, 0.001)]


def _gsea(table, **kw):
    kw.setdefault("min_size", 5)
    return ps.tl.gsea(table, kw.pop("sets", SETS), **kw)


def _table(**extra):
    """A table of one comparison in the columns of ``ps.bulk.compare``."""
    frame = {"comparison": "b vs a", "gene": GENES, "log2_fold_change": STAT / 2,
             "t": STAT, "p_value": PADJ, "adj_p_value": PADJ}
    frame.update(extra)
    return pd.DataFrame(frame)


def _nes(result):
    return result.set_index("set")["nes"]


# ---- gene sets --------------------------------------------------------------

def test_hallmark_ships_for_human_and_mouse():
    human, mouse = ps.gene_sets(), ps.gene_sets("hallmark", species="mouse")
    for sets in (human, mouse):
        assert len(sets) == 50
        assert all(name.startswith("HALLMARK_") for name in sets)
        assert all(len(genes) == len(set(genes)) >= 30 for genes in sets.values())
    assert "STAT1" in human["HALLMARK_INTERFERON_GAMMA_RESPONSE"]
    assert "Stat1" in mouse["HALLMARK_INTERFERON_GAMMA_RESPONSE"]


@pytest.mark.parametrize("zipped", [False, True])
def test_a_gmt_file_is_read(tmp_path, zipped):
    text = "one\tdescription\tA\tB\tA\n\ntwo\t\tC\n"
    path = tmp_path / ("s.gmt.gz" if zipped else "s.gmt")
    path.write_bytes(gzip.compress(text.encode()) if zipped else text.encode())
    assert ps.gene_sets(path) == {"one": ["A", "B"], "two": ["C"]}
    assert ps.gene_sets(str(path)) == ps.gene_sets(path)


def test_gene_set_errors(tmp_path):
    bad, twice, empty = tmp_path / "bad.gmt", tmp_path / "twice.gmt", tmp_path / "empty.gmt"
    bad.write_text("one\tA\n")
    twice.write_text("one\t\tA\none\t\tB\n")
    empty.write_text("\n")
    with pytest.raises(ValueError, match="line 1 .* is not a GMT line"):
        ps.gene_sets(bad)
    with pytest.raises(ValueError, match="'one' appears twice"):
        ps.gene_sets(twice)
    with pytest.raises(ValueError, match="holds no gene sets"):
        ps.gene_sets(empty)
    with pytest.raises(FileNotFoundError, match="no file"):
        ps.gene_sets(tmp_path / "absent.gmt")
    with pytest.raises(ValueError, match="is a folder"):
        ps.gene_sets(tmp_path)
    with pytest.raises(KeyError, match="unknown source 'halmark'.*Did you mean 'hallmark'"):
        ps.gene_sets("halmark")
    with pytest.raises(ValueError, match="species 'human' and 'mouse'"):
        ps.gene_sets(species="rat")
    with pytest.raises(ValueError, match="is one string"):
        _gsea(_table(), sets={"a": "G1"})
    with pytest.raises(ValueError, match="sets is empty"):
        _gsea(_table(), sets={})


# ---- planted pathways on a bulk table ---------------------------------------

@pytest.fixture(scope="module")
def study():
    """Eight samples of counts. In every second one, one Hallmark set is up and
    another down by 0.8 in log2."""
    hallmark = ps.gene_sets()
    genes = sorted({g for v in hallmark.values() for g in v})[::3]
    genes = sorted(set(genes) | set(hallmark[UP]) | set(hallmark[DOWN])
                   | {f"OTHER{i}" for i in range(1500)})
    rs = np.random.RandomState(1)
    mean = np.exp(rs.uniform(1.0, 7.0, len(genes)))
    effect = np.zeros(len(genes))
    effect[np.isin(genes, hallmark[UP])] = 0.8
    effect[np.isin(genes, hallmark[DOWN]) & ~np.isin(genes, hallmark[UP])] = -0.8
    mu = mean[None, :] * 2.0 ** (effect[None, :] * np.tile([0, 1], 4)[:, None])
    return genes, rs.poisson(rs.gamma(20.0, mu / 20.0))


def _compare(study, labels):
    genes, counts = study
    names = [f"s{i}" for i in range(len(labels))]
    data = ps.bulk.BulkData(pd.DataFrame(counts, index=names, columns=genes),
                            pd.DataFrame({"condition": labels}, index=names))
    return ps.bulk.compare(data)


@pytest.fixture(scope="module")
def planted(study):
    return _compare(study, TRUE_LABELS)


def test_gsea_finds_the_planted_sets_with_their_sign(planted):
    result = ps.tl.gsea(planted)
    assert list(result.columns) == ["comparison", "set", "size", "es", "nes", "p_value",
                                    "adj_p_value", "log2err", "leading_edge"]
    by_set = result.set_index("set")
    assert set(result["set"].iloc[:2]) == {UP, DOWN}
    assert by_set.loc[UP, "es"] > 0 and by_set.loc[UP, "nes"] > 2
    assert by_set.loc[DOWN, "es"] < 0 and by_set.loc[DOWN, "nes"] < -2
    assert (by_set.loc[[UP, DOWN], "adj_p_value"] < 1e-6).all()
    assert (result["p_value"].dropna() > 0).all()

    hallmark = ps.gene_sets()
    lfc = planted.set_index("gene")["log2_fold_change"]
    for name, sign in ((UP, 1), (DOWN, -1)):
        edge = by_set.loc[name, "leading_edge"].split(";")
        assert set(edge) <= set(hallmark[name])
        assert len(edge) > 10 and (np.sign(lfc[edge]) == sign).mean() > 0.9

    a = result.attrs
    assert (a["method"], a["source"], a["version"], a["species"], a["by"]) == \
        ("gsea", "MSigDB Hallmark", "2025.1.Hs", "human", "t")
    (record,) = a["comparisons"]
    assert record["genes_ranked"] == len(planted)
    assert record["sets_tested"] == len(result)
    assert record["sets_tested"] + record["sets_skipped_small"] + record["sets_skipped_large"] == 50


def test_ora_finds_the_planted_sets_in_the_right_direction(planted):
    both = ps.tl.ora(planted).set_index("set")
    assert (both.loc[[UP, DOWN], "adj_p_value"] < 1e-6).all()
    assert both.loc[UP, "background"] == len(planted)

    split = ps.tl.ora(planted, direction="separate")
    assert list(split.columns[:3]) == ["comparison", "direction", "set"]
    hit = split[split["adj_p_value"] < 0.05].set_index(["direction", "set"]).index
    assert ("up", UP) in hit and ("down", DOWN) in hit
    assert ("down", UP) not in hit and ("up", DOWN) not in hit

    assert ps.tl.ora(planted, direction="up").iloc[0]["set"] == UP
    assert ps.tl.ora(planted, direction="down").iloc[0]["set"] == DOWN


def test_shuffled_labels_give_no_planted_set(study):
    """All 36 ways of putting two samples of each true condition in each group."""
    with_a_hit = 0
    for first in itertools.combinations([0, 2, 4, 6], 2):
        for second in itertools.combinations([1, 3, 5, 7], 2):
            labels = ["control" if i in first + second else "treated" for i in range(8)]
            table = _compare(study, labels)
            result = ps.tl.gsea(table)
            hits = result[result["adj_p_value"] < 0.05]
            assert not set(hits["set"]) & {UP, DOWN}, labels
            with_a_hit += len(hits) > 0
    assert with_a_hit <= 5      # the false discoveries a 5% rate allows

    with pytest.warns(UserWarning, match="no gene of .* passes the thresholds"):
        result = ps.tl.ora(_compare(study, ["control", "control", "treated", "treated"] * 2))
    assert (result["overlap"] == 0).all() and (result["p_value"] == 1).all()


def test_the_curve_and_the_table_agree(planted):
    result = ps.tl.gsea(planted).set_index("set")
    ranked = planted.sort_values(["t", "gene"], ascending=[False, True])
    values, names = ranked["t"].to_numpy(), ranked["gene"].to_numpy()
    for name, genes in ps.gene_sets().items():
        if name not in result.index:
            continue
        hits = np.flatnonzero(np.isin(names, genes))
        running = plotting._running_sum(values, hits, 1.0)
        peak = np.argmax(running) if running.max() >= -running.min() else np.argmin(running)
        assert running[peak] == pytest.approx(result.loc[name, "es"], abs=1e-12)
        edge = hits[hits <= peak] if running[peak] > 0 else hits[hits >= peak][::-1]
        assert ";".join(names[edge]) == result.loc[name, "leading_edge"]


# ---- the table types --------------------------------------------------------

def _deseq2():
    return pd.DataFrame({"baseMean": 10.0, "log2FoldChange": STAT / 2, "lfcSE": 0.2,
                         "stat": STAT, "pvalue": PADJ, "padj": PADJ}, index=GENES)


def _edger():
    return pd.DataFrame({"logFC": STAT / 2, "logCPM": 5.0, "F": STAT**2, "PValue": PADJ,
                         "FDR": PADJ}, index=GENES)


def _limma():
    return pd.DataFrame({"logFC": STAT / 2, "AveExpr": 5.0, "t": STAT, "P.Value": PADJ,
                         "adj.P.Val": PADJ, "B": 0.0}, index=GENES)


def _as_read_from_r(table):
    """R's write.csv read back by pandas: the names are a column without a name."""
    return table.rename_axis("Unnamed: 0").reset_index()


@pytest.mark.parametrize("make, by", [
    (_deseq2, None), (_limma, None), (_edger, "logFC"),
    (lambda: _as_read_from_r(_deseq2()), None),
    (lambda: _as_read_from_r(_limma()), None),
    (lambda: _table(), None),
], ids=["deseq2", "limma", "edger", "deseq2 csv", "limma csv", "bulk"])
def test_each_table_layout(make, by):
    result = _gsea(make(), by=by)
    assert _nes(result)["top"] > 0 > _nes(result)["bottom"]
    assert result.attrs["by"] == (by or ("stat" if "stat" in make().columns else "t"))
    over = ps.tl.ora(make(), SETS, direction="separate")
    found = over[over["p_value"] < 1e-6]
    assert sorted(zip(found["direction"], found["set"], strict=True)) == \
        [("down", "bottom"), ("up", "top")]
    assert (over["background"] == 200).all() and (over["selected"] == 15).all()


def test_edger_has_no_signed_statistic():
    with pytest.raises(KeyError, match="no test statistic .* edgeR's table has no signed"):
        _gsea(_edger())


def test_symbols_are_matched_before_ids():
    table = _deseq2()
    table.index = [f"ENSG{i:011d}" for i in range(200)]
    with pytest.raises(ValueError, match="Ensembl ids .*gene_column="):
        _gsea(table)
    for column in ("symbol", "hgnc"):
        named = table.assign(**{column: GENES})
        result = _gsea(named, gene_column=None if column == "symbol" else column)
        assert _nes(result)["top"] > 0
    partly = table.assign(symbol=GENES[:-1] + [None])
    assert _gsea(partly).attrs["comparisons"][0]["genes_ranked"] == 200


def test_duplicate_symbols_and_missing_statistics():
    extra = pd.DataFrame({"comparison": "b vs a", "gene": ["G0", "G1", "G2", "G3"],
                          "log2_fold_change": [-0.1, 0.1, 0.1, 0.1], "t": [-0.1, -9.0, np.nan, 0.0],
                          "p_value": 0.5, "adj_p_value": 0.5})
    table = pd.concat([_table(), extra], ignore_index=True)
    result = _gsea(table)
    record = result.attrs["comparisons"][0]
    assert (record["genes_ranked"], record["genes_dropped_duplicate"],
            record["genes_dropped_nan"]) == (200, 3, 1)
    # G1 keeps -9, the larger of the two; G0 and G3 keep their own larger values
    want = _table()
    want.loc[1, "t"] = -9.0
    pd.testing.assert_frame_equal(result, _gsea(want))


def test_each_comparison_is_tested_apart():
    other = _table(comparison="c vs a", t=-STAT)
    table = pd.concat([_table(), other], ignore_index=True)
    result = _gsea(table)
    assert list(result["comparison"].unique()) == ["b vs a", "c vs a"]
    for name, part in result.groupby("comparison", sort=False):
        alone = _gsea(table[table["comparison"] == name])
        pd.testing.assert_frame_equal(part.reset_index(drop=True), alone)
        np.testing.assert_allclose(part["adj_p_value"],
                                   stats.false_discovery_control(part["p_value"]))
    assert result.set_index(["comparison", "set"]).loc[("c vs a", "top"), "es"] < 0


def test_ora_is_the_hypergeometric_tail_adjusted_per_comparison():
    table = pd.concat([_table(), _table(comparison="c vs a", adj_p_value=np.r_[
        np.full(30, 0.001), np.full(170, 0.5)])], ignore_index=True)
    result = ps.tl.ora(table, SETS)
    assert list(result.columns) == ["comparison", "set", "overlap", "size", "selected",
                                    "background", "fold_enrichment", "p_value",
                                    "adj_p_value", "genes"]
    np.testing.assert_allclose(result["p_value"], stats.hypergeom.sf(
        result["overlap"] - 1, result["background"], result["size"], result["selected"]))
    np.testing.assert_allclose(result["fold_enrichment"], result["overlap"] * result["background"]
                               / (result["size"] * result["selected"]))
    for _, part in result.groupby("comparison"):
        np.testing.assert_allclose(part["adj_p_value"],
                                   stats.false_discovery_control(part["p_value"]))
    one = result.set_index(["comparison", "set"]).loc[("b vs a", "top")]
    assert one["genes"].split(";") == GENES[:15]

    fewer = ps.tl.ora(_table(), SETS, min_abs_log2fc=2.45)
    assert (fewer["selected"] == (np.abs(STAT / 2) >= 2.45).sum()).all()


def test_ora_takes_a_list_of_genes():
    result = ps.tl.ora(GENES[:15], SETS, background=GENES)
    assert list(result.columns) == ["set", "overlap", "size", "selected", "background",
                                    "fold_enrichment", "p_value", "adj_p_value", "genes"]
    assert result.iloc[0]["set"] == "top" and result.iloc[0]["overlap"] == 15
    with pytest.warns(UserWarning, match="1 of the 16 genes are not in background"):
        again = ps.tl.ora(GENES[:15] + ["NOT_TESTED"], SETS, background=GENES)
    pd.testing.assert_frame_equal(result, again)
    with pytest.raises(ValueError, match="a list of genes needs background="):
        ps.tl.ora(GENES[:15], SETS)
    with pytest.raises(ValueError, match="none of the 1 genes is in background"):
        ps.tl.ora(["NOT_TESTED"], SETS, background=GENES)
    with pytest.raises(ValueError, match="the list of genes is empty"):
        ps.tl.ora([], SETS, background=GENES)
    with pytest.raises(ValueError, match="background is empty"):
        ps.tl.ora(GENES[:15], SETS, background=[])


# ---- compare_conditions and marker results ----------------------------------

def _cells(n_genes=200, per_group=200, seed=0):
    """Counts of three groups of cells; group a expresses G0..G19 more, group b
    G90..G109, group c G180..G199."""
    ad = pytest.importorskip("anndata")
    sp = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(seed)
    counts = rng.poisson(2.0, (3 * per_group, n_genes)).astype(np.float32)
    for k, start in enumerate((0, 90, 180)):
        counts[k * per_group:(k + 1) * per_group, start:start + 20] += \
            rng.poisson(4.0, (per_group, 20))
    obs = pd.DataFrame({"lab": np.repeat(["a", "b", "c"], per_group)},
                       index=[f"c{i}" for i in range(3 * per_group)])
    return ad.AnnData(sp.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=GENES[:n_genes]))


@pytest.fixture(scope="module")
def cells_file(tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("enrichment") / "cells.h5ad"
    _cells().write_h5ad(path)
    return str(path)


def _ranked(path, method="t-test", **kw):
    a = ps.read_h5ad(path)
    ps.pp.normalize_total(a, 1e4)
    ps.pp.log1p(a)
    ps.tl.rank_genes_groups(a, "lab", method=method, **kw)
    return a


@pytest.mark.parametrize("method", ["t-test", "wilcoxon"])
def test_marker_results_with_every_gene(cells_file, method):
    a = _ranked(cells_file, method, n_genes=200)
    table = ps.get.markers(a, n=a.n_vars)
    assert len(table) == 600
    for data in (a, table):
        result = _gsea(data)
        assert result.columns[0] == "group"
        by_group = result.set_index(["group", "set"])["es"]
        assert by_group["a", "top"] > 0 and by_group["c", "bottom"] > 0
        assert by_group["a", "bottom"] < 0
        assert result.attrs["by"] == "score"
        over = ps.tl.ora(data, SETS, direction="up").set_index(["group", "set"])
        assert over.loc[("b", "middle"), "overlap"] == 20
        assert (over["background"] == 200).all()


def test_top_genes_cannot_be_used_for_gsea(cells_file):
    a = _ranked(cells_file)                       # the default: 50 genes per group
    with pytest.raises(ValueError, match=r"holds the top 50 of 200 .*GSEA needs them all.*"
                                         r"n_genes=adata\.n_vars"):
        _gsea(a)
    with pytest.raises(ValueError, match=r"marker result does not hold every tested gene.*"
                                         r"n_genes=adata\.n_vars"):
        _gsea(ps.get.markers(a, n=20))
    with pytest.raises(ValueError, match=r"does not hold every tested gene"):
        _gsea(ps.get.markers(_ranked(cells_file, n_genes=200), n=10))


def test_one_group_cut_after_its_scores_change_sign(cells_file):
    # its ranks have no gap and its scores have both signs: only the number tested gives it away
    a = _ranked(cells_file, n_genes=200)
    whole = ps.get.markers(a, n=200, groups=["a"])
    cut = ps.get.markers(a, n=190, groups=["a"])
    assert (cut["score"] > 0).any() and (cut["score"] < 0).any()
    _gsea(whole)
    for table in (cut, whole[whole["rank"] <= 190]):
        with pytest.raises(ValueError, match=r"190 of the 200 genes tested"):
            _gsea(table)
        with pytest.raises(ValueError, match=r"pass background="):
            ps.tl.ora(table, SETS)


def test_top_genes_need_a_background_for_ora(cells_file):
    a = _ranked(cells_file)
    short = ps.get.markers(a, n=20)
    with pytest.raises(ValueError, match=r"background cannot be read from it: pass background="):
        ps.tl.ora(short, SETS)
    with pytest.warns(UserWarning, match="holds only some genes"):
        result = ps.tl.ora(short, SETS, background=GENES)
    assert (result["background"] == 200).all()

    # the analysis knows what was tested, but its top genes are the up ones
    with pytest.raises(ValueError, match=r"genes that go down are missing.*direction='up'"):
        ps.tl.ora(a, SETS)
    up = ps.tl.ora(a, SETS, direction="up").set_index(["group", "set"])
    assert (up["background"] == 200).all() and up.loc[("a", "top"), "overlap"] == 20
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        cut = ps.tl.ora(_ranked(cells_file, n_genes=10), SETS, direction="up")
    assert any("cut off at the genes stored" in str(w.message) for w in seen)
    assert cut.attrs["selection_capped"]


def test_a_disk_backed_analysis(cells_file):
    a = ps.process_diskbacked(cells_file, min_genes=1, min_cells=1, n_hvg=100, n_pcs=10)
    a.obs["lab"] = np.repeat(["a", "b", "c"], 200)[np.asarray(a.obs["file_row"])]
    ps.tl.rank_genes_groups(a, "lab", n_genes=20)
    # adata.n_vars also counts the genes the analysis removed, so the message gives the number
    with pytest.raises(ValueError, match=r"top 20 of 200 .*n_genes=200\)"):
        _gsea(a)
    ps.tl.rank_genes_groups(a, "lab", n_genes=200)
    by_group = _gsea(a).set_index(["group", "set"])["es"]
    assert by_group["a", "top"] > 0 > by_group["a", "bottom"]


def test_a_scanpy_result(cells_file):
    sc = pytest.importorskip("scanpy")
    a = sc.read_h5ad(cells_file)
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.tl.rank_genes_groups(a, "lab", method="t-test")
    by_group = _gsea(a).set_index(["group", "set"])["es"]
    assert by_group["a", "top"] > 0 and by_group["c", "bottom"] > 0
    assert ps.tl.ora(a, SETS, direction="separate").attrs["comparisons"][0]["genes_tested"] == 200
    sc.tl.rank_genes_groups(a, "lab", method="t-test", n_genes=30)
    with pytest.raises(ValueError, match=r"top 30 of 200 .*n_genes=adata\.n_vars"):
        _gsea(a)


def test_without_a_marker_result():
    a = _cells()
    with pytest.raises(KeyError, match=r"rank_genes_groups.*run it first"):
        _gsea(a)
    a.uns["compare_conditions"] = {}
    with pytest.raises(KeyError, match=r"uns\['compare_conditions'\]\['table'\]"):
        _gsea(a)


@pytest.mark.parametrize("replicates", [True, False], ids=["pseudobulk", "cells"])
def test_compare_conditions_tables(tmp_path, replicates):
    ad = pytest.importorskip("anndata")
    sp = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(5)
    rows, obs = [], []
    for donor in range(6):
        for condition in ("control", "treated"):
            for cell_type in ("A", "B"):
                rate = np.full(200, 1.5) * rng.lognormal(0, 0.1, 200)
                if condition == "treated":
                    rate[:20] *= 2.0 if cell_type == "A" else 0.5
                rows.append(rng.poisson(rate, size=(30, 200)))
                obs += [(f"d{donor}", condition, cell_type)] * 30
    o = pd.DataFrame(obs, columns=["donor", "condition", "cell_type"],
                     index=[f"c{i}" for i in range(len(obs))])
    a = ad.AnnData(sp.csr_matrix(np.vstack(rows).astype(np.float32)), obs=o.astype("category"),
                   var=pd.DataFrame(index=GENES))
    a.write_h5ad(tmp_path / "study.h5ad")
    a = ps.read_h5ad(str(tmp_path / "study.h5ad"))
    table = ps.tl.compare_conditions(a, "condition", "control", groupby="cell_type",
                                     sample_key="donor" if replicates else None)
    for result in (_gsea(table), ps.tl.ora(table, SETS)):
        assert list(result.columns[:2]) == ["cell_type", "condition"]
        assert len(result) == 2 * len(SETS)
    es = _gsea(table).set_index(["cell_type", "set"])["es"]
    assert es["A", "top"] > 0 > es["B", "top"]


# ---- questions that are refused ---------------------------------------------

def test_a_ranking_with_one_sign():
    with pytest.raises(ValueError, match="'t' is only positive .*statistic with a sign"):
        _gsea(_table(t=np.abs(STAT) + 1))
    with pytest.raises(ValueError, match="'t' is only negative"):
        _gsea(_table(t=-np.abs(STAT) - 1))


def test_names_of_the_wrong_kind_or_species():
    mouse = [g.capitalize() for g in ps.gene_sets()[UP]] + [f"Gm{i}" for i in range(200)]
    table = pd.DataFrame({"gene": mouse, "t": np.linspace(3, -3, len(mouse))})
    with pytest.raises(ValueError, match="species mismatch.*species='mouse'"):
        ps.tl.gsea(table, species="human")
    assert ps.tl.gsea(table, species="mouse").attrs["version"] == "2025.1.Mm"
    assert ps.tl.gsea(table).attrs["species"] == "mouse"    # guessed from the names

    with pytest.raises(ValueError, match="only 2 of the 60 genes in the sets"):
        _gsea(_table(gene=["G0", "G1"] + [f"Z{i}" for i in range(198)]))
    with pytest.raises(ValueError, match="numbers .Entrez ids"):
        _gsea(_table(gene=[str(1000 + i) for i in range(200)]))


def test_columns_that_are_missing():
    with pytest.raises(KeyError, match="no test statistic .*Numeric columns: "
                                       "'log2_fold_change', 'p_value', 'adj_p_value'"):
        _gsea(_table().drop(columns="t"))
    with pytest.raises(KeyError, match="no column 'log2_fold_chnage' to rank by. Did you mean"):
        _gsea(_table(), by="log2_fold_chnage")
    with pytest.raises(KeyError, match="no column 'name' in the table"):
        _gsea(_table(), gene_column="name")
    with pytest.raises(KeyError, match="cannot tell which column holds the genes"):
        _gsea(_table().rename(columns={"gene": "id"}))
    with pytest.raises(ValueError, match="no adjusted p-value column"):
        ps.tl.ora(_table().drop(columns="adj_p_value"), SETS)
    with pytest.raises(ValueError, match="no log fold change column"):
        ps.tl.ora(_table().drop(columns="log2_fold_change"), SETS, direction="up")


def test_tables_that_cannot_answer():
    with pytest.raises(ValueError, match="pass background= the genes tested"):
        ps.tl.ora(_table()[PADJ < 0.05], SETS)
    significant = _table(adj_p_value=0.01)
    with pytest.warns(UserWarning, match="GSEA needs every tested gene, not only"):
        _gsea(significant)
    with pytest.raises(ValueError, match="looks like several comparisons stacked"):
        _gsea(pd.concat([_table(), _table()]).drop(columns="comparison"))
    infinite = STAT.copy()
    infinite[0] = np.inf
    with pytest.raises(ValueError, match="holds infinite values"):
        _gsea(_table(t=infinite))
    with pytest.raises(ValueError, match="no gene with a value of 't'"):
        _gsea(_table(t=np.nan))
    with pytest.raises(ValueError, match="the table is empty"):
        _gsea(_table().iloc[:0])
    with pytest.raises(TypeError, match="must be a table"):
        _gsea(GENES)


def test_sets_without_genes(planted):
    for empty in ({}, {"a": []}):
        with pytest.raises(ValueError, match="sets is empty"):
            ps.tl.gsea(planted, sets=empty)


def test_arguments():
    with pytest.raises(ValueError, match="max_size=4 is below min_size=5"):
        _gsea(_table(), max_size=4)
    with pytest.raises(ValueError, match="no set has between min_size=50 and max_size=500"):
        _gsea(_table(), min_size=50)
    with pytest.raises(ValueError, match="no set has between min_size=50"):
        ps.tl.ora(_table(), SETS, min_size=50)
    with pytest.raises(ValueError, match="permutations must be a whole number"):
        _gsea(_table(), permutations=0)
    with pytest.raises(ValueError, match="seed must be a whole number"):
        _gsea(_table(), seed=-1)
    with pytest.raises(ValueError, match="exponent must be 0 or more"):
        _gsea(_table(), exponent=-1)
    with pytest.raises(ValueError, match="direction must be one of"):
        ps.tl.ora(_table(), SETS, direction="upward")
    with pytest.raises(ValueError, match="max_adj_p must be above 0"):
        ps.tl.ora(_table(), SETS, max_adj_p=0)
    with pytest.raises(ValueError, match="min_abs_log2fc must be 0 or more"):
        ps.tl.ora(_table(), SETS, min_abs_log2fc=-1)


def test_the_same_seed_gives_the_same_table():
    a, b = _gsea(_table(), seed=3), _gsea(_table(), seed=3)
    pd.testing.assert_frame_equal(a, b)
    one = _gsea(_table(), sets={"middle": SETS["middle"]}, seed=3)
    assert one["p_value"].iloc[0] == a.set_index("set").loc["middle", "p_value"]


# ---- plots ------------------------------------------------------------------

@pytest.fixture(scope="module")
def plt():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    yield plt
    plt.close("all")


def _three_comparisons():
    return pd.concat([_table(), _table(comparison="c vs a", t=-STAT),
                      _table(comparison="d vs a", t=np.roll(STAT, 50))], ignore_index=True)


@pytest.mark.parametrize("kind", ["dot", "bar"])
def test_the_enrichment_plot(plt, tmp_path, kind):
    one, three = _gsea(_table()), _gsea(_three_comparisons())
    over = ps.tl.ora(_three_comparisons(), SETS, direction="separate")
    for i, result in enumerate((one, three, over, ps.tl.ora(GENES[:15], SETS, background=GENES))):
        path = tmp_path / f"{i}.png"
        ps.pl.enrichment(result, kind=kind, max_adj_p=1.0, show=False, save=str(path))
        assert path.stat().st_size > 5000
    _, ax = plt.subplots()
    assert ps.pl.enrichment(one, kind=kind, max_adj_p=1.0, ax=ax, show=False) is ax
    plt.close("all")


def test_the_enrichment_plot_errors(plt):
    with pytest.raises(ValueError, match="draws the table ps.tl.gsea or ps.tl.ora returns"):
        ps.pl.enrichment(_table(), show=False)
    with pytest.raises(ValueError, match="kind must be 'dot' or 'bar'"):
        ps.pl.enrichment(_gsea(_table()), kind="pie", show=False)
    _, ax = plt.subplots()
    with pytest.raises(ValueError, match="takes ax only for a single comparison"):
        ps.pl.enrichment(_gsea(_three_comparisons()), kind="bar", max_adj_p=1.0, ax=ax, show=False)
    with pytest.raises(ValueError, match="no set with a value to draw"):
        ps.pl.enrichment(_gsea(_table()).iloc[:0], show=False)
    plt.close("all")


def test_the_curve_plot(plt, tmp_path):
    for i, table in enumerate((_table(), _three_comparisons())):
        path = tmp_path / f"{i}.png"
        ax = ps.pl.gsea_curve(table, "top", SETS, show=False, save=str(path))
        assert path.stat().st_size > 5000
        curves = [line for line in ax.lines if len(line.get_xdata()) == 200]
        assert len(curves) == (1 if i == 0 else 3)
        assert curves[0].get_ydata().max() == pytest.approx(
            _gsea(_table()).set_index("set").loc["top", "es"])
    _, ax = plt.subplots()
    assert ps.pl.gsea_curve(_three_comparisons(), "top", SETS, ax=ax, show=False) is ax
    with pytest.raises(KeyError, match="no gene set 'topp'. Did you mean 'top'"):
        ps.pl.gsea_curve(_table(), "topp", SETS, show=False)
    with pytest.raises(ValueError, match="none of the 1 genes of 'other' is ranked"):
        ps.pl.gsea_curve(_table(), "other", {**SETS, "other": ["ABSENT"]}, show=False)
    plt.close("all")

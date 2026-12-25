"""Bulk RNA-seq: readers, checks, comparisons and plots (``ps.bulk``).

The reference numbers come from edgeR 4.10.5 and limma 3.68.5 run on the
counts and sample sheet that ``reference_data`` builds here.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import polariseq as ps
import pytest

SHEET = pd.DataFrame(
    {"sample": ["s4", "s3", "s2", "s1"], "condition": ["treated", "control", "treated", "control"]}
)


def table() -> pd.DataFrame:
    """Six genes by four samples, genes in rows."""
    values = np.arange(1, 25).reshape(6, 4) * 7
    index = pd.Index(["MT-ND1", "B", "C", "NAN", "E", "F"], name="gene_id")
    return pd.DataFrame(values, index=index, columns=["s1", "s2", "s3", "s4"])


def reference_data() -> ps.bulk.BulkData:
    """300 genes, 8 samples: 2 conditions in 2 batches, with known effects."""
    rs = np.random.RandomState(7)
    genes, samples = 300, 8
    mean = np.exp(rs.uniform(0.0, 7.0, genes))
    condition = np.array(["control", "treated"] * 4)
    batch = np.array(["b1", "b1", "b2", "b2"] * 2)
    effect = np.zeros(genes)
    effect[:30], effect[30:60] = 1.5, -1.5
    depth = np.array([1.0, 1.3, 0.8, 1.1, 0.9, 1.6, 1.2, 0.7])
    mu = mean[None, :] * depth[:, None] * np.exp2(effect[None, :] * (condition == "treated")[:, None])
    mu = mu * np.exp2(0.4 * (batch == "b2")[:, None] * (np.arange(genes) % 3 == 0))
    shape = np.exp(rs.uniform(np.log(2.0), np.log(60.0), genes))
    counts = rs.poisson(rs.gamma(shape, mu / shape))
    names = [f"s{i + 1}" for i in range(samples)]
    return ps.bulk.BulkData(
        pd.DataFrame(counts, index=names, columns=[f"g{i + 1}" for i in range(genes)]),
        pd.DataFrame({"condition": condition, "batch": batch}, index=names),
    )


@pytest.fixture(scope="module")
def data():
    return reference_data()


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name, sep", [("c.csv", ","), ("c.tsv", "\t"), ("c.csv.gz", ","), ("c.txt.gz", "\t")])
def test_read_counts(tmp_path, name, sep):
    frame = table()
    frame.insert(0, "gene_name", ["mt-nd1", "Bb", "Cc", "NAN", "Ee", "Ff"])
    frame.to_csv(tmp_path / name, sep=sep)
    SHEET.to_csv(tmp_path / "samples.csv", index=False)
    data = ps.bulk.read_counts(tmp_path / name, samples=tmp_path / "samples.csv")
    assert data.sample_names == ["s1", "s2", "s3", "s4"]
    assert data.counts.dtype == np.float64 and data.counts.shape == (4, 6)
    np.testing.assert_array_equal(data.counts, table().to_numpy().T)
    # Matched by name: the sheet lists the samples backwards.
    assert data.samples["condition"].tolist() == ["control", "treated", "control", "treated"]
    assert data.genes.index.tolist()[:4] == ["MT-ND1", "B", "C", "NAN"]
    assert data.genes["symbol"].tolist()[:2] == ["mt-nd1", "Bb"]
    assert "4 samples x 6 genes" in repr(data)


def test_read_counts_of_r_s_write_table_and_samples_in_rows(tmp_path):
    (tmp_path / "r.txt").write_text("s1\ts2\ng1\t1\t2\ng2\t3\t4\n")
    data = ps.bulk.read_counts(tmp_path / "r.txt")
    assert data.genes.index.tolist() == ["g1", "g2"] and data.counts.tolist() == [[1, 3], [2, 4]]
    table().T.to_csv(tmp_path / "wide.csv")
    wide = ps.bulk.read_counts(tmp_path / "wide.csv", genes_in="columns")
    np.testing.assert_array_equal(wide.counts, table().to_numpy().T)


def test_an_annotation_column_that_is_not_named_is_reported(tmp_path):
    frame = table()
    frame.insert(0, "note", list("abcdef"))
    frame.to_csv(tmp_path / "c.csv")
    with pytest.raises(ValueError, match="sample 'note', gene 'MT-ND1' is 'a'"):
        ps.bulk.read_counts(tmp_path / "c.csv")
    data = ps.bulk.read_counts(tmp_path / "c.csv", annotation="note")
    assert data.genes["note"].tolist() == list("abcdef")
    with pytest.raises(KeyError, match="Did you mean 'note'"):
        ps.bulk.read_counts(tmp_path / "c.csv", gene_names="nte")


def test_read_featurecounts(tmp_path):
    header = ["Geneid", "Chr", "Start", "End", "Strand", "Length"]
    bams = ["aln/ctrl_1.sorted.bam", "aln/treat_1Aligned.sortedByCoord.out.bam"]
    rows = [["G1", "chr1;chr1", "1;50", "9;90", "+;+", "50", "5", "6"], ["G2", "chrM", "1", "9", "+", "9", "7", "0"]]
    text = "# Program:featureCounts v2\n" + "\n".join("\t".join(r) for r in [header + bams, *rows]) + "\n"
    (tmp_path / "counts.txt").write_text(text)
    data = ps.bulk.read_featurecounts(tmp_path / "counts.txt")
    assert data.sample_names == ["ctrl_1", "treat_1"]
    assert data.genes.columns.tolist() == ["chr", "start", "end", "strand", "length"]
    assert data.genes["length"].tolist() == [50, 9]
    np.testing.assert_array_equal(data.counts, [[5, 7], [6, 0]])
    kept = ps.bulk.read_featurecounts(tmp_path / "counts.txt", clean_names=False)
    assert kept.sample_names == bams
    table().to_csv(tmp_path / "plain.tsv", sep="\t")
    with pytest.raises(ValueError, match="does not look like featureCounts"):
        ps.bulk.read_featurecounts(tmp_path / "plain.tsv")


def test_bam_names_from_one_folder_per_sample():
    from polariseq._bulk import _clean_bam_names

    assert _clean_bam_names(["x/a/Aligned.sortedByCoord.out.bam", "x/b/Aligned.sortedByCoord.out.bam"]) == ["a", "b"]
    assert _clean_bam_names(["a_Aligned.out.sam", "b.markdup.sorted.bam", "Unaligned.bam"]) == ["a", "b", "Unaligned"]


def quant(path, kind, rows):
    """A salmon or kallisto file from (id, effective length, reads, TPM) rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "salmon":
        frame = pd.DataFrame(rows, columns=["Name", "EffectiveLength", "NumReads", "TPM"])
        frame.insert(1, "Length", frame["EffectiveLength"] + 100)
    else:
        frame = pd.DataFrame(rows, columns=["target_id", "eff_length", "est_counts", "tpm"])
        frame.insert(1, "length", frame["eff_length"] + 100)
    frame.to_csv(path, sep="\t", index=False)
    return path


TX = [
    [("t1.1", 100, 20, 200000), ("t2.1", 200, 0, 0), ("t3.1", 300, 240, 800000)],
    [("t1.1", 100, 0, 0), ("t2.1", 200, 100, 500000), ("t3.1", 300, 150, 500000)],
]
TX2GENE = pd.DataFrame({"tx": ["t1.1", "t2.1", "t3.1"], "gene": ["A", "A", "B"], "symbol": ["Aa", "Aa", "Bb"]})


@pytest.mark.parametrize("kind", ["salmon", "kallisto"])
def test_transcript_files_are_added_up_to_genes(tmp_path, kind):
    name = "quant.sf" if kind == "salmon" else "abundance.tsv"
    files = [quant(tmp_path / f"s{i + 1}" / name, kind, rows) for i, rows in enumerate(TX)]
    read = getattr(ps.bulk, f"read_{kind}")
    raw = read(files, tx2gene=TX2GENE, counts="raw")
    assert raw.sample_names == ["s1", "s2"]
    np.testing.assert_allclose(raw.counts, [[20, 240], [100, 150]])
    assert raw.genes["symbol"].tolist() == ["Aa", "Bb"]
    # Gene A: TPM 200000 at length 100, then 500000 at length 200, so its
    # average length is 150; B's is 300. TPM x average length, scaled to each
    # sample's 260 and 250 reads.
    scaled = read(files, tx2gene=TX2GENE)
    np.testing.assert_allclose(scaled.genes["length"], [150, 300])
    np.testing.assert_allclose(scaled.counts, [[260 * 3 / 27, 260 * 24 / 27], [250 / 3, 500 / 3]])


def test_a_gene_silent_in_one_sample_takes_its_length_from_the_others(tmp_path):
    rows = [[("A", 100, 0, 0), ("B", 300, 50, 1e6)], [("A", 120, 10, 5e5), ("B", 300, 50, 5e5)]]
    files = {f"s{i + 1}": quant(tmp_path / f"s{i + 1}.genes.sf", "salmon", r) for i, r in enumerate(rows)}
    data = ps.bulk.read_salmon(files, counts="raw")
    np.testing.assert_allclose(data.genes["length"], [110, 300])  # gene files: the lengths as given
    tx = pd.DataFrame({"tx": ["A", "B"], "gene": ["gA", "gB"]})
    data = ps.bulk.read_salmon(files, tx2gene=tx)
    np.testing.assert_allclose(data.genes["length"], [120, 300])


def test_the_average_length_is_over_the_samples_with_tpm(tmp_path):
    # Lengths of gA where it has TPM: 100 and 400, so 250. gC has none anywhere.
    tpm = [(1e5, 0), (0, 0), (0, 1e5)]
    files = {
        f"s{i + 1}": quant(
            tmp_path / f"s{i + 1}" / "quant.sf",
            "salmon",
            [("a1", 100, a / 1e4, a), ("a2", 400, b / 1e4, b), ("b", 300, 50, 1e6 - a - b), ("c", 70, 0, 0)],
        )
        for i, (a, b) in enumerate(tpm)
    }
    tx = pd.DataFrame({"tx": ["a1", "a2", "b", "c"], "gene": ["gA", "gA", "gB", "gC"]})
    data = ps.bulk.read_salmon(files, tx2gene=tx)
    np.testing.assert_allclose(data.genes["length"], [250, 300, np.nan])
    share = 1e5 * 250 / (1e5 * 250 + 9e5 * 300)
    np.testing.assert_allclose(data.counts, [[60 * share, 60 * (1 - share), 0], [0, 50, 0], [60 * share, 60 * (1 - share), 0]])


def test_tx2gene_problems(tmp_path):
    files = {"s1": quant(tmp_path / "s1" / "quant.sf", "salmon", TX[0])}
    TX2GENE.to_csv(tmp_path / "tx.tsv", sep="\t", index=False, header=False)
    assert ps.bulk.read_salmon(files, tx2gene=tmp_path / "tx.tsv").genes.index.tolist() == ["A", "B"]
    bare = TX2GENE.assign(tx=["t1", "t2", "t3"])
    with pytest.raises(ValueError, match="ignore_version=True"):
        ps.bulk.read_salmon(files, tx2gene=bare)
    assert ps.bulk.read_salmon(files, tx2gene=bare, ignore_version=True).n_genes == 2
    with pytest.warns(UserWarning, match="1 of 3 transcripts are not in tx2gene"):
        ps.bulk.read_salmon(files, tx2gene=TX2GENE.iloc[[0, 2]])
    with pytest.raises(ValueError, match="more than one gene"):
        ps.bulk.read_salmon(files, tx2gene=pd.DataFrame({"t": ["t1.1", "t1.1"], "g": ["A", "B"]}))
    with pytest.raises(ValueError, match="'lengthScaledTPM' or 'raw'"):
        ps.bulk.read_salmon(files, counts="tpm")
    other = quant(tmp_path / "s2" / "quant.sf", "salmon", TX[1][:2])
    with pytest.raises(ValueError, match="different set"):
        ps.bulk.read_salmon({**files, "s2": other}, tx2gene=TX2GENE)


def test_transcript_ids_without_tx2gene_warn(tmp_path):
    rows = [("ENST00000456328.2", 100, 5, 1e6), ("ENST00000450305.2", 100, 0, 0)]
    path = quant(tmp_path / "s1" / "quant.sf", "salmon", rows)
    with pytest.warns(UserWarning, match="transcript-level"):
        ps.bulk.read_salmon([path], counts="raw")


# ---------------------------------------------------------------------------
# The sample sheet and the checks on counts
# ---------------------------------------------------------------------------


def test_sheet_names_must_match():
    with pytest.raises(ValueError, match="'s1'") as err:
        ps.bulk.from_frame(table(), samples=SHEET.replace({"sample": {"s1": "S1"}}))
    assert "no row in the sample sheet" in str(err.value) and "'S1'" in str(err.value)
    extra = pd.concat([SHEET, pd.DataFrame({"sample": ["s9"], "condition": ["control"]})])
    with pytest.warns(UserWarning, match="'s9'"):
        assert ps.bulk.from_frame(table(), samples=extra).n_samples == 4
    with pytest.raises(ValueError, match="'s4' more than once"):
        ps.bulk.from_frame(table(), samples=pd.concat([SHEET, SHEET.iloc[:1]]))


def test_a_sheet_indexed_by_sample_name():
    data = ps.bulk.from_frame(table(), samples=SHEET.set_index("sample"))
    assert data.samples["condition"].tolist() == ["control", "treated", "control", "treated"]


def test_repeated_sample_columns():
    frame = table()
    frame.columns = ["s1", "s1", "s2", "s3"]
    with pytest.raises(ValueError, match="more than one column for sample\\(s\\) 's1'"):
        ps.bulk.from_frame(frame)


def test_repeated_gene_ids_are_reported_and_kept_apart():
    frame = table()
    frame.index = ["A", "A", "A-2", "B", "A", "C"]
    with pytest.warns(UserWarning, match="more than once: 'A'"):
        data = ps.bulk.from_frame(frame)
    assert data.genes.index.tolist() == ["A", "A-3", "A-2", "B", "A-4", "C"]
    assert data.n_genes == 6


def changed(value, gene="C", sample="s2"):
    frame = table().astype(float)
    frame.loc[gene, sample] = value
    return frame


@pytest.mark.parametrize(
    "frame, says",
    [
        (changed(-1.0), "negative, first at sample 's2', gene 'C'"),
        (changed(np.nan), "missing or infinite"),
        (np.log2(table() + 1), "log transformed"),
        (table() / table().sum() * 1e6, "TPM, CPM"),
        (table() / table().sum() * 1e4, "TPM, CPM"),
        (table().assign(s2=0), "'s2' have no counts"),
    ],
)
def test_what_is_not_raw_counts_is_refused(frame, says):
    with pytest.raises(ValueError, match=says):
        ps.bulk.from_frame(frame)


def test_fractional_counts_warn_and_whole_floats_do_not():
    with pytest.warns(UserWarning, match="not all whole numbers"):
        ps.bulk.from_frame(changed(70.5))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ps.bulk.from_frame(table().astype(float))


def test_building_from_arrays_and_dropping_samples():
    data = ps.bulk.BulkData(np.arange(1, 13).reshape(3, 4))
    assert data.sample_names == ["sample1", "sample2", "sample3"]
    fewer = data.drop("sample2")
    assert fewer.sample_names == ["sample1", "sample3"] and data.n_samples == 3
    np.testing.assert_array_equal(fewer.counts, data.counts[[0, 2]])
    with pytest.raises(KeyError, match="Did you mean 'sample1'"):
        data.drop(["sampel1"])
    with pytest.raises(TypeError, match="from_frame"):
        ps.bulk.qc(table())


# ---------------------------------------------------------------------------
# Refusals that happen before any fitting
# ---------------------------------------------------------------------------


def test_compare_refuses_a_confounded_design(data):
    confused = ps.bulk.BulkData(data.counts, data.samples.assign(run=data.samples["condition"]))
    with pytest.raises(ValueError, match="'conditiontreated' is fully determined by 'runtreated'"):
        ps.bulk.compare(confused, "~ run + condition", contrast=("condition", "treated", "control"))


def test_compare_refuses_no_replicates(data):
    two = data.drop([f"s{i}" for i in range(3, 9)])
    with pytest.raises(ValueError, match="replicates"):
        ps.bulk.compare(two)


@pytest.mark.parametrize(
    "formula, contrast, error, says",
    [
        ("~ batch + condition", None, ValueError, "say what to compare"),
        ("~ condition", ("condition", "treatd", "control"), KeyError, "Did you mean 'treated'"),
        ("~ condition", ("batch", "b2", "b1"), KeyError, "not in the formula"),
        ("~ condition", ("condition", "control", "control"), ValueError, "with itself"),
        ("~ condition", "conditiontreatd", KeyError, "Did you mean 'conditiontreated'"),
        ("~ condition", {"conditiontreated": 0}, ValueError, "all zero"),
        ("~ condition", ["condition"], ValueError, "a contrast is"),
        ("~ batch*condition", ("condition", "treated", "control"), ValueError, "part of an interaction"),
    ],
)
def test_compare_refuses_a_contrast_it_cannot_read(data, formula, contrast, error, says):
    with pytest.raises(error, match=says):
        ps.bulk.compare(data, formula, contrast=contrast)


def test_compare_method_names(data):
    with pytest.raises(ValueError, match="'voom' or 'trend'"):
        ps.bulk.compare(data, method="deseq")


# ---------------------------------------------------------------------------
# Quality control, PCA and comparisons (the fits are in the Rust core)
# ---------------------------------------------------------------------------


def test_qc(data):
    out = ps.bulk.qc(data)
    assert out.index.tolist() == data.sample_names
    assert out.columns.tolist() == ["library_size", "genes_detected", "top_share", "tmm_factor"]
    np.testing.assert_array_equal(out["library_size"], data.counts.sum(axis=1))
    np.testing.assert_allclose(out["top_share"], np.sort(data.counts, axis=1)[:, -50:].sum(1) / data.counts.sum(1))
    edger = [1.00598500362, 0.913374109217, 1.04906987683, 0.885311112383, 1.08135668946, 0.991212473716, 1.05006384352, 1.04113735663]  # fmt: skip
    np.testing.assert_allclose(out["tmm_factor"], edger, rtol=1e-8)


def test_qc_mitochondrial_share():
    out = ps.bulk.qc(ps.bulk.from_frame(table()))
    np.testing.assert_allclose(out["mito_share"], table().loc["MT-ND1"] / table().sum())


def test_log_cpm_is_edger_s(data):
    out = ps.bulk.log_cpm(data)
    assert out.shape == (8, 300) and out.index.tolist() == data.sample_names
    edger = [6.88331465291, 6.41940258499, 6.3934155065, 6.10536620777, 6.36290446741, 7.1451332565, 5.71946218161, 7.58675034317]  # fmt: skip
    np.testing.assert_allclose(out["g1"], edger, rtol=1e-8)


def test_pca_repeats_and_reports_variance(data):
    scores = ps.bulk.pca(data, n_top=100, n_comps=3)
    assert scores.columns.tolist() == ["PC1", "PC2", "PC3"] and scores.index.tolist() == data.sample_names
    ratio = scores.attrs["explained_variance_ratio"]
    assert ratio == sorted(ratio, reverse=True) and 0 < sum(ratio) <= 1
    assert len(scores.attrs["genes"]) == 100
    np.testing.assert_allclose(scores.mean(), 0, atol=1e-9)
    # The same components from the genes directly, up to the fixed sign.
    values = ps.bulk.log_cpm(data)[scores.attrs["genes"]].to_numpy()
    values = values - values.mean(axis=0)
    _, s, vt = np.linalg.svd(values, full_matrices=False)
    sign = np.sign(vt[np.arange(3), np.abs(vt[:3]).argmax(axis=1)])
    np.testing.assert_allclose(scores.to_numpy(), values @ vt[:3].T * sign, atol=1e-9)
    np.testing.assert_allclose(ratio, s[:3] ** 2 / (s**2).sum())


REFERENCE = {
    "voom": {
        "df_prior": 3.4694821702,
        "significant": 32,
        # log2 fold change, average expression, t, p, adjusted p
        "g2": [0.752337550907, 12.8870996707, 2.15596258286, 0.0613223217384, 0.21312020014],
        "g5": [1.76187219404, 14.0209194346, 2.00046009785, 0.0784810043831, 0.252090498928],
        "g33": [-1.70014599542, 7.23625435836, -2.01370824618, 0.076854559672, 0.252090498928],
        "g100": [0.258746462618, 11.0567370203, 1.09242978175, 0.304741744765, 0.590986151415],
        "g250": [-1.09578081383, 8.85432194474, -1.91116480804, 0.0903358565564, 0.263638776139],
    },
    "trend": {
        "df_prior": 3.59192965484,
        "significant": 34,
        "g2": [0.748884411309, 12.8963098803, 2.1841361673, 0.0581856656183, 0.217431045626],
        "g5": [1.78083679269, 14.026837608, 2.03172984879, 0.0742192064382, 0.249753520078],
        "g33": [-1.082972032, 7.77830060687, -1.85758382718, 0.0977488413856, 0.265676338125],
        "g100": [0.265131578691, 11.0878068528, 1.17423204557, 0.271820253257, 0.548818035148],
        "g250": [-1.02982472256, 9.0144894469, -1.98379779276, 0.0800909161927, 0.252977698557],
    },
}
COLUMNS = ["log2_fold_change", "mean_expression", "t", "p_value", "adj_p_value"]


@pytest.mark.parametrize("method", ["voom", "trend"])
def test_compare_gives_edger_and_limma_s_numbers(data, method):
    res = ps.bulk.compare(data, "~ batch + condition", contrast=("condition", "treated", "control"), method=method)
    expected = REFERENCE[method]
    assert res.columns.tolist() == ["comparison", "gene", *COLUMNS]
    assert res["comparison"].unique().tolist() == ["treated vs control"]
    assert res["p_value"].is_monotonic_increasing
    assert res.attrs["genes_tested"] == len(res) == 212 and res.attrs["genes_total"] == 300
    assert res.attrs["df_residual"] == 5
    np.testing.assert_allclose(res.attrs["df_prior"], expected["df_prior"], rtol=1e-6)
    assert (res["adj_p_value"] < 0.05).sum() == expected["significant"]
    edger = [1.03013210685, 0.914220069048, 1.01538680193, 0.913216115491, 1.06682115041, 1.00070787284, 1.06060664207, 1.01134182575]  # fmt: skip
    np.testing.assert_allclose(list(res.attrs["norm_factors"].values()), edger, rtol=1e-8)
    by_gene = res.set_index("gene")
    for gene in ["g2", "g5", "g33", "g100", "g250"]:
        np.testing.assert_allclose(by_gene.loc[gene, COLUMNS].astype(float), expected[gene], rtol=1e-6, err_msg=gene)
    assert res.attrs["formula"] == "~ batch + condition"
    assert res.attrs["design_columns"] == ["(Intercept)", "batchb2", "conditiontreated"]
    assert ("trend" in res.attrs) == (method == "voom")


def test_voom_s_span_follows_the_number_of_genes(data):
    contrast = ("condition", "treated", "control")
    res = ps.bulk.compare(data, "~ batch + condition", contrast=contrast)
    # chooseLowessSpan(212) in limma.
    np.testing.assert_allclose(res.attrs["span"], 0.73249001755, rtol=1e-10)
    # voom(..., span = 0.5, adaptive.span = FALSE)
    fixed = ps.bulk.compare(data, "~ batch + condition", contrast=contrast, span=0.5)
    np.testing.assert_allclose(fixed.attrs["df_prior"], 3.53843488444, rtol=1e-6)
    g2 = [0.784239963776, 12.8870996707, 2.28761342509, 0.0494678325064, 0.190676008934]
    np.testing.assert_allclose(fixed.set_index("gene").loc["g2", COLUMNS].astype(float), g2, rtol=1e-6)


def test_the_direction_follows_the_reference(data):
    up = ps.bulk.compare(data, contrast=("condition", "treated", "control")).set_index("gene")
    down = ps.bulk.compare(data, contrast=("condition", "control", "treated")).set_index("gene")
    np.testing.assert_allclose(up["log2_fold_change"], -down.loc[up.index, "log2_fold_change"])
    # Genes 1 to 30 were made higher in treated, 31 to 60 lower.
    kept = [g for g in up.index if int(g[1:]) <= 30]
    assert up.loc[kept, "log2_fold_change"].median() > 1
    assert up.loc[[g for g in up.index if 30 < int(g[1:]) <= 60], "log2_fold_change"].median() < -1


def test_the_same_comparison_written_four_ways(data):
    ways = [
        ("~ condition", ("condition", "treated", "control")),
        ("~ condition", "conditiontreated"),
        ("~ 0 + condition", ("condition", "treated", "control")),
        ("~ 0 + condition", {"conditiontreated": 1, "conditioncontrol": -1}),
    ]
    results = [ps.bulk.compare(data, f, contrast=c).set_index("gene").sort_index() for f, c in ways]
    for other in results[1:]:
        np.testing.assert_allclose(other["log2_fold_change"], results[0]["log2_fold_change"], atol=1e-9)
        np.testing.assert_allclose(other["p_value"], results[0]["p_value"], rtol=1e-7)
    assert results[3]["comparison"].iloc[0] == "conditiontreated - conditioncontrol"


def test_one_categorical_column_compares_every_level(data):
    three = ps.bulk.BulkData(data.counts, data.samples.assign(group=list("aabbccab")))
    res = ps.bulk.compare(three, "~ group")
    assert res["comparison"].unique().tolist() == ["b vs a", "c vs a"]
    for _, part in res.groupby("comparison"):
        assert part["p_value"].is_monotonic_increasing
    ordered = three.samples.assign(group=pd.Categorical(three.samples["group"], categories=["c", "b", "a"]))
    res = ps.bulk.compare(ps.bulk.BulkData(data.counts, ordered), "~ group")
    assert res["comparison"].unique().tolist() == ["b vs c", "a vs c"]


def test_named_contrasts_and_symbols(data):
    genes = pd.DataFrame({"symbol": [f"SYM{i}" for i in range(300)]}, index=data.genes.index)
    named = ps.bulk.BulkData(data.counts, data.samples, genes)
    res = ps.bulk.compare(
        named,
        "~ batch + condition",
        contrast={"drug": ("condition", "treated", "control"), "run": ("batch", "b2", "b1")},
    )
    assert res.columns.tolist()[:3] == ["comparison", "gene", "symbol"]
    assert res["comparison"].unique().tolist() == ["drug", "run"]
    assert res["symbol"].iloc[0] == f"SYM{int(res['gene'].iloc[0][1:]) - 1}"
    assert set(res.attrs["contrasts"]) == {"drug", "run"}


def test_filtering_can_be_turned_off(data):
    res = ps.bulk.compare(data, filter=False)
    assert len(res) == data.n_genes == res.attrs["genes_tested"]


def test_numeric_batch_labels_are_pointed_out(data):
    numbered = ps.bulk.BulkData(data.counts, data.samples.assign(donor=[1, 1, 2, 2, 3, 3, 4, 4]))
    with pytest.warns(UserWarning, match="C\\(donor\\)"):
        ps.bulk.compare(numbered, "~ donor + condition", contrast="conditiontreated")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


@pytest.fixture
def plt():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from matplotlib import pyplot

    yield pyplot
    pyplot.close("all")


def result_table() -> pd.DataFrame:
    """A table shaped like ``ps.bulk.compare``'s, made by hand."""
    n = 40
    fold = np.linspace(-3, 3, n)
    p = 10.0 ** -np.abs(fold * 2)
    out = pd.DataFrame(
        {
            "comparison": "treated vs control",
            "gene": [f"g{i}" for i in range(n)],
            "symbol": [f"SYM{i}" for i in range(n)],
            "log2_fold_change": fold,
            "mean_expression": np.linspace(1, 9, n),
            "t": fold * 3,
            "p_value": p,
            "adj_p_value": p,
        }
    )
    out.attrs["trend"] = {"x": [3.0, 1.0, 2.0], "y": [0.5, 1.0, 0.7], "fit": [0.5, 1.0, 0.7]}
    return out


@pytest.mark.parametrize("plot", ["volcano", "ma"])
def test_volcano_and_ma_of_a_bulk_table(plt, tmp_path, plot):
    draw = getattr(ps.pl, plot)
    res = result_table()
    ax = draw(res, show=False, save=tmp_path / "p.png")
    assert (tmp_path / "p.png").stat().st_size > 1000
    assert ax.get_title(loc="left") == "treated vs control"
    counts = [len(c.get_offsets()) for c in ax.collections]
    assert sum(counts) == len(res) and counts[1] == counts[2] > 0
    assert any(t.get_text().startswith("SYM") for t in ax.texts)
    two = pd.concat([res, res.assign(comparison="other")], ignore_index=True)
    with pytest.raises(ValueError, match="pick one with group="):
        draw(two, show=False)
    assert draw(two, "other", show=False).get_title(loc="left") == "other"


def test_mean_variance(plt):
    ax = ps.pl.mean_variance(result_table(), show=False)
    assert ax.lines[0].get_xdata().tolist() == [1.0, 2.0, 3.0]
    bare = result_table()
    bare.attrs.clear()
    with pytest.raises(ValueError, match="method='voom'"):
        ps.pl.mean_variance(bare, show=False)


@pytest.mark.parametrize("color", [None, "condition", "batch", "age"])
def test_sample_pca(plt, data, tmp_path, color):
    aged = ps.bulk.BulkData(data.counts, data.samples.assign(age=np.arange(20, 28)))
    ax = ps.pl.sample_pca(aged, color, show=False, save=str(tmp_path / "pca.png"))
    assert ax.get_xlabel().startswith("PC1 (")
    with pytest.raises(KeyError, match="Did you mean 'condition'"):
        ps.pl.sample_pca(aged, "conditon", show=False)

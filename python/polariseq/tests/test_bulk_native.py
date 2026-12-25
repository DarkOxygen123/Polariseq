"""The native bulk RNA-seq functions against edgeR and limma.

The references in data/bulk_reference.json come from
reproduce/benchmarks/relicence/bulk_reference.R (limma and edgeR run as black boxes).
Run this file as a script to print the largest difference of each quantity.
R's lowess is matched directly by the Rust tests of polariseq-core (bulk.rs); here it is
covered through voom's trend_fit.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from polariseq import _polariseq as native

DATA = Path(__file__).parent / "data"
RTOL = 1e-8
# A value of these quantities that R puts at exactly or nearly zero cannot be compared
# relatively: below this size the difference is taken relative to the size instead.
SMALLEST = {"log_fc": 1e-6, "t": 1e-6, "log_cpm": 1e-6, "ave_expr": 1e-6, "trend_x": 1e-6}
# A gene counted in no sample has the same log CPM in every sample (the prior count is scaled to
# each library), so under "trend" its log fold changes, t and F are exactly zero and both sides
# hold rounding noise. For these genes alone, both must be below this; they are not divided.
ZERO = 1e-10

REFERENCE = json.loads((DATA / "bulk_reference.json").read_text())
CASES = {c["name"]: c for c in REFERENCE["cases"]}
METHODS = ("voom", "trend")

FIT_KEYS = {
    "log_fc", "t", "p_value", "adj_p_value", "se", "f", "f_p_value", "f_adj_p_value",
    "ave_expr", "df_residual", "df_prior", "df_total", "s2_post", "s2_prior",
}
TREND_KEYS = {"trend_x", "trend_y", "trend_fit"}


def floats(values):
    # jsonlite writes an infinite value as the string "Inf", which float() reads.
    return np.array(values, dtype=np.float64)


def difference(key, ours, theirs):
    """The largest relative difference between Polariseq and R."""
    ours, theirs = np.atleast_1d(floats(ours)), np.atleast_1d(floats(theirs))
    if key in ("s2_prior",) and theirs.size == 1:
        theirs = np.full(ours.shape, theirs[0])
    assert ours.shape == theirs.shape, f"{key}: shape {ours.shape} against {theirs.shape}"
    finite = np.isfinite(theirs)
    assert np.array_equal(ours[~finite], theirs[~finite]), f"{key}: infinite in one only"
    ours, theirs = ours[finite], theirs[finite]
    if not theirs.size:
        return 0.0
    size = np.maximum(np.abs(theirs), SMALLEST.get(key, 0.0))
    gap = np.abs(ours - theirs)
    return float(np.max(np.where(gap == 0.0, 0.0, gap / np.where(size > 0.0, size, 1e-300))))


def inputs(case, method):
    """The fit's inputs: the genes R fitted and the effective library sizes."""
    counts = floats(case["counts"])[:, case["fit_genes"]]
    lib = floats(case["lib_size"]) * floats(case["tmm"])
    return counts, dict(
        lib_size=lib,
        design=np.ascontiguousarray(floats(case["design"])),
        contrasts=np.ascontiguousarray(floats(case["contrasts"])),
        method=method,
    )


def filter_differences(case):
    """Genes on which each filter disagrees with filterByExpr."""
    counts = floats(case["counts"])
    lib = floats(case["lib_size"])
    args = {k.replace(".", "_"): v for k, v in case.get("filter_args", {}).items()}
    group = np.array(case["group"], dtype=np.uint32)
    design = np.ascontiguousarray(floats(case["design"]))
    for name, extra in (("filter_group", {"group": group}), ("filter_design", {"design": design})):
        keep = native.bulk_filter(counts, lib_size=lib, **extra, **args)
        assert keep.dtype == bool
        yield name, int(np.sum(keep != np.array(case[name])))


def matrix_differences(case):
    """TMM factors and, where stored, log CPM."""
    counts = floats(case["counts"])[:, case["fit_genes"]]
    lib = floats(case["lib_size"])
    yield "tmm", difference("tmm", native.bulk_tmm(counts, lib_size=lib), case["tmm"])
    if "log_cpm" in case:
        ours = native.bulk_log_cpm(counts, lib_size=lib * floats(case["tmm"]))
        yield "log_cpm", difference("log_cpm", ours, case["log_cpm"])


def fit_differences(case, method, reference=None, **extra):
    reference = reference or case[method]
    counts, args = inputs(case, method)
    ours = native.bulk_fit(counts, **args, **extra)
    keys = FIT_KEYS | (TREND_KEYS if method == "voom" else set())
    assert set(ours) == keys
    flat = counts.sum(axis=0) == 0 if method == "trend" else np.zeros(counts.shape[1], bool)
    for key in sorted(keys):
        mine, theirs = ours[key], reference[key]
        if key in ("log_fc", "t", "f") and flat.any():
            mine, theirs = floats(mine), floats(theirs)
            assert np.abs(mine[flat]).max() < ZERO, f"{key}: not zero for a gene never counted"
            assert np.abs(theirs[flat]).max() < ZERO, f"{key}: R is not zero for that gene"
            mine, theirs = mine[~flat], theirs[~flat]
        yield key, difference(key, mine, theirs)


def default_span(case):
    reference = case["voom_default"]
    return fit_differences(case, "voom", reference=reference, span=reference["span"])


@pytest.mark.parametrize("name", CASES)
def test_expression_filter_is_edger_s(name):
    for filtered, genes in filter_differences(CASES[name]):
        assert genes == 0, f"{filtered}: {genes} genes differ"


@pytest.mark.parametrize("name", CASES)
def test_tmm_and_log_cpm_are_edger_s(name):
    for key, gap in matrix_differences(CASES[name]):
        assert gap <= RTOL, f"{key}: {gap:.2e}"


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("name", CASES)
def test_fit_is_limma_s(name, method):
    for key, gap in fit_differences(CASES[name], method):
        assert gap <= RTOL, f"{key}: {gap:.2e}"


@pytest.mark.parametrize("name", [n for n, c in CASES.items() if "voom_default" in c])
def test_voom_with_limma_s_own_span(name):
    for key, gap in default_span(CASES[name]):
        assert gap <= RTOL, f"{key}: {gap:.2e}"


def test_tmm_where_most_counts_are_zero():
    sparse = REFERENCE["sparse_tmm"]
    ours = native.bulk_tmm(floats(sparse["counts"]), lib_size=floats(sparse["lib_size"]))
    assert difference("tmm", ours, sparse["tmm"]) <= RTOL


def test_the_references_cover_what_they_should():
    """Small p-values, an infinite and a finite prior, a capped total."""
    fits = [c[m] for c in CASES.values() for m in METHODS]
    assert min(floats(f["p_value"]).min() for f in fits) < 1e-40
    assert any(np.isinf(float(f["df_prior"])) for f in fits)
    assert any(np.isfinite(float(f["df_prior"])) for f in fits)
    assert any(
        float(f["df_total"]) < float(f["df_prior"]) + float(f["df_residual"]) for f in fits
    )


# ---------------------------------------------------------------- refusals


def small():
    """Six samples in two groups, five genes."""
    counts = np.arange(30, dtype=np.float64).reshape(6, 5) % 7 + 10.0
    design = np.column_stack([np.ones(6), np.repeat([0.0, 1.0], 3)])
    contrasts = np.array([[0.0], [1.0]])
    return dict(counts=counts, lib_size=counts.sum(axis=1), design=design, contrasts=contrasts)


def fit(**change):
    args = small() | change
    return native.bulk_fit(args.pop("counts"), **args)


def with_value(value):
    counts = small()["counts"]
    counts[2, 3] = value
    return counts


REFUSED = {
    "rank": (dict(design=np.ones((6, 2))), "rank"),
    "no residual": (
        dict(design=np.eye(6), contrasts=np.eye(6)[:, 1:2]),
        "no residual degrees of freedom",
    ),
    "two genes": (dict(counts=small()["counts"][:, :2]), "at least 3"),
    "nan": (dict(counts=with_value(np.nan)), "finite"),
    "inf": (dict(counts=with_value(np.inf)), "finite"),
    "negative": (dict(counts=with_value(-1.0)), "negative"),
    "zero library": (dict(lib_size=np.array([1.0, 1.0, 0.0, 1.0, 1.0, 1.0])), "library size"),
    "library length": (dict(lib_size=np.ones(5)), "library sizes"),
    "design rows": (dict(design=np.ones((5, 1))), "rows"),
    "contrast rows": (dict(contrasts=np.ones((3, 1))), "rows"),
    "zero contrast": (dict(contrasts=np.zeros((2, 1))), "zeros"),
    "no contrast": (dict(contrasts=np.zeros((2, 0))), "contrasts"),
    "method": (dict(method="exact"), "voom"),
    "span": (dict(span=0.0), "span"),
    "all zero": (dict(counts=np.zeros((6, 5))), "zero"),
}


@pytest.mark.parametrize("method", METHODS)
def test_the_small_dataset_is_accepted(method):
    assert fit(method=method)["log_fc"].shape == (5, 1)


@pytest.mark.parametrize("name", REFUSED)
def test_bulk_fit_refuses(name):
    change, words = REFUSED[name]
    with pytest.raises(ValueError, match=words) as raised:
        fit(**change)
    assert type(raised.value) is ValueError


def test_the_other_functions_refuse():
    counts, lib = small()["counts"], small()["lib_size"]
    group = np.repeat([0, 1], 3).astype(np.uint32)
    bad = [
        lambda: native.bulk_filter(counts, lib_size=lib),
        lambda: native.bulk_filter(counts, lib_size=lib, group=group, design=small()["design"]),
        lambda: native.bulk_filter(counts, lib_size=lib, group=group[:4]),
        lambda: native.bulk_filter(counts, lib_size=lib, design=np.ones((5, 1))),
        lambda: native.bulk_filter(with_value(np.nan), lib_size=lib, group=group),
        lambda: native.bulk_tmm(with_value(-2.0), lib_size=lib),
        lambda: native.bulk_tmm(counts, lib_size=lib[:3]),
        lambda: native.bulk_log_cpm(counts, lib_size=lib * 0.0),
    ]
    for call in bad:
        with pytest.raises(ValueError) as raised:
            call()
        assert type(raised.value) is ValueError


def test_memory_layout_does_not_matter():
    case = CASES["two_groups"]
    counts, args = inputs(case, "voom")
    flipped = args | {k: np.asfortranarray(args[k]) for k in ("design", "contrasts")}
    a = native.bulk_fit(counts, **args)
    b = native.bulk_fit(np.asfortranarray(counts), **flipped)
    for key in a:
        assert np.array_equal(a[key], b[key]), key


if __name__ == "__main__":
    worst = {}

    def note(name, where, pairs):
        for key, gap in pairs:
            label = f"{where} {key}"
            if gap >= worst.get(label, (-1.0, ""))[0]:
                worst[label] = (gap, name)

    disagreements = 0
    for name, case in CASES.items():
        disagreements += sum(genes for _, genes in filter_differences(case))
        note(name, "data", matrix_differences(case))
        for method in METHODS:
            note(name, method, fit_differences(case, method))
        if "voom_default" in case:
            note(name, "voom, default span:", default_span(case))
    sparse = REFERENCE["sparse_tmm"]
    ours = native.bulk_tmm(floats(sparse["counts"]), lib_size=floats(sparse["lib_size"]))
    note("sparse_tmm", "data", [("tmm", difference("tmm", ours, sparse["tmm"]))])
    versions = ", ".join(f"{k} {v}" for k, v in REFERENCE["versions"].items())
    print(f"{len(CASES)} datasets against {versions}")
    print(f"filterByExpr, by group and by design: {disagreements} genes differ")
    print("largest relative difference per quantity (and the dataset it is in)")
    for label, (gap, where) in worst.items():
        print(f"  {label:<36} {gap:.1e}  {where}")
    for method in METHODS:
        p = min(floats(c[method]["p_value"]).min() for c in CASES.values())
        print(f"smallest p-value compared, {method}: {p:.1e}")

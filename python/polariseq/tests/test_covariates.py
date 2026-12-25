"""Covariates in ``tl.compare_conditions``, and ``tl.compare_proportions``.

Both must give limma's answers. ``data/covariates_reference.json`` and
``data/proportions_reference.json`` hold small generated datasets and what
edgeR 4.10 and limma 3.68 found on them
(``reproduce/benchmarks/relicence/covariates_reference.R`` writes them). Run
this file as a script to print the largest relative difference of each case.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import polariseq as ps
import polariseq._polariseq as core
import pytest

ad = pytest.importorskip("anndata")
pd = pytest.importorskip("pandas")
sp = pytest.importorskip("scipy.sparse")

DATA = Path(__file__).parent / "data"
EXPRESSION = json.loads((DATA / "covariates_reference.json").read_text())["cases"]
PROPORTIONS = json.loads((DATA / "proportions_reference.json").read_text())["cases"]


# ---------------------------------------------------------------- against limma

def _expression(case):
    """The case run through Polariseq: one "cell" per sample and cell type."""
    samples = pd.DataFrame(case["samples"])
    obs, counts = [], []
    for name, ty in case["types"].items():
        obs.append(samples.iloc[ty["rows"]].assign(cell_type=name))
        counts.append(np.asarray(ty["counts"], dtype=np.float32))
    obs = pd.concat(obs, ignore_index=True)
    x = np.vstack(counts)
    a = ps.AnnData(X=sp.csr_matrix(x), obs={c: obs[c].to_numpy() for c in obs.columns},
                   var_names=[f"g{j}" for j in range(x.shape[1])])
    table = ps.tl.compare_conditions(a, "condition", "control", groupby="cell_type",
                                     sample_key="donor", covariates=case["covariates"],
                                     min_cells=1)
    return table, a.uns["compare_conditions"]["groups"].set_index("group")


def _expression_pairs(case):
    """Per cell type and condition: ``{quantity: (Polariseq, limma)}``."""
    table, groups = _expression(case)
    for name, ty in case["types"].items():
        genes = [f"g{j}" for j in ty["keep"]]
        left_out = [s for s in groups.loc[name, "covariates_left_out"].split(", ") if s]
        assert left_out == ty["left_out"]
        for one in ty["comparisons"]:
            got = table[(table["cell_type"] == name) & (table["condition"] == one["condition"])]
            assert sorted(got["gene"]) == sorted(genes), "the same genes pass edgeR's filter"
            got = got.set_index("gene").loc[genes]
            assert groups.loc[name, "df_residual"] == ty["df_residual"]
            yield f"{name} {one['condition']}", {
                "coefficient": (got["log2_fold_change"], one["coefficient"]),
                "t": (got["t"], one["t"]),
                "p": (got["p_value"], one["p"]),
                "adj_p": (got["adj_p_value"], one["adjp"]),
                "df_prior": ([groups.loc[name, "df_prior"]], [ty["df_prior"]]),
            }


def _proportions(case, transform, monkeypatch):
    """The case run through Polariseq, and the core's answer (it has the coefficients)."""
    samples = pd.DataFrame(case["samples"])
    counts = np.asarray(case["counts"], dtype=int)
    sample, kind = np.nonzero(counts)
    number = counts[sample, kind]
    sample, kind = np.repeat(sample, number), np.repeat(kind, number)
    obs = {c: samples[c].to_numpy()[sample] for c in samples.columns}
    obs["cell_type"] = np.char.add("t", kind.astype(str))
    a = ps.AnnData(X=sp.csr_matrix((len(sample), 1), dtype=np.float32), obs=obs, var_names=["g"])
    fitted = {}
    fit = core.compare_proportions

    def keep_the_answer(*args, **kwargs):
        fitted.update(fit(*args, **kwargs))
        return fitted

    monkeypatch.setattr(core, "compare_proportions", keep_the_answer)
    table = ps.tl.compare_proportions(a, "condition", "control", "cell_type", "donor",
                                      covariates=case["covariates"] or None, transform=transform)
    monkeypatch.setattr(core, "compare_proportions", fit)
    return table, a.uns["compare_proportions"], fitted


def _proportion_pairs(case, transform, monkeypatch):
    table, stored, fitted = _proportions(case, transform, monkeypatch)
    want = case[transform]
    assert stored["df_residual"] == want["df_residual"]
    assert list(stored.get("covariates_left_out", [])) == case["left_out"]
    types = [f"t{k}" for k in range(len(case["counts"][0]))]
    raw = np.asarray(case["counts"], dtype=float)
    raw /= raw.sum(axis=1, keepdims=True)
    condition = np.asarray([s["condition"] for s in case["samples"]])
    assert len(want["comparisons"]) == len(fitted["comparisons"])
    for one, mine, unscaled in zip(want["comparisons"], fitted["comparisons"], want["unscaled"],
                                   strict=True):
        got = table[table["condition"] == one["condition"]].set_index("cell_type").loc[types]
        np.testing.assert_allclose(got["mean_proportion_reference"],
                                   raw[condition == "control"].mean(axis=0), rtol=1e-12)
        np.testing.assert_allclose(got["mean_proportion_condition"],
                                   raw[condition == one["condition"]].mean(axis=0), rtol=1e-12)
        pairs = {
            "coefficient": (mine["coefficient"], one["coefficient"]),
            "t": (got["t"], one["t"]),
            "p": (got["p_value"], one["p"]),
            "adj_p": (got["adj_p_value"], one["adjp"]),
            "df_prior": ([stored["df_prior"]], [float(want["df_prior"])]),
        }
        if np.isinf(float(want["df_prior"])):
            # every variance is the prior one, so t gives it back: (coefficient / t)^2 / unscaled
            prior = (np.asarray(mine["coefficient"]) / np.asarray(mine["t"])) ** 2 / unscaled
            pairs["s2_prior"] = (prior, np.full(len(types), want["s2_prior"]))
        yield str(one["condition"]), pairs


def _relative_difference(got, want) -> float:
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    same = got == want  # including two infinities
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.abs(got - want) / np.abs(want)
    d[same] = 0
    assert not np.isnan(d).any()
    return float(d.max())


def _agree(pairs):
    for where, quantities in pairs:
        for name, (got, want) in quantities.items():
            np.testing.assert_allclose(np.asarray(got, dtype=float), np.asarray(want, dtype=float),
                                       rtol=1e-9, atol=0, err_msg=f"{where}: {name}")


@pytest.mark.parametrize("name", sorted(EXPRESSION))
def test_covariates_match_limma(name):
    _agree(_expression_pairs(EXPRESSION[name]))


@pytest.mark.parametrize("transform", ["logit", "asin"])
@pytest.mark.parametrize("name", sorted(PROPORTIONS))
def test_proportions_match_limma(name, transform, monkeypatch):
    _agree(_proportion_pairs(PROPORTIONS[name], transform, monkeypatch))


def test_the_reference_covers_an_infinite_prior():
    assert PROPORTIONS["infinite_df_prior"]["logit"]["df_prior"] == "Inf"
    assert PROPORTIONS["infinite_df_prior"]["asin"]["df_prior"] == "Inf"
    assert (np.asarray(PROPORTIONS["absent_types"]["counts"]) == 0).any()


# ---------------------------------------------------------------- behavior

def _study(donors: int = 10) -> ad.AnnData:
    """Ten donors, five per condition, three cell types, 40 genes; each donor
    has an age, a sex and a batch."""
    rng = np.random.default_rng(11)
    age = rng.integers(20, 70, donors)
    rows, obs = [], []
    for d in range(donors):
        about = {"donor": f"d{d}", "condition": "control" if d < donors // 2 else "treated",
                 "age": int(age[d]), "sex": "FM"[d % 2], "batch": ["x", "y", "z"][d % 3]}
        depth = rng.lognormal(0, 0.3, 40)
        for kind, size in (("A", 40), ("B", 25), ("C", 15)):
            n = size + int(rng.integers(0, 15))
            rows.append(rng.poisson(2 * depth, size=(n, 40)))
            obs += [{**about, "cell_type": kind}] * n
    o = pd.DataFrame(obs)
    o.index = [f"c{i}" for i in range(len(o))]
    o["age_days"] = o["age"] * 365.25
    o["age_offset"] = o["age"] + 1_000_000
    o["batch_code"] = o["batch"].map({"x": 1, "y": 2, "z": 3}).astype(np.int64)
    o["female"] = o["sex"] == "F"
    o["same_as_condition"] = o["condition"].map({"control": "lab1", "treated": "lab2"})
    return ad.AnnData(sp.csr_matrix(np.vstack(rows).astype(np.float32)), obs=o,
                      var=pd.DataFrame(index=[f"g{j}" for j in range(40)]))


@pytest.fixture(scope="module")
def study_file(tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("covariates") / "study.h5ad"
    _study().write_h5ad(path)
    return str(path)


@pytest.fixture
def study(study_file):
    return ps.read_h5ad(study_file, mode="memory")


BY = dict(groupby="cell_type", sample_key="donor")


def _expr(a, **kw):
    table = ps.tl.compare_conditions(a, "condition", "control", **BY, **kw)
    return table.sort_values(["cell_type", "condition", "gene"], ignore_index=True)


def _prop(a, **kw):
    table = ps.tl.compare_proportions(a, "condition", "control", "cell_type", "donor", **kw)
    return table.sort_values(["condition", "cell_type"], ignore_index=True)


NUMBERS = ["t", "p_value", "adj_p_value"]


@pytest.mark.parametrize("compare", [_expr, _prop])
def test_the_units_of_a_covariate_do_not_matter(study, compare):
    years = compare(study, covariates="age")
    for other in ("age_days", "age_offset"):
        np.testing.assert_allclose(compare(study, covariates=other)[NUMBERS], years[NUMBERS],
                                   rtol=1e-9)
    assert not np.allclose(years["t"], compare(study)["t"], rtol=1e-6), "age was adjusted for"


@pytest.mark.parametrize("compare", [_expr, _prop])
def test_types_of_covariate(study, compare):
    key = "compare_conditions" if compare is _expr else "compare_proportions"

    def df(covariates):
        compare(study, covariates=covariates)
        stored = study.uns[key]
        if compare is _expr:
            return int(stored["groups"]["df_residual"].iloc[0])
        return stored["df_residual"]

    assert df(None) == 8
    assert df("batch_code") == 7, "a number is one column"
    assert df("batch") == 6, "three labels are two indicator columns"
    assert df("female") == 7
    np.testing.assert_allclose(compare(study, covariates="female")["t"],
                               compare(study, covariates="sex")["t"], rtol=1e-9)
    study.obs["batch_code"] = pd.Categorical(np.asarray(study.obs["batch_code"]))
    assert df("batch_code") == 6


@pytest.mark.parametrize("compare", [_expr, _prop])
def test_without_covariates_nothing_changes(study, compare):
    key = "compare_conditions" if compare is _expr else "compare_proportions"
    plain = compare(study)
    for none in (None, []):
        pd.testing.assert_frame_equal(compare(study, covariates=none), plain, check_exact=True)
        stored = study.uns[key]
        assert "covariates" not in stored["params"]
        assert "covariates_used" not in stored
        if compare is _expr:
            assert "covariates_used" not in stored["groups"]


def test_a_covariate_that_adds_nothing_is_left_out(study):
    # Each donor in both conditions: sex is then fixed by the donor.
    both = study.to_anndata()
    again = both.copy()
    again.obs["condition"] = np.where(again.obs["condition"] == "control", "treated", "control")
    again.obs_names = [f"{n}-again" for n in again.obs_names]
    x = sp.vstack([both.X, again.X]).tocsr()
    a = ps.AnnData(X=x, obs={c: np.concatenate([np.asarray(both.obs[c]), np.asarray(again.obs[c])])
                             for c in ("donor", "condition", "cell_type", "sex")},
                   var_names=list(both.var_names))
    plain = _expr(a)
    pd.testing.assert_frame_equal(_expr(a, covariates="sex"), plain, check_exact=True)
    groups = a.uns["compare_conditions"]["groups"]
    assert groups["paired"].all()
    assert list(groups["covariates_left_out"]) == ["sex"] * 3
    assert list(groups["covariates_used"]) == [""] * 3
    plain = _prop(a)
    pd.testing.assert_frame_equal(_prop(a, covariates="sex"), plain, check_exact=True)
    stored = a.uns["compare_proportions"]
    assert stored["paired"] and stored["covariates_left_out"] == ["sex"]


@pytest.mark.parametrize("compare", [_expr, _prop])
def test_covariates_that_cannot_be_used_are_refused(study, compare):
    with pytest.raises(KeyError, match="no_such_column"):
        compare(study, covariates="no_such_column")
    with pytest.raises(ValueError, match="condition_key"):
        compare(study, covariates="condition")
    with pytest.raises(ValueError, match="sample_key"):
        compare(study, covariates=["age", "donor"])

    values = np.asarray(study.obs["age"], dtype=float)
    for bad in (np.nan, np.inf):
        broken = values.copy()
        broken[0] = bad
        study.obs["broken"] = broken
        with pytest.raises(ValueError, match="'broken' has .*non-finite values in 1"):
            compare(study, covariates="broken")
    labels = np.asarray(study.obs["sex"], dtype=object).copy()
    labels[0] = None
    study.obs["broken"] = pd.Categorical(labels)
    with pytest.raises(ValueError, match="'broken' has missing"):
        compare(study, covariates="broken")

    varies = values.copy()
    varies[0] += 1
    study.obs["varies"] = varies
    with pytest.raises(ValueError, match="'varies' differs among the cells of one sample.*'d0'"):
        compare(study, covariates="varies")


def test_covariates_need_replicates(study):
    with pytest.raises(ValueError, match="sample_key"):
        ps.tl.compare_conditions(study, "condition", "control", covariates="age")


def test_a_confounded_design_is_named(study):
    with pytest.warns(UserWarning, match="confounded with same_as_condition"):
        table = _expr(study, covariates="same_as_condition")
    assert len(table) == 0
    assert study.uns["compare_conditions"]["groups"]["note"].str.contains("confounded").all()
    with pytest.raises(ValueError, match="'treated' is confounded with same_as_condition"):
        _prop(study, covariates="same_as_condition")


def test_too_few_samples_for_the_covariates(study):
    few = study[np.isin(np.asarray(study.obs["donor"]), ["d0", "d1", "d5", "d6"])]
    with pytest.warns(UserWarning, match="no residual degrees of freedom"):
        assert len(_expr(few, covariates=["age", "sex"])) == 0
    with pytest.raises(ValueError, match="no residual degrees of freedom"):
        _prop(few, covariates=["age", "sex"])


def test_proportions_refuse_what_cannot_be_compared(study):
    args = (study, "condition", "control", "cell_type", "donor")
    with pytest.raises(KeyError, match="nothing"):
        ps.tl.compare_proportions(study, "nothing", "control", "cell_type", "donor")
    with pytest.raises(KeyError, match="nothing"):
        ps.tl.compare_proportions(study, "condition", "control", "nothing", "donor")
    with pytest.raises(KeyError, match="nothing"):
        ps.tl.compare_proportions(study, "condition", "control", "cell_type", "nothing")
    with pytest.raises(KeyError, match="nobody"):
        ps.tl.compare_proportions(study, "condition", "nobody", "cell_type", "donor")
    with pytest.raises(KeyError, match="nobody"):
        ps.tl.compare_proportions(*args, conditions=["nobody"])
    with pytest.raises(ValueError, match="transform must be 'logit' or 'asin'"):
        ps.tl.compare_proportions(*args, transform="log")
    with pytest.raises(ValueError, match="no condition to compare with 'control'"):
        ps.tl.compare_proportions(*args, conditions=["control"])

    one = study[np.asarray(study.obs["cell_type"]) == "A"]
    with pytest.raises(ValueError, match="at least two cell types"):
        ps.tl.compare_proportions(one, "condition", "control", "cell_type", "donor")
    donor = np.asarray(study.obs["donor"])
    for keep, which in ((["d0", "d5", "d6"], "control"), (["d0", "d1", "d5"], "treated")):
        few = study[np.isin(donor, keep)]
        with pytest.raises(ValueError, match=f"at least two samples.*'{which}' has 1"):
            ps.tl.compare_proportions(few, "condition", "control", "cell_type", "donor")
    assert "compare_proportions" not in study.uns


def test_proportions_table_and_what_is_kept(study):
    table = ps.tl.compare_proportions(study, "condition", "control", "cell_type", "donor")
    assert list(table.columns) == ["cell_type", "condition", "mean_proportion_reference",
                                   "mean_proportion_condition", "proportion_ratio", "t",
                                   "p_value", "adj_p_value"]
    np.testing.assert_allclose(table["mean_proportion_reference"].sum(), 1, rtol=1e-12)
    np.testing.assert_array_equal(
        table["proportion_ratio"],
        table["mean_proportion_condition"] / table["mean_proportion_reference"])
    stored = study.uns["compare_proportions"]
    assert stored["table"] is table
    assert stored["params"] == {"condition_key": "condition", "reference": "control",
                                "groupby": "cell_type", "sample_key": "donor",
                                "transform": "logit"}
    assert stored["paired"] is False and stored["df_residual"] == 8 and stored["df_prior"] >= 0
    ps.tl.compare_proportions(study, "condition", "control", "cell_type", "donor",
                              key_added="other")
    assert "other" in study.uns


def test_only_the_cells_compared_are_checked_and_counted(study):
    donor = np.asarray(study.obs["donor"])
    study.obs["condition"] = pd.Categorical(np.select(
        [np.isin(donor, ["d0", "d1", "d2", "d3"]), np.isin(donor, ["d4", "d5", "d6"])],
        ["control", "drug"], "other"))
    other = np.asarray(study.obs["condition"]) == "other"
    study.obs["score"] = np.where(other, np.nan, np.asarray(study.obs["age"], dtype=float))
    two = study[~other]
    for compare in (_expr, _prop):
        got = compare(study, conditions=["drug"], covariates="score")
        want = compare(two, covariates="score")
        np.testing.assert_allclose(got[NUMBERS], want[NUMBERS], rtol=1e-12)
        with pytest.raises(ValueError, match="'score' has missing or non-finite"):
            compare(study, covariates="score")


def test_a_cell_without_a_type_is_not_counted(study):
    kind = np.asarray(study.obs["cell_type"], dtype=object).copy()
    kind[::7] = None
    study.obs["kind"] = pd.Categorical(kind)
    got = ps.tl.compare_proportions(study, "condition", "control", "kind", "donor")
    kept = study[~pd.isna(kind)]
    want = ps.tl.compare_proportions(kept, "condition", "control", "kind", "donor")
    pd.testing.assert_frame_equal(got, want, check_exact=True)


def test_on_a_file_backed_analysis(study_file, study, proj):
    lazy = ps.read_h5ad(study_file)
    got = _prop(lazy, covariates=["age", "sex"])
    assert not lazy.is_materialized, "proportions read obs only"
    pd.testing.assert_frame_equal(got, _prop(study, covariates=["age", "sex"]), check_exact=True)

    want = _expr(study, covariates=["age", "sex"])
    for mode in ("memory", "out-of-core"):
        a = ps.read_h5ad(study_file, mode=mode)
        ps.pp.normalize_total(a)
        pd.testing.assert_frame_equal(_expr(a, covariates=["age", "sex"]), want, check_exact=True)
        pd.testing.assert_frame_equal(_prop(a), _prop(study), check_exact=True)


def test_results_survive_writing_and_saving(study, tmp_path, proj):
    _expr(study, covariates=["age", "batch"])
    _prop(study, covariates="age")
    path = tmp_path / "compared.h5ad"
    study.write_h5ad(path)
    back = ad.read_h5ad(path)
    kept = back.uns["compare_conditions"]
    assert list(kept["params"]["covariates"]) == ["age", "batch"]
    assert list(kept["groups"]["covariates_used"]) == ["age, batch"] * 3
    kept = back.uns["compare_proportions"]
    assert list(kept["params"]["covariates"]) == ["age"]
    assert list(kept["covariates_used"]) == ["age"]
    np.testing.assert_array_equal(
        kept["table"]["p_value"], study.uns["compare_proportions"]["table"]["p_value"])

    study.save("compared")  # a saved analysis keeps them too
    again = ps.load(proj.path, "compared")
    assert again.uns["compare_conditions"]["params"]["covariates"] == ["age", "batch"]
    pd.testing.assert_frame_equal(again.uns["compare_proportions"]["table"],
                                  study.uns["compare_proportions"]["table"])


if __name__ == "__main__":
    patch = pytest.MonkeyPatch()
    cases = [(f"expression {n}", _expression_pairs(c)) for n, c in EXPRESSION.items()]
    cases += [(f"proportions {n} {t}", _proportion_pairs(c, t, patch))
              for n, c in PROPORTIONS.items() for t in ("logit", "asin")]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for label, pairs in cases:
            worst: dict[str, float] = {}
            for _, quantities in pairs:
                for name, (got, want) in quantities.items():
                    worst[name] = max(worst.get(name, 0.0), _relative_difference(got, want))
            print(label, " ".join(f"{k}={v:.1e}" for k, v in worst.items()))

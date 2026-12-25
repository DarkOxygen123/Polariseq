"""Comparing conditions (control against treated) within cell types.

Both steps run in the Rust core: the raw counts are summed per replicate,
condition and cell type in one streamed pass over wherever they are held (the
in-memory matrix while it is raw, the on-disk store, or the source files of an
in-memory analysis already normalized), and each cell type is tested in
parallel. Python receives only the result table.

The test of cell-type proportions needs only ``obs``: cells are counted per
sample and cell type here, and the Rust core fits the models.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

_MAX = 2**32 - 1


def categorical(values: Any) -> pd.Categorical:
    """An annotation column as a categorical (labels are kept compact)."""
    if isinstance(values, pd.Categorical):
        return values
    return pd.Categorical(np.asarray(values))


def _codes(cat: pd.Categorical) -> np.ndarray:
    return np.asarray(cat.codes, dtype=np.int64)


def _rust_matrix(X: Any) -> Any:
    """``X`` as the Rust core reads it. A numpy array or a scipy sparse matrix (what
    ``anndata.AnnData`` holds) is copied once; the caller's matrix is not changed."""
    from polariseq import SparseMatrix, _coerce_x, _is_disk, _is_sparse

    X = _coerce_x(X)
    if _is_disk(X) or _is_sparse(X):
        return X
    return SparseMatrix.from_dense(np.ascontiguousarray(X, dtype=np.float32))


def raw_counts(adata: Any) -> dict[str, Any]:
    """Where the raw counts of ``adata``'s current cells and genes are read."""
    from polariseq import _is_disk

    X = adata.X
    if _is_disk(X):
        return {"source": X}  # the store's raw counts, under any normalization
    if not any(k in adata.uns for k in ("normalize", "log1p", "pearson_residuals_normalization")):
        return {"source": _rust_matrix(X)}
    src = getattr(adata, "_source", None)
    if src is None:
        raise ValueError(
            "comparing conditions needs the raw counts, and this matrix is normalized with no "
            "file to read them from: read the data with ps.read_h5ad, or compare before "
            "normalize_total")
    rows = adata._rows if adata._rows is not None else np.arange(src["n_rows"])
    cols = adata._cols if adata._cols is not None else np.arange(src["n_cols"])
    maps = src["maps"] or [np.arange(src["n_cols"], dtype=np.uint32)]
    return {"source": list(src["paths"]), "gene_maps": [np.asarray(m, dtype=np.uint32) for m in maps],
            "n_cols": int(src["n_cols"]), "rows": np.asarray(rows, dtype=np.int64),
            "n_rows": int(src["n_rows"]), "cols": np.asarray(cols, dtype=np.uint32)}


def _per_source_row(src: dict[str, Any], unit: np.ndarray) -> np.ndarray:
    """Cells' units placed on the rows of the files they are read from."""
    if "rows" not in src:
        return unit
    out = np.full(src["n_rows"], _MAX, dtype=np.uint32)
    out[src["rows"]] = unit
    return out


def _file_args(src: dict[str, Any]) -> dict[str, Any]:
    if "rows" not in src:
        return {}
    return {"cols": src["cols"], "gene_maps": src["gene_maps"], "n_cols": src["n_cols"]}


def _units(cats: list[pd.Categorical], keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each cell's unit (the combination of its labels) and each unit's codes."""
    codes = [_codes(c) for c in cats]
    for c in codes:
        keep = keep & (c >= 0)
    key = np.zeros(len(keep), dtype=np.int64)
    for c, cat in zip(codes, cats, strict=True):
        key = key * max(1, len(cat.categories)) + np.maximum(c, 0)
    uniq, inv = np.unique(key[keep], return_inverse=True)
    unit = np.full(len(keep), _MAX, dtype=np.uint32)
    unit[keep] = inv.astype(np.uint32)
    parts = []
    rest = uniq
    for cat in reversed(cats):
        size = max(1, len(cat.categories))
        parts.append(rest % size)
        rest = rest // size
    return unit, np.stack(list(reversed(parts)), axis=1) if parts else np.zeros((0, 0))


def _covariate_names(adata: Any, covariates: Any, *, what: str, condition_key: str,
                     sample_key: str | None) -> list[str]:
    """The covariates asked for, each once, checked to be other columns of ``obs``."""
    from polariseq import _checks

    if covariates is None:
        return []
    names = list(dict.fromkeys([covariates] if isinstance(covariates, str) else covariates))
    for key in names:
        for arg, taken in (("condition_key", condition_key), ("sample_key", sample_key)):
            if key == taken:
                raise ValueError(f"{what}: covariates includes {key!r}, which is the {arg}; give "
                                 "other columns, such as sex, age or batch")
        _checks.groups_column(adata, key, what=what, arg="covariates")
    return names


def _sample_covariates(adata: Any, names: list[str], used: np.ndarray, cond: pd.Categorical,
                       rep: pd.Categorical, *, what: str
                       ) -> tuple[np.ndarray, list[tuple[str, list[np.ndarray]]]]:
    """The covariates of each sample (replicate x condition) among the ``used`` cells.

    Returns the samples' codes (``condition * n_replicates + replicate``, sorted) and, for each
    covariate, its name and columns of one value per sample: the values of a numeric column, or
    for any other an indicator of each level after the first one present.
    """
    idx = np.flatnonzero(used)
    n_rep = max(1, len(rep.categories))
    cc, rc = _codes(cond)[idx], _codes(rep)[idx]
    samples, first, inv = np.unique(cc * n_rep + rc, return_index=True, return_inverse=True)
    out = []
    for key in names:
        values = adata.obs[key]
        if isinstance(values, pd.Series):
            values = values.values
        if not hasattr(values, "dtype"):
            values = np.asarray(values)
        numeric = (not isinstance(values, pd.Categorical)
                   and pd.api.types.is_numeric_dtype(values.dtype)
                   and not pd.api.types.is_bool_dtype(values.dtype))
        if numeric:
            x = (values.astype(np.float64) if isinstance(values, np.ndarray)
                 else values.to_numpy(dtype=np.float64, na_value=np.nan))[idx]
            bad = ~np.isfinite(x)
        else:
            cat = categorical(values)[idx].remove_unused_categories()
            x = np.asarray(cat.codes, dtype=np.int64)
            bad = x < 0
        if bad.any():
            kind = "missing or non-finite" if numeric else "missing"
            raise ValueError(f"{what}: covariate {key!r} has {kind} values in {int(bad.sum()):,} of "
                             "the cells compared; fill them in, or leave those cells out first")
        varies = x != x[first][inv]
        if varies.any():
            i = int(np.flatnonzero(varies)[0])
            raise ValueError(
                f"{what}: covariate {key!r} differs among the cells of one sample, for example "
                f"replicate '{rep.categories[rc[i]]}' in condition '{cond.categories[cc[i]]}'. A "
                "covariate describes a whole sample (one replicate under one condition), such as "
                "the donor's sex or age, or the batch the sample was processed in")
        per = x[first]
        columns = ([per] if numeric else
                   [(per == level).astype(np.float64) for level in range(1, len(cat.categories))])
        out.append((key, columns))
    return samples, out


def compare_conditions(adata: Any, condition_key: str, reference: str, *,
                       groupby: str | None = None, sample_key: str | None = None,
                       conditions: list[str] | None = None, groups: list[str] | None = None,
                       covariates: str | list[str] | None = None,
                       min_cells: int = 10, key_added: str = "compare_conditions",
                       prior_count: float = 3.0) -> pd.DataFrame:
    from polariseq import _checks
    from polariseq._polariseq import compare_cells, compare_pseudobulk

    what = "compare_conditions"
    _checks.groups_column(adata, condition_key, what=what, arg="condition_key")
    if sample_key is not None:
        _checks.groups_column(adata, sample_key, what=what, arg="sample_key")
    if groupby is not None:
        _checks.groups_column(adata, groupby, what=what)
    names = _covariate_names(adata, covariates, what=what, condition_key=condition_key,
                             sample_key=sample_key)
    if names and sample_key is None:
        raise ValueError(f"{what}: covariates adjust the pseudobulk test, which needs sample_key; "
                         "the test without it (Welch's t-test on cells) takes no covariates")
    n = adata.n_obs
    cond = categorical(adata.obs[condition_key])
    _checks.values_in([reference], cond.categories, what=f"{what} reference",
                      column=f"obs[{condition_key!r}]")
    if conditions is not None:
        _checks.values_in(conditions, cond.categories, what=f"{what} conditions",
                          column=f"obs[{condition_key!r}]")
    grp = (categorical(adata.obs[groupby]) if groupby is not None
           else pd.Categorical.from_codes(np.zeros(n, dtype=np.int8), categories=["all cells"]))
    keep = np.ones(n, dtype=bool)
    if conditions is not None:
        keep &= np.isin(np.asarray(cond, dtype=object), [reference, *conditions])
    if groups is not None:
        _checks.values_in(groups, grp.categories, what=f"{what} groups",
                          column=f"obs[{groupby!r}]" if groupby else "the cells")
        keep &= np.isin(np.asarray(grp, dtype=object), list(groups))
    ref = list(cond.categories).index(reference)
    name = groupby or "group"
    genes = np.asarray(list(map(str, adata.var_names)), dtype=object)
    if sample_key is None:
        cc, gc = _codes(cond), _codes(grp)
        ok = keep & (cc >= 0) & (gc >= 0)
        label = np.where(ok, gc * len(cond.categories) + cc, _MAX).astype(np.uint32)
        rows, infos = compare_cells(_rust_matrix(adata.X), label, len(grp.categories),
                                    len(cond.categories), ref, min_cells=int(min_cells))
        method = "cells: Welch's t-test on the normalized values"
    else:
        rep = categorical(adata.obs[sample_key])
        unit, parts = _units([grp, cond, rep], keep)
        per_unit = None
        if names:
            # checked before the counts are read, so a bad covariate fails at once
            used = keep & (_codes(grp) >= 0) & (_codes(cond) >= 0) & (_codes(rep) >= 0)
            samples, per_sample = _sample_covariates(adata, names, used, cond, rep, what=what)
            at = np.searchsorted(samples, parts[:, 1] * max(1, len(rep.categories)) + parts[:, 2])
            per_unit = [(key, [c[at] for c in columns]) for key, columns in per_sample]
        src = raw_counts(adata)
        rows, infos = compare_pseudobulk(
            src["source"], _per_source_row(src, unit), len(parts),
            parts[:, 0].astype(np.uint32), parts[:, 1].astype(np.uint32),
            parts[:, 2].astype(np.uint32), ref, min_cells=int(min_cells),
            prior_count=float(prior_count), covariates=per_unit,
            condition_names=[str(c) for c in cond.categories], replicate_name=sample_key,
            **_file_args(src))
        method = ("pseudobulk: counts summed per replicate, edgeR filterByExpr and TMM, "
                  "limma-trend")
    table = pd.DataFrame({
        name: pd.Categorical.from_codes(rows["group"].astype(np.int64), categories=grp.categories),
        "condition": pd.Categorical.from_codes(rows["condition"].astype(np.int64),
                                               categories=cond.categories),
        "gene": genes[rows["gene"]],
        "log2_fold_change": rows["log_fc"],
        "mean_reference": rows["mean_reference"],
        "mean_condition": rows["mean_condition"],
        "pct_reference": rows["pct_reference"],
        "pct_condition": rows["pct_condition"],
        "t": rows["t"],
        "p_value": rows["p_value"],
        "adj_p_value": rows["adj_p_value"],
    })
    table = table.sort_values([name, "condition", "adj_p_value", "p_value"], kind="stable",
                              ignore_index=True)
    info = pd.DataFrame(infos)
    if len(info):
        info["group"] = [grp.categories[g] for g in info["group"]]
        for column in ("covariates_used", "covariates_left_out"):
            if names:
                info[column] = [", ".join(v) for v in info[column]]
            elif column in info:
                del info[column]
        if "condition" in info:
            info["condition"] = [cond.categories[c] for c in info["condition"]]
        # Mostly missing: anndata writes a category with gaps, not a text column with gaps.
        info["note"] = pd.Categorical(info["note"])
        skipped = info[info["note"].notna()]
        if len(skipped):
            import warnings

            warnings.warn("not compared: " + "; ".join(
                f"{r['group']}: {r['note']}" for _, r in skipped.iterrows()), stacklevel=3)
    params = {"condition_key": condition_key, "reference": reference, "groupby": groupby,
              "sample_key": sample_key, "min_cells": min_cells}
    if names:
        params["covariates"] = names
    adata.uns[key_added] = {"table": table, "groups": info, "method": method, "params": params}
    return table


def compare_proportions(adata: Any, condition_key: str, reference: str, groupby: str,
                        sample_key: str, *, conditions: list[str] | None = None,
                        covariates: str | list[str] | None = None, transform: str = "logit",
                        key_added: str = "compare_proportions") -> pd.DataFrame:
    from polariseq import _checks
    from polariseq._polariseq import compare_proportions as fit_proportions

    what = "compare_proportions"
    for arg, key in (("condition_key", condition_key), ("groupby", groupby),
                     ("sample_key", sample_key)):
        _checks.groups_column(adata, key, what=what, arg=arg)
    names = _covariate_names(adata, covariates, what=what, condition_key=condition_key,
                             sample_key=sample_key)
    if transform not in ("logit", "asin"):
        raise ValueError(f"{what}: transform must be 'logit' or 'asin', not {transform!r}")
    cond = categorical(adata.obs[condition_key])
    _checks.values_in([reference], cond.categories, what=f"{what} reference",
                      column=f"obs[{condition_key!r}]")
    if conditions is not None:
        conditions = [conditions] if isinstance(conditions, str) else list(conditions)
        _checks.values_in(conditions, cond.categories, what=f"{what} conditions",
                          column=f"obs[{condition_key!r}]")
    grp = categorical(adata.obs[groupby])
    rep = categorical(adata.obs[sample_key])
    ref = list(cond.categories).index(reference)
    cc, gc, rc = _codes(cond), _codes(grp), _codes(rep)
    used = (cc >= 0) & (gc >= 0) & (rc >= 0)
    if conditions is not None:
        used &= np.isin(np.asarray(cond, dtype=object), [reference, *conditions])

    # one row per sample (replicate x condition), one column per cell type present
    n_rep, n_types = max(1, len(rep.categories)), max(1, len(grp.categories))
    samples, row = np.unique(cc[used] * n_rep + rc[used], return_inverse=True)
    counts = np.bincount(row * n_types + gc[used], minlength=len(samples) * n_types)
    counts = counts.reshape(len(samples), n_types).astype(np.float64)
    types = np.flatnonzero(counts.sum(axis=0))
    counts = counts[:, types]
    if len(types) < 2:
        raise ValueError(f"{what}: at least two cell types are needed; the cells compared have "
                         f"{len(types)} in obs[{groupby!r}]")
    sample_cond, sample_rep = samples // n_rep, samples % n_rep
    if conditions is None:
        compared = [int(c) for c in np.unique(sample_cond) if c != ref]
    else:
        compared = [i for i, c in enumerate(cond.categories) if c in conditions and i != ref]
    if not compared:
        raise ValueError(f"{what}: there is no condition to compare with {reference!r}")
    for c in [ref, *compared]:
        have = int((sample_cond == c).sum())
        if have < 2:
            raise ValueError(f"{what}: at least two samples are needed in the reference and in each "
                             f"condition; condition '{cond.categories[c]}' has {have} (a sample is "
                             "one replicate under one condition)")
    per_sample = []
    if names:
        found, per_sample = _sample_covariates(adata, names, used, cond, rep, what=what)
        assert np.array_equal(found, samples)
    try:
        fit = fit_proportions(counts, sample_cond.astype(np.uint32), sample_rep.astype(np.uint32),
                              ref, covariates=per_sample or None,
                              condition_names=[str(c) for c in cond.categories],
                              replicate_name=sample_key, transform=transform)
    except ValueError as e:
        raise ValueError(f"{what}: {e}") from None

    parts = []
    for one in fit["comparisons"]:
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = one["mean_condition"] / one["mean_reference"]
        parts.append(pd.DataFrame({
            groupby: pd.Categorical.from_codes(types.astype(np.int64), categories=grp.categories),
            "condition": pd.Categorical.from_codes(
                np.full(len(types), one["condition"], dtype=np.int64), categories=cond.categories),
            "mean_proportion_reference": one["mean_reference"],
            "mean_proportion_condition": one["mean_condition"],
            "proportion_ratio": ratio,
            "t": one["t"],
            "p_value": one["p_value"],
            "adj_p_value": one["adj_p_value"],
        }))
    table = pd.concat(parts, ignore_index=True)
    table = table.sort_values(["condition", "adj_p_value", "p_value"], kind="stable",
                              ignore_index=True)
    params = {"condition_key": condition_key, "reference": reference, "groupby": groupby,
              "sample_key": sample_key, "transform": transform}
    if conditions is not None:
        params["conditions"] = conditions
    if names:
        params["covariates"] = names
    stored = {
        "table": table, "params": params,
        "method": f"proportions per sample, {transform} transform, linear model per cell type, "
                  "empirical Bayes without a trend (propeller's steps, not robust)",
        "paired": fit["paired"], "df_residual": fit["df_residual"], "df_prior": fit["df_prior"],
    }
    if names:
        stored["covariates_used"] = fit["covariates_used"]
        stored["covariates_left_out"] = fit["covariates_left_out"]
    adata.uns[key_added] = stored
    return table


def pseudobulk(adata: Any, sample_key: str, *, groupby: str | None = None,
               condition_key: str | None = None, min_cells: int = 0) -> Any:
    from polariseq import AnnData, _checks, _results
    from polariseq._polariseq import pseudobulk_sums

    for arg, k in (("sample_key", sample_key), ("groupby", groupby), ("condition_key", condition_key)):
        if k is not None:
            _checks.groups_column(adata, k, what="pseudobulk", arg=arg)
    keys = [k for k in (groupby, condition_key, sample_key) if k is not None]
    cats = [categorical(adata.obs[k]) for k in keys]
    unit, parts = _units(cats, np.ones(adata.n_obs, dtype=bool))
    src = raw_counts(adata)
    out = pseudobulk_sums(src["source"], _per_source_row(src, unit), len(parts),
                          **_file_args(src))
    kept = np.asarray(out["cells"]) >= min_cells
    obs: dict[str, Any] = {}
    for k, cat, col in zip(keys, cats, parts.T, strict=True):
        obs[k] = pd.Categorical.from_codes(col[kept].astype(np.int64), categories=cat.categories)
    obs["n_cells"] = np.asarray(out["cells"])[kept]
    names = ["_".join(str(obs[k][i]) for k in keys) for i in range(int(kept.sum()))]
    counts = _results.keep(adata, "pseudobulk", "counts", np.asarray(out["sums"])[kept])
    return AnnData(X=counts, obs=obs, obs_names=names, var_names=list(map(str, adata.var_names)))

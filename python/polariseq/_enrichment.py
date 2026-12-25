"""Gene sets and the two enrichment tests that read a differential expression table.

- :func:`gsea` ranks every tested gene by a statistic and asks whether the genes of
  a set gather at one end (preranked gene set enrichment analysis, Subramanian et
  al. 2005; small p-values by the adaptive multilevel splitting of Korotkevich et al.).
- :func:`ora` takes the significant genes and asks whether a set holds more of them
  than a random draw would (the upper tail of the hypergeometric distribution).

The running sums, the null distribution and the tail are computed in Rust
(``polariseq_core::enrichment``). This module reads the input table, matches
names, checks that the question can be answered and lays out the result.
"""

from __future__ import annotations

import gzip
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from polariseq import _checks
from polariseq import _polariseq as _native
from polariseq._markers import guess_species

_DATA = Path(__file__).parent / "data" / "gene_sets"
#: species -> (file, MSigDB release)
_HALLMARK = {"human": ("hallmark_human.gmt.gz", "2025.1.Hs"),
             "mouse": ("hallmark_mouse.gmt.gz", "2025.1.Mm")}

_LFC = ("log2_fold_change", "log2FoldChange", "logFC", "logfoldchange", "logfoldchanges")
_PADJ = ("adj_p_value", "padj", "FDR", "adj.P.Val", "pval_adj", "pvals_adj")
_BY = ("t", "score", "stat")
_ENSEMBL = re.compile(r"^ENS[A-Z]*G\d{11}(\.\d+)?$")
_DIRECTIONS = ("both", "up", "down", "separate")


# ---- gene sets --------------------------------------------------------------

def gene_sets(source: Any = "hallmark", *, species: str = "human") -> dict[str, list[str]]:
    """``{set name: genes}`` for a shipped collection or a GMT file."""
    if str(source).lower() == "hallmark":
        return _read_gmt(_DATA / _HALLMARK[_species(species)][0])
    path = Path(source)
    if not path.is_file():
        if path.is_dir():
            raise ValueError(f"gene_sets: {path} is a folder; give the path of a .gmt file")
        if path.name.lower().endswith((".gmt", ".gmt.gz")):
            raise FileNotFoundError(f"gene_sets: no file {path}{_checks._near(str(path))}")
        raise _checks.InputError(f"gene_sets: unknown source {str(source)!r}. Pass 'hallmark' or "
                                 "the path of a .gmt or .gmt.gz file."
                                 f"{_checks.suggest(source, ['hallmark'])}")
    return _read_gmt(path)


def _species(species: str) -> str:
    key = str(species).lower()
    if key not in _HALLMARK:
        raise ValueError(f"the Hallmark sets are shipped for species 'human' and 'mouse', not "
                         f"{species!r}; for another organism pass a .gmt file or a dict as sets")
    return key


def _read_gmt(path: Path) -> dict[str, list[str]]:
    with open(path, "rb") as fh:
        zipped = fh.read(2) == b"\x1f\x8b"
    opener = gzip.open if zipped else open
    sets: dict[str, list[str]] = {}
    try:
        with opener(path, "rt", encoding="utf-8-sig") as fh:
            for number, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                parts = line.rstrip("\r\n").split("\t")
                name = parts[0].strip()
                genes = list(dict.fromkeys(g.strip() for g in parts[2:] if g.strip()))
                if not name or not genes:
                    raise ValueError(f"gene_sets: line {number} of {path} is not a GMT line; each "
                                     "line is a set name, a description and its genes, separated "
                                     "by tabs")
                if name in sets:
                    raise ValueError(f"gene_sets: the set {name!r} appears twice in {path}")
                sets[name] = genes
    except UnicodeDecodeError:
        raise ValueError(f"gene_sets: {path} is not a text file in GMT format") from None
    if not sets:
        raise ValueError(f"gene_sets: {path} holds no gene sets")
    return sets


def _load_sets(sets: Any, species: str | None, names: pd.Index, what: str) -> tuple:
    """The sets asked for, and how to name them in the result."""
    if isinstance(sets, dict):
        out = {}
        for key, genes in sets.items():
            if isinstance(genes, (str, bytes)):
                raise ValueError(f"{what}: sets[{key!r}] is one string; give a list of genes")
            out[str(key)] = list(dict.fromkeys(str(g) for g in genes))
        if not any(out.values()):
            raise ValueError(f"{what}: sets is empty or its sets hold no genes")
        return out, {"source": "custom", "version": None, "species": species}
    if str(sets).lower() == "hallmark":
        kind = guess_species(list(names)) if species is None else _species(species)
        return (gene_sets("hallmark", species=kind),
                {"source": "MSigDB Hallmark", "version": _HALLMARK[kind][1], "species": kind})
    return gene_sets(sets), {"source": str(sets), "version": None, "species": species}


def _check_match(sets: dict, names: pd.Index, meta: dict, what: str) -> None:
    """The table's names and the sets' names are the same kind of name."""
    members = set().union(*sets.values())
    present = set(names)
    exact = len(members & present)
    n = max(len(present), 1)

    def share(test) -> float:
        return sum(1 for g in present if test(g)) / n

    n_members = max(len(members), 1)
    if share(_ENSEMBL.match) > 0.5 and sum(1 for g in members if _ENSEMBL.match(g)) / n_members < 0.5:
        raise ValueError(f"{what}: the genes are Ensembl ids (for example "
                         f"{next(g for g in names if _ENSEMBL.match(g))!r}) and the sets use gene "
                         "symbols. Add a column of symbols to the table and pass gene_column= its "
                         "name.")
    if share(str.isdigit) > 0.5 and sum(1 for g in members if g.isdigit()) / n_members < 0.5:
        raise ValueError(f"{what}: the genes are numbers (Entrez ids?) and the sets use gene "
                         "symbols. Add a column of symbols to the table and pass gene_column= its "
                         "name.")
    folded = len({g.upper() for g in members} & {g.upper() for g in present})
    example = (f"the sets write {_examples(members)}, the table {_examples(present)}")
    if folded >= 5 and folded > 2 * exact:
        other = {"human": "mouse", "mouse": "human"}.get(meta.get("species") or "")
        hint = f" For {other} data pass species={other!r}." if other else ""
        raise ValueError(f"{what}: {folded} genes of the sets are in the table if case is ignored "
                         f"and only {exact} as written: {example}. This looks like a species "
                         f"mismatch.{hint}")
    if exact == 0 or (exact / n_members < 0.05 and exact / n < 0.05):
        raise ValueError(f"{what}: only {exact} of the {len(members):,} genes in the sets are among "
                         f"the {len(present):,} genes of the table ({example}). Check the species "
                         "and the kind of gene name, or choose the column with gene_column=.")


def _examples(genes: Any) -> str:
    return ", ".join(repr(g) for g in sorted(genes)[:3])


# ---- reading the input ------------------------------------------------------

@dataclass
class _Input:
    """A DE result, read into the columns the tests need."""

    frame: pd.DataFrame  # name, the key columns, and the source's own columns
    keys: list
    layout: str  # compare, bulk, markers, deseq2, edger, limma, analysis, other
    lfc: str | None = None
    padj: str | None = None
    # A ranking that holds only some of the tested genes, and why we think so.
    truncated: str | None = None
    tested: list | None = None  # every tested gene, when the source knows it
    rerun: str = ""  # the call that stores every gene
    notes: dict = field(default_factory=dict)


def _layout(columns: set) -> str:
    if "condition" in columns and columns & {"pct_reference", "mean_condition"}:
        return "compare"
    if {"group", "rank", "gene"} <= columns and columns & {"score", "logfoldchange"}:
        return "markers"
    if "log2FoldChange" in columns:
        return "deseq2"
    if "logFC" in columns and columns & {"PValue", "logCPM", "FDR"}:
        return "edger"
    if "logFC" in columns and columns & {"P.Value", "adj.P.Val"}:
        return "limma"
    if "comparison" in columns:
        return "bulk"
    return "other"


def _first(columns: Any, choices: tuple) -> str | None:
    return next((c for c in choices if c in columns), None)


def _names(values: Any) -> pd.Series:
    """Gene names as strings; missing and empty ones as NaN."""
    s = pd.Series(np.asarray(values, dtype=object))
    ok = s.notna()
    s = s.where(ok, None)
    s[ok] = s[ok].astype(str).str.strip()
    return s.where(s.notna() & (s != ""), np.nan)


def _from_table(data: pd.DataFrame, gene_column: str | None, what: str) -> _Input:
    if not data.columns.is_unique:
        raise ValueError(f"{what}: the table has columns with the same name")
    columns = set(data.columns)
    layout = _layout(columns)

    if layout == "compare":
        keys = list(data.columns[:list(data.columns).index("condition") + 1])
    elif "comparison" in columns:
        keys = ["comparison"]
    elif "group" in columns:
        keys = ["group"]
    else:
        keys = []

    index_name = data.index.name
    if gene_column is not None:
        if gene_column in columns:
            names = _names(data[gene_column])
        elif gene_column == index_name:
            names = _names(data.index)
        else:
            raise _checks.InputError(f"{what}: no column {gene_column!r} in the table."
                                     f"{_checks.suggest(gene_column, data.columns)} Columns: "
                                     f"{_checks.listing(data.columns)}.")
    else:
        # The gene's id, then its symbol where the table has one.
        fallback = None
        if "gene" in columns:
            fallback = _names(data["gene"])
        elif layout in ("deseq2", "edger", "limma") or "symbol" in columns:
            if not pd.api.types.is_numeric_dtype(data.index.dtype):
                fallback = _names(data.index)
            elif "Unnamed: 0" in columns:  # R's write.csv, read with pandas
                fallback = _names(data["Unnamed: 0"])
        if "symbol" in columns:
            names = _names(data["symbol"])
            if fallback is not None:
                names = names.fillna(fallback)
        elif fallback is not None:
            names = fallback
        else:
            raise _checks.InputError(f"{what}: cannot tell which column holds the genes. Pass "
                                     f"gene_column=. Columns: {_checks.listing(data.columns)}.")

    frame = data.reset_index(drop=True).copy()
    frame["_name"] = names.to_numpy()
    inp = _Input(frame, keys, layout, lfc=_first(columns, _LFC), padj=_first(columns, _PADJ))
    if layout == "markers":
        inp.truncated = _truncated_markers(frame)
        inp.rerun = ("rerun ps.tl.rank_genes_groups with n_genes=adata.n_vars and take the table "
                     "with ps.get.markers(adata, n=adata.n_vars) and no filters, or pass adata "
                     "itself")
    return inp


def _truncated_markers(frame: pd.DataFrame) -> str | None:
    """Why a ``ps.get.markers`` table does not hold every tested gene, if it does not."""
    groups = frame.groupby("group", sort=False, dropna=False)
    tested = frame.attrs.get("n_tested")     # kept by filters, lost in a csv file
    if tested:
        short = int(groups.size().min())
        return f"a group has {short:,} of the {tested:,} genes tested" if short < tested else None
    first: set | None = None
    for label, g in groups:
        rank = np.sort(g["rank"].to_numpy())
        if not np.array_equal(rank, np.arange(1, len(rank) + 1)):
            return f"the ranks of group {label!r} have gaps"
        if "score" in g:
            score = g["score"].to_numpy(dtype=float)
            score = score[~np.isnan(score)]
            if not (score > 0).any() or not (score < 0).any():
                return f"the scores of group {label!r} all have the same sign"
        genes = set(g["_name"])
        if first is None:
            first = genes
        elif genes != first:
            return "the groups hold different genes"
    return None


def _from_analysis(adata: Any, gene_column: str | None, what: str) -> _Input:
    uns = adata.uns
    ranked = uns.get("rank_genes_groups")
    if ranked is None or len(ranked) == 0:
        hint = (" For a comparison of conditions pass its table, "
                "adata.uns['compare_conditions']['table']."
                if "compare_conditions" in uns else "")
        raise _checks.InputError(f"{what} needs adata.uns['rank_genes_groups'], which "
                                 f"ps.tl.rank_genes_groups makes; run it first.{hint}")

    params: dict = uns.get("rank_genes_groups_params") or {}
    names_field = ranked.get("names") if hasattr(ranked, "get") else None
    if getattr(getattr(names_field, "dtype", None), "names", None):  # Scanpy's record arrays
        params = ranked.get("params", params)
        wanted = {"names": "names", "scores": "scores", "logfoldchanges": "logfoldchanges",
                  "pvals_adj": "pvals_adj"}
        groups = {g: {k: ranked[v][g] for k, v in wanted.items() if v in ranked}
                  for g in names_field.dtype.names}
    else:
        groups = ranked

    disk = "disk_backed" in uns
    var = adata.var
    if disk:
        kept = np.asarray(var["kept"], dtype=bool) if "kept" in var else slice(None)
        source = adata
        tested = np.asarray(var["name"], dtype=object)[kept]
    else:
        source = adata.raw if params.get("use_raw") and getattr(adata, "raw", None) is not None \
            else adata
        var, kept = source.var, slice(None)
        own = list(source.var_names)
        tested = np.asarray(own if own else [f"gene_{i}" for i in range(source.n_vars)],
                            dtype=object)

    mapping = None
    column = gene_column or ("symbol" if "symbol" in var else None)
    if column is not None:
        if column not in var:
            raise _checks.InputError(f"{what}: no column {column!r} in adata.var."
                                     f"{_checks.suggest(column, var)} Columns: "
                                     f"{_checks.listing(var)}.")
        other = _names(np.asarray(var[column], dtype=object)[kept])
        other = other.fillna(pd.Series(tested).astype(str)).to_numpy()
        mapping = {str(a): b for a, b in zip(tested, other, strict=True)}
        tested = other

    parts = []
    stored = None
    for label, r in groups.items():
        names = [str(g) for g in r["names"]]
        stored = len(names) if stored is None else min(stored, len(names))
        part = {"group": str(label), "_name": names if mapping is None
                else [mapping.get(g, g) for g in names]}
        for key, column_name in (("scores", "score"), ("logfoldchanges", "logfoldchange"),
                                 ("pvals_adj", "pval_adj")):
            if key in r:
                part[column_name] = np.asarray(r[key], dtype=float)
        parts.append(pd.DataFrame(part))
    frame = pd.concat(parts, ignore_index=True)

    inp = _Input(frame, ["group"], "analysis",
                 lfc="logfoldchange" if "logfoldchange" in frame else None,
                 padj="pval_adj" if "pval_adj" in frame else None,
                 tested=[str(g) for g in tested])
    n = len(tested)
    if stored is not None and stored < n:
        group = params.get("groupby", "...")
        value = f"{n}" if disk else "adata.n_vars"
        note = (f" (the {n:,} genes the analysis kept; adata.n_vars is not that number on a "
                "disk-backed analysis)" if disk else "")
        inp.truncated = f"it holds the top {stored:,} of {n:,} tested genes per group"
        inp.rerun = (f"rerun ps.tl.rank_genes_groups(adata, groupby={group!r}, "
                     f"n_genes={value}){note}")
    return inp


def _read(data: Any, gene_column: str | None, what: str) -> _Input:
    if isinstance(data, pd.DataFrame):
        if not len(data):
            raise ValueError(f"{what}: the table is empty")
        return _from_table(data, gene_column, what)
    if hasattr(data, "uns"):
        return _from_analysis(data, gene_column, what)
    raise TypeError(f"{what}: data must be a table of differential expression (a DataFrame) or an "
                    f"analysis after ps.tl.rank_genes_groups, not {type(data).__name__}")


def _label(keys: list, values: tuple) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in zip(keys, values, strict=True)) or "the table"


def _comparisons(inp: _Input, what: str):
    """``(key values, rows)`` of each comparison, in the table's order."""
    if not inp.keys:
        groups = [((), inp.frame)]
    else:
        groups = [(k if isinstance(k, tuple) else (k,), g) for k, g in
                  inp.frame.groupby(inp.keys, sort=False, dropna=False, observed=True)]
    for values, rows in groups:
        named = rows["_name"].dropna()
        if len(named) >= 4 and len(named) >= 1.5 * named.nunique():
            raise ValueError(f"{what}: {_label(inp.keys, values)} holds {len(named):,} rows for "
                             f"{named.nunique():,} genes, which looks like several comparisons "
                             "stacked. Test one at a time, or name the column that tells them "
                             "apart 'comparison'.")
        yield values, rows


def _key_columns(keys: list, taken: list) -> list:
    """The result's names for the key columns, clear of its own columns."""
    return [f"{k}_key" if k in taken else k for k in keys]


def _numeric(rows: pd.DataFrame, column: str, what: str) -> np.ndarray:
    try:
        return pd.to_numeric(rows[column]).to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError):
        raise ValueError(f"{what}: the column {column!r} is not numeric") from None


def _bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values; a missing one stays missing."""
    out = np.full(p.size, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    if ok.size:
        order = ok[np.argsort(p[ok], kind="stable")]
        q = p[order] * ok.size / np.arange(1, ok.size + 1)
        out[order] = np.minimum(np.minimum.accumulate(q[::-1])[::-1], 1.0)
    return out


def _count(value: Any, name: str, what: str, lowest: int = 1) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < lowest:
        raise ValueError(f"{what}: {name} must be a whole number of at least {lowest}, not {value!r}")
    return int(value)


def _sizes(min_size: Any, max_size: Any, what: str) -> tuple[int, int]:
    low = _count(min_size, "min_size", what)
    high = _count(max_size, "max_size", what)
    if high < low:
        raise ValueError(f"{what}: max_size={high} is below min_size={low}")
    return low, high


def _no_sets(what: str, low: int, high: int, n: int, largest: int, smallest: int) -> ValueError:
    return ValueError(f"{what}: no set has between min_size={low} and max_size={high} genes among "
                      f"the {n:,} genes tested (the sets have {smallest} to {largest} of them). "
                      "Change min_size or max_size, or check that the table holds every tested gene.")


# ---- ranking ----------------------------------------------------------------

def _statistic(inp: _Input, by: str | None, what: str) -> str:
    frame = inp.frame
    numeric = [c for c in frame.columns
               if c != "_name" and pd.api.types.is_numeric_dtype(frame[c].dtype)
               and not pd.api.types.is_bool_dtype(frame[c].dtype)]
    if by is None:
        by = _first(frame.columns, _BY)
        if by is None:
            hint = ""
            if inp.layout == "edger":
                hint = (" edgeR's table has no signed statistic: add one, for example "
                        "table['signed'] = np.sign(table.logFC) * -np.log10(table.PValue), and "
                        "pass by='signed', or rank by='logFC'.")
            raise _checks.InputError(f"{what}: no test statistic (t, score or stat) to rank by; "
                                     f"pass by=. Numeric columns: {_checks.listing(numeric)}.{hint}")
    elif by not in frame.columns:
        raise _checks.InputError(f"{what}: no column {by!r} to rank by.{_checks.suggest(by, numeric)} "
                                 f"Numeric columns: {_checks.listing(numeric)}.")
    return by


def _ranking(rows: pd.DataFrame, by: str, label: str, what: str) -> tuple[pd.Series, dict]:
    """The genes of one comparison, highest statistic first, and what was dropped."""
    stat = _numeric(rows, by, what)
    t = pd.DataFrame({"name": rows["_name"].to_numpy(), "stat": stat})
    unnamed = int(t["name"].isna().sum())
    t = t[t["name"].notna()]
    nan = int(t["stat"].isna().sum())
    t = t[t["stat"].notna()]
    if not len(t):
        raise ValueError(f"{what}: {label} has no gene with a value of {by!r}")
    if not np.isfinite(t["stat"]).all():
        raise ValueError(f"{what}: {by!r} holds infinite values (a p-value of 0?) in {label}; rank "
                         "by a finite statistic")
    t = t.assign(size=t["stat"].abs()).sort_values(["size", "name"], ascending=[False, True],
                                                   kind="stable")
    once = t.drop_duplicates("name")
    ranked = once.sort_values(["stat", "name"], ascending=[False, True], kind="stable")
    dropped = {"genes_ranked": len(ranked), "genes_dropped_nan": nan,
               "genes_dropped_duplicate": len(t) - len(once), "genes_dropped_unnamed": unnamed}
    return ranked.set_index("name")["stat"], dropped


@dataclass
class _Prepared:
    """What gsea and its curve plot share: the sets, and each comparison's ranking."""

    sets: dict
    meta: dict
    keys: list
    by: str
    rankings: list  # (key values, ranking, counts)


def _prepare(data: Any, sets: Any, species: str | None, by: str | None, gene_column: str | None,
             what: str) -> _Prepared:
    inp = _read(data, gene_column, what)
    if inp.truncated:
        raise ValueError(f"{what}: this marker result does not hold every tested gene "
                         f"({inp.truncated}), and GSEA needs them all: {inp.rerun}.")
    by = _statistic(inp, by, what)
    rankings = []
    for values, rows in _comparisons(inp, what):
        label = _label(inp.keys, values)
        ranked, counts = _ranking(rows, by, label, what)
        stat = ranked.to_numpy()
        if not ((stat > 0).any() and (stat < 0).any()):
            sign = "positive" if (stat > 0).any() else "negative" if (stat < 0).any() else "zero"
            raise ValueError(f"{what}: {by!r} is only {sign} for {label}. GSEA compares the genes "
                             "that go up with those that go down, so it needs every tested gene "
                             "and a statistic with a sign.")
        if inp.layout != "markers" and inp.padj is not None and len(ranked) > 20:
            p = _numeric(rows, inp.padj, what)
            p = p[~np.isnan(p)]
            if p.size and (p <= 0.05).all():
                warnings.warn(f"{what}: every gene of {label} has {inp.padj} <= 0.05. GSEA needs "
                              "every tested gene, not only the significant ones.", stacklevel=3)
        rankings.append((values, ranked, counts))
    names = pd.Index(pd.unique(np.concatenate([r.index.to_numpy() for _, r, _ in rankings])))
    loaded, meta = _load_sets(sets, species, names, what)
    _check_match(loaded, names, meta, what)
    return _Prepared(loaded, meta, inp.keys, by, rankings)


# ---- GSEA -------------------------------------------------------------------

_GSEA_COLUMNS = ["set", "size", "es", "nes", "p_value", "adj_p_value", "log2err", "leading_edge"]


def gsea(data: Any, sets: Any = "hallmark", *, species: str | None = None, by: str | None = None,
         gene_column: str | None = None, min_size: int = 15, max_size: int = 500,
         exponent: float = 1.0, permutations: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Preranked GSEA of every comparison in ``data``; see ``ps.tl.gsea``."""
    what = "gsea"
    low, high = _sizes(min_size, max_size, what)
    permutations = _count(permutations, "permutations", what)
    seed = _count(seed, "seed", what, lowest=0)
    exponent = float(exponent)
    if not (np.isfinite(exponent) and exponent >= 0):
        raise ValueError(f"{what}: exponent must be 0 or more, not {exponent}")
    pre = _prepare(data, sets, species, by, gene_column, what)

    key_names = _key_columns(pre.keys, _GSEA_COLUMNS)
    out, record = [], []
    for values, ranked, counts in pre.rankings:
        position = {g: i for i, g in enumerate(ranked.index)}
        n = len(position)
        names, members, sizes = [], [], []
        small = large = 0
        for name, genes in pre.sets.items():
            found = [position[g] for g in genes if g in position]
            sizes.append(len(found))
            if len(found) < low:
                small += 1
            elif len(found) > high or len(found) >= n:
                large += 1
            else:
                names.append(name)
                members.append(np.sort(np.asarray(found, dtype=np.uint32)))
        if not names:
            raise _no_sets(what, low, high, n, max(sizes), min(sizes))
        offsets = np.concatenate([[0], np.cumsum([m.size for m in members])]).astype(np.int64)
        res = _native.gsea_prerank(
            np.ascontiguousarray(ranked.to_numpy(dtype=np.float64)), offsets,
            np.concatenate(members).astype(np.uint32), exponent=exponent,
            permutations=permutations, seed=seed)

        genes = ranked.index.to_numpy()
        leading = []
        for i, m in enumerate(members):
            es, peak = res["es"][i], res["peak"][i]
            if np.isnan(es) or es == 0:
                edge: Any = []
            elif es > 0:
                edge = m[m <= peak]
            else:
                edge = m[m >= peak][::-1]  # from the bottom of the ranking
            leading.append(";".join(genes[j] for j in edge))
        table = pd.DataFrame({
            "set": names, "size": [m.size for m in members], "es": res["es"], "nes": res["nes"],
            "p_value": res["p_value"], "adj_p_value": _bh(np.asarray(res["p_value"], dtype=float)),
            "log2err": res["log2err"], "leading_edge": leading,
        })
        table = table.assign(_size=-table["nes"].abs()).sort_values(
            ["p_value", "_size", "set"], kind="stable").drop(columns="_size")
        for k, v in reversed(list(zip(key_names, values, strict=True))):
            table.insert(0, k, v)
        out.append(table)
        record.append({**dict(zip(key_names, values, strict=True)), **counts, "sets_tested": len(names),
                       "sets_skipped_small": small, "sets_skipped_large": large})

    result = pd.concat(out, ignore_index=True)
    result.attrs = {"method": "gsea", **pre.meta, "by": pre.by, "min_size": low, "max_size": high,
                    "exponent": exponent, "permutations": permutations, "seed": seed,
                    "comparisons": record}
    return result


# ---- over-representation ----------------------------------------------------

_ORA_COLUMNS = ["direction", "set", "overlap", "size", "selected", "background",
                "fold_enrichment", "p_value", "adj_p_value", "genes"]


def _gene_list(values: Any, what: str, name: str) -> list:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{what}: {name} must be a list of genes, not one string")
    return list(dict.fromkeys(str(g).strip() for g in values if pd.notna(g) and str(g).strip()))


def _test_sets(selected: list, background: list, sets: dict, low: int, high: int) -> tuple:
    """Overlap and p-value of each set of a usable size, for one list of genes."""
    universe = set(background)
    chosen = [g for g in selected if g in universe]
    rows, small, large, sizes = [], 0, 0, []
    for name, genes in sets.items():
        inside = set(genes) & universe
        sizes.append(len(inside))
        if len(inside) < low:
            small += 1
        elif len(inside) > high:
            large += 1
        else:
            rows.append((name, [g for g in chosen if g in inside], len(inside)))
    if not rows:
        raise _no_sets("ora", low, high, len(universe), max(sizes), min(sizes))
    overlap = np.array([len(r[1]) for r in rows], dtype=np.uint64)
    size = np.array([r[2] for r in rows], dtype=np.uint64)
    p = np.asarray(_native.ora_test(overlap, size, len(chosen), len(universe)), dtype=float)
    expected = size * (len(chosen) / len(universe))
    with np.errstate(invalid="ignore", divide="ignore"):
        fold = np.where(expected > 0, overlap / expected, np.nan)
    table = pd.DataFrame({
        "set": [r[0] for r in rows], "overlap": overlap.astype(np.int64),
        "size": size.astype(np.int64), "selected": len(chosen), "background": len(universe),
        "fold_enrichment": fold, "p_value": p, "genes": [";".join(r[1]) for r in rows],
    })
    return table, {"sets_tested": len(rows), "sets_skipped_small": small,
                   "sets_skipped_large": large}


def _finish_ora(tables: list, keys: dict, separate: bool) -> pd.DataFrame:
    """One comparison's tables, adjusted together, with its key columns first."""
    table = pd.concat([t if d is None else t.assign(direction=d) for d, t in tables],
                      ignore_index=True)
    table["adj_p_value"] = _bh(table["p_value"].to_numpy(dtype=float))
    table = table.sort_values(["p_value", "set"], kind="stable")
    table = table[[c for c in _ORA_COLUMNS if c != "direction" or separate]]
    for k, v in reversed(list(keys.items())):
        table.insert(0, k, v)
    return table


def ora(data: Any, sets: Any = "hallmark", *, species: str | None = None, direction: str = "both",
        max_adj_p: float = 0.05, min_abs_log2fc: float = 0.0, background: Any = None,
        gene_column: str | None = None, min_size: int = 5, max_size: int = 500) -> pd.DataFrame:
    """Over-representation of the significant genes of ``data``; see ``ps.tl.ora``."""
    what = "ora"
    low, high = _sizes(min_size, max_size, what)
    if direction not in _DIRECTIONS:
        raise ValueError(f"{what}: direction must be one of {list(_DIRECTIONS)}, not {direction!r}")
    if not 0 < max_adj_p <= 1:
        raise ValueError(f"{what}: max_adj_p must be above 0 and at most 1, not {max_adj_p}")
    if not min_abs_log2fc >= 0:
        raise ValueError(f"{what}: min_abs_log2fc must be 0 or more, not {min_abs_log2fc}")
    given = None if background is None else _gene_list(background, what, "background")
    if given is not None and not given:
        raise ValueError(f"{what}: background is empty")
    settings = {"method": "ora", "direction": direction, "max_adj_p": max_adj_p,
                "min_abs_log2fc": min_abs_log2fc, "min_size": low, "max_size": high,
                "background_given": given is not None}

    if pd.api.types.is_list_like(data) and not isinstance(data, pd.DataFrame) \
            and not hasattr(data, "uns"):
        return _ora_list(_gene_list(data, what, "data"), sets, species, direction, min_abs_log2fc,
                         given, gene_column, low, high, settings)

    inp = _read(data, gene_column, what)
    if inp.padj is None:
        raise ValueError(f"{what}: no adjusted p-value column ({', '.join(_PADJ)}); ORA needs one "
                         "to pick genes. A list of genes with background= works too.")
    needs_lfc = direction != "both" or min_abs_log2fc > 0
    if needs_lfc and inp.lfc is None:
        raise ValueError(f"{what}: no log fold change column ({', '.join(_LFC)}), which "
                         "direction= and min_abs_log2fc= need")
    capped = False
    if inp.truncated:
        if inp.layout == "analysis":
            # The background is known. Only the up genes can be in the top of a ranking.
            if direction != "up":
                raise ValueError(f"{what}: this marker result does not hold every tested gene "
                                 f"({inp.truncated}), so genes that go down are missing: "
                                 f"{inp.rerun}, or pass direction='up'.")
        elif given is None:
            raise ValueError(f"{what}: this marker table does not hold every tested gene "
                             f"({inp.truncated}), so the background cannot be read from it: pass "
                             f"background= the genes tested, or {inp.rerun}.")
        elif direction != "up":
            warnings.warn(f"{what}: the marker table holds only some genes ({inp.truncated}); "
                          "genes that go down may be missing from the selection.", stacklevel=3)

    comparisons, record = [], []
    for values, rows in _comparisons(inp, what):
        label = _label(inp.keys, values)
        t = pd.DataFrame({"name": rows["_name"].to_numpy(), "padj": _numeric(rows, inp.padj, what)})
        t["lfc"] = _numeric(rows, inp.lfc, what) if inp.lfc else np.nan
        stat = _first(inp.frame.columns, _BY)
        t["size"] = np.abs(_numeric(rows, stat, what)) if stat else np.abs(t["lfc"])
        unnamed = int(t["name"].isna().sum())
        t = t[t["name"].notna()]
        nan = int(t["padj"].isna().sum())
        t = t[t["padj"].notna()]
        if not len(t):
            raise ValueError(f"{what}: {label} has no gene with a value of {inp.padj!r}")
        t = t.sort_values(["size", "padj", "name"], ascending=[False, True, True], kind="stable")
        once = t.drop_duplicates("name")
        duplicate = len(t) - len(once)
        # Highest first, so that the listed genes read as a ranking.
        once = once.sort_values(["padj", "size", "name"], ascending=[True, False, True],
                                kind="stable")
        passing = once["padj"] <= max_adj_p

        if inp.layout == "analysis":
            universe = inp.tested if given is None else given
            if inp.truncated:
                stored = rows["pval_adj"].to_numpy()
                if len(stored) and stored[-1] <= max_adj_p:
                    capped = True
                    warnings.warn(f"{what}: every stored gene of {label} down to the last is "
                                  "significant, so the selection is cut off at the genes "
                                  f"stored: {inp.rerun}.", stacklevel=3)
        else:
            universe = list(once["name"]) if given is None else given
            if given is None and len(once) > 1 and passing.all():
                raise ValueError(f"{what}: every gene of {label} has {inp.padj} <= {max_adj_p}, so "
                                 "the table looks filtered to the significant genes and cannot "
                                 "give the background: pass background= the genes tested.")
        if given is not None:
            outside = passing & ~once["name"].isin(set(given))
            if outside.any():
                warnings.warn(f"{what}: {int(outside.sum())} significant genes of {label} are not "
                              "in background and are left out", stacklevel=3)

        big = once["lfc"].abs() >= min_abs_log2fc if min_abs_log2fc > 0 else True
        chosen = once[passing & big]
        lists = {"up": chosen[chosen["lfc"] > 0], "down": chosen[chosen["lfc"] < 0],
                 "both": chosen}
        wanted = ["up", "down"] if direction == "separate" else [direction]
        comparisons.append((values, label, universe,
                            [(d, list(lists[d]["name"])) for d in wanted]))
        record.append({"genes_tested": len(set(universe)), "genes_dropped_nan": nan,
                       "genes_dropped_duplicate": duplicate, "genes_dropped_unnamed": unnamed,
                       "genes_selected": {d: len(lists[d]) for d in wanted}})

    names = pd.Index(pd.unique(np.array([g for c in comparisons for g in c[2]], dtype=object)))
    loaded, meta = _load_sets(sets, species, names, what)
    _check_match(loaded, names, meta, what)

    key_names = _key_columns(inp.keys, _ORA_COLUMNS)
    out = []
    for (values, label, universe, lists), entry in zip(comparisons, record, strict=True):
        tables = []
        for d, selected in lists:
            if not selected:
                warnings.warn(f"{what}: no gene of {label} passes the thresholds"
                              + (f" going {d}" if d != "both" else ""), stacklevel=2)
            table, counts = _test_sets(selected, universe, loaded, low, high)
            tables.append((d if direction == "separate" else None, table))
        keys = dict(zip(key_names, values, strict=True))
        out.append(_finish_ora(tables, keys, direction == "separate"))
        entry.update(keys)
        entry.update(counts)

    result = pd.concat(out, ignore_index=True)
    result.attrs = {**settings, **meta, "selection_capped": capped, "comparisons": record}
    return result


def _ora_list(selected: list, sets: Any, species: str | None, direction: str,
              min_abs_log2fc: float, given: list | None, gene_column: str | None, low: int,
              high: int, settings: dict) -> pd.DataFrame:
    what = "ora"
    if given is None:
        raise ValueError(f"{what}: a list of genes needs background=, the genes that were tested")
    if direction != "both" or min_abs_log2fc > 0 or gene_column is not None:
        raise ValueError(f"{what}: direction, min_abs_log2fc and gene_column read a table; a list "
                         "of genes is tested as it is")
    if not selected:
        raise ValueError(f"{what}: the list of genes is empty")
    names = pd.Index(given)
    loaded, meta = _load_sets(sets, species, names, what)
    _check_match(loaded, names, meta, what)
    universe = set(given)
    outside = [g for g in selected if g not in universe]
    if len(outside) == len(selected):
        raise ValueError(f"{what}: none of the {len(selected)} genes is in background (for example "
                         f"{_examples(selected)} against {_examples(universe)})")
    if outside:
        warnings.warn(f"{what}: {len(outside)} of the {len(selected)} genes are not in background "
                      "and are left out", stacklevel=3)
    table, counts = _test_sets(selected, given, loaded, low, high)
    result = _finish_ora([(None, table)], {}, False).reset_index(drop=True)
    result.attrs = {**settings, **meta, "selection_capped": False,
                    "comparisons": [{"genes_tested": len(universe),
                                     "genes_dropped_unknown": len(outside), **counts}]}
    return result

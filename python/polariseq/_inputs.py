"""What the input files hold, and whether it fits: planning, the choice of mode, merged genes."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from polariseq._polariseq import scan_h5ad_genes, scan_h5ad_meta
from polariseq._project import current as _current_project
from polariseq._session import BudgetWarning, budget
from polariseq.planning import estimate as _estimate
from polariseq.planning import max_cells as _max_cells


def plan(
    path: str | list[str] | dict[str, str],
    *,
    genes: str = "intersection",
    n_hvg: int = 2000,
    n_pcs: int = 50,
    n_neighbors: int = 15,
    storage: str | None = None,
    with_umap: bool = True,
    verbose: bool = True):
    """Predict what an analysis will need, before reading the data.

    Reads only the file's description (its numbers of cells, genes and stored values), then predicts
    the peak memory and disk of each step under the budget, names the step that needs the most, and
    chooses where the analysis would run: in memory when the matrix takes at most half the budget,
    otherwise out of core. It returns at once, whatever the size of the file.

    Args:
        path: The file; or several, as a list of paths or a dict from each dataset's label to its
            path, planned as the one dataset ``read_h5ad`` reads from them.
        genes: For several files, the genes kept: ``"intersection"`` (default) or ``"union"``.
        n_hvg, n_pcs, n_neighbors: The analysis settings that change the cost.
        storage: Plan for a given mode: ``"ram"`` (in memory) or ``"spill"`` (out of core).
        with_umap: Include the UMAP step.
        verbose: Print the report as well as returning the plan.

    Returns:
        The plan: ``fits`` (whether it fits the budget), ``peak_gb``, ``limiting_step``,
        ``rows_per_block``, the cost of every step, and for several files each one's shape and the
        genes it keeps (``datasets``).

    Examples:
        ```python
        plan = ps.plan("atlas.h5ad")
        print(plan.fits, plan.peak_gb, plan.limiting_step)
        ```

    See also:
        ``ps.set_budget``, ``ps.max_cells``, ``ps.read_h5ad``.
    """
    from polariseq import _checks

    if isinstance(path, (str, os.PathLike)):
        meta = scan_h5ad_meta(_checks.input_file(path, what="plan"))
        shape = (int(meta["n_cells"]), int(meta["n_genes"]), int(meta["nnz"]))
        datasets: list[dict[str, Any]] = []
    else:
        datasets, n_genes = _plan_datasets(path, genes)
        shape = (sum(d["n_cells"] for d in datasets), n_genes, sum(d["nnz"] for d in datasets))
    p = _estimate(
        *shape,
        budget(),
        n_hvg=n_hvg,
        n_pcs=n_pcs,
        n_neighbors=n_neighbors,
        storage=storage,
        with_umap=with_umap,
        n_files=max(1, len(datasets)),
        densest_nnz_per_row=_densest_nnz_per_row(datasets),
        network_project=_project_on_network(),
    )
    p.datasets = datasets
    if verbose:
        print(p.report())
    return p


def _project_on_network() -> bool:
    """Whether the current project folder is on a network file system."""
    from polariseq.resources import is_network_filesystem

    proj = _current_project()
    return proj is not None and is_network_filesystem(str(proj.path))


def _densest_nnz_per_row(datasets: list[dict[str, Any]]) -> int | None:
    """Values per cell of the densest of several files, which the planner
    charges the gene-selection pass at; ``None`` for a single file, whose
    blocks are planned at its average."""
    if len(datasets) < 2:
        return None
    return int(max(d["nnz"] / max(1, d["n_cells"]) for d in datasets))


def max_cells(
    *,
    n_genes: int = 30_000,
    nnz_per_cell: int = 2_000,
    storage: str | None = None,
    **kwargs: Any,
) -> int:
    """The largest number of cells the budget can analyze.

    The question ``plan`` answers, the other way round: how large a dataset of a given density this
    machine can take, in memory or out of core.

    Args:
        n_genes: The genes in the dataset.
        nnz_per_cell: Stored (nonzero) values per cell, the density of the data.
        storage: ``None`` (the planner chooses), ``'ram'`` (in memory) or ``'spill'`` (out of core).
        **kwargs: Analysis settings that change the cost, as for ``plan`` (``n_hvg``, ``n_pcs``,
            ``n_neighbors``, ``with_umap``).

    Returns:
        The largest number of cells.

    Examples:
        ```python
        ps.max_cells()                    # the planner's choice of mode
        ps.max_cells(storage="spill")     # out of core
        ```

    See also:
        ``ps.plan``, ``ps.set_budget``.
    """
    return _max_cells(
        budget(), n_genes=n_genes, nnz_per_cell=nnz_per_cell, storage=storage, **kwargs
    )


def _warn_if_over_budget(n_cells: int, n_genes: int, nnz: int, path: str) -> None:
    """Warn when holding this matrix in memory is predicted to exceed the budget.

    Costed with the same model and defaults as :func:`plan`, from shape alone,
    so it reads nothing and the numbers match what ``ps.plan(path)`` prints.
    """
    b = budget()
    ram = _estimate(n_cells, n_genes, nnz, b, storage="ram")
    if ram.fits:
        return
    import os
    import warnings

    name = os.path.basename(path)
    rec = _estimate(n_cells, n_genes, nnz, b)
    if not rec.fits:
        advice = "No mode fits this budget; see ps.plan() for the floor."
    elif rec.storage == "spill":
        advice = (f"ps.plan() recommends out-of-core for this file: "
                  f'ps.process_diskbacked("{path}").')
    else:
        advice = "ps.plan() recommends the packed in-memory form for this file."
    warnings.warn(
        f"in-memory analysis of {name} is predicted to peak at "
        f"{ram.peak_gb:.1f} GB, above the {b.ram_gb:.1f} GB budget "
        f"(limiting step: {ram.limiting_step}). The budget does not bound the "
        f"in-memory mode. {advice}",
        BudgetWarning,
        stacklevel=3,
    )


def estimate_dataset_size_gb(path: str) -> float:
    """Estimate the in-memory size of a .h5ad dataset's CSR matrix in GB."""
    import os
    return os.path.getsize(path) / 1e9


def needs_disk_backing(path: str) -> bool:
    """Check if a dataset exceeds the RAM limit and needs disk-backed processing."""
    return estimate_dataset_size_gb(path) * 1e9 > budget().ram_bytes

MODES = ("auto", "memory", "out-of-core")

#: Stored values the in-memory matrix can hold: its row pointers are 32-bit.
#: The out-of-core store's are 64-bit, so larger matrices are analyzed there.
MAX_IN_MEMORY_VALUES = 2**32 - 1


def _too_large_for_memory(nnz: int, path: str) -> str:
    return (f"{os.path.basename(path)} has {nnz:,} stored values, more than the "
            f"{MAX_IN_MEMORY_VALUES:,} the in-memory mode holds; analyze it out of core "
            "(mode='out-of-core', or ps.process_diskbacked)")


def _choose_mode(mode: str, n_obs: int, n_vars: int, nnz: int, fmt: str, path: str) -> str:
    """The mode an analysis of this matrix runs in: the planning step's
    choice for the active budget, unless the caller fixed one."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    if nnz > MAX_IN_MEMORY_VALUES:
        # Only the out-of-core store can address this many values.
        if mode == "memory":
            raise ValueError(_too_large_for_memory(nnz, path))
        if fmt != "h5ad":
            raise NotImplementedError("the out-of-core mode, which this matrix needs, reads .h5ad "
                                      "files; convert it to .h5ad")
        return "out-of-core"
    if mode == "auto":
        b = budget()
        mode = "memory"
        if _estimate(n_obs, n_vars, nnz, b).storage == "spill":
            # Out of core only when that mode can meet the budget. Below its
            # floor nothing fits, and the in-memory mode runs with a warning,
            # the budget being advisory there.
            ooc = _estimate(n_obs, n_vars, nnz, b, storage="spill")
            if b.ram_bytes >= ooc.min_budget_bytes:
                mode = "out-of-core"
        if mode == "out-of-core" and fmt != "h5ad":
            import warnings

            warnings.warn(
                f"{os.path.basename(path)} would be analyzed out of core, which reads .h5ad "
                "files; it is analyzed in memory instead (convert it to .h5ad to stay "
                "within the budget)",
                BudgetWarning,
                stacklevel=4,
            )
            mode = "memory"
    elif mode == "out-of-core" and fmt != "h5ad":
        raise NotImplementedError("the out-of-core mode reads .h5ad files")
    return mode


def _default_name(path: str) -> str:
    """The folder name of a dataset in the project: its file name without
    the extension (the folder name for a 10x directory)."""
    base = os.path.basename(os.path.normpath(path))
    for ext in (".h5ad", ".h5", ".loom"):
        if base.endswith(ext):
            return base[: -len(ext)]
    return base

#: A gene outside the merged set in a file's gene map (`merge::DROPPED`).
_DROPPED = 2**32 - 1


def _sources(paths: Any) -> list[tuple[str, str]]:
    """(label, path) of each dataset read as one: a dict's keys, or else each
    file's name without its extension."""
    if isinstance(paths, dict):
        pairs = [(str(k), os.fspath(v)) for k, v in paths.items()]
    else:
        pairs = [(_default_name(os.fspath(p)), os.fspath(p)) for p in paths]
    if not pairs:
        raise ValueError("no datasets given")
    labels = [k for k, _ in pairs]
    for k in labels:
        if labels.count(k) > 1:
            raise ValueError(f"two datasets are labelled {k!r}; pass a dict "
                             "{label: path} to name them")
    return pairs


def _merged_genes(var_lists: list[list[str]], genes: str,
                  paths: list[str]) -> tuple[list[str], list[np.ndarray]]:
    """The genes of files read as one, and each file's map into them (its
    gene ``j`` is merged column ``map[j]``, or ``_DROPPED``), in the order of
    ``anndata.concat``: an intersection keeps the first file's order; a union
    is sorted by name unless every file lists the same genes."""
    import functools

    import pandas as pd

    if genes not in ("intersection", "union"):
        raise ValueError(f"genes must be 'intersection' or 'union', not {genes!r}")
    indexes = []
    for names, path in zip(var_lists, paths, strict=True):
        ix = pd.Index(names)
        if len(ix) == 0:
            raise ValueError(f"{path}: no gene names to match the files by")
        if not ix.is_unique:
            raise ValueError(f"{path}: gene names repeat ({ix[ix.duplicated()][0]!r}), so its "
                             "genes cannot be matched to the other files' by name")
        indexes.append(ix)
    join = pd.Index.intersection if genes == "intersection" else pd.Index.union
    merged = functools.reduce(join, indexes)
    if len(merged) == 0:
        raise ValueError("the datasets share no genes")
    maps = [np.where(m < 0, _DROPPED, m).astype(np.uint32)
            for m in (merged.get_indexer(ix) for ix in indexes)]
    return [str(g) for g in merged], maps


def _plan_datasets(paths: Any, genes: str) -> tuple[list[dict[str, Any]], int]:
    """Each dataset's shape and genes kept when read as one, and the merged
    gene count: from the files' metadata and gene names, not their cells."""
    from polariseq import _checks

    sources = _sources(paths)
    scans = [scan_h5ad_genes(_checks.input_file(p, what="plan")) for _, p in sources]
    names, maps = _merged_genes([s["var_names"] for s in scans], genes, [p for _, p in sources])
    return [{"label": k, "path": p, "n_cells": int(s["n_obs"]), "n_genes": int(s["n_vars"]),
             "nnz": int(s["nnz"]), "genes_kept": int((m != _DROPPED).sum())}
            for (k, p), s, m in zip(sources, scans, maps, strict=True)], len(names)


def _merged_name(labels: list[str]) -> str:
    """The project folder of datasets read as one: their labels joined, or,
    past 64 characters, the first label, the count and a digest."""
    import hashlib
    import re

    name = "+".join(labels)
    if len(name) > 64:
        digest = hashlib.sha1("\0".join(labels).encode()).hexdigest()[:8]
        name = f"{labels[0]}+{len(labels) - 1}_more_{digest}"
    return re.sub(r"[^\w.+-]", "_", name)


def _remap_rows(rows: dict, gmap: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A file's rows, as :func:`read_h5ad_rows` returns them, in merged
    columns: values, indices and row pointers, dropped genes removed and each
    row sorted (as the Rust reader writes them)."""
    ip = np.asarray(rows["indptr"], dtype=np.int64)
    m = gmap[np.asarray(rows["indices"], dtype=np.int64)]
    keep = m != _DROPPED
    ip = np.concatenate([[0], np.cumsum(keep)])[ip]
    m, data = m[keep], np.asarray(rows["data"])[keep]
    order = np.lexsort((m, np.repeat(np.arange(len(ip) - 1), np.diff(ip))))
    return data[order], m[order], ip


def _file_record(path: str) -> dict[str, Any]:
    """What identifies a file's contents: its path, size and modification time."""
    st = os.stat(path)
    return {"path": os.path.abspath(path), "bytes": st.st_size, "mtime": int(st.st_mtime)}

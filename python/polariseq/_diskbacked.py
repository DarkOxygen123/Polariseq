"""``ps.process_diskbacked``: the pipeline in one call, out of core."""

from __future__ import annotations

import numpy as np

from polariseq._anndata import AnnData
from polariseq._inputs import estimate_dataset_size_gb, plan
from polariseq._matrix import _OnFile
from polariseq._polariseq import disk_backed_preprocess as _disk_backed_preprocess
from polariseq._polariseq import scan_h5ad, scan_h5ad_genes
from polariseq._pp import _mito_mask, pp
from polariseq._session import BudgetWarning, budget
from polariseq._session import workflow as _workflow
from polariseq._tl import tl


def _windows_pid_alive(pid: int) -> bool:
    """Whether a process with this id exists (Windows; os.kill(pid, 0) means Ctrl+C there, not a check).

    A process that cannot be opened for another reason (access denied) counts as alive.
    """
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.GetExitCodeProcess.restype = wintypes.BOOL
    k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.CloseHandle.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ctypes.get_last_error() != 87  # ERROR_INVALID_PARAMETER: no such process
    try:
        code = wintypes.DWORD()
        if k32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return code.value == 259  # STILL_ACTIVE
        return True
    finally:
        k32.CloseHandle(handle)


def _sweep_orphan_spills(spill_dir: str) -> int:
    """Delete spill files left by processes that no longer exist.

    Spills are named ``raw_<pid>.*`` / ``hvg_<pid>.*``. A run that is killed
    or crashes cannot delete its own (and before 2026-09-29 no run deleted
    its raw spill at all), so each out-of-core run starts by removing those
    of dead processes. A pid that is alive, or that belongs to another user,
    is left alone. Returns the bytes freed.
    """
    import os
    import re

    pat = re.compile(r"^(?:raw|hvg)_(\d+)\.(?:data|indices|indptr)$")
    freed = 0
    try:
        names = os.listdir(spill_dir)
    except OSError:
        return 0
    for name in names:
        m = pat.match(name)
        if not m:
            continue
        pid = int(m.group(1))
        if pid == os.getpid():
            continue
        if os.name == "nt":
            try:
                if _windows_pid_alive(pid):
                    continue
            except (OSError, AttributeError):
                continue  # cannot tell: leave the files alone
        else:
            try:
                os.kill(pid, 0)
                continue  # alive
            except PermissionError:
                continue  # alive, another user's
            except ProcessLookupError:
                pass
            except OSError:
                continue
        path = os.path.join(spill_dir, name)
        try:
            size = os.path.getsize(path)
            os.remove(path)
            freed += size
        except OSError:
            pass
    return freed


def _read_h5ad_names(path: str, keys: tuple[str, ...] = ("obs", "var")) -> dict[str, np.ndarray | None]:
    """Cell and gene names from a `.h5ad`, without touching the matrix.

    The index lives under the name in the group's `_index` attribute, but
    its *encoding* varies by AnnData version: older files store a plain
    string dataset, newer ones a `nullable-string-array` group holding
    `values` and a `mask`. Both are handled. Anything unreadable yields
    None and the caller falls back to positional identifiers rather than
    failing a whole pipeline over labels. ``keys`` limits the read to cells
    or genes: millions of cell names are a few hundred megabytes, which an
    out-of-core run must not hold while it streams the matrix.
    """
    out: dict[str, np.ndarray | None] = {"obs": None, "var": None}
    try:
        import h5py
    except ImportError:
        # h5py is not a dependency: the core's own reader gives the same names (gene names alone
        # when no cell names are asked for).
        try:
            meta = scan_h5ad(str(path)) if "obs" in keys else scan_h5ad_genes(str(path))
            for key in keys:
                names = meta.get(f"{key}_names")
                if names:
                    out[key] = np.asarray(names, dtype=str)
        except (OSError, RuntimeError, ValueError):
            pass
        return out
    try:
        with h5py.File(path, "r") as f:
            for key in keys:
                grp = f.get(key)
                if grp is None:
                    continue
                name = grp.attrs.get("_index", "_index")
                if isinstance(name, bytes):
                    name = name.decode()
                node = grp.get(str(name))
                if isinstance(node, h5py.Group):
                    # nullable-string-array: values + a validity mask.
                    node = node.get("values")
                if not isinstance(node, h5py.Dataset):
                    continue
                out[key] = np.asarray(
                    [v.decode() if isinstance(v, bytes) else str(v) for v in node[:]]
                )
    except (OSError, KeyError, ValueError):
        pass
    return out


def process_diskbacked(
    path: str,
    *,
    n_hvg: int = 2000,
    n_pcs: int = 50,
    n_neighbors: int = 15,
    target_sum: float = 1e4,
    resolution: float = 1.0,
    seed: int = 42,
    min_genes: int = 0,
    max_genes: float = np.inf,
    min_counts: float = 0,
    max_counts: float = np.inf,
    max_pct_mt: float = np.inf,
    mito_prefix: str = "MT-",
    min_cells: int = 0,
    include: list[str] | None = None,
) -> AnnData:
    """Run the whole analysis, from quality control to Leiden clusters, in one call, out of core.

    Copies the counts from the file into the project folder without holding the matrix in memory, then
    runs quality control, the cell and gene filters, normalization, gene selection, PCA, the neighbor
    graph and Leiden clustering. It applies the same steps, in the same order and with the same
    defaults, as the step-by-step functions, so both analyze the same cells and genes. The workflow
    (``set_workflow``) decides the gene selection, normalization and scaling.

    The filters keep every cell and gene unless you set them.

    Args:
        path: The ``.h5ad`` file.
        n_hvg: The number of genes to select.
        n_pcs: The number of principal components.
        n_neighbors: Neighbors per cell.
        target_sum: The total each cell is scaled to.
        resolution: Leiden resolution.
        seed: Random seed (the step functions use 0 by default).
        min_genes: The fewest detected genes a cell may have, as in ``ps.pp.filter_cells``.
        max_genes: The most detected genes a cell may have.
        min_counts: The fewest total counts a cell may have.
        max_counts: The most total counts a cell may have.
        max_pct_mt: The largest share of mitochondrial counts, in percent.
        mito_prefix: The start of mitochondrial gene names, as in ``ps.pp.calculate_qc_metrics``.
        min_cells: The fewest kept cells a gene must be detected in, as in ``ps.pp.filter_genes``.
            Removed genes take no part in normalization, gene selection or PCA (``var['kept']``).
        include: Genes to keep whatever the ranking says, added to the top ``n_hvg``. A name not in
            the file, or a gene ``min_cells`` removes, is an error naming it.

    Returns:
        The analysis, with the quality metrics in ``obs`` and ``var``, ``obsm['X_pca']``, the neighbor
        graph and the Leiden clusters.

    Examples:
        ```python
        ps.project("atlas_analysis")
        adata = ps.process_diskbacked("atlas.h5ad", min_genes=200, min_cells=3)
        ps.tl.umap(adata)
        ```

    See also:
        ``ps.read_h5ad``, ``ps.plan``.
    """
    import os
    import time

    from polariseq import _checks

    path = _checks.input_file(path, what="process_diskbacked")
    file_gb = estimate_dataset_size_gb(path)
    spill_dir = budget().spill_dir
    os.makedirs(spill_dir, exist_ok=True)
    freed = _sweep_orphan_spills(spill_dir)
    if freed:
        print(f"[disk-backed] removed {freed / 1e9:.1f} GB of spill files left by "
              "processes that no longer exist")
    print(f"[disk-backed] {path}: {file_gb:.1f} GB file, spilling to {spill_dir}/")

    # Size the streamed blocks from the budget rather than a constant: the
    # working set of this path is a small multiple of one block, so this is
    # what keeps a big-but-sparse file inside a small machine.
    sized = plan(
        path, n_hvg=n_hvg, n_pcs=n_pcs, storage="spill", verbose=False
    )
    # The working set has a floor — file residency plus the process plus one
    # block in flight — that block sizing cannot shrink below. A budget under
    # it is refused rather than honoured with ever-smaller blocks: measured
    # on the 800K-cell sweep, sub-floor requests demanded *more* memory than
    # requests at the floor, because the churn of the extra blocks outweighed
    # their size. Refusal is the budget meaning what it says.
    if budget().ram_bytes < sized.min_budget_bytes:
        raise ValueError(
            f"the {budget().ram_gb:.1f} GB budget is below the out-of-core"
            f" working-set floor of {sized.min_budget_gb:.1f} GB for this file"
            " (spill-file residency + process + one block in flight); no block"
            " size meets it. Raise the budget (ps.set_budget) or analyse a"
            " subset. This refusal is deliberate: sub-floor runs were measured"
            " to demand more than runs at the floor."
        )
    print(
        f"[disk-backed] plan: {sized.rows_per_block:,}-row blocks, "
        f"predicted peak {sized.peak_gb:.2f} GB of {budget().ram_gb:.1f} GB budget"
        f" (floor {sized.min_budget_gb:.2f} GB)"
    )
    if sized.peak_bytes > budget().ram_bytes:
        # The streamed steps honour the budget by construction; the graph
        # steps hold per-cell results (neighbours, connectivities) for every
        # cell and cannot be streamed, so say so before running rather than
        # after.
        import warnings

        warnings.warn(
            f"the '{sized.limiting_step}' step is predicted to need "
            f"{sized.peak_gb:.1f} GB, above the {budget().ram_gb:.1f} GB budget: the "
            "per-cell graph steps scale with the number of cells and are not "
            "streamed. Raise the budget or analyse fewer cells.",
            BudgetWarning,
            stacklevel=2,
        )

    # Mitochondrial genes are marked exactly as calculate_qc_metrics marks
    # them. Only the gene names are read here, a small string read; the cell
    # names wait until the matrix pass is over (measured: holding a million
    # cell names through it raised the peak by 0.3 GB).
    var_names = _read_h5ad_names(path, keys=("var",))["var"]
    mito = _mito_mask(list(var_names), mito_prefix) if var_names is not None else None
    if max_pct_mt < np.inf and mito is None:
        raise ValueError(
            f"max_pct_mt needs mitochondrial genes: no gene name starts with {mito_prefix!r}"
        )
    forced: list[tuple[int, str]] = []
    if include is not None:
        from polariseq import _checks

        if var_names is None:
            raise ValueError(f"include: {path} has no gene names to match the genes by")
        pos = _checks.gene_positions(var_names, include, what="include")
        forced = [(int(i), str(var_names[i])) for i in pos]

    t0 = time.perf_counter()
    r = _disk_backed_preprocess(
        path, spill_dir, n_hvg, n_pcs, target_sum, seed, sized.rows_per_block, min_genes,
        max_genes=None if max_genes == np.inf else int(max_genes),
        min_counts=float(min_counts),
        max_counts=None if max_counts == np.inf else float(max_counts),
        max_pct_mt=None if max_pct_mt == np.inf else float(max_pct_mt),
        mito=mito,
        min_cells=int(min_cells),
        # Polariseq's workflow (set_workflow): genes ranked among those detected in more than 1% of
        # the cells, each cell normalized again over them, genes standardized before PCA
        hvg_floor_frac=0.01 if _workflow() == "polariseq" else 0.0,
        renormalize=1000.0 if _workflow() == "polariseq" else None,
        scale_pcs=_workflow() == "polariseq",
        include=forced,
    )
    prep_t = time.perf_counter() - t0
    filtered = int(r.get("n_obs_input", r["n_obs"])) - int(r["n_obs"])
    gene_keep = np.asarray(r["gene_keep"], dtype=bool)
    print(
        f"[disk-backed] spill + QC + normalize + log1p + HVG + PCA: {prep_t:.1f}s "
        f"({r['n_obs']:,} of {r.get('n_obs_input', r['n_obs']):,} cells"
        + (f", {filtered:,} removed by quality control" if filtered else "")
        + f" × {int(gene_keep.sum()):,} of {r['n_vars']:,} genes, {r['nnz']:,} nnz)"
    )

    # The embedding and the annotations are small; the matrix stays on disk.
    adata = AnnData(X=_OnFile(r["n_obs"], r["n_vars"], kept=gene_keep))
    # Carry the file's cell barcodes and gene names through. The disk path
    # filters cells, so row i of the embedding is not input row i, and
    # anything comparing this output to another implementation's would
    # otherwise have to assume the two orders match — the exact assumption
    # that hides a filtering bug. `cell_keep` is the mask that makes the
    # alignment explicit; names are read from the file's metadata, so this
    # costs a small string read and no matrix I/O.
    keep = np.asarray(r.get("cell_keep", []), dtype=bool)
    names = {"obs": _read_h5ad_names(path, keys=("obs",))["obs"], "var": var_names}
    if names["obs"] is not None and keep.size == names["obs"].size:
        adata.obs_names = list(names["obs"][keep])
    hv = np.asarray(r["highly_variable"], dtype=bool)
    if names["var"] is not None and hv.size == names["var"].size:
        adata.uns["hvg_names"] = list(names["var"][hv])
        adata.var["name"] = np.asarray(names["var"], dtype=object)
        adata.var_names = [str(g) for g in names["var"]]
    adata.obsm["X_pca"] = np.asarray(r["embedding"], dtype=np.float32)
    adata.obs["n_counts"] = np.asarray(r["n_counts"], dtype=np.float32)
    adata.obs["n_genes"] = np.asarray(r["n_genes"], dtype=np.int32)
    if "pct_counts_mt" in r:
        adata.obs["pct_counts_mt"] = np.asarray(r["pct_counts_mt"], dtype=np.float32)
    # Which row of the file each cell is, for anything that streams the
    # matrix again (marker genes) or lines results up with the file.
    adata.obs["file_row"] = np.flatnonzero(keep).astype(np.int64)
    adata.var["kept"] = gene_keep
    adata.var["n_cells"] = np.asarray(r["gene_n_cells"], dtype=np.int32)
    adata.var["total_counts"] = np.asarray(r["gene_total_counts"], dtype=np.float64)
    adata.var["highly_variable"] = np.asarray(r["highly_variable"], dtype=bool)
    adata.var["means"] = np.asarray(r["hvg_means"])
    adata.var["dispersions_norm"] = np.asarray(r["hvg_dispersions_norm"])
    adata.uns["pca"] = {
        "variance_ratio": r["variance_ratio"],
        "n_components": int(r["n_components"]),
        "disk_backed": True,
    }
    adata.uns["hvg"] = {"n_top_genes": int(adata.var["highly_variable"].sum()),
                        "flavor": "seurat"}
    if forced:
        included = np.zeros(int(r["n_vars"]), dtype=bool)
        included[[i for i, _ in forced]] = True
        adata.var["included"] = included
        adata.uns["hvg"]["n_top_genes"] = int(n_hvg)
        adata.uns["hvg"].update(include=[n for _, n in forced],
                                n_selected=int(adata.var["highly_variable"].sum()))
    # Where the matrix is, and how it was normalized, so steps that need the
    # matrix again (ps.tl.rank_genes_groups) stream it with the same
    # transform and the same gene filter.
    adata.uns["disk_backed"] = {
        "path": os.path.abspath(path),
        "target_sum": float(target_sum),
        "n_obs_file": int(r["n_obs_input"]),
        "n_vars_file": int(r["n_vars"]),
        "qc": {"min_genes": int(min_genes), "max_genes": float(max_genes),
               "min_counts": float(min_counts), "max_counts": float(max_counts),
               "max_pct_mt": float(max_pct_mt), "mito_prefix": mito_prefix,
               "min_cells": int(min_cells)},
    }

    print("[disk-backed] neighbors + leiden on the embedding...")
    pp.neighbors(adata, n_neighbors=n_neighbors, seed=seed)
    tl.leiden(adata, resolution=resolution, seed=seed)
    print(f"[disk-backed] done: {adata.uns['leiden']['n_communities']} clusters")
    return adata

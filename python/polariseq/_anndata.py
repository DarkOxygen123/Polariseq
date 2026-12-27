"""The data objects ``AnnData`` and ``LazyAnnData``, with subsetting, copies and export."""

from __future__ import annotations

import contextlib
import os
from typing import Any

import numpy as np

from polariseq import _trajectory
from polariseq._frame import as_column as _as_column
from polariseq._frame import concat_frames as _concat_frames
from polariseq._frame import labels_column as _labels_column
from polariseq._frame import read_frame as _read_frame
from polariseq._frame import take as _take
from polariseq._inputs import (
    _choose_mode,
    _default_name,
    _densest_nnz_per_row,
    _file_record,
    _merged_genes,
    _merged_name,
    _remap_rows,
    _warn_if_over_budget,
    plan,
)
from polariseq._matrix import _coerce_x, _in_memory, _is_disk, _is_sparse, _OnFile, _scipy_sparse
from polariseq._polariseq import (
    DiskMatrix,
    read_h5ad_csr,
    read_h5ad_many,
    read_h5ad_metadata,
    read_h5ad_rows,
    read_h5ad_x,
    scan_10x_h5,
    scan_h5ad,
    scan_h5ad_genes,
)
from polariseq._polariseq import read_10x_h5 as _read_10x_h5_raw
from polariseq._polariseq import read_10x_mtx as _read_10x_mtx_raw
from polariseq._project import current as _current_project
from polariseq._project import require as _require_project
from polariseq._session import budget
from polariseq.planning import estimate as _estimate


def _export_parts(adata: Any) -> tuple[Any, Any, Any, dict, dict, dict]:
    """What an export holds, with Scanpy's conventions: the matrix (as held:
    ``SparseMatrix``, ``DiskMatrix``, an array, or ``None``), ``obs`` and ``var``
    as data frames, and ``obsm``, ``obsp`` and ``uns`` with no memory-mapped
    arrays. Shared by :meth:`AnnData.to_anndata` and :meth:`AnnData.write_h5ad`."""
    import pandas as pd

    disk = bool((adata.uns.get("pca") or {}).get("disk_backed"))
    var_cols = {k: _as_column(v) for k, v in adata.var.items() if k != "name"}
    if disk:
        x = None
        names = adata.var.get("name")
        n = len(next(iter(var_cols.values()))) if var_cols else 0
        var_index = [str(g) for g in names] if names is not None else [str(i) for i in range(n)]
    else:
        x = adata.X
        var_index = [str(g) for g in adata.var_names]
    obs = pd.DataFrame({k: _as_column(v) for k, v in adata.obs.items()},
                       index=pd.Index([str(o) for o in adata.obs_names]))
    var = pd.DataFrame(var_cols, index=pd.Index(var_index))
    obsm = {k: np.asarray(v) for k, v in adata.obsm.items()}
    # Results a project keeps on disk are memory-mapped; the file formats cannot write those.
    obsp = {k: _in_memory(v) for k, v in adata.obsp.items()}
    uns = _in_memory(dict(adata.uns))
    batch_key = getattr(adata, "batch_key", None)
    if batch_key in obs:
        # As anndata.concat labels datasets: categorical, in file order.
        obs[batch_key] = pd.Categorical(obs[batch_key], categories=adata.labels)
    # Scanpy's conventions, so its tools (PAGA, plots by cluster) run on
    # the result as they would on Scanpy's own: clusterings as
    # categorical strings, and the neighbor graph's keys where Scanpy
    # looks for them.
    clusterings = {"louvain"}
    leiden = adata.uns.get("leiden")
    if isinstance(leiden, dict):
        clusterings.add((leiden.get("params") or {}).get("key_added", "leiden"))
    clusterings |= {k for k, v in adata.uns.items() if isinstance(v, dict) and "dendrogram" in v}
    for k in clusterings:
        # A column that is already categorical (an extension dtype) stays as it is.
        if k in obs and isinstance(obs[k].dtype, np.dtype) and np.issubdtype(obs[k].dtype, np.integer):
            v = obs[k].to_numpy()
            obs[k] = pd.Categorical(v.astype(str), categories=[str(c) for c in np.unique(v)])
    nb = adata.uns.get("neighbors")
    if isinstance(nb, dict) and "connectivities" in obsp:
        params = {k: v for k, v in nb.items()
                  if k not in ("connectivities", "distances", "params",
                               "connectivities_key", "distances_key")}
        scanpy_nb = {"connectivities_key": "connectivities",
                     "params": {"method": "umap", **params}}
        if "distances" in obsp:
            scanpy_nb["distances_key"] = "distances"
        uns["neighbors"] = scanpy_nb
    paga = adata.uns.get("paga")
    if isinstance(paga, dict) and "connectivities_tree" in paga:
        _trajectory.export_groups(obs, paga)
    return x, obs, var, obsm, obsp, uns


class AnnData:
    """An in-memory cells × features container.

    A lightweight, opinionated alternative to ``anndata.AnnData``. Holds the data
    matrix (dense or sparse), per-cell (``obs``) and per-gene (``var``) metadata,
    and pipeline outputs (``obsm`` for embeddings, ``obsp`` for graphs, cluster
    labels in ``obs``).

    Attributes:
        X: The ``(n_obs × n_vars)`` data matrix — a numpy array (dense) or a
            Rust-owned :class:`SparseMatrix` (sparse). Assigning a scipy sparse
            matrix converts it once; ``adata.X.to_scipy()`` converts back.
        obs: Per-cell metadata (dict of column-name → array).
        var: Per-gene metadata (dict of column-name → array).
        obsm: Per-cell multi-dimensional annotations (e.g. ``X_pca``).
        obsp: Pairwise per-cell annotations (e.g. neighbor ``distances``).
        uns: Unstructured annotations.
    """

    #: The files the counts were read from, and which of their rows and genes
    #: this object holds (``None``: all, in order). An analysis normalized in
    #: memory reads its raw counts back from them (``tl.compare_conditions``).
    _source: dict[str, Any] | None = None
    _rows: np.ndarray | None = None
    _cols: np.ndarray | None = None
    #: The steps that rewrote the values of an in-memory sparse matrix read
    #: from those files (normalize, log, renormalize, each with the genes it
    #: saw), so that a saved analysis rebuilds the matrix from the counts
    #: instead of storing it (``save``). ``None``: the values have another
    #: origin, and a save stores them.
    _xlog: list[dict[str, Any]] | None = None
    #: The analysis's name within its dataset (``from_counts``): its results go
    #: to ``runs/<dataset>/analyses/<analysis>/``. ``None``: the dataset's own.
    analysis: str | None = None
    #: The ``obs`` columns the analysis derived (clusters, scores, labels):
    #: ``from_counts`` leaves them out, keeping the cells' own annotations.
    _derived: set[str] | None = None

    def __init__(
        self,
        X: np.ndarray,
        obs: dict[str, np.ndarray] | None = None,
        var: dict[str, np.ndarray] | None = None,
        obs_names: list[str] | None = None,
        var_names: list[str] | None = None,
    ) -> None:
        self.X = X
        self.obs = obs or {}
        self.var = var or {}
        self.obs_names = obs_names or [f"cell_{i}" for i in range(self.n_obs)]
        self.var_names = var_names or [f"gene_{i}" for i in range(self.n_vars)]
        self.obsm: dict[str, np.ndarray] = {}
        self.obsp: dict[str, np.ndarray] = {}
        self.uns: dict[str, Any] = {}

    @property
    def X(self) -> Any:
        """The data matrix (numpy array or :class:`SparseMatrix`)."""
        return self._X

    @X.setter
    def X(self, value: Any) -> None:
        self._X = _coerce_x(value)
        self._xlog = None  # values of unknown origin; the steps' own subsets keep it (_set_x)

    @property
    def n_obs(self) -> int:
        """Number of observations (cells)."""
        return self.X.shape[0]

    @property
    def n_vars(self) -> int:
        """Number of variables (features/genes)."""
        return self.X.shape[1]

    @property
    def shape(self) -> tuple[int, int]:
        """Shape ``(n_obs, n_vars)``."""
        return (self.n_obs, self.n_vars)

    def __repr__(self) -> str:
        return (
            f"AnnData(n_obs={self.n_obs}, n_vars={self.n_vars}, "
            f"obs_keys={list(self.obs)}, obsm_keys={list(self.obsm)})"
        )

    def __getitem__(self, key: Any) -> AnnData:
        """A subset: ``adata[cells]`` or ``adata[cells, genes]``.

        Each axis takes a boolean mask (such as
        ``adata.obs["condition"] == "control"``), positions, names, or a
        slice. The result is a new object, independent of this one, holding
        the selected cells with their annotations, embeddings and graph
        (restricted to them). Out of core nothing is copied: the subset reads
        the same on-disk counts through its own filters, and cells and genes
        keep their stored order.
        """
        return _subset_by_key(self, key)

    def copy(self) -> AnnData:
        """An independent copy of the analysis.

        Out of core the copy is a new view of the same counts on disk; the counts themselves are not
        copied.

        Returns:
            The copy.

        Examples:
            ```python
            backup = adata.copy()
            ```

        See also:
            ``adata.from_counts``.
        """
        return _subset(self, None, None)

    def from_counts(self, name: str, *, genes: str = "all") -> AnnData:
        """A new analysis of the same cells, starting again from their raw counts.

        For trying other settings on the same data (another number of genes, normalization or
        resolution) and comparing the results with ``tl.compare_analyses``. Out of core nothing is
        copied: the new analysis reads the same counts on disk. In memory the cells' counts are read again
        from the files the data came from.

        The cells are this analysis's current cells, after quality control and any doublet removal. Their
        own annotations come along: the files' columns, quality metrics, doublet scores and any column you
        added. What this analysis derived from its matrix does not: clusters, scores, labels, embeddings
        and graphs.

        Each analysis keeps its results in its own folder of the project
        (``runs/<dataset>/analyses/<name>/``), so analyses of one dataset never replace each other's
        files.

        Args:
            name: The new analysis's name (letters, digits, ``. _ + -``).
            genes: ``"all"`` (default): every gene of the source files, to filter and select again;
                ``"current"``: this analysis's genes.

        Returns:
            The new analysis; this one is unchanged.

        Examples:
            ```python
            b = adata.from_counts("hvg3000")
            ps.pp.normalize_total(b, target_sum=1e4)
            ps.pp.log1p(b)
            ps.pp.highly_variable_genes(b, n_top_genes=3000, subset=True)
            ```

        See also:
            ``ps.tl.compare_analyses``, ``adata.save``.
        """
        return _from_counts(self, name, genes)

    def save(self, name: str, *, overwrite: bool = False) -> Any:
        """Save the analysis in the project folder, to continue it later with ``ps.load``.

        The counts are not copied: the saved analysis points to the files they came from, and links the
        results the project folder already holds (embeddings, graphs, scores). Loading rebuilds the matrix
        exactly as the steps left it. If a source file is moved, loading stops and says where it was
        expected. The analysis is saved in ``<project>/states/<name>/``.

        To open the analysis in other tools, export it with ``write_h5ad`` or ``to_anndata``.

        Args:
            name: The saved analysis's name (letters, digits, ``. _ + -``).
            overwrite: Replace a saved analysis of that name.

        Returns:
            The folder written.

        Examples:
            ```python
            adata.save("clustered")
            adata = ps.load("my_analysis", "clustered")    # later, in a new session
            ```

        See also:
            ``ps.load``, ``adata.write_h5ad``.
        """
        from polariseq._state import save

        return save(self, name, overwrite=overwrite)

    def to_anndata(self) -> Any:
        """Convert to an ``anndata.AnnData``, for Scanpy and the tools built on it.

        ``X`` becomes a SciPy sparse matrix (or stays a NumPy array), and ``obs``, ``var``, ``obsm``,
        ``obsp`` and ``uns`` are carried over. The result of ``process_diskbacked`` never held the
        matrix in memory, so it converts without ``X``, with its per-gene statistics in ``var`` and every
        per-cell result. Needs the ``anndata`` package.

        Returns:
            An ``anndata.AnnData``.

        Examples:
            ```python
            import scanpy as sc

            ad = adata.to_anndata()
            sc.pl.umap(ad, color="leiden")
            ```

        See also:
            ``adata.write_h5ad``.
        """
        import anndata as ad

        x, obs, var, obsm, obsp, uns = _export_parts(self)
        if _is_disk(x):
            x = None  # an out-of-core matrix stays on disk (write_h5ad streams it into a file)
        elif _is_sparse(x):
            x = x.to_scipy()
        out = ad.AnnData(X=x, obs=obs, var=var)
        for k, v in obsm.items():
            out.obsm[k] = v
        for k, v in obsp.items():
            out.obsp[k] = v
        out.uns.update(uns)
        return out

    def write_h5ad(self, path: str | os.PathLike, *, counts: bool = False) -> Any:
        """Write the analysis as an ``.h5ad`` file for other tools (Scanpy, cellxgene, R).

        ``X`` holds the matrix as the analysis left it: the normalized (and log-transformed) values of the
        current cells and genes. Out of core it is written a few blocks at a time, so an atlas is written
        within the memory budget. Annotations, embeddings, graphs and results follow, with Scanpy's
        conventions.

        ``uns['polariseq']`` records where the raw counts came from (the source files and which of their
        cells and genes the file holds) and the steps that made ``X``; other tools ignore it. With
        ``counts=True`` the raw counts are written too, as ``layers['counts']``, for someone without the
        source files; the file grows accordingly.

        Needs no ``anndata`` package. The file is written under a temporary name and renamed when
        complete, so an interrupted write never leaves a broken file at ``path``.

        Args:
            path: The ``.h5ad`` file to write (replaced if it exists).
            counts: Also write the raw counts, as ``layers['counts']``.

        Returns:
            The path written.

        Examples:
            ```python
            adata.write_h5ad("analysis.h5ad", counts=True)
            ```

        See also:
            ``adata.to_anndata``, ``adata.save``.
        """
        from polariseq._h5ad import write_h5ad

        return write_h5ad(self, path, counts=counts)


class LazyAnnData:
    """Lazy-loading data container. Returns instantly with metadata;
    the data matrix materializes only when a compute operation needs it.

    Usage is identical to :class:`AnnData` — all ``ps.pp.*`` and ``ps.tl.*``
    functions work transparently. The difference: ``read_h5ad`` returns in
    milliseconds instead of minutes for large files.

    Attributes:
        source_path: Path to the backing file.
        source_format: 'h5ad', '10x_h5', or '10x_mtx'.
        n_obs: Number of cells (available immediately).
        n_vars: Number of genes (available immediately).
        est_memory_gb: Estimated RAM needed when materialized.
        X: The data matrix (triggers materialization on first access).
    """

    def __init__(self, source_path: str, source_format: str, *, mode: str = "auto",
                 name: str | None = None, obs_columns: list[str] | None = None) -> None:
        import time
        t0 = time.perf_counter()

        self.source_path = source_path
        self.source_format = source_format
        self._init_state()

        # Scan metadata (fast — reads only HDF5 attributes and small arrays).
        if source_format == "h5ad":
            meta = scan_h5ad(source_path)
            self._n_obs = meta["n_obs"]
            self._n_vars = meta["n_vars"]
            self._nnz = meta["n_elements"]
            self._encoding = meta["encoding"]
            self._est_memory_gb = meta["est_memory_gb"]
            self.obs_names = meta.get("obs_names") or [f"cell_{i}" for i in range(self._n_obs)]
            self.var_names = meta.get("var_names") or [f"gene_{i}" for i in range(self._n_vars)]
            # The file's annotations, compact, in every mode: out of core the
            # matrix is never loaded, so they cannot wait for it.
            self.obs.update(_read_frame(source_path, "obs", obs_columns))
            self.var.update(_read_frame(source_path, "var"))
            self._source = {"paths": [source_path], "maps": None,
                            "n_rows": self._n_obs, "n_cols": self._n_vars}
        elif source_format == "10x_h5":
            meta = scan_10x_h5(source_path)
            self._n_obs = meta["n_cells"]
            self._n_vars = meta["n_genes"]
            self._nnz = meta["nnz"]
            self._encoding = "csr"
            self._est_memory_gb = meta["est_memory_gb"]
            self.obs_names = meta["barcodes"]
            self.var_names = meta["gene_names"]
            self.var.update(_gene_ids(meta["gene_ids"]))
        elif source_format == "10x_mtx":
            # .mtx has no fast metadata scan — read the header line only.
            self._scan_mtx_header(source_path)
        else:
            raise ValueError(f"unknown format: {source_format}")

        # Where the analysis runs is decided now, from the file's shape and
        # the budget, before any data are read; every step follows it.
        self.name = name or _default_name(source_path)
        self.mode = _choose_mode(mode, self._n_obs, self._n_vars, self._nnz, source_format,
                                 source_path)
        self._scan_time = time.perf_counter() - t0

    def _init_state(self) -> None:
        """The empty containers of an object whose matrix is not yet read."""
        self._X: Any = None
        self._materialized = False
        self._closed = False
        self._temp_files: list[str] = []  # track files we create for cleanup
        self._mmap_handles: list[Any] = []  # track mmap handles
        self.obs: dict[str, Any] = {}
        self.var: dict[str, Any] = {}
        self.obsm: dict[str, np.ndarray] = {}
        self.obsp: dict[str, Any] = {}
        self.uns: dict[str, Any] = {}
        self._source: dict[str, Any] | None = None
        self._rows: np.ndarray | None = None
        self._cols: np.ndarray | None = None
        self._xlog: list[dict[str, Any]] | None = []  # the counts as read (see AnnData._xlog)
        self.analysis: str | None = None  # see AnnData.analysis
        self._derived: set[str] | None = None

    def _scan_mtx_header(self, dir_path: str) -> None:
        """Read just the matrix.mtx header line for dimensions."""
        from pathlib import Path
        p = Path(dir_path) / "matrix.mtx"
        if not p.exists():
            p = Path(dir_path) / "matrix.mtx.gz"
        if not p.exists():
            raise FileNotFoundError(f"no matrix.mtx in {dir_path}")

        import gzip
        opener = gzip.open if str(p).endswith(".gz") else open
        with opener(p, "rt") as f:
            for line in f:
                if not line.startswith("%"):
                    parts = line.split()
                    self._n_vars = int(parts[0])  # genes
                    self._n_obs = int(parts[1])  # cells
                    self._nnz = int(parts[2])
                    break

        self._encoding = "mtx"
        self._est_memory_gb = self._nnz * 8 / 1e9
        self.obs_names = [f"cell_{i}" for i in range(self._n_obs)]
        # Try reading gene names from features.tsv/genes.tsv
        for fname in ["features.tsv", "genes.tsv", "features.tsv.gz", "genes.tsv.gz"]:
            fp = Path(dir_path) / fname
            if fp.exists():
                opener = gzip.open if str(fp).endswith(".gz") else open
                with opener(fp, "rt") as f:
                    rows = [[v.strip() for v in line.split("\t")] for line in f]
                self.var_names = [r[1] if len(r) > 1 else r[0] for r in rows]
                self.var.update(_gene_ids([r[0] for r in rows]))
                break
        else:
            self.var_names = [f"gene_{i}" for i in range(self._n_vars)]

    @property
    def n_obs(self) -> int:
        return self._n_obs

    @property
    def n_vars(self) -> int:
        return self._n_vars

    @property
    def shape(self) -> tuple[int, int]:
        return (self._n_obs, self._n_vars)

    @property
    def est_memory_gb(self) -> float:
        return self._est_memory_gb

    @property
    def is_materialized(self) -> bool:
        return self._materialized

    def head(self, n: int = 10) -> dict:
        """The raw values of the first ``n`` cells, read without opening the whole matrix.

        For an ``.h5ad`` file only those cells are read. 10x files cannot be read in part, so they are
        read whole first; such files are usually small.

        Args:
            n: Number of cells, from the first.

        Returns:
            A dict with ``data``, ``indices``, ``indptr``, ``n_cells`` and ``n_genes``: the cells' raw
            values as compressed sparse rows.

        Examples:
            ```python
            first = adata.head(50)
            ```

        See also:
            ``adata.sample``.
        """
        if self.source_format == "h5ad":
            return self._read_rows(0, min(n, self._n_obs))
        self._materialize()
        X = self._X[: min(n, self._n_obs)]
        if _is_sparse(X):
            return {
                "data": X.data,
                "indices": X.indices,
                "indptr": X.indptr,
                "n_cells": X.shape[0],
                "n_genes": X.shape[1],
            }
        return {
            "data": np.asarray(X),
            "indices": None,
            "indptr": None,
            "n_cells": X.shape[0],
            "n_genes": X.shape[1],
        }

    def sample(self, n: int = 100, seed: int = 42):
        """The raw values of ``n`` cells drawn at random, read without opening the whole matrix.

        Args:
            n: Number of cells.
            seed: Random seed.

        Returns:
            A SciPy sparse (CSR) matrix of the cells' raw values.

        Examples:
            ```python
            cells = adata.sample(1000)
            ```

        See also:
            ``adata.head``.
        """
        sp = _scipy_sparse("sample()")
        if self.source_format != "h5ad":
            # No random access for 10x formats — materialize and slice.
            self._materialize()
            rng_ = np.random.default_rng(seed)
            idx = rng_.choice(self._n_obs, size=min(n, self._n_obs), replace=False)
            X = self._X[np.sort(idx)]
            return X if _is_sparse(X) else sp.csr_matrix(np.asarray(X))
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(self._n_obs, size=min(n, self._n_obs), replace=False))
        parts = []
        start = indices[0]
        prev = indices[0]
        for idx in list(indices[1:]) + [indices[-1] + 1]:
            if idx > prev + 1 or idx == indices[-1] + 1:
                if start <= prev:
                    result = self._read_rows(start, prev + 1)
                    parts.append(sp.csr_matrix(
                        (
                            np.asarray(result["data"], dtype=np.float32),
                            np.asarray(result["indices"], dtype=np.int32),
                            np.asarray(result["indptr"], dtype=np.int32),
                        ),
                        shape=(result["n_cells"], self._n_vars),
                    ))
                start = idx
            prev = idx
        return sp.vstack(parts).tocsr() if len(parts) > 1 else parts[0]

    def _read_rows(self, r0: int, r1: int) -> dict:
        """Rows ``[r0, r1)`` of the counts, as :func:`read_h5ad_rows` returns them."""
        return read_h5ad_rows(self.source_path, r0, r1)

    def _source_record(self) -> dict:
        """What identifies the counts: an on-disk copy recorded with the same
        record is current."""
        return {**_file_record(self.source_path), "n_obs": self._n_obs,
                "n_vars": self._n_vars, "nnz": self._nnz}

    def _copy_counts(self, prefix: str, block_rows: int) -> DiskMatrix:
        """Copy the counts into a block store at ``prefix``."""
        return DiskMatrix.from_h5ad(self.source_path, prefix, block_rows)

    def _materialize(self) -> None:
        """Load the full data matrix. This is the expensive operation."""
        if self._materialized:
            return

        if self.mode == "out-of-core":
            self._X = _open_out_of_core(self)
            self._materialized = True
            return

        import time
        t0 = time.perf_counter()
        print(
            f"[polariseq] Materializing {self.source_path.split('/')[-1]} "
            f"({self._n_obs:,} × {self._n_vars:,}, ~{self._est_memory_gb:.1f} GB)..."
        )

        # The one place a lazily-read matrix becomes resident, so the one
        # place the in-memory mode can say it will not fit the budget.
        _warn_if_over_budget(self._n_obs, self._n_vars, self._nnz, self.source_path)

        # Load eagerly to avoid recursive materialization.
        # Names were already read at scan time and may have been edited by
        # the user since; obs/var columns set in memory take precedence over
        # the file's, so materializing never clobbers earlier work.
        if self.source_format == "h5ad":
            # The annotations were read with the metadata; only X is new.
            self._X = _read_h5ad_matrix(self.source_path)
        elif self.source_format == "10x_h5":
            full = _tenx_dict_to_anndata(_read_10x_h5_raw(self.source_path))
            self._X = full.X
        elif self.source_format == "10x_mtx":
            full = _tenx_dict_to_anndata(_read_10x_mtx_raw(self.source_path))
            self._X = full.X
            if full.obs_names and len(full.obs_names) == self._n_obs:
                self.obs_names = full.obs_names

        self._materialized = True
        self._materialize_time = time.perf_counter() - t0
        print(f"[polariseq] Ready in {self._materialize_time:.1f}s")

    @property
    def X(self) -> Any:
        self._materialize()
        return self._X

    @X.setter
    def X(self, value: Any) -> None:
        self._X = _coerce_x(value)
        self._materialized = True
        self._xlog = None

    @property
    def out_dir(self) -> Any:
        """This dataset's folder in the current project (``None`` without one):
        its on-disk copy of the counts and its intermediates."""
        proj = _current_project()
        return proj.run_dir(self.name) if proj is not None else None

    def to_anndata(self) -> Any:
        """Convert to an ``anndata.AnnData`` (see :meth:`AnnData.to_anndata`)."""
        return AnnData.to_anndata(self)

    def write_h5ad(self, path: str | os.PathLike, *, counts: bool = False) -> Any:
        """Write the analysis as an ``.h5ad`` file (see :meth:`AnnData.write_h5ad`)."""
        from polariseq._h5ad import write_h5ad

        self._materialize()
        return write_h5ad(self, path, counts=counts)

    def __repr__(self) -> str:
        status = "materialized" if self._materialized else f"lazy (~{self._est_memory_gb:.1f} GB on materialize)"
        return (
            f"LazyAnnData(n_obs={self._n_obs:,}, n_vars={self._n_vars:,}, "
            f"format={self.source_format}, mode={self.mode}, {status})"
        )

    def __getitem__(self, key: Any) -> AnnData:
        """A subset, as :meth:`AnnData.__getitem__`: the matrix is read (in
        memory) or opened (out of core) first."""
        return _subset_by_key(self, key)

    def copy(self) -> AnnData:
        """An independent copy, as :meth:`AnnData.copy`."""
        return _subset(self, None, None)

    def from_counts(self, name: str, *, genes: str = "all") -> Any:
        """A new analysis of the same cells from their raw counts (see :meth:`AnnData.from_counts`)."""
        self._materialize()
        return _from_counts(self, name, genes)

    def save(self, name: str, *, overwrite: bool = False) -> Any:
        """Save the analysis in the project folder (see :meth:`AnnData.save`)."""
        from polariseq._state import save

        self._materialize()
        return save(self, name, overwrite=overwrite)

    def close(self) -> None:
        """Free the memory and temporary files the matrix holds.

        Afterwards the analysis keeps only the file's description; the matrix is read again when a step
        next needs it.

        Examples:
            ```python
            adata.close()
            ```

        See also:
            ``adata.head``.
        """
        import gc

        # Free the matrix.
        self._X = None
        self._materialized = False

        # Close any mmap handles.
        for handle in self._mmap_handles:
            with contextlib.suppress(Exception):
                handle.close()
        self._mmap_handles.clear()

        # Delete temporary files we created.
        import os
        for path in self._temp_files:
            try:
                if os.path.exists(path):
                    os.remove(path)
            except OSError:
                pass
        self._temp_files.clear()

        # Clear cached embeddings and graphs (they may be large).
        self.obsm.clear()
        self.obsp.clear()

        gc.collect()
        self._closed = True

    def __enter__(self) -> LazyAnnData:
        """Context manager entry."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Context manager exit — automatically clean up."""
        self.close()

    def __del__(self) -> None:
        """Destructor — best-effort cleanup (may not run in all cases)."""
        try:
            if not self._closed:
                self.close()
        except Exception:
            pass  # avoid errors during garbage collection

    def validate(self) -> dict[str, Any]:
        """Check the file without reading its matrix.

        Returns:
            A dict: the file's ``path``, ``format``, whether it ``exists``, its ``size_mb``, the shape
            (``n_obs``, ``n_vars``), the stored values (``nnz``, ``sparsity``, ``encoding``), the
            estimated memory (``est_ram_gb``) and how long the check took (``scan_time_s``).

        Examples:
            ```python
            print(adata.validate())
            ```

        See also:
            ``adata.head``, ``ps.plan``.
        """
        import os
        from pathlib import Path

        report: dict[str, Any] = {"path": self.source_path, "format": self.source_format}
        report["exists"] = Path(self.source_path).exists() if self.source_format != "10x_mtx" else Path(self.source_path).exists()
        report["size_mb"] = 0

        if self.source_format == "10x_mtx":
            p = Path(self.source_path)
            total = sum(
                f.stat().st_size for f in p.glob("**/*") if f.is_file()
            )
            report["size_mb"] = total / 1e6
            report["has_matrix"] = (p / "matrix.mtx").exists() or (p / "matrix.mtx.gz").exists()
            report["has_barcodes"] = any((p / f).exists() for f in ["barcodes.tsv", "barcodes.tsv.gz"])
            report["has_features"] = any((p / f).exists() for f in ["features.tsv", "genes.tsv", "features.tsv.gz", "genes.tsv.gz"])
        else:
            if report["exists"]:
                report["size_mb"] = os.path.getsize(self.source_path) / 1e6

        report["n_obs"] = self._n_obs
        report["n_vars"] = self._n_vars
        report["nnz"] = self._nnz
        report["sparsity"] = 1 - self._nnz / max(1, self._n_obs * self._n_vars)
        report["encoding"] = self._encoding
        report["est_ram_gb"] = self._est_memory_gb
        report["scan_time_s"] = self._scan_time
        return report


class MergedLazyAnnData(LazyAnnData):
    """Several ``.h5ad`` files analyzed as one dataset: what :func:`read_h5ad`
    returns for a list of paths.

    The files' cells follow one another over one set of genes, matched by
    name, and each cell's dataset is recorded in ``obs[batch_key]``. The
    matrix is the one ``anndata.concat`` builds, genes in its order and each
    row's entries sorted by gene, but the files are never merged by hand: in memory they are read into one matrix,
    each row remapped as it arrives; out of core they are copied once, the
    same way, into one block store in the project folder. Every step then
    runs as it does on a single file.

    Attributes:
        sources: The files, in order.
        labels: Each file's dataset label, as recorded in ``obs[batch_key]``.
        batch_key: The ``obs`` column holding the labels.
        genes: The genes kept, ``"intersection"`` or ``"union"``.
    """

    def __init__(self, sources: list[tuple[str, str]], *, batch_key: str = "dataset",
                 genes: str = "intersection", mode: str = "auto",
                 name: str | None = None, obs_columns: list[str] | None = None) -> None:
        import time

        t0 = time.perf_counter()
        self._init_state()
        self.labels = [label for label, _ in sources]
        self.sources = [path for _, path in sources]
        self.source_path = None  # several files: see `sources`
        self.source_format = "h5ad"
        self.batch_key, self.genes = batch_key, genes
        metas = [scan_h5ad(p) for p in self.sources]
        for m, path in zip(metas, self.sources, strict=True):
            if m["encoding"] != "csr":
                raise NotImplementedError(
                    f"{path}: X is stored as {m['encoding']}; several files are read as one "
                    "from CSR matrices (anndata's default for sparse data)")
        self.var_names, self._maps = _merged_genes(
            [m.get("var_names") or [] for m in metas], genes, self.sources)
        self._counts = [int(m["n_obs"]) for m in metas]
        self._n_obs, self._n_vars = sum(self._counts), len(self.var_names)
        # The files' entries summed: exact for a union, and an upper bound for
        # an intersection until the matrix is read.
        self._nnz = sum(int(m["n_elements"]) for m in metas)
        self._encoding = "csr"
        self._est_memory_gb = self._nnz * 8 / 1e9
        self.obs_names = []
        for m in metas:
            self.obs_names.extend(m.get("obs_names") or [f"cell_{i}" for i in range(m["n_obs"])])
        # Each file's annotations, joined as anndata.concat joins them, then
        # each cell's dataset label.
        frames = [_read_frame(p, "obs", obs_columns, missing_ok=obs_columns is not None)
                  for p in self.sources]
        if obs_columns is not None:
            absent = [c for c in obs_columns if not any(c in f for f in frames)]
            if absent:
                raise KeyError(f"no file has the obs column(s) {absent}")
        self.obs.update(_concat_frames(frames, self._counts))
        if batch_key in self.obs:
            import warnings

            warnings.warn(f"obs['{batch_key}'] from the files is replaced by each cell's dataset "
                          "label; pass another batch_key to keep it", stacklevel=3)
        self.obs[batch_key] = _labels_column(self.labels, self._counts)
        self._source = {"paths": list(self.sources), "maps": self._maps,
                        "n_rows": self._n_obs, "n_cols": self._n_vars}
        self.name = name or _merged_name(self.labels)
        self.mode = _choose_mode(mode, self._n_obs, self._n_vars, self._nnz, "h5ad",
                                 self.sources[0])
        self._scan_time = time.perf_counter() - t0

    def _read_rows(self, r0: int, r1: int) -> dict:
        starts = np.cumsum([0, *self._counts])
        data, indices, indptr = [], [], [np.zeros(1, dtype=np.int64)]
        for k, path in enumerate(self.sources):
            a, b = max(r0, int(starts[k])), min(r1, int(starts[k + 1]))
            if a < b:
                rows = read_h5ad_rows(path, a - int(starts[k]), b - int(starts[k]))
                d, ix, ip = _remap_rows(rows, self._maps[k])
                data.append(d)
                indices.append(ix)
                indptr.append(ip[1:] + indptr[-1][-1])
        return {
            "data": np.concatenate(data) if data else np.zeros(0, np.float32),
            "indices": np.concatenate(indices) if indices else np.zeros(0, np.uint32),
            "indptr": np.concatenate(indptr),
            "n_cells": max(0, r1 - r0),
            "n_genes": self._n_vars,
        }

    def _source_record(self) -> dict:
        return {"sources": [_file_record(p) for p in self.sources], "genes": self.genes,
                "n_obs": self._n_obs, "n_vars": self._n_vars}

    def _copy_counts(self, prefix: str, block_rows: int) -> DiskMatrix:
        return DiskMatrix.from_h5ad_many(self.sources, self._maps, self._n_vars, prefix,
                                         block_rows)

    def _materialize(self) -> None:
        """Read the files as one matrix: in memory, or out of core as one
        block store in the project folder."""
        if self._materialized:
            return
        if self.mode == "out-of-core":
            self._X = _open_out_of_core(self)
            self._materialized = True
            return
        import time

        t0 = time.perf_counter()
        print(f"[polariseq] Materializing {len(self.sources)} datasets as one "
              f"({self._n_obs:,} × {self._n_vars:,}, ~{self._est_memory_gb:.1f} GB)...")
        _warn_if_over_budget(self._n_obs, self._n_vars, self._nnz, self.name)
        self._X = read_h5ad_many(self.sources, self._maps, self._n_vars, nnz_hint=self._nnz)
        self._nnz = int(self._X.nnz)
        self._materialized = True
        self._materialize_time = time.perf_counter() - t0
        print(f"[polariseq] Ready in {self._materialize_time:.1f}s")

    def validate(self) -> dict[str, Any]:
        """Check the files without reading their matrices."""
        return {
            "paths": list(self.sources),
            "labels": list(self.labels),
            "format": "h5ad",
            "exists": all(os.path.exists(p) for p in self.sources),
            "size_mb": sum(os.path.getsize(p) for p in self.sources if os.path.exists(p)) / 1e6,
            "n_obs": self._n_obs,
            "n_vars": self._n_vars,
            "nnz": self._nnz,
            "genes": self.genes,
            "est_ram_gb": self._est_memory_gb,
            "scan_time_s": self._scan_time,
        }

    def __repr__(self) -> str:
        status = ("materialized" if self._materialized
                  else f"lazy (~{self._est_memory_gb:.1f} GB on materialize)")
        return (f"LazyAnnData(n_obs={self._n_obs:,}, n_vars={self._n_vars:,}, "
                f"{len(self.sources)} datasets in obs['{self.batch_key}'], genes={self.genes}, "
                f"mode={self.mode}, {status})")


def _tenx_dict_to_anndata(result: dict) -> AnnData:
    """Convert a 10x reader result dict to an AnnData container."""
    return AnnData(
        X=result["matrix"],
        obs_names=result.get("barcodes") or [f"cell_{i}" for i in range(result["n_cells"])],
        var_names=result.get("gene_names") or [f"gene_{i}" for i in range(result["n_genes"])],
        var=_gene_ids(result["gene_ids"]),
    )


def _gene_ids(ids: list[str]) -> dict[str, np.ndarray]:
    """The ``var`` column of a 10x file's gene ids; none when the file has no ids."""
    return {"gene_ids": np.asarray(ids, dtype=object)} if ids else {}


def _read_h5ad_matrix(path: str, sparse: bool = True) -> Any:
    """The X of a `.h5ad`, in memory: CSR when sparse, else dense."""
    if sparse:
        try:
            return read_h5ad_csr(path)
        except RuntimeError:
            pass  # X is dense, not sparse
    return read_h5ad_x(path)[0]


def _read_h5ad_eager(path: str, sparse: bool = True,
                     obs_columns: list[str] | None = None) -> AnnData:
    """Load a `.h5ad` fully into memory, with no budget check (callers do it)."""
    meta = read_h5ad_metadata(path)
    x_data = _read_h5ad_matrix(path, sparse)
    out = AnnData(
        X=x_data,
        obs=_read_frame(path, "obs", obs_columns),
        var=_read_frame(path, "var"),
        obs_names=meta.get("obs_names", None),
        var_names=meta.get("var_names", None),
    )
    n, g = out.shape
    out._source = {"paths": [path], "maps": None, "n_rows": n, "n_cols": g}
    out._xlog = []
    return out


def _positions(key: Any, n: int, names: Any, what: str) -> np.ndarray | None:
    """The positions ``key`` selects along an axis of ``n`` ``what``
    (``None``: all of them): a mask, positions, names or a slice."""
    import pandas as pd

    if isinstance(key, slice):
        return None if key == slice(None) else np.arange(n)[key]
    if isinstance(key, (str, bytes)) or np.isscalar(key):
        key = [key]
    if isinstance(key, (pd.Series, pd.Index)):
        key = key.to_numpy()
    arr = np.asarray(key)
    if arr.dtype == bool:
        if arr.shape != (n,):
            raise IndexError(f"a mask over {what} needs {n:,} entries, not {arr.size:,}")
        return np.flatnonzero(arr)
    if arr.dtype.kind in "iu":
        pos = arr.astype(np.int64).ravel()
        pos = np.where(pos < 0, pos + n, pos)
        if pos.size and (pos.min() < 0 or pos.max() >= n):
            raise IndexError(f"a position is out of range for {n:,} {what}")
        return pos
    lookup = {str(v): i for i, v in enumerate(names)}
    try:
        return np.fromiter((lookup[str(k)] for k in arr.ravel()), dtype=np.int64,
                           count=arr.size)
    except KeyError as e:
        from polariseq import _checks

        raise _checks.InputError(f"no {what} named {e.args[0]!r}.{_checks.suggest(e.args[0], lookup)}") from None


def _source_gene_names(adata: Any) -> list[str] | None:
    """Every gene of the files the data were read from (``None``: unknown), so
    a missing gene can be told apart from one an earlier step removed."""
    src = getattr(adata, "_source", None)
    if not src:
        return None
    try:
        names: list[str] = []
        for p in src["paths"]:
            names.extend(str(g) for g in scan_h5ad_genes(os.fspath(p))["var_names"])
        return names
    except Exception:  # noqa: BLE001  (moved or unreadable: no distinction made)
        return None


def _subset_genes(adata: Any, mask: np.ndarray) -> None:
    """Keep only the genes in ``mask`` (X, var and var_names together)."""
    if _is_disk(adata.X):
        adata.X.retain_cols_mask(np.ascontiguousarray(mask, dtype=np.bool_))
    else:
        _set_x(adata, adata.X[:, mask])
    adata.var = {k: np.asarray(v)[mask] for k, v in adata.var.items()}
    adata._cols = _keep_positions(getattr(adata, "_cols", None), np.flatnonzero(mask))
    if adata.var_names:
        adata.var_names = [n for n, m in zip(adata.var_names, mask, strict=True) if m]
    if hasattr(adata, "_n_vars"):
        adata._n_vars = int(mask.sum())


def _all_gene_names(adata: Any) -> list[str]:
    """Every gene of the source files, in the order the data were read in."""
    src = adata._source
    paths = [os.fspath(p) for p in src["paths"]]
    if src.get("maps") is None:
        return [str(g) for g in scan_h5ad_genes(paths[0])["var_names"]]
    names = [list(scan_h5ad_genes(p)["var_names"]) for p in paths]
    modes = [getattr(adata, "genes", None)] if getattr(adata, "genes", None) else ["intersection", "union"]
    for mode in modes:
        merged, _ = _merged_genes(names, mode, paths)
        if len(merged) == int(src["n_cols"]):
            return merged
    raise ValueError("the source files' genes no longer give the matrix's genes: did a file change?")


def _from_counts(adata: Any, name: str, genes: str) -> Any:
    """See :meth:`AnnData.from_counts`."""
    import copy as _copy
    import re

    from polariseq import _checks

    if not re.fullmatch(r"[\w.+-]+", str(name)) or str(name).startswith("."):
        raise ValueError(f"from_counts: an analysis is named with letters, digits and . _ + - only, "
                         f"not {name!r}")
    if genes not in ("all", "current"):
        raise ValueError(f"from_counts: genes must be 'all' or 'current', not {genes!r}")
    if name == getattr(adata, "analysis", None):
        raise ValueError(f"from_counts: {name!r} is this analysis's own name; give the new one "
                         "another, so their results stay apart")
    X = adata._X if isinstance(adata, LazyAnnData) else adata.X
    src = getattr(adata, "_source", None)
    rows = getattr(adata, "_rows", None)
    cols = getattr(adata, "_cols", None) if genes == "current" else None
    if _is_disk(X):
        n_file, g_file = X.file_shape
        col_keep = (np.asarray(X.col_mask(), dtype=bool) if genes == "current"
                    else np.ones(g_file, dtype=bool))
        new_x = X.subset(None, None)
        new_x.restore_view(np.ascontiguousarray(X.row_mask(), dtype=bool),
                           np.ascontiguousarray(col_keep), None, False)
    elif src is not None and all(str(p).endswith(".h5ad") for p in src["paths"]):
        from polariseq._state import _read_source, _replay

        paths = [os.fspath(p) for p in src["paths"]]
        for p in paths:
            _checks.input_file(p, what="from_counts")
        new_x = _read_source(src, paths)
        if new_x is None:
            raise ValueError(f"from_counts: {paths[0]} holds a dense matrix; read it with "
                             "ps.read_h5ad to analyze it again")
        new_x = _replay(new_x, rows, cols, [])
    elif getattr(adata, "_xlog", None) == [] and (genes == "current" or cols is None):
        new_x = X.copy() if hasattr(X, "copy") else np.array(X)  # still the counts as read
    else:
        raise ValueError("from_counts needs the raw counts: this object's matrix was changed and "
                         "it has no source .h5ad to read them from again (made from an array, or "
                         "read from 10x files). Read the data with ps.read_h5ad, or call "
                         "from_counts before normalizing")
    if genes == "all":
        var_names = _all_gene_names(adata) if src is not None else list(map(str, adata.var_names))
    else:
        var_names = list(map(str, adata.var_names))
    # the files' own gene columns; what the analysis computed per gene stays behind
    file_var = {}
    if src is not None and src.get("maps") is None:
        with contextlib.suppress(Exception):
            file_var = _read_frame(os.fspath(src["paths"][0]), "var")
    if genes == "all":
        var = dict(file_var)
    else:
        var = {k: _take(v, slice(None)) for k, v in adata.var.items() if k in file_var}
    derived = getattr(adata, "_derived", None) or set()

    def own(v: Any) -> Any:
        return v.copy() if hasattr(v, "copy") else _take(v, slice(None))

    new = _copy.copy(adata)
    if isinstance(new, LazyAnnData):
        new._temp_files, new._mmap_handles, new._closed = [], [], False
        new._X, new._materialized = new_x, True
        new._n_vars = len(var_names)
    else:
        new._X = new_x
    new.obs = {k: own(v) for k, v in adata.obs.items() if k not in derived}
    new.var = var
    new.obs_names, new.var_names = list(adata.obs_names), var_names
    new.obsm, new.obsp = {}, {}
    new.uns = {k: v for k, v in adata.uns.items() if k == "scrublet"}  # scored from the counts
    new._rows = None if rows is None else np.array(rows)
    new._cols = None if cols is None else np.array(cols)
    new._xlog = [] if not _is_disk(new_x) else None
    new._derived = set()
    new.analysis = str(name)
    return new


def _derived(adata: Any, key: str) -> None:
    """Record that ``obs[key]`` was derived by the analysis (see ``AnnData._derived``)."""
    if getattr(adata, "_derived", None) is None:
        adata._derived = set()
    adata._derived.add(key)


def _set_x(adata: Any, value: Any) -> None:
    """Give ``adata`` a subset of its own matrix: the values are unchanged, so
    the record of the steps that made them stays (see ``AnnData._xlog``)."""
    log = getattr(adata, "_xlog", None)
    adata.X = value
    adata._xlog = log


def _log_x(adata: Any, op: dict[str, Any]) -> None:
    """Record a step that rewrote the values of an in-memory sparse matrix,
    with the source genes it saw (``None``: all)."""
    log = getattr(adata, "_xlog", None)
    if log is not None:
        cols = getattr(adata, "_cols", None)
        log.append({**op, "cols": None if cols is None else np.asarray(cols, dtype=np.int64)})


def _keep_positions(held: np.ndarray | None, pos: np.ndarray | None) -> np.ndarray | None:
    """Which source rows (or genes) remain after keeping the positions
    ``pos`` of those ``held`` (``None``: all, in order)."""
    if pos is None:
        return held
    pos = np.asarray(pos, dtype=np.int64)
    return pos if held is None else np.asarray(held)[pos]


def _subset_by_key(adata: Any, key: Any) -> AnnData:
    if isinstance(key, tuple):
        if len(key) != 2:
            raise IndexError("index with adata[cells] or adata[cells, genes]")
        rows, cols = key
    else:
        rows, cols = key, slice(None)
    return _subset(adata, _positions(rows, adata.n_obs, adata.obs_names, "cells"),
                   _positions(cols, adata.n_vars, adata.var_names, "genes"))


def _subset(adata: Any, rows: np.ndarray | None, cols: np.ndarray | None) -> AnnData:
    """A new, independent object with the cells at ``rows`` and the genes at
    ``cols`` (``None``: all)."""
    import copy as _copy

    X = adata.X
    n, g = X.shape
    if _is_disk(X):
        def mask(pos: np.ndarray | None, size: int) -> np.ndarray | None:
            if pos is None:
                return None
            if pos.size > 1 and np.any(np.diff(pos) <= 0):
                raise IndexError("out of core, cells and genes keep their stored order: select "
                                 "them with a mask or with increasing positions")
            m = np.zeros(size, dtype=bool)
            m[pos] = True
            return m
        X = X.subset(mask(rows, n), mask(cols, g))
    elif _is_sparse(X):
        X = X.copy() if rows is None and cols is None else X[
            slice(None) if rows is None else rows, slice(None) if cols is None else cols]
    elif isinstance(X, _OnFile):
        X = X.select(rows, cols)
    else:
        X = np.asarray(X)
        X = X[rows] if rows is not None else X.copy()
        if cols is not None:
            X = X[:, cols]

    def pick(values: Any, pos: np.ndarray | None) -> Any:
        if pos is not None:
            return _take(values, pos)
        return values.copy() if hasattr(values, "copy") else _take(values, slice(None))

    names, genes = list(adata.obs_names), list(adata.var_names)
    new = AnnData(X=X,
                  obs={k: pick(v, rows) for k, v in adata.obs.items()},
                  var={k: pick(v, cols) for k, v in adata.var.items()},
                  obs_names=names if rows is None else [names[i] for i in rows],
                  var_names=genes if cols is None else [genes[i] for i in cols])
    new.obsm = {k: (np.array(v) if rows is None else np.asarray(v)[rows])
                for k, v in adata.obsm.items()}
    new.obsp = {k: (v.copy() if rows is None else v[rows][:, rows])
                for k, v in adata.obsp.items()}
    new.uns = _copy.copy(adata.uns)
    new._source = getattr(adata, "_source", None)
    new._rows = _keep_positions(getattr(adata, "_rows", None), rows)
    new._cols = _keep_positions(getattr(adata, "_cols", None), cols)
    log = getattr(adata, "_xlog", None)
    new._xlog = None if log is None or _is_disk(X) else list(log)
    new._derived = set(getattr(adata, "_derived", None) or ())
    for attr in ("name", "batch_key", "labels", "analysis"):
        if hasattr(adata, attr):
            setattr(new, attr, getattr(adata, attr))
    return new


def _x_if_loaded(adata: Any) -> Any:
    """The matrix of ``adata`` if it has one in hand, without loading it."""
    if isinstance(adata, LazyAnnData):
        return adata._X if adata._materialized else None
    return adata.X


def _open_out_of_core(lazy: LazyAnnData) -> DiskMatrix:
    """The on-disk copy of a dataset's counts, in the project folder.

    Written once, streaming, in the blocks the planning step chose for the
    budget; reused, without reading the files again, when they have not
    changed since (size, time and shape match what was recorded). Several
    files read as one are copied into one store, their genes remapped.
    """
    import json
    import shutil
    import time

    proj = _require_project(f"Analyzing {lazy.name} out of core")
    if isinstance(lazy, MergedLazyAnnData):
        sized = plan(dict(zip(lazy.labels, lazy.sources, strict=True)), genes=lazy.genes, storage="spill",
                     verbose=False)
    else:
        sized = plan(lazy.source_path, storage="spill", verbose=False)
    if budget().ram_bytes < sized.min_budget_bytes:
        raise ValueError(
            f"the {budget().ram_gb:.1f} GB budget is below the out-of-core working-set floor "
            f"of {sized.min_budget_gb:.1f} GB for {lazy.name}; no block size meets it. Raise "
            "the budget (ps.set_budget) or analyse a subset."
        )
    matrix = proj.run_dir(lazy.name) / "matrix"
    prefix = matrix / "counts"
    source = lazy._source_record()
    record = matrix / "source.json"
    t0 = time.perf_counter()
    if (record.exists() and json.loads(record.read_text()) == source
            and prefix.with_suffix(".indptr").exists()):
        dm = DiskMatrix.open(str(prefix), lazy._n_obs, lazy._n_vars, sized.rows_per_block)
        how = "reused"
    else:
        if matrix.exists():
            shutil.rmtree(matrix)
        matrix.mkdir(parents=True)
        dm = lazy._copy_counts(str(prefix), sized.rows_per_block)
        record.write_text(json.dumps(source, indent=1))
        how = "copied"
    # Blocks follow the store's own count of entries. Files merged over their
    # shared genes were planned from their entries summed, an upper bound;
    # with the count itself, the blocks, and so every result, are those of
    # one merged file. For a single file the count is the planned one.
    lazy._nnz = int(dm.nnz)
    sized = _estimate(lazy._n_obs, lazy._n_vars, lazy._nnz, budget(), storage="spill",
                      densest_nnz_per_row=_densest_nnz_per_row(sized.datasets))
    if sized.rows_per_block != dm.block_rows:
        dm = DiskMatrix.open(str(prefix), lazy._n_obs, lazy._n_vars, sized.rows_per_block)
    gb = sum(f.stat().st_size for f in matrix.glob("counts.*")) / 1e9
    print(f"[polariseq] {lazy.name}: out of core (planned peak {sized.peak_gb:.1f} GB of "
          f"{budget().ram_gb:.1f} GB); counts {how} in {matrix} ({gb:.1f} GB, "
          f"{time.perf_counter() - t0:.1f} s), {sized.rows_per_block:,} cells per block")
    return dm


def _in_memory_only(adata: Any, what: str) -> None:
    """Refuse, with the reason, a step that needs the whole matrix in memory."""
    if getattr(adata, "mode", "memory") == "out-of-core" or _is_disk(_x_if_loaded(adata)):
        raise NotImplementedError(
            f"{what} needs the whole matrix in memory and is not available out of core "
            "yet; read the data with mode='memory' if it fits")


def _subset_prefix(adata: Any, dm: DiskMatrix) -> str:
    """Where the counts of the current genes are copied for PCA: the
    dataset's latents folder, named by the gene set so a copy is reused only
    for the same genes."""
    import hashlib

    genes = hashlib.sha1(np.packbits(np.asarray(dm.col_mask(), dtype=bool)).tobytes()).hexdigest()
    proj = _require_project("PCA out of core")
    name = getattr(adata, "name", None) or "dataset"
    return str(proj.run_dir(name) / "latents" / f"pca_genes_{genes[:12]}" / "counts")

"""The ``ps.pp`` namespace: preprocessing."""

from __future__ import annotations

from typing import Any

import numpy as np

from polariseq import _results
from polariseq._anndata import (
    AnnData,
    LazyAnnData,
    _keep_positions,
    _log_x,
    _set_x,
    _source_gene_names,
    _subset,
    _subset_genes,
    _subset_prefix,
)
from polariseq._frame import take as _take
from polariseq._matrix import _as_u32, _csr_from_arrays, _held_bytes, _is_disk, _is_sparse
from polariseq._polariseq import (
    SparseMatrix,
    fuzzy_connectivities_into,
    harmony_correct,
    neighbors_dense,
    nndescent_dense,
    pca_dense,
    pca_sparse,
    pca_sparse_scaled,
)
from polariseq._session import BudgetWarning, budget
from polariseq._session import workflow as _workflow

RIBO_PATTERN = r"^(?:rp[sl]\d+(?!k)[a-z]*\d*|rplp\d|rpsa)$"
"""Cytosolic ribosomal protein genes, human and mouse (not MRPS/MRPL, not the RPS6K kinases)."""

HB_PATTERN = r"^hb[abdegmqz](?:\d|-|$)"
"""Globin chain genes, human and mouse (not HBEGF, HBP1 or HBS1L)."""


class _Preprocessing:
    """The ``ps.pp`` namespace: preprocessing functions."""

    @staticmethod
    def _ensure_materialized(adata: AnnData | LazyAnnData) -> AnnData:
        """Auto-materialize a LazyAnnData before compute. No-op for AnnData."""
        if isinstance(adata, LazyAnnData):
            adata._materialize()
        return adata

    def scrublet(
        self,
        adata: AnnData | LazyAnnData,
        *,
        batch_key: str | None = None,
        sim_doublet_ratio: float = 2.0,
        expected_doublet_rate: float = 0.05,
        stdev_doublet_rate: float = 0.02,
        n_neighbors: int | None = None,
        n_prin_comps: int = 30,
        min_counts: float = 3,
        min_cells: int = 3,
        min_gene_variability_pctl: float = 85.0,
        threshold: float | None = None,
        random_state: int = 0,
    ) -> None:
        """Find droplets that held two cells (doublets) with Scrublet.

        Doublets are simulated by adding up the counts of random pairs of cells, and each cell is scored
        by the share of simulated doublets among its nearest neighbors. Cells scoring above a threshold
        are called doublets; the threshold is found from the simulated doublets' scores unless you give
        one.

        Doublets form within one capture (one 10x channel), so score each capture on its own by passing
        the ``obs`` column that names it as ``batch_key``. Scrublet works on raw counts: in memory, run it
        before ``normalize_total``; out of core it reads the counts from the copy on disk, so it can run at
        any point.

        Writes ``obs['doublet_score']``, ``obs['predicted_doublet']`` and ``uns['scrublet']``: for each
        capture, the threshold, the detected and expected doublet rates, and the simulated doublets'
        scores, which ``ps.pl.scrublet_score_distribution`` draws. The names are those of Scanpy's
        ``pp.scrublet``.

        The method is Scrublet (Wolock, Lopez and Klein 2019), as its reference implementation computes
        it.

        Args:
            adata: The analysis, on raw counts.
            batch_key: The ``obs`` column of the capture each cell came from.
            sim_doublet_ratio: Doublets simulated per cell.
            expected_doublet_rate: The share of doublets you expect from the loading density.
            stdev_doublet_rate: The uncertainty of that share.
            n_neighbors: Neighbors per cell (default ``round(0.5 * sqrt(n))``).
            n_prin_comps: Principal components used to find the neighbors.
            min_counts, min_cells: A gene is used if it reaches ``min_counts`` normalized counts in at
                least ``min_cells`` cells.
            min_gene_variability_pctl: Genes are used above this percentile of variability.
            threshold: The score above which a cell is called a doublet.
            random_state: Random seed of the simulation.

        Examples:
            ```python
            ps.pp.scrublet(adata, batch_key="sample")
            ps.pl.scrublet_score_distribution(adata)
            adata = adata[~np.asarray(adata.obs["predicted_doublet"])]
            ```

        See also:
            ``ps.pl.scrublet_score_distribution``, ``ps.pp.filter_cells``.
        """
        import pandas as pd

        from polariseq._polariseq import scrublet as _scrublet

        adata = self._ensure_materialized(adata)
        X = adata.X
        if not _is_disk(X):
            if any(k in adata.uns for k in ("normalize", "log1p", "pearson_residuals_normalization")):
                raise ValueError("doublets are scored from raw counts: run ps.pp.scrublet before "
                                 "normalize_total and log1p (out of core it can run at any point)")
            if not _is_sparse(X):
                X = SparseMatrix.from_dense(np.ascontiguousarray(X, dtype=np.float32))
        n = adata.n_obs
        if batch_key is None:
            codes, labels = np.zeros(n, dtype=np.uint32), ["all"]
        else:
            from polariseq import _checks

            _checks.column(adata, batch_key, what="scrublet batch_key")
            col = adata.obs[batch_key]
            cat = col if isinstance(col, pd.Categorical) else pd.Categorical(np.asarray(col))
            c = np.asarray(cat.codes, dtype=np.int64)
            codes = np.where(c < 0, 2**32 - 1, c).astype(np.uint32)
            labels = [str(x) for x in cat.categories]
        scores = _results.new(adata, "scrublet", "doublet_score", (n,), np.float32)
        calls = _results.new(adata, "scrublet", "predicted_doublet", (n,), np.bool_)
        params = {"sim_doublet_ratio": sim_doublet_ratio,
                  "expected_doublet_rate": expected_doublet_rate,
                  "stdev_doublet_rate": stdev_doublet_rate, "n_neighbors": n_neighbors,
                  "n_prin_comps": n_prin_comps, "min_counts": min_counts, "min_cells": min_cells,
                  "min_gene_variability_pctl": min_gene_variability_pctl,
                  "threshold": threshold, "random_state": random_state}
        found = _scrublet(
            X, codes, len(labels), scores, calls,
            sim_doublet_ratio=float(sim_doublet_ratio),
            expected_doublet_rate=float(expected_doublet_rate),
            stdev_doublet_rate=float(stdev_doublet_rate), n_neighbors=n_neighbors,
            n_prin_comps=int(n_prin_comps), min_counts=float(min_counts),
            min_cells=int(min_cells), min_gene_variability_pctl=float(min_gene_variability_pctl),
            threshold=threshold, seed=int(random_state),
            # The selected genes of the batches scored together stay under a
            # quarter of the budget.
            max_batch_bytes=max(1 << 26, budget().ram_bytes // 4),
        )
        adata.obs["doublet_score"] = _results.view(scores)
        adata.obs["predicted_doublet"] = _results.view(calls)
        per = {}
        for b in found:
            label = labels[b.pop("batch")]
            b["doublet_scores_sim"] = _results.keep(adata, "scrublet", f"sim_{label}",
                                                    b["doublet_scores_sim"])
            note = b.pop("note")
            if note:
                import warnings

                warnings.warn(f"scrublet, batch {label!r}: {note}", stacklevel=2)
            per[label] = b
        if batch_key is None:
            adata.uns["scrublet"] = {**per.get("all", {}), "parameters": params}
        else:
            adata.uns["scrublet"] = {"batches": per, "batched_by": batch_key,
                                     "parameters": params}

    def calculate_qc_metrics(
        self,
        adata: AnnData,
        *,
        mito_prefix: str = "MT-",
        ribo_pattern: str | None = RIBO_PATTERN,
        hb_pattern: str | None = HB_PATTERN,
    ) -> None:
        """Quality metrics for every cell and gene.

        Counts each cell's total counts and detected genes, and the share of its counts from
        mitochondrial, ribosomal and haemoglobin genes. Counts each gene's number of cells, total and
        mean counts. Use them to choose the thresholds of ``filter_cells`` and ``filter_genes``. All
        of it comes from one pass over the data, in memory or out of core.

        Mitochondrial genes are those whose name starts with ``mito_prefix``, in any case, so the
        default finds human ``MT-`` and mouse ``mt-`` genes alike. Ribosomal and haemoglobin genes
        are matched by regular expressions, also in any case. The default ribosomal pattern takes the
        cytosolic ribosomal proteins (``RPS*``, ``RPL*``, ``RPLP0-2``, ``RPSA``) and leaves out
        the kinases ``RPS6KA*`` and ``RPS6KB*``. The default haemoglobin pattern takes the globin
        chains (``HBA1``, ``HBB``, mouse ``Hbb-bs`` and the like) and leaves out ``HBEGF`` and
        ``HBP1``. A share is written only when its genes are in the data.

        Writes ``obs['n_counts']``, ``obs['n_genes']``, ``obs['pct_counts_mt']``,
        ``obs['pct_counts_ribo']`` and ``obs['pct_counts_hb']``, and ``var['n_cells']``,
        ``var['total_counts']`` and ``var['mean_counts']``.

        Args:
            adata: The analysis, before normalization.
            mito_prefix: The start of mitochondrial gene names, in any case.
            ribo_pattern: Regular expression of ribosomal gene names; ``None`` skips the share.
            hb_pattern: Regular expression of haemoglobin gene names; ``None`` skips the share.

        Examples:
            ```python
            ps.pp.calculate_qc_metrics(adata)
            ps.pl.violin(adata, keys=["n_genes", "n_counts", "pct_counts_mt"])
            ```

        See also:
            ``ps.pp.filter_cells``, ``ps.pp.filter_genes``, ``ps.pl.qc_distributions``.
        """
        adata = self._ensure_materialized(adata)

        var_names = list(adata.var_names) if adata.var_names else []
        # Gene groups, each written as obs['pct_counts_<name>'] when it has genes in the data.
        masks = {
            "mt": _mito_mask(var_names, mito_prefix),
            "ribo": _name_mask(var_names, ribo_pattern),
            "hb": _name_mask(var_names, hb_pattern),
        }
        masks = {k: m for k, m in masks.items() if m is not None}

        group_counts: dict[str, np.ndarray] = {}
        if _is_sparse(adata.X) or _is_disk(adata.X):
            # One fused pass in Rust: cell totals, detected genes, the counts of each gene group,
            # per-gene cell counts and totals.
            labels = None
            if masks:
                labels = np.zeros(len(var_names), dtype=np.uint8)
                for k, m in enumerate(masks.values(), start=1):
                    labels[m & (labels == 0)] = k  # a gene in two groups counts for the first
            qc = adata.X.qc_metrics(groups=labels)
            n_counts = qc["n_counts"]
            n_genes = qc["n_genes"]
            n_cells_per_gene = qc["gene_n_cells"]
            total_counts_gene = qc["gene_total_counts"]
            group_counts = dict(zip(masks, qc["group_counts"], strict=False))
        else:
            n_counts = adata.X.sum(axis=1)
            n_genes = (adata.X > 0).sum(axis=1)
            n_cells_per_gene = (adata.X > 0).sum(axis=0)
            total_counts_gene = adata.X.sum(axis=0)
            group_counts = {k: adata.X[:, m].sum(axis=1) for k, m in masks.items()}

        adata.obs["n_counts"] = np.asarray(n_counts, dtype=np.float32)
        adata.obs["n_genes"] = np.asarray(n_genes, dtype=np.int32)

        total = np.asarray(n_counts, dtype=np.float64).copy()
        total[total == 0] = 1
        for name, counts in group_counts.items():
            adata.obs[f"pct_counts_{name}"] = (np.asarray(counts) / total * 100).astype(np.float32)

        adata.var["n_cells"] = np.asarray(n_cells_per_gene, dtype=np.int32)
        total_counts_gene = np.asarray(total_counts_gene, dtype=np.float64)
        adata.var["total_counts"] = total_counts_gene.astype(np.float32)
        adata.var["mean_counts"] = (total_counts_gene / adata.n_obs).astype(np.float32)

    def filter_cells(
        self,
        adata: AnnData,
        *,
        min_counts: float = 0,
        max_counts: float = np.inf,
        min_genes: int = 0,
        max_genes: int = np.inf,
        max_pct_mt: float = np.inf,
        nmads: float | None = None,
        batch_key: str | None = None,
        inplace: bool = True,
    ) -> AnnData | None:
        """Remove cells outside quality thresholds.

        Keeps the cells whose total counts, detected genes and mitochondrial share lie within the limits
        given; a limit left out removes nothing. Needs ``calculate_qc_metrics`` first.

        With ``nmads`` the limits can also come from the data, as scater's ``isOutlier`` sets them. A
        cell is removed when the log of its total counts or of its detected genes lies more than
        ``nmads`` median absolute deviations from the median, on either side. It is also removed when
        its mitochondrial share lies that far above the median. The deviation is scaled by 1.4826, so
        it estimates the standard deviation of normal data. A metric whose deviation is zero (every
        cell the same) removes nothing. With ``batch_key`` the medians and deviations are taken in
        each batch, since depth and quality often differ between samples. Fixed limits given beside
        ``nmads`` apply as well.

        Args:
            adata: The analysis, after ``calculate_qc_metrics``.
            min_counts: The fewest total counts a cell may have.
            max_counts: The most total counts a cell may have.
            min_genes: The fewest detected genes a cell may have.
            max_genes: The most detected genes a cell may have.
            max_pct_mt: The largest share of mitochondrial counts, in percent (needs mitochondrial genes
                in the data).
            nmads: Remove outliers this many median absolute deviations from the median (3 to 5 is
                usual); ``None`` keeps to the fixed limits.
            batch_key: The ``obs`` column of the samples or batches the outliers are judged in; needs
                ``nmads``.
            inplace: Remove the cells from ``adata`` (default); ``False`` returns a filtered copy and
                leaves ``adata`` as it is.

        Returns:
            ``None``, or the filtered copy with ``inplace=False``.

        Examples:
            ```python
            ps.pp.calculate_qc_metrics(adata)
            ps.pp.filter_cells(adata, min_genes=200, max_pct_mt=20)
            ps.pp.filter_cells(adata, nmads=5, batch_key="sample")  # limits from each sample's data
            ```

        See also:
            ``ps.pp.calculate_qc_metrics``, ``ps.pp.filter_genes``, ``ps.pl.qc_distributions``.
        """
        adata = self._ensure_materialized(adata)
        if batch_key is not None and nmads is None:
            raise ValueError("filter_cells: batch_key needs nmads")
        if nmads is not None and not nmads > 0:
            raise ValueError(f"filter_cells: nmads must be above 0, got {nmads}")
        if batch_key is not None and batch_key not in adata.obs:
            raise KeyError(f"filter_cells: no obs column {batch_key!r}")

        # Count and gene thresholds need the per-cell totals. Without them this
        # used to keep every cell silently, which a Scanpy user (whose
        # filter_cells computes them itself) would never expect.
        wants = (min_counts > 0 or max_counts < np.inf or min_genes > 0 or max_genes < np.inf
                 or nmads is not None)
        if wants and ("n_counts" not in adata.obs or "n_genes" not in adata.obs):
            self.calculate_qc_metrics(adata)

        mask = np.ones(adata.n_obs, dtype=bool)
        if "n_counts" in adata.obs:
            nc = np.asarray(adata.obs["n_counts"])
            mask &= (nc >= min_counts) & (nc <= max_counts)
        if "n_genes" in adata.obs:
            ng = np.asarray(adata.obs["n_genes"])
            mask &= (ng >= min_genes) & (ng <= max_genes)
        if max_pct_mt < np.inf:
            if "pct_counts_mt" not in adata.obs:
                from polariseq import _checks

                raise _checks.InputError(
                    "max_pct_mt needs obs['pct_counts_mt']: run calculate_qc_metrics "
                    "on data with mitochondrial genes first"
                )
            mask &= np.asarray(adata.obs["pct_counts_mt"]) <= max_pct_mt
        if nmads is not None:
            batches = None if batch_key is None else np.asarray(adata.obs[batch_key])
            outlier = _mad_outliers(np.log1p(np.asarray(adata.obs["n_counts"], dtype=np.float64)),
                                    nmads, batches)
            outlier |= _mad_outliers(np.log1p(np.asarray(adata.obs["n_genes"], dtype=np.float64)),
                                     nmads, batches)
            if "pct_counts_mt" in adata.obs:
                outlier |= _mad_outliers(np.asarray(adata.obs["pct_counts_mt"], dtype=np.float64),
                                         nmads, batches, upper_only=True)
            print(f"{int(outlier.sum()):,} cells are outliers at {nmads:g} MADs"
                  + ("" if batch_key is None else f" within their {batch_key!r}"))
            mask &= ~outlier

        n_removed = (~mask).sum()
        if inplace:
            self._subset_cells(adata, mask)
            print(f"Filtered out {n_removed} cells ({adata.n_obs:,} remaining)")
            return None
        else:
            new = self._copy_subset_cells(adata, mask)
            print(f"Filtered out {n_removed} cells ({new.n_obs:,} remaining)")
            return new

    def filter_genes(
        self,
        adata: AnnData,
        *,
        min_cells: int = 0,
        min_counts: float = 0,
        inplace: bool = True,
    ) -> AnnData | None:
        """Remove genes detected in too few cells.

        Keeps the genes detected in at least ``min_cells`` cells and with at least ``min_counts`` counts in
        total, and writes the remaining genes' ``var['n_cells']``, ``var['total_counts']`` and
        ``var['mean_counts']``.

        Args:
            adata: The analysis.
            min_cells: The fewest cells a gene must be detected in.
            min_counts: The fewest total counts a gene must have.
            inplace: Remove the genes from ``adata`` (default); ``False`` returns a filtered copy and
                leaves ``adata`` as it is.

        Returns:
            ``None``, or the filtered copy with ``inplace=False``.

        Examples:
            ```python
            ps.pp.filter_genes(adata, min_cells=3)
            ```

        See also:
            ``ps.pp.filter_cells``, ``ps.pp.highly_variable_genes``.
        """
        adata = self._ensure_materialized(adata)

        # Count on the matrix as it is now, as Scanpy does. var['n_cells'] from
        # an earlier calculate_qc_metrics still counts the cells filter_cells
        # has since removed, which kept genes Scanpy would drop.
        if _is_sparse(adata.X) or _is_disk(adata.X):
            qc = adata.X.qc_metrics(None)
            n_cells = np.asarray(qc["gene_n_cells"])
            total = np.asarray(qc["gene_total_counts"], dtype=np.float64)
        else:
            x = np.asarray(adata.X)
            n_cells = (x > 0).sum(axis=0)
            total = x.sum(axis=0, dtype=np.float64)
        adata.var["n_cells"] = n_cells.astype(np.int32)
        adata.var["total_counts"] = total.astype(np.float32)
        if "mean_counts" in adata.var:
            adata.var["mean_counts"] = (total / max(adata.n_obs, 1)).astype(np.float32)

        mask = np.ones(adata.n_vars, dtype=bool)
        if min_cells > 0:
            mask &= n_cells >= min_cells
        if min_counts > 0:
            mask &= total >= min_counts

        n_removed = (~mask).sum()
        if inplace:
            self._subset_genes(adata, mask)
            print(f"Filtered out {n_removed} genes ({adata.n_vars:,} remaining)")
            return None
        else:
            new = self._copy_subset_genes(adata, mask)
            print(f"Filtered out {n_removed} genes ({new.n_vars:,} remaining)")
            return new

    @staticmethod
    def _subset_cells(adata: AnnData, mask: np.ndarray) -> None:
        """Subset cells in place."""
        if _is_disk(adata.X):
            # Out of core the cell filter is a view: the store is not rewritten.
            adata.X.retain_rows_mask(np.ascontiguousarray(mask, dtype=np.bool_))
        elif _is_sparse(adata.X):
            if isinstance(adata.X, SparseMatrix):
                # In-place compaction: peak memory stays at ~1x the matrix
                # instead of the ~1.5x of a masked copy.
                adata.X.retain_rows_mask(np.ascontiguousarray(mask, dtype=np.bool_))
            else:
                _set_x(adata, adata.X[mask, :])
        else:
            _set_x(adata, adata.X[mask])
        adata.obs = {k: _take(v, mask) for k, v in adata.obs.items()}
        adata._rows = _keep_positions(getattr(adata, "_rows", None), np.flatnonzero(mask))
        adata.obsm = {k: v[mask] for k, v in adata.obsm.items()}
        if adata.obsp:
            for k, v in adata.obsp.items():
                if hasattr(v, "tocsr"):
                    adata.obsp[k] = v[mask, :][:, mask]
        if adata.obs_names:
            adata.obs_names = [n for n, m in zip(adata.obs_names, mask, strict=True) if m]
        # Update cached dims (LazyAnnData stores _n_obs).
        if hasattr(adata, "_n_obs"):
            adata._n_obs = int(mask.sum())

    @staticmethod
    def _copy_subset_cells(adata: AnnData, mask: np.ndarray) -> AnnData:
        """Return a new AnnData with subset cells."""
        return _subset(adata, np.flatnonzero(mask), None)

    @staticmethod
    def _subset_genes(adata: AnnData, mask: np.ndarray) -> None:
        """Subset genes in place."""
        if _is_disk(adata.X):
            adata.X.retain_cols_mask(np.ascontiguousarray(mask, dtype=np.bool_))
        else:
            _set_x(adata, adata.X[:, mask])
        adata.var = {k: _take(v, mask) for k, v in adata.var.items()}
        adata._cols = _keep_positions(getattr(adata, "_cols", None), np.flatnonzero(mask))
        if adata.var_names:
            adata.var_names = [n for n, m in zip(adata.var_names, mask, strict=True) if m]
        # Update cached dims (LazyAnnData stores _n_vars).
        if hasattr(adata, "_n_vars"):
            adata._n_vars = int(mask.sum())

    @staticmethod
    def _copy_subset_genes(adata: AnnData, mask: np.ndarray) -> AnnData:
        """Return a new AnnData with subset genes."""
        return _subset(adata, None, np.flatnonzero(mask))

    def normalize_total(
        self,
        adata: AnnData,
        target_sum: float = 1e4,
    ) -> None:
        """Scale each cell to the same total count.

        Divides each cell's counts by its total and multiplies them by ``target_sum``, so that cells
        sequenced to different depths can be compared. Usually followed by ``log1p``. Out of core the
        counts on disk are left unchanged: the scale is applied as they are read.

        Args:
            adata: The analysis, on raw counts.
            target_sum: The total each cell is scaled to.

        Examples:
            ```python
            ps.pp.normalize_total(adata, target_sum=1e4)
            ps.pp.log1p(adata)
            ```

        See also:
            ``ps.pp.log1p``, ``ps.pp.renormalize``.
        """
        adata = self._ensure_materialized(adata)
        _refuse_residuals(adata, "normalize_total")
        if _is_sparse(adata.X) or _is_disk(adata.X):
            totals = adata.X.normalize_total(float(target_sum))  # in place (a view out of core)
            if _is_sparse(adata.X):
                # each cell's total, so that renormalize can turn values back into counts in place
                adata.uns.setdefault("normalize", {})["cell_totals"] = np.asarray(totals, dtype=np.float32)
                _log_x(adata, {"op": "normalize_total", "target_sum": target_sum})
        else:
            row_sums = adata.X.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            adata.X = (adata.X * (target_sum / row_sums)).astype(np.float32)
        adata.uns.setdefault("normalize", {})["target_sum"] = target_sum

    def renormalize(
        self,
        adata: AnnData,
        target_sum: float = 1000.0,
        *,
        log1p: bool = True,
        counts: AnnData | None = None,
    ) -> None:
        """Normalize each cell again over the selected genes only.

        After gene selection with ``subset=True``, scales each cell to ``target_sum`` by its total over the
        selected genes, then takes the logarithm. This is Scarf's normalization (Dhapola et al. 2022), and
        the default recipe's step before ``pca(scale=True)``.

        In memory the values are turned back into counts and normalized again, using the totals that
        ``normalize_total`` recorded; pass ``counts`` only when cells were removed after normalizing. Out
        of core the normalization is a view on the counts on disk and is simply replaced.

        Writes ``uns['normalize']`` and ``uns['log1p']``.

        Args:
            adata: The analysis, after ``highly_variable_genes(..., subset=True)``.
            target_sum: The total each cell is scaled to.
            log1p: Take the logarithm after scaling.
            counts: In memory, the raw counts of the same cells (genes matched by name), when cells were
                removed after ``normalize_total``.

        Examples:
            ```python
            ps.pp.highly_variable_genes(adata, n_top_genes=2000, subset=True)
            ps.pp.renormalize(adata)
            ps.pp.pca(adata, n_components=50, scale=True)
            ```

        See also:
            ``ps.pp.highly_variable_genes``, ``ps.pp.pca``.
        """
        adata = self._ensure_materialized(adata)
        if _is_disk(adata.X):
            # totals from the copy of the current genes that PCA reuses, not from the whole store
            adata.X.reset_normalization()
            adata.X.normalize_total_subset(float(target_sum), _subset_prefix(adata, adata.X))
            adata.uns.pop("normalize", None)
            adata.uns.pop("log1p", None)
            adata.uns["normalize"] = {"target_sum": target_sum, "over": "current genes"}
            if log1p:
                self.log1p(adata)
            return
        elif counts is None and _is_sparse(adata.X) and "cell_totals" in adata.uns.get("normalize", {}) \
                and len(adata.uns["normalize"]["cell_totals"]) == adata.n_obs:
            # in place, without a copy: values back to counts with each cell's original total
            old = adata.uns["normalize"]
            back = np.asarray(old["cell_totals"], dtype=np.float32) / np.float32(old["target_sum"])
            adata.X.renormalize_inplace(back, "log1p" in adata.uns, float(target_sum), bool(log1p))
            _log_x(adata, {"op": "renormalize", "from_log": "log1p" in adata.uns,
                           "target_sum": target_sum, "log1p": bool(log1p)})
            adata.uns.pop("log1p", None)
            adata.uns["normalize"] = {"target_sum": target_sum, "over": "current genes"}
            if log1p:
                adata.uns["log1p"] = {"base": None}
            return
        elif "normalize" in adata.uns or "log1p" in adata.uns:
            if counts is None:
                raise ValueError(
                    "the counts were rewritten by normalize_total and their totals are not recorded "
                    "(the cells changed after normalizing): pass counts=, an object with the raw "
                    "counts of the same cells")
            counts = self._ensure_materialized(counts)
            if counts.n_obs != adata.n_obs:
                raise ValueError(f"counts has {counts.n_obs:,} cells, adata {adata.n_obs:,}")
            adata.X = counts[:, list(map(str, adata.var_names))].X
        adata.uns.pop("normalize", None)
        adata.uns.pop("log1p", None)
        self.normalize_total(adata, target_sum=target_sum)
        if log1p:
            self.log1p(adata)
        adata.uns["normalize"]["over"] = "current genes"

    def log1p(self, adata: AnnData | LazyAnnData) -> None:
        """Take the logarithm of the expression values, ``log(1 + x)``.

        Compresses the range of the values, so that a few very high counts do not dominate. Zeros stay
        zero, so a sparse matrix stays sparse. Writes ``uns['log1p']``.

        Args:
            adata: The analysis, after ``normalize_total``.

        Examples:
            ```python
            ps.pp.normalize_total(adata, target_sum=1e4)
            ps.pp.log1p(adata)
            ```

        See also:
            ``ps.pp.normalize_total``, ``ps.pp.highly_variable_genes``.
        """
        adata = self._ensure_materialized(adata)
        _refuse_residuals(adata, "log1p")
        if _is_sparse(adata.X) or _is_disk(adata.X):
            adata.X.log1p()  # in place (a view out of core)
            if _is_sparse(adata.X):
                _log_x(adata, {"op": "log1p"})
        else:
            adata.X = np.log1p(adata.X).astype(np.float32)
        adata.uns["log1p"] = {"base": None}  # as Scanpy records it

    def normalize_pearson_residuals(
        self,
        adata: AnnData,
        theta: float = 100.0,
        clip: float | None = None,
    ) -> None:
        """Replace the counts with their analytic Pearson residuals.

        For each count, subtracts the count expected from the gene's total and the cell's total, divides
        by the standard deviation of a negative binomial model, and clips the result (Lause, Berens &
        Kobak 2021). It gives the values of ``scanpy.experimental.pp.normalize_pearson_residuals``, and
        replaces ``normalize_total``, ``log1p`` and scaling. Follow it with ``pca``.

        The sums are taken over the genes currently in the matrix, so select genes first. The result is a
        dense float32 matrix of cells x genes, held in memory, also for an out-of-core analysis. It is
        refused when it is larger than the memory budget, and a ``BudgetWarning`` is given when the PCA
        that follows may not fit. A cell or gene with no counts gets residuals of 0.

        Writes ``uns['pearson_residuals_normalization']``.

        Args:
            adata: The analysis, on raw counts.
            theta: The overdispersion of the negative binomial model. Infinity gives the Poisson model.
            clip: The largest absolute residual. Left out, the square root of the number of cells.

        Examples:
            ```python
            ps.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="pearson_residuals", subset=True)
            ps.pp.normalize_pearson_residuals(adata)
            ps.pp.pca(adata, n_components=50)
            ```

        See also:
            ``ps.pp.highly_variable_genes``, ``ps.pp.pca``.
        """
        _check_residual_args("normalize_pearson_residuals", theta, clip)
        adata = self._ensure_materialized(adata)
        X = adata.X
        if (any(k in adata.uns for k in ("normalize", "log1p", "pearson_residuals_normalization"))
                or (_is_disk(X) and any(X.transforms()))):
            raise ValueError("normalize_pearson_residuals needs raw counts, and this matrix is already "
                             "normalized: run it instead of normalize_total and log1p")
        _check_dense_fits(adata.n_obs, adata.n_vars, "normalize_pearson_residuals")
        if not (_is_sparse(X) or _is_disk(X)):
            X = SparseMatrix.from_dense(np.ascontiguousarray(X, dtype=np.float32))
        from polariseq._polariseq import pearson_residuals

        residuals, integers = pearson_residuals(X, theta=float(theta),
                                                clip=None if clip is None else float(clip))
        if not integers:
            _warn_not_counts("normalize_pearson_residuals")
        adata.X = residuals
        adata.uns["pearson_residuals_normalization"] = {
            "theta": float(theta), "clip": None if clip is None else float(clip),
            "computed_on": "adata.X"}

    def highly_variable_genes(
        self,
        adata: AnnData,
        n_top_genes: int = 2000,
        *,
        flavor: str | None = None,
        subset: bool = False,
        min_cells: int | None = None,
        n_bins: int | None = None,
        lowess_frac: float = 0.1,
        include: list[str] | None = None,
        batch_key: str | None = None,
        span: float | None = None,
        theta: float | None = None,
        clip: float | None = None,
    ) -> None:
        """Select the genes that vary most between cells.

        Ranks the genes by how much more variable they are than genes of similar mean expression and
        marks the top ``n_top_genes`` in ``var['highly_variable']``. With ``subset=True`` only those genes
        are kept, as most analyses do before PCA. Run it on log-normalized data, or on raw counts for
        ``'seurat_v3'``.

        Three rankings:

        - ``flavor='seurat'``: Seurat's dispersion method (Satija et al. 2015), computed step for step as
          Scanpy computes it, so the selected genes agree with Scanpy's on the same data. Writes
          ``var['means']``, ``var['dispersions']`` and ``var['dispersions_norm']``.
        - ``flavor='scarf'``: Scarf's ranking (Dhapola et al. 2022). Genes are binned by mean expression,
          a smooth curve (LOWESS) is fitted through each bin's least variable gene, and genes are ranked
          by their variance above that curve. Writes ``var['log_mean']``, ``var['log_var']``,
          ``var['corrected_var']`` and ``var['detected']``.
        - ``flavor='seurat_v3'``: Seurat v3's normalized variance (Stuart et al. 2019), computed as Scanpy
          computes it. It reads the raw counts, wherever they are held, so it can run before or after
          normalization. Within each batch a LOESS curve of log variance against log mean gives each gene
          an expected spread; counts are capped at mean + spread × √cells, and genes are ranked by the
          variance of the capped counts over the expected one. With ``batch_key``, genes are ordered by
          their median rank over the batches where they make the top ``n_top_genes``, then by the number
          of such batches (``'seurat_v3_paper'`` orders by the number of batches first). Writes
          ``var['means']``, ``var['variances']``, ``var['variances_norm']``,
          ``var['highly_variable_rank']`` and, with ``batch_key``, ``var['highly_variable_nbatches']``.
        - ``flavor='pearson_residuals'``: the variance of analytic Pearson residuals (Lause, Berens &
          Kobak 2021), as ``scanpy.experimental.pp.highly_variable_genes`` computes it. It reads the raw
          counts, wherever they are held, and never builds the dense matrix. With ``batch_key``, genes are
          ordered by the number of batches where they make the top ``n_top_genes``, then by their median
          rank there. With ``clip=None`` each batch is clipped at the square root of its own number of
          cells. Writes ``var['means']``, ``var['variances']``, ``var['residual_variances']``,
          ``var['highly_variable_rank']`` and, with ``batch_key``, ``var['highly_variable_nbatches']``
          and ``var['highly_variable_intersection']``.

        In the default ``'polariseq'`` workflow, genes are ranked as ``'seurat'`` among those detected in
        more than 1% of the cells, so that genes seen in a handful of cells do not crowd out the
        informative ones. The settings are kept in ``uns['hvg']``.

        Args:
            adata: The analysis, after ``log1p``.
            n_top_genes: The number of genes to select.
            flavor: ``'seurat'``, ``'scarf'``, ``'seurat_v3'``, ``'seurat_v3_paper'`` or
                ``'pearson_residuals'``. Left out, the workflow decides (``ps.set_workflow``):
                ``'polariseq'`` ranks as ``'seurat'`` among the genes detected in more than 1% of the
                cells, ``'scanpy'`` as ``'seurat'`` over every gene.
            subset: Keep only the selected genes.
            min_cells: A gene must be detected in more cells than this to be ranked. For ``'scarf'`` the
                default is 1% of the cells; for ``'seurat'`` it is no floor, as in Scanpy.
            n_bins: The number of mean-expression bins (default 20 for ``'seurat'``, 200 for
                ``'scarf'``).
            lowess_frac: ``'scarf'`` only: the share of the bins' genes in each local fit of the curve.
            include: Genes to keep whatever the ranking says, by name. They are added to the top
                ``n_top_genes`` and marked in ``var['included']``. A name that is not among the current
                genes is an error that says why and suggests the closest names.
            batch_key: ``'seurat_v3'`` and ``'pearson_residuals'``: an ``obs`` column of batches. Each
                batch gets its own ranking, and the rankings are combined.
            span: ``'seurat_v3'`` only: the share of genes in each local fit of the LOESS curve (default
                0.3).
            theta: ``'pearson_residuals'`` only: the overdispersion of the negative binomial model (default
                100). Infinity gives the Poisson model.
            clip: ``'pearson_residuals'`` only: the largest absolute residual. Left out, the square root of
                the number of cells.

        Examples:
            ```python
            ps.pp.highly_variable_genes(adata, n_top_genes=2000)
            ps.pl.highly_variable_genes(adata)
            ps.pp.highly_variable_genes(adata, n_top_genes=2000, subset=True, include=["CD8A"])
            ps.pp.highly_variable_genes(adata, n_top_genes=3000, flavor="seurat_v3", batch_key="sample")
            ps.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="pearson_residuals")
            ```

        See also:
            ``ps.pp.renormalize`` and ``ps.pp.pca``, the steps that follow. ``ps.pl.highly_variable_genes``
            plots the genes this selects.
        """
        from polariseq import _checks

        if int(n_top_genes) <= 0:
            raise ValueError(f"highly_variable_genes: n_top_genes must be positive, not {n_top_genes}")
        if int(n_top_genes) >= adata.n_vars:
            import warnings

            warnings.warn(f"highly_variable_genes: n_top_genes={n_top_genes:,}, but the data hold "
                          f"{adata.n_vars:,} genes; every gene is selected", stacklevel=2)
        if flavor is None:
            flavor = "seurat"
            if _workflow() == "polariseq" and min_cells is None:
                min_cells = int(0.01 * adata.n_obs)
        if flavor not in ("seurat", "scarf", "seurat_v3", "seurat_v3_paper", "pearson_residuals"):
            raise NotImplementedError(
                f"flavor={flavor!r} is not implemented; 'seurat', 'scarf', 'seurat_v3', "
                "'seurat_v3_paper' and 'pearson_residuals' are available"
            )
        v3 = flavor in ("seurat_v3", "seurat_v3_paper")
        pearson = flavor == "pearson_residuals"
        if not (v3 or pearson) and batch_key is not None:
            raise ValueError("highly_variable_genes: batch_key works with flavor='seurat_v3' or "
                             f"'pearson_residuals', not {flavor!r}")
        if (v3 or pearson) and (min_cells is not None or n_bins is not None):
            raise ValueError(f"highly_variable_genes: flavor={flavor!r} ranks every gene and uses no mean "
                             "bins, so it takes neither min_cells nor n_bins")
        if not v3 and span is not None:
            raise ValueError(f"highly_variable_genes: span works with flavor='seurat_v3', not {flavor!r}")
        if not pearson and (theta is not None or clip is not None):
            raise ValueError("highly_variable_genes: theta and clip work with flavor='pearson_residuals', "
                             f"not {flavor!r}")
        if pearson:
            theta = 100.0 if theta is None else theta
            _check_residual_args("highly_variable_genes", theta, clip)
        adata = self._ensure_materialized(adata)
        forced = None
        if include is not None:
            forced = _checks.gene_positions(adata.var_names, include, what="include",
                                            source_names=_source_gene_names(adata))
        if v3 or pearson:
            if v3:
                hvg_mask = _hvg_seurat_v3(adata, int(n_top_genes), flavor, batch_key,
                                          0.3 if span is None else float(span))
            else:
                hvg_mask = _hvg_pearson(adata, int(n_top_genes), batch_key, float(theta), clip)
            if forced is not None:
                X = adata.X if (_is_sparse(adata.X) or _is_disk(adata.X)) else None
                hvg_mask = _add_included(adata, X, hvg_mask, forced, 0)
            if subset:
                _subset_genes(adata, hvg_mask)
            return
        X = adata.X if (_is_sparse(adata.X) or _is_disk(adata.X)) else SparseMatrix.from_dense(
            np.ascontiguousarray(adata.X, dtype=np.float32)
        )
        if flavor == "scarf":
            floor = int(0.01 * adata.n_obs) if min_cells is None else int(min_cells)
            r = X.highly_variable_genes(int(n_top_genes), int(n_bins or 200), True, flavor="scarf",
                                        min_cells=floor, lowess_frac=float(lowess_frac))
            hvg_mask = np.asarray(r["mask"], dtype=bool)
            for key in ("log_mean", "log_var", "corrected_var", "detected"):
                adata.var[key] = np.asarray(r[key])
            adata.var["highly_variable"] = hvg_mask
            adata.uns["hvg"] = {"n_top_genes": int(r["n_hvg"]), "flavor": "scarf", "min_cells": floor,
                                "n_bins": int(n_bins or 200), "lowess_frac": float(lowess_frac)}
        else:
            floor = 0 if min_cells is None else int(min_cells)
            r = X.highly_variable_genes(int(n_top_genes), int(n_bins or 20), True, min_cells=floor)
            hvg_mask = np.asarray(r["mask"], dtype=bool)
            adata.var["means"] = np.asarray(r["means"])
            adata.var["dispersions"] = np.asarray(r["dispersions"])
            adata.var["dispersions_norm"] = np.asarray(r["dispersions_norm"])
            adata.var["highly_variable"] = hvg_mask
            adata.uns["hvg"] = {"n_top_genes": int(r["n_hvg"]), "flavor": "seurat", "min_cells": floor}
        if forced is not None:
            hvg_mask = _add_included(adata, X, hvg_mask, forced, floor)

        if subset:
            _subset_genes(adata, hvg_mask)

    def pca(
        self,
        adata: AnnData,
        n_components: int = 50,
        *,
        center: bool = True,
        scale: bool = False,
        max_value: float | None = None,
        seed: int = 0,
    ) -> None:
        """Principal component analysis of the expression matrix.

        Finds the directions along which the cells vary most and gives each cell its position along the
        first ``n_components`` of them: the embedding the neighbor graph and Harmony work on. Run it after
        gene selection. With ``scale=True`` each gene is standardized first, so that highly expressed
        genes do not dominate the components.

        Writes ``obsm['X_pca']`` (cells by components) and ``uns['pca']``: ``variance_ratio``, the share
        of the variance each component explains, and ``n_components``.

        The components are found with randomized SVD (Halko et al. 2011) for large matrices and with an
        exact decomposition for smaller ones.

        Args:
            adata: The analysis.
            n_components: Number of components.
            center: Subtract each gene's mean first, as PCA usually does.
            scale: Standardize each gene to unit variance first, as ``sc.pp.scale`` does; implies
                ``center``. The matrix itself is left unchanged.
            max_value: With ``scale``, the largest absolute scaled value kept; larger ones are clipped.
            seed: Random seed of the randomized method.

        Examples:
            ```python
            ps.pp.highly_variable_genes(adata, n_top_genes=2000, subset=True)
            ps.pp.pca(adata, n_components=50, scale=True)
            ps.pl.pca_variance_ratio(adata)
            ```

        See also:
            ``ps.pl.pca_variance_ratio``, ``ps.pp.harmony_integrate``, ``ps.pp.neighbors``.
        """
        if max_value is not None and not scale:
            raise ValueError("max_value only applies with scale=True")
        if scale and not center:
            raise ValueError("scale=True always centers; drop center=False")
        adata = self._ensure_materialized(adata)
        most = min(adata.n_obs, adata.n_vars)
        if not 0 < int(n_components) <= most:
            raise ValueError(f"pca: n_components={n_components}, but {adata.n_obs:,} cells x "
                             f"{adata.n_vars:,} genes give at most {most:,} components")
        # The embedding is written by the core straight into its result
        # array: a memory-mapped file in the project when there is one.
        out = _results.new(adata, "pca", "X_pca", (adata.n_obs, n_components), np.float32)
        if _is_disk(adata.X):
            result = adata.X.pca(n_components, _subset_prefix(adata, adata.X), center or scale, 10, 4,
                                 seed, out=out, scale=bool(scale), max_value=max_value)
        elif scale and _is_sparse(adata.X):
            result = pca_sparse_scaled(adata.X, n_components, max_value, seed, out=out)
        elif scale:
            x = np.asarray(adata.X, dtype=np.float64)
            sd = x.std(axis=0, ddof=1)
            sd[sd == 0] = 1.0
            x = (x - x.mean(axis=0)) / sd
            if max_value is not None:
                np.clip(x, -max_value, max_value, out=x)
            result = pca_dense(np.ascontiguousarray(x, dtype=np.float32), n_components, True, seed)
        elif _is_sparse(adata.X):
            # Randomized SVD on the Rust-owned matrix, by reference, with
            # implicit centering — the matrix is never densified. (Tiny
            # matrices fall back to an exact thin SVD inside the core.)
            result = pca_sparse(
                adata.X,
                n_components,
                center,
                10,  # oversample
                4,  # subspace iterations: matches arpack to < 1° on real data
                seed,
                out=out,
            )
        else:
            result = pca_dense(
                np.ascontiguousarray(adata.X, dtype=np.float32),
                n_components,
                center,
                seed,
            )
        if result["embedding"] is not None:  # the dense paths return theirs
            out[...] = result["embedding"]
        adata.obsm["X_pca"] = _results.view(out)
        adata.uns["pca"] = {
            "variance_ratio": result["variance_ratio"],
            "n_components": int(result["n_components"]),
        }

    def neighbors(
        self,
        adata: AnnData,
        n_neighbors: int = 15,
        *,
        use_rep: str = "X_pca",
        n_pcs: int | None = None,
        metric: str = "euclidean",
        approximate: bool | None = None,
        seed: int = 42,
    ) -> None:
        """Build the neighbor graph: each cell's nearest cells in an embedding.

        Finds each cell's ``n_neighbors`` nearest cells in ``obsm[use_rep]`` (the PCA embedding by default,
        or a corrected one such as ``X_pca_harmony``) and turns them into the weighted graph that
        clustering and UMAP work on. Above 10,000 cells the neighbors are found approximately with
        NN-Descent (Dong, Moses and Li 2011), which is far faster; below, exactly.

        Writes ``obsp['distances']`` (each cell's neighbors and their distances), ``obsp['connectivities']``
        (the weighted graph, built as UMAP builds it; McInnes et al. 2018) and ``uns['neighbors']``.

        Args:
            adata: The analysis, after ``pca``.
            n_neighbors: Neighbors per cell.
            use_rep: The ``obsm`` embedding to search.
            n_pcs: How many of its columns to use (default: all).
            metric: ``'euclidean'`` or ``'cosine'``.
            approximate: ``True`` always uses NN-Descent, ``False`` always the exact search; left out,
                the exact search is used up to 10,000 cells.
            seed: Random seed of NN-Descent.

        Examples:
            ```python
            ps.pp.neighbors(adata, n_neighbors=15)
            ps.pp.neighbors(adata, use_rep="X_pca_harmony")      # after batch correction
            ```

        See also:
            ``ps.tl.leiden``, ``ps.tl.umap``, ``ps.pp.harmony_integrate``.
        """
        from polariseq import _checks

        adata = self._ensure_materialized(adata)
        _checks.result(adata, use_rep, what="neighbors", where="obsm", made_by=_checks.made_by(use_rep))
        embedding = adata.obsm[use_rep]
        if n_pcs is not None:
            embedding = embedding[:, :n_pcs]
        n_obs = embedding.shape[0]
        # The embedding is read into memory when it fits beside NN-Descent's
        # working memory, else in place (`_results.graph_inputs`).
        from polariseq.planning import neighbors_working_bytes

        k = max(1, n_neighbors - 1)
        held = _held_bytes(adata)
        (embedding,), emb_inputs, emb_cache = _results.graph_inputs(
            [embedding], held, neighbors_working_bytes(n_obs, n_neighbors, budget().threads))
        with emb_cache:   # removes a local copy of the embedding, if one was made, at the end
            emb = np.ascontiguousarray(embedding, dtype=np.float32)

            # Auto-switch: exact for small data, NN-Descent for large.
            use_approx = approximate if approximate is not None else (n_obs > 10_000)

            if metric not in ("euclidean", "cosine"):
                raise ValueError(f"metric must be 'euclidean' or 'cosine', not {metric!r}")

            if use_approx:
                # 0 iterations = auto (max(5, log2 n)); NN-Descent stops early once
                # fewer than 0.1% of neighbour entries change.
                # n_neighbors counts the cell itself (scanpy's convention, and
                # the exact path's), so the search asks for one fewer. Until
                # 2026-09-20 this path returned one neighbour more than scanpy.
                #
                # NN-Descent searches in Euclidean distance. For cosine, the rows
                # are scaled to unit length first — on unit vectors Euclidean
                # order is cosine order — and the distances are converted back to
                # the exact path's 1 - cos, since |a-b|^2 = 2 - 2cos. Until
                # 2026-09-26 this path ignored `metric` and still recorded it.
                search = emb
                if metric == "cosine":
                    norms = np.linalg.norm(emb, axis=1, keepdims=True)
                    search = np.ascontiguousarray(emb / np.maximum(norms, 1e-12),
                                                  dtype=np.float32)
                # The graph is written by the core into its result arrays
                # (memory-mapped files in a project), reserved at k per cell.
                cap = n_obs * max(1, min(k, n_obs - 1))
                d_ip = _results.new(adata, "neighbors", "distances_indptr", (n_obs + 1,), np.uint32)
                d_ix = _results.new(adata, "neighbors", "distances_indices", (cap,), np.uint32)
                d_dx = _results.new(adata, "neighbors", "distances_data", (cap,), np.float32)
                nnz = nndescent_dense(search, k, 0, seed, out=(d_ip, d_ix, d_dx))["nnz"]
                if metric == "cosine":
                    d_dx[:nnz] = (d_dx[:nnz].astype(np.float64) ** 2 / 2.0).astype(np.float32)
                method = "nndescent"
            else:
                result = neighbors_dense(emb, n_neighbors, metric)
                nnz = len(result["indices"])
                d_ip = _results.new(adata, "neighbors", "distances_indptr", (n_obs + 1,), np.uint32)
                d_ix = _results.new(adata, "neighbors", "distances_indices", (nnz,), np.uint32)
                d_dx = _results.new(adata, "neighbors", "distances_data", (nnz,), np.float32)
                d_ip[...], d_ix[...], d_dx[...] = result["indptr"], result["indices"], result["data"]
                method = "exact"
            d_ip, d_ix, d_dx = (_results.view(d_ip), _results.view(d_ix, nnz),
                                _results.view(d_dx, nnz))
            adata.obsp["distances"] = _csr_from_arrays(d_ip, d_ix, d_dx, n_obs)

            # scanpy parity: the symmetrised fuzzy connectivities (the graph
            # UMAP and clustering share), counted then written by the core
            # straight into their result arrays.
            conn: dict[str, np.ndarray] = {}

            def alloc(n_rows: int, n_entries: int):
                conn["indptr"] = _results.new(adata, "neighbors", "connectivities_indptr",
                                              (n_rows + 1,), np.uint32)
                conn["indices"] = _results.new(adata, "neighbors", "connectivities_indices",
                                               (n_entries,), np.uint32)
                conn["data"] = _results.new(adata, "neighbors", "connectivities_data",
                                            (n_entries,), np.float32)
                return conn["indptr"], conn["indices"], conn["data"]

            emb = search = embedding = None  # the embedding (or its copy) is not needed further
        # The distance graph, read in random order for the symmetric union:
        # into memory when it fits, else in place.
        (f_ip, f_ix, f_dx), dist_inputs, dist_cache = _results.graph_inputs(
            [d_ip, d_ix, d_dx], held, 0)
        with dist_cache:
            fuzzy_connectivities_into(_as_u32(f_ip), _as_u32(f_ix), f_dx, n_obs, alloc)
        del f_ip, f_ix, f_dx
        adata.obsp["connectivities"] = _csr_from_arrays(
            _results.view(conn["indptr"]), _results.view(conn["indices"]),
            _results.view(conn["data"]), n_obs
        )
        adata.uns["neighbors"] = {
            "n_neighbors": n_neighbors,
            "metric": metric,
            "use_rep": use_rep,
            "method": method,
            "connectivities": True,
            "inputs": {"embedding": emb_inputs, "distances": dist_inputs},
        }

    def harmony_integrate(
        self,
        adata: AnnData,
        batch_key: str | list[str],
        *,
        use_rep: str = "X_pca",
        key_added: str = "X_pca_harmony",
        theta: float | list[float] = 2.0,
        sigma: float = 0.1,
        lamb: float | list[float] | None = None,
        n_clusters: int | None = None,
        tau: float = 0.0,
        block_size: float = 0.05,
        max_iter_harmony: int = 10,
        max_iter_kmeans: int = 4,
        epsilon_cluster: float = 1e-3,
        epsilon_harmony: float = 1e-2,
        alpha: float = 0.2,
        seed: int = 0,
    ) -> None:
        """Correct the PCA embedding for batch effects with Harmony.

        Moves the cells in the principal components so that batches mix while cell types stay apart.
        Cells are grouped softly into clusters that are pushed to hold every batch in proportion; within
        each cluster each batch's offset is estimated, and cells move back by their clusters' offsets.
        Grouping and correction alternate until the result stops improving.

        Writes the corrected embedding to ``obsm[key_added]`` (``X_pca_harmony``, as in Scanpy) and the
        settings to ``uns['harmony']``; the uncorrected embedding stays in ``use_rep``, so mixing can be
        compared before and after. Build the graph on the corrected one.

        The method is Harmony (Korsunsky et al. 2019), as R harmony 2 and harmonypy 2 run it; the
        defaults are harmonypy's.

        Args:
            adata: The analysis, after ``pca``.
            batch_key: The ``obs`` column of each cell's batch, or a list of columns to correct for
                together (for example ``["donor", "lane"]``).
            use_rep: The ``obsm`` embedding to correct.
            key_added: The ``obsm`` key of the corrected embedding.
            theta: How strongly to mix the batches, one value for all batch variables or one each.
            sigma: Width of the soft clustering; smaller is closer to hard clusters.
            lamb: Ridge penalty, one for all variables or one each. ``None`` estimates it per cluster, as
                harmonypy 2 does (``alpha`` times the expected number of cells).
            n_clusters: Number of clusters (default ``min(n_cells / 30, 100)``).
            tau: Protection of small batches against overcorrection (0: off).
            block_size: The share of cells reassigned at a time.
            max_iter_harmony: The most rounds of clustering and correction.
            max_iter_kmeans: Assignment rounds per clustering.
            epsilon_cluster: Convergence threshold of the assignment rounds.
            epsilon_harmony: Convergence threshold of the rounds of clustering and correction.
            alpha: Scale of the estimated ridge penalty.
            seed: Random seed.

        Examples:
            ```python
            ps.pp.pca(adata, n_components=50, scale=True)
            ps.pp.harmony_integrate(adata, "sample")
            ps.pp.neighbors(adata, use_rep="X_pca_harmony")
            ```

        See also:
            ``ps.pp.neighbors``, ``ps.pl.umap``.
        """
        from polariseq import _checks
        from polariseq._compare import categorical

        keys = [batch_key] if isinstance(batch_key, str) else list(batch_key)
        if not keys:
            raise ValueError("batch_key names no column")
        codes, n_levels = [], []
        for key in keys:
            _checks.column(adata, key, what="harmony_integrate batch_key")
            cat = categorical(adata.obs[key]).remove_unused_categories()
            c = np.asarray(cat.codes)
            if (c < 0).any():
                raise ValueError(f"adata.obs['{key}'] has missing values; give every cell a batch")
            codes.append(c.astype(np.uint32))
            n_levels.append(len(cat.categories))
        if all(n < 2 for n in n_levels):
            raise ValueError("Need >= 2 batches for correction")
        _checks.result(adata, use_rep, what="harmony_integrate", where="obsm",
                       made_by=_checks.made_by(use_rep))
        # A float32 C-ordered embedding (a memory-mapped result included) is
        # read as it is; anything else is converted once.
        embedding = np.ascontiguousarray(adata.obsm[use_rep], dtype=np.float32)
        if embedding.ndim != 2 or embedding.shape[0] != adata.n_obs:
            raise ValueError(f"obsm['{use_rep}'] is not a cells x dimensions embedding")
        per_key = lambda v: [float(x) for x in np.atleast_1d(v)]  # noqa: E731
        out = _results.new(adata, "harmony", key_added, embedding.shape, np.float32)
        report = harmony_correct(
            embedding, codes, n_levels, out,
            theta=per_key(theta), sigma=float(sigma),
            lamb=None if lamb is None else per_key(lamb),
            n_clusters=n_clusters, tau=float(tau), block_size=float(block_size),
            max_iter_harmony=int(max_iter_harmony), max_iter_kmeans=int(max_iter_kmeans),
            epsilon_cluster=float(epsilon_cluster), epsilon_harmony=float(epsilon_harmony),
            alpha=float(alpha), batch_prop_cutoff=1e-5, seed=int(seed),
        )
        adata.obsm[key_added] = _results.view(out)
        adata.uns["harmony"] = {
            "batch_key": batch_key,
            "n_batches": n_levels[0] if len(n_levels) == 1 else n_levels,
            "use_rep": use_rep,
            "key_added": key_added,
            "n_clusters": int(report["n_clusters"]),
            "iterations": len(report["kmeans_rounds"]),
            "converged": bool(report["converged"]),
            "objective": list(report["objective"]),
            "kmeans_rounds": list(report["kmeans_rounds"]),
            "params": {"theta": theta, "sigma": sigma, "lamb": lamb, "tau": tau,
                       "block_size": block_size, "max_iter_harmony": max_iter_harmony,
                       "max_iter_kmeans": max_iter_kmeans, "alpha": alpha, "seed": seed},
        }

pp = _Preprocessing()


def _mito_mask(var_names: list[str], prefix: str | None) -> np.ndarray | None:
    """Genes whose name starts with ``prefix`` in any case; ``None`` when there are none."""
    if not var_names or not prefix:
        return None
    p = prefix.lower()
    m = np.fromiter((str(n).lower().startswith(p) for n in var_names), dtype=bool, count=len(var_names))
    return m if m.any() else None


def _name_mask(var_names: list[str], pattern: str | None) -> np.ndarray | None:
    """Genes whose name matches ``pattern`` in any case; ``None`` when there are none."""
    if not var_names or not pattern:
        return None
    import re

    rx = re.compile(pattern, re.IGNORECASE)
    m = np.fromiter((rx.search(str(n)) is not None for n in var_names), dtype=bool,
                    count=len(var_names))
    return m if m.any() else None


def _mad_outliers(x: np.ndarray, nmads: float, batches: np.ndarray | None = None, *,
                  upper_only: bool = False) -> np.ndarray:
    """Cells more than ``nmads`` scaled MADs from their batch's median (scater's ``isOutlier``)."""
    out = np.zeros(len(x), dtype=bool)
    groups = [np.arange(len(x))] if batches is None else [
        np.flatnonzero(batches == b) for b in dict.fromkeys(batches.tolist())]
    for idx in groups:
        v = x[idx]
        med = np.median(v)
        mad = 1.4826 * np.median(np.abs(v - med))
        if not mad > 0:
            continue  # every cell alike: no outliers can be told apart
        dev = (v - med) if upper_only else np.abs(v - med)
        out[idx] = dev > nmads * mad
    return out


def _hvg_seurat_v3(adata: Any, n_top_genes: int, flavor: str, batch_key: str | None,
                   span: float) -> np.ndarray:
    """Seurat v3 selection from the raw counts; writes Scanpy's columns and returns the mask."""
    from polariseq import _compare
    from polariseq._polariseq import hvg_seurat_v3

    if not span > 0:
        raise ValueError(f"highly_variable_genes: span must be positive, not {span}")
    batch, names, sizes = _hvg_batches(adata, batch_key)
    lone = [name for name, k in zip(names, sizes, strict=True) if k < 2]
    if batch_key is not None and lone:
        raise ValueError(f"highly_variable_genes: batch {', '.join(map(repr, lone))} of "
                         f"obs[{batch_key!r}] has one cell, so its gene variances are undefined; "
                         "merge it into another batch or drop the cell")
    n_batches = len(names)
    try:
        src = _compare.raw_counts(adata)
    except ValueError as e:
        raise ValueError("highly_variable_genes(flavor='seurat_v3') needs the raw counts, and this "
                         "matrix is normalized with no file to read them from: read the data with "
                         "ps.read_h5ad, or select genes before normalize_total") from e
    r = hvg_seurat_v3(src["source"], _compare._per_source_row(src, batch), n_batches, n_top_genes,
                      span=span, paper=flavor == "seurat_v3_paper",
                      # Scanpy takes batch moments from Welford's update; see Welford in hvg_v3.rs.
                      welford=batch_key is not None, **_compare._file_args(src))
    mask = np.asarray(r["mask"], dtype=bool)
    adata.var["highly_variable"] = mask
    adata.var["highly_variable_rank"] = np.asarray(r["highly_variable_rank"], dtype=np.float32)
    adata.var["means"] = np.asarray(r["means"])
    adata.var["variances"] = np.asarray(r["variances"])
    adata.var["variances_norm"] = np.asarray(r["variances_norm"], dtype=np.float64)
    if batch_key is not None:
        adata.var["highly_variable_nbatches"] = np.asarray(r["highly_variable_nbatches"], dtype=np.int64)
    adata.uns["hvg"] = {"flavor": flavor, "n_top_genes": int(r["n_hvg"]), "span": span}
    if batch_key is not None:
        adata.uns["hvg"]["batch_key"] = batch_key
    return mask


def _hvg_batches(adata: Any, batch_key: str | None) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Each cell's batch number for gene selection, and each batch's name and size."""
    from polariseq import _checks, _compare

    if batch_key is None:
        return np.zeros(adata.n_obs, dtype=np.uint32), ["all"], np.array([adata.n_obs])
    _checks.groups_column(adata, batch_key, what="highly_variable_genes", arg="batch_key")
    cat = _compare.categorical(adata.obs[batch_key])
    codes = np.asarray(cat.codes, dtype=np.int64)
    if (codes < 0).any():
        raise ValueError(f"highly_variable_genes: obs[{batch_key!r}] is missing for "
                         f"{int((codes < 0).sum()):,} cells; give every cell a batch")
    present, inv, sizes = np.unique(codes, return_inverse=True, return_counts=True)
    return inv.astype(np.uint32), [str(cat.categories[c]) for c in present], sizes


def _check_residual_args(what: str, theta: float, clip: float | None) -> None:
    if not theta > 0:
        raise ValueError(f"{what}: theta must be above 0, not {theta}")
    if clip is not None and not clip >= 0:
        raise ValueError(f"{what}: clip must be 0 or more, or None, not {clip}")


def _refuse_residuals(adata: Any, what: str) -> None:
    if "pearson_residuals_normalization" in adata.uns:
        raise ValueError(f"{what} needs counts, and this matrix holds Pearson residuals, which are already "
                         "normalized: go straight to ps.pp.pca")


def _warn_not_counts(what: str) -> None:
    import warnings

    warnings.warn(f"{what} expects raw counts, but the matrix holds values that are not "
                  "non-negative integers", stacklevel=3)


def _check_dense_fits(n_cells: int, n_genes: int, what: str) -> None:
    """Refuse a dense float32 matrix larger than the budget, and warn when the
    copies PCA makes of it are predicted to exceed the budget."""
    import warnings

    b = budget()
    need = n_cells * n_genes * 4
    size = f"a dense {n_cells:,} x {n_genes:,} matrix of {need / 1e9:.1f} GB"
    advice = ('Select genes first: ps.pp.highly_variable_genes(adata, n_top_genes=2000, '
              'flavor="pearson_residuals", subset=True).')
    if need > b.ram_bytes:
        raise MemoryError(f"{what} would build {size}, above the {b.ram_gb:.1f} GB budget. {advice}")
    if 3 * need > b.ram_bytes:
        warnings.warn(f"{what} builds {size}; PCA on it needs about three times that, above the "
                      f"{b.ram_gb:.1f} GB budget. {advice}", BudgetWarning, stacklevel=3)


def _hvg_pearson(adata: Any, n_top_genes: int, batch_key: str | None, theta: float,
                 clip: float | None) -> np.ndarray:
    """Selection by Pearson residual variance from the raw counts; writes Scanpy's
    columns and returns the mask."""
    from polariseq import _compare
    from polariseq._polariseq import hvg_pearson_residuals

    batch, names, _ = _hvg_batches(adata, batch_key)
    try:
        src = _compare.raw_counts(adata)
    except ValueError as e:
        raise ValueError("highly_variable_genes(flavor='pearson_residuals') needs the raw counts, and "
                         "this matrix is normalized with no file to read them from: read the data "
                         "with ps.read_h5ad, or select genes before normalizing") from e
    r = hvg_pearson_residuals(src["source"], _compare._per_source_row(src, batch), len(names),
                              n_top_genes, theta=theta,
                              clip=None if clip is None else float(clip), **_compare._file_args(src))
    if not r["integers"]:
        _warn_not_counts("highly_variable_genes(flavor='pearson_residuals')")
    mask = np.asarray(r["mask"], dtype=bool)
    nbatches = np.asarray(r["highly_variable_nbatches"], dtype=np.int64)
    adata.var["means"] = np.asarray(r["means"])
    adata.var["variances"] = np.asarray(r["variances"])
    adata.var["residual_variances"] = np.asarray(r["residual_variances"])
    adata.var["highly_variable_rank"] = np.asarray(r["highly_variable_rank"], dtype=np.float32)
    if batch_key is not None:
        adata.var["highly_variable_nbatches"] = nbatches
        adata.var["highly_variable_intersection"] = nbatches == len(names)
    adata.var["highly_variable"] = mask
    adata.uns["hvg"] = {"flavor": "pearson_residuals", "n_top_genes": int(r["n_hvg"]), "theta": theta,
                        "clip": None if clip is None else float(clip), "batch_key": batch_key}
    return mask


def _add_included(adata: Any, X: Any, hvg_mask: np.ndarray, forced: np.ndarray,
                  floor: int) -> np.ndarray:
    """The ranking's genes with the genes asked for added; records which, and
    warns about any detected in too few cells to carry much signal."""
    import warnings

    names = [str(adata.var_names[i]) for i in forced]
    added = [n for n, i in zip(names, forced, strict=True) if not hvg_mask[i]]
    mask = hvg_mask.copy()
    mask[forced] = True
    included = np.zeros(mask.size, dtype=bool)
    included[forced] = True
    adata.var["highly_variable"] = mask
    adata.var["included"] = included
    adata.uns["hvg"].update(include=names, include_added=added, n_selected=int(mask.sum()))
    # How many cells express each gene asked for: from the gene filter when it ran, else counted.
    if "n_cells" in adata.var:
        cells = np.asarray(adata.var["n_cells"])[forced]
    elif _is_sparse(X):
        cells = np.bincount(np.asarray(X[:, forced].indices, dtype=np.int64), minlength=forced.size)
    else:
        cells = None
    if cells is not None:
        low_at = floor if floor > 0 else int(0.01 * adata.n_obs)
        low = [f"{n} ({int(c):,} cells, {c / max(adata.n_obs, 1):.2%})"
               for n, c in zip(names, cells, strict=True) if c <= low_at]
        if low:
            warnings.warn(f"include: detected in {low_at:,} cells or fewer, so they carry little "
                          f"signal (kept as asked): {', '.join(low)}", stacklevel=3)
    return mask

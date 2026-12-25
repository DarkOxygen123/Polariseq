"""The ``ps.get`` namespace: tables taken out of an analysis."""

from __future__ import annotations

from typing import Any

from polariseq._anndata import AnnData, LazyAnnData
from polariseq._pp import _Preprocessing


class _Get:
    """The ``ps.get`` namespace: data taken out of an analysis."""

    def markers(self, adata: AnnData, n: int = 10, *, groups: list | None = None,
                wide: bool = False, min_logfoldchange: float | None = None,
                min_pct: float | None = None, max_pval_adj: float | None = None) -> Any:
        """The top marker genes of each cluster, as a table.

        Reads what ``tl.rank_genes_groups`` found. The long table has one row per cluster and gene;
        ``wide=True`` gives one column of gene names per cluster, the table to read when naming clusters.

        Args:
            adata: The analysis, after ``tl.rank_genes_groups``.
            n: Genes per cluster.
            groups: The clusters to include (default: all that were ranked).
            wide: One column of gene names per cluster.
            min_logfoldchange: Keep genes whose log2 fold change is at least this.
            min_pct: Keep genes expressed in at least this share of the cluster's cells.
            max_pval_adj: Keep genes whose adjusted p-value is at most this. The filters apply before
                the top ``n`` are taken, to the genes ``rank_genes_groups`` stored (its ``n_genes``).

        Returns:
            A ``pandas.DataFrame``: ``group``, ``rank``, ``gene``, ``score``, ``logfoldchange``,
            ``pval_adj`` and ``pct`` (the share of the cluster's cells expressing the gene); with
            ``wide=True``, one column of gene names per cluster.

        Examples:
            ```python
            ps.tl.rank_genes_groups(adata, groupby="leiden")
            ps.get.markers(adata, n=5, wide=True)
            ps.get.markers(adata, n=5, min_logfoldchange=1, min_pct=0.25)
            ```

        See also:
            ``ps.tl.rank_genes_groups``, ``ps.pl.dotplot``.
        """
        from polariseq._curation import markers
        return markers(adata, n, groups=groups, wide=wide, min_logfoldchange=min_logfoldchange,
                       min_pct=min_pct, max_pval_adj=max_pval_adj)

    def pseudobulk(self, adata: AnnData | LazyAnnData, sample_key: str, *,
                   groupby: str | None = None, condition_key: str | None = None,
                   min_cells: int = 0) -> AnnData:
        """Raw counts added up per replicate, and per cell type and condition.

        The table edgeR, DESeq2 or limma test: one row per combination of ``groupby``, ``condition_key``
        and ``sample_key`` with at least ``min_cells`` cells, the gene counts summed, and the number of
        cells in ``obs['n_cells']``. The raw counts are read wherever they are held, as in
        ``tl.compare_conditions``. Pass the result's ``to_anndata()`` to pydeseq2, or write its ``X`` for
        R.

        Args:
            adata: The analysis.
            sample_key: The ``obs`` column of the replicates (for example the donor).
            groupby: The ``obs`` column of the cell types (default: all cells as one group).
            condition_key: The ``obs`` column of the conditions, to keep them apart.
            min_cells: Combinations with fewer cells are left out.

        Returns:
            An analysis with one row per combination (``obs`` names its cell type, condition and
            replicate, and holds ``n_cells``), the summed counts in ``X`` and the genes in ``var_names``.

        Examples:
            ```python
            pb = ps.get.pseudobulk(adata, "donor", groupby="cell_type", condition_key="condition",
                                   min_cells=10)
            ```

        See also:
            ``ps.tl.compare_conditions``.
        """
        from polariseq._compare import pseudobulk as _pseudobulk

        adata = _Preprocessing._ensure_materialized(adata)
        return _pseudobulk(adata, sample_key, groupby=groupby, condition_key=condition_key,
                           min_cells=min_cells)

get = _Get()

"""The ``ps.tl`` namespace: tools on the neighbor graph and the clusters."""

from __future__ import annotations

import contextlib
from typing import Any

import numpy as np

from polariseq import _results, _trajectory
from polariseq._anndata import AnnData, LazyAnnData, _derived, _in_memory_only, _source_gene_names
from polariseq._matrix import _as_u32, _held_bytes, _is_disk, _is_sparse, _OnFile
from polariseq._polariseq import (
    SparseMatrix,
    fast_community,
    fuzzy_connectivities,
    leiden_cluster,
    umap_embed,
    umap_kmeans_labels,
    umap_kmeans_start,
    umap_multilevel_layout,
)
from polariseq._pp import _Preprocessing
from polariseq._session import workflow as _workflow


class _Tools:
    """The ``ps.tl`` namespace: analysis tools."""

    def rank_genes_groups(
        self,
        adata: AnnData,
        groupby: str = "leiden",
        *,
        groups: list[str] | None = None,
        reference: str = "rest",
        n_genes: int = 50,
        method: str = "t-test",
        tie_correct: bool = False,
    ) -> None:
        """Find the marker genes of each group.

        Compares each group's cells with all other cells (``reference="rest"``) or with one group, gene by
        gene, and ranks the genes by the test statistic. Two tests are offered, both computed as Scanpy's
        ``rank_genes_groups`` computes them:

        - ``"t-test"``: Welch's t-test (Welch 1947), p-values from the t distribution with Welch's degrees
          of freedom.
        - ``"wilcoxon"``: the Wilcoxon rank-sum test (Mann and Whitney 1947), z-scores from the normal
          approximation. Ranks need every value of a gene at once, so on a matrix that stays on disk the
          values are streamed for a run of genes at a time.

        Log fold changes are ``log2`` of the ratio of the group means of ``expm1`` of the data. P-values
        are adjusted over all genes (Benjamini and Hochberg 1995).

        Writes ``uns['rank_genes_groups']`` (for each group, the top genes with their scores, log fold
        changes, p-values and the share of cells expressing them) and ``uns['rank_genes_groups_params']``.
        ``ps.get.markers`` turns it into a table. To compare conditions with donors as replicates, use
        ``compare_conditions``.

        Args:
            adata: The analysis, log-normalized.
            groupby: The ``obs`` column of the groups: clusters, or any labels.
            groups: The groups to rank (default: all but the reference). With ``reference="rest"`` the
                other groups still count as the rest.
            reference: ``"rest"``, or the group the others are compared with.
            n_genes: How many top genes to keep per group.
            method: ``"t-test"`` or ``"wilcoxon"``.
            tie_correct: For ``"wilcoxon"``, correct the variance for tied values, as Scanpy's
                ``tie_correct=True`` does.

        Examples:
            ```python
            ps.tl.rank_genes_groups(adata, groupby="leiden", method="wilcoxon")
            ps.get.markers(adata, n=5, min_logfoldchange=1)
            ps.pl.rank_genes_groups(adata, n_genes=8)
            ```

        See also:
            ``ps.get.markers`` gives the result as a table. ``ps.pl.rank_genes_groups`` plots the top genes
            of each group. ``ps.tl.compare_conditions`` compares conditions with donors as replicates.
        """
        from polariseq import _checks
        from polariseq._compare import categorical

        if method not in ("t-test", "wilcoxon"):
            raise ValueError(f"rank_genes_groups: method must be 't-test' or 'wilcoxon', not {method!r}")
        _checks.groups_column(adata, groupby, what="rank_genes_groups")
        cat = categorical(adata.obs[groupby])
        names = [str(c) for c in cat.categories]
        n_groups = len(names)
        codes = np.asarray(cat.codes, dtype=np.int64)
        if groups is not None:
            _checks.values_in(groups, names, what="rank_genes_groups groups", column=f"obs[{groupby!r}]")
        ref = None
        if reference != "rest":
            _checks.values_in([reference], names, what="rank_genes_groups reference",
                              column=f"obs[{groupby!r}]")
            ref = names.index(reference)
        wanted = {n for i, n in enumerate(names) if i != ref} if groups is None else set(map(str, groups))
        labels = np.where(codes >= 0, codes, n_groups)
        if ref is not None:
            # Against one group, the cells of groups not asked for take no part.
            use = np.array([n in wanted or i == ref for i, n in enumerate(names)] + [False])
            labels = np.where(use[labels], labels, n_groups)
        labels = labels.astype(np.uint32)
        options = {"method": method, "reference": ref, "tie_correct": tie_correct}

        src = adata.uns.get("disk_backed")
        if src is not None:
            result, var_names = self._rank_genes_groups_file(adata, labels, n_groups, src, options)
        else:
            _Preprocessing()._ensure_materialized(adata)
            var_names = list(adata.var_names) if adata.var_names else [f"gene_{i}" for i in range(adata.n_vars)]
            X = adata.X if (_is_sparse(adata.X) or _is_disk(adata.X)) else SparseMatrix.from_dense(
                np.ascontiguousarray(adata.X, dtype=np.float32))
            if _is_disk(X):
                result = X.rank_genes_groups(labels, n_groups, **options)
            else:
                from polariseq._polariseq import rank_genes_groups as _rgg
                result = _rgg(X, labels, n_groups, **options)
        result = {"groups": [dict(g, group_id=names[g["group_id"]]) for g in result["groups"]
                             if g["group_id"] < n_groups and names[g["group_id"]] in wanted
                             and g["group_id"] != ref]}
        self._store_rank_genes(adata, result, var_names, n_genes)
        params = {"groupby": groupby, "reference": reference, "method": method,
                  "corr_method": "benjamini-hochberg",
                  "n_tested": max((len(g["gene_indices"]) for g in result["groups"]), default=0)}
        if method == "wilcoxon":
            params["tie_correct"] = tie_correct
        adata.uns["rank_genes_groups_params"] = params

    @staticmethod
    def _rank_genes_groups_file(adata: AnnData, labels: np.ndarray, n_groups: int, src: dict,
                                options: dict) -> tuple[dict, list]:
        """``rank_genes_groups`` for a :func:`process_diskbacked` result.

        The matrix never entered memory, so it is streamed from the file, normalized and log-transformed
        as the analysis did, over the genes it kept; cells removed in quality control take no part. The
        test and the result are those of the in-memory function.
        """
        from polariseq._polariseq import rank_genes_groups_file

        full = np.full(int(src["n_obs_file"]), n_groups, dtype=np.uint32)  # n_groups: left out
        full[np.asarray(adata.obs["file_row"], dtype=np.int64)] = labels
        n_file = int(src["n_vars_file"])
        # Where this object's genes are in the file: all of it, unless genes were selected since.
        cols = adata.X.cols if isinstance(adata.X, _OnFile) else None
        keep = np.asarray(adata.var["kept"], dtype=bool) if "kept" in adata.var else None
        if cols is not None:
            keep = adata.X.kept
        result = rank_genes_groups_file(
            src["path"], full, n_groups, float(src["target_sum"]),
            None if keep is None or keep.all() else keep, **options,
        )
        if cols is not None:
            # The cells' totals are over the genes of the analysis; the test is over the selected ones.
            from polariseq._enrichment import _bh

            for g in result["groups"]:
                at = np.isin(g["gene_indices"], cols)
                for k in ("gene_indices", "scores", "logfoldchanges", "pvals", "pts"):
                    g[k] = np.asarray(g[k])[at]
                g["pvals_adj"] = _bh(g["pvals"])
        gene_names = adata.var.get("name")
        var_names = [f"gene_{i}" for i in range(n_file)]
        if gene_names is not None:
            for i, g in zip(range(n_file) if cols is None else cols, gene_names, strict=True):
                var_names[i] = str(g)
        return result, var_names

    @staticmethod
    def _store_rank_genes(adata: AnnData, result: dict, var_names: list, n_genes: int) -> None:
        """Store a ranking in ``uns['rank_genes_groups']``, Scanpy's layout."""
        uns_result = {}
        for g in result["groups"]:
            gid = g["group_id"]
            top_n = min(n_genes, len(g["gene_indices"]))
            gene_names = [var_names[i] for i in g["gene_indices"][:top_n]]
            uns_result[str(gid)] = {
                "names": gene_names,
                "scores": np.asarray(g["scores"][:top_n]),
                "logfoldchanges": np.asarray(g["logfoldchanges"][:top_n]),
                "pvals": np.asarray(g["pvals"][:top_n]),
                "pvals_adj": np.asarray(g["pvals_adj"][:top_n]),
                "pts": np.asarray(g["pts"][:top_n]),
            }
        adata.uns["rank_genes_groups"] = uns_result

    def compare_analyses(self, analyses: dict, key: str = "leiden", *, labels: str | None = None,
                         seeds: int = 0, n_markers: int = 20) -> Any:
        """Measure how far analyses of the same cells agree.

        For analyses made with different settings (``adata.from_counts``), compares their clusters on the
        cells they share, matched by name, with the adjusted Rand index (Hubert and Arabie 1985) and the
        normalized mutual information. With ``seeds``, each analysis's clustering is also rerun with other
        seeds, so a difference between settings can be told from the variation between runs. The
        analyses themselves are left as they were.

        Args:
            analyses: ``{name: analysis}``, two or more.
            key: The ``obs`` column of clusters in each.
            labels: An ``obs`` column of reference labels (for example published cell types) to score
                each analysis against.
            seeds: How many other seeds to rerun each analysis's Leiden clustering with.
            n_markers: How many top marker genes to compare between matched clusters, when both analyses
                ran ``rank_genes_groups`` on ``key``.

        Returns:
            The comparison: ``ari`` and ``nmi`` for every pair, ``n_clusters``, ``matches`` (which
            cluster became which) and ``crossing`` for each pair, and ``labels`` and ``noise`` when asked.
            Printing it shows a summary.

        Examples:
            ```python
            runs = {"hvg2000": a, "hvg3000": b}
            cmp = ps.tl.compare_analyses(runs, seeds=2)
            print(cmp)
            cmp.matches[("hvg2000", "hvg3000")]
            ```

        See also:
            ``ps.pl.compare_analyses`` draws the analyses' clusters side by side.
        """
        from polariseq._analyses import compare_analyses

        return compare_analyses(analyses, key, labels=labels, seeds=seeds, n_markers=n_markers)

    def compare_conditions(
        self,
        adata: AnnData | LazyAnnData,
        condition_key: str,
        reference: str,
        *,
        groupby: str | None = None,
        sample_key: str | None = None,
        conditions: list[str] | None = None,
        groups: list[str] | None = None,
        covariates: str | list[str] | None = None,
        min_cells: int = 10,
        key_added: str = "compare_conditions",
    ) -> Any:
        """Compare conditions within each cell type: which genes change, and by how much.

        With ``sample_key`` (recommended), the counts are added up per replicate (for example the donor),
        condition and cell type, and the sums are tested as bulk RNA-seq samples, the way edgeR and limma
        test them: the expression filter, TMM normalization and limma-trend. The replicates are the unit
        of evidence, so the p-values do not shrink as the number of cells grows. A donor measured under
        several conditions is compared with itself. The raw counts are read wherever they are: the matrix
        while it is still raw, the copy on disk, or the source files.

        Without ``sample_key``, each condition's cells are compared with the reference's by Welch's
        t-test. Cells from one donor are not independent, so these p-values overstate the evidence: use
        them to explore, and replicates to conclude.

        With ``covariates``, the model of each cell type also holds properties of the samples, such as
        sex, age or batch, so the conditions are compared at equal values of them. A numeric column
        enters as one number. A text, boolean or categorical column enters as groups, each compared
        with the first one present. Batches coded as integers are numbers to this function: make such a
        column categorical first. A covariate has one value per sample (replicate and condition). One
        that cannot change the answer in a cell type (the same in all its samples, or fixed for each
        donor in a paired design) is left out there. A cell type whose conditions change exactly
        together with a covariate or the replicates is not compared, and the warning says so.
        Covariates need ``sample_key``.

        Writes the table, a summary per cell type and the settings to ``uns[key_added]``.

        The method follows edgeR and limma (Robinson, McCarthy and Smyth 2010; Ritchie et al. 2015;
        Robinson and Oshlack 2010; Law et al. 2014; Phipson et al. 2016).

        Args:
            adata: The analysis, with the conditions, cell types and replicates in ``obs``.
            condition_key: The ``obs`` column of the conditions.
            reference: The condition the others are compared with.
            groupby: The ``obs`` column of the cell types (default: all cells as one group).
            sample_key: The ``obs`` column of the replicates.
            conditions: The conditions to compare (default: all but the reference).
            groups: The cell types to compare (default: all).
            covariates: An ``obs`` column, or a list of them, to adjust for.
            min_cells: With ``sample_key``, the fewest cells a replicate needs in a cell type to take
                part; without, the fewest cells each condition needs.
            key_added: Where in ``uns`` the results go.

        Returns:
            A ``pandas.DataFrame`` with one row per cell type, condition and gene, most significant
            first: ``log2_fold_change``, the mean expression on each side, the share of cells expressing
            the gene on each side, ``t``, ``p_value`` and ``adj_p_value`` (Benjamini-Hochberg, within each
            cell type and condition). With ``covariates``, ``log2_fold_change``, ``t`` and the p-values are
            adjusted for them, while the means and shares are those of the data, unadjusted.

        Examples:
            ```python
            res = ps.tl.compare_conditions(adata, "condition", "control",
                                           groupby="cell_type", sample_key="donor")
            ps.pl.volcano(res, "CD14+ Monocytes")

            adata.obs["batch"] = adata.obs["batch"].astype("category")
            res = ps.tl.compare_conditions(adata, "condition", "control", groupby="cell_type",
                                           sample_key="donor", covariates=["sex", "age", "batch"])
            ```

        See also:
            ``ps.tl.compare_proportions``, ``ps.get.pseudobulk``, ``ps.pl.volcano``,
            ``ps.pl.fold_changes``.
        """
        from polariseq._compare import compare_conditions as _compare_conditions

        adata = _Preprocessing._ensure_materialized(adata)
        return _compare_conditions(adata, condition_key, reference, groupby=groupby,
                                   sample_key=sample_key, conditions=conditions, groups=groups,
                                   covariates=covariates, min_cells=min_cells, key_added=key_added)

    def compare_proportions(
        self,
        adata: AnnData | LazyAnnData,
        condition_key: str,
        reference: str,
        groupby: str,
        sample_key: str,
        *,
        conditions: list[str] | None = None,
        covariates: str | list[str] | None = None,
        transform: str = "logit",
        key_added: str = "compare_proportions",
    ) -> Any:
        """Compare cell-type proportions between conditions, with replicates as the unit of evidence.

        For each sample (one replicate, for example a donor, under one condition) the share of its
        cells in each cell type is computed. Each cell type's transformed shares are then compared
        between conditions with a linear model, and the variances of the cell types are moderated
        together (empirical Bayes). A donor measured under several conditions is compared with itself.
        Only ``obs`` is read, so the matrix is never loaded.

        The steps are those of propeller (Phipson et al. 2022), with ordinary (not robust) empirical
        Bayes. Each condition is tested against the reference, where propeller tests more than two
        groups together (ANOVA). The results have not been compared with propeller's own package.
        The proportions of a sample add up to one: when one cell type expands, the shares of the others
        fall even if their numbers of cells do not.

        Writes the table and the settings to ``uns[key_added]``, with whether the design was paired
        (``paired``), the residual degrees of freedom (``df_residual``) and the degrees of freedom
        borrowed from the other cell types (``df_prior``).

        Args:
            adata: The analysis, with the conditions, cell types and replicates in ``obs``.
            condition_key: The ``obs`` column of the conditions.
            reference: The condition the others are compared with.
            groupby: The ``obs`` column of the cell types.
            sample_key: The ``obs`` column of the replicates.
            conditions: The conditions to compare (default: all but the reference).
            covariates: An ``obs`` column, or a list of them, to adjust for, as in
                ``compare_conditions``. Make integer batch codes categorical first.
            transform: ``"logit"`` (the log of the odds, after adding 0.5 to every count) or ``"asin"``
                (the arcsine of the square root of the share).
            key_added: Where in ``uns`` the results go.

        Returns:
            A ``pandas.DataFrame`` with one row per cell type and condition, most significant first
            within each condition: ``mean_proportion_reference`` and ``mean_proportion_condition`` (the
            average share over the samples, unadjusted), ``proportion_ratio`` (the second over the
            first), ``t``, ``p_value`` and ``adj_p_value`` (Benjamini-Hochberg, over the cell types of
            each condition). The sign of ``t`` says whether the share rose or fell, at equal values of
            the covariates.

        Examples:
            ```python
            res = ps.tl.compare_proportions(adata, "condition", "control",
                                            groupby="cell_type", sample_key="donor")
            res[res.adj_p_value < 0.05]
            ```

        See also:
            ``ps.tl.compare_conditions`` compares gene expression between conditions.
            ``ps.pl.stacked_bar`` draws them (``groupby`` the replicates, ``color_by`` the
            cell types).
        """
        from polariseq._compare import compare_proportions as _compare_proportions

        return _compare_proportions(adata, condition_key, reference, groupby, sample_key,
                                    conditions=conditions, covariates=covariates,
                                    transform=transform, key_added=key_added)

    def score_genes(
        self,
        adata: AnnData,
        gene_list: list[str],
        score_name: str | None = None,
        *,
        ctrl_size: int = 50,
        n_bins: int = 25,
        ctrl_as_ref: bool = True,
        seed: int = 0,
    ) -> None:
        """Score each cell for a gene set.

        A cell's score is its mean expression of the genes in ``gene_list`` minus its mean expression of
        control genes of similar average expression, as in Seurat's module score (Tirosh et al. 2016).
        All genes are ranked by their mean over cells and cut into ``n_bins`` bins of equal size. For
        each bin that holds a gene of the set, ``ctrl_size`` genes of that bin are drawn at random as
        controls. With the same arguments the scores equal those of ``scanpy.tl.score_genes``, which
        uses the same bins and the same random draws.

        Genes of the set that are not in the data are left out, with a warning. Runs in memory only.

        Writes the scores to ``obs[score_name]``.

        Args:
            adata: The analysis, log-normalized, in memory.
            gene_list: The genes of the set.
            score_name: The ``obs`` column of the scores (default: ``score_`` and the first gene's name).
            ctrl_size: Control genes drawn from each bin that holds a gene of the set.
            n_bins: Expression bins the genes are cut into.
            ctrl_as_ref: Whether genes of the set can be drawn and then dropped from the controls
                (Scanpy's default). With ``False`` they are left out before the draw, so each bin
                gives a full ``ctrl_size`` controls.
            seed: Random seed of the control genes.

        Examples:
            ```python
            ps.tl.score_genes(adata, ["IFI6", "ISG15", "MX1"], score_name="interferon")
            ps.pl.umap(adata, color="interferon")
            ```

        See also:
            ``ps.tl.auto_annotate``.
        """
        _in_memory_only(adata, "score_genes")
        if n_bins < 2:
            raise ValueError(f"score_genes: n_bins must be at least 2, got {n_bins}")
        if ctrl_size < 1:
            raise ValueError(f"score_genes: ctrl_size must be at least 1, got {ctrl_size}")
        pp = _Preprocessing()
        pp._ensure_materialized(adata)

        if score_name is None:
            score_name = f"score_{gene_list[0][:10]}"

        from polariseq import _checks

        var_names = list(adata.var_names) if adata.var_names else []
        known = set(var_names)
        found = [g for g in gene_list if g in known]
        if not found:  # the error names each gene and why it is missing
            _checks.gene_positions(var_names, gene_list, what="score_genes",
                                   source_names=_source_gene_names(adata))
        missing = [g for g in gene_list if g not in known]
        if missing:
            import warnings

            warnings.warn(f"score_genes: {len(missing)} of the {len(gene_list)} genes are not in "
                          f"the data and are left out of the score: {_checks.listing(missing)}",
                          stacklevel=2)
        gene_idx = np.unique([var_names.index(g) for g in found])

        def row_means(cols: np.ndarray) -> np.ndarray:
            if _is_sparse(adata.X):
                return np.asarray(adata.X[:, cols.tolist()].mean(axis=1), dtype=np.float64).ravel()
            return np.asarray(adata.X[:, cols], dtype=np.float64).mean(axis=1)

        if _is_sparse(adata.X):
            gene_avg = np.asarray(adata.X.mean(axis=0), dtype=np.float64).ravel()
        else:
            gene_avg = np.asarray(adata.X, dtype=np.float64).mean(axis=0)

        # Rank genes by mean expression and cut the ranks into equal bins (ties share the lower rank).
        import pandas as pd

        pool = np.flatnonzero(np.isfinite(gene_avg))
        n_items = max(1, int(np.round(len(pool) / (n_bins - 1))))
        cut = pd.Series(gene_avg[pool]).rank(method="min").to_numpy() // n_items
        in_set = np.isin(pool, gene_idx)

        # The same draws as scanpy: one legacy NumPy generator, one draw per bin in bin order.
        rng = np.random.RandomState(seed)
        controls: list[np.ndarray] = []
        for c in np.unique(cut[in_set]):
            candidates = pool[cut == c] if ctrl_as_ref else pool[(cut == c) & ~in_set]
            if ctrl_size < len(candidates):
                candidates = candidates[rng.choice(len(candidates), size=ctrl_size, replace=False)]
            if ctrl_as_ref:
                candidates = candidates[~np.isin(candidates, gene_idx)]
            controls.append(candidates)
        control_idx = np.unique(np.concatenate(controls)) if controls else np.empty(0, dtype=np.intp)
        if len(control_idx) == 0:
            raise RuntimeError("score_genes: no control genes in any expression bin; the data has too "
                               "few genes outside the set" + ("" if not ctrl_as_ref else
                               " (try ctrl_as_ref=False)"))

        adata.obs[score_name] = row_means(gene_idx) - row_means(control_idx)
        _derived(adata, score_name)

    def auto_annotate(
        self,
        adata: AnnData,
        groupby: str = "leiden",
        *,
        source: str | list[str] | tuple[str, ...] | None = ("curated", "hpa"),
        tissue: str | list[str] | None = None,
        species: str | None = None,
        markers: Any = None,
        max_markers: int | None = 30,
        margin: float = 0.05,
        key_added: str = "cell_type",
        unassigned: str = "unassigned",
        method: str | None = None,
    ) -> Any:
        """Name each cluster's cell type from marker genes, with a score.

        Every cell is scored for every cell type in the chosen marker databases, and each cluster takes
        the type its cells score highest for on average. The names are a first guess: check them against
        each cluster's marker genes (``ps.get.markers``, a dot plot). Give ``tissue`` when you know it; it
        removes look-alike types of other organs, such as liver macrophages for blood monocytes.

        How the scores are made, following ScType (Ianevski, Giri and Aittokallio 2022) and the Cell
        Marker Accordion (Busarello et al. 2025):

        1. Markers: the chosen sources' tables (``ps.marker_table`` shows them), narrowed to ``tissue``,
           plus your own ``markers``. Ribosomal, mitochondrial and dissociation-stress genes are left out.
           For mouse data, human markers are mapped to mouse genes.
        2. Weights: a marker counts more when many records name it and when few cell types share it.
           Each type keeps its ``max_markers`` best markers.
        3. Scores: each marker is standardized over all cells, using every gene of the source files, so
           markers outside the selected genes still count. A cell's score for a type adds up its
           markers and subtracts the genes the type should not express.
        4. Clusters: a cluster stays ``unassigned`` when its best score is not above zero or fewer than a
           quarter of its cells support it. When the runner-up is within ``margin`` of the best, the
           cluster takes their nearest shared Cell Ontology type ("T cell" for two kinds of T cell).
        5. Cells: every cell also gets its own best type, so a small population hidden inside a larger
           cluster shows in the table's ``also`` column.

        On published labels (PBMC 3k, Kang et al. 2018, the Cao et al. 2020 fetal atlas organ by organ),
        the default named 73% of cells in the right lineage on average, 77% with ``tissue``, and 80%
        with the Accordion added.

        Marker sources (``source=``, one or a list; types are merged by Cell Ontology term):

        - ``"curated"``: a short list of canonical markers for about 40 types, with the blood subtypes.
        - ``"hpa"``: the Human Protein Atlas single cell types, 154 types in 31 tissues.
        - ``("curated", "hpa")``: both, the default, shipped with Polariseq.
        - ``"msigdb_c8"``: MSigDB C8 cell type signatures from 22 single-cell studies.
        - ``"accordion"``, ``"cellmarker"``, ``"panglaodb"``, ``"sctype"``: downloaded once on first use
          (their terms do not allow shipping them). ``"accordion"`` needs ``pyreadr``, ``"cellmarker"``
          and ``"sctype"`` need ``openpyxl`` (both: ``pip install 'polariseq[markers]'``).
        - ``"celltypist"``: CellTypist's trained models in place of markers (needs ``celltypist``).

        Writes the names to ``obs[key_added]``, with ``_ontology_id``, ``_score``, ``_cell`` (each cell's
        own best type) and ``_cell_score`` beside it, and the details to ``uns['annotation']``.

        Args:
            adata: The analysis, clustered.
            groupby: The ``obs`` column of the clusters.
            source: The marker source or sources above. ``None`` with ``markers``: only your markers.
            tissue: Keep this tissue's types, a name or a list: ``"immune"``, ``"brain"``, ``"lung"``,
                ``"liver"``, ``"kidney"``, ``"heart"``, ``"gut"``, ... (``ps.marker_table`` lists them).
                Immune types and types found in many tissues are kept with any tissue.
            species: ``"human"`` or ``"mouse"``; ``None`` guesses from the gene names.
            markers: Your own markers: ``{"type": ["GENE", ...]}``,
                ``{"type": {"positive": [...], "negative": [...]}}``, a table with ``cell_type`` and
                ``gene`` columns, or a ``.gmt``, ``.csv`` or ``.tsv`` file.
            max_markers: How many of its best markers each type keeps (``None``: all).
            margin: How close, as a fraction, the runner-up must score for the shared parent type to be
                used (0: never).
            key_added: The ``obs`` column of the names.
            unassigned: The name given to clusters and cells no type fits.
            method: The earlier name of ``source``.

        Returns:
            One row per cluster: ``cell_type``, ``ontology_id``, ``score``, ``runner_up`` and its score,
            ``support`` (the share of the cluster's cells scoring above zero for the type), ``note`` and
            ``also`` (groups of cells scoring highest for another type).

        Examples:
            ```python
            table = ps.tl.auto_annotate(adata, "leiden", tissue="immune")
            ps.pl.umap(adata, color="cell_type")
            ```

        See also:
            ``ps.marker_table``, ``ps.tl.annotate``, ``ps.get.markers``.
        """
        from polariseq import _annotate

        if method is not None:
            source = {"markers": "curated"}.get(method, method)
        if source == "celltypist":
            self._annotate_celltypist(adata, tissue if isinstance(tissue, str) else None)
            return None
        adata = _Preprocessing._ensure_materialized(adata)
        return _annotate.auto_annotate(adata, groupby, source=source, tissue=tissue,
                                       species=species, markers=markers, max_markers=max_markers,
                                       margin=margin, key_added=key_added, unassigned=unassigned)

    def _annotate_celltypist(
        self,
        adata: AnnData,
        tissue: str | None = None,
    ) -> None:
        """Annotate using CellTypist (requires celltypist package)."""
        try:
            import celltypist
        except ImportError:
            raise ImportError(
                "CellTypist requires: pip install celltypist"
            ) from None

        _in_memory_only(adata, "CellTypist annotation")
        pp = _Preprocessing()
        pp._ensure_materialized(adata)

        # Convert our AnnData to a real anndata.AnnData for CellTypist.
        import anndata as ad
        import pandas as pd

        obs_index = adata.obs_names or [f"cell_{i}" for i in range(adata.n_obs)]
        var_index = adata.var_names or [f"gene_{i}" for i in range(adata.n_vars)]
        obs_df = pd.DataFrame(adata.obs, index=obs_index)
        var_df = pd.DataFrame(adata.var, index=var_index)
        X = adata.X.to_scipy() if _is_sparse(adata.X) else adata.X
        real_adata = ad.AnnData(X=X, obs=obs_df, var=var_df)

        # Select model based on tissue.
        model_map = {
            "immune": "Immune_All_Low.pkl",
            "pbmc": "Immune_All_Low.pkl",
            "blood": "Immune_All_Low.pkl",
            "brain": "Adult_Human_MTG.pkl",
            "heart": "Healthy_Adult_Heart.pkl",
            "lung": "Human_Lung_Atlas.pkl",
            "gut": "Cells_Intestinal_Tract.pkl",
            "skin": "Adult_Human_Skin.pkl",
            "liver": "Healthy_Human_Liver.pkl",
            "pancreas": "Adult_Human_PancreaticIslet.pkl",
        }
        model_name = model_map.get(tissue.lower() if tissue else "", "Immune_All_Low.pkl")

        # Run annotation.
        predictions = celltypist.annotate(
            real_adata, model=model_name, majority_voting=True
        )
        predictions.to_adata(real_adata)

        # Copy results back to our AnnData.
        label_col = "majority_voting" if "majority_voting" in real_adata.obs else "predicted_labels"
        if label_col in real_adata.obs:
            adata.obs["cell_type"] = np.asarray(
                real_adata.obs[label_col].astype(str).values, dtype=object
            )
            _derived(adata, "cell_type")

        adata.uns["annotation"] = {
            "method": "celltypist",
            "model": model_name,
            "tissue": tissue,
        }

    def annotate(self, adata: AnnData, mapping: dict, groupby: str = "leiden", *,
                 key_added: str = "cell_type", unassigned: str | None = None) -> None:
        """Name clusters by hand.

        ``mapping`` maps clusters to names, ``{"0": "CD4 T cell", "4": "B cell"}``, or names to lists of
        clusters, ``{"B cell": ["4", "9"]}``. Clusters given the same name become one group, the simplest
        way to join clusters that are one cell type. A cluster left out of ``mapping`` keeps its own label,
        or takes ``unassigned`` when that is given. Writes the names to ``obs[key_added]``.

        Args:
            adata: The analysis, clustered.
            mapping: ``{cluster: name}`` or ``{name: [clusters]}``.
            groupby: The ``obs`` column the clusters come from.
            key_added: The ``obs`` column the names are written to.
            unassigned: The name of clusters left out of ``mapping`` (default: their own label).

        Examples:
            ```python
            ps.tl.annotate(adata, {"0": "CD4 T cell", "1": "CD14+ monocyte", "2": "B cell"})
            ps.pl.umap(adata, color="cell_type")
            ```

        See also:
            ``ps.tl.auto_annotate``, ``ps.tl.merge_clusters``, ``ps.tl.subcluster``.
        """
        from polariseq._curation import annotate
        annotate(adata, mapping, groupby, key_added=key_added, unassigned=unassigned)

    def merge_clusters(self, adata: AnnData, groups: list, groupby: str = "leiden", *,
                       key_added: str | None = None, names: list[str] | None = None) -> None:
        """Join clusters into one.

        Each inner list of ``groups`` becomes one cluster, named after its members joined by ``+``
        (``"3+7"``) or by the matching entry of ``names``; a single list is one group. Every other cluster
        keeps its label. Writes the result to ``obs[key_added]``, by default ``obs['<groupby>_curated']``,
        so the original clusters stay as they were.

        Args:
            adata: The analysis, clustered.
            groups: The clusters to join: a list of lists, or one list for a single group.
            groupby: The ``obs`` column the clusters come from.
            key_added: The ``obs`` column written (``groupby`` replaces the original).
            names: A name for each joined cluster.

        Examples:
            ```python
            ps.tl.merge_clusters(adata, [["3", "7"], ["10", "12"]])
            ps.pl.umap(adata, color="leiden_curated")
            ```

        See also:
            ``ps.tl.subcluster``, ``ps.tl.annotate``.
        """
        from polariseq._curation import merge_clusters
        merge_clusters(adata, groups, groupby, key_added=key_added, names=names)

    def subcluster(self, adata: AnnData, cluster: Any, groupby: str = "leiden", *,
                   resolution: float = 1.0, seed: int = 0, key_added: str | None = None) -> int:
        """Split one cluster into smaller ones.

        Runs Leiden on the neighbor graph between the cluster's cells only. Cluster ``"5"`` becomes
        ``"5.0"``, ``"5.1"`` and so on, largest first; every other cell keeps its cluster. Writes the result
        to ``obs[key_added]``, by default ``obs['<groupby>_curated']``, so the original clusters stay as
        they were. Only the graph is read, so it works the same out of core.

        Args:
            adata: The analysis, after ``pp.neighbors`` and clustering.
            cluster: The cluster to split.
            groupby: The ``obs`` column it belongs to.
            resolution: Leiden resolution within the cluster (higher: more parts).
            seed: Random seed.
            key_added: The ``obs`` column written (``groupby`` replaces the original).

        Returns:
            The number of parts.

        Examples:
            ```python
            ps.tl.subcluster(adata, "5", resolution=0.5)
            ps.pl.umap(adata, color="leiden_curated")
            ```

        See also:
            ``ps.tl.merge_clusters``, ``ps.tl.leiden``.
        """
        from polariseq._curation import subcluster
        return subcluster(adata, cluster, groupby, resolution=resolution, seed=seed, key_added=key_added)

    def paris(
        self,
        adata: AnnData,
        n_clusters: int | None = None,
        *,
        balanced: bool = False,
        min_size: int | None = None,
        max_size: int | None = None,
        max_distance_fc: float = 2.0,
        key_added: str = "paris",
        recompute: bool = False,
    ) -> None:
        """Build the tree of clusters with Paris, and cut it.

        Paris (Bonald et al. 2018) builds the whole hierarchy of the neighbor graph in one pass: a tree in
        which every cut is a clustering, from one cluster down to single cells. Coarse types and their
        subtypes are then cuts of the same tree, without clustering again. The tree matches
        scikit-network's ``Paris`` exactly.

        With ``n_clusters``, the tree is cut straight into that many clusters (or a few more where heights
        tie), numbered from 0 by decreasing size. With ``balanced=True``, it is cut as Scarf does
        (Dhapola et al. 2022), into clusters of at most ``max_size`` cells.

        Writes the tree to ``uns[key_added]['dendrogram']`` (in the layout of SciPy's ``linkage``), reused
        while the graph is unchanged, and the labels of a cut to ``obs[key_added]``.

        Args:
            adata: The analysis, after ``pp.neighbors``.
            n_clusters: Cut straight into this many clusters.
            balanced: Use Scarf's balanced cut.
            min_size: Balanced cut: the size above which two halves' heights are compared.
            max_size: Balanced cut: the largest cluster.
            max_distance_fc: Balanced cut: the largest ratio of heights at which two halves are joined.
            key_added: The ``obs`` and ``uns`` key.
            recompute: Rebuild the tree even when one is stored.

        Examples:
            ```python
            ps.tl.paris(adata, n_clusters=10)
            ps.tl.paris(adata, n_clusters=30, key_added="paris_fine")   # reuses the tree
            ```

        See also:
            ``ps.tl.leiden``.
        """
        from polariseq import _checks

        _checks.result(adata, "connectivities", what="paris", where="obsp",
                       made_by="ps.pp.neighbors")
        from polariseq._polariseq import (
            dendrogram_cut_balanced,
            dendrogram_cut_straight,
            paris_dendrogram,
        )

        conn = adata.obsp["connectivities"]
        if hasattr(conn, "has_canonical_format") and not conn.has_canonical_format:
            conn = conn.copy()
            conn.sum_duplicates()  # sorts rows too
        data = np.asarray(conn.data, dtype=np.float64)
        if data.size and not (np.all(data > 0) and np.all(np.isfinite(data))):
            raise ValueError("Paris needs positive, finite edge weights")
        graph = [int(adata.n_obs), int(data.size), float(np.sum(data))]
        stored = adata.uns.get(key_added) or {}
        if recompute or stored.get("graph") != graph or "dendrogram" not in stored:
            d = paris_dendrogram(_as_u32(conn.indptr), _as_u32(conn.indices), data, adata.n_obs)
            stored = {"dendrogram": d, "graph": graph}
            adata.uns[key_added] = stored
        d = stored["dendrogram"]
        if balanced:
            if min_size is None or max_size is None:
                raise ValueError("balanced=True needs min_size and max_size")
            labels = dendrogram_cut_balanced(d, int(max_size), int(min_size), float(max_distance_fc))
            adata.obs[key_added] = (labels - 1).astype(np.int32)
            _derived(adata, key_added)
            stored["cut"] = {"balanced": True, "min_size": int(min_size), "max_size": int(max_size),
                             "max_distance_fc": float(max_distance_fc)}
        elif n_clusters is not None:
            labels = dendrogram_cut_straight(d, int(n_clusters))
            adata.obs[key_added] = labels.astype(np.int32)
            _derived(adata, key_added)
            stored["cut"] = {"n_clusters": int(n_clusters)}
        if key_added in adata.obs:
            stored["n_clusters"] = int(np.asarray(adata.obs[key_added]).max()) + 1

    def diffmap(
        self,
        adata: AnnData,
        n_comps: int = 15,
        seed: int = 0,
    ) -> None:
        """Diffusion map of the neighbor graph (Coifman & Lafon 2006).

        The graph is ``obsp['connectivities']`` of ``pp.neighbors``. It is
        corrected for the density of the cells and made into a symmetric
        transition matrix, as Scanpy's ``diffmap`` does. The components are
        that matrix's eigenvectors of largest absolute eigenvalue, listed by
        decreasing eigenvalue.

        Each connected component of the graph has one eigenvalue 1, whose
        eigenvector is not a direction of change: the first column, or the first
        few when the graph is disconnected. Plots usually start from the next
        one.

        Writes ``obsm['X_diffmap']`` (cells by ``n_comps``, float32),
        ``uns['diffmap_evals']`` and ``uns['diffmap']``, the settings and a
        fingerprint of the graph used. Each eigenvector's entry of largest
        absolute value is positive, so signs can differ from Scanpy's. The
        result does not depend on the number of threads.

        Args:
            adata: The analysis, after ``pp.neighbors``.
            n_comps: Number of components, at least 2 and fewer than the cells.
            seed: Seed of the eigensolver's start vector.

        Raises:
            ValueError: If a cell has no neighbor, or ``n_comps`` does not fit.
            RuntimeError: If the eigensolver does not converge.

        Examples:
            ```python
            ps.tl.diffmap(adata)
            adata.obsm["X_diffmap"][:, 1:3]
            ```

        See also:
            ``ps.tl.dpt``, ``ps.pp.neighbors``.
        """
        _trajectory.diffmap(adata, n_comps=n_comps, seed=seed)

    def dpt(
        self,
        adata: AnnData,
        root: int | str | None = None,
        n_dcs: int = 10,
    ) -> None:
        """Diffusion pseudotime from a root cell (Haghverdi et al. 2016).

        The distance of each cell from the root over the first ``n_dcs``
        components of ``tl.diffmap``, divided by the largest, as Scanpy's
        ``dpt`` computes it. Components with eigenvalue below 0.9994 are
        weighted by ``eval / (1 - eval)``; the others are taken as they are.
        No branches are detected: this gives one pseudotime, not a split of the
        cells into trajectories.

        Cells in another connected component of the graph than the root get
        ``inf``, with a warning. Runs ``diffmap`` first when there is none, and
        again, with a warning, when the neighbor graph has changed since.

        Writes ``obs['dpt_pseudotime']``, ``uns['iroot']`` (the root's
        position) and ``uns['dpt']``.

        Args:
            adata: The analysis, after ``pp.neighbors``.
            root: The root cell, as a position or a name in ``obs_names``.
                ``None`` uses ``uns['iroot']``. It is a position: after taking a
                subset of the cells, give ``root`` again.
            n_dcs: Diffusion components to use, at least 2.

        Raises:
            ValueError: If no root is given and ``uns['iroot']`` is not set, or
                the components used do not vary around the root.

        Examples:
            ```python
            ps.tl.dpt(adata, root=0)
            ps.pl.umap(adata, color="dpt_pseudotime")
            ```

        See also:
            ``ps.tl.diffmap``, ``ps.tl.graph_pseudotime``.
        """
        _trajectory.dpt(adata, root=root, n_dcs=n_dcs)

    def paga(
        self,
        adata: AnnData,
        groupby: str = "leiden",
    ) -> None:
        """PAGA: which groups of cells are connected (Wolf et al. 2019).

        For two groups, the edges of the k-nearest-neighbor graph between them
        are compared with the number expected if edges fell at random. The
        connectivity is that ratio, at most 1. The tree keeps, for each
        connected set of groups, the links of largest connectivity that join
        it without a loop. This is PAGA's v1.2 model, Scanpy's default.

        Writes ``uns['paga']``: ``connectivities`` and ``connectivities_tree``
        (sparse, groups by groups), ``groups`` and ``groupby`` (the column) and
        ``cluster_sizes``; and ``uns[f'{groupby}_sizes']``, which Scanpy's plot
        reads. Text values are ordered as Scanpy orders them, numbers in
        numeric order, and a categorical column keeps its categories.

        Args:
            adata: The analysis, after ``pp.neighbors``.
            groupby: A column of ``obs`` holding categories, names or numbers.

        Raises:
            ValueError: If the column has missing values or fractions.

        Examples:
            ```python
            ps.tl.paga(adata, groupby="leiden")
            adata.uns["paga"]["connectivities"].toarray()
            ```

        See also:
            ``ps.tl.cluster_connectivity``, ``ps.tl.leiden``.
        """
        _trajectory.paga(adata, groupby=groupby)

    def graph_pseudotime(
        self,
        adata: AnnData,
        root: int | str,
    ) -> None:
        """Each cell's shortest-path distance from a root cell, over the graph.

        The paths run over the neighbor graph of ``pp.neighbors``, with its
        distances as edge lengths and every edge usable in both directions. The
        distances are divided by the largest, so the root is at 0 and the
        farthest cell it reaches at 1; cells it cannot reach get ``inf``. This
        is a graph distance. Diffusion pseudotime is ``tl.dpt``.

        Writes ``obs['graph_pseudotime']``, and ``uns['graph_pseudotime']`` with
        the root and the number of cells reached.

        Args:
            adata: The analysis, after ``pp.neighbors``.
            root: The root cell, as a position or a name in ``obs_names``.

        Examples:
            ```python
            ps.tl.graph_pseudotime(adata, root=0)
            ps.pl.umap(adata, color="graph_pseudotime")
            ```

        See also:
            ``ps.tl.dpt``.
        """
        _trajectory.graph_pseudotime(adata, root=root)

    def cluster_connectivity(
        self,
        adata: AnnData,
        groupby: str = "leiden",
    ) -> None:
        """Edges of the neighbor graph between each pair of clusters, per cell.

        For two clusters, the number of neighbor-graph edges between them,
        counted in both directions, divided by the number of cells in the two;
        the diagonal is 1. It does not allow for how many edges chance would
        give. ``tl.paga`` does.

        Writes ``uns['cluster_connectivity']``: ``connectivities`` (clusters by
        clusters), ``cluster_sizes`` and ``groupby``.

        Args:
            adata: The analysis, after ``pp.neighbors``.
            groupby: The ``obs`` column of numbered clusters, as ``tl.leiden``
                writes it.

        Examples:
            ```python
            ps.tl.cluster_connectivity(adata, groupby="leiden")
            adata.uns["cluster_connectivity"]["connectivities"]
            ```

        See also:
            ``ps.tl.paga``.
        """
        _trajectory.cluster_connectivity(adata, groupby=groupby)

    def umap(
        self,
        adata: AnnData,
        *,
        min_dist: float | None = None,
        spread: float = 1.0,
        n_epochs: int = 0,
        seed: int = 42,
        deterministic: bool = False,
        init: str | np.ndarray | None = None,
        init_smooth: int = 30,
    ) -> None:
        """Lay the cells out in two dimensions with UMAP.

        Places the cells so that neighbors in the graph of ``pp.neighbors`` stay close (McInnes, Healy and
        Melville 2018). The layout runs on all threads and differs slightly from run to run, as
        umap-learn's does; ``deterministic=True`` runs it on one thread for the same layout every time.

        By default the layout starts from Polariseq's multilevel spectral start: similar cells are grouped,
        the standard spectral start is computed for the much smaller graph of groups, and each cell starts
        at its group's position, smoothed over the full graph. This is fast for millions of cells and keeps
        the large-scale structure.

        Writes ``obsm['X_umap']`` and ``uns['umap']``.

        Args:
            adata: The analysis, after ``pp.neighbors``.
            min_dist: How tightly points may pack (default 0.5 in the ``'polariseq'`` workflow, 0.1 in
                ``'scanpy'``).
            spread: The scale of the layout.
            n_epochs: Optimization rounds (0: 500 up to 10,000 cells, otherwise 100 in the
                ``'polariseq'`` workflow and 200 in ``'scanpy'``).
            seed: Random seed.
            deterministic: Run on one thread, giving the same layout every time.
            init: Where the cells start: ``'multilevel'`` (the default in the ``'polariseq'``
                workflow), ``'spectral'`` (the exact spectral start, the default in ``'scanpy'``),
                ``'leiden'`` (the multilevel start through the Leiden clusters), ``'kmeans'`` (Scarf's
                start), ``'pca'`` (the first two principal components), ``'random'``, or an array with
                two columns.
            init_smooth: Smoothing steps of the multilevel starts.

        Examples:
            ```python
            ps.tl.umap(adata)
            ps.pl.umap(adata, color="leiden")
            ```

        See also:
            ``ps.pl.umap`` draws the layout. ``ps.pp.neighbors`` builds the graph it is computed from.
        """
        polariseq_defaults = _workflow() == "polariseq"
        if init is None:
            init = "multilevel" if polariseq_defaults else "spectral"
        if min_dist is None:
            min_dist = 0.5 if polariseq_defaults else 0.1
        if n_epochs == 0 and polariseq_defaults and adata.n_obs > 10_000:
            n_epochs = 100
        # The graph `pp.neighbors` stored, read in place: its connectivities
        # (the fuzzy set itself, as Scanpy lays out), else its distances.
        use_conn = "connectivities" in adata.obsp
        if not use_conn and "distances" not in adata.obsp:
            from polariseq import _checks

            _checks.graph(adata, what="umap")
        graph = adata.obsp["connectivities" if use_conn else "distances"]
        if use_conn and hasattr(graph, "has_sorted_indices") and not graph.has_sorted_indices:
            graph.sort_indices()  # the core expects rows sorted by column
        # The graph is read into memory when it fits beside the layout's
        # working memory, else in place (`_results.graph_inputs`); the layout itself is built in memory (its
        # SGD writes cells in random order) and written to its file at the end.
        from polariseq.planning import umap_working_bytes

        (g_ip, g_ix, g_d), inputs, cache = _results.graph_inputs(
            [graph.indptr, graph.indices, graph.data], _held_bytes(adata),
            umap_working_bytes(int(graph.nnz), adata.n_obs))
        out = _results.new(adata, "umap", "X_umap", (adata.n_obs, 2), np.float32)
        layout = np.zeros(out.shape, np.float32) if isinstance(out, np.memmap) else out
        with cache:
            self._umap_layout(adata, layout, g_ip, g_ix, g_d, use_conn, init, init_smooth,
                              min_dist, spread, n_epochs, seed, deterministic)
        if layout is not out:
            out[...] = layout
        adata.obsm["X_umap"] = _results.view(out)
        adata.uns["umap"] = {"min_dist": min_dist, "spread": spread, "inputs": inputs}

    def _umap_layout(self, adata, out, g_ip, g_ix, g_d, use_conn, init, init_smooth,
                     min_dist, spread, n_epochs, seed, deterministic) -> None:
        """The start and the SGD of :meth:`umap`, into ``out``."""
        mode = init if isinstance(init, str) else "given"
        if isinstance(init, str) and init in ("pca", "kmeans"):
            if "X_pca" not in adata.obsm:
                raise KeyError(f"init={init!r} needs obsm['X_pca']; run ps.pp.pca() first")
            if init == "pca":
                start = np.asarray(adata.obsm["X_pca"][:, :2], dtype=np.float64)
            else:
                pcs = np.ascontiguousarray(adata.obsm["X_pca"], dtype=np.float32)
                start = np.asarray(umap_kmeans_start(pcs, 1000, int(seed)), dtype=np.float64)
                del pcs
            mode = "given"
        elif isinstance(init, str) and init in ("multilevel", "leiden"):
            if use_conn:
                c_ip, c_ix, c_d = _as_u32(g_ip), _as_u32(g_ix), np.asarray(g_d, np.float32)
            else:
                fz = fuzzy_connectivities(_as_u32(g_ip), _as_u32(g_ix),
                                          np.asarray(g_d, dtype=np.float32), adata.n_obs)
                c_ip, c_ix, c_d = fz["indptr"], fz["indices"], fz["data"]
            if init == "leiden":
                if "leiden" not in adata.obs:
                    raise KeyError("init='leiden' needs obs['leiden']; run ps.tl.leiden() first")
                cats, codes = np.unique(np.asarray(adata.obs["leiden"]), return_inverse=True)
                labels, n_groups = codes.astype(np.uint32), len(cats)
            else:
                if "X_pca" not in adata.obsm:
                    raise KeyError("init='multilevel' needs obsm['X_pca']; run ps.pp.pca() first")
                pcs = np.ascontiguousarray(adata.obsm["X_pca"], dtype=np.float32)
                # about 20 cells per group, 50 to 1,000 groups: 500 or more groups brought the start within
                # 5% of the eigenvectors' energy on every graph measured
                n_want = int(min(1000, max(50, adata.n_obs // 20)))
                labels = np.asarray(umap_kmeans_labels(pcs, n_want, int(seed)), dtype=np.uint32)
                n_groups = int(labels.max()) + 1
                del pcs
            start = np.asarray(umap_multilevel_layout(c_ip, c_ix, c_d, adata.n_obs, labels, n_groups,
                                                      int(init_smooth)), dtype=np.float64)
            mode = "given"
        elif not isinstance(init, str):
            start = np.asarray(init, dtype=np.float64)
            if start.shape != (adata.n_obs, 2):
                raise ValueError(f"init must be n_obs × 2, not {start.shape}")
        elif init not in ("spectral", "random"):
            raise ValueError("init must be 'spectral', 'random', 'pca', 'kmeans', 'multilevel', 'leiden' "
                             f"or an array, not {init!r}")
        if mode == "given":
            lo, hi = start.min(axis=0), start.max(axis=0)
            out[:] = 10.0 * (start - lo) / np.where(hi > lo, hi - lo, 1.0)
        umap_embed(
            _as_u32(g_ip),
            _as_u32(g_ix),
            np.asarray(g_d, dtype=np.float32),
            adata.n_obs,
            min_dist,
            spread,
            n_epochs,
            seed,
            deterministic,
            connectivities=use_conn,
            out=out,
            init=mode,
        )

    def leiden(
        self,
        adata: AnnData,
        resolution: float = 1.0,
        *,
        seed: int = 0,
        key_added: str = "leiden",
        method: str = "auto",
    ) -> None:
        """Cluster the cells with the Leiden algorithm.

        Groups cells that are densely connected in the neighbor graph of ``pp.neighbors``
        (``obsp['connectivities']``). Raise ``resolution`` for more, smaller clusters; lower it for fewer,
        larger ones. The same graph and seed always give the same clusters, at any number of threads.

        Writes the cluster numbers to ``obs[key_added]`` and the run's details to ``uns['leiden']``: the
        number of clusters (``n_communities``), the modularity of the clustering (``quality``), the
        resolution and the method.

        The algorithm is Leiden (Traag et al. 2019), as the authors' CWTS implementation runs it.
        ``method='fast'`` runs the earlier Louvain method (Blondel et al. 2008) on the same graph, and
        ``method='igraph'`` runs igraph's Leiden, which needs the ``python-igraph`` package.

        Args:
            adata: The analysis, after ``pp.neighbors``.
            resolution: Higher gives more, smaller clusters; lower gives fewer, larger ones.
            seed: Random seed; the same seed gives the same clusters.
            key_added: The ``obs`` column the cluster numbers are written to.
            method: ``'auto'`` (Leiden), ``'fast'`` (Louvain) or ``'igraph'`` (igraph's Leiden).

        Examples:
            ```python
            ps.pp.neighbors(adata, n_neighbors=15)
            ps.tl.leiden(adata, resolution=1.0)
            ps.pl.umap(adata, color="leiden")
            ```

        See also:
            ``ps.tl.subcluster``, ``ps.tl.paris``, ``ps.tl.compare_analyses``.
        """
        # The graph every method runs on: the symmetrised fuzzy
        # connectivities (scanpy semantics; the graph UMAP shares), used as
        # given. Same weights for ours, fast, and igraph, so quality numbers
        # are comparable across implementations. The arrays are handed over
        # as views, not copies: at 4M cells the graph is ~1 GB, and each
        # `astype` here used to duplicate it.
        from polariseq import _checks

        _checks.graph(adata, what="leiden")
        if "connectivities" in adata.obsp:
            conn = adata.obsp["connectivities"]
            if hasattr(conn, "has_sorted_indices") and not conn.has_sorted_indices:
                conn.sort_indices()  # in place; the core expects sorted rows
            # Read into memory when it fits beside Leiden's working memory,
            # else in place (`_results.graph_inputs`).
            from polariseq.planning import leiden_working_bytes

            (c_indptr, c_indices, c_data), inputs, cache = _results.graph_inputs(
                [conn.indptr, conn.indices, conn.data], _held_bytes(adata),
                leiden_working_bytes(int(conn.nnz)))
            c_indptr, c_indices = _as_u32(c_indptr), _as_u32(c_indices)
            c_data = np.asarray(c_data, dtype=np.float32)
        else:
            dist = adata.obsp["distances"]
            conn = fuzzy_connectivities(_as_u32(dist.indptr), _as_u32(dist.indices),
                                        np.asarray(dist.data, dtype=np.float32), adata.n_obs)
            c_indptr = conn["indptr"]
            c_indices = conn["indices"]
            c_data = conn["data"]
            inputs, cache = "memory", contextlib.nullcontext()

        if method == "igraph":
            # Optional backend delegating to the C igraph library (requires
            # python-igraph). Measured on real atlases: igraph's Leiden is the
            # strongest mid-scale reference implementation, so it is offered
            # as an explicit choice rather than a silent default.
            try:
                import igraph as _ig
            except ImportError as e:  # pragma: no cover
                raise ImportError(
                    "method='igraph' requires the python-igraph package "
                    "(pip install igraph)"
                ) from e
            n = adata.n_obs
            rows = np.repeat(
                np.arange(n, dtype=np.int64), np.diff(c_indptr.astype(np.int64))
            )
            cols = c_indices.astype(np.int64)
            mask = cols > rows  # dedupe symmetric storage
            g = _ig.Graph(
                n=n,
                edges=list(zip(rows[mask].tolist(), cols[mask].tolist(), strict=True)),
                directed=False,
            )
            g.es["weight"] = c_data[mask].astype(float).tolist()
            # igraph draws from Python's `random` module unless given its own
            # generator; without one the result depends on whatever ran before.
            import random as _random
            _ig.set_random_number_generator(_random.Random(seed))
            try:
                part = g.community_leiden(
                    weights="weight", resolution=resolution, n_iterations=2,
                    objective_function="modularity",
                )
            finally:
                _ig.set_random_number_generator(_random)
            labels = np.asarray(part.membership, dtype=np.int32)
            adata.obs[key_added] = labels
            _derived(adata, key_added)
            adata.uns["leiden"] = {
                "n_communities": int(len(part)),
                "quality": float(g.modularity(part.membership, weights="weight")),
                "resolution": resolution,
                "method": "igraph_leiden",
                "params": {"seed": seed, "key_added": key_added},
            }
            return

        # 'auto' is always Leiden (its modularity matches or exceeds
        # igraph's on every dataset measured; reproduce branch, benchmarks/relicence); 'fast'
        # (multi-level Louvain, same engine) stays available as an opt-in.
        use_fast = method == "fast"

        # c_indptr/c_indices/c_data: the fuzzy connectivity graph. An earlier
        # version passed the *distances* arrays here while the igraph branch
        # below used the connectivities -- so the default methods clustered a
        # different graph than documented, than igraph, and than UMAP shares.
        # It also happened to be pathologically slow on some inputs: on the
        # spill arm's heart_50k kNN graph, Leiden's local moves oscillated on
        # the unsymmetrised distance weights for minutes where the
        # connectivity graph clusters in ~2 s (found while running the
        # telemetry ladder; chapter 09).
        with cache:
            if use_fast:
                result = fast_community(c_indptr, c_indices, c_data, adata.n_obs, resolution, seed)
                algo = "fast_label_propagation"
            else:
                result = leiden_cluster(c_indptr, c_indices, c_data, adata.n_obs, resolution, seed)
                algo = "leiden"

        adata.obs[key_added] = result["labels"].astype(np.int32)
        _derived(adata, key_added)
        adata.uns["leiden"] = {
            "n_communities": int(result["n_communities"]),
            "quality": float(result["quality"]),
            "resolution": resolution,
            "method": algo,
            "n_edges": int(result["n_edges"]),
            "total_weight": float(result["total_weight"]),
            "params": {"seed": seed, "key_added": key_added},
            "inputs": inputs,
        }

    def gsea(self, data: Any, sets: Any = "hallmark", *, species: str | None = None,
             by: str | None = None, gene_column: str | None = None, min_size: int = 15,
             max_size: int = 500, exponent: float = 1.0, permutations: int = 1000,
             seed: int = 0) -> Any:
        """Which gene sets move up or down, from the ranking of every tested gene (GSEA).

        The genes are ranked by their test statistic, and each set is asked whether its genes gather at
        one end of the ranking (Subramanian et al. 2005). It needs no significance threshold, so give it
        every tested gene. The test treats genes as independent. Genes of one pathway are often
        co-expressed, so the p-values of such sets are too small. Read them as a ranking of pathways
        more than as error rates.

        Args:
            data: A table from ``ps.bulk.compare``, ``tl.compare_conditions``, ``ps.get.markers``,
                DESeq2, edgeR or limma, or an analysis after ``tl.rank_genes_groups`` run with
                ``n_genes=adata.n_vars``. Each comparison, cell type and condition, or group in it is
                tested apart.
            sets: ``"hallmark"``, the path of a GMT file, or a dict ``{name: genes}``.
            species: ``"human"`` or ``"mouse"``, for the Hallmark sets (default: told from the symbols).
            by: The column to rank by (default: ``t``, ``score`` or ``stat``). Higher means up.
            gene_column: The column of gene names (default: ``symbol``, else ``gene``, else the index of
                a DESeq2, edgeR or limma table). For an analysis, a column of ``adata.var``.
            min_size: Skip sets with fewer genes than this among the ranked genes.
            max_size: Skip sets with more.
            exponent: The weight of the statistic in the running sum (0: ranks only).
            permutations: Random gene sets per set size, for the normalized score and the p-value.
                Smaller p-values than these can resolve are estimated by multilevel splitting.
            seed: The same seed gives the same result.

        Returns:
            A ``pandas.DataFrame``: the comparison's columns, then ``set``, ``size``, ``es``
            (enrichment score), ``nes`` (normalized, positive for up), ``p_value``, ``adj_p_value``
            (Benjamini-Hochberg within the comparison), ``log2err`` (the error of a multilevel
            p-value in log2 units) and ``leading_edge`` (the genes behind the score, joined by ``;``).
            ``.attrs`` records the settings, the sets and their version, the genes ranked and dropped,
            and the sets skipped by size.

        Examples:
            ```python
            res = ps.tl.gsea(table)
            res[res["adj_p_value"] < 0.05]
            ps.pl.enrichment(res)
            ps.pl.gsea_curve(table, "HALLMARK_INTERFERON_ALPHA_RESPONSE")
            ```

        See also:
            ``ps.tl.ora`` for a list of genes or a thresholded table. ``ps.pl.enrichment``,
            ``ps.pl.gsea_curve``.
        """
        from polariseq._enrichment import gsea

        return gsea(data, sets, species=species, by=by, gene_column=gene_column, min_size=min_size,
                    max_size=max_size, exponent=exponent, permutations=permutations, seed=seed)

    def ora(self, data: Any, sets: Any = "hallmark", *, species: str | None = None,
            direction: str = "both", max_adj_p: float = 0.05, min_abs_log2fc: float = 0.0,
            background: Any = None, gene_column: str | None = None, min_size: int = 5,
            max_size: int = 500) -> Any:
        """Which gene sets hold more of the significant genes than chance would (over-representation).

        The significant genes are compared with each set by the upper tail of the hypergeometric
        distribution. The background is the genes that were tested, not the genome. The test treats
        genes as independent. Genes of one pathway are often co-expressed, so the p-values of such sets
        are too small. Use ``tl.gsea`` when you have a statistic for every gene.

        Args:
            data: A table from ``ps.bulk.compare``, ``tl.compare_conditions``, ``ps.get.markers``,
                DESeq2, edgeR or limma, an analysis after ``tl.rank_genes_groups``, or a list of
                genes (which needs ``background``). Each comparison in a table is tested apart.
            sets: ``"hallmark"``, the path of a GMT file, or a dict ``{name: genes}``.
            species: ``"human"`` or ``"mouse"``, for the Hallmark sets (default: told from the symbols).
            direction: ``"both"`` (all significant genes together), ``"up"``, ``"down"``, or
                ``"separate"`` (up and down, each tested).
            max_adj_p: Genes with an adjusted p-value at most this are significant.
            min_abs_log2fc: And with an absolute log2 fold change of at least this.
            background: The genes that were tested (default: the genes of the table with an adjusted
                p-value). Needed for a list of genes and for a table already filtered.
            gene_column: The column of gene names, as in ``tl.gsea``.
            min_size: Skip sets with fewer genes than this in the background.
            max_size: Skip sets with more.

        Returns:
            A ``pandas.DataFrame``: the comparison's columns, ``direction`` (with ``"separate"``),
            ``set``, ``overlap``, ``size`` (set genes in the background), ``selected``,
            ``background``, ``fold_enrichment``, ``p_value``, ``adj_p_value`` (Benjamini-Hochberg
            within the comparison) and ``genes`` (the overlap, joined by ``;``).

        Examples:
            ```python
            ps.tl.ora(table, direction="separate")
            ps.tl.ora(adata, direction="up")
            ps.tl.ora(["STAT1", "IRF7", "ISG15", "MX1"], background=tested_genes)
            ```

        See also:
            ``ps.tl.gsea``, ``ps.pl.enrichment``.
        """
        from polariseq._enrichment import ora

        return ora(data, sets, species=species, direction=direction, max_adj_p=max_adj_p,
                   min_abs_log2fc=min_abs_log2fc, background=background, gene_column=gene_column,
                   min_size=min_size, max_size=max_size)

tl = _Tools()

"""Reading: files, saved analyses, marker tables and gene sets."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from polariseq._anndata import (
    AnnData,
    LazyAnnData,
    MergedLazyAnnData,
    _read_h5ad_eager,
    _tenx_dict_to_anndata,
)
from polariseq._inputs import (
    MAX_IN_MEMORY_VALUES,
    _sources,
    _too_large_for_memory,
    _warn_if_over_budget,
)
from polariseq._polariseq import read_10x_h5 as _read_10x_h5_raw
from polariseq._polariseq import read_10x_mtx as _read_10x_mtx_raw
from polariseq._polariseq import scan_h5ad
from polariseq._pp import pp


def read_10x_h5(path: str, *, lazy: bool = True) -> AnnData | LazyAnnData:
    """Open a 10x Genomics ``.h5`` file, as Cell Ranger writes it.

    The cells are named by their barcodes and the genes by their names; the gene ids (Ensembl) are in
    ``var['gene_ids']``. A file whose names cannot be read raises an error.

    10x files are analyzed in memory. To analyze one out of core, write it to an ``.h5ad`` file
    first (``ps.read_10x_h5(path).write_h5ad("data.h5ad")``) and open that.

    Args:
        path: The ``filtered_feature_bc_matrix.h5`` file.
        lazy: Read the matrix when a step first needs it (default); ``False`` reads it at once.

    Returns:
        The analysis: a ``LazyAnnData`` (default), or an ``AnnData`` with ``lazy=False``.

    Examples:
        ```python
        adata = ps.read_10x_h5("filtered_feature_bc_matrix.h5")
        ```

    See also:
        ``ps.read_10x_mtx``, ``ps.read_h5ad``.
    """
    from polariseq import _checks

    path = _checks.input_file(path, what="read_10x_h5", kind="h5")
    if lazy:
        return LazyAnnData(path, "10x_h5")
    result = _read_10x_h5_raw(path)
    return _tenx_dict_to_anndata(result)


def read_10x_mtx(dir: str, *, lazy: bool = True) -> AnnData | LazyAnnData:
    """Open a 10x Genomics matrix folder.

    The folder holds ``matrix.mtx``, ``barcodes.tsv`` and ``features.tsv`` (or ``genes.tsv``), plain
    or gzipped. The genes are named by their names; the gene ids (Ensembl) are in ``var['gene_ids']``.
    It is analyzed in memory.

    Args:
        dir: The folder.
        lazy: Read the matrix when a step first needs it (default); ``False`` reads it at once.

    Returns:
        The analysis: a ``LazyAnnData`` (default), or an ``AnnData`` with ``lazy=False``.

    Examples:
        ```python
        adata = ps.read_10x_mtx("filtered_gene_bc_matrices/hg19/")
        ```

    See also:
        ``ps.read_10x_h5``, ``ps.read_h5ad``.
    """
    from polariseq import _checks

    dir = _checks.input_file(dir, what="read_10x_mtx", kind="mtx")
    if lazy:
        return LazyAnnData(dir, "10x_mtx")
    result = _read_10x_mtx_raw(dir)
    return _tenx_dict_to_anndata(result)


def read_h5ad(path: str | list[str] | dict[str, str], *, sparse: bool = True,
              lazy: bool = True, mode: str = "auto", name: str | None = None,
              batch_key: str = "dataset",
              genes: str = "intersection",
              obs_columns: list[str] | None = None) -> AnnData | LazyAnnData:
    """Open an ``.h5ad`` file, or several files as one dataset.

    Opening reads only the file's description: its cells, genes and annotations. The matrix is read
    when a step first needs it. The planning step then chooses where the analysis runs from the size
    of the matrix and the budget: in memory when it fits, otherwise out of core, with the counts copied
    once to the project folder and read in blocks. ``adata.mode`` says which; the steps and their
    results are the same either way.

    Several files are analyzed as one dataset: their cells one after another over one set of genes,
    matched by name, each cell labelled with its file (the file name, or the dict's key) in
    ``obs[batch_key]``. The matrix is the one ``anndata.concat`` would build, without the files being
    merged first.

    Args:
        path: The ``.h5ad`` file; or several, as a list of paths or a dict from each dataset's label
            to its path.
        sparse: Keep a sparse matrix sparse (default); ``False`` reads it as a dense array.
        lazy: Read the matrix when a step first needs it (default); ``False`` reads it at once.
        mode: Where the analysis runs: ``"auto"`` (default) lets the planning step choose,
            ``"memory"`` or ``"out-of-core"`` fixes it.
        name: The dataset's folder in the project (default: the file name without its extension; for
            several files, their labels joined by ``+``).
        batch_key: For several files, the ``obs`` column of each cell's file.
        genes: For several files, the genes kept: ``"intersection"`` (default; the genes every file
            has, in the first file's order) or ``"union"`` (every gene, zero where a file lacks it),
            ordered as ``anndata.concat`` orders them.
        obs_columns: The file's cell annotations to read into ``obs`` (default: all of them). For
            several files, a column one file lacks is missing for its cells.

    Returns:
        The analysis: a ``LazyAnnData`` (default), or an ``AnnData`` with ``lazy=False``.

    Examples:
        ```python
        ps.project("my_analysis")
        adata = ps.read_h5ad("data.h5ad")
        adata = ps.read_h5ad({"control": "ctrl.h5ad", "treated": "stim.h5ad"},
                             batch_key="condition")
        ```

    See also:
        ``ps.plan``, ``ps.read_10x_h5``, ``ps.read_10x_mtx``, ``ps.load``.
    """
    from polariseq import _checks

    if not isinstance(path, (str, os.PathLike)):
        for _, p in _sources(path):
            _checks.input_file(p, what="read_h5ad")
        if not sparse:
            raise ValueError("several files are read into a sparse matrix: drop sparse=False")
        if not lazy and mode == "out-of-core":
            raise ValueError("an out-of-core analysis is lazy: drop lazy=False")
        merged = MergedLazyAnnData(_sources(path), batch_key=batch_key, genes=genes,
                                   mode=mode if lazy else "memory", name=name,
                                   obs_columns=obs_columns)
        if lazy:
            return merged
        out = AnnData(X=merged.X, obs=merged.obs, obs_names=merged.obs_names,
                      var_names=merged.var_names)
        out._source = merged._source
        out._xlog = []
        return out
    path = _checks.input_file(path, what="read_h5ad")
    if lazy:
        return LazyAnnData(path, "h5ad", mode=mode, name=name, obs_columns=obs_columns)
    if mode == "out-of-core":
        raise ValueError("an out-of-core analysis is lazy: drop lazy=False")
    shape = scan_h5ad(path)
    if shape["n_elements"] > MAX_IN_MEMORY_VALUES:
        raise ValueError(_too_large_for_memory(shape["n_elements"], path))
    _warn_if_over_budget(shape["n_obs"], shape["n_vars"], shape["n_elements"], path)
    return _read_h5ad_eager(path, sparse, obs_columns)


def load(project: str | os.PathLike, name: str, *, relink: dict[str, str] | None = None) -> Any:
    """Open an analysis saved with ``adata.save``, to continue where it stopped.

    Declares ``project`` the project folder, as ``project`` does, and returns the analysis as it was
    saved: its cells and genes, the matrix as the steps left it, and every annotation, embedding,
    graph and result. Loading is quick, because large results are read only when they are used.

    Args:
        project: The project folder the analysis was saved in.
        name: The saved analysis's name.
        relink: New places of source files that have moved, ``{old path: new path}``.

    Returns:
        The saved analysis, the same kind of object ``read_h5ad`` returns.

    Raises:
        SourceMovedError: A source file is no longer where it was; the message says where it was
            expected.

    Examples:
        ```python
        adata = ps.load("my_analysis", "clustered")
        ```

    See also:
        ``adata.save``, ``ps.project``.
    """
    from polariseq._state import load as _load

    return _load(project, name, relink=relink)


def marker_table(source: str | list[str] | tuple[str, ...] | None = ("curated", "hpa"), *,
                 tissue: str | list[str] | None = None,
                 species: str = "human", markers: Any = None) -> Any:
    """The marker genes ``tl.auto_annotate`` would score with, as a table.

    Use it to look at a source before using it, or to start a table of your own: filter it, add rows,
    and pass it back as ``markers=`` with ``source=None``.

    Args:
        source: A marker source or a list of them: ``"curated"``, ``"hpa"``, ``"msigdb_c8"``
            (shipped), ``"accordion"``, ``"cellmarker"``, ``"panglaodb"``, ``"sctype"`` (downloaded
            once on first use). ``None`` with ``markers``: only yours.
        tissue: Keep this tissue's types, a name or a list. Immune types and types found in many
            tissues are kept with any tissue. ``None``: all.
        species: ``"human"`` or ``"mouse"``; human-only sources are mapped to mouse genes.
        markers: Your own markers, in any form ``auto_annotate`` takes.

    Returns:
        A ``pandas.DataFrame`` with one row per marker: ``cell_type``, ``gene``, ``sign`` (+1
        expressed, -1 not expressed), ``evidence`` (how many records name it), ``strength`` (the
        source's own ranking value, 0 when it has none), ``tissue``, ``cl_id`` (the Cell Ontology
        term), ``species`` and ``source``.

    Examples:
        ```python
        table = ps.marker_table(tissue="immune")
        table[table["cell_type"] == "B cell"]
        ```

    See also:
        ``ps.tl.auto_annotate``.
    """
    from polariseq._markers import marker_table as _marker_table

    return _marker_table(source, tissue=tissue, species=species, markers=markers)


def gene_sets(source: Any = "hallmark", *, species: str = "human") -> dict[str, list[str]]:
    """Gene sets for ``tl.gsea`` and ``tl.ora``, as ``{set name: genes}``.

    Use it to look at the sets, to keep a few of them, or to read a GMT file. The 50 MSigDB
    Hallmark sets for human and mouse ship with Polariseq, so nothing is downloaded.

    Args:
        source: ``"hallmark"``, or the path of a ``.gmt`` or ``.gmt.gz`` file: one set per line, its
            name, a description and its genes, separated by tabs.
        species: ``"human"`` or ``"mouse"``, for ``"hallmark"``. A file is read as it is.

    Returns:
        A dict from set name to its list of genes.

    Examples:
        ```python
        sets = ps.gene_sets("hallmark", species="mouse")
        sorted(sets)[:3]
        immune = {name: genes for name, genes in sets.items() if "INTERFERON" in name}
        ```

    See also:
        ``ps.tl.gsea``, ``ps.tl.ora``.
    """
    from polariseq._enrichment import gene_sets as _gene_sets

    return _gene_sets(source, species=species)


def _read_any(path: str) -> AnnData | LazyAnnData:
    """Read any supported format, auto-detecting .h5ad vs 10x .h5 vs .mtx.

    Detection is cheap: extension first, then (for bare .h5) a lazy metadata
    scan that fails fast on the wrong format.
    """
    import os
    if os.path.isdir(path) or path.endswith(".mtx") or path.endswith(".mtx.gz"):
        return read_10x_mtx(path)
    if path.endswith(".h5ad"):
        return read_h5ad(path)
    try:
        return read_h5ad(path)  # lazy metadata scan — raises fast for 10x files
    except (RuntimeError, ValueError):
        return read_10x_h5(path)


def merge_datasets(
    paths: list[str],
    *,
    n_hvg: int = 2000,
    n_pcs: int = 50,
    batch_key: str = "dataset",
    seed: int = 42,
) -> AnnData:
    """Deprecated: use ``ps.read_h5ad([...])`` and ``ps.pp.harmony_integrate(adata, 'dataset')``.

    Each dataset is preprocessed (normalize, log1p, HVG, PCA) on its own and the
    PCA embeddings are concatenated. Each file gets its own PCA, so the joined
    embeddings lie in different bases and are not comparable across datasets.
    Kept so that existing scripts run; it warns when called.

    Args:
        paths: Dataset paths — any mix of .h5ad, 10x .h5, and MatrixMarket
            .mtx directories (auto-detected per file).
        n_hvg: Number of HVGs per dataset.
        n_pcs: Number of PCs per dataset.
        batch_key: Column name for the batch/study identifier.
        seed: Random seed.

    Returns:
        An :class:`AnnData` with merged PCA embeddings and batch labels.
    """
    import warnings

    warnings.warn(
        "merge_datasets is deprecated: it fits a separate PCA to each file, so the "
        "embeddings it joins lie in different bases. Read the files as one dataset, "
        "ps.read_h5ad([...]), and correct with ps.pp.harmony_integrate(adata, 'dataset').",
        DeprecationWarning, stacklevel=2)
    embeddings = []
    cell_types_all = []
    batch_labels_all = []

    for i, path in enumerate(paths):
        print(f"  Processing {path} (dataset {i})...", flush=True)
        adata = _read_any(path)
        pp.normalize_total(adata)
        pp.log1p(adata)
        pp.highly_variable_genes(adata, n_top_genes=n_hvg)
        adata.X = adata.X[:, adata.var["highly_variable"]]
        pp.pca(adata, n_components=n_pcs, seed=seed)

        # Read cell_type annotations from the original file via backed obs.
        ct_values = ["unknown"] * adata.n_obs
        try:
            import anndata as ad_tmp
            backed = ad_tmp.read_h5ad(path, backed="r")
            ct_col = None
            for col in ["cell_type", "celltype"]:
                if col in backed.obs.columns:
                    ct_col = col
                    break
            if ct_col:
                vals = backed.obs[ct_col].astype(str).tolist()
                if len(vals) == adata.n_obs:
                    ct_values = vals
            del backed
        except Exception:
            pass
        cell_types_all.extend(ct_values[:adata.n_obs])  # truncate to match

        emb = np.asarray(adata.obsm["X_pca"], dtype=np.float32)
        embeddings.append(emb)
        batch_labels_all.extend([i] * adata.n_obs)

        # Free the raw data, keep only embedding
        del adata
        import gc

        gc.collect()

    merged_emb = np.vstack(embeddings)
    del embeddings

    result = AnnData(
        X=np.zeros((merged_emb.shape[0], 1), dtype=np.float32),  # placeholder
        obs={
            batch_key: np.array(batch_labels_all, dtype=np.int32),
            "cell_type": np.array(cell_types_all),
        },
    )
    result.obsm["X_pca"] = merged_emb
    print(f"  Merged: {merged_emb.shape[0]:,} cells × {merged_emb.shape[1]} PCs "
          f"from {len(paths)} datasets")
    return result


def integrate_datasets(
    paths: list[str],
    *,
    n_hvg: int = 2000,
    n_pcs: int = 50,
    chunk_size: int = 50_000,
    reference_size: int = 100_000,
    harmony_clusters: int = 30,
    seed: int = 42,
) -> dict:
    """Deprecated: use ``ps.read_h5ad([...])``, ``ps.pp.pca`` and ``ps.pp.harmony_integrate(adata, 'dataset')``.

    Kept so that existing scripts run; it warns when called. It streams several datasets without
    loading their matrices:
    1. Scan metadata (instant) → find shared genes across datasets
    2. Streaming HVG across all datasets (chunked reads)
    3. Reference-based PCA (subsample from all, then project each chunk)
    4. Harmony batch correction on the embedding

    Peak memory: O(chunk) for reads + O(n_total × n_pcs) for the embedding.
    For 3M cells × 50 PCs: ~1.4 GB total (vs 24+ GB materialized).

    Args:
        paths: List of .h5ad file paths.
        n_hvg: Number of highly variable genes (across all datasets).
        n_pcs: Number of PCA components.
        chunk_size: Rows per streaming chunk.
        reference_size: Subsample size for reference PCA.
        harmony_clusters: Number of Harmony clusters.
        seed: Random seed.

    Returns:
        Dict with 'embedding' (n_total × n_pcs), 'batch_labels', 'stats'.
    """
    import warnings

    warnings.warn(
        "integrate_datasets is deprecated: read the files as one dataset, "
        "ps.read_h5ad([...]) (in memory or out of core, as the budget allows), then run "
        "ps.pp.pca and ps.pp.harmony_integrate(adata, 'dataset').",
        DeprecationWarning, stacklevel=2)
    from polariseq._polariseq import integrate_datasets as _integrate_raw
    return _integrate_raw(
        paths, n_hvg, n_pcs, chunk_size, reference_size, harmony_clusters, seed
    )

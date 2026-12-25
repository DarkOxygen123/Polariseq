"""Polariseq: high-performance omics data analysis.

A Rust-backed toolkit for high-dimensional biological datasets (cells × features),
with a clean Python API. Designed to run from low-resource laptops up to
multi-node GPU/HPU clusters via a swappable compute backend.

Quick start::

    import polariseq as ps
    adata = ps.read_h5ad("data.h5ad")          # read an .h5ad file
    ps.pp.pca(adata, n_components=50)           # PCA via Rust/faer
    ps.pp.neighbors(adata, n_neighbors=15)      # kNN graph
    ps.tl.leiden(adata, resolution=1.0)         # Leiden clustering

The ``AnnData``-like container holds the matrix and annotations; pipeline
functions mutate it in place (scanpy convention).
"""

# The code is in the modules imported here: _session (budget, workflow), _inputs (planning and what
# the files hold), _matrix (conversions), _anndata (the data objects), _read, _pp, _tl, _get and
# _diskbacked. Every name is imported back, private ones included: the other modules and the tests
# take them from ``polariseq``. The active budget and workflow are not, since both are rebound:
# read them with ``budget()`` and ``workflow()``.
# ruff: noqa: F401

from __future__ import annotations

from typing import Any

from polariseq import _bulk as bulk
from polariseq import _results, _trajectory, plotting
from polariseq import plotting as _plotting_module
from polariseq._anndata import (
    AnnData,
    LazyAnnData,
    MergedLazyAnnData,
    _all_gene_names,
    _derived,
    _export_parts,
    _from_counts,
    _in_memory_only,
    _keep_positions,
    _log_x,
    _open_out_of_core,
    _positions,
    _read_h5ad_eager,
    _read_h5ad_matrix,
    _set_x,
    _source_gene_names,
    _subset,
    _subset_by_key,
    _subset_genes,
    _subset_prefix,
    _tenx_dict_to_anndata,
    _x_if_loaded,
)
from polariseq._diskbacked import (
    _read_h5ad_names,
    _sweep_orphan_spills,
    _windows_pid_alive,
    process_diskbacked,
)
from polariseq._frame import as_column as _as_column
from polariseq._frame import concat_frames as _concat_frames
from polariseq._frame import labels_column as _labels_column
from polariseq._frame import read_frame as _read_frame
from polariseq._frame import take as _take
from polariseq._get import _Get, get
from polariseq._inputs import (
    _DROPPED,
    MAX_IN_MEMORY_VALUES,
    MODES,
    _choose_mode,
    _default_name,
    _densest_nnz_per_row,
    _file_record,
    _merged_genes,
    _merged_name,
    _plan_datasets,
    _project_on_network,
    _remap_rows,
    _sources,
    _too_large_for_memory,
    _warn_if_over_budget,
    estimate_dataset_size_gb,
    max_cells,
    needs_disk_backing,
    plan,
)
from polariseq._matrix import (
    _as_i32,
    _as_u32,
    _coerce_x,
    _csr_from_arrays,
    _CSRGraph,
    _held_bytes,
    _in_memory,
    _is_disk,
    _is_sparse,
    _scipy_sparse,
    _sparse_from_scipy,
    _sparse_to_scipy,
)
from polariseq._polariseq import (
    DiskMatrix,
    H5Writer,
    SparseMatrix,
    core_version,
    fast_community,
    fuzzy_connectivities,
    fuzzy_connectivities_into,
    harmony_correct,
    leiden_cluster,
    neighbors_dense,
    nndescent_dense,
    pca_dense,
    pca_sparse,
    pca_sparse_scaled,
    read_h5ad_csr,
    read_h5ad_many,
    read_h5ad_metadata,
    read_h5ad_rows,
    read_h5ad_x,
    scan_10x_h5,
    scan_h5ad,
    scan_h5ad_genes,
    scan_h5ad_meta,
    triple,
    umap_embed,
    umap_kmeans_labels,
    umap_kmeans_start,
    umap_multilevel_layout,
    umap_spectral_layout,
    validate_h5ad_file,
)
from polariseq._polariseq import (
    disk_backed_preprocess as _disk_backed_preprocess,
)
from polariseq._polariseq import (
    read_10x_h5 as _read_10x_h5_raw,
)
from polariseq._polariseq import (
    read_10x_mtx as _read_10x_mtx_raw,
)
from polariseq._polariseq import (
    set_threads as _set_threads,
)
from polariseq._polariseq import (
    thread_count as _thread_count,
)
from polariseq._pp import (
    HB_PATTERN,
    RIBO_PATTERN,
    _add_included,
    _check_dense_fits,
    _check_residual_args,
    _hvg_batches,
    _hvg_pearson,
    _hvg_seurat_v3,
    _mad_outliers,
    _mito_mask,
    _name_mask,
    _Preprocessing,
    _refuse_residuals,
    _warn_not_counts,
    pp,
)
from polariseq._project import Project, ProjectNotSet, project
from polariseq._project import current as _current_project
from polariseq._project import require as _require_project
from polariseq._read import (
    _read_any,
    gene_sets,
    integrate_datasets,
    load,
    marker_table,
    merge_datasets,
    read_10x_h5,
    read_10x_mtx,
    read_h5ad,
)
from polariseq._session import (
    WORKFLOWS,
    BudgetWarning,
    _apply_threads,
    budget,
    resources,
    set_budget,
    set_resources,
    set_workflow,
    workflow,
)
from polariseq._state import SourceMovedError
from polariseq._tl import _Tools, tl
from polariseq.planning import estimate as _estimate
from polariseq.planning import max_cells as _max_cells
from polariseq.plotting import (
    dotplot,
    heatmap,
    highly_variable_genes,
    pca_variance_ratio,
    scatter_qc,
    stacked_bar,
    violin,
)
from polariseq.plotting import (
    pca as pca_plot,
)
from polariseq.plotting import (
    umap as umap_plot,
)
from polariseq.resources import Budget, Resources, detect_resources

__all__ = [
    "__version__",
    "AnnData",
    "SparseMatrix",
    "Budget",
    "resources",
    "budget",
    "set_budget",
    "set_workflow",
    "workflow",
    "BudgetWarning",
    "plan",
    "max_cells",
    "read_h5ad",
    "load",
    "marker_table",
    "gene_sets",
    "SourceMovedError",
    "project",
    "Project",
    "ProjectNotSet",
    "DiskMatrix",
    "bulk",
    "pp",
    "tl",
    "get",
    "set_resources",
    "get_build_info",
    "core_version",
    "triple",
]


__version__ = "0.2.2"


def get_build_info() -> dict[str, Any]:
    """The versions of the Python package and of the compiled core it runs.

    Include it when you report a problem.

    Returns:
        ``python_version`` (the package), ``rust_core_version`` (the compiled core) and ``matched``:
        whether their release numbers agree.

    Examples:
        ```python
        print(ps.get_build_info())
        ```

    See also:
        ``ps.resources``.
    """
    def _release_triple(v: str) -> str:
        # Compare only the X.Y.Z release triple — pre-release labels differ
        # between PEP 440 ("0.1.0b1") and Cargo ("0.1.0-beta.1"/"0.1.0").
        import re
        m = re.match(r"(\d+)\.(\d+)\.(\d+)", v)
        return m.group(0) if m else v

    return {
        "python_version": __version__,
        "rust_core_version": core_version(),
        "matched": _release_triple(__version__) == _release_triple(core_version()),
    }


class _Plotting:
    """The ``ps.pl`` namespace: scanpy-compatible static plots."""

    umap = staticmethod(umap_plot)
    pca = staticmethod(pca_plot)
    pca_variance_ratio = staticmethod(pca_variance_ratio)
    violin = staticmethod(violin)
    highly_variable_genes = staticmethod(highly_variable_genes)
    dotplot = staticmethod(dotplot)
    heatmap = staticmethod(heatmap)
    stacked_bar = staticmethod(stacked_bar)
    scatter_qc = staticmethod(scatter_qc)
    qc_distributions = staticmethod(_plotting_module.qc_distributions)
    cluster_sizes = staticmethod(_plotting_module.cluster_sizes)
    overview = staticmethod(_plotting_module.overview)
    embedding = staticmethod(_plotting_module.embedding)
    rank_genes_groups = staticmethod(_plotting_module.rank_genes_groups)
    scrublet_score_distribution = staticmethod(_plotting_module.scrublet_score_distribution)
    volcano = staticmethod(_plotting_module.volcano)
    ma = staticmethod(_plotting_module.ma)
    sample_pca = staticmethod(_plotting_module.sample_pca)
    mean_variance = staticmethod(_plotting_module.mean_variance)
    fold_changes = staticmethod(_plotting_module.fold_changes)
    enrichment = staticmethod(_plotting_module.enrichment)
    gsea_curve = staticmethod(_plotting_module.gsea_curve)
    # theme control
    set_theme = staticmethod(_plotting_module.set_theme)
    get_theme = staticmethod(_plotting_module.get_theme)
    theme = staticmethod(_plotting_module.theme)
    THEMES = _plotting_module.THEMES
    categorical_palette = staticmethod(_plotting_module.categorical_palette)

    def __getattr__(self, name: str):
        """Fall through to the plotting module.

        The list above is explicit so that tab-completion shows the supported
        surface, but a hand-maintained list silently omits every new plotting
        function until someone remembers to add it here. This makes the
        omission a non-event rather than an AttributeError.
        """
        try:
            return getattr(_plotting_module, name)
        except AttributeError:
            raise AttributeError(
                f"ps.pl has no attribute {name!r}. Available: "
                f"{sorted(k for k in vars(type(self)) if not k.startswith('_'))}"
            ) from None


pl = _Plotting()

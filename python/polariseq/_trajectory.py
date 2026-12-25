"""Trajectories: what ``ps.tl.diffmap``, ``dpt``, ``paga``, ``graph_pseudotime``
and ``cluster_connectivity`` do.

The numbers are computed by ``polariseq_core::trajectory``. This module checks
the inputs, orders the groups, keeps track of which graph a diffusion map came
from and writes the results.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
import warnings
from typing import Any

import numpy as np

from polariseq import _checks

#: Elements read at a time when fingerprinting a graph.
_BLOCK = 1 << 20
_DIGITS = re.compile(r"(\d+)")


def _u32(a: Any) -> np.ndarray:
    """``a`` as ``uint32``, reading ``int32`` in place."""
    a = np.ascontiguousarray(a)
    if a.dtype == np.uint32:
        return a
    return a.view(np.uint32) if a.dtype == np.int32 else a.astype(np.uint32)


def _graph(adata: Any, key: str, what: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``obsp[key]`` as CSR arrays, rows sorted and without repeated entries."""
    _checks.result(adata, key, what=what, where="obsp", made_by="ps.pp.neighbors")
    m = adata.obsp[key]
    if hasattr(m, "tocsr"):
        m = m.tocsr()
        if not m.has_canonical_format:
            m = m.copy()
            m.sum_duplicates()
    if not hasattr(m, "indptr"):
        raise ValueError(f"{what}: obsp[{key!r}] must be a sparse matrix, as ps.pp.neighbors makes it")
    if tuple(m.shape) != (adata.n_obs, adata.n_obs):
        raise ValueError(f"{what}: obsp[{key!r}] is {m.shape[0]:,} by {m.shape[1]:,}, but there are "
                         f"{adata.n_obs:,} cells; run ps.pp.neighbors again")
    if len(m.data) >= 2**32:
        raise ValueError(f"{what}: obsp[{key!r}] has too many entries ({len(m.data):,})")
    return _u32(m.indptr), _u32(m.indices), np.ascontiguousarray(m.data, dtype=np.float32)


def _fingerprint(graph: tuple[np.ndarray, np.ndarray, np.ndarray]) -> str:
    """A digest of a graph's structure and weights."""
    h = hashlib.blake2b(digest_size=16)
    for array in graph:
        h.update(len(array).to_bytes(8, "little"))
        for start in range(0, len(array), _BLOCK):
            h.update(np.ascontiguousarray(array[start:start + _BLOCK]))
    return h.hexdigest()


def _root(adata: Any, root: Any, what: str) -> int:
    """A root given as a position or a cell name, as a position."""
    n = adata.n_obs
    if isinstance(root, str):
        hits = [i for i, name in enumerate(adata.obs_names) if str(name) == root]
        if len(hits) != 1:
            how = "no cell is" if not hits else f"{len(hits)} cells are"
            raise ValueError(f"{what}: {how} named {root!r} in adata.obs_names")
        return hits[0]
    if isinstance(root, bool) or not isinstance(root, (int, np.integer)):
        raise ValueError(f"{what}: root must be a cell's position or its name, not {root!r}")
    if not 0 <= root < n:
        raise ValueError(f"{what}: root={root} is not a cell; give a position from 0 to {n - 1:,}")
    return int(root)


def diffmap(adata: Any, *, n_comps: int = 15, seed: int = 0, what: str = "diffmap") -> None:
    from polariseq._polariseq import diffusion_map

    _checks.positive("n_comps", n_comps, what=what, integer=True)
    if int(seed) < 0:
        raise ValueError(f"{what}: seed must not be negative, not {seed!r}")
    graph = _graph(adata, "connectivities", what)
    result = diffusion_map(*graph, int(n_comps), int(seed))
    n_components = result["n_components"]
    if n_components >= n_comps:
        warnings.warn(f"{what}: the graph has {n_components:,} connected components, so all "
                      f"{n_comps} diffusion components are the stationary ones (eigenvalue 1) and "
                      f"order no cells; ask for more than {n_components} components", stacklevel=3)
    adata.obsm["X_diffmap"] = result["embedding"]
    adata.uns["diffmap_evals"] = result["eigenvalues"]
    adata.uns["diffmap"] = {"graph": _fingerprint(graph), "n_comps": int(n_comps), "seed": int(seed)}


def _ensure_diffmap(adata: Any, graph: tuple, n_dcs: int) -> None:
    """A diffusion map of the present graph, computing it if need be."""
    stored = adata.uns.get("diffmap")
    stored = stored if isinstance(stored, dict) else {}
    present = "X_diffmap" in adata.obsm and "diffmap_evals" in adata.uns
    if (present and stored.get("graph") == _fingerprint(graph)
            and len(adata.obsm["X_diffmap"]) == adata.n_obs):
        return
    if present:
        why = ("the neighbor graph has changed since diffmap ran" if "graph" in stored
               else "X_diffmap was not made by ps.tl.diffmap, so its graph is unknown")
        warnings.warn(f"dpt: {why}; computing the diffusion map again", stacklevel=4)
    n_comps = min(max(int(stored.get("n_comps", 15)), n_dcs), adata.n_obs - 1)
    diffmap(adata, n_comps=n_comps, seed=int(stored.get("seed", 0)), what="dpt")


def dpt(adata: Any, *, root: Any = None, n_dcs: int = 10) -> None:
    from polariseq import _derived
    from polariseq._polariseq import diffusion_pseudotime

    _checks.positive("n_dcs", n_dcs, what="dpt", integer=True)
    n_dcs = int(n_dcs)
    if n_dcs < 2:
        raise ValueError("dpt: n_dcs must be at least 2; the first component alone orders no cells")
    graph = _graph(adata, "connectivities", "dpt")
    if root is None:
        if adata.uns.get("iroot") is None:
            raise ValueError("dpt: no root cell. Give root= (a position or a name in obs_names), or "
                             "set adata.uns['iroot']")
        root = adata.uns["iroot"]
    root = _root(adata, root, "dpt")
    _ensure_diffmap(adata, graph, n_dcs)

    embedding = np.ascontiguousarray(adata.obsm["X_diffmap"], dtype=np.float32)
    evals = np.ascontiguousarray(adata.uns["diffmap_evals"], dtype=np.float32)
    held = embedding.shape[1]
    if held < n_dcs:
        if held < adata.n_obs - 1:
            raise ValueError(f"dpt: n_dcs={n_dcs}, but the diffusion map holds {held} components; "
                             f"run ps.tl.diffmap(adata, n_comps={n_dcs}) or more first")
        n_dcs = held  # every component a graph this small has

    result = diffusion_pseudotime(*graph, embedding, evals, n_dcs, root)
    if result["n_unscaled"]:
        warnings.warn(
            f"dpt: {result['n_unscaled']} of the diffusion components used have an eigenvalue of "
            "0.9994 or more. As in Scanpy they are not weighted by eval/(1 - eval), so they count "
            "for little and the order along a long, thin trajectory can be wrong. Check it against "
            "marker genes or ps.tl.graph_pseudotime.", stacklevel=3)
    unreachable = adata.n_obs - result["n_reachable"]
    if unreachable:
        warnings.warn(f"dpt: {unreachable:,} of {adata.n_obs:,} cells are in another connected "
                      "component of the graph than the root; their pseudotime is inf", stacklevel=3)
    adata.obs["dpt_pseudotime"] = result["pseudotime"]
    _derived(adata, "dpt_pseudotime")
    adata.uns["iroot"] = root
    adata.uns["dpt"] = {"n_dcs": n_dcs, "root": root, "n_reachable": result["n_reachable"]}


def _natural_key(text: str) -> list:
    """Runs of digits compare as numbers, the rest as text (the order of the
    ``natsort`` package's default, which AnnData uses for categories)."""
    parts = _DIGITS.split(unicodedata.normalize("NFD", text))
    return [int(p) if i % 2 else p for i, p in enumerate(parts)]


def group_codes(column: Any, *, what: str, name: str) -> tuple[np.ndarray, list]:
    """Each cell's group number and the groups in order: a categorical column's
    own categories, numbers ascending, text in natural order."""
    import pandas as pd

    values = pd.Series(column, copy=False)
    if values.isna().any():
        raise ValueError(f"{what}: obs[{name!r}] has missing values; give every cell a group")
    if isinstance(values.dtype, pd.CategoricalDtype):
        return values.cat.codes.to_numpy().astype(np.uint32), list(values.cat.categories)
    if pd.api.types.is_numeric_dtype(values.dtype):
        array = values.to_numpy()
        if array.dtype.kind == "O":  # a nullable column with nothing missing
            array = np.asarray(array.tolist())
        if array.dtype.kind == "f" and not np.all(np.isfinite(array) & (array == np.floor(array))):
            raise ValueError(f"{what}: obs[{name!r}] holds fractions; group cells by categories, "
                             "names or whole numbers")
        groups, codes = np.unique(array, return_inverse=True)
        return codes.astype(np.uint32), groups.tolist()
    codes, found = pd.factorize(values.astype(str))
    found = [str(f) for f in found]
    order = sorted(range(len(found)), key=lambda i: (_natural_key(found[i]), found[i]))
    rank = np.empty(len(order), dtype=np.uint32)
    rank[order] = np.arange(len(order), dtype=np.uint32)
    return rank[codes], [found[i] for i in order]


def paga(adata: Any, *, groupby: str = "leiden") -> None:
    from polariseq import _csr_from_arrays
    from polariseq._polariseq import paga as paga_core

    indptr, indices, _ = _graph(adata, "distances", "paga")
    _checks.groups_column(adata, groupby, what="paga")
    codes, groups = group_codes(adata.obs[groupby], what="paga", name=groupby)
    k = len(groups)
    result = paga_core(indptr, indices, codes, k)
    sizes = np.asarray(result["group_sizes"], dtype=np.int64)

    def matrix(name: str) -> Any:
        ptr, columns, data = result[name]
        return _csr_from_arrays(ptr, columns, data, k)

    adata.uns["paga"] = {
        "connectivities": matrix("connectivities"),
        "connectivities_tree": matrix("tree"),
        "groups": groupby,
        "groupby": groupby,
        "cluster_sizes": sizes,
    }
    adata.uns[f"{groupby}_sizes"] = sizes


def export_groups(obs: Any, paga: dict) -> None:
    """Make an exported table's PAGA column categorical, in the order of the
    matrices, as Scanpy's plot needs it."""
    import pandas as pd

    name = paga.get("groups")
    if name not in obs or isinstance(obs[name].dtype, pd.CategoricalDtype):
        return
    try:
        codes, groups = group_codes(obs[name], what="export", name=name)
    except ValueError:  # the column was overwritten after paga ran
        return
    if len(groups) == paga["connectivities"].shape[0]:
        obs[name] = pd.Categorical.from_codes(codes.astype(np.int64),
                                              categories=[str(g) for g in groups])


def graph_pseudotime(adata: Any, *, root: Any) -> None:
    from polariseq import _derived
    from polariseq._polariseq import graph_pseudotime as core

    graph = _graph(adata, "distances", "graph_pseudotime")
    root = _root(adata, root, "graph_pseudotime")
    result = core(*graph, adata.n_obs, root)
    adata.obs["graph_pseudotime"] = np.asarray(result["pseudotime"], dtype=np.float32)
    _derived(adata, "graph_pseudotime")
    adata.uns["graph_pseudotime"] = {"root": root, "n_reachable": result["n_reachable"]}


def cluster_connectivity(adata: Any, *, groupby: str = "leiden") -> None:
    from polariseq._polariseq import cluster_connectivity as core

    what = "cluster_connectivity"
    graph = _graph(adata, "distances", what)
    _checks.groups_column(adata, groupby, what=what)
    try:
        labels = np.asarray(adata.obs[groupby]).astype(np.uint32)
    except (TypeError, ValueError):
        raise ValueError(f"{what}: obs[{groupby!r}] holds names; it groups cells by numbered "
                         "clusters (as leiden makes): pass that column, or use ps.tl.paga") from None
    n_clusters = int(labels.max()) + 1
    result = core(*graph, adata.n_obs, labels, n_clusters)
    adata.uns[what] = {
        "connectivities": np.asarray(result["connectivities"]).reshape(n_clusters, n_clusters),
        "cluster_sizes": result["cluster_sizes"],
        "groupby": groupby,
    }

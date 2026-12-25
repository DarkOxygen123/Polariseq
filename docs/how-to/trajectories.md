# Order cells along a trajectory

Find which clusters are connected, and order the cells from a starting cell. This needs an analysis with a
neighbor graph, clusters and, for the plots, a UMAP (`ps.pp.neighbors`, `ps.tl.leiden` and `ps.tl.umap`).

```python
import polariseq as ps

ps.tl.paga(adata, groupby="leiden")  # which clusters are connected
ps.tl.diffmap(adata)                 # diffusion components
ps.tl.dpt(adata, root=0)             # pseudotime from cell 0
ps.pl.umap(adata, color="dpt_pseudotime")
```

`groupby` takes any column of groups, such as cell type names.

## Choose the root

Pseudotime is measured from the root, so choose it from what you know of the biology. `root` is a cell's
position or its name. For example, take a cell of the cluster that expresses the markers of the earliest
state:

```python
import numpy as np

early = np.asarray(adata.obs["leiden"]) == 3  # your cluster
ps.tl.dpt(adata, root=np.asarray(adata.obs_names)[early][0])
```

The order within that cluster depends on which of its cells you pick.

## Read the results

| result | what it holds |
|---|---|
| `adata.obs["dpt_pseudotime"]` | 0 at the root, 1 at the farthest cell reached, `inf` for cells not connected to the root |
| `adata.obsm["X_diffmap"]` | the diffusion components, the stationary one first |
| `adata.uns["diffmap_evals"]` | their eigenvalues |
| `adata.uns["paga"]["connectivities"]` | for each pair of groups, from 0 to 1 |
| `adata.uns["paga"]["connectivities_tree"]` | the strongest links that join the groups, without cycles |

Scanpy's plots read the export:

```python
import scanpy as sc

export = adata.to_anndata()
sc.pl.paga(export, threshold=0.05)
sc.pl.diffmap(export, color="dpt_pseudotime")
```

## Check the order

Look at genes whose change along the trajectory you know. A second ordering helps too: the shortest path
over the neighbor graph, which is computed in a different way.

```python
ps.tl.graph_pseudotime(adata, root=0)
ps.pl.umap(adata, color="graph_pseudotime")
```

If `ps.tl.dpt` warns that components have an eigenvalue of 0.9994 or more, take care. This happens with a
long, thin trajectory in many cells, and the pseudotime can then be badly out of order. Scanpy gives the
same numbers there. [Methods](../METHODS.md#diffusion-map-and-pseudotime) says why.

## Notes

- Cells in a part of the graph that is not connected to the root get `inf`, with a warning. Run `ps.tl.dpt`
  again with a root in that part to order them.
- If the neighbor graph changes, `ps.tl.dpt` computes the diffusion map again and says so.
- `ps.tl.dpt` does not detect branches, and `ps.tl.paga` does not say which way its links run.
- Before this version, `ps.tl.dpt` was the shortest-path order and `ps.tl.paga` counted edges over cells.
  They are now `ps.tl.graph_pseudotime` and `ps.tl.cluster_connectivity`.

See also: [`ps.tl.diffmap`](../api/tl/diffmap.md), [`ps.tl.dpt`](../api/tl/dpt.md),
[`ps.tl.paga`](../api/tl/paga.md), [`ps.tl.graph_pseudotime`](../api/tl/graph_pseudotime.md),
[Methods](../METHODS.md#diffusion-map-and-pseudotime).

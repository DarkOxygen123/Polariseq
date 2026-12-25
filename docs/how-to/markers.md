# Find the marker genes of each cluster

Rank the genes of each cluster against all other cells, then read the top ones as a table:

```python
import polariseq as ps

ps.tl.rank_genes_groups(adata, groupby="leiden", method="wilcoxon")
ps.get.markers(adata, n=5, wide=True)                 # one column of genes per cluster
ps.get.markers(adata, n=10, min_logfoldchange=1, min_pct=0.25, max_pval_adj=0.05)
ps.pl.rank_genes_groups(adata, n_genes=8)
```

The data should be log-normalized (`pp.normalize_total`, then `pp.log1p`). The long table from
`ps.get.markers` has one row per cluster and gene: rank, score, log2 fold change, adjusted p-value and
the share of the cluster's cells expressing the gene.

## Which test

| `method=` | Score | Use it when |
|---|---|---|
| `"t-test"` (default) | Welch's t | you want the fastest ranking; one pass over the data |
| `"wilcoxon"` | rank-sum z | you want a ranking a few very high values cannot pull; it is also Seurat's default test |

Both match Scanpy's `rank_genes_groups` gene for gene, so a ranking made here and one made in Scanpy can
be compared directly. `tie_correct=True` corrects the Wilcoxon variance for tied values, as Scanpy's
option of the same name does.

## Against one cluster

To find what separates two clusters, give one as the reference. Clusters left out of `groups` take no
part:

```python
ps.tl.rank_genes_groups(adata, groupby="leiden", reference="3", groups=["5"], method="wilcoxon")
```

## Out of core

On a result of `ps.process_diskbacked` the same call reads the matrix from its file. The t-test needs one
pass. The Wilcoxon test reads the file again for each run of genes whose nonzero values fit its budget of
2²⁵ values (about 270 MB), so it takes longer on a large file but its memory stays flat. A gene with more
nonzero values than that is ranked alone, with all of them held.

## Notes

- Cluster markers treat cells as independent. To compare conditions across donors, use
  [`compare_conditions`](compare-conditions.md), which treats donors as the replicates.
- `n_genes` (default 50) is how many genes per cluster are stored; the filters of `ps.get.markers` choose
  among those.

See also: [`ps.tl.rank_genes_groups`](../api/tl/rank_genes_groups.md) ·
[`ps.get.markers`](../api/get/markers.md) · [Methods](../METHODS.md#marker-genes)

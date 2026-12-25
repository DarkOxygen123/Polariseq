# Choose the methods

Several steps offer more than one method. This page says which to take for your data. When you are
unsure, keep the default.

| step | start with | change it when |
|---|---|---|
| low-quality cells | `nmads=5` in each sample | the experiment gives you fixed limits |
| doublets | Scrublet, once per capture | the score plot shows a misplaced threshold |
| normalization | `normalize_total`, then `log1p` | you want Pearson residuals and the selected genes fit in memory |
| variable genes | the default ranking | you have several samples, or want to match a Seurat v3 analysis |
| batches | no correction | cells of one type separate by batch |
| markers | `"t-test"` | a few very high values decide the ranking |
| conditions | `compare_conditions`, donors as replicates | the samples are bulk: `ps.bulk.compare` |
| pathways | `ps.tl.gsea` | you only have a list of genes: `ps.tl.ora` |
| trajectories | `ps.tl.paga`, then `ps.tl.dpt` | `dpt` warns about its eigenvalues |

## Low-quality cells

Sequencing depth differs between samples, so judge each cell against its own sample with `batch_key`.
`nmads=5` is lenient and removes clear outliers. `nmads=3` is strict and can remove real cells from
tumours or neurons, which may have a high mitochondrial share. Look at `ps.pl.qc_distributions` before
you choose. See [Remove low-quality cells](quality-control.md).

## Doublets

Scrublet is the only doublet method in Polariseq. It needs raw counts, and it scores each capture apart
because doublets form within a capture. The choice left to you is the threshold. It should sit in the
valley between the two modes of the simulated scores. See [Remove doublets](doublets.md).

## Normalization and variable genes

These two go together.

| you have | use |
|---|---|
| one sample, or no reason to choose | `normalize_total`, `log1p`, `highly_variable_genes`, then `renormalize` |
| several samples | `highly_variable_genes(flavor="seurat_v3", batch_key="sample")` |
| a Seurat v3 or Scanpy `seurat_v3` analysis to match | `highly_variable_genes(flavor="seurat_v3")` |
| a wish to avoid the log transform | `flavor="pearson_residuals"`, then `normalize_pearson_residuals` |

The default ranks genes on the log-normalized values. `seurat_v3` and `pearson_residuals` rank them on
the raw counts. With `batch_key`, a gene that varies in most samples comes before one that varies in a
single sample, so differences between samples have less say in the choice.

Pearson residuals replace `normalize_total` and `log1p`. The result has no zeros to skip, so it takes 4
bytes for every cell and gene: 100,000 cells and 2,000 genes need 0.8 GB. Select the genes first. For
millions of cells, stay with the default.

To check an analysis against Scanpy step by step, call `ps.set_workflow("scanpy")` first. See
[Choose variable genes from raw counts](variable-genes.md).

## Batches

Make a UMAP without correction first, and color it by batch. If the batches already mix within each cell
type, leave them. If they separate, run Harmony. Harmony changes the embedding that the graph and the
clusters are built on, and leaves the counts as they were. For a test between conditions, put the batch
in the test instead, with `covariates` or in the design formula. See
[Correct for batches](batches.md).

## Marker genes

Welch's t-test reads the data once and is the fastest. The Wilcoxon test works on ranks, so a few very
high values cannot pull it, and it is Seurat's default. Both give Scanpy's results.

Both treat every cell as independent. That is fine for naming a cluster. It is wrong for comparing
conditions, because cells of one donor resemble each other and the p-values come out far too small. See
[Find the marker genes of each cluster](markers.md).

## Differences between conditions

| question | use |
|---|---|
| which genes change within a cell type | `ps.tl.compare_conditions` |
| which cell types become more or less common | `ps.tl.compare_proportions` |
| which genes change in bulk samples | `ps.bulk.compare` |

All three count donors or samples as the replicates, so each condition needs more than one. For bulk
samples, `method="voom"` is the default and the one to take when library sizes differ more than about
threefold. `method="trend"` suits samples of similar size. Choose before you look at the results.
[Bulk RNA-seq testing](../background/bulk-rna-seq.md) explains the difference.

## Pathways

Use GSEA when you have the whole table of tested genes. It needs no threshold, and it finds sets whose
genes all shift a little. Use ORA when all you have is a list of genes, and give it the genes that were
tested as the background. See [Find the pathways that change](enrichment.md).

## Trajectories

`ps.tl.paga` shows which clusters are connected. `ps.tl.dpt` orders the cells from a root you choose.
`ps.tl.graph_pseudotime` orders them a second way, by the shortest path over the neighbor graph. If the
two orders disagree, look at genes you know before you trust either. On a long, thin trajectory `dpt` can
be badly out of order. It warns you, and `graph_pseudotime` is the one to use there. See
[Order cells along a trajectory](trajectories.md).

See also: [Try other settings and compare the results](compare-settings.md),
[Methods](../METHODS.md).

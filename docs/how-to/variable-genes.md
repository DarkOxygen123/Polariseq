# Choose variable genes from raw counts

Seurat v3's ranking (`flavor="seurat_v3"`) reads the raw counts, so it can run before or after
normalization:

```python
import polariseq as ps

adata = ps.read_h5ad("cells.h5ad")
ps.pp.filter_cells(adata, nmads=5)
ps.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat_v3")
ps.pp.normalize_total(adata)
ps.pp.log1p(adata)
```

The selected genes are marked in `var["highly_variable"]`, and each gene's score is in
`var["variances_norm"]`. Pass `subset=True` to keep only the selected genes.

## Several samples

Give the column that names each cell's sample. Each sample gets its own ranking, and the genes chosen in
most samples come first:

```python
ps.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat_v3", batch_key="sample")
```

`var["highly_variable_nbatches"]` says in how many samples each gene made the top 2,000.
`flavor="seurat_v3_paper"` orders by that count first, as the Seurat v3 paper does.

## Analytic Pearson residuals

This method (Lause et al. 2021, Genome Biology) selects genes from the raw counts and also normalizes
them, in place of `normalize_total` and `log1p`. Select the genes first, then compute the residuals:

```python
ps.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="pearson_residuals", subset=True)
ps.pp.normalize_pearson_residuals(adata)
ps.pp.pca(adata)
```

`normalize_pearson_residuals` replaces the matrix with a dense one, cells × genes, 4 bytes per value. It
refuses a matrix larger than the memory budget, which is why the genes are selected first. It needs raw
counts in the matrix.

Gene selection takes `batch_key`, `theta` and `clip`. With `batch_key`, `clip=None` clips each batch at
the square root of its own cell count. Scanpy reuses the first batch's value, so pass `clip` when you
compare the two.

## Keep genes you need

```python
ps.pp.highly_variable_genes(adata, flavor="seurat_v3", include=["CD3E", "MS4A1"])
```

Genes named in `include` are kept whatever their rank and marked in `var["included"]`.

## Compare with Scanpy

The scores match `scanpy.pp.highly_variable_genes(flavor="seurat_v3")` within 10⁻¹² relative, with or
without `batch_key`, so the same genes are selected. Two genes with exactly the same score can swap rank
by one place. The details are in [Methods](../METHODS.md#seurat-v3-gene-selection).

See also: [`ps.pp.highly_variable_genes`](../api/pp/highly_variable_genes.md),
[`ps.pp.normalize_pearson_residuals`](../api/pp/normalize_pearson_residuals.md),
[Correct for batches](batches.md).

# Remove low-quality cells

Count the quality metrics on the raw counts, look at them, then remove the outliers of each sample:

```python
import polariseq as ps

adata = ps.read_h5ad(["sample1.h5ad", "sample2.h5ad"])
ps.pp.calculate_qc_metrics(adata)                     # n_counts, n_genes, pct_counts_mt/ribo/hb
ps.pl.qc_distributions(adata)                         # look before choosing

ps.pp.filter_cells(adata, nmads=5, batch_key="dataset")
ps.pp.filter_genes(adata, min_cells=3)
```

`nmads=5` removes a cell when the log of its counts or of its detected genes lies more than five median
absolute deviations from its sample's median, or its mitochondrial share lies that far above it. It
prints how many cells that removed.

## Fixed limits

Limits you know from the experiment apply alongside the outlier rule, or on their own:

```python
ps.pp.filter_cells(adata, min_genes=200, max_pct_mt=20)
ps.pp.filter_cells(adata, nmads=5, batch_key="dataset", max_pct_mt=20)
```

## Mouse and other species

Gene names match in any case, so the defaults find human `MT-CO1` and mouse `mt-Co1` alike. For other
naming, give the prefix or a pattern:

```python
ps.pp.calculate_qc_metrics(adata, mito_prefix="ATMG")           # Arabidopsis
ps.pp.calculate_qc_metrics(adata, hb_pattern=None)              # skip the haemoglobin share
```

## Notes

- Judge cells within each sample with `batch_key`: sequencing depth differs between samples, and a
  limit set on all cells together removes whole samples of shallow cells.
- 3 MADs is strict and 5 lenient. Tissues with many stressed or very large cells (tumours, neurons)
  can have a real high mitochondrial share; check the plot before trusting a strict limit.
- A high haemoglobin share marks red cells or ambient blood RNA; it is reported but never filtered on.

See also: [`ps.pp.calculate_qc_metrics`](../api/pp/calculate_qc_metrics.md),
[`ps.pp.filter_cells`](../api/pp/filter_cells.md), [Quality control](../METHODS.md#quality-control).

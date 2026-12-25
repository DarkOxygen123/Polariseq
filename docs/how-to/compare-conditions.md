# Compare conditions with donors as replicates

Compare a treated condition with its control within each cell type, with each donor as one replicate.
The analysis needs a condition column, a cell type column and a donor column in `obs`.

```python
import polariseq as ps

res = ps.tl.compare_conditions(adata, "condition", "control",
                               groupby="cell_type", sample_key="donor")
res.to_csv("treated_vs_control.csv", index=False)

significant = res[res["adj_p_value"] < 0.05]
print(significant.groupby("cell_type", observed=True).size())
```

The counts of each donor and cell type are summed (pseudobulk) and the conditions are tested across
donors. The result is one row per cell type and gene; `adata.uns["compare_conditions"]["groups"]` says
how many donors each cell type had and whether they were paired.

## Adjust for sex, age or batch

Name the `obs` columns to adjust for. The conditions are then compared at equal values of them.

```python
adata.obs["batch"] = adata.obs["batch"].astype("category")  # integer codes are read as numbers
res = ps.tl.compare_conditions(adata, "condition", "control", groupby="cell_type",
                               sample_key="donor", covariates=["sex", "age", "batch"])
adata.uns["compare_conditions"]["groups"][["group", "covariates_used", "covariates_left_out"]]
```

A covariate has one value for each donor under each condition. `log2_fold_change`, `t` and the
p-values are adjusted for the covariates; the `mean_` and `pct_` columns are those of the data.

In a paired design, sex or age is the same for a donor under both conditions, so it cannot change the
answer and is left out. A batch that differs between a donor's two samples is adjusted for. If all
treated donors were processed in one batch and all controls in another, the effects of batch and
treatment cannot be told apart: that cell type is not compared, and the warning names the column.

## Compare cell-type proportions

Test whether a cell type's share of the cells differs between conditions, again with donors as
replicates.

```python
prop = ps.tl.compare_proportions(adata, "condition", "control",
                                 groupby="cell_type", sample_key="donor")
prop[["cell_type", "mean_proportion_reference", "mean_proportion_condition", "adj_p_value"]]
ps.pl.stacked_bar(adata, groupby="donor", color_by="cell_type")  # one bar per donor
```

Shares add up to one. When one cell type expands, the shares of the others fall even if their numbers
of cells do not, so read a fall together with the rises. `covariates` works as above. The test follows
the steps of propeller (Phipson et al. 2022) and compares each condition with the reference; propeller
tests more than two groups together (ANOVA).

## Plot the result

```python
ps.pl.volcano(res, "CD14+ Monocytes")
ps.pl.fold_changes(res, n_genes=4)
ps.pl.violin(adata, ["ISG15", "IFI6"], groupby="cell_type", split_by="condition")
```

## Notes

- A cell type is tested only where each condition has donors with at least `min_cells` cells (default
  10).
- To export the summed counts for another tool, use
  `ps.get.pseudobulk(adata, "donor", groupby="cell_type", condition_key="condition")`.
- [`examples/05_comparing_conditions.py`](examples/05_comparing_conditions.md) runs this on the Kang et
  al. 2018 interferon-beta data, from download to figures.

See also: [`ps.tl.compare_conditions`](../api/tl/compare_conditions.md),
[`ps.tl.compare_proportions`](../api/tl/compare_proportions.md),
[`ps.get.pseudobulk`](../api/get/pseudobulk.md), [Pseudobulk testing](../METHODS.md#pseudobulk-testing).

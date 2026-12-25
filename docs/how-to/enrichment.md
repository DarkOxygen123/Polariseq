# Find the pathways that change

After a test for differential expression, ask which gene sets move, not only which genes. The input is
the table you already have: from `ps.bulk.compare`, `ps.tl.compare_conditions`, `ps.get.markers`,
DESeq2, edgeR or limma. The Hallmark gene sets of MSigDB, 50 for human and 50 for mouse, come with
Polariseq. Nothing is downloaded.

```python
import numpy as np
import pandas as pd

import polariseq as ps
```

## GSEA or ORA

| | `ps.tl.gsea` | `ps.tl.ora` |
|---|---|---|
| asks | do the genes of a set gather at one end of the ranking? | are there more significant genes in the set than a random draw would give? |
| needs | every tested gene, with a statistic that has a sign | the significant genes, and the genes that were tested |
| threshold | none | `max_adj_p`, and `min_abs_log2fc` if you give it |
| use it when | you have the whole table | you only have a list of genes, or you want to say which pathways your hits belong to |

With a whole table, use GSEA. It can find a set whose genes all shift a little, none of them enough to
pass a threshold, and its answer does not depend on where you put the threshold.

## What the p-values mean

**Both tests treat genes as independent, and genes are not.** The genes of one pathway are often
co-expressed: they rise and fall together from sample to sample. A set of such genes reaches the top
of a ranking by chance more often than a set of unrelated genes of the same size, so its p-value is
too small. Read the result as a ranking of pathways, and do not read `adj_p_value` as the share of false
findings you can expect. A finding worth reporting should hold in the genes themselves: look at the
leading edge.

**Marker p-values from cells are not evidence across donors.** `ps.tl.rank_genes_groups` treats every
cell as an independent observation. Enrichment of a marker ranking says what a cluster expresses. It
says nothing about whether the same would hold in another donor. To compare conditions, use
pseudobulk or bulk samples, with donors as replicates.

## Bulk RNA-seq

Test the genes as in [bulk RNA-seq](bulk-rna-seq.md), then give the table to `ps.tl.gsea`:

```python
data = ps.bulk.read_counts("counts.csv", samples="samples.csv", gene_names="gene_name")
res = ps.bulk.compare(data, "~ donor + condition", contrast=("condition", "treated", "control"))

enriched = ps.tl.gsea(res)
enriched[["set", "size", "nes", "adj_p_value", "leading_edge"]].head(10)
```

A positive `nes` means the set's genes are toward the top of the ranking: higher in `treated` than in
`control`. A negative one means lower. Draw the top sets, and then one set in detail:

```python
ps.pl.enrichment(enriched, save="pathways.png")
ps.pl.gsea_curve(res, "HALLMARK_INTERFERON_GAMMA_RESPONSE", save="interferon.png")
```

To ask which pathways the significant genes belong to, use ORA. `direction="separate"` tests the genes
that go up and those that go down apart, and the background is every gene that was tested:

```python
over = ps.tl.ora(res, direction="separate", min_abs_log2fc=0.5)
over[["direction", "set", "overlap", "size", "fold_enrichment", "adj_p_value"]].head(10)
```

## Pseudobulk

A [comparison of conditions](compare-conditions.md) gives one ranking for each cell type. Each is tested
apart, and `cell_type` and `condition` lead the result. Here `adata` is a clustered analysis with
`condition`, `donor` and `cell_type` in `obs`:

```python
res = ps.tl.compare_conditions(adata, "condition", "control",
                               groupby="cell_type", sample_key="donor")

enriched = ps.tl.gsea(res)
enriched[enriched["adj_p_value"] < 0.05].groupby("cell_type", observed=True).head(3)
```

```python
ps.pl.enrichment(enriched)  # sets in rows, one column for each cell type
ps.pl.gsea_curve(res[res["cell_type"] == "CD14+ Monocytes"], "HALLMARK_INTERFERON_ALPHA_RESPONSE")
```

Adjusted p-values are Benjamini-Hochberg within each comparison, not across them.

## Markers of a cluster

GSEA needs every gene, and `rank_genes_groups` stores 50 for each cluster by default. Store them all,
and give `ps.tl.gsea` the analysis itself:

```python
ps.tl.rank_genes_groups(adata, groupby="leiden", method="wilcoxon", n_genes=adata.n_vars)
pathways = ps.tl.gsea(adata)
pathways.groupby("group").head(3)
```

A table from `ps.get.markers(adata, n=adata.n_vars)` with no filters works the same way. If genes are
missing, `gsea` stops and says so. On a disk-backed analysis `adata.n_vars` is not the number of genes;
the error names the number to pass.

To test only the genes that mark each cluster, use ORA on the ones that go up:

```python
ps.tl.ora(adata, direction="up", min_abs_log2fc=1).groupby("group").head(3)
```

With thousands of cells a great many genes are significant, so set `min_abs_log2fc` or a stricter
`max_adj_p`.

## Tables from other tools

DESeq2's table is ranked by `stat` and limma's by `t`. The genes are read from a `symbol` or `gene`
column, or from the row names:

```python
deseq = pd.read_csv("deseq2_results.csv", index_col=0)
ps.tl.gsea(deseq).head()
```

edgeR's table has no statistic with a sign, so make one and name it with `by=`:

```python
edger = pd.read_csv("edger_results.csv", index_col=0)
edger["signed"] = np.sign(edger["logFC"]) * -np.log10(edger["PValue"])
ps.tl.gsea(edger, by="signed").head()
```

The sets use gene symbols. A table of Ensembl or Entrez ids is refused: add a column of symbols and
pass its name as `gene_column=`.

## Other species and other gene sets

The species of the Hallmark sets is read from how the gene names are written. Pass `species="mouse"` or
`species="human"` to set it. For any other collection, or any other organism, give a GMT file
(also `.gmt.gz`) or a dict:

```python
ps.tl.gsea(deseq, sets="my_sets.gmt")
mine = {"interferon": ["ISG15", "IFI6", "MX1", "OAS1", "STAT1", "IRF7", "IFIT1", "IFIT3"],
        "cell cycle": ["MKI67", "TOP2A", "CDK1", "CCNB1", "PCNA", "MCM2", "MCM5", "TYMS"]}
ps.tl.ora(deseq, sets=mine)

hallmark = ps.gene_sets()  # {set name: genes}; ps.gene_sets(species="mouse") for mouse
len(hallmark), hallmark["HALLMARK_APOPTOSIS"][:3]
```

A plain list of genes works with ORA when you say which genes were tested:

```python
res = ps.bulk.compare(data, "~ donor + condition", contrast=("condition", "treated", "control"))
genes = res.loc[res["adj_p_value"] < 0.05, "symbol"]
ps.tl.ora(genes, background=res["symbol"]).head()
```

## Read the result

| column | GSEA | ORA |
|---|---|---|
| `set`, `size` | the set, and how many of its genes were tested | the same |
| `es`, `nes` | the enrichment score, and the score over the mean score of random sets of the same size | |
| `leading_edge` | the genes that make up the score | |
| `log2err` | expected error of log2 of `p_value`; empty where it is not estimated | |
| `overlap`, `selected`, `background` | | genes in both; genes selected; genes tested |
| `fold_enrichment` | | `overlap` over what a random draw would give |
| `genes` | | the genes in both |
| `p_value`, `adj_p_value` | of the set; adjusted within the comparison | the same |

`result.attrs` records the settings, the gene set release, and how many genes were ranked or dropped and
how many sets were skipped for their size. Keep it with the table: `to_csv` does not write it.

## Notes

- Sets with fewer than `min_size` or more than `max_size` of their genes among the tested ones are not
  tested. The defaults are 15 to 500 for GSEA and 5 to 500 for ORA.
- A p-value is never 0. The smallest reported is 1e-50.
- GSEA draws random gene sets. The same `seed` gives the same result again; another seed gives slightly
  different p-values.
- A gene listed twice keeps the row with the largest statistic, and genes with no statistic are left out.
- ORA does not correct for gene length or expression level, which change how easily a gene is found
  significant.
- There are no scores for single cells or single samples.

See also: [`ps.tl.gsea`](../api/tl/gsea.md), [`ps.tl.ora`](../api/tl/ora.md),
[`ps.pl.enrichment`](../api/pl/enrichment.md), [`ps.pl.gsea_curve`](../api/pl/gsea_curve.md),
[Gene-set enrichment](../METHODS.md#gene-set-enrichment).

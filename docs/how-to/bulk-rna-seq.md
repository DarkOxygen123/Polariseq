# Bulk RNA-seq from count tables

Start from a table of counts and a sample sheet, check the samples, test which genes differ between
groups, and draw the figures. Aligning or quantifying reads is not part of this: use the output of
featureCounts, salmon, kallisto or a similar tool.

```python
import pandas as pd

import polariseq as ps
```

## The sample sheet

One row per sample. The `sample` column holds the sample names; the other columns describe the
samples. This is `samples.csv`:

```text
sample,condition,donor,batch,genotype
d1_control,control,d1,b1,WT
d1_treated,treated,d1,b1,WT
d2_control,control,d2,b1,WT
d2_treated,treated,d2,b1,WT
d3_control,control,d3,b2,KO
d3_treated,treated,d3,b2,KO
d4_control,control,d4,b2,KO
d4_treated,treated,d4,b2,KO
```

The rows are matched to the counts by name, never by position. A sample with counts and no row in
the sheet is an error that names it. A row with no counts is left out with a warning.

## Read the counts

Use the reader for the files you have:

| you have | reader |
|---|---|
| the gene table of featureCounts | `ps.bulk.read_featurecounts` |
| a csv or tsv with one row per gene (also gzipped) | `ps.bulk.read_counts` |
| one `quant.sf` per sample from salmon | `ps.bulk.read_salmon` |
| one `abundance.tsv` per sample from kallisto | `ps.bulk.read_kallisto` |
| a pandas DataFrame | `ps.bulk.from_frame` |

For featureCounts, the BAM paths in the header become sample names
(`aligned/d1_control.sorted.bam` is read as `d1_control`):

```python
data = ps.bulk.read_featurecounts("counts.txt", samples="samples.csv")
data
```

For a plain count table, name the column that holds gene symbols:

```python
data = ps.bulk.read_counts("counts.csv", samples="samples.csv", gene_names="gene_name")
```

Salmon and kallisto report transcripts. Give a `tx2gene` table (transcript id in the first column,
gene id in the second) to add them up to genes. By default the gene counts are corrected for
transcript length (`lengthScaledTPM`); `counts="raw"` keeps the estimated counts.

```python
names = list(pd.read_csv("samples.csv")["sample"])

data = ps.bulk.read_salmon({s: f"salmon/{s}/quant.sf" for s in names},
                           tx2gene="tx2gene.csv", samples="samples.csv")

data = ps.bulk.read_kallisto({s: f"kallisto/{s}/abundance.tsv" for s in names},
                             tx2gene="tx2gene.csv", samples="samples.csv")
```

The rest of this page uses the featureCounts table. featureCounts gives gene ids and no symbols.
Add symbols from your own annotation, so that tables and figures show them:

```python
data = ps.bulk.read_featurecounts("counts.txt", samples="samples.csv")
symbols = pd.read_csv("gene_symbols.csv", index_col="gene_id")["symbol"]
data.genes["symbol"] = symbols.reindex(data.genes.index)
```

## Check the samples

```python
ps.bulk.qc(data)
```

| column | what it is | look for |
|---|---|---|
| `library_size` | total counts | a sample far below the others |
| `genes_detected` | genes with at least one read | a sample with far fewer genes |
| `top_share` | share of the counts in the 50 largest genes | a high value: a few genes take up the library |
| `tmm_factor` | composition correction used in testing | a value far from 1 |
| `mito_share` | share of counts in mitochondrial genes (when they can be recognized) | a sample much higher than the rest, which can mean poor RNA |

Then plot the samples on their first two principal components:

```python
ps.pl.sample_pca(data, color="condition")
ps.pl.sample_pca(data, color="batch")
```

Samples of one group should lie together. A sample that lies with the other group may be mislabeled:
check the lab records. If the samples separate by batch or by donor, put that column in the design.
To remove a sample that failed, use `data = data.drop("d2_treated")`, and say in your report that you
did and why.

## Choose the design

The design is a formula over the columns of the sample sheet, written as in R.

| your experiment | formula |
|---|---|
| two or more groups | `~ condition` |
| samples processed in batches | `~ batch + condition` |
| the same donor before and after treatment (paired) | `~ donor + condition` |
| two factors and their interaction | `~ genotype * condition` |

A column of numbers, such as age, enters as a slope. If the numbers are labels (batch 1, 2, 3),
write `C(batch)`. A batch can only be adjusted for if each batch holds samples of more than one
condition. If all treated samples were in one batch and all controls in another, the two cannot be
told apart, and `compare` stops and names the columns.

## Test for differences

```python
res = ps.bulk.compare(data, "~ batch + condition", contrast=("condition", "treated", "control"))
res.head(10)
```

The contrast is `(column, level, reference)`. **A positive `log2_fold_change` means the gene is
higher in `level` (here `treated`) than in `reference` (here `control`).** A value of 1 is twice as
high, and -1 is half. The `comparison` column repeats the direction: `treated vs control`.

For paired samples, put the donor in the formula. Each donor is then compared with itself:

```python
paired = ps.bulk.compare(data, "~ donor + condition", contrast=("condition", "treated", "control"))
```

### Several comparisons at once

Make one column that names each combination, and give a dict of name to contrast. The last one below
asks whether the response to treatment differs between the genotypes:

```python
data.samples["group"] = data.samples["genotype"] + "_" + data.samples["condition"]

groups = ps.bulk.compare(data, "~ 0 + group", contrast={
    "treatment in WT": ("group", "WT_treated", "WT_control"),
    "treatment in KO": ("group", "KO_treated", "KO_control"),
    "KO response minus WT response": {
        "groupKO_treated": 1, "groupKO_control": -1,
        "groupWT_treated": -1, "groupWT_control": 1,
    },
})
groups.groupby("comparison").head(3)
```

The names of the coefficients are those of R's `model.matrix` (`groupKO_treated`). The p-values are
adjusted within each comparison, not across them. A combination such as the last one is fitted exactly;
limma's `contrasts.fit` approximates it under voom, so its t statistics can differ, by up to 40% in our tests.

### voom or trend

- `method="voom"` (the default) gives every count its own weight. Use it when unsure, and always
  when library sizes differ a lot (more than about threefold).
- `method="trend"` takes log-CPM values and lets the variance depend on the expression level. It
  suits samples with similar library sizes.

```python
trend = ps.bulk.compare(data, "~ batch + condition", contrast=("condition", "treated", "control"),
                        method="trend")
```

Choose the method before you look at the results.

## Read the table

| column | meaning |
|---|---|
| `comparison` | what was compared, and in which direction |
| `gene`, `symbol` | the gene id, and its symbol when known |
| `log2_fold_change` | the difference on the log2 scale; positive is higher in the first group named |
| `mean_expression` | average log2 counts per million over all samples |
| `t` | the moderated t statistic |
| `p_value` | the p-value of this gene alone |
| `adj_p_value` | adjusted for the number of genes tested (Benjamini-Hochberg); use this one |

```python
significant = res[(res["adj_p_value"] < 0.05) & (res["log2_fold_change"].abs() >= 1)]
up = significant[significant["log2_fold_change"] > 0]
down = significant[significant["log2_fold_change"] < 0]
print(len(up), "genes up and", len(down), "down in treated")
print(res.attrs["genes_tested"], "of", res.attrs["genes_total"], "genes were tested")
res.to_csv("treated_vs_control.csv", index=False)
```

Genes with too few counts are removed before testing, so they are not in the table. The cut on the
size of the fold change is applied after the test: the adjusted p-value says that a gene differs, not
that it differs by more than twofold.

## Draw the figures

```python
ps.pl.volcano(res, save="volcano.png")
ps.pl.ma(res, save="ma.png")
ps.pl.mean_variance(res, save="mean_variance.png")

ps.pl.volcano(groups, "treatment in KO")  # name the comparison when the table holds several
```

- **Volcano:** fold change against significance, with the most significant genes named.
- **MA:** fold change against average expression. Most genes should lie around zero. A cloud that is
  shifted up or down needs a second look at the normalization.
- **Mean-variance:** the trend voom fitted. A smooth fall from left to right is usual. A rise at the
  left end says that genes with very low counts were kept.

## Limits

- Counts only. There is no alignment or quantification step.
- Not for values that are already normalized (TPM, FPKM, CPM) or log transformed. Tables that look
  like that are refused.
- A comparison needs replicates: more than one sample in a group.
- Donors are handled as a column of the design. There are no random effects (limma's
  `duplicateCorrelation`), so a design in which each donor belongs to one group only cannot account
  for repeated samples of a donor.
- DESeq2's and edgeR's count models are not included. The table is saved as csv, so it can go to other
  tools. To ask which pathways change, see [gene-set enrichment](enrichment.md).

See also: [`ps.bulk`](../api/bulk/index.md), [`ps.pl.volcano`](../api/pl/volcano.md),
[Bulk RNA-seq testing](../METHODS.md#bulk-rna-seq-testing).

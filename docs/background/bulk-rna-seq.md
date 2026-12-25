# Bulk RNA-seq testing

A bulk experiment has few samples and many genes. This page explains how `ps.bulk.compare` gets a
usable p-value for each gene from so little. The steps to run are in
[Bulk RNA-seq from count tables](../how-to/bulk-rna-seq.md).

## Which genes are tested

A gene with a handful of reads cannot show a difference, whatever its biology. Testing it anyway makes
the correction for multiple tests harsher on every other gene. Such genes are removed first. The limit
follows the size of the smallest group in the design and never looks at which group is higher.

## Making samples comparable

A sample sequenced twice as deep has about twice the counts, so counts are divided by the library size.
That is not always enough. If a few genes take up much of one library, all its other genes look lower.
TMM estimates a correction for each sample from the genes that change least, and `ps.bulk.qc` reports it
as `tmm_factor`.

## Counts are not equally precise

The log of a small count varies more between replicates than the log of a large one. A test that ignores
this trusts weak genes too much. The two methods deal with it in different ways:

- `voom` fits a curve of the spread against the mean count, and gives every single count a weight from
  that curve. The same gene can weigh more in a deep sample than in a shallow one. That is why voom is
  the choice when library sizes differ a lot.
- `trend` gives no weights. It lets the expected variance of a gene follow the gene's mean expression.
  All samples count the same, which suits libraries of similar size.

`ps.pl.mean_variance` draws the curve that voom fitted.

## Borrowing strength across genes

With three samples in each group, one gene's own variance is a poor estimate. Some genes look very
steady by luck and would come out as significant. The moderated t-test pulls each gene's variance
toward the value expected from all genes. The pull is strong with few samples and weak with many.

## The design

The formula says what else differs between the samples. In `~ batch + condition`, the conditions are
compared at equal batch. In `~ donor + condition`, each donor is compared with itself, which removes the
differences between donors from the noise.

No formula can repair an experiment in which batch and condition are the same split. `compare` stops
there and names the columns. There are also no random effects, so repeated samples of a donor who belongs
to one group only cannot be accounted for.

## The adjusted p-value

Among 10,000 genes with no difference at all, about 500 have a p-value under 0.05. The
Benjamini-Hochberg adjustment corrects for that. If you keep the genes with `adj_p_value` below 0.05,
about 5% of them are expected to be false. The adjustment runs within each comparison, not across
several.

A small adjusted p-value says that a gene differs. It does not say that the difference is large, so read
it together with `log2_fold_change`.

## Agreement with edgeR and limma

The steps follow edgeR and limma, and the results were compared with both on generated data. The numbers,
and the one kind of contrast where limma approximates and Polariseq does not, are in
[Methods](../METHODS.md#bulk-rna-seq-testing).

See also: [Choose the methods](../how-to/choosing-methods.md), [`ps.bulk`](../api/bulk/index.md).

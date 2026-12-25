# Methods and optimizations

The engineering shared by every step, then each algorithm: the published method it is based on and how
this implementation computes it. Code adapted from other projects is credited, with its license, in
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). Full citations are in [References](#references).

**Contents:** [Optimizations](#optimizations) · [Gene selection](#default-preprocessing) ·
[PCA](#randomized-pca) · [Harmony](#harmony) · [NN-Descent](#nn-descent) · [Leiden](#leiden) ·
[Paris](#paris-hierarchy) · [UMAP](#umap) · [UMAP initialization](#multilevel-spectral-umap-initialization) ·
[Scrublet](#scrublet) · [Marker genes](#marker-genes) · [Gene scores](#gene-scores) ·
[Cell types](#cell-type-annotation) · [Pseudobulk](#pseudobulk-testing) · [Bulk RNA-seq](#bulk-rna-seq-testing) · [PAGA](#cluster-graph) ·
[Diffusion map and pseudotime](#diffusion-map-and-pseudotime) · [Comparing analyses](#comparing-analyses) · [References](#references)

## Optimizations

**A compressed copy of the counts.** Out of core, the counts are copied once into a store on disk that
takes a little over one byte per stored value, against eight uncompressed. Nothing is lost: results
match those from an uncompressed copy, and each part of the store is checked when it is read.

Rust: <a href="../rust/api/polariseq_core/store/"><code>polariseq_core::store</code></a>

**A memory budget.** You set how much memory and how many threads Polariseq may use
(`ps.set_budget`). Each step works through the data in blocks sized to fit, and `ps.plan` tells you the
peak memory of every step before anything runs.

Python: [`ps.set_budget`](api/ps/set_budget.md), [`ps.plan`](api/ps/plan.md)

**Fast file reading.** Opening an `.h5ad` file unpacks its compressed parts on every core at once.

Rust: <a href="../rust/api/polariseq_io/h5ad/"><code>polariseq_io::h5ad</code></a>

**Repeatable arithmetic.** PCA, the neighbor graph and UMAP add their numbers up in a fixed order, so a
run gives the same result every time.

Rust: <a href="../rust/api/polariseq_core/rowblocks/"><code>polariseq_core::rowblocks</code></a>

## Algorithms

### Quality control

*Outlier limits follow scater's `isOutlier` (McCarthy et al. 2017).*

`calculate_qc_metrics` counts each cell's total counts and detected genes, and the share of its counts
from mitochondrial, ribosomal and haemoglobin genes, in one pass over the data, in memory or out of core.
Gene names are matched in any case, so the same defaults work for human and mouse data. The ribosomal
pattern takes the cytosolic ribosomal proteins and leaves out the RPS6 kinases and the mitochondrial
ribosome. The haemoglobin pattern takes the globin chains and leaves out names such as `HBEGF`.

`filter_cells(nmads=...)` sets the limits from the data rather than by hand. A cell is removed when the
log of its total counts or of its detected genes lies more than `nmads` median absolute deviations from
the median, or when its mitochondrial share lies that far above the median. The deviation is scaled by
1.4826, so it estimates the standard deviation of normal data. With `batch_key`, medians and deviations
are taken in each sample, since sequencing depth often differs between samples.

Python: [`ps.pp.calculate_qc_metrics`](api/pp/calculate_qc_metrics.md), [`ps.pp.filter_cells`](api/pp/filter_cells.md) · Rust: <a href="../rust/api/polariseq_core/preprocess/"><code>polariseq_core::preprocess</code></a>

### Default preprocessing

*Based on the dispersion-based gene selection of Seurat (Satija et al. 2015), as Scanpy implements it
(`flavor="seurat"`; Wolf et al. 2018). The renormalization follows Scarf (Dhapola et al. 2022).*

Polariseq keeps the 2,000 most variable genes, choosing only among genes detected in more than 1% of the
cells, so that genes seen in a handful of cells do not crowd out the informative ones. Each cell is then
normalized again over the selected genes, and each gene is scaled before PCA.
`ps.set_workflow("scanpy")` switches back to Scanpy's own steps, to compare the two step by step. With
`flavor="scarf"`, genes are ranked the way Scarf ranks them, against a smooth curve (LOWESS; Cleveland
1979) through the least variable genes.

Python: [`ps.pp.highly_variable_genes`](api/pp/highly_variable_genes.md), [`ps.pp.renormalize`](api/pp/renormalize.md) · Rust: <a href="../rust/api/polariseq_core/preprocess/"><code>polariseq_core::preprocess</code></a>, <a href="../rust/api/polariseq_core/lowess/"><code>polariseq_core::lowess</code></a>

### Seurat v3 gene selection

*Based on the gene selection of Seurat v3 (Stuart et al. 2019), as Scanpy implements it
(`flavor="seurat_v3"`). The curve is the LOESS of Cleveland, Grosse & Shyu (1992).*

This ranking reads the raw counts. For each gene it takes the mean and variance of the counts, fits a
LOESS curve of log variance against log mean, and reads each gene's expected spread off that curve.
Counts are capped at mean + spread × √cells, so that a few extreme cells cannot make a gene look
variable, and genes are ranked by the variance of the capped counts over the expected one. With
`batch_key`, each batch gets its own curve and ranking, and genes are ordered by their median rank over
the batches where they make the top `n_top_genes`.

The LOESS is written in Rust and computed the way the netlib library behind scikit-misc computes it: the
range of the means is split into cells, a local quadratic is fitted only at the cell corners, and each
gene's value is joined between corners by a cubic. A local fit at every gene gives a slightly different
curve, and so different genes.

The curve jumps where two genes have the same mean, so the means must match Scanpy's to the last bit.
Without batches Scanpy takes them as a sum over the cells; with `batch_key` it takes a running mean over
each gene's nonzero counts in row order. The two round differently. Polariseq takes the means the same way
in each case. With the sum in batch mode, one curve value moved by up to 8 × 10⁻⁴ and 6 of 400 selected
genes changed.

On the 10,000-cell test file, against Scanpy 1.12.3 and scikit-misc 0.5.2, every gene's normalized
variance agrees within 10⁻¹² relative and the 400 selected genes are the same, with and without three
batches, for both flavors, in memory and out of core. Ranks can differ by one place, and only between
genes whose normalized variances tie: Scanpy orders ties with numpy's unstable sort, whose order depends
on the platform, while polariseq keeps the order of the genes.

Three cases differ from Scanpy on purpose or by necessity:

- The running mean follows the order of the rows, so the means match Scanpy's when the rows are in the
  same order.
- Scanpy computes a dense matrix's batch means another way, which Polariseq does not repeat.
- In a very small batch the local fit can be close to singular. scikit-misc stops there. Polariseq keeps
  the least-squares fit that its pseudo-inverse gives.

Python: [`ps.pp.highly_variable_genes`](api/pp/highly_variable_genes.md) · Rust: <a href="../rust/api/polariseq_core/hvg_v3/"><code>polariseq_core::hvg_v3</code></a>, <a href="../rust/api/polariseq_core/loess/"><code>polariseq_core::loess</code></a>

### Analytic Pearson residuals

*Lause, Berens & Kobak (2021), Genome Biology, as Scanpy implements it in `scanpy.experimental.pp`.*

The expected count of a gene in a cell is the gene's total times the cell's total over the total of all
counts. The residual is the observed count minus the expected one, divided by the standard deviation of a
negative binomial with that mean, sqrt(mu + mu²/theta), and clipped to ±clip. `theta` is 100 by default, and
`theta=np.inf` gives the Poisson model.

`flavor="pearson_residuals"` ranks genes by the variance of their residuals. The full residual matrix is
dense, so it is not built. A zero count's residual depends only on the cell's total, so cells with the same
total are handled together to get each gene's sums as if all its counts were zero. A second pass over the
stored counts corrects those sums for the nonzero ones. The result is exact and does not depend on the
number of threads. With `batch_key`, each batch is ranked on its own, and genes are ordered by the number
of batches where they make the top `n_top_genes`, then by their median rank there.

`ps.pp.normalize_pearson_residuals` replaces the matrix with the residuals, as dense float32. The sums are
taken over the genes in the matrix, so it is run after gene selection. A matrix larger than the memory
budget is refused.

On the 10,000-cell test file, against Scanpy 1.12.3, every residual variance agrees within 10⁻¹³
relative and the 400 selected genes and their ranks are the same, with and without three batches, in
memory and out of core. Normalized values equal Scanpy's exact ones rounded to float32 when Scanpy is
given float64 counts. Given float32 counts, Scanpy rounds on the way and the two differ by up to
2.2 × 10⁻⁷ relative.

Differences from Scanpy:

- With `clip=None` and a `batch_key`, Scanpy sets the clip to the square root of the cell count of the
  first batch in sorted order and uses it for every later batch. Polariseq clips each batch at the square
  root of its own cell count, so results do not depend on batch names. Pass `clip` to get the same
  numbers from both.
- A cell with no counts, or a gene with no counts, has an expected count of zero. Scanpy divides zero by
  zero in that case and returns NaN. Polariseq gives a residual of 0.

Python: [`ps.pp.highly_variable_genes`](api/pp/highly_variable_genes.md), [`ps.pp.normalize_pearson_residuals`](api/pp/normalize_pearson_residuals.md) · Rust: <a href="../rust/api/polariseq_core/hvg_pearson/"><code>polariseq_core::hvg_pearson</code></a>

### Randomized PCA

*Based on Halko, Martinsson and Tropp (2011), with block Krylov iteration (Musco and Musco 2015).*

Finds the top principal components with a randomized method that needs only a few passes over the data.
The matrix stays sparse the whole time. For the smaller matrix of selected genes, an exact method is
used.

Python: [`ps.pp.pca`](api/pp/pca.md) · Rust: <a href="../rust/api/polariseq_core/pca/"><code>polariseq_core::pca</code></a>, <a href="../rust/api/polariseq_core/rsvd/"><code>polariseq_core::rsvd</code></a>

### Harmony

*Based on Korsunsky et al. (2019), harmony-pytorch and R harmony's documented options.*

Corrects the principal components so that cells from different batches mix while cell types stay apart.
Polariseq's version keeps only one large working array, so memory stays low on large datasets, and it
gives the same result at any thread count. Its corrections differ from harmonypy's no more than
harmonypy's own runs differ from each other with different seeds.

Python: [`ps.pp.harmony_integrate`](api/pp/harmony_integrate.md) · Rust: <a href="../rust/api/polariseq_core/harmony/"><code>polariseq_core::harmony</code></a>

### NN-Descent

*Based on Dong, Moses and Li (2011), as pynndescent implements it.*

Finds each cell's nearest neighbors approximately, which is far faster than comparing every pair of
cells. It is used above 10,000 cells. Smaller datasets use an exact search. Memory stays within the
budget, and the graph is the same at any thread count.

Python: [`ps.pp.neighbors`](api/pp/neighbors.md) · Rust: <a href="../rust/api/polariseq_core/nndescent/"><code>polariseq_core::nndescent</code></a>

### Leiden

*Based on Traag, Waltman and van Eck (2019) and their CWTS networkanalysis implementation.*

Groups cells into clusters that are densely connected in the neighbor graph. Polariseq's version works
on plain arrays, which keeps it fast and light on memory, and draws its random numbers from a single
seeded stream, so the same graph and seed always give the same clusters. `method="fast"` runs the
earlier Louvain method (Blondel et al. 2008) on the same graph.

Python: [`ps.tl.leiden`](api/tl/leiden.md) · Rust: <a href="../rust/api/polariseq_core/clustering/"><code>polariseq_core::clustering</code></a>, <a href="../rust/api/polariseq_core/louvain/"><code>polariseq_core::louvain</code></a>

### Paris hierarchy

*Based on Bonald et al. (2018), as scikit-network implements it (Bonald et al. 2020); balanced cut from
Scarf (Dhapola et al. 2022).*

Builds the whole tree of clusters in one pass over the graph, from single cells up to one cluster.
Cutting the tree at different heights gives clusterings at any resolution without clustering again. The
tree matches scikit-network's exactly.

Python: [`ps.tl.paris`](api/tl/paris.md) · Rust: <a href="../rust/api/polariseq_core/hierarchy/"><code>polariseq_core::hierarchy</code></a>

### UMAP

*Based on McInnes, Healy and Melville (2018) and umap-learn (McInnes et al. 2018).*

Draws the cells in two dimensions so that neighbors in the graph stay close. The graph UMAP needs is
built once and shared by its two stages, the starting layout and the optimization. The optimization
runs on all threads. `deterministic=True` runs it on one thread, giving the same layout every time.

Python: [`ps.tl.umap`](api/tl/umap.md) · Rust: <a href="../rust/api/polariseq_core/umap/"><code>polariseq_core::umap</code></a>

### Multilevel spectral UMAP initialization

*Builds on the spectral start of umap-learn and on multiscale eigenvector computation for large graphs
(Koren, Carmel and Harel 2002).*

UMAP refines a starting layout, and a good start keeps related cell types near each other. The standard
start is slow to compute exactly for millions of cells. Polariseq first groups similar cells, computes
the start for the much smaller graph between groups, places each cell at its group's position and then
smooths the positions over the full graph. This takes seconds for millions of cells and keeps the
large-scale structure of the data.

Python: [`ps.tl.umap`](api/tl/umap.md) · Rust: <a href="../rust/api/polariseq_core/umap/"><code>polariseq_core::umap</code></a>

### Scrublet

*Based on Wolock, Lopez and Klein (2019) and its reference implementation; genes are selected by the
v-score of Klein et al. (2015).*

Finds droplets that held two cells. Doublets are simulated by adding up random pairs of cells, and each
real cell is scored by how many simulated doublets are among its nearest neighbors. Polariseq's version
never stores the simulated doublets themselves, only 30 numbers per cell, and scores batches in
parallel: 443,797 cells in 141 batches took 22 s on 8 cores, against 71 s for the original tool on 8
processes.

Python: [`ps.pp.scrublet`](api/pp/scrublet.md) · Rust: <a href="../rust/api/polariseq_core/doublets/"><code>polariseq_core::doublets</code></a>

### Marker genes

*Based on Welch's t-test (Welch 1947) and the Wilcoxon rank-sum test (Mann and Whitney 1947), as Scanpy's
`rank_genes_groups` applies them, with Benjamini–Hochberg adjusted p-values (Benjamini and Hochberg 1995).*

Compares each cluster with the other cells, or with one chosen cluster, gene by gene, and adjusts the
p-values over all genes. The t-test takes its p-values from the t distribution with Welch's degrees of
freedom. The rank-sum test uses the normal approximation, with an optional correction for ties. Log fold
changes are those Scanpy reports: log2 of the ratio of the group means of `expm1` of the data.

The t-test needs only per-cluster sums, so one pass over the data is enough. Ranks need every value of a
gene at once. Most values are zero, and the zeros of a gene tie at one known rank, so only the nonzero
values are sorted. On a matrix that stays on disk they are streamed for a run of genes at a time, each run
small enough for a fixed memory budget, and the result does not depend on the budget. Every statistic
matches Scanpy 1.12 to within 2 × 10⁻⁴ relative on a 10,000-cell test set, for both tests, against the
rest and against one group.

Python: [`ps.tl.rank_genes_groups`](api/tl/rank_genes_groups.md) · Rust: <a href="../rust/api/polariseq_core/de/"><code>polariseq_core::de</code></a>

### Gene scores

*After Seurat's module score (Tirosh et al. 2016).*

Scores each cell for a gene set: its average expression of those genes, minus its average over control
genes of similar expression. Genes are ranked by their mean over cells and cut into 25 equal bins.
For each bin that holds a gene of the set, 50 genes of that bin are drawn as controls. The bins and
the random draws are Scanpy's, so with the same seed the scores equal `scanpy.tl.score_genes`.

Python: [`ps.tl.score_genes`](api/tl/score_genes.md)

### Cell type annotation

*Based on ScType (Ianevski, Giri and Aittokallio 2022) and the Cell Marker Accordion (Busarello et al.
2025).*

Names clusters from marker genes in published databases. Every cell is scored for every cell type: a
marker counts more when many sources name it and when few cell types share it, and genes a cell type
should not express count against it. Scoring takes two passes over the data, in memory or out of core.

Python: [`ps.tl.auto_annotate`](api/tl/auto_annotate.md) · Rust: <a href="../rust/api/polariseq_core/annotate/"><code>polariseq_core::annotate</code></a>

### Pseudobulk testing

*Based on edgeR and limma (Robinson, McCarthy and Smyth 2010; Ritchie et al. 2015): the expression filter
of Chen, Lun and Smyth (2016), TMM normalization (Robinson and Oshlack 2010) and limma-trend testing
(Smyth 2004; Law et al. 2014; Phipson et al. 2016).*

Compares conditions within each cell type with the donors as replicates. Counts are added up per donor,
condition and cell type, and the sums are tested as bulk RNA-seq samples, the way edgeR and limma test
them. The results match edgeR's and limma's: the same genes, with p-values within 1e-11, on 350
generated datasets. The raw counts are read once, from memory or from the store on disk.

With `covariates`, the linear model of each cell type also holds properties of the samples, as in
limma's `model.matrix(~ sex + age + condition)`. A numeric column enters as one number. Any other
column enters as one indicator for each value after the first. The expression filter still groups the samples
by condition. A column that adds nothing in a cell type is left out there, and a condition that cannot
be told apart from the covariates or replicates is not tested. Log fold changes, t statistics and
p-values match limma's within 1e-11 on generated datasets.

Python: [`ps.tl.compare_conditions`](api/tl/compare_conditions.md), [`ps.get.pseudobulk`](api/get/pseudobulk.md) · Rust: <a href="../rust/api/polariseq_core/pseudobulk/"><code>polariseq_core::pseudobulk</code></a>

### Bulk RNA-seq testing

*Based on edgeR, limma-voom and limma-trend (Robinson, McCarthy and Smyth 2010; Ritchie et al. 2015): the
expression filter of Chen, Lun and Smyth (2016), TMM normalization (Robinson and Oshlack 2010), voom (Law
et al. 2014) and moderated t-tests (Smyth 2004; Phipson et al. 2016). Transcript estimates are added up to
genes after Soneson, Love and Robinson (2015).*

For count tables of bulk samples. Genes with too few counts for the design are removed, as edgeR's
`filterByExpr` does. Library sizes are summed again over the genes kept and scaled by TMM. With
`method="voom"`, a first fit gives each gene's residual spread. A lowess curve of that spread against the
mean log count gives every count a precision weight, and the weighted linear model is fitted. With
`method="trend"` the model is fitted to log-CPM values and the prior variance follows the mean expression.
Both end with limma's moderated t-test and Benjamini-Hochberg adjustment within each comparison. The
span of voom's curve is chosen from the number of genes tested by the rule limma documents for
`chooseLowessSpan`, which is the default of `voom` in limma 3.68. `span=0.5` gives the fixed span.

On generated data the results were compared with edgeR 4.10.5 and limma 3.68.5. For a paired design
(12 samples, 6,692 genes tested) voom kept the same genes, log2 fold changes and t statistics agreed within
2×10⁻¹³, and p-values within 10⁻¹² relative. Smaller tests compare both methods, the TMM factors and the
log-CPM values.

A contrast that is a combination of coefficients is fitted exactly, as a coefficient of a re-written
design. limma's `contrasts.fit` uses an approximation when there are weights and the design is not orthogonal, so
its voom numbers for such a contrast can differ: by up to 40% in t on the small generated datasets of our
tests. To compare the two, write the design so that the comparison is a coefficient.

For salmon and kallisto files, `lengthScaledTPM` multiplies each gene's TPM by its mean transcript length
over the samples and scales each sample to its number of estimated reads, as tximport's manual describes that
option. A gene's length in a sample is the mean of its transcripts' lengths weighted by TPM. Samples in which
the gene has no TPM are left out of its average, which is our own choice. The counts have not been compared
with tximport's output.

Python: [`ps.bulk`](api/bulk/index.md) · Rust: <a href="../rust/api/polariseq_core/bulk/"><code>polariseq_core::bulk</code></a>

### Gene-set enrichment

*Preranked gene set enrichment analysis (Subramanian et al. 2005) with the adaptive multilevel splitting of
Korotkevich et al. for small p-values, and the hypergeometric test. The gene sets shipped
are the MSigDB Hallmark collection (Liberzon et al. 2015), releases 2025.1.Hs and 2025.1.Mm.*

`ps.tl.gsea` and `ps.tl.ora` read a table of differential expression and test each comparison in it on its
own. Rows with no name or no value are dropped. A gene listed twice keeps the row with the largest absolute
statistic.

For GSEA the genes are ranked by the test statistic, highest first, with equal values in the order of their
names. The score of a set is the largest deviation from zero of a running sum that rises at each gene of the
set, in proportion to the absolute statistic to the power `exponent`, and falls evenly at every other gene.
The null of a set of *k* genes is the score of random sets of *k* genes. The normalized score is the score
divided by the mean of the null scores of the same sign. With `permutations` random sets the p-value is
(sets at least as extreme + 1) / (sets of the same sign + 1). Where the multilevel estimate has the smaller
expected error it is used instead, down to 10⁻⁵⁰. A p-value at that floor means 10⁻⁵⁰ or smaller. The rule
that chooses between the two estimates and their expected errors are those of fgsea (MIT).

ORA takes the genes with an adjusted p-value of at most `max_adj_p` and asks for the probability that a
random draw of as many genes holds at least as many of the set. The draw is from the genes tested, not from
the genome.

P-values of both are adjusted by Benjamini-Hochberg over the sets tested within each comparison. With
`direction="separate"`, the up and down lists of a comparison are adjusted together. Both tests treat genes
as independent. Genes of one pathway are often correlated, so the p-values are too small for such sets.

On generated data, scores matched `fgsea::calcGseaStat` of fgsea 1.38.0 within 10⁻¹⁵. Over 300 seeds
and 21 sets, mean normalized scores were within 0.0043 of fgsea's and mean log₁₀ p-values within 0.155. The
largest differences were at p-values near 10⁻²³, where ours were slightly larger. Above about 10⁻⁹ they were
at most 0.04. Against exact values, the mean log₁₀ p-value was within 0.034 down to about 10⁻⁹, but too low by
0.29 at 10⁻²⁷ and 0.64 at 10⁻³³, so read p-values that small as orders of magnitude. The p-values of six
sets of 6 from 30 genes were within 1.4 standard errors of the values from counting all 593,775 sets. ORA
matched R's `phyper` within 2×10⁻¹³ relative, down to p-values of 10⁻³⁰⁶.

Python: [`ps.tl.gsea`](api/tl/gsea.md), [`ps.tl.ora`](api/tl/ora.md), [`ps.gene_sets`](api/ps/gene_sets.md) · Rust: <a href="../rust/api/polariseq_core/enrichment/"><code>polariseq_core::enrichment</code></a>

### Cell-type proportions

*After propeller (Phipson et al. 2022), with linear models and empirical Bayes (Smyth 2004).*

Tests whether the share of each cell type differs between conditions, with the donors as replicates.
For each sample (one donor under one condition), the share of its cells in each type is computed,
zero included. The shares are transformed, either to log odds after adding 0.5 to every count
(`"logit"`) or to the arcsine of their square root (`"asin"`), and each cell type is fitted with the
design used for pseudobulk testing. The variances of the cell types are moderated toward a common
value, without a trend on the mean. The moderation is ordinary, not robust, empirical Bayes.
Each condition is tested against the reference. propeller tests more than two groups together (ANOVA).
Benjamini–Hochberg adjustment runs over the cell
types of each condition. The results match those of limma's `lmFit` and `eBayes` on the same
transformed shares within 1e-11 on generated datasets.

Python: [`ps.tl.compare_proportions`](api/tl/compare_proportions.md) · Rust: <a href="../rust/api/polariseq_core/proportions/"><code>polariseq_core::proportions</code></a>

### Cluster graph

*PAGA, version 1.2 (Wolf et al. 2019).*

`ps.tl.paga` compares the edges between two groups of cells with the number expected if edges fell at
random. It takes the directed kNN graph (`obsp['distances']`, where only which cells are neighbors
matters). With n cells, n_i of them in group i and e_i edges leaving group i, the connectivity of i and j
is the number of edges between them, in either direction, over (e_i n_j + e_j n_i)/(n - 1), and at most 1.
`connectivities_tree` is the spanning forest of the largest connectivities, the minimum spanning tree of
their inverses, with each edge stored once. These are Scanpy's definitions.

`ps.tl.cluster_connectivity` is the simpler measure that was called `paga` here before: the edges between
two clusters, in both directions, over the number of cells in the two. It does not correct for chance.

Python: [`ps.tl.paga`](api/tl/paga.md), [`ps.tl.cluster_connectivity`](api/tl/cluster_connectivity.md) ·
Rust: <a href="../rust/api/polariseq_core/trajectory/"><code>polariseq_core::trajectory</code></a>

### Diffusion map and pseudotime

*Diffusion maps (Coifman & Lafon 2006) and diffusion pseudotime (Haghverdi et al. 2016), as Scanpy 1.12
computes them.*

`ps.tl.diffmap` builds a transition matrix from the connectivities K. With d_i the row sums of K,
K'_ij = K_ij/(d_i d_j) reduces the effect of sampling density. With z_i the row sums of K', the matrix is
T_ij = K'_ij/sqrt(z_i z_j). The components are the eigenvectors of T with the eigenvalues of largest
magnitude, listed in decreasing order.

- Each connected component of the graph has one stationary eigenvector, with eigenvalue 1. It is known
  exactly, so it is written down and removed before the solver runs.
- The other eigenpairs come from a thick-restart Lanczos method with full reorthogonalization in double
  precision, without forming T. It works on one connected component at a time, and components of at most
  128 cells are solved densely. Memory grows linearly with the number of cells.
- The entry of largest magnitude of each eigenvector is positive. The result does not depend on the number
  of threads. If the solver does not converge, it raises an error.

`ps.tl.dpt` measures the distance from the root cell to every cell in the first `n_dcs` components. Each
component is weighted by λ/(1 - λ), where λ is its eigenvalue, except that components with λ of 0.9994 or
more are not weighted. The distances are divided by the largest finite one. Cells outside the root's
connected component are `inf`. No branches are detected.

**The 0.9994 rule.** It is Scanpy's rule for recognizing the stationary components, and it is kept so that
both give the same numbers. A long, thin trajectory in many cells can have other eigenvalues above 0.9994.
Those components then count for little, although they carry the order along the trajectory. On a generated
noisy curve the rank correlation with the true order was 0.12 at 700 cells and 0.15 at 3,000 cells, in
Polariseq and in Scanpy alike. `ps.tl.dpt` warns when the rule applies to a component that is not
stationary.

Python: [`ps.tl.diffmap`](api/tl/diffmap.md), [`ps.tl.dpt`](api/tl/dpt.md) · Rust:
<a href="../rust/api/polariseq_core/trajectory/"><code>polariseq_core::trajectory</code></a>

`ps.tl.graph_pseudotime` is a different measure, which was called `dpt` here before. It gives each cell its
shortest-path distance from the root over the neighbor graph, with the neighbor distances as edge lengths,
scaled so the farthest cell reached is at 1. See [`ps.tl.graph_pseudotime`](api/tl/graph_pseudotime.md).

### Comparing analyses

*Based on the adjusted Rand index (Hubert and Arabie 1985).*

`ps.tl.compare_analyses` measures how far two clusterings of the same cells agree. With `seeds`, it
also reruns each analysis with other seeds, so a real difference can be told from random variation.

Python: [`ps.tl.compare_analyses`](api/tl/compare_analyses.md)

## References

- Benjamini, Y. & Hochberg, Y. Controlling the false discovery rate: a practical and powerful approach to
  multiple testing. *J. R. Stat. Soc. B* 57, 289–300 (1995).
- Blondel, V. D., Guillaume, J.-L., Lambiotte, R. & Lefebvre, E. Fast unfolding of communities in large
  networks. *J. Stat. Mech.* 2008, P10008 (2008).
- Bonald, T., Charpentier, B., Galland, A. & Hollocou, A. Hierarchical graph clustering using node pair
  sampling. Preprint at https://arxiv.org/abs/1806.01664 (2018).
- Bonald, T., de Lara, N., Lutz, Q. & Charpentier, B. Scikit-network: graph analysis in Python.
  *J. Mach. Learn. Res.* 21, 1–6 (2020).
- Busarello, E. et al. Cell Marker Accordion: interpretable single-cell and spatial omics annotation in
  health and disease. *Nat. Commun.* 16, 5399 (2025).
- Chen, Y., Lun, A. T. L. & Smyth, G. K. From reads to genes to pathways: differential expression analysis
  of RNA-Seq experiments using Rsubread and the edgeR quasi-likelihood pipeline. *F1000Research* 5, 1438
  (2016).
- Cleveland, W. S. Robust locally weighted regression and smoothing scatterplots. *J. Am. Stat. Assoc.*
  74, 829–836 (1979).
- Cleveland, W. S., Grosse, E. & Shyu, W. M. Local regression models. In *Statistical Models in S*
  (eds Chambers, J. M. & Hastie, T. J.) ch. 8, 309–376 (Wadsworth & Brooks/Cole, 1992).
- Coifman, R. R. & Lafon, S. Diffusion maps. *Appl. Comput. Harmon. Anal.* 21, 5–30 (2006).
- Dhapola, P. et al. Scarf enables a highly memory-efficient analysis of large-scale single-cell genomics
  data. *Nat. Commun.* 13, 4616 (2022).
- Dong, W., Moses, C. & Li, K. Efficient k-nearest neighbor graph construction for generic similarity
  measures. In *Proc. 20th International Conference on World Wide Web* 577–586 (ACM, 2011).
- Haghverdi, L., Büttner, M., Wolf, F. A., Buettner, F. & Theis, F. J. Diffusion pseudotime robustly
  reconstructs lineage branching. *Nat. Methods* 13, 845–848 (2016).
- Halko, N., Martinsson, P. G. & Tropp, J. A. Finding structure with randomness: probabilistic algorithms
  for constructing approximate matrix decompositions. *SIAM Rev.* 53, 217–288 (2011).
- Hubert, L. & Arabie, P. Comparing partitions. *J. Classif.* 2, 193–218 (1985).
- Ianevski, A., Giri, A. K. & Aittokallio, T. Fully-automated and ultra-fast cell-type identification
  using specific marker combinations from single-cell transcriptomic data. *Nat. Commun.* 13, 1246 (2022).
- Klein, A. M. et al. Droplet barcoding for single-cell transcriptomics applied to embryonic stem cells.
  *Cell* 161, 1187–1201 (2015).
- Koren, Y., Carmel, L. & Harel, D. ACE: a fast multiscale eigenvectors computation for drawing huge
  graphs. In *Proc. IEEE Symposium on Information Visualization* 137–144 (IEEE, 2002).
- Korotkevich, G. et al. Fast gene set enrichment analysis. Preprint at https://doi.org/10.1101/060012
  (first posted 2016).
- Korsunsky, I. et al. Fast, sensitive and accurate integration of single-cell data with Harmony.
  *Nat. Methods* 16, 1289–1296 (2019).
- Law, C. W., Chen, Y., Shi, W. & Smyth, G. K. voom: precision weights unlock linear model analysis tools
  for RNA-seq read counts. *Genome Biol.* 15, R29 (2014).
- Liberzon, A. et al. The Molecular Signatures Database hallmark gene set collection.
  *Cell Syst.* 1, 417–425 (2015).
- Mann, H. B. & Whitney, D. R. On a test of whether one of two random variables is stochastically larger
  than the other. *Ann. Math. Stat.* 18, 50–60 (1947).
- McCarthy, D. J., Campbell, K. R., Lun, A. T. L. & Wills, Q. F. Scater: pre-processing, quality control,
  normalization and visualization of single-cell RNA-seq data in R. *Bioinformatics* 33, 1179–1186 (2017).
- McInnes, L., Healy, J. & Melville, J. UMAP: uniform manifold approximation and projection for dimension
  reduction. Preprint at https://arxiv.org/abs/1802.03426 (2018).
- McInnes, L., Healy, J., Saul, N. & Großberger, L. UMAP: Uniform Manifold Approximation and Projection.
  *J. Open Source Softw.* 3, 861 (2018).
- Musco, C. & Musco, C. Randomized block Krylov methods for stronger and faster approximate singular value
  decomposition. In *Advances in Neural Information Processing Systems* 28 (2015).
- Phipson, B., Lee, S., Majewski, I. J., Alexander, W. S. & Smyth, G. K. Robust hyperparameter estimation
  protects against hypervariable genes and improves power to detect differential expression.
  *Ann. Appl. Stat.* 10, 946–963 (2016).
- Phipson, B., Sim, C. B., Porrello, E. R., Hewitt, A. W., Powell, J. & Oshlack, A. propeller: testing for
  differences in cell type proportions in single cell data. *Bioinformatics* 38, 4720–4726 (2022).
- Ritchie, M. E. et al. limma powers differential expression analyses for RNA-sequencing and microarray
  studies. *Nucleic Acids Res.* 43, e47 (2015).
- Robinson, M. D., McCarthy, D. J. & Smyth, G. K. edgeR: a Bioconductor package for differential
  expression analysis of digital gene expression data. *Bioinformatics* 26, 139–140 (2010).
- Robinson, M. D. & Oshlack, A. A scaling normalization method for differential expression analysis of
  RNA-seq data. *Genome Biol.* 11, R25 (2010).
- Satija, R., Farrell, J. A., Gennert, D., Schier, A. F. & Regev, A. Spatial reconstruction of single-cell
  gene expression data. *Nat. Biotechnol.* 33, 495–502 (2015).
- Smyth, G. K. Linear models and empirical Bayes methods for assessing differential expression in
  microarray experiments. *Stat. Appl. Genet. Mol. Biol.* 3, Article 3 (2004).
- Soneson, C., Love, M. I. & Robinson, M. D. Differential analyses for RNA-seq: transcript-level estimates
  improve gene-level inferences. *F1000Research* 4, 1521 (2015).
- Stuart, T. et al. Comprehensive integration of single-cell data. *Cell* 177, 1888–1902 (2019).
- Subramanian, A. et al. Gene set enrichment analysis: a knowledge-based approach for interpreting
  genome-wide expression profiles. *Proc. Natl Acad. Sci. USA* 102, 15545–15550 (2005).
- Tirosh, I. et al. Dissecting the multicellular ecosystem of metastatic melanoma by single-cell RNA-seq.
  *Science* 352, 189–196 (2016).
- Traag, V. A., Waltman, L. & van Eck, N. J. From Louvain to Leiden: guaranteeing well-connected
  communities. *Sci. Rep.* 9, 5233 (2019).
- Welch, B. L. The generalization of "Student's" problem when several different population variances are
  involved. *Biometrika* 34, 28–35 (1947).
- Wolf, F. A., Angerer, P. & Theis, F. J. SCANPY: large-scale single-cell gene expression data analysis.
  *Genome Biol.* 19, 15 (2018).
- Wolf, F. A. et al. PAGA: graph abstraction reconciles clustering with trajectory inference through a
  topology preserving map of single cells. *Genome Biol.* 20, 59 (2019).
- Wolock, S. L., Lopez, R. & Klein, A. M. Scrublet: computational identification of cell doublets in
  single-cell transcriptomic data. *Cell Syst.* 8, 281–291 (2019).

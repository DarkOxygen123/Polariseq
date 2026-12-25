"""Bulk RNA-seq: from a table of counts per sample to a differential expression table.

``ps.bulk`` reads counts and a sample sheet into a :class:`BulkData`, checks the
samples (:func:`qc`, :func:`pca`) and compares groups of them (:func:`compare`).
The statistics are those of edgeR (filtering, TMM) and limma (voom and trend),
computed in the Rust core.
"""

from __future__ import annotations

import gzip
import os
import re
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Number
from pathlib import Path

import numpy as np
import pandas as pd

from polariseq._checks import InputError, listing, suggest
from polariseq._formula import confounded, design_matrix, find_level, level_label, parse

__all__ = [
    "BulkData",
    "compare",
    "from_frame",
    "log_cpm",
    "pca",
    "qc",
    "read_counts",
    "read_featurecounts",
    "read_kallisto",
    "read_salmon",
]

_SYMBOL_NAMES = ("symbol", "gene_symbol", "gene_name", "genename")
_ANNOTATION_NAMES = (
    *_SYMBOL_NAMES,
    *("length", "gene_length", "chr", "chrom", "start", "end", "strand"),
    *("biotype", "gene_biotype", "gene_type", "description"),
)
_SHEET_NAMES = ("sample", "sample_name", "sample_id", "samplename", "sampleid")


# ---------------------------------------------------------------------------
# The container
# ---------------------------------------------------------------------------


@dataclass(repr=False, eq=False)
class BulkData:
    """Counts for a set of bulk samples, with their sample sheet and genes.

    Args:
        counts: Samples x genes. A DataFrame (index = sample names, columns =
            gene ids) or a 2-D array. For a table with genes in rows use
            :func:`from_frame`.
        samples: One row per sample, indexed by sample name: the sample sheet.
        genes: One row per gene, indexed by gene id, with any annotation such
            as ``symbol`` or ``length``.

    Raises:
        ValueError: Counts that are negative, not numbers, or that look log
            transformed or normalised; repeated sample names.
    """

    counts: np.ndarray
    samples: pd.DataFrame = None
    genes: pd.DataFrame = None

    def __post_init__(self):
        self._set_up(estimated=False)

    @classmethod
    def _of_estimates(cls, counts, samples, genes) -> BulkData:
        """For estimated counts, which are fractional by nature."""
        out = object.__new__(cls)
        out.counts, out.samples, out.genes = counts, samples, genes
        out._set_up(estimated=True)
        return out

    def _set_up(self, estimated: bool):
        counts = self.counts
        sample_names = gene_names = None
        if isinstance(counts, pd.DataFrame):
            sample_names, gene_names = counts.index, counts.columns
        elif np.ndim(counts) != 2:
            raise ValueError(f"counts must be a table of samples x genes, got {np.ndim(counts)} dimension(s)")
        else:
            counts = pd.DataFrame(np.asarray(counts))
        n_samples, n_genes = counts.shape
        if n_samples == 0 or n_genes == 0:
            raise ValueError(f"the count table is empty: {n_samples} samples and {n_genes} genes")

        self.samples = _frame_for(self.samples, sample_names, n_samples, "samples", "sample")
        self.genes = _frame_for(self.genes, gene_names, n_genes, "genes", "gene")
        repeated = _repeated(self.samples.index)
        if repeated:
            raise ValueError(f"sample name(s) used more than once: {listing(repeated)}. Give each sample its own name.")
        self.genes.index = _unique_genes(self.genes.index)
        self.counts = _as_counts(counts, self.samples.index, self.genes.index, estimated)

    @property
    def n_samples(self) -> int:
        return self.counts.shape[0]

    @property
    def n_genes(self) -> int:
        return self.counts.shape[1]

    @property
    def sample_names(self) -> list[str]:
        return list(self.samples.index)

    def drop(self, samples) -> BulkData:
        """A copy without the named sample(s), for example one that failed QC.

        Args:
            samples: A sample name or a list of them.
        """
        gone = [samples] if isinstance(samples, str) else [str(s) for s in samples]
        for name in gone:
            if name not in self.samples.index:
                raise InputError(f"there is no sample {name!r}.{suggest(name, self.sample_names)}")
        keep = ~self.samples.index.isin(gone)
        out = object.__new__(BulkData)  # the counts were checked already
        out.counts = self.counts[keep].copy()
        out.samples = self.samples.loc[keep].copy()
        out.genes = self.genes.copy()
        return out

    def __repr__(self) -> str:
        lines = [f"BulkData: {self.n_samples} samples x {self.n_genes:,} genes"]
        lines.append(f"  samples: {listing(self.sample_names, limit=6)}")
        lines.append(f"  sample columns: {listing([str(c) for c in self.samples.columns]) or 'none'}")
        if len(self.genes.columns):
            lines.append(f"  gene columns: {listing([str(c) for c in self.genes.columns])}")
        return "\n".join(lines)


def _frame_for(frame, names, n, argument, what) -> pd.DataFrame:
    """The samples or genes table, indexed by name and as long as the counts."""
    if frame is None:
        index = names if names is not None else [f"{what}{i + 1}" for i in range(n)]
        frame = pd.DataFrame(index=pd.Index(index))
    else:
        frame = frame.copy()
        if len(frame) != n:
            raise ValueError(f"{argument} has {len(frame)} rows but the counts have {n} {argument}")
        if names is not None and list(map(str, frame.index)) != list(map(str, names)):
            raise ValueError(
                f"the index of {argument} does not list the same {argument} in the same order as the counts; "
                "use ps.bulk.from_frame, which matches by name"
            )
    frame.index = pd.Index([str(x).strip() for x in frame.index], dtype=object, name=what)
    return frame


def _repeated(names) -> list[str]:
    index = pd.Index(names)
    return list(dict.fromkeys(index[index.duplicated()]))


def _unique_genes(index: pd.Index) -> pd.Index:
    """Number repeated gene ids and say so; rows are never added together."""
    repeated = _repeated(index)
    if not repeated:
        return index
    seen: dict[str, int] = {}
    taken = set(index)
    out = []
    for name in index:
        if name not in seen:
            seen[name] = 1
            out.append(name)
            continue
        number = seen[name] + 1
        while f"{name}-{number}" in taken:
            number += 1
        seen[name] = number
        out.append(f"{name}-{number}")
    warnings.warn(
        f"{len(repeated)} gene id(s) appear more than once: {listing(repeated, limit=8)}. Each row is kept as its "
        "own gene, the repeats renamed with -2, -3. If they are one gene, add their counts together first "
        "(table.groupby(table.index).sum()).",
        stacklevel=4,
    )
    return pd.Index(out, dtype=object, name=index.name)


def _as_counts(table: pd.DataFrame, samples: pd.Index, genes: pd.Index, estimated: bool) -> np.ndarray:
    """``table`` as a float64 matrix, refusing anything that is not counts.

    ``estimated`` counts (salmon, kallisto) are fractional by nature, so the
    checks for log and normalised values are not applied to them.
    """
    values = table.to_numpy()
    if values.dtype.kind not in "iufb":
        flat = values.ravel()
        numbers = pd.to_numeric(pd.Series(flat, dtype=object), errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
        bad = np.isnan(numbers) & pd.notna(flat)
        if bad.any():
            i, j = divmod(int(np.flatnonzero(bad)[0]), values.shape[1])
            raise ValueError(
                f"counts must be numbers, but sample {samples[i]!r}, gene {genes[j]!r} is {values[i, j]!r}. If a "
                "column is annotation rather than a sample, name it with gene_names= or annotation=, or delete it."
            )
        values = numbers.reshape(values.shape)
    counts = np.ascontiguousarray(values, dtype=np.float64)

    def first(mask):
        i, j = np.argwhere(mask)[0]
        return f"sample {samples[i]!r}, gene {genes[j]!r}"

    finite = np.isfinite(counts)
    if not finite.all():
        raise ValueError(
            f"{(~finite).sum():,} count(s) are missing or infinite, first at {first(~finite)}. "
            "A gene with no reads is 0, not an empty cell."
        )
    negative = counts < 0
    if negative.any():
        raise ValueError(
            f"{negative.sum():,} count(s) are negative, first at {first(negative)}. These look like log or "
            "centred values; pass the raw counts."
        )
    fraction = counts != np.round(counts)
    if fraction.any() and not estimated:
        top = counts.max()
        if top <= 30:
            raise ValueError(
                f"these values look log transformed (not whole numbers, largest {top:.2f}), for example "
                f"{first(fraction)}. Pass the raw counts."
            )
        totals = counts.sum(axis=1)
        same = len(totals) > 1 and np.ptp(totals) <= 1e-4 * totals.max()
        if same or np.all(np.abs(totals - 1e6) <= 1e4):
            raise ValueError(
                f"every sample adds up to about {totals[0]:,.0f} and the values are not whole numbers, so this "
                "looks like TPM, CPM or another normalised table. Pass the raw counts (or read salmon or "
                "kallisto files with ps.bulk.read_salmon / read_kallisto)."
            )
        warnings.warn(
            f"the counts are not all whole numbers (for example {first(fraction)}). That is expected for estimated "
            "counts (RSEM, salmon); normalised values such as FPKM or size-factor scaled counts must not be used.",
            stacklevel=5,
        )
    empty = samples[counts.sum(axis=1) == 0]
    if len(empty):
        raise ValueError(f"sample(s) {listing(empty)} have no counts at all; remove them from the count table")
    return counts


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------


def _open(path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path, encoding="utf-8-sig")


def _delimiter(line: str) -> str:
    return "\t" if "\t" in line else "," if "," in line else r"\s+"


def _read_table(path, sep=None, skip=0, what="file") -> pd.DataFrame:
    """A delimited text table, gzipped or not, with its first column as text."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{what} not found: {path}")
    with _open(path) as handle:
        for _ in range(skip):
            handle.readline()
        header = handle.readline().rstrip("\r\n")
        second = handle.readline().rstrip("\r\n")
    if not header:
        raise ValueError(f"{path} is empty")
    if sep is None:
        sep = _delimiter(header)

    def fields(line):
        return len(line.split()) if sep == r"\s+" else len(line.split(sep))

    # R's write.table leaves the row-name column out of the header line.
    short = bool(second) and fields(header) + 1 == fields(second)
    first = None if short else pd.read_csv(path, sep=sep, skiprows=skip, nrows=0).columns[0]
    table = pd.read_csv(path, sep=sep, skiprows=skip, dtype={0 if short else first: str}, index_col=None)
    if short:
        table = table.reset_index()
        table = table.rename(columns={table.columns[0]: "id"})
        table["id"] = table["id"].astype(str)
    return table


def _sheet(samples) -> pd.DataFrame:
    """The sample sheet, indexed by sample name."""
    if isinstance(samples, pd.DataFrame):
        sheet = samples.copy()
        named = not isinstance(sheet.index, pd.RangeIndex)
    else:
        sheet = _read_table(samples, what="sample sheet")
        named = False
    column = next((c for c in sheet.columns if str(c).strip().lower() in _SHEET_NAMES), None)
    if column is None and not named:
        if not len(sheet.columns):
            raise ValueError("the sample sheet has no columns")
        column = sheet.columns[0]
    if column is not None:
        sheet = sheet.set_index(column)
    sheet.index = pd.Index([level_label(x).strip() for x in sheet.index], dtype=object, name="sample")
    sheet.columns = [str(c).strip() for c in sheet.columns]
    for c in sheet.columns:
        if not pd.api.types.is_numeric_dtype(sheet[c]) and not isinstance(sheet[c].dtype, pd.CategoricalDtype):
            sheet[c] = sheet[c].map(lambda v: v.strip() if isinstance(v, str) else v)
    repeated = _repeated(sheet.index)
    if repeated:
        raise ValueError(
            f"the sample sheet lists {listing(repeated)} more than once. Keep one row per sample "
            "(add together the counts of technical replicates first)."
        )
    return sheet


def _match_samples(samples, names: list[str]) -> pd.DataFrame:
    """The sheet's rows for ``names``, matched by name and never by position."""
    if samples is None:
        return pd.DataFrame(index=pd.Index(names, dtype=object, name="sample"))
    sheet = _sheet(samples)
    missing = [n for n in names if n not in sheet.index]
    known = set(names)
    extra = [n for n in sheet.index if n not in known]
    if missing:
        hint = suggest(missing[0], extra)
        raise ValueError(
            f"sample(s) with counts but no row in the sample sheet: {listing(missing)}."
            + (f" Rows in the sheet with no counts: {listing(extra)}." if extra else "")
            + f"{hint} The names must be the same in both places: rename them in the sheet, or add the rows."
        )
    if extra:
        warnings.warn(f"sample sheet row(s) with no counts are left out: {listing(extra)}", stacklevel=4)
    return sheet.loc[names]


def _split_genes(table: pd.DataFrame, gene_names, annotation):
    """Take the gene id column and the annotation columns off a count table."""
    ids = pd.Index([str(x).strip() for x in table.iloc[:, 0]], dtype=object, name="gene")
    table = table.iloc[:, 1:]
    columns = list(table.columns)
    wanted = {} if gene_names is None else {gene_names: "symbol"}
    for name in [annotation] if isinstance(annotation, str) else (annotation or []):
        wanted.setdefault(name, str(name).lower())
    for name in wanted:
        if name not in columns:
            raise InputError(f"the file has no column {name!r}.{suggest(name, columns)} Columns: {listing(columns)}")
    for column in columns:
        lower = str(column).strip().lower()
        if column in wanted or lower not in _ANNOTATION_NAMES:
            continue
        name = "symbol" if lower in _SYMBOL_NAMES else lower
        if name not in wanted.values():
            wanted[column] = name
    genes = pd.DataFrame({new: table[old].to_numpy() for old, new in wanted.items()}, index=ids)
    return table.drop(columns=list(wanted)), genes


def _build(counts: pd.DataFrame, genes: pd.DataFrame, samples) -> BulkData:
    """``counts`` has genes in rows and one column per sample."""
    names = [str(c).strip() for c in counts.columns]
    repeated = _repeated(names)
    if repeated:
        raise ValueError(f"the count table has more than one column for sample(s) {listing(repeated)}")
    wide = counts.T
    wide.index = pd.Index(names, dtype=object, name="sample")
    wide.columns = genes.index
    return BulkData(wide, _match_samples(samples, names), genes)


def from_frame(counts: pd.DataFrame, samples=None, genes: pd.DataFrame = None, *, genes_in: str = "rows") -> BulkData:
    """Build a :class:`BulkData` from a DataFrame of counts.

    Args:
        counts: Raw counts, with gene ids and sample names as the index and
            columns.
        samples: The sample sheet: a path or a DataFrame, matched to the counts
            by sample name. A column called ``sample`` holds the names,
            otherwise the index (or the first column) does.
        genes: Annotation indexed by gene id (``symbol``, ``length``, ...).
        genes_in: ``"rows"`` (genes x samples, the usual count matrix) or
            ``"columns"`` (samples x genes).

    Returns:
        The counts, sample sheet and genes together.

    Raises:
        ValueError: Samples that do not match by name, or values that are not
            raw counts.

    Examples:
        >>> data = ps.bulk.from_frame(table, samples=sheet)
    """
    if genes_in not in ("rows", "columns"):
        raise ValueError(f"genes_in must be 'rows' or 'columns', not {genes_in!r}")
    table = counts if genes_in == "rows" else counts.T
    ids = pd.Index([str(x).strip() for x in table.index], dtype=object, name="gene")
    if genes is None:
        annotation = pd.DataFrame(index=ids)
    else:
        by_id = genes.copy()
        by_id.index = pd.Index([str(x).strip() for x in by_id.index], dtype=object)
        if _repeated(by_id.index):
            raise ValueError(f"genes lists {listing(_repeated(by_id.index))} more than once")
        absent = [g for g in ids if g not in by_id.index]
        if absent:
            warnings.warn(f"{len(absent)} gene(s) have no row in genes: {listing(absent, limit=5)}", stacklevel=2)
        annotation = by_id.reindex(ids)
        annotation.index = ids
    return _build(table, annotation, samples)


def read_counts(
    path, *, samples=None, genes_in: str = "rows", gene_names: str = None, annotation=None, sep: str = None
) -> BulkData:
    """Read a count table from a csv or tsv file, plain or gzipped.

    The first column holds the gene ids (or the sample names with
    ``genes_in="columns"``). Columns with annotation names such as ``symbol``,
    ``gene_name``, ``length`` or ``biotype`` are kept with the genes; every
    other column must be a sample.

    Args:
        path: The count table.
        samples: The sample sheet, a path or a DataFrame, matched by sample
            name. A column called ``sample`` holds the names, otherwise the
            first column does.
        genes_in: ``"rows"`` (one row per gene) or ``"columns"``.
        gene_names: A column of the file holding gene symbols.
        annotation: Other columns that describe genes and are not samples.
        sep: Column separator; read from the header line when not given.

    Returns:
        The counts, sample sheet and genes together.

    Raises:
        ValueError: Samples that do not match by name, or values that are not
            raw counts.

    Examples:
        >>> data = ps.bulk.read_counts("counts.csv", samples="samples.csv")
    """
    if genes_in not in ("rows", "columns"):
        raise ValueError(f"genes_in must be 'rows' or 'columns', not {genes_in!r}")
    table = _read_table(path, sep=sep, what="count table")
    if len(table.columns) < 2:
        raise ValueError(f"{path} has one column only; check the separator (sep=)")
    if genes_in == "columns":
        if gene_names is not None or annotation is not None:
            raise ValueError("gene_names and annotation name columns of a table with genes in rows")
        names = [str(x).strip() for x in table.iloc[:, 0]]
        wide = table.iloc[:, 1:]
        wide.index = pd.Index(names, dtype=object)
        return from_frame(wide, samples=samples, genes_in="columns")
    counts, genes = _split_genes(table, gene_names, annotation)
    return _build(counts, genes, samples)


def _clean_bam_name(column: str) -> str:
    name = re.split(r"[\\/]", column)[-1]
    name = re.sub(r"\.(bam|sam|cram)$", "", name, flags=re.IGNORECASE)
    # STAR adds "Aligned.sortedByCoord.out" to its prefix with nothing in between.
    tail = r"([._-]?Aligned(\.sortedByCoord)?\.out|(^|[._-])(Aligned|sortedByCoord(\.out)?|sorted|markdup|dedup))$"
    while True:
        shorter = re.sub(tail, "", name)
        if shorter == name:
            return name
        name = shorter


def _clean_bam_names(columns: list[str]) -> list[str]:
    """Sample names from the BAM paths featureCounts uses as column names."""

    def folder(column):
        parts = re.split(r"[\\/]", column)
        return parts[-2] if len(parts) > 1 else column

    names = [_clean_bam_name(c) or folder(c) for c in columns]
    if _repeated(names):  # for example sample1/Aligned.bam, sample2/Aligned.bam
        names = [folder(c) for c in columns]
    if _repeated(names):
        warnings.warn(
            "the BAM file names do not give a different name to each sample, so the full column names are kept",
            stacklevel=3,
        )
        return columns
    return names


def read_featurecounts(path, *, samples=None, clean_names: bool = True) -> BulkData:
    """Read the gene count table written by featureCounts.

    The comment line is skipped, ``Chr``, ``Start``, ``End``, ``Strand`` and
    ``Length`` are kept with the genes, and the BAM paths in the header become
    sample names: ``aligned/ctrl_1.sorted.bam`` is read as ``ctrl_1``.

    Args:
        path: The featureCounts output (not the ``.summary`` file).
        samples: The sample sheet, a path or a DataFrame, matched by sample
            name.
        clean_names: Turn BAM paths into sample names; ``False`` keeps the
            column names as they are.

    Returns:
        The counts, sample sheet and genes together.

    Raises:
        ValueError: A file without featureCounts' columns, or samples that do
            not match by name.

    Examples:
        >>> data = ps.bulk.read_featurecounts("counts.txt", samples="samples.csv")
    """
    skip = 0
    if not Path(path).expanduser().is_file():
        raise FileNotFoundError(f"count table not found: {path}")
    with _open(Path(path).expanduser()) as handle:
        while handle.readline().startswith("#"):
            skip += 1
    table = _read_table(path, sep="\t", skip=skip, what="count table")
    expected = ["Geneid", "Chr", "Start", "End", "Strand", "Length"]
    if list(table.columns[:6]) != expected or len(table.columns) < 7:
        raise ValueError(
            f"{path} does not look like featureCounts output: it should start with the columns "
            f"{', '.join(expected)}, then one column per sample. It starts with {listing(table.columns[:7])}. "
            "Use ps.bulk.read_counts for other tables."
        )
    ids = pd.Index(table["Geneid"].astype(str), dtype=object, name="gene")
    genes = pd.DataFrame({c.lower(): table[c].to_numpy() for c in expected[1:]}, index=ids)
    counts = table.iloc[:, 6:]
    columns = [str(c) for c in counts.columns]
    counts.columns = _clean_bam_names(columns) if clean_names else columns
    return _build(counts, genes, samples)


# ---------------------------------------------------------------------------
# Salmon and kallisto
# ---------------------------------------------------------------------------

_QUANT_FILES = {
    "salmon": {"id": "Name", "length": "EffectiveLength", "count": "NumReads", "tpm": "TPM"},
    "kallisto": {"id": "target_id", "length": "eff_length", "count": "est_counts", "tpm": "tpm"},
}
_TRANSCRIPT_ID = re.compile(r"^(ENS[A-Z]{0,4}T\d{6,}|[NX][MR]_\d+|FBtr\d+)")


def _quant_files(files) -> dict:
    """Sample name to file, taking names from the folders or file names."""
    if isinstance(files, Mapping):
        return {str(k).strip(): v for k, v in files.items()}
    if isinstance(files, (str, os.PathLike)):
        files = [files]
    out = {}
    for path in files:
        p = Path(path)
        stem = re.sub(r"(\.genes)?\.(sf|tsv|txt)(\.gz)?$", "", p.name)
        name = p.parent.name if stem in ("quant", "abundance") else stem
        if not name or name in out:
            raise ValueError(
                f"cannot tell the samples apart from the file names ({path}); pass a dict of sample name to file"
            )
        out[name] = path
    return out


def _tx2gene_table(tx2gene, known: set) -> pd.DataFrame:
    """Columns transcript, gene and, when given, symbol."""
    if isinstance(tx2gene, pd.DataFrame):
        table = tx2gene.copy()
    else:
        table = _read_table(tx2gene, what="tx2gene table")
        if len(table.columns) and str(table.columns[0]) in known:  # a file with no header line
            path = Path(tx2gene).expanduser()
            with _open(path) as handle:
                sep = _delimiter(handle.readline())
            table = pd.read_csv(path, sep=sep, header=None, dtype=str)
    if len(table.columns) < 2:
        raise ValueError("tx2gene needs two columns: the transcript id, then the gene id")
    symbol = next((c for c in table.columns[2:] if str(c).lower() in _SYMBOL_NAMES), None)
    out = pd.DataFrame({"transcript": table.iloc[:, 0].astype(str), "gene": table.iloc[:, 1]})
    if symbol is not None:
        out["symbol"] = table[symbol]
    out = out.dropna(subset=["gene"]).drop_duplicates()
    out["gene"] = out["gene"].astype(str)
    twice = list(out["transcript"][out["transcript"].duplicated()].unique())
    if twice:
        raise ValueError(f"tx2gene gives more than one gene for transcript(s) {listing(twice)}")
    return out.set_index("transcript")


def _read_quant(kind, files, samples, tx2gene, counts, ignore_version) -> BulkData:
    if counts not in ("lengthScaledTPM", "raw"):
        raise ValueError(f"counts must be 'lengthScaledTPM' or 'raw', not {counts!r}")
    columns = _QUANT_FILES[kind]
    paths = _quant_files(files)
    if not paths:
        raise ValueError("no quantification files were given")
    ids, per_sample = None, []
    for name, path in paths.items():
        table = _read_table(path, sep="\t", what=f"{kind} file of sample {name!r}")
        absent = [c for c in columns.values() if c not in table.columns]
        if absent:
            raise ValueError(
                f"{path} is not a {kind} quantification: column(s) {listing(absent)} are missing "
                f"(it has {listing(table.columns)})"
            )
        table = table.set_index(table[columns["id"]].astype(str))
        if ids is None:
            ids = table.index
            if not ids.is_unique:
                raise ValueError(f"{path} lists {listing(_repeated(ids))} more than once")
        elif not table.index.equals(ids):
            if set(table.index) != set(ids) or not table.index.is_unique:
                raise ValueError(
                    f"sample {name!r} was quantified against a different set of transcripts or genes than "
                    f"{next(iter(paths))!r}; quantify every sample with the same index"
                )
            table = table.loc[ids]
        per_sample.append(table)

    def matrix(column):
        out = np.column_stack([t[column].to_numpy(dtype=np.float64) for t in per_sample])
        if not np.isfinite(out).all() or (out < 0).any():
            raise ValueError(f"column {column!r} of the {kind} files must hold numbers that are zero or more")
        return out

    estimated, tpm, length = (matrix(columns[k]) for k in ("count", "tpm", "length"))
    symbols = None
    if tx2gene is None:
        transcript_file = any(Path(p).name.startswith(("quant.sf", "abundance.tsv")) for p in paths.values())
        looks = np.mean([bool(_TRANSCRIPT_ID.match(x)) for x in ids[:1000]]) > 0.5
        if looks or (transcript_file and kind == "kallisto"):
            warnings.warn(
                "these look like transcript-level files and no tx2gene table was given, so every transcript is "
                "treated as a gene. Pass tx2gene= to work with genes.",
                stacklevel=3,
            )
        gene_ids = pd.Index(ids, dtype=object, name="gene")
        gene_tpm, gene_counts, gene_length = tpm, estimated, length
    else:
        def bare(x):
            return re.sub(r"\.\d+(_PAR_Y)?$", r"\1", x) if ignore_version else x

        table = _tx2gene_table(tx2gene, set(ids))
        table.index = table.index.map(bare)
        table = table[~table.index.duplicated()]
        looked_up = pd.Index([bare(x) for x in ids])
        row = table.index.get_indexer(looked_up)
        found = row >= 0
        if not found.all():
            lost = list(ids[~found])
            strip = re.compile(r"\.\d+$")
            versions = {strip.sub("", x) for x in table.index} & {strip.sub("", x) for x in lost}
            hint = (
                " The version numbers differ (the .3 at the end of an id): pass ignore_version=True."
                if versions and not ignore_version
                else " If the ids hold several names joined by '|', build the index with salmon --gencode."
                if "|" in lost[0]
                else ""
            )
            message = f"{len(lost):,} of {len(ids):,} transcripts are not in tx2gene, for example {listing(lost[:3])}."
            if not found.any():
                raise ValueError(message + " Check that tx2gene matches the reference you quantified against." + hint)
            warnings.warn(message + " Their reads are left out." + hint, stacklevel=3)
        gene_of = table["gene"].to_numpy()[row[found]]
        codes, unique = pd.factorize(gene_of, sort=True)
        gene_ids = pd.Index(unique, dtype=object, name="gene")
        if "symbol" in table.columns:
            symbols = table["symbol"].iloc[row[found]].groupby(codes).first().reindex(range(len(unique))).to_numpy()

        def total(values):
            out = np.zeros((len(unique), values.shape[1]))
            np.add.at(out, codes, values[found])
            return out

        gene_tpm, gene_counts = total(tpm), total(estimated)
        # The length of a gene in a sample is the mean of its transcripts'
        # lengths weighted by TPM. Where the gene has no TPM there is nothing
        # to weight, so the sample is left out of the gene's average below.
        with np.errstate(invalid="ignore", divide="ignore"):
            gene_length = total(tpm * length) / gene_tpm

    known = np.isfinite(gene_length)
    seen = known.sum(axis=1)
    mean_length = np.where(known, gene_length, 0.0).sum(axis=1) / np.maximum(seen, 1)
    mean_length[seen == 0] = np.nan  # no TPM in any sample: the length is not known
    if counts == "lengthScaledTPM":
        scaled = gene_tpm * np.nan_to_num(mean_length)[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            values = scaled * (gene_counts.sum(axis=0) / scaled.sum(axis=0))
        values = np.nan_to_num(values)
    else:
        values = gene_counts

    genes = pd.DataFrame({"length": mean_length}, index=gene_ids)
    if symbols is not None:
        genes.insert(0, "symbol", symbols)
    names = list(paths)
    wide = pd.DataFrame(values.T, index=pd.Index(names, dtype=object, name="sample"), columns=gene_ids)
    sheet = _match_samples(samples, names)
    return BulkData._of_estimates(wide, sheet, genes)


def read_salmon(
    files, *, samples=None, tx2gene=None, counts: str = "lengthScaledTPM", ignore_version: bool = False
) -> BulkData:
    """Read one salmon quantification file per sample into gene counts.

    Gene files (``quant.genes.sf``) are read as they are. Transcript files
    (``quant.sf``) are added up to genes with ``tx2gene``.

    Args:
        files: A dict of sample name to file, or a list of files; from a list
            the sample name is the folder of ``quant.sf``, or the file name.
        samples: The sample sheet, a path or a DataFrame, matched by sample
            name.
        tx2gene: A table (path or DataFrame) with the transcript id in the
            first column and the gene id in the second. A third column called
            ``symbol`` or ``gene_name`` is kept.
        counts: ``"lengthScaledTPM"`` (the default): TPM times the gene's
            average length over samples, scaled to each sample's number of
            estimated reads, so a change in which transcripts are used does not
            look like a change in expression. ``"raw"``: the estimated counts.
        ignore_version: Match transcript ids without their version number
            (``ENST00000456328.2`` as ``ENST00000456328``).

    Returns:
        The counts, sample sheet and genes. Their ``length`` is the mean
        effective length over the samples in which the gene has TPM (NaN if
        it has none in any), or over all samples when gene files are read.

    Raises:
        ValueError: Files that do not share one reference, or transcripts that
            tx2gene does not know.

    Examples:
        >>> files = {s: f"quants/{s}/quant.sf" for s in ["ctrl_1", "treat_1"]}
        >>> data = ps.bulk.read_salmon(files, tx2gene="tx2gene.csv", samples="samples.csv")
    """
    return _read_quant("salmon", files, samples, tx2gene, counts, ignore_version)


def read_kallisto(
    files, *, samples=None, tx2gene=None, counts: str = "lengthScaledTPM", ignore_version: bool = False
) -> BulkData:
    """Read one kallisto ``abundance.tsv`` per sample into gene counts.

    Args:
        files: A dict of sample name to file, or a list of files; from a list
            the sample name is the folder of ``abundance.tsv``, or the file
            name.
        samples: The sample sheet, a path or a DataFrame, matched by sample
            name.
        tx2gene: A table (path or DataFrame) with the transcript id in the
            first column and the gene id in the second. A third column called
            ``symbol`` or ``gene_name`` is kept.
        counts: ``"lengthScaledTPM"`` (the default) or ``"raw"``; see
            :func:`read_salmon`.
        ignore_version: Match transcript ids without their version number.

    Returns:
        The counts, sample sheet and genes. Their ``length`` is the mean
        effective length over the samples in which the gene has TPM (NaN if
        it has none in any), or over all samples when gene files are read.

    Raises:
        ValueError: Files that do not share one reference, or transcripts that
            tx2gene does not know.

    Examples:
        >>> data = ps.bulk.read_kallisto(sorted(glob("out/*/abundance.tsv")), tx2gene="tx2gene.csv")
    """
    return _read_quant("kallisto", files, samples, tx2gene, counts, ignore_version)


# ---------------------------------------------------------------------------
# Quality control
# ---------------------------------------------------------------------------


def _check_data(data) -> BulkData:
    if not isinstance(data, BulkData):
        raise TypeError(
            f"expected a BulkData (from ps.bulk.read_counts and friends), got {type(data).__name__}. "
            "For a DataFrame use ps.bulk.from_frame first."
        )
    return data


def _tmm(counts: np.ndarray, lib_size: np.ndarray) -> np.ndarray:
    from polariseq._polariseq import bulk_tmm

    return np.asarray(bulk_tmm(counts, lib_size=lib_size), dtype=np.float64)


def _mitochondrial(genes: pd.DataFrame) -> np.ndarray:
    """Which genes are mitochondrial, judged by symbol, id or chromosome."""
    if "symbol" in genes.columns:
        names = genes["symbol"].fillna("").astype(str)
    else:
        names = genes.index.to_series()
    mito = names.str.lower().str.startswith("mt-").to_numpy()
    if not mito.any() and "chr" in genes.columns:
        first = genes["chr"].astype(str).str.split(";").str[0].str.lower()
        mito = first.isin(["mt", "chrm", "chrmt", "m"]).to_numpy()
    return mito


def qc(data: BulkData, *, n_top: int = 50) -> pd.DataFrame:
    """One row per sample: depth, genes seen, and the TMM factor.

    Args:
        data: The counts.
        n_top: How many of each sample's largest genes ``top_share`` adds up.

    Returns:
        A table indexed by sample with ``library_size`` (total counts),
        ``genes_detected`` (genes with a count above zero), ``top_share`` (the
        fraction of the counts in the sample's ``n_top`` largest genes),
        ``tmm_factor`` and, when mitochondrial genes can be told from their
        names or chromosome, ``mito_share``.

    Examples:
        >>> ps.bulk.qc(data)
    """
    data = _check_data(data)
    if n_top < 1:
        raise ValueError("n_top must be at least 1")
    counts = data.counts
    library = counts.sum(axis=1)
    n_top = min(n_top, data.n_genes)
    top = np.partition(counts, data.n_genes - n_top, axis=1)[:, data.n_genes - n_top :].sum(axis=1)
    out = pd.DataFrame(
        {
            "library_size": library,
            "genes_detected": (counts > 0).sum(axis=1),
            "top_share": top / library,
            "tmm_factor": _tmm(counts, library),
        },
        index=data.samples.index.copy(),
    )
    mito = _mitochondrial(data.genes)
    if mito.any():
        out["mito_share"] = counts[:, mito].sum(axis=1) / library
    return out


def _log_cpm(data: BulkData, prior_count: float, normalize: bool) -> np.ndarray:
    from polariseq._polariseq import bulk_log_cpm

    library = data.counts.sum(axis=1)
    if normalize:
        library = library * _tmm(data.counts, library)
    return np.asarray(bulk_log_cpm(data.counts, lib_size=library, prior_count=float(prior_count)))


def log_cpm(data: BulkData, *, prior_count: float = 2.0, normalize: bool = True) -> pd.DataFrame:
    """log2 counts per million, for plots and clustering (not for testing).

    The same as edgeR's ``cpm(log=TRUE)``.

    Args:
        data: The counts.
        prior_count: A small count added to every gene so that zeros have a
            logarithm and low counts are pulled together.
        normalize: Multiply each library size by its TMM factor first.

    Returns:
        A table of samples x genes.

    Examples:
        >>> ps.bulk.log_cpm(data)
    """
    data = _check_data(data)
    if not prior_count > 0:
        raise ValueError("prior_count must be above zero")
    values = _log_cpm(data, prior_count, normalize)
    return pd.DataFrame(values, index=data.samples.index.copy(), columns=data.genes.index.copy())


def pca(data: BulkData, *, n_top: int = 500, n_comps: int = 10) -> pd.DataFrame:
    """Principal components of the samples.

    Takes the ``n_top`` genes whose log-CPM varies most between samples,
    centres each gene (without scaling it) and projects the samples. The sign
    of each component is chosen so that its largest gene weight is positive,
    so a rerun gives the same picture.

    Args:
        data: The counts.
        n_top: Number of most variable genes used.
        n_comps: Number of components, at most one less than the number of
            samples.

    Returns:
        A table indexed by sample with columns ``PC1``, ``PC2``, ...;
        ``.attrs["explained_variance_ratio"]`` is each component's share of the
        variance of the genes used, and ``.attrs["genes"]`` names them.

    Raises:
        ValueError: Fewer than two samples.

    Examples:
        >>> scores = ps.bulk.pca(data)
    """
    data = _check_data(data)
    if data.n_samples < 2:
        raise ValueError("a PCA of samples needs at least two samples")
    if n_top < 2 or n_comps < 1:
        raise ValueError("n_top must be at least 2 and n_comps at least 1")
    values = _log_cpm(data, 2.0, True)
    variance = values.var(axis=0, ddof=1)
    order = np.argsort(-variance, kind="stable")[: min(n_top, data.n_genes)]
    chosen = values[:, order] - values[:, order].mean(axis=0)
    u, s, vt = np.linalg.svd(chosen, full_matrices=False)
    k = min(n_comps, data.n_samples - 1, len(order))
    sign = np.where(vt[np.arange(k), np.abs(vt[:k]).argmax(axis=1)] < 0, -1.0, 1.0)
    total = (s**2).sum()
    if total == 0:
        raise ValueError("every sample has the same values, so there is nothing to project")
    out = pd.DataFrame(
        u[:, :k] * s[:k] * sign, index=data.samples.index.copy(), columns=[f"PC{i + 1}" for i in range(k)]
    )
    out.attrs["explained_variance_ratio"] = [float(x) for x in s[:k] ** 2 / total]
    out.attrs["genes"] = [str(g) for g in data.genes.index[order]]
    return out


# ---------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------


def _is_triple(spec) -> bool:
    return isinstance(spec, (tuple, list)) and len(spec) == 3 and isinstance(spec[0], str)


def _named_contrasts(contrast) -> list[tuple[str | None, object]]:
    """``contrast`` as a list of (name or None, one contrast)."""
    if isinstance(contrast, Mapping):
        if not contrast:
            raise ValueError("contrast is an empty dict")
        if all(isinstance(v, Number) for v in contrast.values()):
            return [(None, contrast)]  # weights of one contrast
        return [(str(name), spec) for name, spec in contrast.items()]
    return [(None, contrast)]


def _coefficient(name: str, design) -> int:
    if name not in design.columns:
        raise InputError(
            f"there is no coefficient {name!r} in the design.{suggest(name, design.columns)} "
            f"Coefficients: {listing(design.columns, limit=30)}. To compare two levels of a column write "
            "contrast=(column, level, reference)."
        )
    return design.columns.index(name)


def _weights(name, spec, design, samples) -> tuple[str, np.ndarray]:
    """One contrast as a name and a weight per coefficient."""
    w = np.zeros(len(design.columns))
    if isinstance(spec, str):
        w[_coefficient(spec, design)] = 1.0
        return name or spec, w
    if isinstance(spec, Mapping):
        parts = []
        for coefficient, value in spec.items():
            w[_coefficient(coefficient, design)] = float(value)
            size = "" if abs(value) == 1 else f"{abs(value):g}*"
            parts.append(("- " if value < 0 else "+ ") + size + coefficient)
        if not np.any(w):
            raise ValueError("the contrast's weights are all zero")
        return name or " ".join(parts).removeprefix("+ "), w
    if not _is_triple(spec):
        raise ValueError(
            f"a contrast is (column, level, reference), a coefficient name, or a dict of coefficient weights; got {spec!r}"
        )
    column, level, reference = spec
    formula = design.formula
    if column not in formula.variables:
        raise InputError(
            f"the contrast names column {column!r}, which is not in the formula {formula.text!r}."
            f"{suggest(column, formula.variables)}"
        )
    if column not in design.levels:
        raise ValueError(
            f"column {column!r} is a number in the sample sheet, so it has a slope and no levels. Use the "
            f"coefficient name {column!r} as the contrast, or write C({column}) in the formula if it is a label."
        )
    levels = design.levels[column]
    level, reference = find_level(levels, level, column), find_level(levels, reference, column)
    if level == reference:
        raise ValueError(f"the contrast compares {column} {level!r} with itself")
    if any(column in term and len(term) > 1 for term in formula.terms):
        raise ValueError(
            f"{column!r} is part of an interaction in {formula.text!r}, so '{level} vs {reference}' is not one "
            "number: it differs with the other variable. Give a coefficient name or a dict of weights as the "
            f"contrast. Coefficients: {listing(design.columns, limit=30)}. A coefficient named "
            f"'{formula.label(column)}{level}' on its own is the difference at the other variable's reference level."
        )
    # Two samples alike in everything but this column: the difference of their
    # design rows is the comparison, whatever coding the formula uses.
    pair = pd.concat([samples.iloc[[0]], samples.iloc[[0]]], ignore_index=True)
    pair[column] = pd.Series([level, reference], dtype=object)
    rows = design.rows(pair)
    return name or f"{level} vs {reference}", rows[0] - rows[1]


def _references(specs, formula) -> dict:
    """The reference level each column's first contrast asks for."""
    out = {}
    for _, spec in specs:
        if _is_triple(spec) and spec[0] in formula.variables:
            out.setdefault(spec[0], spec[2])
    return out


def _warn_numeric_labels(design, samples):
    for v in design.formula.variables:
        if v in design.levels:
            continue
        values = np.asarray(samples[v], dtype=np.float64)
        unique = np.unique(values)
        labels = 3 <= len(unique) <= 5 and len(unique) <= len(values) / 2 and np.all(unique == np.round(unique))
        if labels:
            warnings.warn(
                f"column {v!r} holds the numbers {', '.join(f'{x:g}' for x in unique)} and enters the design as "
                f"a slope. If they are labels (batches, donors), write C({v}) in the formula.",
                stacklevel=3,
            )


def _lowess_span(genes: int) -> float:
    """limma's documented span for a mean-variance trend over this many genes."""
    return 1.0 if genes <= 50 else 0.3 + 0.7 * (50 / genes) ** (1 / 3)


def compare(
    data: BulkData,
    formula: str = "~ condition",
    *,
    contrast=None,
    method: str = "voom",
    filter: bool = True,
    min_count: float = 10.0,
    min_total_count: float = 15.0,
    prior_count: float = 3.0,
    span: float | None = None,
) -> pd.DataFrame:
    """Test which genes differ between groups of samples.

    Lowly expressed genes are removed (edgeR's ``filterByExpr``, judged by the
    design), library sizes are recomputed on the genes kept and scaled by TMM,
    and a linear model is fitted per gene with limma's moderated t-test.

    Args:
        data: The counts.
        formula: The design, over columns of the sample sheet:
            ``"~ condition"``, ``"~ batch + condition"``,
            ``"~ donor + treatment"``, ``"~ 0 + group"``, ``"~ a * b"``.
            ``C(x)`` treats a numeric column as labels.
        contrast: What to compare. ``(column, level, reference)``: a positive
            ``log2_fold_change`` means higher in ``level`` than in
            ``reference``. Or the name of a design coefficient, or a dict of
            coefficient weights, or a dict of name to any of these for several
            comparisons. Not needed when the formula is one categorical column:
            every level is then compared with the first one (a categorical
            column's first category, otherwise the first in sorted order).
        method: ``"voom"`` (precision weights per count; the safer choice, and
            the one to use when library sizes differ a lot) or ``"trend"``
            (log-CPM with a variance trend; for similar library sizes).
        filter: Remove genes with too few counts to test.
        min_count: A gene must reach about this many counts in as many samples
            as the smallest group has.
        min_total_count: A gene's smallest total over all samples.
        prior_count: The count added before the logarithm with
            ``method="trend"`` (voom has its own of 0.5).
        span: Smoothness of the mean-variance trend that voom fits: the
            fraction of genes used around each point. By default it is chosen
            from the number of genes tested, by the rule limma documents for
            ``chooseLowessSpan`` (the default of ``voom`` in limma 3.68).
            ``span=0.5`` is ``voom(..., adaptive.span=FALSE)``.

    Returns:
        One row per gene and comparison: ``comparison``, ``gene``, ``symbol``
        (when known), ``log2_fold_change``, ``mean_expression`` (average
        log2-CPM), ``t``, ``p_value`` and ``adj_p_value`` (Benjamini-Hochberg,
        within each comparison), sorted by comparison and then p-value.
        ``.attrs`` records the method, formula, design columns, contrast
        weights, degrees of freedom, TMM factors, number of genes tested and,
        for voom, the mean-variance trend.

    Raises:
        KeyError: A column, level or coefficient that does not exist.
        ValueError: A confounded design, no replicates, or too few genes.

    Examples:
        >>> res = ps.bulk.compare(data, "~ batch + condition", contrast=("condition", "treated", "control"))
    """
    data = _check_data(data)
    if method not in ("voom", "trend"):
        raise ValueError(f"method must be 'voom' or 'trend', not {method!r}")
    parsed = parse(formula)
    specs = None if contrast is None else _named_contrasts(contrast)
    design = design_matrix(parsed, data.samples, reference=_references(specs or [], parsed))
    matrix = design.matrix

    why = confounded(matrix, design.columns)
    if why:
        raise ValueError(why)
    if data.n_samples <= len(design.columns):
        raise ValueError(
            f"{data.n_samples} samples and {len(design.columns)} design columns leave nothing to estimate the "
            "variance from. The comparison needs replicates (more than one sample per group), or a smaller formula."
        )

    if specs is None:
        only = parsed.terms[0][0] if len(parsed.terms) == 1 and len(parsed.terms[0]) == 1 else None
        if only not in design.levels:
            raise ValueError(
                f"say what to compare in {formula!r}: contrast=(column, level, reference), or a coefficient "
                f"name. Coefficients: {listing(design.columns, limit=30)}."
            )
        reference, *others = design.levels[only]
        specs = [(None, (only, level, reference)) for level in others]
    contrasts = [_weights(name, spec, design, data.samples) for name, spec in specs]
    names = [name for name, _ in contrasts]
    if _repeated(names):
        raise ValueError(f"two comparisons are both called {listing(_repeated(names))}; pass a dict of name to contrast")
    weights = np.ascontiguousarray(np.column_stack([w for _, w in contrasts]))
    _warn_numeric_labels(design, data.samples)

    from polariseq._polariseq import bulk_filter, bulk_fit

    matrix = np.ascontiguousarray(matrix, dtype=np.float64)
    counts = data.counts
    if filter:
        keep = np.asarray(
            bulk_filter(
                counts,
                lib_size=counts.sum(axis=1),
                design=matrix,
                min_count=float(min_count),
                min_total_count=float(min_total_count),
            ),
            dtype=bool,
        )
    else:
        keep = np.ones(data.n_genes, dtype=bool)
    if keep.sum() < 3:
        raise ValueError(
            f"{int(keep.sum())} of {data.n_genes:,} genes have enough counts to test; at least 3 are needed. "
            "Check that these are raw counts, or lower min_count."
        )
    kept = np.ascontiguousarray(counts[:, keep])
    library = kept.sum(axis=1)
    if (library == 0).any():
        empty = data.samples.index[library == 0]
        raise ValueError(f"sample(s) {listing(empty)} have no counts in the genes kept; drop them with data.drop([...])")
    factors = _tmm(kept, library)
    effective = library * factors
    if method == "trend" and effective.max() > 3 * effective.min():
        warnings.warn(
            f"library sizes differ {effective.max() / effective.min():.1f}-fold; method='voom' handles that "
            "better than method='trend'.",
            stacklevel=2,
        )

    if span is None:
        span = _lowess_span(int(keep.sum()))
    fit = bulk_fit(
        kept,
        lib_size=effective,
        design=matrix,
        contrasts=weights,
        method=method,
        prior_count=float(prior_count),
        span=float(span),
    )
    shape = (kept.shape[1], len(names))
    per = {k: np.asarray(fit[k], dtype=np.float64).reshape(shape) for k in ("log_fc", "t", "p_value", "adj_p_value")}
    gene_ids = data.genes.index[keep].to_numpy()
    symbol = data.genes["symbol"].to_numpy()[keep] if "symbol" in data.genes.columns else None
    mean = np.asarray(fit["ave_expr"], dtype=np.float64)

    tables = []
    for j, name in enumerate(names):
        columns = {"comparison": name, "gene": gene_ids}
        if symbol is not None:
            columns["symbol"] = symbol
        columns |= {
            "log2_fold_change": per["log_fc"][:, j],
            "mean_expression": mean,
            "t": per["t"][:, j],
            "p_value": per["p_value"][:, j],
            "adj_p_value": per["adj_p_value"][:, j],
        }
        table = pd.DataFrame(columns)
        # By p-value; the size of t orders p-values that are too small to differ.
        tables.append(table.iloc[np.lexsort((-np.abs(per["t"][:, j]), per["p_value"][:, j]))])
    out = pd.concat(tables, ignore_index=True)

    out.attrs.update(
        method=method,
        formula=formula,
        design_columns=list(design.columns),
        contrasts={
            name: {c: float(x) for c, x in zip(design.columns, w, strict=True) if x != 0} for name, w in contrasts
        },
        df_residual=float(fit["df_residual"]),
        df_prior=float(fit["df_prior"]),
        norm_factors={str(s): float(f) for s, f in zip(data.samples.index, factors, strict=True)},
        genes_tested=int(keep.sum()),
        genes_total=int(data.n_genes),
    )
    if method == "voom":
        out.attrs["span"] = float(span)
        out.attrs["trend"] = {k: np.asarray(fit[f"trend_{k}"], dtype=np.float64).tolist() for k in ("x", "y", "fit")}
    return out

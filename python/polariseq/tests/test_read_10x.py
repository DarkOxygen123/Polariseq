"""10x files: the names, ids and counts in the file are the ones in the analysis.

Cell Ranger stores names as text of one fixed length, that of the longest name, so the length
differs from file to file. The small files here are written in its layout.
"""

from __future__ import annotations

import gzip

import numpy as np
import polariseq as ps
import pytest

h5py = pytest.importorskip("h5py")
sp = pytest.importorskip("scipy.sparse")

N_CELLS, N_GENES = 40, 12
COUNTS = sp.random(N_CELLS, N_GENES, density=0.4, format="csr", dtype=np.float32, random_state=0)
COUNTS.data = np.ceil(COUNTS.data * 9)


def _names(prefix: str, n: int, length: int) -> list[str]:
    """``n`` different names, the longest of ``length`` characters."""
    return [f"{prefix}{i}".ljust(length if i == n - 1 else 0, "x")[:max(length, 3)]
            for i in range(n)]


def _write(path, *, genes, barcodes, ids=None, dtype=None) -> str:
    """A Cell Ranger ``.h5``: genes by cells, column by column; text of fixed length unless
    ``dtype`` says otherwise."""
    def text(group, name, values):
        group.create_dataset(name, data=np.array([v.encode() for v in values], dtype=dtype),
                             dtype=dtype)

    with h5py.File(path, "w") as f:
        m = f.create_group("matrix")
        m["data"] = COUNTS.data.astype(np.int32)
        m["indices"] = COUNTS.indices.astype(np.int64)
        m["indptr"] = COUNTS.indptr.astype(np.int64)
        m["shape"] = np.array([N_GENES, N_CELLS], dtype=np.int32)
        text(m, "barcodes", barcodes)
        t = m.create_group("features")
        text(t, "name", genes)
        if ids is not None:
            text(t, "id", ids)
    return str(path)


def _check(a, *, genes, barcodes, ids) -> None:
    assert list(a.obs_names) == barcodes
    assert list(a.var_names) == genes
    assert list(a.var["gene_ids"]) == ids
    x = a.X.to_scipy()
    assert (x != COUNTS).nnz == 0
    # Reading the matrix leaves the names as they were.
    assert list(a.obs_names) == barcodes and list(a.var_names) == genes


@pytest.mark.parametrize("lazy", [True, False])
@pytest.mark.parametrize("length", [*range(3, 41), 100, 300, 2000])
def test_names_of_every_length(tmp_path, length, lazy):
    want = {"genes": _names("G", N_GENES, length), "barcodes": _names("C", N_CELLS, length + 1),
            "ids": _names("E", N_GENES, length + 2)}
    path = _write(tmp_path / "m.h5", **want)
    with h5py.File(path) as f:
        assert f["matrix/features/name"].dtype == f"S{length}"
    _check(ps.read_10x_h5(path, lazy=lazy), **want)


@pytest.mark.parametrize("lazy", [True, False])
@pytest.mark.parametrize("dtype", [None, h5py.string_dtype(), h5py.string_dtype("ascii"),
                                   h5py.string_dtype("utf-8", 23)])
def test_every_kind_of_text(tmp_path, dtype, lazy):
    want = {"genes": _names("G", N_GENES, 9), "barcodes": _names("C", N_CELLS, 18),
            "ids": _names("E", N_GENES, 15)}
    if dtype != h5py.string_dtype("ascii"):
        want["genes"][0] = "TCR-αβ"
    _check(ps.read_10x_h5(_write(tmp_path / "m.h5", **want, dtype=dtype), lazy=lazy), **want)


def _good(path) -> str:
    return _write(path, genes=_names("G", N_GENES, 7), barcodes=_names("C", N_CELLS, 18),
                  ids=_names("E", N_GENES, 15))


@pytest.mark.parametrize("lazy", [True, False])
@pytest.mark.parametrize("name", ["matrix/barcodes", "matrix/features/name", "matrix/features/id"])
@pytest.mark.parametrize(("values", "message"), [
    (np.arange(5), "not text"),
    (np.array([b"a", b"b"]), "holds 2 values"),
    (np.array([b"\xff\xfe"] * 5), "not UTF-8"),
])
def test_unreadable_names_are_an_error(tmp_path, name, values, message, lazy):
    path = _good(tmp_path / "m.h5")
    with h5py.File(path, "a") as f:
        del f[name]
        f[name] = values
    with pytest.raises(RuntimeError, match=message) as e:
        ps.read_10x_h5(path, lazy=lazy)
    assert name.rsplit("/", 1)[1] in str(e.value)


@pytest.mark.parametrize("lazy", [True, False])
@pytest.mark.parametrize("name", ["matrix/barcodes", "matrix/features/name", "matrix/features"])
def test_absent_names_are_an_error(tmp_path, name, lazy):
    path = _good(tmp_path / "m.h5")
    with h5py.File(path, "a") as f:
        del f[name]
    with pytest.raises(RuntimeError, match=name.rsplit("/", 1)[1]):
        ps.read_10x_h5(path, lazy=lazy)


@pytest.mark.parametrize("lazy", [True, False])
def test_a_file_without_ids_is_read(tmp_path, lazy):
    genes = _names("G", N_GENES, 7)
    path = _write(tmp_path / "m.h5", genes=genes, barcodes=_names("C", N_CELLS, 18))
    a = ps.read_10x_h5(path, lazy=lazy)
    assert list(a.var_names) == genes and "gene_ids" not in a.var


@pytest.mark.parametrize("lazy", [True, False])
@pytest.mark.parametrize("zipped", [True, False])
def test_the_matrix_folder_gives_the_same_analysis(tmp_path, zipped, lazy):
    want = {"genes": _names("G", N_GENES, 7), "barcodes": _names("C", N_CELLS, 18),
            "ids": _names("E", N_GENES, 15)}
    coo = COUNTS.tocoo()
    files = {
        "matrix.mtx": ["%%MatrixMarket matrix coordinate integer general",
                       f"{N_GENES} {N_CELLS} {coo.nnz}",
                       *(f"{g + 1} {c + 1} {int(v)}"
                         for c, g, v in zip(coo.row, coo.col, coo.data, strict=True))],
        "barcodes.tsv": want["barcodes"],
        "features.tsv": [f"{i}\t{g}\tGene Expression"
                         for i, g in zip(want["ids"], want["genes"], strict=True)],
    }
    for name, lines in files.items():
        data = ("\n".join(lines) + "\n").encode()
        (tmp_path / (f"{name}.gz" if zipped else name)).write_bytes(
            gzip.compress(data) if zipped else data)
    a = ps.read_10x_mtx(str(tmp_path), lazy=lazy)
    assert a.X.shape == (N_CELLS, N_GENES)
    _check(a, **want)


def test_a_gene_without_an_id_keeps_its_name(tmp_path):
    (tmp_path / "matrix.mtx").write_text(
        "%%MatrixMarket matrix coordinate integer general\n2 1 1\n2 1 5\n")
    (tmp_path / "barcodes.tsv").write_text("C0\n")
    (tmp_path / "features.tsv").write_text("E0\tG0\tGene Expression\n\tG1\tGene Expression\n")
    a = ps.read_10x_mtx(str(tmp_path))
    assert list(a.var_names) == ["G0", "G1"] and list(a.var["gene_ids"]) == ["E0", ""]


def test_names_and_ids_follow_the_genes(tmp_path, proj):
    """Through a selection, an ``.h5ad`` file and an analysis out of core."""
    path = _good(tmp_path / "m.h5")
    a = ps.read_10x_h5(path)
    genes, ids = list(a.var_names), list(a.var["gene_ids"])
    keep = np.arange(N_GENES) % 3 == 0
    sub = a[:, keep]
    assert list(sub.var_names) == [g for g, k in zip(genes, keep, strict=True) if k]
    assert list(sub.var["gene_ids"]) == [i for i, k in zip(ids, keep, strict=True) if k]
    out = str(tmp_path / "m.h5ad")
    a.write_h5ad(out)
    for mode in ("memory", "out-of-core"):
        b = ps.read_h5ad(out, mode=mode)
        assert list(b.var_names) == genes and list(b.obs_names) == list(a.obs_names)
        assert list(np.asarray(b.var["gene_ids"], dtype=object)) == ids

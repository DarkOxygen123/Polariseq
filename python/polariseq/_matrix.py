"""Matrix helpers: conversions to and from scipy, checks of what holds the values, and graphs."""

from __future__ import annotations

from typing import Any

import numpy as np

from polariseq import _results
from polariseq._polariseq import DiskMatrix, SparseMatrix


def _coerce_x(value: Any) -> Any:
    """Normalise a matrix assigned to ``AnnData.X``.

    Sparse input becomes a Rust-owned :class:`SparseMatrix` (one copy, then
    every pipeline step works on it in place); dense input stays a numpy array.
    """
    # A memory-mapped array (a result the Rust core wrote to the project)
    # stays one: its pages load when read.
    if isinstance(value, (SparseMatrix, DiskMatrix, np.memmap)) or value is None:
        return value
    if hasattr(value, "tocsr") and hasattr(value, "indptr"):
        return _sparse_from_scipy(value)
    return np.asarray(value)


def _in_memory(value: Any) -> Any:
    """``value`` with every memory-mapped array (also inside dicts and lists) as a plain array, so that
    an exported object can be written by anndata, h5py or pickle."""
    if isinstance(value, np.memmap):
        return np.asarray(value)
    if isinstance(value, dict):
        return {k: _in_memory(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_in_memory(v) for v in value)
    return value


def _sparse_from_scipy(x: Any) -> SparseMatrix:
    """Copy a scipy sparse matrix into a :class:`SparseMatrix` (single copy;
    ``int32`` indices are reinterpreted as ``uint32`` without a cast)."""
    x = x.tocsr()

    def _u32(a: np.ndarray) -> np.ndarray:
        a = np.ascontiguousarray(a)
        if a.dtype == np.int32:
            return a.view(np.uint32)
        return a.astype(np.uint32, copy=False)

    return SparseMatrix.from_arrays(
        np.ascontiguousarray(x.data, dtype=np.float32),
        _u32(x.indices),
        _u32(x.indptr),
        int(x.shape[0]),
        int(x.shape[1]),
    )


def _scipy_sparse(what: str) -> Any:
    """``scipy.sparse``, which only the hand-over of results to other tools needs (the ``scipy`` extra)."""
    try:
        import scipy.sparse as sp
    except ImportError:
        raise ImportError(
            f"{what} returns a SciPy sparse matrix, and SciPy is not installed. Polariseq's own analysis "
            'does not need it; to hand results to other tools, install it: pip install scipy (or the extra, '
            'pip install "polariseq[scipy] @ git+https://github.com/DarkOxygen123/Polariseq.git")'
        ) from None
    return sp


def _sparse_to_scipy(m: SparseMatrix) -> Any:
    """Copy a :class:`SparseMatrix` out to a ``scipy.sparse.csr_matrix``."""
    sp = _scipy_sparse("SparseMatrix.to_scipy()")

    data, indices, indptr = m.to_arrays()
    return sp.csr_matrix((data, indices.astype(np.int32), indptr.astype(np.int32)), shape=m.shape)

# Convenience methods on the Rust class so users never need the helpers above.
SparseMatrix.to_scipy = _sparse_to_scipy

SparseMatrix.from_scipy = staticmethod(_sparse_from_scipy)


def _is_sparse(x: object) -> bool:
    """Whether ``x`` is the Rust-owned :class:`SparseMatrix`."""
    return isinstance(x, SparseMatrix)


def _is_disk(x: object) -> bool:
    """Whether ``x`` is the matrix of an out-of-core analysis (:class:`DiskMatrix`)."""
    return isinstance(x, DiskMatrix)


def _held_bytes(adata) -> int:
    """What a run holds in memory besides a graph step's inputs, as the plan
    counts it: the matrix when it is in memory, and the process itself."""
    from polariseq.planning import PROCESS_OVERHEAD_BYTES, _csr_bytes

    x = getattr(adata, "_X", None)
    if isinstance(x, SparseMatrix):
        return _csr_bytes(int(x.nnz), int(x.shape[0])) + PROCESS_OVERHEAD_BYTES
    if isinstance(x, np.ndarray) and _results.mapping(x) is None:
        return int(x.nbytes) + PROCESS_OVERHEAD_BYTES
    return PROCESS_OVERHEAD_BYTES


def _as_u32(a) -> np.ndarray:
    """``a`` as uint32 without a copy where possible: SciPy stores indices
    as int32, whose non-negative values have the same bits as uint32."""
    a = np.asarray(a)
    if a.dtype == np.uint32:
        return a
    if a.dtype == np.int32:
        return a.view(np.uint32)
    return a.astype(np.uint32)


def _as_i32(a, max_value: int) -> np.ndarray:
    """The reverse of :func:`_as_u32`, for handing Rust's arrays to SciPy
    without the int32 copy it would otherwise make. ``max_value`` bounds the
    values (the last row pointer, or the column count for indices)."""
    a = np.asarray(a)
    if a.dtype == np.int32:
        return a
    if a.dtype == np.uint32 and max_value < 2**31:
        return a.view(np.int32)
    return a.astype(np.int64)


def _csr_from_arrays(indptr, indices, data, n_obs):
    """Construct a scipy CSR matrix from its arrays, reusing their buffers."""
    try:
        import scipy.sparse as sp

        indptr = np.asarray(indptr)
        nnz = int(indptr[-1]) if indptr.size else 0
        if max(nnz, n_obs) < 2**31:
            ip, ix = _as_i32(indptr, nnz), _as_i32(indices, n_obs)
        else:
            ip, ix = indptr.astype(np.int64), np.asarray(indices).astype(np.int64)
        return sp.csr_matrix((np.asarray(data), ix, ip), shape=(n_obs, n_obs), copy=False)
    except ImportError:
        # No SciPy (it is the optional `scipy` extra): the graph's CSR arrays, as the core wrote them.
        return _CSRGraph(np.asarray(indptr), np.asarray(indices), np.asarray(data), (n_obs, n_obs))


class _CSRGraph:
    """A neighbour graph as CSR arrays, stored in ``obsp`` when SciPy is not installed.

    Carries what Polariseq's own steps read (``indptr``, ``indices``, ``data``, ``shape``, ``nnz``). The
    core writes every row sorted by column with no duplicates, which the two flags record.
    ``to_scipy()`` converts it once SciPy is installed.
    """

    has_sorted_indices = True
    has_canonical_format = True

    def __init__(self, indptr, indices, data, shape):
        self.indptr, self.indices, self.data, self.shape = indptr, indices, data, shape

    @property
    def nnz(self) -> int:
        return int(self.indptr[-1]) if self.indptr.size else 0

    def to_scipy(self) -> Any:
        sp = _scipy_sparse("to_scipy()")
        return sp.csr_matrix((self.data, self.indices, self.indptr), shape=self.shape)

    def __repr__(self) -> str:
        return f"<{self.shape[0]} x {self.shape[1]} neighbour graph, {self.nnz} entries (CSR arrays)>"

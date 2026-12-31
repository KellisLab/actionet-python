"""Row sums of whole backed sparse matrices: one pass over the stored arrays, with the bits of scipy's sums.

Normalization stores ``value * target / row_sum``, so a sum that differs in the last bit changes the stored matrix.
"""

from __future__ import annotations

import anndata as ad
import h5py
import numpy as np
import pytest
import scipy.sparse as sp

import actionet as an
from actionet.io import matrix_source
from actionet.io.matrix_source import MatrixSource

N_OBS, N_VARS = 211, 173
DTYPES = ["float64", "float32", "int64", "int32", "int16", "uint8", "uint32", "uint64", "bool"]


def _matrix(fmt: str, dtype: str, seed: int = 0) -> sp.spmatrix:
    """A matrix with empty rows and columns whose float sums depend on the order of the additions."""
    rng = np.random.default_rng(seed)
    dense = rng.random((N_OBS, N_VARS)) < 0.4
    dense[[0, 5, 6, N_OBS - 1]] = False
    dense[:, [0, 9, N_VARS - 1]] = False
    values = np.exp(rng.normal(0, 6, dense.shape)) if dtype.startswith("float") else rng.integers(1, 100, dense.shape)
    matrix = sp.csr_matrix(np.where(dense, values, 0)).asformat(fmt)
    return matrix.astype(np.dtype(dtype))


def _write(path, matrix, layer: str | None = None) -> str:
    adata = ad.AnnData(matrix if layer is None else sp.csr_matrix(matrix.shape, dtype=np.float32))
    if layer is not None:
        adata.layers[layer] = matrix
    adata.write_h5ad(path)
    return str(path)


def _general(source: MatrixSource, chunk_size: int) -> np.ndarray:
    """The sums chunk by chunk, as for every other matrix."""
    out = np.zeros(source.n_obs)
    for chunk in source.iter_row_chunks(chunk_size=chunk_size):
        out[chunk.start:chunk.end] = np.asarray(chunk.block.sum(axis=1)).ravel()
    return out


def _same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _no_chunks(monkeypatch) -> None:
    def fail(*args, **kwargs):
        raise AssertionError("row_sums took the general path")

    monkeypatch.setattr(MatrixSource, "iter_row_chunks", fail)


@pytest.mark.parametrize("buffer_bytes", [1, 1000, 1 << 24])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_bits_of_scipy(tmp_path, monkeypatch, fmt, dtype, buffer_bytes):
    if fmt == "csc" and buffer_bytes == 1:
        buffer_bytes = 100
    backed = ad.read_h5ad(_write(tmp_path / "x.h5ad", _matrix(fmt, dtype)), backed="r")
    source = MatrixSource(backed)
    expected = _general(source, chunk_size=37)
    monkeypatch.setattr(matrix_source, "_ROW_SUM_BUFFER_BYTES", buffer_bytes)
    _no_chunks(monkeypatch)
    assert _same_bits(source.row_sums(chunk_size=37), expected)
    backed.file.close()


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_layer(tmp_path, monkeypatch, fmt):
    backed = ad.read_h5ad(_write(tmp_path / "x.h5ad", _matrix(fmt, "float64"), layer="raw"), backed="r")
    source = MatrixSource(backed, layer="raw")
    expected = _general(source, chunk_size=50)
    assert _same_bits(source.row_sums(), expected)
    backed.file.close()


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_unsorted_and_duplicate_indices(tmp_path, monkeypatch, fmt):
    """The stored order decides the order of the additions."""
    path = _write(tmp_path / "x.h5ad", _matrix(fmt, "float32"))
    rng = np.random.default_rng(3)
    with h5py.File(path, "r+") as handle:
        indices = handle["X/indices"][...]
        indptr = handle["X/indptr"][...]
        for begin, end in zip(indptr[:-1], indptr[1:]):
            rng.shuffle(indices[begin:end])
            if end - begin > 2:
                indices[begin + 1] = indices[begin]
        handle["X/indices"][...] = indices
    backed = ad.read_h5ad(path, backed="r")
    source = MatrixSource(backed)
    expected = _general(source, chunk_size=64)
    _no_chunks(monkeypatch)
    assert _same_bits(source.row_sums(), expected)
    backed.file.close()


@pytest.mark.parametrize("value", [-1, N_OBS])
def test_csc_rows_outside_the_matrix_are_left_out(tmp_path, value):
    path = _write(tmp_path / "x.h5ad", _matrix("csc", "float64"))
    with h5py.File(path, "r+") as handle:
        handle["X/indices"][7] = value
        data, indices = handle["X/data"][...], handle["X/indices"][...]
    keep = (indices >= 0) & (indices < N_OBS)
    expected = np.zeros(N_OBS)
    np.add.at(expected, indices[keep], data[keep])
    backed = ad.read_h5ad(path, backed="r")
    assert _same_bits(MatrixSource(backed).row_sums(), expected)
    backed.file.close()


def test_empty_matrix(tmp_path):
    for fmt in ("csr", "csc"):
        path = _write(tmp_path / f"{fmt}.h5ad", sp.csr_matrix((5, 4), dtype=np.float32).asformat(fmt))
        backed = ad.read_h5ad(path, backed="r")
        assert _same_bits(MatrixSource(backed).row_sums(), np.zeros(5))
        backed.file.close()


def test_views_and_column_subsets_keep_the_general_path(tmp_path):
    matrix = _matrix("csr", "float64")
    backed = ad.read_h5ad(_write(tmp_path / "x.h5ad", matrix), backed="r")
    rows = np.array([3, 20, 100, 101])
    np.testing.assert_allclose(MatrixSource(backed[rows]).row_sums(), np.asarray(matrix[rows].sum(axis=1)).ravel(), rtol=1e-13)
    cols = np.array([1, 2, 50])
    np.testing.assert_allclose(
        MatrixSource(backed).row_sums(col_indices=cols), np.asarray(matrix[:, cols].sum(axis=1)).ravel(), rtol=1e-13
    )
    backed.file.close()


def test_csc_never_loads_the_matrix(tmp_path, monkeypatch):
    backed = ad.read_h5ad(_write(tmp_path / "x.h5ad", _matrix("csc", "float32")), backed="r+")
    kind = type(backed.X)

    def fail(self, *args, **kwargs):
        raise AssertionError("the whole CSC matrix was loaded")

    monkeypatch.setattr(kind, "to_memory", fail)
    monkeypatch.setattr(kind, "__getitem__", fail)
    MatrixSource(backed).row_sums()
    an.io.create_lazy_transform(backed)
    backed.file.close()

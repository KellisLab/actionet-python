"""The read-ahead of a layer that was just written and is loaded into memory (``matrix_read_ahead``).

What the disk is asked for is tested in C++ (``src/libactionet/tests/test_read_hints.cpp``). Here: when it is
used, that nothing depends on it, and that it never gets in the way of the read.
"""

from __future__ import annotations

import sys
import time
from types import SimpleNamespace

import anndata as ad
import h5py
import numpy as np
import pytest
import scipy.sparse as sp

import actionet as an
from actionet import _core
from actionet.io import native_h5ad
from actionet.io.backed_adapter import BackedMatrixLocation

COUNTS = sp.random(300, 80, density=0.3, format="csr", random_state=0, data_rvs=lambda n: np.arange(1.0, n + 1) % 17 + 1)


@pytest.fixture(params=["csr", "csc", "dense"])
def path(request, tmp_path):
    path = tmp_path / "a.h5ad"
    ad.AnnData(COUNTS.toarray() if request.param == "dense" else COUNTS.asformat(request.param)).write_h5ad(path)
    return path


@pytest.fixture
def opened(monkeypatch):
    """The matrices that are read ahead, however small they are."""
    monkeypatch.setattr(native_h5ad, "_READ_AHEAD_MIN_BYTES", 0)
    monkeypatch.delenv("ACTIONET_BACKED_IO_ENGINE", raising=False)
    calls = []
    original = _core.MatrixReadAhead
    monkeypatch.setattr(_core, "MatrixReadAhead", lambda file, group: calls.append(group) or original(file, group))
    return calls


def _normalize(path) -> np.ndarray:
    adata = ad.read_h5ad(path, backed="r+")
    an.normalize_anndata(adata, layer_added="norm")
    values = adata.layers["norm"]
    adata.file.close()
    values = np.asarray(values.toarray() if sp.issparse(values) else values)
    stored = ad.read_h5ad(path).layers["norm"]
    np.testing.assert_array_equal(values, stored.toarray() if sp.issparse(stored) else stored)
    return values


def _expected(path) -> np.ndarray:
    adata = ad.read_h5ad(path)
    an.normalize_anndata(adata, layer_added="norm")
    values = adata.layers["norm"]
    return np.asarray(values.toarray() if sp.issparse(values) else values)


def test_new_layer_is_read_ahead(path, opened):
    expected = _expected(path)
    np.testing.assert_allclose(_normalize(path), expected, rtol=1e-6)
    assert opened == ["/layers/norm"]


@pytest.mark.parametrize("reason", ["small", "python engine", "no memory", "unknown memory", "failure"])
def test_layer_is_read_without_it(path, opened, monkeypatch, reason):
    expected = _expected(path)
    if reason == "small":
        monkeypatch.setattr(native_h5ad, "_READ_AHEAD_MIN_BYTES", 1 << 30)
    elif reason == "python engine":
        monkeypatch.setenv("ACTIONET_BACKED_IO_ENGINE", "python")
    elif reason == "failure":
        def fail(file, group):
            raise RuntimeError("no")
        monkeypatch.setattr(_core, "MatrixReadAhead", fail)
    else:
        available = 1000 if reason == "no memory" else None
        monkeypatch.setattr(native_h5ad, "memory_state", lambda: SimpleNamespace(available=available))
    np.testing.assert_allclose(_normalize(path), expected, rtol=1e-6)
    assert opened == []


def test_error_of_the_read_is_kept(path, opened):
    with pytest.raises(ValueError, match="mine"):
        with native_h5ad.matrix_read_ahead(BackedMatrixLocation(str(path), "/X"), 1):
            raise ValueError("mine")
    assert opened == ["/X"]


def test_missing_matrix(tmp_path, path):
    with pytest.raises(RuntimeError):
        _core.MatrixReadAhead(str(path), "/nothing")
    with pytest.raises(RuntimeError, match="failed to open"):
        _core.MatrixReadAhead(str(tmp_path / "none.h5ad"), "/X")


@pytest.mark.parametrize("fmt", ["csr", "csc", "dense"])
@pytest.mark.parametrize("operation", ["copy", "subset", "transform"])
def test_transfers_of_empty_matrices(tmp_path, fmt, operation):
    """Chunked datasets of length 0: there is nothing to ask for."""
    source, destination = tmp_path / "a.h5ad", tmp_path / "b.h5ad"
    shape = (0, 80) if fmt == "dense" else (30, 80)
    ad.AnnData(np.zeros(shape) if fmt == "dense" else sp.csr_matrix(shape).asformat(fmt)).write_h5ad(source)
    with h5py.File(source, "r+") as handle:
        for name in ["X"] if fmt == "dense" else ["X/data", "X/indices"]:
            node = handle[name]
            attributes = dict(node.attrs)
            values, cols = node[()], node.shape[1:]
            del handle[name]
            chunked = handle.create_dataset(name, data=values, chunks=(16, *cols), maxshape=(None, *cols))
            chunked.attrs.update(attributes)
    h5py.File(destination, "w").close()
    arguments = (str(source), "/X", str(destination), "/X")
    if operation == "copy":
        _core.h5ad_copy_matrix(*arguments)
    elif operation == "subset":
        _core.h5ad_subset_matrix(*arguments, np.arange(shape[0])[::2], np.arange(5))
    else:
        _core.h5ad_transform_matrix(*arguments, np.ones(shape[0]), apply_log=True)
    with h5py.File(destination) as handle:
        assert (handle["X"] if fmt == "dense" else handle["X/data"]).size == 0


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="hints are given on Linux only")
def test_contiguous_matrix_is_asked_for(tmp_path):
    path = tmp_path / "a.h5ad"
    values = np.arange(12000.0).reshape(120, 100)
    ad.AnnData(values).write_h5ad(path)
    reader = _core.MatrixReadAhead(str(path), "/X")
    for _ in range(1000):
        if reader.bytes_asked >= values.nbytes:
            break
        time.sleep(0.005)
    assert reader.bytes_asked == values.nbytes

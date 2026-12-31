"""``native_copy_matrix`` copies stored bytes where it can, and can share the indices of another matrix.

``src/libactionet/tests/test_h5ad_matrix_io.cpp`` has the cases of the storage: filter masks,
chunks that were never written, partial and large chunks.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from actionet.io.native_h5ad import native_copy_matrix

from .helpers import count_matrix, write_dense, write_sparse

STORAGE = {
    "contiguous": {},
    "chunks": {"chunks": (997,)},
    "gzip": {"chunks": (997,), "compression": "gzip", "shuffle": True},
}


def _copy(source, target, path="/X", **kwargs):
    return native_copy_matrix(
        str(source), "/X", str(target), path, max_rows_per_batch=16384, preserve_layout=kwargs.pop("preserve_layout", True), **kwargs
    )


@pytest.mark.parametrize("storage", STORAGE)
def test_copy_decodes_only_what_changes(tmp_path, storage):
    X = count_matrix((400, 300))
    source, target = tmp_path / "source.h5", tmp_path / "target.h5"
    for index_dtype in (np.int32, np.int64):
        write_sparse(source, X, indices=index_dtype, **STORAGE[storage])
        h5py.File(target, "w").close()
        stats = _copy(source, target)
        with h5py.File(source) as f, h5py.File(target) as g:
            stored = {name: f["X"][name].id.get_storage_size() for name in ("data", "indices")}
            for name in ("data", "indices", "indptr"):
                np.testing.assert_array_equal(g["X"][name][:], f["X"][name][:])
                assert g["X"][name].chunks == f["X"][name].chunks and g["X"][name].compression == f["X"][name].compression
            assert g["X/indices"].dtype == np.int32
        if index_dtype == np.int32:
            assert (stats["bytes_copied_raw"], stats["bytes_decoded"]) == (stored["data"] + stored["indices"], 0)
        else:
            assert (stats["bytes_copied_raw"], stats["bytes_decoded"]) == (stored["data"], 8 * X.nnz)

    stats = _copy(source, target, preserve_layout=False)
    assert (stats["bytes_copied_raw"] == 0) == (storage == "gzip")


@pytest.mark.parametrize("exact", [False, True])
def test_copy_shares_indices(tmp_path, exact):
    X = count_matrix((400, 300))
    source, layer, target = tmp_path / "source.h5", tmp_path / "layer.h5", tmp_path / "target.h5"
    write_sparse(source, X, **STORAGE["gzip"])
    write_sparse(layer, X * 0.5, **STORAGE["gzip"])
    h5py.File(target, "w").close()
    _copy(source, target)
    stats = _copy(layer, target, "/layers/half", destination_structure_path="/X", destination_structure_is_exact_copy=exact)
    assert stats["bytes_decoded"] == 0
    with h5py.File(target) as f:
        assert f["layers/half/indices"] == f["X/indices"] and f["layers/half/indptr"] != f["X/indptr"]
        np.testing.assert_array_equal(f["layers/half/data"][:], X.data * 0.5)

    other = X.copy()
    other.indices[:2] = other.indices[1::-1].copy()
    write_sparse(layer, other)
    with pytest.raises(ValueError, match="different indices"):
        _copy(layer, target, "/layers/other", destination_structure_path="/X")
    write_dense(layer, np.ones((2, 3)))
    with pytest.raises(ValueError, match="Only a sparse"):
        _copy(layer, target, "/layers/dense", destination_structure_path="/X")

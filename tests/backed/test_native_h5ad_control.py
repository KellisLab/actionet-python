"""Rollback-switch and native preflight behavior."""

import logging

import anndata as ad
import h5py
import numpy as np
import pytest
import scipy.sparse as sp

import actionet as an
from actionet import _core
from actionet.io.backed_adapter import BackedMatrixLocation
from actionet.io.native_h5ad import (
    NativeCapabilityError,
    backed_io_engine,
    plan_native_subset,
)


def test_backed_io_engine_rejects_unknown_value(monkeypatch):
    monkeypatch.setenv("ACTIONET_BACKED_IO_ENGINE", "surprise")
    with pytest.raises(ValueError, match="auto, native, or python"):
        backed_io_engine()


def test_python_engine_skips_native_inspection(monkeypatch):
    monkeypatch.setenv("ACTIONET_BACKED_IO_ENGINE", "python")

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("native inspection should not run")

    monkeypatch.setattr(_core, "h5ad_inspect_matrix", fail_if_called)
    location = BackedMatrixLocation("/source.h5ad", "/X")
    assert (
        plan_native_subset(
            location,
            np.array([0], dtype=np.int64),
            np.array([0], dtype=np.int64),
        )
        is None
    )


@pytest.mark.parametrize(
    ("engine", "raises"),
    [("auto", False), ("native", True)],
)
def test_filter_capability_is_rejected_during_preflight(
    monkeypatch,
    engine,
    raises,
):
    monkeypatch.setenv("ACTIONET_BACKED_IO_ENGINE", engine)
    monkeypatch.setattr(
        _core,
        "h5ad_inspect_matrix",
        lambda *_args: {
            "encoding": "csr",
            "datasets": [
                {
                    "filters": [
                        {
                            "id": 32001,
                            "name": "external",
                            "decode_available": True,
                            "encode_available": False,
                        }
                    ]
                }
            ],
        },
    )
    location = BackedMatrixLocation("/source.h5ad", "/X")

    def call():
        return plan_native_subset(
            location,
            np.array([0], dtype=np.int64),
            np.array([0], dtype=np.int64),
        )

    if raises:
        with pytest.raises(NativeCapabilityError, match="no encoder"):
            call()
    else:
        assert call() is None


def _lzf_file(path):
    """AnnData whose X has the LZF filter: h5py brings it, the native HDF5 library does not know it."""
    rng = np.random.default_rng(0)
    X = sp.csr_matrix(rng.poisson(0.5, (60, 30)).astype(np.float64))
    ad.AnnData(X).write_h5ad(path)
    with h5py.File(path, "r+") as f:
        for name in ("data", "indices"):
            values = f["X"][name][...]
            del f["X"][name]
            f["X"].create_dataset(name, data=values, chunks=True, compression="lzf")
    return X


def _native_reads_lzf(path):
    datasets = _core.h5ad_inspect_matrix(str(path), "/X")["datasets"]
    return all(f["decode_available"] for d in datasets for f in d["filters"])


def test_fallback_is_reported_once_per_matrix_and_reason(tmp_path, monkeypatch, caplog):
    path = tmp_path / "lzf.h5ad"
    X = _lzf_file(path)
    if _native_reads_lzf(path):
        pytest.skip("h5py and the native engine share one HDF5 library here, which knows LZF")
    monkeypatch.setenv("ACTIONET_BACKED_IO_ENGINE", "auto")
    adata = ad.read_h5ad(path, backed="r+")
    with caplog.at_level(logging.WARNING, logger="actionet"):
        for i in range(2):
            new = an.subset_anndata(adata, np.arange(20), None, inplace=False, output_file=str(tmp_path / f"{i}.h5ad"))
            np.testing.assert_array_equal(new.X[...].toarray(), X[:20].toarray())
            new.file.close()
        an.compute_filter_masks(adata, min_feats_per_cell=1)
        an.normalize_anndata(adata)
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == len(set(messages)) == 1, messages
    assert "/X of" in messages[0] and "lzf" in messages[0].lower()

    monkeypatch.setenv("ACTIONET_BACKED_IO_ENGINE", "native")
    for operation in (lambda: an.subset_anndata(adata, np.arange(20), None), lambda: an.normalize_anndata(adata)):
        with pytest.raises(NativeCapabilityError, match="(?i)lzf"):
            operation()
    adata.file.close()


def test_matrix_that_this_hdf5_cannot_open_is_not_reported_as_missing(tmp_path):
    """A datatype of HDF5 2.0 in a file that an older HDF5 reads: the matrix is there but does not open."""
    path = str(tmp_path / "new_type.h5")
    if not hasattr(h5py.h5t, "COMPLEX_IEEE_F32LE"):
        pytest.skip("this h5py cannot write a datatype of HDF5 2.0")
    with h5py.File(path, "w") as f:
        h5py.h5d.create(f.id, b"X", h5py.h5t.COMPLEX_IEEE_F32LE, h5py.h5s.create_simple((3, 2)))
    # HDF5 2.0 and later open it, and the matrix is refused for its type.
    message = "Failed to open the HDF5 object at '/X'|must have an integer or floating dtype"
    for call in (_core.h5ad_inspect_matrix, _core.create_backed_operator):
        with pytest.raises(RuntimeError, match=message):
            call(path, "/X")

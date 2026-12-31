"""The native persisted transform (backed ``normalize_anndata``): stored bits, layouts and errors.

The value loop runs on the thread team and float32 output is narrowed before HDF5 sees it. Neither may change a
stored bit, whatever the number of threads and the size of the buffers.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pytest
import scipy.sparse as sp

import actionet as an
from actionet import _core

from .helpers import write_arrays, write_dense

ROWS, COLS = 600, 900  # 216,000 values: above the threshold of the team (65,536)
FORMATS = ["csr", "csc", "dense"]


def _write_source(path, fmt: str, *, chunks=(1000,), index_dtype=np.int32, **filters) -> None:
    rng = np.random.default_rng(0)
    dense = np.where(rng.random((ROWS, COLS)) < 0.4, np.exp(rng.normal(0, 4, (ROWS, COLS))), 0.0)
    dense[[0, 7, 8, ROWS - 1]] = 0
    if fmt == "dense":
        write_dense(path, dense, chunks=None if chunks is None else (64, 100), **filters)
        return
    matrix = sp.csr_matrix(dense).asformat(fmt)
    write_arrays(path, fmt, matrix.shape, matrix.data, matrix.indices.astype(index_dtype), matrix.indptr.astype(np.int64),
                 chunks=chunks, **filters)


def _scale() -> np.ndarray:
    scale = np.random.default_rng(1).random(ROWS) * 10
    scale[::7] = 0
    return scale


def _transform(source, destination, **options) -> dict:
    with h5py.File(destination, "w"):
        pass
    options.setdefault("apply_log", True)
    return _core.h5ad_transform_matrix(str(source), "/X", str(destination), "/X", _scale(), **options)


def _arrays(path, group: str = "X") -> dict[str, np.ndarray]:
    with h5py.File(path) as handle:
        node = handle[group]
        return {"data": node[...]} if isinstance(node, h5py.Dataset) else {k: node[k][...] for k in node}


def _digest(path) -> str:
    digest = hashlib.sha256()
    for name, values in sorted(_arrays(path).items()):
        digest.update(f"{name} {values.dtype} {values.shape}".encode() + values.tobytes())
    return digest.hexdigest()


def _hdf5_float32(values: np.ndarray, path) -> np.ndarray:
    """The float32 values that HDF5 stores for doubles."""
    with h5py.File(path, "w") as handle:
        handle.create_dataset("v", shape=values.shape, dtype="f4")[...] = values
        return handle["v"][...]


@pytest.mark.parametrize("output_dtype", ["float32", "float64"])
@pytest.mark.parametrize("fmt", FORMATS)
def test_values_without_log_are_the_scaled_doubles(tmp_path, fmt, output_dtype):
    source, out = tmp_path / "in.h5", tmp_path / "out.h5"
    _write_source(source, fmt)
    before = _arrays(source)
    if fmt == "dense":
        scale = _scale()[:, None]
    elif fmt == "csr":
        scale = np.repeat(_scale(), np.diff(before["indptr"]))
    else:
        scale = _scale()[before["indices"]]
    expected = before["data"] * scale
    if output_dtype == "float32":
        expected = _hdf5_float32(expected, tmp_path / "f4.h5")
    _transform(source, out, apply_log=False, output_dtype=output_dtype)
    after = _arrays(out)
    assert after["data"].dtype == np.dtype(output_dtype)
    assert after["data"].tobytes() == expected.tobytes()
    if fmt != "dense":
        np.testing.assert_array_equal(after["indices"], before["indices"])
        np.testing.assert_array_equal(after["indptr"], before["indptr"])

    _transform(source, out, output_dtype="float64")
    np.testing.assert_allclose(_arrays(out)["data"], np.log1p(before["data"] * scale), rtol=1e-12)


@pytest.mark.parametrize("options", [{}, {"pseudocount": 0.5, "log_scale": 1 / np.log(2)}], ids=["log1p", "log2"])
@pytest.mark.parametrize("output_dtype", ["float32", "float64"])
@pytest.mark.parametrize("fmt", FORMATS)
def test_bits_do_not_depend_on_the_buffers(tmp_path, fmt, output_dtype, options):
    """Small buffers keep every batch on one thread; the default uses the team."""
    source, out = tmp_path / "in.h5", tmp_path / "out.h5"
    _write_source(source, fmt)
    digests = set()
    # Less than a chunk, not a multiple of one, and the default.
    for budget in (4096, 100_000, 128 << 20):
        stats = _transform(source, out, output_dtype=output_dtype, max_buffer_bytes=budget, **options)
        digests.add(_digest(out))
        # A batch of a dense matrix has at least one row.
        assert stats["peak_buffer_bytes"] <= max(budget, 12 * COLS if fmt == "dense" else 0)
    assert len(digests) == 1


def test_one_value_per_batch(tmp_path):
    source, out = tmp_path / "in.h5", tmp_path / "out.h5"
    write_arrays(source, "csr", (ROWS, 5), np.arange(1.0, 8.0), np.array([0, 1, 4, 2, 0, 1, 3], dtype=np.int32),
                 np.minimum(np.arange(ROWS + 1) * 3, 7))
    digests = set()
    for budget in (1, 128 << 20):
        _transform(source, out, max_buffer_bytes=budget)
        digests.add(_digest(out))
    assert len(digests) == 1


_CHILD = """
import sys, pathlib
sys.path.insert(0, sys.argv[1])
import backed.test_normalize_native as t
folder = pathlib.Path(sys.argv[2])
for fmt in t.FORMATS:
    for dtype in ("float32", "float64"):
        t._transform(folder / f"{fmt}.h5", folder / "child.h5", output_dtype=dtype)
        print("DIGEST", fmt, dtype, t._digest(folder / "child.h5"))
"""


def test_bits_do_not_depend_on_the_threads(tmp_path):
    expected = []
    for fmt in FORMATS:
        _write_source(tmp_path / f"{fmt}.h5", fmt)
        for dtype in ("float32", "float64"):
            _transform(tmp_path / f"{fmt}.h5", tmp_path / "out.h5", output_dtype=dtype)
            expected.append(f"DIGEST {fmt} {dtype} {_digest(tmp_path / 'out.h5')}")
    for threads in ("1", "2", "5"):
        result = subprocess.run(
            [sys.executable, "-c", _CHILD, str(Path(__file__).parents[1]), str(tmp_path)],
            env={**os.environ, "OMP_NUM_THREADS": threads},
            capture_output=True, text=True, check=True, timeout=300,
        )
        assert [line for line in result.stdout.splitlines() if line.startswith("DIGEST")] == expected


@pytest.mark.parametrize("index_dtype", [np.int16, np.int64, np.uint32, np.uint64])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_index_types(tmp_path, fmt, index_dtype):
    """Indices are stored as int32 whatever their type in the source."""
    digests = set()
    for dtype in (np.int32, index_dtype):
        _write_source(tmp_path / "in.h5", fmt, index_dtype=dtype)
        _transform(tmp_path / "in.h5", tmp_path / "out.h5")
        digests.add(_digest(tmp_path / "out.h5"))
        assert _arrays(tmp_path / "out.h5")["indices"].dtype == np.int32
    assert len(digests) == 1


@pytest.mark.parametrize(
    "layout",
    [
        {"chunks": None},
        {"chunks": (1000,)},
        {"chunks": (1000,), "compression": "gzip"},
        {"chunks": (1000,), "compression": "gzip", "shuffle": True},
    ],
    ids=["contiguous", "chunked", "gzip", "gzip-shuffle"],
)
@pytest.mark.parametrize("fmt", FORMATS)
def test_layout_is_kept(tmp_path, fmt, layout):
    _write_source(tmp_path / "plain.h5", fmt)
    _write_source(tmp_path / "in.h5", fmt, **layout)
    _transform(tmp_path / "plain.h5", tmp_path / "expected.h5")
    _transform(tmp_path / "in.h5", tmp_path / "out.h5")
    assert _digest(tmp_path / "out.h5") == _digest(tmp_path / "expected.h5")
    names = ["X"] if fmt == "dense" else ["X/data", "X/indices"]
    with h5py.File(tmp_path / "in.h5") as before, h5py.File(tmp_path / "out.h5") as after:
        for name in names:
            for prop in ("chunks", "compression", "compression_opts", "shuffle"):
                assert getattr(after[name], prop) == getattr(before[name], prop), (name, prop)


@pytest.mark.parametrize("engine", ["python", "native"])
@pytest.mark.parametrize("fmt", FORMATS)
def test_backed_normalization_keeps_the_filters(tmp_path, monkeypatch, fmt, engine):
    """Also the Python engine, which dropped the shuffle filter and the checksum."""
    monkeypatch.setenv("ACTIONET_BACKED_IO_ENGINE", engine)
    counts = np.random.default_rng(5).poisson(0.7, (60, 40)).astype(np.float64)
    counts[:, 0] += 1
    path = tmp_path / "a.h5ad"
    ad.AnnData(counts).write_h5ad(path)
    with h5py.File(path, "r+") as f:
        del f["X"]
        ad.io.write_elem(f, "X", counts if fmt == "dense" else sp.csr_matrix(counts).asformat(fmt),
                         dataset_kwargs={"compression": "gzip", "shuffle": True, "fletcher32": True})
    adata = ad.read_h5ad(path, backed="r+")
    an.normalize_anndata(adata, layer_added="norm")
    an.normalize_anndata(adata)
    adata.file.close()
    expected = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 1e4)
    stored = ad.read_h5ad(path)
    for matrix in (stored.X, stored.layers["norm"]):
        np.testing.assert_allclose(matrix if fmt == "dense" else matrix.toarray(), expected, rtol=1e-6)
    with h5py.File(path) as f:
        for name in ("X", "layers/norm"):
            dataset = f[name] if fmt == "dense" else f[name]["data"]
            assert (dataset.compression, dataset.shuffle, dataset.fletcher32) == ("gzip", True, True), name


def test_large_compressed_chunks_are_read_once(tmp_path):
    """A chunk larger than a batch: every batch that touches a part of it would decompress all of it."""
    chunk, nnz = 6_000_000, 12_000_000
    source, out = tmp_path / "in.h5", tmp_path / "out.h5"
    write_arrays(source, "csr", (ROWS, nnz // ROWS), np.ones(nnz, dtype=np.float32), np.zeros(nnz, dtype=np.int32),
                 np.arange(ROWS + 1, dtype=np.int64) * (nnz // ROWS), chunks=(chunk,), compression="gzip", compression_opts=1)
    stats = _transform(source, out, apply_log=False)
    assert stats["span_count"] == 2
    np.testing.assert_array_equal(_arrays(out)["data"], np.repeat(_scale().astype(np.float32), nnz // ROWS))


@pytest.mark.parametrize("budget", [100_000, 128 << 20], ids=["one thread", "team"])
@pytest.mark.parametrize(
    "bad, message",
    [
        ({150_000: -3}, "Sparse indices contain a negative value"),
        ({150_000: ROWS}, "CSC transform encountered an out-of-bounds row index"),
        # A negative index is reported first, wherever it is.
        ({100: ROWS, 200_000: -1}, "Sparse indices contain a negative value"),
    ],
)
def test_invalid_csc_rows(tmp_path, bad, message, budget):
    source = tmp_path / "in.h5"
    _write_source(source, "csc")
    with h5py.File(source, "r+") as handle:
        for position, value in bad.items():
            handle["X/indices"][position] = value
    with pytest.raises(RuntimeError, match=message):
        _transform(source, tmp_path / "out.h5", max_buffer_bytes=budget)


@pytest.fixture
def adata_path(tmp_path):
    def write(fmt: str) -> str:
        rng = np.random.default_rng(5)
        counts = rng.poisson(0.7, (300, 400)).astype(np.float64)
        counts[:, 0] += 1
        adata = ad.AnnData(sp.csr_matrix(counts).asformat(fmt))
        path = tmp_path / f"{fmt}.h5ad"
        adata.write_h5ad(path)
        return str(path)

    return write


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_layer_added_shares_the_structure(adata_path, monkeypatch, fmt):
    monkeypatch.setenv("ACTIONET_BACKED_IO_ENGINE", "native")
    path = adata_path(fmt)
    counts = ad.read_h5ad(path).X.toarray()
    adata = ad.read_h5ad(path, backed="r+")
    an.normalize_anndata(adata, layer_added="lognorm", target_sum=1e4)
    adata.file.close()
    expected = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 1e4)
    with h5py.File(path) as handle:
        assert handle["layers/lognorm/indices"] == handle["X/indices"]  # one object, two links
    after = ad.read_h5ad(path)
    np.testing.assert_array_equal(after.X.toarray(), counts)
    np.testing.assert_allclose(after.layers["lognorm"].toarray(), expected, rtol=1e-6)


def test_failure_leaves_the_file_alone(adata_path, monkeypatch):
    monkeypatch.setenv("ACTIONET_BACKED_IO_ENGINE", "native")
    path = adata_path("csc")
    with h5py.File(path, "r+") as handle:
        handle["X/indices"][11] = 300
    with open(path, "rb") as handle:
        before = hashlib.sha256(handle.read()).hexdigest()
    adata = ad.read_h5ad(path, backed="r+")
    with pytest.raises(RuntimeError, match="out-of-bounds row index"):
        an.normalize_anndata(adata)
    adata.file.close()
    with open(path, "rb") as handle:
        assert hashlib.sha256(handle.read()).hexdigest() == before
    assert os.listdir(os.path.dirname(path)) == [os.path.basename(path)]


@pytest.mark.parametrize("fmt", ["csr", "csc", "dense"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
@pytest.mark.parametrize("options", [{}, {"log_base": 2.0}, {"log_transform": False}, {"pseudocount": 0.5}],
                         ids=["log1p", "base2", "scale", "pseudocount"])
def test_every_path_rounds_once(tmp_path, monkeypatch, fmt, dtype, options):
    """X with both engines and a layer in memory get the same float32 bits: the double result, rounded once."""
    import actionet.preprocessing.normalize as normalize_module

    monkeypatch.setattr(normalize_module, "_ENTRIES_PER_PIECE", 700)
    rng = np.random.default_rng(3)
    counts = sp.random(150, 80, density=0.25, format="csr", random_state=3, data_rvs=lambda k: rng.integers(1, 90, k))
    X = counts.toarray().astype(dtype)
    stored = X if fmt == "dense" else sp.csr_matrix(X).asformat(fmt)
    results = {}
    for name, engine, layer in (("native", "native", None), ("python", "python", None), ("layer", "auto", "L")):
        monkeypatch.setenv("ACTIONET_BACKED_IO_ENGINE", engine)
        a = ad.AnnData(stored.copy())
        a.layers["L"] = stored.copy()
        path = tmp_path / f"{name}.h5ad"
        a.write_h5ad(path)
        backed = ad.read_h5ad(path, backed="r+")
        an.normalize_anndata(backed, layer=layer, backed_write_chunk_size=37, **options)
        backed.file.close()
        found = ad.read_h5ad(path)
        value = found.X if layer is None else found.layers[layer]
        results[name] = value.toarray() if sp.issparse(value) else value
        assert results[name].dtype == np.float32
    memory = ad.AnnData(stored.copy())
    an.normalize_anndata(memory, **options)  # float64
    memory = memory.X.toarray() if sp.issparse(memory.X) else memory.X
    np.testing.assert_array_equal(results["python"], memory.astype(np.float32))
    np.testing.assert_array_equal(results["layer"], results["python"])
    np.testing.assert_array_equal(results["native"], results["python"])

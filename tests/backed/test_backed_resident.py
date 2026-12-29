"""Resident mode of backed sparse operators (core-cleanup P8, slice D1).

A backed sparse operator that is given a byte budget at least as large as its
decoded matrix keeps every block it decodes, and later passes read nothing.
These tests are the permanent form of the slice's gate:

- results with the store are bitwise those without it: products, indicator
  products, row statistics, column takes, both specificity variants and the
  solves, for CSR and CSC files, with and without a lazy transform, for several
  block sizes and thread counts, and for a file that is not canonical;
- the second and later passes read nothing; a pass that asks for the pattern
  first and for the values later is correct; a pass that stops midway (a failed
  block, Ctrl-C) leaves an operator that is still correct;
- the budget decides: one byte short, nothing is kept;
- ``backed_resident`` of ``run_svd``, ``reduce_kernel`` and the corrections is
  validated, reaches the operator, and does not change a result.

The budget policy itself (``actionet.io._resident``) is tested in
``tests/test_resident_budget.py``, and the memory of the store in
``tests/backed/test_memory_regression.py``.
"""

from __future__ import annotations

import _thread
import logging
import threading
import time
import warnings

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import actionet as an
import actionet._core as _core
from actionet.decomposition import svd as svd_module
from actionet.io import _resident
from actionet.io.operator import open_backed_operator_for

from .test_backed_block_products import (
    all_results,
    as_format,
    assert_same,
    backed,
    count_matrix,
    inputs,
    lazy_transforms,
    make_noncanonical,
    real_matrix,
    write_sparse,
)

# Larger than any matrix: the blocks are kept.
KEEP = 2**64 - 1
SHAPE = (900, 500)
DENSITY = 0.08
# (chunk_size, io_target_chunk_bytes): one slice per block, a few slices, and the whole
# file in one block.
BLOCKINGS = ((1, 0), (7, 0), (64, 0), (10**6, 1 << 30))
THREADS = (1, 3, 0)


def everything(op, inp, threads, *, solves=True):
    """Every result an operator gives, by name."""
    out = all_results(op, inp)
    spec = _core.compute_feature_specificity_backed_operator(op, inp["spec_labels"], max(threads, 1))
    arch = _core.archetype_feature_specificity_backed_operator(op, inp["H"], max(threads, 1))
    for key in spec:
        out[f"specificity_labels_{key}"] = spec[key]
    for key in arch:
        out[f"specificity_archetypes_{key}"] = arch[key]
    if solves:
        for algorithm, name in ((0, "lanczos"), (1, "halko")):
            svd = _core.run_svd(op, k=6, seed=0, algorithm=algorithm, verbose=False)
            for key in ("u", "d", "v"):
                out[f"svd_{name}_{key}"] = svd[key]
    return out


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    root = tmp_path_factory.mktemp("resident")
    X = real_matrix(shape=SHAPE, density=DENSITY, seed=21)
    return {fmt: (write_sparse(root / f"{fmt}.h5ad", as_format(X, fmt)), as_format(X, fmt)) for fmt in ("csr", "csc")}


# ---------------------------------------------------------------------------
# The gate: resident results are the bits of streaming
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("tname", ["raw", "scaled", "lognorm"])
def test_resident_results_are_the_bits_of_streaming(files, fmt, tname):
    path, M = files[fmt]
    inp = inputs(M.shape)
    targs = lazy_transforms(M.shape[0])[tname]
    first = None
    for chunk, target in BLOCKINGS:
        for threads in THREADS:
            context = f"{fmt}, {tname}, chunk_size={chunk}, target_bytes={target}, n_threads={threads}"
            # Solves over blocks of one slice take seconds; the products cover that blocking.
            solves = chunk > 1
            kwargs = dict(chunk_size=chunk, io_target_chunk_bytes=target, n_threads=threads, **targs)
            with backed(path, **kwargs) as op:
                assert not op.resident_capable
                streaming = everything(op, inp, threads, solves=solves)
                assert op.resident_bytes == 0
            with backed(path, resident_budget_bytes=KEEP, **kwargs) as op:
                assert op.resident_capable and op.resident_bytes == 0
                filling = everything(op, inp, threads, solves=solves)
                profile = _core.backed_block_profile(op)
                # Every planned block is kept with its values, in buffers of exactly its size.
                assert profile["resident_blocks"] == profile["resident_value_blocks"] == profile["n_blocks"]
                assert op.resident_bytes == op.resident_decoded_bytes == profile["resident_bytes"]
                from_store = everything(op, inp, threads, solves=solves)
            assert not op.resident_capable and op.resident_bytes == 0  # closed
            assert_same(filling, streaming, context + ", filling")
            assert_same(from_store, streaming, context + ", from the store")
            # Nothing depends on the blocking or the thread count either.
            if first is None:
                first = {name: value for name, value in streaming.items() if not name.startswith("svd_")}
            for name, value in first.items():
                if name.startswith("specificity_") and fmt == "csc" and threads != THREADS[0]:
                    continue  # known: the CSC support pass rounds differently with several threads
                assert np.array_equal(streaming[name], value), f"{context}: {name} depends on the blocking"


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("tname", ["raw", "lognorm"])
def test_resident_noncanonical_file(tmp_path, fmt, tname):
    X = as_format(count_matrix(shape=(500, 320), density=0.08, seed=6), fmt)
    messy = make_noncanonical(X, "both", seed=8)
    messy.data = messy.data + np.random.default_rng(12).random(messy.nnz)
    assert not messy.has_canonical_format
    path = write_sparse(tmp_path / "messy.h5ad", messy, indices="int32")
    inp = inputs(X.shape)
    targs = lazy_transforms(X.shape[0])[tname]
    for chunk, target, threads in ((1, 0, 1), (37, 0, 3), (10**6, 1 << 30, 0)):
        context = f"{fmt}, {tname}, chunk_size={chunk}, n_threads={threads}"
        kwargs = dict(chunk_size=chunk, io_target_chunk_bytes=target, n_threads=threads, **targs)
        with backed(path, **kwargs) as op:
            streaming = everything(op, inp, threads, solves=chunk > 1)
        with backed(path, resident_budget_bytes=KEEP, **kwargs) as op:
            filling = everything(op, inp, threads, solves=chunk > 1)
            profile = _core.backed_block_profile(op)
            from_store = everything(op, inp, threads, solves=chunk > 1)
        assert profile["blocks_canonicalized"] > 0
        # The blocks are kept canonical, in the buffers of the stored entries: the bytes held
        # are the bytes announced, although duplicates were summed.
        assert profile["resident_bytes"] == profile["resident_decoded_bytes"]
        assert profile["resident_value_blocks"] == profile["n_blocks"]
        assert_same(filling, streaming, context + ", filling")
        assert_same(from_store, streaming, context + ", from the store")


@pytest.mark.parametrize("value_dtype, index_dtype", [("float32", "int64"), ("int16", "uint16"), ("uint8", "int32")])
def test_resident_with_other_stored_types(tmp_path, value_dtype, index_dtype):
    """Arrays that are converted while they are decoded are kept at their decoded widths."""
    X = count_matrix(shape=(400, 260), density=0.07, seed=31)
    path = write_sparse(tmp_path / "typed.h5ad", X, indices=index_dtype, data=value_dtype)
    inp = inputs(X.shape)
    for tname, targs in lazy_transforms(X.shape[0]).items():
        with backed(path, chunk_size=23, n_threads=2, **targs) as op:
            streaming = everything(op, inp, 2)
            n_blocks = _core.backed_block_profile(op)["n_blocks"]
        with backed(path, chunk_size=23, n_threads=2, resident_budget_bytes=KEEP, **targs) as op:
            # float32 values without a transform stay float32; everything else is float64.
            value_bytes = 4 if (value_dtype == "float32" and tname == "raw") else 8
            n_outer = X.shape[0]
            assert op.resident_decoded_bytes == (n_outer + n_blocks) * 4 + X.nnz * (4 + value_bytes)
            resident = everything(op, inp, 2)
            assert op.resident_bytes == op.resident_decoded_bytes
        assert_same(resident, streaming, f"{value_dtype}/{index_dtype}, {tname}")


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------


def _sections():
    return _core.hdf5_guard_counters()["guarded_sections"]


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_later_passes_read_nothing(files, fmt):
    path, M = files[fmt]
    inp = inputs(M.shape)
    with backed(path, chunk_size=7, n_threads=2, resident_budget_bytes=KEEP) as op:
        n_blocks = _core.backed_block_profile(op)["n_blocks"]
        assert n_blocks > 20
        before = _sections()
        first = _core.operator_product(op, inp["tr"][8], "transpose")
        profile = _core.backed_block_profile(op)
        # One guarded section per block, all of them in the first pass.
        assert _sections() - before == n_blocks
        assert profile["blocks_read"] == profile["value_reads"] == n_blocks and profile["blocks_from_store"] == 0
        assert profile["nnz_read"] == M.nnz and profile["bytes_read"] == 12 * M.nnz
        assert op.resident_bytes == op.resident_decoded_bytes == (M.shape[0 if fmt == "csr" else 1] + n_blocks) * 4 + 12 * M.nnz

        before = _sections()
        passes = 0
        for q in (1, 8, 40):
            _core.operator_product(op, inp["fwd"][q], "forward")
            _core.operator_product(op, inp["tr"][q], "transpose")
            passes += 2
        _core.design_product(op, labels=inp["labels"], n_levels=inp["levels"])
        _core.backed_row_stats(op)
        _core.backed_pattern_counts(op)
        _core.compute_feature_specificity_backed_operator(op, inp["spec_labels"], 2)
        passes += 4
        svd = _core.run_svd(op, k=6, seed=0, algorithm=0, verbose=False)
        again = _core.operator_product(op, inp["tr"][8], "transpose")
        profile = _core.backed_block_profile(op)
        assert _sections() == before, "a pass over the store entered HDF5"
        assert profile["blocks_read"] == n_blocks and profile["nnz_read"] == M.nnz
        assert profile["blocks_from_store"] >= (passes + 1) * n_blocks
        assert profile["blocks_from_store"] == profile["blocks_loaded"] - n_blocks
        assert np.array_equal(first, again)

    # The same calls without the store read the file every pass, and give the same solve.
    with backed(path, chunk_size=7, n_threads=2) as op:
        before = _sections()
        _core.operator_product(op, inp["tr"][8], "transpose")
        _core.operator_product(op, inp["fwd"][8], "forward")
        profile = _core.backed_block_profile(op)
        assert _sections() - before == 2 * n_blocks and profile["blocks_read"] == 2 * n_blocks
        assert profile["blocks_from_store"] == 0 and profile["resident_blocks"] == 0
        streamed = _core.run_svd(op, k=6, seed=0, algorithm=0, verbose=False)
    for key in ("u", "d", "v"):
        assert np.array_equal(svd[key], streamed[key])


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_pattern_pass_before_a_value_pass(files, fmt):
    path, M = files[fmt]
    inp = inputs(M.shape)
    column_counts = np.bincount(sp.coo_matrix(M).col, minlength=M.shape[1]).astype(np.float64)
    with backed(path, chunk_size=7, n_threads=2) as op:
        expected = all_results(op, inp)

    with backed(path, chunk_size=7, n_threads=2, resident_budget_bytes=KEEP) as op:
        n_blocks = _core.backed_block_profile(op)["n_blocks"]
        n_outer = M.shape[0 if fmt == "csr" else 1]
        # The pattern first: `data` is not read, and the kept blocks have no values.
        assert np.array_equal(_core.backed_pattern_counts(op), column_counts)
        profile = _core.backed_block_profile(op)
        assert profile["blocks_read"] == n_blocks and profile["value_reads"] == 0
        assert profile["bytes_read"] == 4 * M.nnz
        assert profile["resident_blocks"] == n_blocks and profile["resident_value_blocks"] == 0
        assert op.resident_bytes == (n_outer + n_blocks) * 4 + 4 * M.nnz < op.resident_decoded_bytes
        # A second pattern pass comes from the store.
        before = _sections()
        assert np.array_equal(_core.backed_pattern_counts(op), column_counts)
        assert _sections() == before

        # The first pass that needs values reads every block again, with its values, and
        # the results are those of streaming.
        got = all_results(op, inp)
        assert_same(got, expected, f"{fmt}: values after the pattern")
        profile = _core.backed_block_profile(op)
        assert profile["value_reads"] >= n_blocks
        assert profile["resident_value_blocks"] == n_blocks and op.resident_bytes == op.resident_decoded_bytes
        # From now on patterns and values both come from the store.
        before = _sections()
        assert np.array_equal(_core.backed_pattern_counts(op), column_counts)
        assert np.array_equal(_core.operator_product(op, inp["tr"][8], "transpose"), expected["transpose_8"])
        assert _sections() == before


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_specificity_support_pass_comes_from_the_store(tmp_path, fmt):
    """With a negative minimum the specificity makes a value pass and a pattern pass."""
    X = real_matrix(shape=(600, 300), density=0.1, seed=13)
    X.data = X.data - 3.0
    X = as_format(X, fmt)
    path = write_sparse(tmp_path / "negative.h5ad", X)
    inp = inputs(X.shape)
    for threads in (1, 3):
        with backed(path, chunk_size=64, n_threads=threads) as op:
            n_blocks = _core.backed_block_profile(op)["n_blocks"]
            streaming = _core.compute_feature_specificity_backed_operator(op, inp["spec_labels"], threads)
            assert _core.backed_block_profile(op)["blocks_read"] == 2 * n_blocks
        with backed(path, chunk_size=64, n_threads=threads, resident_budget_bytes=KEEP) as op:
            resident = _core.compute_feature_specificity_backed_operator(op, inp["spec_labels"], threads)
            profile = _core.backed_block_profile(op)
            # The support pass takes the pattern of the blocks that the value pass kept.
            assert profile["blocks_read"] == profile["value_reads"] == n_blocks
            assert profile["blocks_from_store"] == n_blocks
            again = _core.compute_feature_specificity_backed_operator(op, inp["spec_labels"], threads)
            assert _core.backed_block_profile(op)["blocks_read"] == n_blocks
        for key in streaming:
            assert np.array_equal(resident[key], streaming[key]), f"{fmt}, {threads} threads: {key}"
            assert np.array_equal(again[key], streaming[key]), f"{fmt}, {threads} threads: {key} from the store"


# ---------------------------------------------------------------------------
# Passes that stop midway
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_a_block_that_fails_is_not_kept(tmp_path, fmt):
    X = as_format(count_matrix(shape=(240, 160), density=0.12, seed=5), fmt)
    n_outer = X.shape[0 if fmt == "csr" else 1]
    n_minor = X.shape[1 if fmt == "csr" else 0]
    # The first slice with entries in the second half of the file.
    bad_slice = next(s for s in range(n_outer // 2, n_outer) if X.indptr[s + 1] > X.indptr[s])
    bad = X.copy()
    bad.indices = bad.indices.astype(np.int64)
    bad.indices[X.indptr[bad_slice]] = n_minor
    path = write_sparse(tmp_path / "bad.h5ad", bad, indices="int32")
    inp = inputs(X.shape)
    for chunk in (1, 16):
        with backed(path, chunk_size=chunk, n_threads=2, resident_budget_bytes=KEEP) as op:
            for attempt in range(3):
                with pytest.raises(RuntimeError, match="Sparse index exceeds minor-axis bounds"):
                    _core.operator_product(op, inp["tr"][8], "transpose")
                profile = _core.backed_block_profile(op)
                # The blocks before the failing one are kept, and are not read again.
                assert op.resident_capable and 0 < profile["resident_blocks"] < profile["n_blocks"]
                kept = profile["resident_blocks"]
                assert profile["blocks_read"] == kept and profile["blocks_from_store"] == attempt * kept
            if chunk == 1:
                assert kept == bad_slice
            # Another kind of pass fails in the same block.
            with pytest.raises(RuntimeError, match="Sparse index exceeds minor-axis bounds"):
                _core.backed_row_stats(op)
            assert _core.backed_block_profile(op)["resident_blocks"] == kept


def _write_rows(path, fmt, n_major, nnz_per_slice=3, n_minor=64):
    """``n_major`` rows (CSR) or columns (CSC) of ``nnz_per_slice`` entries each, written directly."""
    rng = np.random.default_rng(0)
    nnz = n_major * nnz_per_slice
    step = n_minor // nnz_per_slice
    indices = np.tile(np.arange(nnz_per_slice) * step, n_major) + np.repeat(rng.integers(0, step, n_major), nnz_per_slice)
    shape = (n_major, n_minor) if fmt == "csr" else (n_minor, n_major)
    with h5py.File(path, "w") as f:
        g = f.create_group("X")
        g.attrs["encoding-type"] = f"{fmt}_matrix"
        g.attrs["encoding-version"] = "0.1.0"
        g.attrs["shape"] = np.asarray(shape, dtype=np.int64)
        g.create_dataset("data", data=1.0 + rng.random(nnz))
        g.create_dataset("indices", data=indices.astype(np.int32))
        g.create_dataset("indptr", data=np.arange(0, nnz + 1, nnz_per_slice, dtype=np.int64))
    return str(path), shape


INTERRUPT_AFTER = 0.1
# A filling pass should take about this long, so that the interrupt arrives in its middle.
TARGET_PASS_SECONDS = 1.5
PROBE_ROWS = 20_000
MIN_ROWS, MAX_ROWS = 60_000, 600_000


@pytest.mark.usefixtures("sigint_handler")
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_an_interrupted_pass_leaves_a_valid_store(tmp_path, fmt):
    """Ctrl-C in the filling pass: the blocks read so far stay, and the next pass finishes the store."""
    def resident_op(file_path):
        # One slice per block, on one thread.
        return _core.create_backed_operator(file_path=file_path, group_path="/X", chunk_size=1, n_threads=1,
                                            resident_budget_bytes=KEEP)

    # Size the file by the time per block of a filling pass on a small one.
    probe, probe_shape = _write_rows(tmp_path / "probe.h5ad", fmt, PROBE_ROWS)
    x_probe = np.ones((probe_shape[1], 1))
    _core.operator_product(probe_op := resident_op(probe), x_probe, "forward")
    _core.close_backed_operator(probe_op)
    probe_op = resident_op(probe)
    start = time.perf_counter()
    _core.operator_product(probe_op, x_probe, "forward")
    per_block = (time.perf_counter() - start) / PROBE_ROWS
    _core.close_backed_operator(probe_op)
    n_major = int(np.clip(TARGET_PASS_SECONDS / per_block, MIN_ROWS, MAX_ROWS))

    path, shape = _write_rows(tmp_path / "rows.h5ad", fmt, n_major)
    x = np.random.default_rng(1).standard_normal((shape[1], 2))
    with backed(path, chunk_size=4096, n_threads=1) as op:
        expected = _core.operator_product(op, x, "forward")
        expected_stats = _core.backed_row_stats(op)

    op = resident_op(path)
    try:
        n_blocks = _core.backed_block_profile(op)["n_blocks"]
        assert n_blocks == n_major
        timer = threading.Timer(INTERRUPT_AFTER, _thread.interrupt_main)
        timer.start()
        try:
            with pytest.raises(KeyboardInterrupt):
                _core.operator_product(op, x, "forward")
        finally:
            timer.cancel()
        profile = _core.backed_block_profile(op)
        kept = profile["resident_blocks"]
        assert op.resident_capable
        assert 0 < kept < n_blocks, f"the interrupt did not arrive in the middle of the pass ({kept} of {n_blocks})"
        assert profile["blocks_read"] == kept and 0 < op.resident_bytes < op.resident_decoded_bytes

        # The next pass takes the kept blocks from the store and reads the others, once.
        assert np.array_equal(_core.operator_product(op, x, "forward"), expected)
        profile = _core.backed_block_profile(op)
        assert profile["blocks_read"] == n_blocks and profile["blocks_from_store"] == kept
        assert profile["resident_blocks"] == n_blocks and op.resident_bytes == op.resident_decoded_bytes
        before = _sections()
        stats = _core.backed_row_stats(op)
        assert _sections() == before
        for got, want in zip(stats, expected_stats):
            assert np.array_equal(got, want)
    finally:
        _core.close_backed_operator(op)


# ---------------------------------------------------------------------------
# The budget
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_budget_boundary(files, fmt):
    path, M = files[fmt]
    inp = inputs(M.shape)
    with backed(path, chunk_size=64, n_threads=2) as op:
        decoded = op.resident_decoded_bytes
        n_blocks = _core.backed_block_profile(op)["n_blocks"]
        expected = _core.operator_product(op, inp["tr"][8], "transpose")
    # float64 values and int32 indices: 12 bytes per stored value, and 4 per offset.
    assert decoded == 12 * M.nnz + 4 * (M.shape[0 if fmt == "csr" else 1] + n_blocks)

    for budget, capable in ((0, False), (1, False), (decoded - 1, False), (decoded, True), (decoded + 1, True),
                            (KEEP, True)):
        with backed(path, chunk_size=64, n_threads=2, resident_budget_bytes=budget) as op:
            assert op.resident_capable is capable, f"budget {budget}"
            assert op.resident_decoded_bytes == decoded and op.resident_bytes == 0
            for _ in range(2):
                assert np.array_equal(_core.operator_product(op, inp["tr"][8], "transpose"), expected)
            profile = _core.backed_block_profile(op)
            assert profile["resident_capable"] is capable and profile["resident_decoded_bytes"] == decoded
            if capable:
                assert op.resident_bytes == decoded and profile["blocks_read"] == n_blocks
            else:
                # Over budget the operator streams: nothing is kept, every pass reads.
                assert op.resident_bytes == 0 and profile["resident_blocks"] == 0
                assert profile["blocks_read"] == 2 * n_blocks and profile["blocks_from_store"] == 0
    # The default of the binding keeps nothing.
    with backed(path) as op:
        assert not op.resident_capable

    with pytest.raises(TypeError):
        _core.create_backed_operator(file_path=path, group_path="/X", resident_budget_bytes=-1)


def _adata(fmt="csr", seed=0, n_cells=240, n_genes=90, n_batches=6):
    rng = np.random.default_rng(seed)
    programs = rng.gamma(0.4, 2.0, size=(6, n_genes))
    usage = rng.dirichlet(np.full(6, 0.3), size=n_cells)
    batch = rng.integers(0, n_batches, n_cells)
    shift = np.exp(rng.normal(0.0, 0.5, size=(n_batches, n_genes)))
    X = rng.poisson((usage @ programs + 0.2) * shift[batch]).astype(np.float64)
    X[:, 0] += 1.0
    return ad.AnnData(
        X=as_format(sp.csr_matrix(X), fmt) if fmt != "dense" else X,
        obs=pd.DataFrame({"batch": pd.Categorical([f"b{i}" for i in batch])}, index=[f"c{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(n_genes)]),
    )


def _backed_adata(tmp_path, fmt="csr", *, normalize=True, name="x.h5ad", **write_kwargs):
    a = _adata(fmt)
    if normalize:
        an.normalize_anndata(a, target_sum=1e3)
    path = tmp_path / name
    a.write_h5ad(path, **write_kwargs)
    return ad.read_h5ad(path, backed="r+")


def test_open_backed_operator_for_resident_argument(tmp_path, monkeypatch):
    a = _backed_adata(tmp_path)
    x = np.ones((a.n_obs, 1))

    def opened(**kwargs):
        with open_backed_operator_for(a, layer=None, context="test", chunk_size=32, **kwargs) as op:
            _core.operator_product(op, x, "transpose")
            return op.resident_capable, op.resident_bytes, op.resident_decoded_bytes

    # The default keeps nothing: one-pass consumers do not pay for a store.
    capable, held, decoded = opened()
    assert not capable and held == 0 and decoded > 0
    assert opened(resident=False) == (False, 0, decoded)
    assert opened(resident=True) == (True, decoded, decoded)
    assert opened(resident="auto", resident_budget_bytes=decoded) == (True, decoded, decoded)
    assert opened(resident="auto", resident_budget_bytes=decoded - 1) == (False, 0, decoded)
    # True keeps whatever the budget says; False keeps nothing.
    assert opened(resident=True, resident_budget_bytes=1) == (True, decoded, decoded)
    assert opened(resident=False, resident_budget_bytes=KEEP) == (False, 0, decoded)

    # "auto" without a budget follows the memory of the machine.
    def fake_state(limit, available):
        return lambda *args, **kwargs: _resident.MemoryState(limit, limit, available, None)

    monkeypatch.setattr(_resident, "memory_state", fake_state(4 * decoded, 4 * decoded))
    assert opened(resident="auto") == (True, decoded, decoded)
    monkeypatch.setattr(_resident, "memory_state", fake_state(4 * decoded - 4, 4 * decoded))
    assert opened(resident="auto") == (False, 0, decoded)
    monkeypatch.setattr(_resident, "memory_state", fake_state(64 * decoded, 2 * decoded - 2))
    assert opened(resident="auto") == (False, 0, decoded)
    monkeypatch.setattr(_resident, "memory_state", fake_state(None, None))
    assert opened(resident="auto") == (False, 0, decoded)
    assert opened(resident=True) == (True, decoded, decoded)

    for bad in ("yes", 1, None, 0.5):
        with pytest.raises(ValueError, match="must be True, False or 'auto'"):
            opened(resident=bad)
    for bad in (-1, 1.5, "10"):
        with pytest.raises(ValueError, match="resident_budget_bytes"):
            opened(resident="auto", resident_budget_bytes=bad)
    a.file.close()


# ---------------------------------------------------------------------------
# backed_resident of the solves
# ---------------------------------------------------------------------------

K = 8
REDUCTION_SLOTS = {"obsm": ("action", "action_B"), "varm": ("action_U", "action_A")}
CORRECTION_SLOTS = {"obsm": ("action_corrected", "action_corrected_B"),
                    "varm": ("action_corrected_U", "action_corrected_A")}


def _stored(a, slots, key):
    out = {f"{slot}/{name}": np.asarray(getattr(a, slot)[name]) for slot, names in slots.items() for name in names}
    out["sigma"] = np.asarray(a.uns[f"{key}_reduction_params"]["sigma"], dtype=float)
    return out


def _solve_outputs(a, *, lazy=None, **options):
    """``run_svd`` (both solvers), ``reduce_kernel`` and a correction of ``a``, by name."""
    out = {}
    for algorithm in ("halko", "lanczos"):
        svd = an.run_svd(a, n_components=K, algorithm=algorithm, verbose=False, lazy_transform=lazy, **options)
        for key in ("u", "d", "v"):
            out[f"svd_{algorithm}_{key}"] = svd[key]
    an.reduce_kernel(a, n_components=K, verbose=False, lazy_transform=lazy, **options)
    out.update({f"reduce/{name}": value for name, value in _stored(a, REDUCTION_SLOTS, "action").items()})
    an.correct_batch_effect(a, batch_key="batch", lazy_transform=lazy, **options)
    out.update({f"batch/{name}": value for name, value in _stored(a, CORRECTION_SLOTS, "action_corrected").items()})
    an.correct_basal_expression(a, [f"g{i}" for i in range(10, 22)], lazy_transform=lazy, **options)
    out["basal/sigma"] = np.asarray(a.uns["action_basal_corrected_reduction_params"]["sigma"], dtype=float)
    out["basal/S_r"] = np.asarray(a.obsm["action_basal_corrected"])
    return out


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("lazy", [False, True])
def test_solves_do_not_depend_on_backed_resident(tmp_path, fmt, lazy):
    a = _backed_adata(tmp_path, fmt, normalize=not lazy)
    transform = an.create_lazy_transform(a, target_sum=1e3) if lazy else None
    reference = None
    for chunk, threads in ((8192, 0), (16, 1), (50, 3)):
        options = dict(backed_chunk_size=chunk, backed_n_threads=threads)
        streaming = _solve_outputs(a, lazy=transform, backed_resident=False, **options)
        for mode in (True, "auto"):
            resident = _solve_outputs(a, lazy=transform, backed_resident=mode, **options)
            assert_same(resident, streaming, f"{fmt}, lazy={lazy}, chunk={chunk}, threads={threads}, resident={mode}")
        # A budget of one byte streams, and gives the same bits again.
        tiny = _solve_outputs(a, lazy=transform, backed_resident="auto", backed_resident_budget_mb=1e-6, **options)
        assert_same(tiny, streaming, f"{fmt}, lazy={lazy}, chunk={chunk}, threads={threads}, tiny budget")
        if reference is None:
            reference = streaming
        assert_same(streaming, reference, f"{fmt}, lazy={lazy}: chunk={chunk}, threads={threads} against the first")
    a.file.close()


class _Recorder:
    """Wraps ``open_backed_operator_for`` of the solve module and records what each solve opened."""

    def __init__(self, monkeypatch):
        self.opened = []
        original = svd_module.open_backed_operator_for
        recorder = self

        import contextlib

        @contextlib.contextmanager
        def recording(*args, **kwargs):
            with original(*args, **kwargs) as op:
                entry = {
                    "resident": kwargs.get("resident"),
                    "budget": kwargs.get("resident_budget_bytes"),
                    "file_path": kwargs.get("file_path"),
                    "capable": getattr(op, "resident_capable", None),
                    "decoded": getattr(op, "resident_decoded_bytes", None),
                }
                recorder.opened.append(entry)
                yield op
                entry["held"] = getattr(op, "resident_bytes", None)

        monkeypatch.setattr(svd_module, "open_backed_operator_for", recording)

    def take(self):
        opened, self.opened = self.opened, []
        return opened


def _solves(a):
    """The entry points that open a solver operator, by name."""
    basal = [f"g{i}" for i in range(10, 22)]
    return {
        "run_svd": lambda **kw: an.run_svd(a, n_components=K, verbose=False, **kw),
        "reduce_kernel": lambda **kw: an.reduce_kernel(a, n_components=K, verbose=False, **kw),
        "correct_batch_effect": lambda **kw: an.correct_batch_effect(a, batch_key="batch", **kw),
        "correct_basal_expression": lambda **kw: an.correct_basal_expression(a, basal, **kw),
    }


def test_backed_resident_reaches_the_operator(tmp_path, monkeypatch):
    a = _backed_adata(tmp_path)
    recorder = _Recorder(monkeypatch)
    an.reduce_kernel(a, n_components=K, verbose=False)
    (first,) = recorder.take()
    decoded = first["decoded"]
    default_budget = _resident.default_resident_budget_bytes()
    assert default_budget > decoded, "this machine has no memory for a 20 kB matrix"

    for name, solve in _solves(a).items():
        # The default is "auto" with the budget of the machine: a small matrix is kept.
        solve()
        (entry,) = recorder.take()
        assert entry["resident"] == "auto" and entry["capable"] is True, name
        assert 0 < entry["budget"] <= 0.25 * _resident.memory_state().limit, name
        assert entry["held"] == decoded, name

        solve(backed_resident=False)
        (entry,) = recorder.take()
        assert (entry["resident"], entry["budget"], entry["capable"], entry["held"]) == (False, None, False, 0), name

        solve(backed_resident=True)
        (entry,) = recorder.take()
        assert (entry["resident"], entry["budget"], entry["capable"]) == ("auto", KEEP, True), name

        solve(backed_resident="auto", backed_resident_budget_mb=1.5)
        (entry,) = recorder.take()
        assert (entry["resident"], entry["budget"], entry["capable"]) == ("auto", 1572864, True), name

        # One byte: the matrix does not fit, and the solve streams.
        solve(backed_resident="auto", backed_resident_budget_mb=1e-6)
        (entry,) = recorder.take()
        assert (entry["resident"], entry["budget"], entry["capable"], entry["held"]) == ("auto", 1, False, 0), name

        # The budget in MiB is for "auto": True and False do not look at it.
        solve(backed_resident=True, backed_resident_budget_mb=1e-6)
        assert recorder.take()[0]["capable"] is True, name
        solve(backed_resident=False, backed_resident_budget_mb=1000.0)
        assert recorder.take()[0]["capable"] is False, name

    # reduce_kernel_from_svd passes the options on.
    svd = an.run_svd(a, n_components=K, verbose=False)
    recorder.take()
    with pytest.warns(UserWarning, match="precomputed_svd"):
        an.reduce_kernel_from_svd(a, svd, verbose=False, backed_resident=False)
    assert recorder.take()[0]["capable"] is False
    with pytest.warns(UserWarning, match="precomputed_svd"):
        an.reduce_kernel_from_svd(a, svd, verbose=False, backed_resident=True)
    assert recorder.take()[0]["capable"] is True

    # The option changes no result, so it is not part of the parameter records.
    for key in ("action", "action_corrected", "action_basal_corrected"):
        assert not any("resident" in name for name in a.uns[f"{key}_reduction_params"])
    a.file.close()


def test_default_budget_that_is_too_small_streams(tmp_path, monkeypatch):
    a = _backed_adata(tmp_path)
    recorder = _Recorder(monkeypatch)
    # A machine (or a job) with 4 kB of memory.
    monkeypatch.setattr(_resident, "memory_state", lambda *args, **kwargs: _resident.MemoryState(4096, 4096, 4096, 4096))
    for name, solve in _solves(a).items():
        if name.startswith("correct"):
            an.reduce_kernel(a, n_components=K, verbose=False, backed_resident=True)
            recorder.take()
        solve()
        (entry,) = recorder.take()
        assert (entry["resident"], entry["budget"], entry["capable"], entry["held"]) == ("auto", 1024, False, 0), name
        solve(backed_resident=True)
        assert recorder.take()[0]["capable"] is True, name
    # No memory information at all: nothing is kept by default.
    monkeypatch.setattr(_resident, "memory_state", lambda *args, **kwargs: _resident.MemoryState(None, None, None, None))
    an.run_svd(a, n_components=K, verbose=False)
    (entry,) = recorder.take()
    assert (entry["resident"], entry["budget"], entry["capable"]) == (False, None, False)
    a.file.close()


@pytest.mark.parametrize("bad", ["yes", "AUTOMATIC", 1, 0, None, 0.5])
def test_backed_resident_is_validated(tmp_path, bad):
    backed_a = _backed_adata(tmp_path)
    an.reduce_kernel(backed_a, n_components=K, verbose=False)
    memory = _adata()
    an.normalize_anndata(memory, target_sum=1e3)
    an.reduce_kernel(memory, n_components=K, verbose=False)
    # In-memory inputs are checked too, like `backed_n_threads`.
    for a in (backed_a, memory):
        for name, solve in _solves(a).items():
            with pytest.raises(ValueError, match="`backed_resident` must be True, False or 'auto'"):
                solve(backed_resident=bad)
    with pytest.raises(ValueError, match="`backed_resident` must be True, False or 'auto'"):
        an.run_svd(np.ones((6, 5)), n_components=2, backed_resident=bad)
    with pytest.raises(ValueError, match="`backed_resident` must be True, False or 'auto'"):
        an.reduce_kernel_from_svd(memory, {"u": 0, "d": np.ones(2), "v": 0}, backed_resident=bad)
    backed_a.file.close()


@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf")])
def test_backed_resident_budget_mb_is_validated(tmp_path, bad):
    backed_a = _backed_adata(tmp_path)
    an.reduce_kernel(backed_a, n_components=K, verbose=False)
    memory = _adata()
    an.normalize_anndata(memory, target_sum=1e3)
    an.reduce_kernel(memory, n_components=K, verbose=False)
    for a in (backed_a, memory):
        for name, solve in _solves(a).items():
            for mode in ("auto", True, False):
                with pytest.raises(ValueError, match="`backed_resident_budget_mb` must be > 0 when provided"):
                    solve(backed_resident=mode, backed_resident_budget_mb=bad)
    backed_a.file.close()


def test_in_memory_inputs_ignore_backed_resident():
    results = []
    for options in ({}, {"backed_resident": False}, {"backed_resident": True},
                    {"backed_resident": "auto", "backed_resident_budget_mb": 0.001}):
        a = _adata()
        an.normalize_anndata(a, target_sum=1e3)
        svd = an.run_svd(a, n_components=K, verbose=False, **options)
        an.reduce_kernel(a, n_components=K, verbose=False, **options)
        an.correct_batch_effect(a, batch_key="batch", **options)
        an.correct_basal_expression(a, [f"g{i}" for i in range(10, 22)], **options)
        results.append({"u": svd["u"], "d": svd["d"], "v": svd["v"],
                        **_stored(a, REDUCTION_SLOTS, "action"),
                        **{f"c/{k}": v for k, v in _stored(a, CORRECTION_SLOTS, "action_corrected").items()},
                        "basal": np.asarray(a.obsm["action_basal_corrected"])})
    for other in results[1:]:
        assert_same(other, results[0], "in-memory input")


def test_dense_backed_files_accept_and_ignore_the_option(tmp_path, monkeypatch, caplog):
    a = _backed_adata(tmp_path, "dense")
    recorder = _Recorder(monkeypatch)
    outputs = {}
    for mode in (False, "auto", True):
        outputs[mode] = _solve_outputs(a, backed_resident=mode)
        opened = recorder.take()
        assert len(opened) == 5
        # A dense operator has no resident store: it reads the file on every pass.
        assert all(entry["capable"] is None and entry["decoded"] is None for entry in opened)
    assert_same(outputs[True], outputs[False], "dense, True")
    assert_same(outputs["auto"], outputs[False], "dense, auto")

    with open_backed_operator_for(a, layer=None, context="test", chunk_size=32, resident=True) as op:
        assert isinstance(op, _core.BackedDenseMatrixOperator) and not hasattr(op, "resident_capable")
        before = _sections()
        x = np.ones((a.n_vars, 1))
        first = _core.operator_product(op, x, "forward")
        second = _core.operator_product(op, x, "forward")
        assert np.array_equal(first, second) and _sections() - before >= 2
    op = _core.create_backed_operator(file_path=str(a.filename), group_path="/X", resident_budget_bytes=KEEP)
    _core.close_backed_operator(op)

    with caplog.at_level(logging.INFO, logger="actionet"):
        an.run_svd(a, n_components=K, verbose=True, backed_resident=True)
    messages = [r.getMessage() for r in caplog.records if r.getMessage().startswith("run_svd:")]
    assert messages == ["run_svd: dense backed matrix, read from the file on every pass "
                        "(`backed_resident` applies to sparse matrices only)"]
    a.file.close()


def test_verbose_says_once_whether_the_matrix_is_kept(tmp_path, caplog):
    a = _backed_adata(tmp_path)

    def messages(call, **kwargs):
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="actionet"):
            call(**kwargs)
        # The messages of the solve itself ("run_svd: ...", "reduce_kernel: ...").
        return [r.getMessage() for r in caplog.records if r.getMessage().startswith(("run_svd:", "reduce_kernel:"))]

    def run_svd(**kwargs):
        an.run_svd(a, n_components=K, **kwargs)

    def reduce_kernel(**kwargs):
        an.reduce_kernel(a, n_components=K, **kwargs)

    for name, call in (("run_svd", run_svd), ("reduce_kernel", reduce_kernel)):
        (kept,) = messages(call, verbose=True, backed_resident=True)
        assert kept.startswith(f"{name}: keeping the backed matrix in memory after the first pass (") and "KiB" in kept
        (auto,) = messages(call, verbose=True)
        assert auto == kept
        (off,) = messages(call, verbose=True, backed_resident=False)
        assert off == f"{name}: reading the backed matrix from the file on every pass (backed_resident=False)"
        (over,) = messages(call, verbose=True, backed_resident_budget_mb=1e-6)
        assert over.startswith(f"{name}: reading the backed matrix from the file on every pass: in memory it takes ")
        assert over.endswith("above the resident budget of 1 bytes (see `backed_resident`)")
        assert messages(call, verbose=False) == []
    a.file.close()


def test_default_path_has_no_new_warnings(tmp_path):
    a = _backed_adata(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        an.run_svd(a, n_components=K, verbose=False)
        an.reduce_kernel(a, n_components=K, verbose=False)
        an.correct_batch_effect(a, batch_key="batch")
    a.file.close()


@pytest.mark.parametrize("allow_compressed", [False, True])
def test_resident_applies_to_the_decompressed_copy(tmp_path, monkeypatch, allow_compressed):
    plain = _backed_adata(tmp_path, name="plain.h5ad")
    expected = an.run_svd(plain, n_components=K, algorithm="lanczos", verbose=False, backed_resident=False)
    plain.file.close()

    a = _backed_adata(tmp_path, name="compressed.h5ad", compression="gzip")
    recorder = _Recorder(monkeypatch)
    for mode, capable in ((True, True), ("auto", True), (False, False)):
        got = an.run_svd(a, n_components=K, algorithm="lanczos", verbose=False, backed_resident=mode,
                         allow_compressed=allow_compressed)
        (entry,) = recorder.take()
        # Without `allow_compressed` the solve runs on a temporary uncompressed copy.
        assert (entry["file_path"] != str(a.filename)) is (not allow_compressed)
        assert entry["capable"] is capable and entry["held"] == (entry["decoded"] if capable else 0)
        for key in ("u", "d", "v"):
            assert np.array_equal(got[key], expected[key]), f"resident={mode}: {key}"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["compressed.h5ad", "plain.h5ad"]
    a.file.close()

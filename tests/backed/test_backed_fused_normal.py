"""The fused normal product of backed sparse operators and side products (core-cleanup P8, slice D2).

A backed sparse operator on a CSR file can compute a normal product, ``Y = S P``
and ``Z = S' Y``, in one pass over the file instead of two (``fuse_normal``). It
then reports ``normal_matmat_is_fused``, and Halko runs its fused variant on it:
one pass per power iteration. Independently of that option, a kernel reduction
and a correction on a backed sparse file no longer make a pass of their own for
their setup products ``S R``: the columns ``R`` ride on the first forward
product of the solve.

These tests are the permanent form of the slice's checks:

- the fused product has the bits of ``matmat`` followed by ``rmatmat``, for
  every blocking, thread count, width and transform, with and without a
  resident store, for float32 values and for a file that is not canonical;
- ``normal_matmat_is_fused`` follows the storage format and the option, never
  the resident store or its budget;
- the columns of a product do not depend on the other columns of the block, so
  side columns have the bits of a product of their own;
- with the fused pass off, backed solves, kernel reductions and corrections
  have the bits of the in-memory ones, which make their setup products
  separately;
- a correction whose stored history does not match still raises its error, now
  from inside the solve, and leaves the operator usable; Ctrl-C during the
  first pass of a solve stops it;
- the number of passes over the file;
- fused Halko equals unfused Halko up to rounding when there are at least as
  many cells as genes, and has the same accuracy against the exact singular
  values when there are fewer; its results do not depend on the thread count,
  the blocking or the resident store.
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import actionet as an
import actionet._core as _core
from actionet.decomposition import svd as svd_module
from actionet.io.matrix_source import MatrixSource
from actionet.io.operator import open_backed_operator_for

from .test_backed_block_products import (
    as_format,
    backed,
    count_matrix,
    lazy_transforms,
    make_noncanonical,
    real_matrix,
    write_sparse,
)
from .test_backed_interrupt import (
    MAX_LATENCY,
    MAX_ROWS,
    MIN_ROWS,
    PROBE_ROWS,
    TARGET_PASS_SECONDS,
    _interrupted,
    _pass_seconds,
    _write_sparse,
)

# Larger than any matrix: the blocks are kept.
KEEP = 2**64 - 1
LANCZOS, HALKO = 0, 1
WIDTHS = (1, 8, 40)
# (chunk_size, io_target_chunk_bytes): one slice per block, a few slices, the whole file.
BLOCKINGS = ((1, 0), (7, 0), (10**6, 1 << 30))
# One thread, several, and all the runtime offers.
THREADS = (1, 3, 0)
PRODUCT_SHAPE = (600, 350)
# Cells x genes of the solves: at least as many cells as genes.
SOLVE_SHAPE = (600, 400)
N_BATCHES = 3


def program_matrix(n_cells, n_genes, seed=0):
    """Log-normalized counts with a few cell programs (CSR, float64): a decaying spectrum."""
    rng = np.random.default_rng(seed)
    n_programs = 8
    loadings = rng.standard_normal((n_cells, n_programs)) * (1.3 * 0.8 ** np.arange(n_programs))
    programs = np.zeros((n_programs, n_genes))
    for q in range(n_programs):
        genes = rng.choice(n_genes, n_genes // 6, replace=False)
        programs[q, genes] = rng.standard_normal(genes.size)
    rate = np.exp(rng.normal(-1.2, 0.8, n_genes)[None, :] + loadings @ programs + rng.normal(0.0, 0.3, (n_cells, 1)))
    counts = sp.csr_matrix(rng.poisson(rate).astype(np.float64))
    scale = 1e4 / np.maximum(np.asarray(counts.sum(axis=1)).ravel(), 1.0)
    counts.data = np.log1p(counts.data * np.repeat(scale, np.diff(counts.indptr)))
    counts.sort_indices()
    return counts


def batch_labels(n_cells):
    return (np.arange(n_cells) * 7 % N_BATCHES).astype(np.int64)


def passes(op):
    """Passes over the file since the last call: blocks read over blocks. Resets the profile."""
    profile = _core.backed_block_profile(op, True)
    assert profile["n_blocks"] > 1 and not profile["resident_capable"], "count passes on a streamed operator"
    return profile["blocks_read"] / profile["n_blocks"]


def same(got, expected, context):
    assert got.keys() == expected.keys(), context
    for name in expected:
        assert np.array_equal(got[name], expected[name]), f"{context}: {name} differs"


def solve_all(S, algorithm, k=10):
    """An SVD, the kernel reduction, a batch correction and a basal correction on top, by name."""
    n_cells, n_genes = S.shape
    out = {}
    svd = _core.run_svd(S, k=k, seed=0, algorithm=algorithm, verbose=False)
    out.update({f"svd_{key}": svd[key] for key in svd})
    kernel = _core.reduce_kernel(S, k, algorithm, 0, 0, False)
    out.update({f"kernel_{key}": kernel[key] for key in kernel})
    Z = _core.design_product(S, batch_labels(n_cells)[:, None], [N_BATCHES])
    out["design"] = Z
    batch = _core.orthogonalize(S, kernel["S_r"], kernel["U"], kernel["A"], kernel["B"], kernel["sigma"], Z,
                                algorithm, 0, 0)
    out.update({f"batch_{key}": batch[key] for key in batch})
    basal = np.zeros((n_genes, 1))
    basal[3:12] = 1.0
    both = _core.orthogonalize(S, batch["S_r"], batch["U"], batch["A"], batch["B"], batch["sigma"], basal,
                               algorithm, 0, 0)
    out.update({f"basal_{key}": both[key] for key in both})
    return out


@pytest.fixture(scope="module")
def product_files(tmp_path_factory):
    root = tmp_path_factory.mktemp("fused_products")
    X = real_matrix(shape=PRODUCT_SHAPE, density=0.08, seed=31)
    return {fmt: (write_sparse(root / f"{fmt}.h5ad", as_format(X, fmt)), as_format(X, fmt)) for fmt in ("csr", "csc")}


@pytest.fixture(scope="module")
def solve_files(tmp_path_factory):
    root = tmp_path_factory.mktemp("fused_solves")
    X = program_matrix(*SOLVE_SHAPE, seed=5)
    return {fmt: (write_sparse(root / f"{fmt}.h5ad", as_format(X, fmt)), as_format(X, fmt)) for fmt in ("csr", "csc")}


# ---------------------------------------------------------------------------
# The fused product has the bits of the two products
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("tname", ["raw", "scaled", "lognorm"])
def test_normal_product_has_the_bits_of_matmat_then_rmatmat(product_files, fmt, tname):
    path, M = product_files[fmt]
    n_obs, n_var = M.shape
    targs = lazy_transforms(n_obs)[tname]
    rng = np.random.default_rng(3)
    blocks = {q: np.asfortranarray(rng.standard_normal((n_var, q))) for q in WIDTHS}
    first = {}
    for chunk, target in BLOCKINGS:
        for threads in THREADS:
            for budget in (0, KEEP):
                for fuse in (True, False):
                    context = (f"{fmt}, {tname}, chunk_size={chunk}, n_threads={threads}, "
                               f"resident={budget > 0}, fuse_normal={fuse}")
                    with backed(path, chunk_size=chunk, io_target_chunk_bytes=target, n_threads=threads,
                                resident_budget_bytes=budget, fuse_normal=fuse, **targs) as op:
                        fused = fuse and fmt == "csr"
                        assert op.normal_matmat_is_fused == fused, context
                        # The blockings are what they are meant to be: one slice per block, a few
                        # (the planner aims below chunk_size slices), and the whole file.
                        n_blocks = _core.backed_block_profile(op)["n_blocks"]
                        n_slices = n_obs if fmt == "csr" else n_var
                        if chunk == 1:
                            assert n_blocks == n_slices, context
                        elif chunk == 10**6:
                            assert n_blocks == 1, context
                        else:
                            assert 1 < n_blocks < n_slices, context
                        for q in WIDTHS:
                            _core.backed_block_profile(op, True)
                            Y, Z = _core.operator_product(op, blocks[q], "normal")
                            profile = _core.backed_block_profile(op, True)
                            Y_two = _core.operator_product(op, blocks[q], "forward")
                            Z_two = _core.operator_product(op, Y_two, "transpose")
                            assert np.array_equal(Y, Y_two), f"{context}, {q} columns: Y differs from matmat"
                            assert np.array_equal(Z, Z_two), f"{context}, {q} columns: Z differs from rmatmat"
                            # Nothing depends on the blocking, the threads, the store or the option.
                            if q not in first:
                                first[q] = (Y, Z)
                            assert np.array_equal(Y, first[q][0]) and np.array_equal(Z, first[q][1]), context
                            # A streamed fused product reads every block once, the default twice.
                            if budget == 0 and profile["n_blocks"] > 1:
                                assert profile["blocks_read"] == (1 if fused else 2) * profile["n_blocks"], context
    # The bits of the in-memory kernels on the matrix the transform stands for.
    if tname == "raw":
        for q in WIDTHS:
            Y = _core.operator_product(M, blocks[q], "forward")
            assert np.array_equal(first[q][0], Y)
            assert np.array_equal(first[q][1], _core.operator_product(M, Y, "transpose"))


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("tname", ["raw", "lognorm"])
def test_normal_product_of_a_noncanonical_float32_file(tmp_path, fmt, tname):
    X = as_format(count_matrix(shape=(400, 260), density=0.08, seed=6), fmt)
    messy = make_noncanonical(X, "both", seed=8)
    messy.data = messy.data + np.random.default_rng(12).random(messy.nnz)
    assert not messy.has_canonical_format
    path = write_sparse(tmp_path / "messy.h5ad", messy, indices="int32", data="float32")
    targs = lazy_transforms(X.shape[0])[tname]
    first = {}
    for chunk, target in BLOCKINGS:
        for threads in (1, 0):
            for budget in (0, KEEP):
                for fuse in (True, False):
                    context = f"{fmt}, {tname}, chunk_size={chunk}, n_threads={threads}, resident={budget > 0}, {fuse}"
                    with backed(path, chunk_size=chunk, io_target_chunk_bytes=target, n_threads=threads,
                                resident_budget_bytes=budget, fuse_normal=fuse, **targs) as op:
                        for q in (1, 8):
                            P = np.asfortranarray(np.random.default_rng(q).standard_normal((X.shape[1], q)))
                            Y, Z = _core.operator_product(op, P, "normal")
                            Y_two = _core.operator_product(op, P, "forward")
                            assert np.array_equal(Y, Y_two), context
                            assert np.array_equal(Z, _core.operator_product(op, Y_two, "transpose")), context
                            if q not in first:
                                first[q] = (Y, Z)
                            assert np.array_equal(Y, first[q][0]) and np.array_equal(Z, first[q][1]), context
                        assert _core.backed_block_profile(op)["blocks_canonicalized"] > 0


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("fuse", [True, False])
def test_normal_product_edges(product_files, fmt, fuse):
    path, M = product_files[fmt]
    n_obs, n_var = M.shape
    with backed(path, chunk_size=7, fuse_normal=fuse) as op:
        Y, Z = _core.operator_product(op, np.zeros((n_var, 0), order="F"), "normal")
        assert Y.shape == (n_obs, 0) and Z.shape == (n_var, 0)
        # A product after the empty one is still right.
        P = np.asfortranarray(np.random.default_rng(0).standard_normal((n_var, 2)))
        Y, Z = _core.operator_product(op, P, "normal")
        assert np.array_equal(Y, _core.operator_product(M, P, "forward"))
        assert np.array_equal(Z, _core.operator_product(M, Y, "transpose"))
    with pytest.raises(ValueError, match="operator is closed"):
        _core.operator_product(op, P, "normal")
    # The answer about the format outlives the file handle.
    assert op.normal_matmat_is_fused == (fuse and fmt == "csr")


# ---------------------------------------------------------------------------
# normal_matmat_is_fused: the format and the option decide
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_fused_flag_follows_format_and_option_not_the_store(product_files, fmt):
    path, M = product_files[fmt]
    P = np.asfortranarray(np.random.default_rng(1).standard_normal((M.shape[1], 3)))
    assert isinstance(_core.BACKED_FUSE_NORMAL_DEFAULT, bool)
    for fuse in (None, True, False):
        option = {} if fuse is None else {"fuse_normal": fuse}
        expected = fmt == "csr" and (_core.BACKED_FUSE_NORMAL_DEFAULT if fuse is None else fuse)
        flags = set()
        # No store, a budget one byte short of the matrix, the exact budget, and any size.
        with backed(path, chunk_size=7, **option) as op:
            decoded = op.resident_decoded_bytes
        for budget in (0, decoded - 1, decoded, KEEP):
            with backed(path, chunk_size=7, resident_budget_bytes=budget, **option) as op:
                assert op.resident_capable == (budget >= decoded)
                flags.add(op.normal_matmat_is_fused)
                _core.operator_product(op, P, "normal")  # fills the store, if there is one
                flags.add(op.normal_matmat_is_fused)
        assert flags == {expected}, f"{fmt}, fuse_normal={fuse}: {flags}"


def test_dense_operator_is_not_fused(tmp_path):
    """A dense file ignores the option (its fused pass is a later slice): two passes, the same products."""
    import h5py

    path = str(tmp_path / "dense.h5ad")
    with h5py.File(path, "w") as f:
        d = f.create_dataset("X", data=np.random.default_rng(0).random((60, 40)))
        d.attrs["encoding-type"] = "array"
        d.attrs["encoding-version"] = "0.2.0"
    P = np.asfortranarray(np.random.default_rng(1).standard_normal((40, 3)))
    for fuse in (True, False):
        with backed(path, chunk_size=16, fuse_normal=fuse) as op:
            assert not op.normal_matmat_is_fused
            Y, Z = _core.operator_product(op, P, "normal")
            np.testing.assert_allclose(Y, _core.operator_product(op, P, "forward"), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(Z, _core.operator_product(op, Y, "transpose"), rtol=1e-12, atol=1e-12)


@pytest.fixture(scope="module")
def anndata_files(tmp_path_factory):
    """Backed AnnData files (CSR and CSC) of the solve matrix, with a batch column, and the in-memory object."""
    root = tmp_path_factory.mktemp("fused_anndata")
    X = program_matrix(*SOLVE_SHAPE, seed=5)
    n_cells, n_genes = X.shape
    obs = pd.DataFrame({"batch": pd.Categorical([f"B{b}" for b in batch_labels(n_cells)])},
                       index=[f"c{i}" for i in range(n_cells)])
    var = pd.DataFrame(index=[f"g{i}" for i in range(n_genes)])
    paths = {}
    for fmt in ("csr", "csc"):
        paths[fmt] = str(root / f"{fmt}.h5ad")
        ad.AnnData(X=as_format(X, fmt), obs=obs.copy(), var=var.copy()).write_h5ad(paths[fmt])
    return paths, ad.AnnData(X=X.copy(), obs=obs.copy(), var=var.copy())


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_option_reaches_the_operator_through_the_python_openers(anndata_files, fmt):
    paths, _ = anndata_files
    adata = ad.read_h5ad(paths[fmt], backed="r")
    try:
        for fuse in (None, True, False):
            expected = fmt == "csr" and (_core.BACKED_FUSE_NORMAL_DEFAULT if fuse is None else fuse)
            with open_backed_operator_for(adata, layer=None, context="test", chunk_size=64,
                                          fuse_normal=fuse) as op:
                assert op.normal_matmat_is_fused == expected
            # The solver path, also with the matrix kept in memory.
            for resident in (False, True):
                with svd_module._open_solver_operator(
                        adata, MatrixSource(adata, layer=None), context="test", lazy_transform=None, chunk_size=64,
                        write_chunk_size=16384, allow_compressed=True, resident=resident, fuse_normal=fuse) as op:
                    assert op.normal_matmat_is_fused == expected
                    assert op.resident_capable == resident
    finally:
        adata.file.close()


# ---------------------------------------------------------------------------
# Side columns have the bits of a product of their own
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_columns_of_a_product_do_not_depend_on_the_block(product_files, fmt):
    """``S [X, R]`` is ``S X`` next to ``S R``, bit for bit, for the widths the solves use.

    Lanczos multiplies blocks of 8, Halko a sketch of 40; the kernel adds 2 side
    columns and a correction its directions and one more.
    """
    path, M = product_files[fmt]
    n_var = M.shape[1]
    rng = np.random.default_rng(9)
    for chunk, target in BLOCKINGS:
        for threads in THREADS:
            for fuse in (True, False):
                with backed(path, chunk_size=chunk, io_target_chunk_bytes=target, n_threads=threads,
                            fuse_normal=fuse) as op:
                    for k in (1, 8, 40):
                        X = np.asfortranarray(rng.standard_normal((n_var, k)))
                        Y = _core.operator_product(op, X, "forward")
                        Yn, Zn = _core.operator_product(op, X, "normal")
                        for s in (2, 4, 27):
                            context = f"{fmt}, chunk_size={chunk}, n_threads={threads}, fuse={fuse}, {k} + {s} columns"
                            R = np.asfortranarray(rng.standard_normal((n_var, s)))
                            side = _core.operator_product(op, R, "forward")
                            wide = _core.operator_product(op, np.asfortranarray(np.hstack([X, R])), "forward")
                            assert np.array_equal(wide[:, :k], Y) and np.array_equal(wide[:, k:], side), context
                            wide_y, wide_z = _core.operator_product(op, np.asfortranarray(np.hstack([X, R])), "normal")
                            assert np.array_equal(wide_y[:, :k], Yn) and np.array_equal(wide_y[:, k:], side), context
                            assert np.array_equal(wide_z[:, :k], Zn), context


# ---------------------------------------------------------------------------
# With the fused pass off: the bits of the in-memory solves
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("algorithm", [LANCZOS, HALKO], ids=["lanczos", "halko"])
def test_unfused_backed_solves_have_the_bits_of_in_memory_solves(solve_files, fmt, algorithm):
    """The in-memory path multiplies its setup columns separately; the backed one lets them ride."""
    path, M = solve_files[fmt]
    expected = solve_all(M, algorithm)
    assert expected["batch_A"].shape[1] > expected["kernel_A"].shape[1] == 2
    for chunk, target in ((7, 0), (64, 0), (10**6, 1 << 30)):
        for threads in THREADS:
            for budget in (0, KEEP):
                context = f"{fmt}, chunk_size={chunk}, n_threads={threads}, resident={budget > 0}"
                with backed(path, chunk_size=chunk, io_target_chunk_bytes=target, n_threads=threads,
                            resident_budget_bytes=budget, fuse_normal=False) as op:
                    assert not op.normal_matmat_is_fused
                    same(solve_all(op, algorithm), expected, context)


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("algorithm", ["lanczos", "halko"])
def test_unfused_public_functions_have_the_bits_of_in_memory_input(anndata_files, monkeypatch, tmp_path, fmt,
                                                                   algorithm):
    import shutil

    paths, memory = anndata_files
    original = svd_module.open_backed_operator_for

    def unfused(*args, **kwargs):
        kwargs["fuse_normal"] = False
        return original(*args, **kwargs)

    monkeypatch.setattr(svd_module, "open_backed_operator_for", unfused)

    def run(adata):
        an.reduce_kernel(adata, n_components=10, svd_algorithm=algorithm, seed=0, verbose=False)
        an.correct_batch_effect(adata, batch_key="batch", reduction_key="action", svd_algorithm=algorithm)
        an.correct_basal_expression(adata, list(adata.var_names[3:12]), reduction_key="action_corrected",
                                    svd_algorithm=algorithm)
        out = {}
        for key in ("action", "action_corrected", "action_basal_corrected"):
            out[f"{key}_S_r"] = np.asarray(adata.obsm[key])
            out[f"{key}_B"] = np.asarray(adata.obsm[f"{key}_B"])
            out[f"{key}_U"] = np.asarray(adata.varm[f"{key}_U"])
            out[f"{key}_A"] = np.asarray(adata.varm[f"{key}_A"])
            out[f"{key}_sigma"] = np.asarray(adata.uns[f"{key}_reduction_params"]["sigma"])
        return out

    expected = run(memory.copy())
    work = str(tmp_path / "work.h5ad")
    shutil.copyfile(paths[fmt], work)
    adata = ad.read_h5ad(work, backed="r+")
    try:
        got = run(adata)
    finally:
        adata.file.close()
    same(got, expected, f"{fmt}, {algorithm}")


# ---------------------------------------------------------------------------
# The history check from inside the solve
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("algorithm", [LANCZOS, HALKO], ids=["lanczos", "halko"])
@pytest.mark.parametrize("fuse", [False, True], ids=["unfused", "fused"])
def test_mismatched_history_raises_from_inside_the_solve(solve_files, capfd, fmt, algorithm, fuse):
    path, M = solve_files[fmt]
    n_cells = M.shape[0]
    kernel = _core.reduce_kernel(M, 10, algorithm, 0, 0, False)
    Z = _core.design_product(M, batch_labels(n_cells)[:, None], [N_BATCHES])
    state = (kernel["S_r"], kernel["U"], kernel["A"], kernel["B"], kernel["sigma"])
    wrong = (kernel["S_r"], kernel["U"], kernel["A"], np.asarray(kernel["B"]) * 1.5, kernel["sigma"])

    # What in-memory input raises, from the separate product before the solve.
    with pytest.raises(ValueError, match="does not match this matrix") as in_memory:
        _core.orthogonalize(M, *wrong, Z, algorithm, 0, 0)

    with backed(path, chunk_size=64, n_threads=0, fuse_normal=fuse) as op:
        fused = op.normal_matmat_is_fused
        capfd.readouterr()
        passes(op)
        with pytest.raises(ValueError) as raised:
            _core.orthogonalize(op, *wrong, Z, algorithm, 0, 0)
        assert str(raised.value) == str(in_memory.value)
        # Found in the first forward product of the solve: the first pass, or the second when
        # the solver starts with the transposed product.
        made = passes(op)
        assert made == 1 if (fused or algorithm == HALKO) else made in (1, 2), made
        # The progress line of the solve is ended before the error leaves.
        printed = capfd.readouterr().out
        assert "Solving for the corrected reduction ... \n" in printed and printed.endswith("\n")

        # The operator is as good as new: the right state gives the result of a fresh operator.
        corrected = _core.orthogonalize(op, *state, Z, algorithm, 0, 0)
        with backed(path, chunk_size=64, n_threads=0, fuse_normal=fuse) as fresh:
            expected = _core.orthogonalize(fresh, *state, Z, algorithm, 0, 0)
        same(corrected, expected, f"{fmt}, {algorithm}, fuse={fuse}")
        if not fused:
            same(corrected, _core.orthogonalize(M, *state, Z, algorithm, 0, 0), f"{fmt}, {algorithm}: in memory")


@pytest.fixture(scope="module")
def slow_csr(tmp_path_factory):
    """A CSR file whose pass with one row per block takes about TARGET_PASS_SECONDS (test_backed_interrupt)."""
    root = tmp_path_factory.mktemp("fused_interrupt")
    probe, probe_shape = _write_sparse(root / "probe.h5ad", "csr", PROBE_ROWS)
    _pass_seconds(probe, probe_shape)
    per_block = _pass_seconds(probe, probe_shape) / PROBE_ROWS
    n = int(np.clip(TARGET_PASS_SECONDS / per_block, MIN_ROWS, MAX_ROWS))
    return _write_sparse(root / "slow.h5ad", "csr", n)


@pytest.mark.usefixtures("sigint_handler")
@pytest.mark.parametrize("fuse", [False, True], ids=["unfused", "fused"])
def test_interrupt_in_the_first_pass_of_a_correction(slow_csr, fuse):
    """The first pass over the file is the first product of the solve, with the side columns."""
    path, (n_cells, n_genes) = slow_csr
    with backed(path, chunk_size=1_000_000, resident_budget_bytes=KEEP) as fast:
        kernel = _core.reduce_kernel(fast, 2, HALKO, 0, 0, False)
        ones = _core.operator_product(fast, np.ones((n_genes, 1)), "forward")
    state = (kernel["S_r"], kernel["U"], kernel["A"], kernel["B"], kernel["sigma"])
    Z = np.asfortranarray(np.random.default_rng(2).standard_normal((n_genes, 1)))

    with backed(path, chunk_size=1, n_threads=1, fuse_normal=fuse) as op:
        assert op.normal_matmat_is_fused == fuse
        latency = _interrupted(lambda o: _core.orthogonalize(o, *state, Z, HALKO, 0, 0), op)
        assert latency < MAX_LATENCY, f"interrupted after {latency:.2f} s"
        profile = _core.backed_block_profile(op)
        assert 0 < profile["blocks_read"] < profile["n_blocks"]
        # The operator still works, and the interrupt left no cancellation state behind.
        assert np.array_equal(_core.operator_product(op, np.ones((n_genes, 1)), "forward"), ones)


# ---------------------------------------------------------------------------
# Passes over the file
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("fuse", [False, True], ids=["unfused", "fused"])
def test_halko_pass_counts(solve_files, fmt, fuse):
    """30 components, oversampling 10 and 5 power iterations, the defaults.

    Separate products: 2 * (iters + 1) = 12 passes per solve. A fused solve (CSR
    file with the option): iters + 1 = 6. The kernel adds one pass for the gene
    means, a correction the pass of its design product ``S' D``; their other
    setup products ride on the solve.
    """
    path, M = solve_files[fmt]
    n_cells = M.shape[0]
    with backed(path, chunk_size=64, fuse_normal=fuse) as op:
        fused = fuse and fmt == "csr"
        assert op.normal_matmat_is_fused == fused
        solve = 6 if fused else 12
        passes(op)
        svd = _core.run_svd(op, k=30, seed=0, algorithm=HALKO, verbose=False)
        assert passes(op) == solve
        kernel = _core.reduce_kernel(op, 30, HALKO, 0, 0, False)
        assert passes(op) == 1 + solve
        Z = _core.design_product(op, batch_labels(n_cells)[:, None], [N_BATCHES])
        assert passes(op) == 1
        corrected = _core.orthogonalize(op, kernel["S_r"], kernel["U"], kernel["A"], kernel["B"], kernel["sigma"], Z,
                                        HALKO, 0, 0)
        assert passes(op) == solve
        assert corrected["A"].shape[1] > 2
        # Both variants count the same products per vector: 2 * (iters + 1) * 40.
        assert svd["svd_n_matvec"] == kernel["svd_n_matvec"] == corrected["svd_n_matvec"] == 480


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_lanczos_pass_counts(solve_files, fmt):
    """Lanczos cannot fuse, and its setup products ride too.

    Its passes are its own products: the kernel makes one more (the gene means),
    a correction none. The width of a product comes from a plain solve.
    """
    path, M = solve_files[fmt]
    n_cells = M.shape[0]
    results = {}
    for fuse in (False, True):
        with backed(path, chunk_size=64, fuse_normal=fuse) as op:
            passes(op)
            svd = _core.run_svd(op, k=30, seed=0, algorithm=LANCZOS, verbose=False)
            made = {"svd": passes(op)}
            width = svd["svd_n_matvec"] / made["svd"]
            assert width == int(width) and width >= 1
            kernel = _core.reduce_kernel(op, 30, LANCZOS, 0, 0, False)
            made["kernel"] = passes(op)
            assert made["kernel"] == 1 + kernel["svd_n_matvec"] / width
            Z = _core.design_product(op, batch_labels(n_cells)[:, None], [N_BATCHES])
            assert passes(op) == 1
            corrected = _core.orthogonalize(op, kernel["S_r"], kernel["U"], kernel["A"], kernel["B"],
                                            kernel["sigma"], Z, LANCZOS, 0, 0)
            made["correction"] = passes(op)
            assert made["correction"] == corrected["svd_n_matvec"] / width
            results[fuse] = (made, svd, kernel, corrected)
    # The option changes nothing for Lanczos: the same passes and the same bits.
    assert results[True][0] == results[False][0]
    for a, b in zip(results[True][1:], results[False][1:]):
        same(a, b, f"{fmt}: Lanczos with and without fuse_normal")


# ---------------------------------------------------------------------------
# Accuracy of fused Halko
# ---------------------------------------------------------------------------
#
# The fused variant always sketches the genes; the unfused one sketches the smaller side.
# With at least as many cells as genes they are the same polynomial of the same sketch and
# agree up to rounding. With fewer cells they are two approximations of Halko's own
# accuracy, as far apart as two seeds of one variant. Measured on these matrices (30
# components, seeds 0-4), and on 200,000 and 25,000 cells (plans/core_cleanup/RESULTS.md,
# slice D2):
#
#   600 x 400: fused against unfused 6e-15 in sigma, 1e-13 in the sines of the subspaces;
#              both 3.1e-2 (worst) and 7.6e-3 (mean over components and seeds) off the exact sigma.
#   400 x 600: fused against unfused 1e-2 in sigma; off the exact sigma, fused 3.1e-2 and
#              8.2e-3, unfused 3.0e-2 and 8.1e-3.
#
# The bounds below are 1.5 times the measured errors, and leave four orders of magnitude
# over the measured agreement.

SEEDS = (0, 1, 2, 3, 4)
SIGMA_AGREEMENT, SINE_AGREEMENT = 1e-10, 1e-8
WORST_SIGMA_ERROR, MEAN_SIGMA_ERROR = 4.5e-2, 1.2e-2
WIDE_SHAPE = (400, 600)


def max_sine(A, B):
    """Largest sine of the principal angles between the column spaces of ``A`` and ``B``."""
    Qa, _ = np.linalg.qr(np.asarray(A))
    Qb, _ = np.linalg.qr(np.asarray(B))
    return float(np.linalg.svd(Qb - Qa @ (Qa.T @ Qb), compute_uv=False)[0])


def relative(values, reference):
    values, reference = np.ravel(values), np.ravel(reference)
    return np.abs(values - reference) / np.abs(reference)


@pytest.fixture(scope="module")
def wide_files(tmp_path_factory):
    """Fewer cells than genes, as CSR and as CSC."""
    root = tmp_path_factory.mktemp("fused_wide")
    X = program_matrix(*WIDE_SHAPE, seed=7)
    return {fmt: (write_sparse(root / f"{fmt}.h5ad", as_format(X, fmt)), as_format(X, fmt)) for fmt in ("csr", "csc")}


def halko_solves(path, fuse, seeds=SEEDS, k=30):
    """Per seed, the SVD and the kernel reduction of a backed file with Halko."""
    out = {}
    with backed(path, chunk_size=64, fuse_normal=fuse) as op:
        fused = op.normal_matmat_is_fused
        for seed in seeds:
            out[seed] = (_core.run_svd(op, k=k, seed=seed, algorithm=HALKO, verbose=False),
                         _core.reduce_kernel(op, k, HALKO, 0, seed, False))
    return out, fused


def sigma_errors(solves, M):
    """Relative errors of the singular values of every seed against the dense SVD: (svd, kernel), seeds x k."""
    dense = M.toarray()
    exact = np.linalg.svd(dense, compute_uv=False)
    svd_errors, kernel_errors = [], []
    for svd, kernel in solves.values():
        k = np.size(svd["d"])
        svd_errors.append(relative(svd["d"], exact[:k]))
        # The matrix the kernel describes: S + B A'.
        centered = np.linalg.svd(dense + np.asarray(kernel["B"]) @ np.asarray(kernel["A"]).T, compute_uv=False)
        kernel_errors.append(relative(kernel["sigma"], centered[:k]))
    return np.array(svd_errors), np.array(kernel_errors)


def assert_halko_accuracy(solves, M, context):
    for name, errors in zip(("svd", "kernel"), sigma_errors(solves, M)):
        assert errors.max() <= WORST_SIGMA_ERROR, f"{context}, {name}: worst sigma error {errors.max():.2e}"
        assert errors.mean() <= MEAN_SIGMA_ERROR, f"{context}, {name}: mean sigma error {errors.mean():.2e}"


def test_fused_halko_equals_unfused_up_to_rounding_with_cells_ge_genes(solve_files):
    path, M = solve_files["csr"]
    assert M.shape[0] >= M.shape[1]
    fused, was_fused = halko_solves(path, True)
    unfused, was_not = halko_solves(path, False)
    assert was_fused and not was_not
    for seed in SEEDS:
        (svd_f, kernel_f), (svd_u, kernel_u) = fused[seed], unfused[seed]
        assert relative(svd_f["d"], svd_u["d"]).max() <= SIGMA_AGREEMENT
        assert max_sine(svd_f["u"], svd_u["u"]) <= SINE_AGREEMENT
        assert max_sine(svd_f["v"], svd_u["v"]) <= SINE_AGREEMENT
        assert relative(kernel_f["sigma"], kernel_u["sigma"]).max() <= SIGMA_AGREEMENT
        assert max_sine(kernel_f["S_r"], kernel_u["S_r"]) <= SINE_AGREEMENT
        assert max_sine(kernel_f["U"], kernel_u["U"]) <= SINE_AGREEMENT
        # The centering terms come from products, not from the solve: the same bits.
        assert np.array_equal(kernel_f["A"], kernel_u["A"]) and np.array_equal(kernel_f["B"], kernel_u["B"])
    assert_halko_accuracy(fused, M, "fused, cells >= genes")
    assert_halko_accuracy(unfused, M, "unfused, cells >= genes")


def test_fused_halko_has_the_accuracy_of_unfused_with_cells_lt_genes(wide_files):
    path, M = wide_files["csr"]
    assert M.shape[0] < M.shape[1]
    fused, was_fused = halko_solves(path, True)
    unfused, was_not = halko_solves(path, False)
    assert was_fused and not was_not
    for seed in SEEDS:
        (svd_f, kernel_f), (svd_u, kernel_u) = fused[seed], unfused[seed]
        # Two approximations from different sketches: apart at the level of Halko's error,
        # far above rounding.
        assert 1e-6 < relative(svd_f["d"], svd_u["d"]).max() < 2 * WORST_SIGMA_ERROR
        assert 1e-6 < relative(kernel_f["sigma"], kernel_u["sigma"]).max() < 2 * WORST_SIGMA_ERROR
        assert np.array_equal(kernel_f["A"], kernel_u["A"]) and np.array_equal(kernel_f["B"], kernel_u["B"])
    # Each as accurate as the other against the exact singular values.
    assert_halko_accuracy(fused, M, "fused, cells < genes")
    assert_halko_accuracy(unfused, M, "unfused, cells < genes")

    # The same matrix stored by column cannot fuse: with the option it gives the unfused bits.
    by_column, csc_fused = halko_solves(wide_files["csc"][0], True)
    assert not csc_fused
    for seed in SEEDS:
        for got, expected in zip(by_column[seed], unfused[seed]):
            same(got, expected, f"CSC with fuse_normal, seed {seed}")


@pytest.mark.parametrize("shape", ["cells >= genes", "cells < genes"])
def test_fused_results_do_not_depend_on_threads_blocking_or_the_store(solve_files, wide_files, shape):
    """Sparse solves do not depend on the thread count; the fused variant keeps that."""
    path, _ = (solve_files if shape == "cells >= genes" else wide_files)["csr"]
    first = None
    for chunk, target in ((7, 0), (64, 0), (10**6, 1 << 30)):
        for threads in THREADS:
            for budget in (0, KEEP):
                context = f"{shape}, chunk_size={chunk}, n_threads={threads}, resident={budget > 0}"
                with backed(path, chunk_size=chunk, io_target_chunk_bytes=target, n_threads=threads,
                            resident_budget_bytes=budget, fuse_normal=True) as op:
                    assert op.normal_matmat_is_fused
                    got = solve_all(op, HALKO)
                if first is None:
                    first = got
                same(got, first, context)

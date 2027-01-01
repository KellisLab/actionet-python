"""The fused normal product of backed sparse operators and side products (core-cleanup P8, slice D2).

A backed sparse operator on a CSR file with at least as many cells as genes
computes a normal product, ``Y = S P`` and ``Z = S' Y``, in one pass over the
file instead of two. It then reports ``normal_matmat_is_fused``, and Halko runs
its fused variant on it: one pass per power iteration. This is on by default;
``fuse_normal=False`` turns it off. A CSR file with fewer cells than genes, a
CSC file and a dense matrix never fuse. Independently of all that, a kernel
reduction and a correction on a backed sparse file make no pass of their own
for their setup products ``S R``: the columns ``R`` ride on the first forward
product of the solve.

These tests are the permanent form of the slice's checks:

- the fused product has the bits of ``matmat`` followed by ``rmatmat``, for
  every blocking, thread count, width and transform, with and without a
  resident store, for float32 values and for a file that is not canonical;
- the rule: an operator fuses exactly when the file is CSR, it has at least as
  many cells as genes (tall and square, not wide), and the option is not off;
  the default is on; the resident store and its budget, the block size and the
  thread count do not enter;
- the columns of a product do not depend on the other columns of the block, so
  side columns have the bits of a product of their own;
- where the operator does not fuse (the option off, a wide CSR file, a CSC
  file), backed solves, kernel reductions and corrections have the bits of the
  in-memory ones, which make their setup products separately;
- where it fuses, Halko's results equal the unfused ones up to rounding, for
  ``run_svd``, ``reduce_kernel`` and a correction, and do not depend on the
  thread count, the blocking or the resident store; a CSR and a CSC file of
  one tall matrix therefore differ by rounding, and of a wide one not at all;
- ``run_action`` makes the same decisions from a fused and an unfused
  reduction, with C and H at the ACTION tolerance;
- a correction whose stored history does not match still raises its error, now
  from inside the solve, and leaves the operator usable; Ctrl-C during the
  first pass of a solve stops it;
- the number of passes over the file.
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

from .helpers import (
    KEEP,
    MAX_LATENCY,
    WIDTHS,
    as_format,
    assert_same,
    backed,
    count_matrix,
    interrupted,
    lazy_transforms,
    make_noncanonical,
    real_matrix,
    write_dense,
    write_slow_file,
    write_sparse,
)

LANCZOS, HALKO = 0, 1
# (chunk_size, io_target_chunk_bytes): one slice per block, a few slices, the whole file.
BLOCKINGS = ((1, 0), (7, 0), (10**6, 1 << 30))
# One thread, several, and all the runtime offers.
THREADS = (1, 3, 0)
PRODUCT_SHAPE = (600, 350)
# Cells x genes of the solves. An operator fuses for the first two, if its file is CSR.
SHAPES = {"tall": (600, 400), "square": (500, 500), "wide": (400, 600)}
SOLVE_SHAPE = SHAPES["tall"]
N_BATCHES = 3


def fuses(fmt, shape, fuse=None):
    """The rule: a CSR file with at least as many cells as genes, unless ``fuse_normal`` is off (default: on)."""
    return fmt == "csr" and shape[0] >= shape[1] and fuse is not False


def option(fuse):
    """``fuse_normal`` as a keyword of the operator; ``None`` is the default of the core."""
    return {} if fuse is None else {"fuse_normal": fuse}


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
    profile = _core._debug.backed_block_profile(op, True)
    assert profile["n_blocks"] > 1 and not profile["resident_capable"], "count passes on a streamed operator"
    return profile["blocks_read"] / profile["n_blocks"]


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
def shape_files(tmp_path_factory):
    """Per shape (tall, square, wide) and format: the path of a file and its matrix."""
    root = tmp_path_factory.mktemp("fused_solves")
    files = {}
    for name, shape in SHAPES.items():
        X = program_matrix(*shape, seed=5 if name == "tall" else 7)
        files[name] = {fmt: (write_sparse(root / f"{name}_{fmt}.h5ad", as_format(X, fmt)), as_format(X, fmt))
                       for fmt in ("csr", "csc")}
    return files


@pytest.fixture(scope="module")
def solve_files(shape_files):
    """At least as many cells as genes."""
    return shape_files["tall"]


@pytest.fixture(scope="module")
def wide_files(shape_files):
    """Fewer cells than genes."""
    return shape_files["wide"]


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
                        n_blocks = _core._debug.backed_block_profile(op)["n_blocks"]
                        n_slices = n_obs if fmt == "csr" else n_var
                        if chunk == 1:
                            assert n_blocks == n_slices, context
                        elif chunk == 10**6:
                            assert n_blocks == 1, context
                        else:
                            assert 1 < n_blocks < n_slices, context
                        for q in WIDTHS:
                            _core._debug.backed_block_profile(op, True)
                            Y, Z = _core._debug.operator_product(op, blocks[q], "normal")
                            profile = _core._debug.backed_block_profile(op, True)
                            Y_two = _core._debug.operator_product(op, blocks[q], "forward")
                            Z_two = _core._debug.operator_product(op, Y_two, "transpose")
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
            Y = _core._debug.operator_product(M, blocks[q], "forward")
            assert np.array_equal(first[q][0], Y)
            assert np.array_equal(first[q][1], _core._debug.operator_product(M, Y, "transpose"))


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
                            Y, Z = _core._debug.operator_product(op, P, "normal")
                            Y_two = _core._debug.operator_product(op, P, "forward")
                            assert np.array_equal(Y, Y_two), context
                            assert np.array_equal(Z, _core._debug.operator_product(op, Y_two, "transpose")), context
                            if q not in first:
                                first[q] = (Y, Z)
                            assert np.array_equal(Y, first[q][0]) and np.array_equal(Z, first[q][1]), context
                        assert _core._debug.backed_block_profile(op)["blocks_canonicalized"] > 0


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("fuse", [True, False])
def test_normal_product_edges(product_files, fmt, fuse):
    path, M = product_files[fmt]
    n_obs, n_var = M.shape
    with backed(path, chunk_size=7, fuse_normal=fuse) as op:
        Y, Z = _core._debug.operator_product(op, np.zeros((n_var, 0), order="F"), "normal")
        assert Y.shape == (n_obs, 0) and Z.shape == (n_var, 0)
        # A product after the empty one is still right.
        P = np.asfortranarray(np.random.default_rng(0).standard_normal((n_var, 2)))
        Y, Z = _core._debug.operator_product(op, P, "normal")
        assert np.array_equal(Y, _core._debug.operator_product(M, P, "forward"))
        assert np.array_equal(Z, _core._debug.operator_product(M, Y, "transpose"))
    with pytest.raises(ValueError, match="operator is closed"):
        _core._debug.operator_product(op, P, "normal")
    # The answer about the format outlives the file handle.
    assert op.normal_matmat_is_fused == (fuse and fmt == "csr")


# ---------------------------------------------------------------------------
# The rule: CSR, at least as many cells as genes, and the option not off
# ---------------------------------------------------------------------------


def test_fused_pass_is_on_by_default():
    assert _core.BACKED_FUSE_NORMAL_DEFAULT is True


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_operator_fuses_by_format_shape_and_option_only(shape_files, shape, fmt):
    """Not by the resident store or its budget, the block size or the thread count."""
    path, M = shape_files[shape][fmt]
    assert M.shape == SHAPES[shape]
    P = np.asfortranarray(np.random.default_rng(1).standard_normal((M.shape[1], 3)))
    with backed(path, chunk_size=7) as op:
        decoded = op.resident_decoded_bytes
    for fuse in (None, True, False):
        expected = fuses(fmt, M.shape, fuse)
        # fuse_normal=True cannot force a wide file or a CSC file to fuse.
        assert expected == (fmt == "csr" and shape != "wide" and fuse is not False)
        flags = set()
        # No store, a budget one byte short of the matrix, the exact budget, and any size.
        for budget in (0, decoded - 1, decoded, KEEP):
            for chunk, target in ((1, 0), (7, 0), (64, 0), (10**6, 1 << 30)):
                for threads in THREADS:
                    context = f"{shape} {fmt}, fuse_normal={fuse}, budget={budget}, chunk_size={chunk}, {threads} threads"
                    with backed(path, chunk_size=chunk, io_target_chunk_bytes=target, n_threads=threads,
                                resident_budget_bytes=budget, **option(fuse)) as op:
                        flags.add(op.normal_matmat_is_fused)
                        # A product (it fills the store, if there is one): one pass where the
                        # operator says so, and the bits of the two products either way.
                        _core._debug.backed_block_profile(op, True)
                        Y, Z = _core._debug.operator_product(op, P, "normal")
                        profile = _core._debug.backed_block_profile(op, True)
                        if budget == 0 and profile["n_blocks"] > 1:
                            assert profile["blocks_read"] == (1 if expected else 2) * profile["n_blocks"], context
                        Y_two = _core._debug.operator_product(op, P, "forward")
                        assert np.array_equal(Y, Y_two), context
                        assert np.array_equal(Z, _core._debug.operator_product(op, Y_two, "transpose")), context
                        flags.add(op.normal_matmat_is_fused)
                    flags.add(op.normal_matmat_is_fused)  # closed
        assert flags == {expected}, f"{shape} {fmt}, fuse_normal={fuse}: {flags}"


def test_dense_operator_is_not_fused(tmp_path):
    """A dense file ignores the option (its fused pass is a later slice): two passes, the same products."""
    path = write_dense(tmp_path / "dense.h5ad", np.random.default_rng(0).random((60, 40)))
    P = np.asfortranarray(np.random.default_rng(1).standard_normal((40, 3)))
    for fuse in (None, True, False):
        with backed(path, chunk_size=16, **option(fuse)) as op:
            assert not op.normal_matmat_is_fused
            Y, Z = _core._debug.operator_product(op, P, "normal")
            np.testing.assert_allclose(Y, _core._debug.operator_product(op, P, "forward"), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(Z, _core._debug.operator_product(op, Y, "transpose"), rtol=1e-12, atol=1e-12)


@pytest.fixture(scope="module")
def anndata_files(tmp_path_factory):
    """Backed AnnData files with a batch column, and the in-memory objects.

    ``paths[shape][fmt]`` and ``memory[shape]`` for the tall and the wide solve matrix.
    """
    root = tmp_path_factory.mktemp("fused_anndata")
    paths, memory = {}, {}
    for name in ("tall", "wide"):
        X = program_matrix(*SHAPES[name], seed=5 if name == "tall" else 7)
        n_cells, n_genes = X.shape
        obs = pd.DataFrame({"batch": pd.Categorical([f"B{b}" for b in batch_labels(n_cells)])},
                           index=[f"c{i}" for i in range(n_cells)])
        var = pd.DataFrame(index=[f"g{i}" for i in range(n_genes)])
        paths[name] = {}
        for fmt in ("csr", "csc"):
            paths[name][fmt] = str(root / f"{name}_{fmt}.h5ad")
            ad.AnnData(X=as_format(X, fmt), obs=obs.copy(), var=var.copy()).write_h5ad(paths[name][fmt])
        memory[name] = ad.AnnData(X=X.copy(), obs=obs.copy(), var=var.copy())
    return paths, memory


@pytest.mark.parametrize("shape", ["tall", "wide"])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_option_reaches_the_operator_through_the_python_openers(anndata_files, shape, fmt):
    paths, _ = anndata_files
    adata = ad.read_h5ad(paths[shape][fmt], backed="r")
    try:
        for fuse in (None, True, False):
            expected = fuses(fmt, SHAPES[shape], fuse)
            with open_backed_operator_for(adata, layer=None, context="test", backed_chunk_size=64,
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
                        Y = _core._debug.operator_product(op, X, "forward")
                        Yn, Zn = _core._debug.operator_product(op, X, "normal")
                        for s in (2, 4, 27):
                            context = f"{fmt}, chunk_size={chunk}, n_threads={threads}, fuse={fuse}, {k} + {s} columns"
                            R = np.asfortranarray(rng.standard_normal((n_var, s)))
                            side = _core._debug.operator_product(op, R, "forward")
                            wide = _core._debug.operator_product(op, np.asfortranarray(np.hstack([X, R])), "forward")
                            assert np.array_equal(wide[:, :k], Y) and np.array_equal(wide[:, k:], side), context
                            wide_y, wide_z = _core._debug.operator_product(op, np.asfortranarray(np.hstack([X, R])), "normal")
                            assert np.array_equal(wide_y[:, :k], Yn) and np.array_equal(wide_y[:, k:], side), context
                            assert np.array_equal(wide_z[:, :k], Zn), context


# ---------------------------------------------------------------------------
# Without a fused pass: the bits of the in-memory solves
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("algorithm", [LANCZOS, HALKO], ids=["lanczos", "halko"])
def test_unfused_backed_solves_have_the_bits_of_in_memory_solves(solve_files, fmt, algorithm):
    """With ``fuse_normal=False``. The in-memory path multiplies its setup columns separately; the backed one
    lets them ride."""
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
                    assert_same(solve_all(op, algorithm), expected, context)


@pytest.mark.parametrize("shape", ["tall", "wide"])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("algorithm", [LANCZOS, HALKO], ids=["lanczos", "halko"])
def test_backed_solves_that_do_not_fuse_have_the_bits_of_in_memory_solves_by_default(shape_files, shape, fmt,
                                                                                     algorithm):
    """At the default: a wide CSR file, every CSC file, and Lanczos on any file."""
    path, M = shape_files[shape][fmt]
    fused = fuses(fmt, M.shape) and algorithm == HALKO
    expected = solve_all(M, algorithm)
    for chunk, target in ((64, 0), (10**6, 1 << 30)):
        for budget in (0, KEEP):
            for fuse in (None, True):
                context = f"{shape} {fmt}, chunk_size={chunk}, resident={budget > 0}, fuse_normal={fuse}"
                with backed(path, chunk_size=chunk, io_target_chunk_bytes=target, resident_budget_bytes=budget,
                            **option(fuse)) as op:
                    assert op.normal_matmat_is_fused == fuses(fmt, M.shape), context
                    got = solve_all(op, algorithm)
                if fused:
                    # Halko on a tall CSR file: the fused variant, which agrees up to rounding
                    # (test_fused_halko_equals_unfused_up_to_rounding). Its products are the same bits.
                    assert relative(got["svd_d"], expected["svd_d"]).max() <= SIGMA_AGREEMENT, context
                    for name in ("design", "kernel_A", "kernel_B", "batch_A", "batch_B", "basal_A", "basal_B"):
                        assert np.array_equal(got[name], expected[name]), f"{context}: {name} differs"
                else:
                    assert_same(got, expected, context)


def public_reductions(adata, algorithm):
    """``reduce_kernel``, a batch correction and a basal correction on top, by name."""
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


def public_reductions_backed(path, tmp_path, algorithm):
    import shutil

    work = str(tmp_path / "work.h5ad")
    shutil.copyfile(path, work)
    adata = ad.read_h5ad(work, backed="r+")
    try:
        return public_reductions(adata, algorithm)
    finally:
        adata.file.close()


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("algorithm", ["lanczos", "halko"])
def test_unfused_public_functions_have_the_bits_of_in_memory_input(anndata_files, monkeypatch, tmp_path, fmt,
                                                                   algorithm):
    """``reduce_kernel`` and the corrections on a tall file, with the operator opened with ``fuse_normal=False``."""
    paths, memory = anndata_files
    original = svd_module.open_backed_operator_for

    def unfused(*args, **kwargs):
        kwargs["fuse_normal"] = False
        return original(*args, **kwargs)

    monkeypatch.setattr(svd_module, "open_backed_operator_for", unfused)
    expected = public_reductions(memory["tall"].copy(), algorithm)
    assert_same(public_reductions_backed(paths["tall"][fmt], tmp_path, algorithm), expected, f"{fmt}, {algorithm}")


@pytest.mark.parametrize("shape", ["tall", "wide"])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("algorithm", ["lanczos", "halko"])
def test_public_functions_at_the_default(anndata_files, tmp_path, shape, fmt, algorithm):
    """The public functions open their operator with the default.

    Halko on a tall CSR file is the fused variant: the in-memory results up to
    rounding. Everything else is the in-memory result bit for bit: a wide CSR
    file, a CSC file, Lanczos.
    """
    paths, memory = anndata_files
    expected = public_reductions(memory[shape].copy(), algorithm)
    got = public_reductions_backed(paths[shape][fmt], tmp_path, algorithm)
    if not (fuses(fmt, SHAPES[shape]) and algorithm == "halko"):
        assert_same(got, expected, f"{shape} {fmt}, {algorithm}")
        return
    assert got.keys() == expected.keys()
    for key in ("action", "action_corrected", "action_basal_corrected"):
        # The history columns come from products, not from the solve.
        assert np.array_equal(got[f"{key}_A"], expected[f"{key}_A"]), key
        assert np.array_equal(got[f"{key}_B"], expected[f"{key}_B"]), key
        assert relative(got[f"{key}_sigma"], expected[f"{key}_sigma"]).max() <= SIGMA_AGREEMENT, key
        assert max_sine(got[f"{key}_S_r"], expected[f"{key}_S_r"]) <= SINE_AGREEMENT, key
        assert max_sine(got[f"{key}_U"], expected[f"{key}_U"]) <= SINE_AGREEMENT, key


# ---------------------------------------------------------------------------
# The history check from inside the solve
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("algorithm", [LANCZOS, HALKO], ids=["lanczos", "halko"])
@pytest.mark.parametrize("fuse", [False, None], ids=["unfused", "default"])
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

    with backed(path, chunk_size=64, n_threads=0, **option(fuse)) as op:
        fused = op.normal_matmat_is_fused
        assert fused == fuses(fmt, M.shape, fuse)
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
        with backed(path, chunk_size=64, n_threads=0, **option(fuse)) as fresh:
            expected = _core.orthogonalize(fresh, *state, Z, algorithm, 0, 0)
        assert_same(corrected, expected, f"{fmt}, {algorithm}, fuse={fuse}")
        if not (fused and algorithm == HALKO):
            assert_same(corrected, _core.orthogonalize(M, *state, Z, algorithm, 0, 0), f"{fmt}, {algorithm}: in memory")


@pytest.fixture(scope="module")
def slow_csr(tmp_path_factory):
    """A CSR file whose pass with one row per block takes about two seconds."""
    return write_slow_file(tmp_path_factory.mktemp("fused_interrupt"), "csr", seconds=2.0, probe=50_000,
                           limits=(200_000, 4_000_000))


@pytest.mark.usefixtures("sigint_handler")
@pytest.mark.parametrize("fuse", [False, None], ids=["unfused", "default"])
def test_interrupt_in_the_first_pass_of_a_correction(slow_csr, fuse):
    """The first pass over the file is the first product of the solve, with the side columns."""
    path, (n_cells, n_genes) = slow_csr
    with backed(path, chunk_size=1_000_000, resident_budget_bytes=KEEP) as fast:
        kernel = _core.reduce_kernel(fast, 2, HALKO, 0, 0, False)
        ones = _core._debug.operator_product(fast, np.ones((n_genes, 1)), "forward")
    state = (kernel["S_r"], kernel["U"], kernel["A"], kernel["B"], kernel["sigma"])
    Z = np.asfortranarray(np.random.default_rng(2).standard_normal((n_genes, 1)))

    assert n_cells >= n_genes
    with backed(path, chunk_size=1, n_threads=1, **option(fuse)) as op:
        assert op.normal_matmat_is_fused == (fuse is None)
        latency = interrupted(lambda o: _core.orthogonalize(o, *state, Z, HALKO, 0, 0), op)
        assert latency < MAX_LATENCY, f"interrupted after {latency:.2f} s"
        profile = _core._debug.backed_block_profile(op)
        assert 0 < profile["blocks_read"] < profile["n_blocks"]
        # The operator still works, and the interrupt left no cancellation state behind.
        assert np.array_equal(_core._debug.operator_product(op, np.ones((n_genes, 1)), "forward"), ones)


# ---------------------------------------------------------------------------
# Passes over the file
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("fuse", [None, False], ids=["default", "unfused"])
def test_halko_pass_counts(shape_files, shape, fmt, fuse):
    """30 components, oversampling 10 and 5 power iterations, the defaults.

    ``run_svd`` / ``reduce_kernel`` / ``S' D`` + correction:

    - a CSR file with at least as many cells as genes, by default: 6 / 7 / 1 + 6.
      A fused solve makes iters + 1 passes;
    - a CSR file with fewer cells than genes, every CSC file, and every file with
      ``fuse_normal=False``: 12 / 13 / 1 + 12. Separate products make
      2 * (iters + 1) passes.

    The kernel adds one pass for the gene means, a correction the pass of its
    design product; their other setup products ride on the solve.
    """
    path, M = shape_files[shape][fmt]
    n_cells = M.shape[0]
    with backed(path, chunk_size=64, **option(fuse)) as op:
        fused = fuses(fmt, M.shape, fuse)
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


@pytest.mark.parametrize("shape", ["tall", "wide"])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_lanczos_pass_counts(shape_files, shape, fmt):
    """Lanczos cannot fuse, and its setup products ride too.

    Its passes are its own products: the kernel makes one more (the gene means),
    a correction none. The width of a product comes from a plain solve.
    """
    path, M = shape_files[shape][fmt]
    n_cells = M.shape[0]
    results = {}
    for fuse in (False, None):
        with backed(path, chunk_size=64, **option(fuse)) as op:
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
    assert results[None][0] == results[False][0]
    for a, b in zip(results[None][1:], results[False][1:]):
        assert_same(a, b, f"{shape} {fmt}: Lanczos with and without fuse_normal")


# ---------------------------------------------------------------------------
# Fused Halko is unfused Halko up to rounding
# ---------------------------------------------------------------------------
#
# The fused variant sketches the genes (A * Omega), as the unfused one does when there are
# at least as many cells as genes: the same polynomial of the matrix applied to the same
# sketch, in another order of operations. An operator fuses only for that shape, so the
# default and fuse_normal=False differ by rounding or not at all.
#
# Measured, the default against fuse_normal=False: largest relative difference of the
# singular values, and largest sine of the principal angles between the left and between
# the right singular subspaces; 30 components:
#
#   these files, seeds 0-4                      sigma      sines
#     tall (600 x 400):   run_svd              5.9e-15    4.7e-14
#                         reduce_kernel        2.9e-15    1.1e-13
#                         a batch correction   3.2e-15    2.3e-13
#     square (500 x 500): run_svd              3.0e-15    2.5e-13
#                         reduce_kernel        4.5e-15    1.8e-12
#                         a batch correction   3.7e-15    1.8e-13
#   200,000 x 31,728, seeds 0-4 (plans/core_cleanup/RESULTS.md, slice D2):
#                         run_svd on raw and on log-normalized counts, reduce_kernel
#                                              1.6e-14    1.7e-12
#
# The bounds are 1e-10 and 1e-8: 6,000 and 5,000 times the largest of these, and four to
# eight orders of magnitude below the distance between two different approximations of
# Halko (two seeds differ by 1e-3 to 3e-2 in sigma and by sines of 0.1 to 1).

SEEDS = (0, 1, 2, 3, 4)
SIGMA_AGREEMENT, SINE_AGREEMENT = 1e-10, 1e-8
# Halko's own error against the exact singular values on these files (30 components,
# 5 iterations): 3.1e-2 at worst and 8e-3 on average, with a margin of 1.5.
WORST_SIGMA_ERROR, MEAN_SIGMA_ERROR = 4.5e-2, 1.2e-2


def max_sine(A, B):
    """Largest sine of the principal angles between the column spaces of ``A`` and ``B``."""
    Qa, _ = np.linalg.qr(np.asarray(A))
    Qb, _ = np.linalg.qr(np.asarray(B))
    return float(np.linalg.svd(Qb - Qa @ (Qa.T @ Qb), compute_uv=False)[0])


def relative(values, reference):
    values, reference = np.ravel(values), np.ravel(reference)
    return np.abs(values - reference) / np.abs(reference)


def halko_solves(path, fuse, n_cells, seeds=SEEDS, k=30):
    """Per seed: the SVD, the kernel reduction and a batch correction of it, of a backed file with Halko."""
    out = {}
    with backed(path, chunk_size=64, **option(fuse)) as op:
        fused = op.normal_matmat_is_fused
        Z = _core.design_product(op, batch_labels(n_cells)[:, None], [N_BATCHES])
        for seed in seeds:
            svd = _core.run_svd(op, k=k, seed=seed, algorithm=HALKO, verbose=False)
            kernel = _core.reduce_kernel(op, k, HALKO, 0, seed, False)
            corrected = _core.orthogonalize(op, kernel["S_r"], kernel["U"], kernel["A"], kernel["B"], kernel["sigma"],
                                            Z, HALKO, 0, seed)
            out[seed] = (svd, kernel, corrected)
    return out, fused


def agreement(a, b):
    """Two solves of one seed: per computation, the sigma difference and the left and right sines."""
    (svd_a, kernel_a, corrected_a), (svd_b, kernel_b, corrected_b) = a, b
    return {
        "run_svd": (relative(svd_a["d"], svd_b["d"]).max(), max_sine(svd_a["u"], svd_b["u"]),
                    max_sine(svd_a["v"], svd_b["v"])),
        "reduce_kernel": (relative(kernel_a["sigma"], kernel_b["sigma"]).max(),
                          max_sine(kernel_a["S_r"], kernel_b["S_r"]), max_sine(kernel_a["U"], kernel_b["U"])),
        "correction": (relative(corrected_a["sigma"], corrected_b["sigma"]).max(),
                       max_sine(corrected_a["S_r"], corrected_b["S_r"]), max_sine(corrected_a["U"], corrected_b["U"])),
    }


def sigma_errors(solves, M):
    """Relative errors of the singular values of every seed against the dense SVD: (svd, kernel), seeds x k."""
    dense = M.toarray()
    exact = np.linalg.svd(dense, compute_uv=False)
    svd_errors, kernel_errors = [], []
    for svd, kernel, _ in solves.values():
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


@pytest.mark.parametrize("shape", ["tall", "square"])
def test_fused_halko_equals_unfused_up_to_rounding(shape_files, shape):
    """The default against ``fuse_normal=False`` on a CSR file with cells >= genes, equality included.

    ``run_svd``, ``reduce_kernel`` and a batch correction, seeds 0-4: within
    1e-10 in the singular values and 1e-8 in the sines of the subspaces.
    """
    path, M = shape_files[shape]["csr"]
    assert M.shape[0] >= M.shape[1] and (shape != "square" or M.shape[0] == M.shape[1])
    fused, was_fused = halko_solves(path, None, M.shape[0])
    unfused, was_not = halko_solves(path, False, M.shape[0])
    assert was_fused and not was_not
    for seed in SEEDS:
        for name, (sigma, left, right) in agreement(fused[seed], unfused[seed]).items():
            context = f"{shape}, seed {seed}, {name}"
            assert sigma <= SIGMA_AGREEMENT, f"{context}: sigma differs by {sigma:.1e}"
            assert left <= SINE_AGREEMENT and right <= SINE_AGREEMENT, f"{context}: sines {left:.1e}, {right:.1e}"
        # The history columns come from products, not from the solve: the same bits.
        for a, b in zip(fused[seed][1:], unfused[seed][1:]):
            assert np.array_equal(a["A"], b["A"]) and np.array_equal(a["B"], b["B"]), f"{shape}, seed {seed}"
    # The unfused solves are the in-memory ones, so the fused ones are those up to rounding.
    memory = _core.run_svd(M, k=30, seed=0, algorithm=HALKO, verbose=False)
    assert np.array_equal(unfused[0][0]["d"], memory["d"]) and np.array_equal(unfused[0][0]["u"], memory["u"])
    assert_halko_accuracy(fused, M, f"fused, {shape}")
    assert_halko_accuracy(unfused, M, f"unfused, {shape}")


def test_actions_of_a_fused_and_an_unfused_reduction_are_the_same(solve_files):
    """ACTION downstream of the two reductions: the same discrete decisions, C and H at the ACTION tolerance (T1)."""
    path, M = solve_files["csr"]
    actions = {}
    for fuse in (True, False):
        with backed(path, chunk_size=64, n_threads=1, fuse_normal=fuse) as op:
            assert op.normal_matmat_is_fused is fuse
            kernel = _core.reduce_kernel(op, 20, HALKO, 0, 0, False)
        adata = ad.AnnData(obs=pd.DataFrame(index=[f"c{i}" for i in range(M.shape[0])]),
                           obsm={"action": np.asarray(kernel["S_r"])})
        an.run_action(adata, reduction_key="action", k_min=2, k_max=8, n_threads=1, return_c_matrices=True)
        actions[fuse] = {name: as_format(adata.obsm[name], "dense")
                         for name in ("H_stacked", "H_merged", "C_stacked", "C_merged")}
        actions[fuse]["assigned"] = adata.obs["assigned_archetype"].to_numpy()
    fused, unfused = actions[True], actions[False]
    # The reductions differ in their last digits, or this test shows nothing.
    assert not np.array_equal(fused["H_stacked"], unfused["H_stacked"])
    assert np.unique(unfused["assigned"]).size > 2
    assert np.array_equal(fused["assigned"], unfused["assigned"])
    for name in ("C_stacked", "C_merged"):
        # The support as the golden harness counts it: weights of about 1e-17 come and go with the rounding.
        assert np.array_equal(fused[name] > 1e-6, unfused[name] > 1e-6), f"{name}: another support"
    for name in ("H_stacked", "H_merged", "C_stacked", "C_merged"):
        np.testing.assert_allclose(fused[name], unfused[name], rtol=1e-8, atol=1e-10, err_msg=name)


def test_wide_csr_file_gives_the_unfused_bits_by_default(wide_files):
    """Fewer cells than genes: no fused pass, so the default is ``fuse_normal=False`` bit for bit."""
    path, M = wide_files["csr"]
    assert M.shape[0] < M.shape[1]
    unfused, was_not = halko_solves(path, False, M.shape[0])
    assert not was_not
    for fuse in (None, True):
        got, was_fused = halko_solves(path, fuse, M.shape[0])
        assert not was_fused
        for seed in SEEDS:
            for a, b in zip(got[seed], unfused[seed]):
                assert_same(a, b, f"wide CSR, fuse_normal={fuse}, seed {seed}")
    assert_halko_accuracy(unfused, M, "wide")


@pytest.mark.parametrize("shape", list(SHAPES))
def test_csr_and_csc_files_of_one_matrix(shape_files, shape):
    """Halko at the default: rounding apart where the CSR file fuses, the same bits where it does not."""
    (csr_path, M), (csc_path, _) = shape_files[shape]["csr"], shape_files[shape]["csc"]
    by_row, row_fused = halko_solves(csr_path, None, M.shape[0], seeds=(0, 1))
    by_column, column_fused = halko_solves(csc_path, None, M.shape[0], seeds=(0, 1))
    assert row_fused == (shape != "wide") and not column_fused
    for seed in (0, 1):
        if not row_fused:
            for a, b in zip(by_row[seed], by_column[seed]):
                assert_same(a, b, f"{shape}, seed {seed}")
            continue
        for name, (sigma, left, right) in agreement(by_row[seed], by_column[seed]).items():
            assert sigma <= SIGMA_AGREEMENT and left <= SINE_AGREEMENT and right <= SINE_AGREEMENT, (shape, seed, name)


@pytest.mark.parametrize("shape", list(SHAPES))
def test_default_results_do_not_depend_on_threads_blocking_or_the_store(shape_files, shape):
    """Sparse solves do not depend on the thread count; the fused variant keeps that."""
    path, M = shape_files[shape]["csr"]
    first = None
    for chunk, target in ((7, 0), (64, 0), (10**6, 1 << 30)):
        for threads in THREADS:
            for budget in (0, KEEP):
                context = f"{shape}, chunk_size={chunk}, n_threads={threads}, resident={budget > 0}"
                with backed(path, chunk_size=chunk, io_target_chunk_bytes=target, n_threads=threads,
                            resident_budget_bytes=budget) as op:
                    assert op.normal_matmat_is_fused == (shape != "wide"), context
                    got = solve_all(op, HALKO)
                if first is None:
                    first = got
                assert_same(got, first, context)

"""Lifecycle of the backed operators (P8.6).

``close`` releases the HDF5 handles and the buffers. Every binding that reads
the matrix of a closed operator raises ``ValueError`` ("operator is closed");
the shape and the paths stay readable. The concrete classes have no Python
constructor: ``_core.create_backed_operator`` is the only way to make one.
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import actionet._core as _core

N_OBS, N_VARS = 60, 24
FORMATS = ("csr", "csc", "dense")


def _matrix(seed: int = 21) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.poisson(1.5, size=(N_OBS, N_VARS)).astype(np.float64)


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    root = tmp_path_factory.mktemp("lifecycle")
    X = _matrix()
    out = {}
    for fmt in FORMATS:
        stored = {"csr": sp.csr_matrix, "csc": sp.csc_matrix, "dense": np.asarray}[fmt](X)
        obs = pd.DataFrame(index=[f"c{i}" for i in range(N_OBS)])
        var = pd.DataFrame(index=[f"g{i}" for i in range(N_VARS)])
        out[fmt] = str(root / f"{fmt}.h5ad")
        ad.AnnData(X=stored, obs=obs, var=var).write_h5ad(out[fmt])
    return out


def _open(path: str, **kwargs):
    return _core.create_backed_operator(file_path=path, group_path="/X", chunk_size=16, n_threads=2, **kwargs)


def _graph() -> sp.csr_matrix:
    G = sp.random(N_OBS, N_OBS, density=0.2, random_state=np.random.default_rng(4), format="csr")
    return sp.csr_matrix(G + G.T)


def _consumers(fmt: str):
    """Every binding that takes a backed operator, as ``name -> callable(op)``."""
    rng = np.random.default_rng(8)
    forward = np.asfortranarray(rng.random((N_VARS, 3)))
    transpose = np.asfortranarray(rng.random((N_OBS, 3)))
    labels = np.column_stack([rng.integers(0, 3, N_OBS), rng.integers(-1, 2, N_OBS)]).astype(np.int64)
    spec_labels = (rng.integers(0, 3, N_OBS) + 1).astype(np.int32)
    H = rng.random((N_OBS, 3))
    cols = np.array([3, 0, 3], dtype=np.int64)
    rows = np.array([5, 1], dtype=np.int64)
    G = _graph()
    markers = sp.random(N_VARS, 2, density=0.5, random_state=rng, format="csc")
    thresholds = np.full(N_VARS, 1.0)
    u = np.linalg.qr(rng.random((N_OBS, 3)))[0]
    v = np.linalg.qr(rng.random((N_VARS, 3)))[0]
    vision = dict(G=G, X=markers, norm_method=2, alpha=0.85, max_it=3, approx=False, thread_no=1)

    consumers = {
        "run_svd[lanczos]": lambda op: _core.run_svd(op, k=3, seed=0, algorithm=0, verbose=False),
        "run_svd[halko]": lambda op: _core.run_svd(op, k=3, seed=0, algorithm=1, verbose=False),
        "reduce_kernel": lambda op: _core.reduce_kernel(op, k=3, svd_alg=1, seed=0, verbose=False),
        "reduce_kernel_from_svd": lambda op: _core.reduce_kernel_from_svd(op, u, np.ones(3), v, verbose=False),
        "operator_product[forward]": lambda op: _core.operator_product(op, forward, "forward"),
        "operator_product[transpose]": lambda op: _core.operator_product(op, transpose, "transpose"),
        "operator_product[normal]": lambda op: _core.operator_product(op, forward, "normal"),
        "design_product[labels]": lambda op: _core.design_product(op, labels=labels, n_levels=[3, 2]),
        "design_product[dense]": lambda op: _core.design_product(op, dense=transpose),
        "backed_row_stats": _core.backed_row_stats,
        "backed_take_columns[dense]": lambda op: _core.backed_take_columns(op, cols),
        "backed_take_columns[sparse]": lambda op: _core.backed_take_columns(op, cols, prefer_sparse=True),
        "backed_take_columns[rows]": lambda op: _core.backed_take_columns(op, cols, row_indices=rows),
        "vision_stats": lambda op: _core.compute_feature_stats_vision_backed_operator(op=op, **vision),
        "vision_fused": lambda op: _core.annotate_cells_vision_backed_fused(
            op=op, enrichment_norm_method=1, **vision),
        "fit_guides_gmm": lambda op: _core.fit_guides_gmm_backed_operator(op, n_threads=1),
        "apply_guide_thresholds": lambda op: _core.apply_guide_thresholds_backed_operator(
            op, thresholds, thresholds + 1.0),
    }
    if fmt == "dense":
        consumers.update({
            "specificity[labels]": lambda op: _core.compute_feature_specificity_backed_dense_operator(
                op, spec_labels, 1),
            "specificity[archetypes]": lambda op: _core.archetype_feature_specificity_backed_dense_operator(
                op, H, 1),
        })
    else:
        consumers.update({
            "specificity[labels]": lambda op: _core.compute_feature_specificity_backed_operator(
                op, spec_labels, 1),
            "specificity[archetypes]": lambda op: _core.archetype_feature_specificity_backed_operator(op, H, 1),
        })
    return consumers


_CONSUMER_NAMES = sorted(_consumers("csr"))


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("name", _CONSUMER_NAMES)
def test_closed_operator_rejects_every_reader(paths, fmt, name, capfd):
    call = _consumers(fmt)[name]

    op = _open(paths[fmt])
    try:
        call(op)  # the call itself is valid on an open operator
    finally:
        _core.close_backed_operator(op)

    with pytest.raises(ValueError, match="operator is closed"):
        call(op)
    capfd.readouterr()  # progress lines of the solvers


@pytest.mark.parametrize("fmt", FORMATS)
def test_closed_operator_with_lazy_transform_rejects_readers(paths, fmt):
    scale = np.linspace(0.5, 2.0, N_OBS)
    op = _open(paths[fmt], row_scale_factors=scale, apply_log1p=True, log_scale=1.0)
    _core.backed_row_stats(op)
    _core.close_backed_operator(op)
    for call in (
        _core.backed_row_stats,
        lambda o: _core.backed_take_columns(o, np.array([1], dtype=np.int64)),
        lambda o: _core.operator_product(o, np.ones((N_VARS, 1)), "forward"),
    ):
        with pytest.raises(ValueError, match="operator is closed"):
            call(op)


@pytest.mark.parametrize("fmt", FORMATS)
def test_closed_operator_keeps_shape_and_paths_and_closes_twice(paths, fmt):
    op = _open(paths[fmt])
    _core.close_backed_operator(op)
    _core.close_backed_operator(op)  # idempotent

    assert tuple(op.shape) == (N_OBS, N_VARS)
    assert op.file_path == paths[fmt]
    assert op.group_path == "/X"
    if fmt == "dense":
        assert op.effective_chunk_size == 16
    else:
        assert op.is_csr == (fmt == "csr")
        assert op.target_chunk_nnz > 0


@pytest.mark.parametrize("fmt", FORMATS)
def test_reopening_after_close_reads_the_same_values(paths, fmt):
    """Closing an operator does not affect another one on the same file."""
    cols = np.arange(N_VARS, dtype=np.int64)
    first = _open(paths[fmt])
    second = _open(paths[fmt])
    _core.close_backed_operator(first)
    try:
        np.testing.assert_array_equal(_core.backed_take_columns(second, cols), _matrix())
    finally:
        _core.close_backed_operator(second)


@pytest.mark.parametrize("cls_name", ["BackedSparseMatrixOperator", "BackedDenseMatrixOperator"])
def test_operator_classes_have_no_python_constructor(paths, cls_name):
    cls = getattr(_core, cls_name)
    path = paths["dense" if "Dense" in cls_name else "csr"]
    with pytest.raises(TypeError, match="No constructor defined"):
        cls(path)
    with pytest.raises(TypeError, match="No constructor defined"):
        cls(file_path=path, group_path="/X", chunk_size=16)

    # The classes stay registered: the factory returns them, with their properties.
    op = _open(path)
    try:
        assert isinstance(op, cls)
        assert isinstance(op, _core.MatrixOperator)
        assert tuple(op.shape) == (N_OBS, N_VARS)
    finally:
        _core.close_backed_operator(op)

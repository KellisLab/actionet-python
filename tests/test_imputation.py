"""impute_features: feature batches, arguments and messages; the raw reader of the plots (P7.7)."""

from __future__ import annotations

import logging
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import actionet as an
import actionet.network.imputation as imputation
from actionet.visualization.feature_expression import _extract_expression


@pytest.fixture(scope="module")
def base():
    rng = np.random.default_rng(0)
    n, g = 300, 150
    kind = rng.integers(0, 3, n)
    X = np.log1p(rng.poisson(rng.gamma(0.7, 1.2, size=(3, g))[kind] + 0.05).astype(np.float32))
    a = ad.AnnData(X=sp.csr_matrix(X), obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]),
                   var=pd.DataFrame(index=[f"g{i}" for i in range(g)]))
    an.reduce_kernel(a, n_components=8, verbose=False)
    G = sp.random(n, n, 0.05, format="csr", random_state=0)
    a.obsp["actionet"] = sp.csr_matrix(G + G.T + sp.identity(n))
    return a


@pytest.fixture
def adata(base):
    return base.copy()


@pytest.mark.parametrize("storage", ["csr", "csc", "dense", "backed_csr", "backed_csc", "backed_dense"])
@pytest.mark.parametrize("method", ["diffusion", "pca"])
def test_batches_equal_one_call(adata, tmp_path, monkeypatch, storage, method):
    X = {"csr": adata.X.tocsr, "csc": adata.X.tocsc, "dense": adata.X.toarray}[storage.removeprefix("backed_")]()
    adata.X = X
    genes = [str(v) for v in adata.var_names[::-1]]
    monkeypatch.setattr(imputation, "_FEATURE_BATCH", len(genes))
    whole = an.impute_features(adata, genes, method=method)
    if storage.startswith("backed"):
        adata.write_h5ad(tmp_path / "x.h5ad")
        adata = ad.read_h5ad(tmp_path / "x.h5ad", backed="r")

    calls = []
    diffuse = imputation._core.compute_network_diffusion
    monkeypatch.setattr(imputation._core, "compute_network_diffusion",
                        lambda G, X0, *args: calls.append(X0.shape[1]) or diffuse(G, X0, *args))
    monkeypatch.setattr(imputation, "_FEATURE_BATCH", 64)
    batched = an.impute_features(adata, genes, method=method)
    if method == "diffusion":
        assert calls == [64, 64, 22]
    pd.testing.assert_frame_equal(batched, whole, rtol=1e-12, atol=1e-12)
    if storage.startswith("backed"):
        adata.file.close()

    # Each feature keeps its maximum.
    dense = X.toarray() if sp.issparse(X) else X
    np.testing.assert_allclose(batched.to_numpy().max(axis=0), dense[:, ::-1].max(axis=0), rtol=1e-12)


def test_a_feature_that_is_zero_everywhere(adata):
    X = adata.X.toarray()
    X[:, 3] = 0.0
    adata.X = sp.csr_matrix(X)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = an.impute_features(adata, ["g2", "g3"])
    assert (out["g3"] == 0).all() and out["g2"].max() > 0


def test_one_feature_as_a_string(adata):
    pd.testing.assert_frame_equal(an.impute_features(adata, "g12"), an.impute_features(adata, ["g12"]))


def test_invalid_arguments(adata):
    with pytest.raises(ValueError, match="Invalid method 'magic'"):
        an.impute_features(adata, ["g1"], method="magic")
    for alpha in (-0.1, 1.5, np.nan):
        with pytest.raises(ValueError, match=r"'alpha' must be in \[0, 1\]"):
            an.impute_features(adata, ["g1"], alpha=alpha)
    for call in (an.impute_features, lambda a, _, **kw: an.smooth_kernel(a, **kw)):
        with pytest.raises(ValueError, match="Invalid norm_method 'pagerank_symmetric'"):
            call(adata, ["g1"], norm_method="pagerank_symmetric")
    pd.testing.assert_frame_equal(an.impute_features(adata, ["g1"], norm_method=2),
                                  an.impute_features(adata, ["g1"], norm_method="pagerank_sym"))


def test_messages_use_the_progress_logger(adata, capsys, caplog):
    an.impute_features(adata, ["g1"])
    with caplog.at_level(logging.INFO, logger="actionet.progress"):
        an.impute_features(adata, ["g1"])
        assert "impute_features: method=diffusion" in caplog.text
        caplog.clear()
        capsys.readouterr()
        an.impute_features(adata, ["g1"], verbose=False)
    assert caplog.text == "" and capsys.readouterr().out == ""


def test_approximate_diffusion_keeps_the_scale(adata):
    """The difference documented in compute_network_diffusion."""
    scores = np.abs(np.random.default_rng(0).normal(size=(adata.n_obs, 2))) * [1.0, 50.0]
    approx, exact = (an.compute_network_diffusion(adata.obsp["actionet"], scores, approx=a, max_iter=60)
                     for a in (True, False))
    np.testing.assert_allclose(exact.sum(axis=0), 1.0, rtol=1e-6)
    np.testing.assert_allclose(approx.sum(axis=0), scores.sum(axis=0), rtol=1e-3)


@pytest.mark.parametrize("storage", ["csr", "csc", "dense"])
def test_plots_read_raw_expression_without_a_transpose(adata, storage):
    X = adata.X.toarray()
    adata.X = {"csr": adata.X.tocsr, "csc": adata.X.tocsc, "dense": adata.X.toarray}[storage]()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        out = _extract_expression(adata, ["g7", "g3"], None, None)
    np.testing.assert_array_equal(out.to_numpy(), X[:, [7, 3]])
    assert out.to_numpy().dtype == np.float32 and list(out.columns) == ["g7", "g3"]


@pytest.mark.parametrize("storage", ["csr", "csc", "dense"])
def test_backed_views_read_columns_impute_and_plot_profile(adata, tmp_path, storage):
    from actionet.io.matrix_source import MatrixSource, read_columns
    from actionet.visualization.feature_expression import _resolve_feature_profile

    adata.X = {"csr": adata.X.tocsr, "csc": adata.X.tocsc, "dense": adata.X.toarray}[storage]()
    path = tmp_path / f"view_{storage}.h5ad"
    adata.write_h5ad(path)
    backed = ad.read_h5ad(path, backed="r")
    try:
        row_sel = np.array([15, 2, 100, 7, 45, 80, 12, 60, 200, 1])
        col_sel = np.array([20, 5, 11, 3, 42, 0, 19])
        views = [
            ("rows", backed[row_sel, :], adata[row_sel, :].copy()),
            ("cols", backed[:, col_sel], adata[:, col_sel].copy()),
            ("both", backed[row_sel, col_sel], adata[row_sel, col_sel].copy()),
        ]
        for label, bk_view, mem_view in views:
            idx = np.array([4, 1, 2], dtype=np.int64)
            expected = mem_view.X[:, idx]
            expected_dense = expected.toarray() if sp.issparse(expected) else np.asarray(expected)
            for prefer_sparse in (False, True):
                got = read_columns(
                    MatrixSource(bk_view), idx, context=f"test_{label}", chunk_size=16, prefer_sparse=prefer_sparse
                )
                got_dense = got.toarray() if sp.issparse(got) else np.asarray(got)
                np.testing.assert_allclose(got_dense, expected_dense, rtol=1e-12, atol=1e-12)

            genes = [str(mem_view.var_names[i]) for i in idx]
            imp_bk = an.impute_features(bk_view, genes, method="diffusion", backed_chunk_size=16)
            imp_mem = an.impute_features(mem_view, genes, method="diffusion")
            pd.testing.assert_frame_equal(imp_bk, imp_mem, rtol=1e-10, atol=1e-10)

            prof_bk = _resolve_feature_profile(
                bk_view, genes, None, "none", 0.9, None, "actionet", False,
                "archetype_feat_profile", "H_merged", 1, 16, None,
            )
            prof_mem = _resolve_feature_profile(
                mem_view, genes, None, "none", 0.9, None, "actionet", False,
                "archetype_feat_profile", "H_merged", 1, 16, None,
            )
            pd.testing.assert_frame_equal(prof_bk, prof_mem, rtol=1e-12, atol=1e-12, check_dtype=False)

        # Empty row view must return 0 rows, not all rows.
        empty_view = backed[:0, col_sel]
        for prefer_sparse in (False, True):
            got_empty = read_columns(
                MatrixSource(empty_view), np.array([0, 2]), context="test_empty", prefer_sparse=prefer_sparse
            )
            assert got_empty.shape == (0, 2)

        # LazyTransform is not supported on backed views.
        lt = an.create_lazy_transform(backed, target_sum=1e4, backed_chunk_size=32)
        with pytest.raises(ValueError, match="not supported on backed AnnData views"):
            read_columns(MatrixSource(backed[row_sel, :]), np.array([0, 1]), context="test_lt", lazy_transform=lt)
    finally:
        backed.file.close()


@pytest.mark.parametrize("layer_kind", ["sparse", "dense"])
def test_backed_inmemory_layer_read_columns_and_impute(adata, tmp_path, layer_kind):
    from actionet.io.matrix_source import MatrixSource, read_columns

    path = tmp_path / f"inmem_layer_{layer_kind}.h5ad"
    adata.write_h5ad(path)
    backed = ad.read_h5ad(path, backed="r+")
    try:
        alt_dense = adata.X.toarray() * 3.0 + 0.5
        alt = sp.csr_matrix(alt_dense) if layer_kind == "sparse" else alt_dense
        backed.layers["inmem"] = alt

        idx = np.array([7, 3, 12], dtype=np.int64)
        got = read_columns(MatrixSource(backed, layer="inmem"), idx, context="test_inmem")
        got_dense = got.toarray() if sp.issparse(got) else np.asarray(got)
        np.testing.assert_allclose(got_dense, alt_dense[:, idx], rtol=1e-12, atol=1e-12)

        # View of a backed AnnData with an in-memory layer also slices the in-memory layer.
        rows = np.array([4, 1, 9, 20])
        cols = np.array([12, 3, 7, 1])
        view = backed[rows, cols]
        got_view = read_columns(MatrixSource(view, layer="inmem"), np.array([2, 0]), context="test_inmem_view")
        got_view_dense = got_view.toarray() if sp.issparse(got_view) else np.asarray(got_view)
        np.testing.assert_allclose(got_view_dense, alt_dense[np.ix_(rows, [7, 12])], rtol=1e-12, atol=1e-12)

        # impute_features and _extract_expression read the in-memory layer cleanly.
        genes = ["g7", "g3"]
        expr = _extract_expression(backed, genes, None, "inmem")
        np.testing.assert_allclose(expr.to_numpy(), alt_dense[:, [7, 3]], rtol=1e-12, atol=1e-12)

        mem = adata.copy()
        mem.layers["inmem"] = alt
        pd.testing.assert_frame_equal(
            an.impute_features(backed, genes, layer="inmem"),
            an.impute_features(mem, genes, layer="inmem"),
            rtol=1e-12, atol=1e-12,
        )
    finally:
        backed.file.close()


def test_plot_feature_expression_none_validates_lazy_transform(adata, tmp_path):
    from actionet.visualization import plot_feature_expression

    path = tmp_path / "lt_plot.h5ad"
    adata.layers["logcounts"] = adata.X.copy()
    adata.write_h5ad(path)
    backed = ad.read_h5ad(path, backed="r")
    try:
        lt = an.create_lazy_transform(backed, target_sum=1e4, backed_chunk_size=64)
        with pytest.raises(ValueError, match=r"restricted to \.X"):
            plot_feature_expression(backed, ["g1"], method="none", layer="logcounts", lazy_transform=lt)
        with pytest.raises(ValueError, match="only for backed AnnData"):
            plot_feature_expression(adata, ["g1"], method="none", lazy_transform=lt)
        with pytest.raises(TypeError, match="LazyTransform"):
            plot_feature_expression(backed, ["g1"], method="none", lazy_transform="not_a_transform")
    finally:
        backed.file.close()


def test_integer_features_use_in_plot_and_impute(adata, monkeypatch):
    import actionet.visualization.feature_expression as fe

    adata.var["entrez"] = np.arange(1000, 1000 + adata.n_vars, dtype=np.int64)
    nullable = pd.array([1000 + i for i in range(adata.n_vars)], dtype="Int64")
    nullable[0] = pd.NA
    adata.var["entrez_na"] = nullable

    resolve_calls = 0
    orig_resolve = fe.resolve_feature_space

    def counted_resolve(*args, **kwargs):
        nonlocal resolve_calls
        resolve_calls += 1
        return orig_resolve(*args, **kwargs)

    seen_threads = []
    orig_read = fe.read_columns

    def spy_read(*args, **kwargs):
        seen_threads.append(kwargs.get("n_threads"))
        return orig_read(*args, **kwargs)

    monkeypatch.setattr(fe, "resolve_feature_space", counted_resolve)
    monkeypatch.setattr(fe, "read_columns", spy_read)

    prof = fe._resolve_feature_profile(
        adata, ["1005", "1002"], "entrez", "none", 0.9, None, "actionet", False,
        "archetype_feat_profile", "H_merged", 3, 64, None,
    )
    assert resolve_calls == 1
    assert seen_threads == [3]
    assert list(prof.columns) == ["1005", "1002"]
    np.testing.assert_array_equal(prof.to_numpy(), adata.X.toarray()[:, [5, 2]])

    # Raw integer feature requests and nullable Int64 features_use also work consistently.
    prof_int = fe._resolve_feature_profile(
        adata, [1005, 1002], "entrez_na", "none", 0.9, None, "actionet", True,
        "archetype_feat_profile", "H_merged", 1, 64, None,
    )
    assert list(prof_int.columns) == ["1002", "1005"]
    np.testing.assert_array_equal(prof_int.to_numpy(), adata.X.toarray()[:, [2, 5]])

    # Missing-feature error message names adata.var['<features_use>'] when set.
    with pytest.raises(ValueError, match=r"adata\.var\['entrez'\]"):
        an.impute_features(adata, ["999999"], features_use="entrez")
    with pytest.raises(ValueError, match=r"adata\.var_names"):
        an.impute_features(adata, ["no_such_gene"])


@pytest.mark.parametrize("storage", ["csr", "csc", "backed_csr"])
def test_pca_imputation_zero_and_negative_sparse_columns(adata, tmp_path, storage):
    X = adata.X.toarray().astype(np.float64)
    X[:, 0] = 0.0                                  # all-zero column
    X[:, 1] = np.where(np.arange(X.shape[0]) % 2 == 0, -2.0, 0.0)  # negative + implicit zeros
    X[:, 2] = -1.5                                 # all-negative column

    mem_dense = adata.copy()
    mem_dense.X = X
    an.reduce_kernel(mem_dense, n_components=8, svd_algorithm="lanczos", verbose=False)
    ref = an.impute_features(mem_dense, ["g0", "g1", "g2", "g5"], method="pca")

    work = mem_dense.copy()
    work.X = sp.csc_matrix(X) if storage == "csc" else sp.csr_matrix(X)
    if storage == "backed_csr":
        path = tmp_path / "pca_neg.h5ad"
        work.write_h5ad(path)
        work = ad.read_h5ad(path, backed="r")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            out = an.impute_features(work, ["g0", "g1", "g2", "g5"], method="pca", backed_chunk_size=64)
    finally:
        if storage == "backed_csr":
            work.file.close()

    pd.testing.assert_frame_equal(out, ref, rtol=1e-11, atol=1e-11)
    assert (out["g0"] == 0).all()


def test_norm_method_to_int_validation_and_diffusion_alignment(adata):
    from actionet.tools.anndata import norm_method_to_int

    assert norm_method_to_int("pagerank") == 0
    assert norm_method_to_int("pagerank_sym") == 2
    assert norm_method_to_int(0) == 0
    assert norm_method_to_int(1) == 1
    assert norm_method_to_int(2) == 2
    assert norm_method_to_int(np.int64(2)) == 2

    for bad in (True, False, np.bool_(True), 0.0, 1.0, 2.5, -1, 3, 99, None, "bad"):
        with pytest.raises(ValueError, match="Invalid norm_method"):
            norm_method_to_int(bad)

    scores = np.random.default_rng(0).random((adata.n_obs, 2))
    G = adata.obsp["actionet"]
    np.testing.assert_array_equal(
        an.compute_network_diffusion(G, scores, norm_method=2),
        an.compute_network_diffusion(G, scores, norm_method="pagerank_sym"),
    )
    for bad in (True, 1.5, 99):
        with pytest.raises(ValueError, match="Invalid norm_method"):
            an.compute_network_diffusion(G, scores, norm_method=bad)

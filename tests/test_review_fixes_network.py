"""Fixes of the docs review in the kernel reduction, the SVD and the network functions.

reduce_kernel_from_svd names itself and `svd_result` in its messages, and checks the shapes of
the SVD before the C++ core does. The rest checks what the docstrings now say.
"""

import typing
import warnings

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

import actionet as an

N_OBS, N_VARS, K = 80, 30, 5


def _adata(seed=0):
    rng = np.random.default_rng(seed)
    X = sp.csr_matrix(np.log1p(rng.poisson(1.0, (N_OBS, N_VARS))).astype(np.float64))
    adata = ad.AnnData(X)
    an.reduce_kernel(adata, n_components=K, verbose=False)
    G = sp.random(N_OBS, N_OBS, density=0.2, random_state=seed, format="csr")
    adata.obsp["actionet"] = (G + G.T).tocsr()
    return adata


@pytest.fixture
def open_backed(tmp_path):
    path, opened = tmp_path / "a.h5ad", []
    _adata().write_h5ad(path)

    def _open(mode="r+"):
        opened.append(ad.read_h5ad(path, backed=mode))
        return opened[-1]

    yield _open
    for adata in opened:
        adata.file.close()


def _svd(adata):
    return an.run_svd(adata, n_components=K, verbose=False)


# reduce_kernel_from_svd and precomputed_svd: messages -------------------------------------------


def test_reduce_kernel_from_svd_warning_names_it_and_svd_result():
    adata = _adata()
    with pytest.warns(UserWarning) as caught:
        an.reduce_kernel_from_svd(adata, _svd(adata), verbose=False)
    (message,) = [str(w.message) for w in caught]
    assert message.startswith("reduce_kernel_from_svd: with `svd_result`")
    assert "last component is unreliable" in message
    assert "Call reduce_kernel without `precomputed_svd`" in message


def test_reduce_kernel_warning_still_names_precomputed_svd():
    adata = _adata()
    svd = _svd(adata)
    # After reduce_kernel_from_svd, including one that failed, reduce_kernel names itself again.
    with pytest.raises(ValueError):
        an.reduce_kernel_from_svd(adata, svd, layer="nope", verbose=False)
    with pytest.warns(UserWarning) as caught:
        an.reduce_kernel(adata, precomputed_svd=svd, verbose=False)
    (message,) = [str(w.message) for w in caught]
    assert message.startswith("reduce_kernel: with `precomputed_svd`")
    assert "Omit `precomputed_svd` to solve for the kernel directly." in message


def _svd_of_shape(n_obs, n_vars):
    # Only the shapes are read before these errors.
    return {"u": np.ones((n_obs, K)), "d": np.ones(K), "v": np.ones((n_vars, K))}


def test_reduce_kernel_from_svd_errors_name_it(open_backed):
    adata = open_backed()
    with pytest.raises(ValueError, match="^reduce_kernel_from_svd: backed AnnData views"):
        an.reduce_kernel_from_svd(adata[:40], _svd_of_shape(40, N_VARS), verbose=False)
    with pytest.raises(ValueError, match=r"^reduce_kernel_from_svd\(inplace=False\)"):
        an.reduce_kernel_from_svd(adata, _svd_of_shape(N_OBS, N_VARS), inplace=False, verbose=False)


# reduce_kernel_from_svd and precomputed_svd: shapes ---------------------------------------------


def _bad_svds(svd):
    u, d, v = svd["u"], svd["d"], svd["v"]
    return {
        "fewer cells": {"u": u[:50], "d": d, "v": v},
        "fewer genes": {"u": u, "d": d, "v": v[:10]},
        "fewer values": {"u": u, "d": d[:3], "v": v},
        "transposed u": {"u": u.T, "d": d, "v": v},
        "diagonal d": {"u": u, "d": np.diag(d), "v": v},
    }


@pytest.mark.parametrize(
    "case", ["fewer cells", "fewer genes", "fewer values", "transposed u", "diagonal d"]
)
def test_a_wrong_svd_result_raises_value_error_with_the_shapes(case):
    adata = _adata()
    bad = _bad_svds(_svd(adata))[case]
    expected = f"matrix of {N_OBS} cells x {N_VARS} genes"
    with pytest.raises(ValueError, match=rf"^`svd_result` does not fit the {expected}") as info:
        an.reduce_kernel_from_svd(adata, bad, verbose=False)
    for name in ("u", "d", "v"):
        assert str(np.shape(bad[name])) in str(info.value)
    with pytest.raises(ValueError, match=rf"^`precomputed_svd` does not fit the {expected}"):
        an.reduce_kernel(adata, precomputed_svd=bad, verbose=False)
    # Nothing was computed, so nothing is left behind.
    assert "action_reduction_params" in adata.uns
    assert not adata.uns["action_reduction_params"]["used_precomputed_svd"]


@pytest.mark.parametrize("form", ["vector", "column", "row"])
def test_singular_values_as_a_row_or_column_are_accepted(form):
    adata = _adata()
    svd = _svd(adata)
    d = {"vector": svd["d"], "column": svd["d"][:, None], "row": svd["d"][None, :]}[form]
    with pytest.warns(UserWarning, match="last component is unreliable"):
        an.reduce_kernel_from_svd(adata, {**svd, "d": d}, key_added="pre", verbose=False)
    assert adata.obsm["pre"].shape == (N_OBS, K)


def test_a_missing_array_names_the_argument():
    adata = _adata()
    svd = _svd(adata)
    with pytest.raises(ValueError, match=r"^`svd_result` lacks 'v'"):
        an.reduce_kernel_from_svd(adata, {"u": svd["u"], "d": svd["d"]}, verbose=False)
    with pytest.raises(ValueError, match=r"^`precomputed_svd` lacks 'u', 'd'"):
        an.reduce_kernel(adata, precomputed_svd={"v": svd["v"]}, verbose=False)


# What the docstrings say ------------------------------------------------------------------------


def test_reduce_kernel_centering_shapes():
    adata = _adata()
    assert adata.varm["action_A"].shape == (N_VARS, 2)
    assert adata.obsm["action_B"].shape == (N_OBS, 2)


def test_smooth_kernel_alpha_zero_gives_the_uncentered_factors():
    adata = _adata()
    raw = an.smooth_kernel(adata, alpha=0.0, return_raw=True)
    svd = raw["SVD_out"]
    np.testing.assert_allclose(raw["H"], svd["v"] * svd["d"], rtol=1e-12, atol=1e-12)
    assert not np.allclose(raw["H"], adata.obsm["action"])


@pytest.mark.parametrize("alpha", [-0.1, 1.5])
def test_smooth_kernel_alpha_outside_the_unit_interval_raises(alpha):
    with pytest.raises(ValueError, match="'alpha' must be in"):
        an.smooth_kernel(_adata(), alpha=alpha)


def test_smooth_kernel_refuses_backed_views(open_backed):
    with pytest.raises(ValueError, match="^smooth_kernel: backed AnnData views are not supported"):
        an.smooth_kernel(open_backed()[:40])


def test_smooth_kernel_refuses_read_only_files_unless_return_raw(open_backed):
    adata = open_backed("r")
    with pytest.raises(ValueError, match="^smooth_kernel: the backed AnnData was opened read-only"):
        an.smooth_kernel(adata)
    assert "action_smoothed" not in adata.obsm
    # Nothing is stored with return_raw.
    raw = an.smooth_kernel(adata, return_raw=True)
    assert raw["H"].shape == (N_OBS, K)


@pytest.mark.parametrize(
    "options",
    [
        {"algorithm": "nope"},
        {"distance_metric": "nope"},
        {"density": -1.0},
        {"M": 1},
        {"algorithm": "knn", "k": -1},
    ],
)
def test_build_network_bad_options_raise_value_error(options):
    adata = _adata()
    adata.obsm["H_stacked"] = np.random.default_rng(0).random((N_OBS, 4))
    with pytest.raises(ValueError):
        an.build_network(adata, verbose=False, **options)


def test_compute_network_diffusion_takes_sparse_scores():
    adata = _adata()
    scores = np.random.default_rng(1).random((N_OBS, 3))
    dense = an.compute_network_diffusion(adata, scores, return_raw=True)
    for sparse in (sp.csr_matrix(scores), sp.csr_array(scores)):
        np.testing.assert_array_equal(an.compute_network_diffusion(adata, sparse, return_raw=True), dense)
    hints = typing.get_type_hints(an.compute_network_diffusion)
    assert sp.spmatrix in typing.get_args(hints["scores"])


def test_objective_function_case_is_ignored():
    adata = _adata()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        labels = {
            name: an.cluster_network(adata, objective_function=name, resolution_parameter=0.05,
                                     return_raw=True)
            for name in ("CPM", "cpm", "Cpm")
        }
    np.testing.assert_array_equal(labels["CPM"], labels["cpm"])
    np.testing.assert_array_equal(labels["CPM"], labels["Cpm"])

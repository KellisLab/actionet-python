"""``reduce_kernel`` metadata, messages and argument checks (P4.8)."""

import logging

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

import actionet as an


@pytest.fixture
def adata():
    rng = np.random.default_rng(0)
    X = sp.csr_matrix(np.log1p(rng.poisson(0.8, size=(60, 40)).astype(np.float64)))
    return ad.AnnData(X=X, layers={"scaled": X * 2.0})


def test_params_record_resolved_components_and_layer(adata):
    an.reduce_kernel(adata, n_components=5, verbose=False)
    params = adata.uns["action_reduction_params"]
    assert (params["n_components"], params["n_components_resolved"]) == (5, 5)
    assert params["layer"] is None
    assert params["svd_backend_requested"] == params["svd_backend_resolved"] == "cpu"
    assert (params["max_iter"], params["seed"]) == (0, 0)

    an.reduce_kernel(adata, n_components=5, layer="scaled", key_added="s", verbose=False)
    assert adata.uns["s_reduction_params"]["layer"] == "scaled"


def test_clamped_components_are_recorded(adata):
    an.reduce_kernel(adata, n_components=100, verbose=False)
    params = adata.uns["action_reduction_params"]
    assert params["n_components"] == 100
    assert params["n_components_resolved"] == adata.obsm["action"].shape[1] < 40


@pytest.mark.parametrize("dense", [False, True])
def test_algorithm_message_uses_the_logger(adata, dense, caplog, capfd):
    if dense:
        adata.X = adata.X.toarray()
    with caplog.at_level(logging.INFO, logger="actionet"):
        an.reduce_kernel(adata, n_components=5, verbose=True)
    assert f"Auto-selected {'Halko' if dense else 'Lanczos'}" in caplog.text
    assert "Auto-selected" not in capfd.readouterr().out

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="actionet"):
        an.reduce_kernel(adata, n_components=5, verbose=False)
    assert not caplog.records


def test_no_algorithm_message_for_a_precomputed_svd(adata, caplog):
    svd = an.run_svd(adata.X, n_components=5, verbose=False)
    with caplog.at_level(logging.INFO, logger="actionet"):
        an.reduce_kernel(adata, precomputed_svd=svd, verbose=True)
    assert not caplog.records
    params = adata.uns["action_reduction_params"]
    assert params["svd_algorithm"] is None and params["svd_algorithm_name"] == "none"
    assert params["n_components_resolved"] == 5
    assert "seed" not in params and "max_iter" not in params


def test_backed_copy_is_rejected_before_any_work(adata, tmp_path):
    path = tmp_path / "x.h5ad"
    adata.write_h5ad(path)
    backed = ad.read_h5ad(path, backed="r+")
    with pytest.raises(ValueError, match="to_memory"):
        an.reduce_kernel(backed, n_components=5, inplace=False, verbose=False)
    assert "action" not in backed.obsm
    backed.file.close()

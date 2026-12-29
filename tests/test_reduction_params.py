"""``uns`` slots of reduction parameters: naming, old files, and ``run_action``'s migration.

A reduction's record (``sigma``, solver settings) lives in
``uns["<key>_reduction_params"]``. Files from earlier versions and from
``actionet-r`` have it in ``uns["<key>_params"]``, and ``uns["action_params"]``
now belongs to ``run_action``.
"""

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

import actionet as an
from actionet._reduction_params import load_reduction_params, reduction_params_key

N_COMPONENTS = 6
BATCH_KEY = "batch"


def _raw_adata():
    rng = np.random.default_rng(3)
    programs = rng.gamma(0.4, size=(4, 60))
    weights = rng.dirichlet(np.full(4, 0.3), size=90)
    X = rng.poisson(20 * weights @ programs).astype(np.float64)
    a = ad.AnnData(sp.csr_matrix(X))
    a.var_names = [f"g{i}" for i in range(a.n_vars)]
    a.obs[BATCH_KEY] = [f"b{i % 3}" for i in range(a.n_obs)]
    an.normalize_anndata(a)
    return a


@pytest.fixture(scope="module")
def reduced():
    a = _raw_adata()
    an.reduce_kernel(a, n_components=N_COMPONENTS, svd_algorithm="lanczos", verbose=False)
    an.run_action(a, k_max=5, n_threads=1)
    an.build_network(a, n_threads=1)
    return a


def _to_old_layout(a):
    """``a`` as an earlier version (or R) left it after the reduction."""
    a.uns["action_params"] = dict(a.uns.pop("action_reduction_params"))
    return a


def _storage(a, backed, tmp_path):
    if not backed:
        return a
    path = tmp_path / "a.h5ad"
    a.write_h5ad(path)
    return ad.read_h5ad(path, backed="r+")


def _sigma(a, key):
    return np.asarray(a.uns[f"{key}_reduction_params"]["sigma"], dtype=float).ravel()


@pytest.fixture(params=[False, True], ids=["memory", "backed"])
def backed(request):
    return request.param


def test_writers_use_the_new_slot(reduced):
    a = reduced.copy()
    an.correct_batch_effect(a, batch_key=BATCH_KEY)
    an.correct_basal_expression(a, ["g1", "g2"])
    for key in ("action", "action_corrected", "action_basal_corrected"):
        assert _sigma(a, key).shape == (N_COMPONENTS,)
    assert not {"action_corrected_params", "action_basal_corrected_params"} & set(a.uns)
    assert "sigma" not in a.uns.get("action_params", {})


def test_reduce_action_correct_smooth(reduced, backed, tmp_path):
    a = _storage(reduced.copy(), backed, tmp_path)
    sigma = _sigma(a, "action")
    an.run_action(a, k_max=4, n_threads=1)
    np.testing.assert_array_equal(_sigma(a, "action"), sigma)
    an.correct_batch_effect(a, batch_key=BATCH_KEY, svd_algorithm="lanczos")
    an.correct_basal_expression(a, ["g1", "g2"], svd_algorithm="lanczos")
    an.smooth_kernel(a, n_threads=1)
    an.smooth_kernel(a, reduction_key="action_corrected", key_added="corrected_smoothed", n_threads=1)
    assert a.obsm["action_smoothed"].shape == a.obsm["corrected_smoothed"].shape == (a.n_obs, N_COMPONENTS)


@pytest.mark.parametrize("run_action_first", [False, True])
def test_old_slot_is_read_and_migrated(reduced, backed, run_action_first, tmp_path):
    reference = reduced.copy()
    an.correct_batch_effect(reference, batch_key=BATCH_KEY, svd_algorithm="lanczos")
    an.smooth_kernel(reference, n_threads=1)

    a = _storage(_to_old_layout(reduced.copy()), backed, tmp_path)
    sigma = np.asarray(a.uns["action_params"]["sigma"]).ravel()
    if run_action_first:
        an.run_action(a, k_max=4, n_threads=1)
        np.testing.assert_array_equal(_sigma(a, "action"), sigma)
        if backed:
            path = a.filename
            a.file.close()
            on_disk = ad.read_h5ad(path)
            np.testing.assert_array_equal(_sigma(on_disk, "action"), sigma)
            a = ad.read_h5ad(path, backed="r+")

    an.correct_batch_effect(a, batch_key=BATCH_KEY, svd_algorithm="lanczos")
    an.smooth_kernel(a, n_threads=1)
    np.testing.assert_allclose(_sigma(a, "action_corrected"), _sigma(reference, "action_corrected"), rtol=1e-8)
    np.testing.assert_allclose(a.obsm["action_smoothed"], reference.obsm["action_smoothed"], rtol=1e-8, atol=1e-10)


def test_migration_keeps_a_newer_record(reduced):
    a = reduced.copy()
    sigma = _sigma(a, "action")
    a.uns["action_params"] = {"sigma": np.zeros(N_COMPONENTS)}
    an.run_action(a, k_max=4, n_threads=1)
    np.testing.assert_array_equal(_sigma(a, "action"), sigma)


def test_missing_record_names_the_new_slot(reduced):
    a = reduced.copy()
    del a.uns["action_reduction_params"]
    a.uns["action_params"] = {"k_min": 2}  # run_action's record, not a reduction's
    with pytest.raises(ValueError, match="action_reduction_params"):
        load_reduction_params(a, "action")
    with pytest.raises(ValueError, match="Run reduce_kernel first"):
        an.correct_batch_effect(a, batch_key=BATCH_KEY)
    with pytest.raises(ValueError, match="Run reduce_kernel first"):
        an.smooth_kernel(a)
    assert reduction_params_key("x") == "x_reduction_params"

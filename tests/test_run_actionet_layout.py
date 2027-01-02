"""The layout arguments of run_actionet: the default epochs, and checks before step 1."""

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

import actionet as an
from actionet import pipeline


@pytest.fixture
def pipeline_input():
    rng = np.random.default_rng(6)
    adata = ad.AnnData(np.zeros((150, 1), dtype=np.float32))
    adata.obsm["action"] = rng.normal(size=(150, 6)) + 3 * (np.arange(150) % 3 == 0)[:, None]
    adata.obsm["init1"] = rng.normal(size=(150, 1))
    adata.obsm["init3"] = np.where(rng.random((150, 3)) < 0.7, rng.normal(size=(150, 3)), 0.0)
    for name, column in (("nan_x", 0), ("nan_z", 2)):
        adata.obsm[name] = adata.obsm["init3"].copy()
        adata.obsm[name][4, column] = np.nan
    adata.obsm["inf_sparse"] = sp.csr_matrix(np.where(np.isnan(adata.obsm["nan_x"]), np.inf, adata.obsm["nan_x"]))
    return adata


def _recorded_epochs(monkeypatch, adata, **kwargs):
    """The `n_epochs` that run_actionet passes to its 2D and 3D layouts."""
    recorded = {}
    original = pipeline.layout_network

    def recording(adata_, **layout_kwargs):
        recorded[layout_kwargs["n_components"]] = layout_kwargs["n_epochs"]
        return original(adata_, **layout_kwargs)

    monkeypatch.setattr(pipeline, "layout_network", recording)
    an.run_actionet(adata, k_max=4, n_threads=1, verbose=False, **kwargs)
    return recorded


def test_default_layout_epochs(monkeypatch, pipeline_input):
    assert _recorded_epochs(monkeypatch, pipeline_input) == {2: 200, 3: 100}
    assert pipeline_input.uns["umap_2d_actionet_params"]["n_epochs"] == 200
    assert pipeline_input.uns["umap_3d_actionet_params"]["n_epochs"] == 100


@pytest.mark.parametrize("epochs, expected", [(1, {2: 1, 3: 1}), (7, {2: 7, 3: 3}), (0, {2: 0, 3: 0})])
def test_the_3d_layout_gets_half_the_epochs_and_at_least_one(monkeypatch, pipeline_input, epochs, expected):
    recorded = _recorded_epochs(monkeypatch, pipeline_input, layout_epochs=epochs)
    assert recorded == expected


def test_uppercase_layout_method_names_the_layouts_in_lowercase(pipeline_input):
    an.run_actionet(pipeline_input, k_max=4, layout_method="TUMAP", layout_epochs=4, n_threads=1, verbose=False)
    assert "tumap_2d_actionet" in pipeline_input.obsm
    assert "tumap_3d_actionet" in pipeline_input.obsm


def test_layout_engine_is_not_an_argument(pipeline_input):
    with pytest.raises(TypeError, match="layout_engine"):
        an.run_actionet(pipeline_input, k_max=4, verbose=False, layout_engine="actionet")


@pytest.mark.parametrize(
    "options, message, error",
    [
        ({"layout_method": "nope"}, "layout_method", ValueError),
        ({"layout_method": "leopold"}, "layout_method", ValueError),
        ({"layout_epochs": -1}, "layout_epochs", ValueError),
        ({"layout_epochs": 70000}, "n_epochs", ValueError),
        ({"layout_min_dist": 3.0}, "min_dist", ValueError),
        ({"layout_min_dist": -1.0}, "min_dist", ValueError),
        ({"layout_spread": 0.0}, "spread", ValueError),
        ({"seed": 1.5}, "seed", TypeError),
        ({"seed": 2**64}, "seed", ValueError),
        ({"layout_init_key": "missing"}, "not found", ValueError),
        ({"layout_init_key": "init1"}, "at least 2 columns", ValueError),
        ({"layout_init_key": "nan_x"}, "must be finite", ValueError),
        ({"layout_init_key": "nan_z"}, "must be finite", ValueError),
        ({"layout_init_key": "inf_sparse"}, "must be finite", ValueError),
    ],
)
def test_bad_layout_arguments_raise_before_the_first_step(monkeypatch, pipeline_input, options, message, error):
    def step_1(*args, **kwargs):
        raise AssertionError("step 1 started")

    monkeypatch.setattr(pipeline, "run_action", step_1)
    before = set(pipeline_input.obsm) | set(pipeline_input.uns)
    with pytest.raises(error, match=message):
        an.run_actionet(pipeline_input, k_max=4, verbose=False, **options)
    assert set(pipeline_input.obsm) | set(pipeline_input.uns) == before


def test_a_third_column_that_no_layout_reads_is_not_checked(pipeline_input):
    an.run_actionet(pipeline_input, k_max=4, layout_init_key="nan_z", layout_3d=False, layout_epochs=4, n_threads=1,
                    verbose=False)
    assert np.isfinite(pipeline_input.obsm["umap_2d_actionet"]).all()


@pytest.mark.parametrize("make", [sp.csr_matrix, sp.csc_matrix, sp.csr_array])
def test_sparse_initial_coordinates_give_the_layouts_of_dense_ones(pipeline_input, make):
    sparse = pipeline_input.copy()
    sparse.obsm["init3"] = make(sparse.obsm["init3"])
    for adata in (pipeline_input, sparse):
        an.run_actionet(adata, k_max=4, layout_init_key="init3", layout_epochs=6, n_threads=1, verbose=False)
    for key in ("umap_2d_actionet", "umap_3d_actionet", "colors_actionet"):
        np.testing.assert_array_equal(sparse.obsm[key], pipeline_input.obsm[key])

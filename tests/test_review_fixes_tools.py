"""Fixes from the docstring review of `actionet.tools`: early refusals, stale columns, checks."""

from __future__ import annotations

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import actionet as an
import actionet.tools._batch_design as batch_design
import actionet.tools.guide_calling as gc


def _adata():
    rng = np.random.default_rng(0)
    batch = np.arange(120) % 4
    rate = rng.gamma(1.0, 1.0, size=(4, 40))[batch] + 0.3
    adata = ad.AnnData(
        X=sp.csr_matrix(np.log1p(rng.poisson(rate).astype(float))),
        obs=pd.DataFrame(
            {
                "batch": pd.Categorical([f"b{i}" for i in batch]),
                "cluster": pd.Categorical(np.where(np.arange(120) < 60, "x", "y")),
            },
            index=[f"c{i}" for i in range(120)],
        ),
        var=pd.DataFrame(index=[f"g{i}" for i in range(40)]),
    )
    an.reduce_kernel(adata, n_components=5, verbose=False)
    return adata


@pytest.fixture
def adata():
    return _adata()


@pytest.fixture
def open_backed(adata, tmp_path):
    path, opened = tmp_path / "x.h5ad", []
    adata.write_h5ad(path)

    def _open(mode="r+"):
        opened.append(ad.read_h5ad(path, backed=mode))
        return opened[-1]

    _open.path = path
    yield _open
    for backed in opened:
        if backed.file.is_open:
            backed.file.close()


def _fail(*args, **kwargs):
    raise AssertionError("the computation started")


# estimate_batch_groups and build_batch_design with key_added -----------------------------------

STORES = {
    "estimate_batch_groups": lambda a: an.estimate_batch_groups(a, k=10, key_added="g"),
    "build_batch_design": lambda a: an.build_batch_design(
        a, "batch", groups="cluster", key_added="g"
    ),
}


@pytest.fixture
def no_computation(monkeypatch):
    monkeypatch.setattr("actionet.network.build._build_network_matrix", _fail)
    monkeypatch.setattr(batch_design, "_batch_design", _fail)


@pytest.mark.parametrize("name", STORES)
def test_key_added_on_a_read_only_file_is_refused_before_computing(
    name, open_backed, no_computation
):
    with pytest.raises(ValueError, match=rf"{name}: the backed AnnData was opened read-only"):
        STORES[name](open_backed("r"))


@pytest.mark.parametrize("name", STORES)
def test_key_added_on_a_backed_view_is_refused_before_computing(name, open_backed, no_computation):
    with pytest.raises(ValueError, match=rf"{name}: backed AnnData views are not supported"):
        STORES[name](open_backed()[:60])


def test_read_only_file_works_without_key_added_or_with_auto_persist_off(open_backed):
    adata = open_backed("r")
    labels = an.estimate_batch_groups(adata, k=10)
    design = an.build_batch_design(adata, "batch", groups="cluster")
    assert labels.shape == (120,) and design.shape == (120, 4)

    an.set_auto_persist(adata, False)
    an.estimate_batch_groups(adata, k=10, key_added="g")
    an.build_batch_design(adata, "batch", groups="cluster", key_added="h")
    np.testing.assert_array_equal(adata.obs["g"].to_numpy(), labels)
    assert "h" in adata.obs


# The groups column of a grouped correction ------------------------------------------------------


def test_basal_correction_deletes_the_groups_of_a_grouped_correction(adata):
    an.correct_batch_effect(adata, batch_key="batch", groups="cluster", verbose=False)
    assert "action_corrected_groups" in adata.obs

    copy = an.correct_basal_expression(
        adata, ["g1", "g2"], corrected_key="action_corrected", inplace=False, verbose=False
    )
    assert "action_corrected_groups" not in copy.obs
    assert "action_corrected_groups" in adata.obs

    an.correct_basal_expression(adata, ["g1", "g2"], corrected_key="other", verbose=False)
    assert "action_corrected_groups" in adata.obs
    an.correct_basal_expression(
        adata, ["g1", "g2"], corrected_key="action_corrected", verbose=False
    )
    assert "action_corrected_groups" not in adata.obs


def test_basal_correction_deletes_the_groups_from_the_file(open_backed):
    backed = open_backed()
    an.correct_batch_effect(backed, batch_key="batch", groups="cluster", verbose=False)
    backed.file.close()
    assert "action_corrected_groups" in ad.read_h5ad(open_backed.path).obs

    backed = open_backed()
    an.correct_basal_expression(
        backed, ["g1", "g2"], corrected_key="action_corrected", verbose=False
    )
    backed.file.close()
    assert "action_corrected_groups" not in ad.read_h5ad(open_backed.path).obs


def test_auto_groups_key_holds_the_estimated_groups(adata):
    expected = an.estimate_batch_groups(adata, k=10, random_state=1)
    group_kwargs = {"k": 10, "random_state": 1, "key_added": "estimated"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the groups of this data follow the batches
        an.correct_batch_effect(
            adata, batch_key="batch", groups="auto", group_kwargs=group_kwargs, max_batch_frac=None,
            verbose=False,
        )
    np.testing.assert_array_equal(adata.obs["estimated"].to_numpy(), expected)


def test_batch_confounding_needs_more_than_one_group(adata):
    params = "action_corrected_reduction_params"
    an.correct_batch_effect(adata, batch_key="batch", strata_key="cluster", verbose=False)
    assert "batch_confounding" not in adata.uns[params]["grouped_design"]

    an.correct_batch_effect(adata, batch_key="batch", groups="cluster", verbose=False)
    confounding = adata.uns[params]["grouped_design"]["batch_confounding"]
    assert set(confounding) == {
        "dominated_cell_frac", "batch_entropy_ratio", "effective_max_batch_frac"
    }


# guide_call_gmm validates its options before the fit -------------------------------------------


@pytest.fixture
def guides():
    rng = np.random.default_rng(0)
    X = sp.random(200, 6, density=0.3, random_state=0, format="csr") * 50
    thresholds = rng.random(6) * 5
    return X, thresholds


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"method": "bad"}, "method must be one of"),
        ({"bg_quantile": 1.5}, r"bg_quantile must be in \(0, 1\)"),
        ({"fg_quantile": 0.0}, r"fg_quantile must be in \(0, 1\)"),
        ({"threshold_scale": "bad"}, "threshold_scale must be"),
    ],
)
@pytest.mark.parametrize("explicit", [False, True])
def test_guide_call_checks_options_before_the_fit(guides, monkeypatch, kwargs, message, explicit):
    X, thresholds = guides
    monkeypatch.setattr(gc, "_resolve_input", _fail)
    if explicit:
        kwargs = {
            **kwargs, "background_thresholds": thresholds, "foreground_thresholds": thresholds
        }
    with pytest.raises(ValueError, match=message):
        an.guide_call_gmm(X, **kwargs)


def test_guide_call_checks_quantiles_only_for_the_quantile_method(guides):
    X, thresholds = guides
    out = an.guide_call_gmm(
        X, method="valley", bg_quantile=1.5, background_thresholds=thresholds,
        foreground_thresholds=thresholds,
    )
    assert out["metadata"]["fit_performed"] is False


# anndata_to_matrix(transpose=True) --------------------------------------------------------------


@pytest.mark.parametrize("dense", [False, True])
def test_transpose_of_a_backed_x_raises(tmp_path, dense):
    X = np.random.default_rng(0).poisson(1.0, (30, 8)).astype(np.float32)
    adata = ad.AnnData(X if dense else sp.csr_matrix(X))
    adata.layers["counts"] = adata.X.copy()
    adata.write_h5ad(tmp_path / "t.h5ad")
    backed = ad.read_h5ad(tmp_path / "t.h5ad", backed="r")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            with pytest.raises(ValueError, match="transpose=True does not support the X"):
                an.anndata_to_matrix(backed, transpose=True)
            view = an.anndata_to_matrix(backed[:10], transpose=True)
            layer = an.anndata_to_matrix(backed, layer="counts", transpose=True)
        for result, expected in ((view, X[:10].T), (layer, X.T)):
            dense_result = result.toarray() if sp.issparse(result) else np.asarray(result)
            np.testing.assert_array_equal(dense_result, expected)
    finally:
        backed.file.close()

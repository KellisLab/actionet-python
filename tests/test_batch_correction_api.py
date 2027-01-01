"""Arguments, metadata and errors of the corrections (P7.4)."""

from __future__ import annotations

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import actionet as an

PARAMS = "action_corrected_reduction_params"


def _adata():
    rng = np.random.default_rng(0)
    batch = np.arange(120) % 4
    rate = rng.gamma(1.0, 1.0, size=(4, 40))[batch] + 0.3
    a = ad.AnnData(
        X=sp.csr_matrix(np.log1p(rng.poisson(rate).astype(float))),
        obs=pd.DataFrame({"batch": pd.Categorical([f"b{i}" for i in batch]),
                          "cluster": pd.Categorical(np.where(np.arange(120) < 60, "x", "y"))},
                         index=[f"c{i}" for i in range(120)]),
        var=pd.DataFrame({"symbol": [f"S{i}" for i in range(40)]}, index=[f"g{i}" for i in range(40)]),
    )
    an.reduce_kernel(a, n_components=5, verbose=False)
    return a


@pytest.fixture
def adata():
    return _adata()


@pytest.fixture
def backed(adata, tmp_path):
    path = tmp_path / "x.h5ad"
    adata.write_h5ad(path)
    a = ad.read_h5ad(path, backed="r+")
    yield a
    a.file.close()


@pytest.mark.parametrize("kwargs", [{}, {"groups": "cluster"}, {"strata_key": "cluster"}])
def test_missing_batch_labels_raise(adata, kwargs):
    adata.obs.loc[adata.obs_names[:3], "batch"] = np.nan
    with pytest.raises(ValueError, match=r"obs\['batch'\] contains missing values \(3 of 120 cells\)"):
        an.correct_batch_effect(adata, batch_key="batch", **kwargs)
    assert "action_corrected" not in adata.obsm


def test_plain_batch_key_errors(adata):
    with pytest.raises(ValueError, match="'nope' not found in adata.obs"):
        an.correct_batch_effect(adata, batch_key="nope")
    adata.obs["one"] = "a"
    with pytest.raises(ValueError, match="at least 2 categories"):
        an.correct_batch_effect(adata, batch_key="one")


def test_plain_run_removes_the_groups_of_an_earlier_run(adata):
    an.correct_batch_effect(adata, batch_key="batch", groups="cluster")
    assert "action_corrected_groups" in adata.obs and "grouped_design" in adata.uns[PARAMS]
    an.correct_batch_effect(adata, batch_key="batch")
    assert "action_corrected_groups" not in adata.obs and "grouped_design" not in adata.uns[PARAMS]


def test_grouped_design_tells_backed_runs_apart(backed):
    an.correct_batch_effect(backed, batch_key="batch", groups="cluster")
    assert "grouped_design" in backed.uns[PARAMS]
    an.correct_batch_effect(backed, batch_key="batch")
    assert "grouped_design" not in backed.uns[PARAMS]


def test_basal_genes_metadata(adata):
    with pytest.warns(UserWarning, match="Features missing.*nope"):
        an.correct_basal_expression(adata, ["g3", "nope", "g7", "g3"], corrected_key="many")
    params = adata.uns["many_reduction_params"]
    assert params["basal_genes"] == ["g3", "g7"]
    assert (params["n_basal_genes_requested"], params["n_basal_genes_matched"]) == (3, 2)
    assert params["correction_rank"] == 1


def test_one_basal_gene_as_a_string(adata):
    an.correct_basal_expression(adata, "g12", corrected_key="string")
    an.correct_basal_expression(adata, ["g12"], corrected_key="list")
    assert adata.uns["string_reduction_params"]["basal_genes"] == ["g12"]
    np.testing.assert_array_equal(adata.obsm["string"], adata.obsm["list"])


def test_wrong_layer_error_names_both_matrices(adata, tmp_path):
    adata.layers["counts"] = sp.csr_matrix(np.expm1(adata.X.toarray()) * 3)
    corrections = (
        lambda a, **kw: an.correct_batch_effect(a, batch_key="batch", **kw),
        lambda a, **kw: an.correct_basal_expression(a, ["g1", "g2"], **kw),
    )
    for correct in corrections:
        with pytest.raises(ValueError, match=r"does not match .* from adata\.X; .* reads adata\.layers\['counts'\]"):
            correct(adata, layer="counts")

    # The recorded layer survives a file.
    adata.write_h5ad(tmp_path / "x.h5ad")
    with pytest.raises(ValueError, match=r"from adata\.X; .* reads adata\.layers\['counts'\]"):
        corrections[0](ad.read_h5ad(tmp_path / "x.h5ad"), layer="counts")

    # The same layer with other data, and records without a layer, keep the plain message.
    adata.X = adata.layers["counts"]
    with pytest.raises(ValueError, match="does not match") as err:
        corrections[0](adata)
    assert "adata.X" not in str(err.value)
    adata = _adata()
    adata.layers["counts"] = sp.csr_matrix(np.expm1(adata.X.toarray()) * 3)
    del adata.uns["action_reduction_params"]["layer"]
    with pytest.raises(ValueError, match="does not match") as err:
        corrections[0](adata, layer="counts")
    assert "adata.layers" not in str(err.value)


def test_backed_copies_fail_before_the_computation(backed):
    for call in (
        lambda: an.correct_batch_effect(backed, batch_key="batch", inplace=False),
        lambda: an.correct_basal_expression(backed, "g1", inplace=False),
    ):
        with pytest.raises(ValueError, match=r"\(inplace=False\) does not support backed AnnData"):
            call()


def test_jsd_needs_nonnegative_values(adata):
    with pytest.raises(ValueError, match="'jsd' compares distributions"):
        an.estimate_batch_groups(adata, distance_metric="jsd", k=10)
    adata.obsm["positive"] = np.abs(adata.obsm["action"])
    assert an.estimate_batch_groups(adata, "positive", distance_metric="jsd", k=10).shape == (120,)


def test_estimate_batch_groups_is_silent_by_default(adata, capfd):
    capfd.readouterr()
    labels = an.estimate_batch_groups(adata, k=10)
    captured = capfd.readouterr()
    assert labels.shape == (adata.n_obs,)
    assert captured.out == "" and captured.err == ""

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        an.correct_batch_effect(
            adata, batch_key="batch", groups="auto", max_batch_frac=None, group_kwargs={"k": 10}
        )
    captured = capfd.readouterr()
    assert "Building fixed-degree network" not in captured.out


def test_inplace_false_validates_before_copy(adata, monkeypatch):
    def fail_copy(*args, **kwargs):
        raise AssertionError("adata.copy() should not be called before validation")

    monkeypatch.setattr(adata, "copy", fail_copy)

    with pytest.raises(ValueError, match="not found in adata.obs"):
        an.correct_batch_effect(adata, batch_key="nope", inplace=False)
    with pytest.raises(ValueError, match="2D matrix"):
        an.correct_batch_effect(adata, design=np.ones(adata.n_obs), inplace=False)
    with pytest.raises(ValueError, match="number of observations"):
        an.correct_batch_effect(adata, design=np.ones((adata.n_obs - 1, 2)), inplace=False)
    with pytest.raises(ValueError, match="missing_layer"):
        an.correct_batch_effect(adata, batch_key="batch", layer="missing_layer", inplace=False)
    with pytest.raises(ValueError, match="not found"):
        an.correct_batch_effect(adata, batch_key="batch", reduction_key="missing_red", inplace=False)
    with pytest.raises(ValueError, match="Invalid algorithm"):
        an.correct_batch_effect(adata, batch_key="batch", svd_algorithm="feng", inplace=False)
    with pytest.raises(ValueError, match="backed_n_threads"):
        an.correct_batch_effect(adata, batch_key="batch", backed_n_threads=-1, inplace=False)
    with pytest.raises(TypeError, match="LazyTransform"):
        an.correct_batch_effect(adata, batch_key="batch", lazy_transform="bad", inplace=False)

    with pytest.raises(ValueError, match="missing_layer"):
        an.correct_basal_expression(adata, ["g1"], layer="missing_layer", inplace=False)
    with pytest.raises(ValueError, match="not found"):
        an.correct_basal_expression(adata, ["g1"], reduction_key="missing_red", inplace=False)
    with pytest.raises(ValueError, match="None of the specified basal genes"):
        an.correct_basal_expression(adata, ["no_such_gene"], inplace=False)
    with pytest.raises(ValueError, match="Invalid algorithm"):
        an.correct_basal_expression(adata, ["g1"], svd_algorithm="feng", inplace=False)
    with pytest.raises(TypeError, match="LazyTransform"):
        an.correct_basal_expression(adata, ["g1"], lazy_transform="bad", inplace=False)


def test_depth_nullable_na_and_2d_rejection(adata):
    n = adata.n_obs
    for col, values in (
        ("d_obj", pd.Series([1.0, pd.NA] + [2.0] * (n - 2), index=adata.obs_names, dtype=object)),
        ("d_f64", pd.array([1.0, pd.NA] + [2.0] * (n - 2), dtype="Float64")),
        ("d_i64", pd.array([1, pd.NA] + [2] * (n - 2), dtype="Int64")),
    ):
        adata.obs[col] = values
        with pytest.raises(ValueError, match="NaN or Inf"):
            an.correct_batch_effect(adata, batch_key="batch", depth=col)
        with pytest.raises(ValueError, match="NaN or Inf"):
            an.correct_batch_effect(adata, batch_key="batch", depth=values)

    with pytest.raises(ValueError, match="numeric values"):
        an.correct_batch_effect(adata, batch_key="batch", depth=["bad"] * n)

    with pytest.raises(ValueError, match="1D array"):
        an.correct_batch_effect(adata, batch_key="batch", depth=np.ones((n // 2, 2)))
    with pytest.raises(ValueError, match="1D array"):
        an.correct_batch_effect(adata, batch_key="batch", groups=np.zeros((n // 2, 2), dtype=int))

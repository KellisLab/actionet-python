"""Arguments, metadata and errors of the corrections (P7.4)."""

from __future__ import annotations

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

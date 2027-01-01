"""One name per parameter across the package. The old names are gone, without aliases."""

import inspect

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

import actionet as an
from actionet.io import open_backed_operator_for

OLD_NAMES = {"layer_name", "chunk_size", "variance_floor", "dim"}
PUBLIC = [getattr(an, name) for name in an.__all__] + [open_backed_operator_for]


@pytest.mark.parametrize("function", [f for f in PUBLIC if inspect.isfunction(f)], ids=lambda f: f.__name__)
def test_no_public_function_has_an_old_name(function):
    parameters = inspect.signature(function).parameters
    assert not OLD_NAMES & set(parameters)
    if "backed_write_chunk_size" in parameters:
        assert parameters["backed_write_chunk_size"].default is None


@pytest.mark.parametrize("as_sparse", [False, True])
@pytest.mark.parametrize("method", ["sum", "mean", "var"])
def test_axis_is_the_axis_that_is_aggregated(as_sparse, method):
    X = np.arange(24, dtype=float).reshape(6, 4)
    M = sp.csr_matrix(X) if as_sparse else X
    rows, columns = np.array(list("aabbbc")), np.array(list("xxyy"))
    stat = {"sum": np.sum, "mean": np.mean, "var": lambda a, axis: a.var(axis=axis, ddof=min(1, a.shape[axis] - 1))}
    by_row = np.stack([stat[method](X[rows == g], axis=0) for g in "abc"])
    by_column = np.stack([stat[method](X[:, columns == g], axis=1) for g in "xy"], axis=1)
    np.testing.assert_allclose(an.aggregate_matrix(M, rows, axis=0, method=method), by_row)
    np.testing.assert_allclose(an.aggregate_matrix(M, columns, axis=1, method=method), by_column)
    np.testing.assert_allclose(an.aggregate_matrix(M, columns, method=method), by_column)  # the default
    adata = ad.AnnData(M)
    adata.obs["g"] = rows
    layer = an.aggregate_anndata(adata, by="g", func=method, axis=0, todense=True).layers[method]
    np.testing.assert_allclose(layer, by_row)


@pytest.mark.parametrize("axis", [2, -1, "obs"])
def test_aggregate_matrix_rejects_another_axis(axis):
    with pytest.raises(ValueError, match="axis must be 0"):
        an.aggregate_matrix(np.eye(2), ["a", "b"], axis=axis)


def test_annotate_archetypes_takes_key_added_of_the_specificity():
    rng = np.random.default_rng(0)
    adata = ad.AnnData(sp.csr_matrix(rng.poisson(1.0, (50, 12)).astype(np.float32)))
    adata.var_names = [f"G{i}" for i in range(12)]
    adata.obsm["archetype_footprint"] = rng.random((50, 3))
    markers = {"A": ["G0", "G1", "G2"], "B": ["G5", "G6", "G7"]}
    an.compute_archetype_feature_specificity(adata, key_added="mine", verbose=False)
    stored = an.annotate_archetypes(adata, markers, specificity_key="mine")
    computed = an.annotate_archetypes(adata, markers, verbose=False)
    np.testing.assert_allclose(stored["enrichment"], computed["enrichment"])

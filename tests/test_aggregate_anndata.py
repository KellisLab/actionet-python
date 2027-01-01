"""aggregate_anndata on a backed object gives the results of the same object in memory.

Regression: a backed sparse `X` raised (ValueError from np.asarray on anndata's sparse dataset for
sum, mean and var; IndexError for count_nonzero), unless `min_count` dropped a group.
"""

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import actionet as an


def _adata(fmt: str) -> ad.AnnData:
    rng = np.random.default_rng(0)
    x = sp.random(30, 8, density=0.4, format="csr", random_state=1) * 10
    x = {"csr": x, "csc": x.tocsc(), "dense": x.toarray()}[fmt]
    # Groups of 15, 10 and 5 cells, and of 5, 2 and 1 genes.
    g = rng.permutation(np.array(["a"] * 15 + ["b"] * 10 + ["c"] * 5))
    h = rng.permutation(np.array(["u"] * 5 + ["v"] * 2 + ["w"]))
    obs = pd.DataFrame({"g": g}, index=[f"c{i}" for i in range(30)])
    var = pd.DataFrame({"h": h}, index=[f"g{i}" for i in range(8)])
    return ad.AnnData(X=x, obs=obs, var=var)


def _dense(x):
    return x.toarray() if sp.issparse(x) else np.asarray(x)


@pytest.mark.parametrize("fmt", ["csr", "csc", "dense"])
@pytest.mark.parametrize("axis, by", [(0, "g"), (1, "h")])
@pytest.mark.parametrize("drop_smallest", [False, True])
def test_backed_x_matches_in_memory(tmp_path, fmt, axis, by, drop_smallest):
    min_count = (6 if axis == 0 else 2) if drop_smallest else 0
    adata = _adata(fmt)
    path = tmp_path / "a.h5ad"
    adata.write_h5ad(path)
    backed = ad.read_h5ad(path, backed="r")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            expected = an.aggregate_anndata(adata, by=by, axis=axis, min_count=min_count)
            result = an.aggregate_anndata(backed, by=by, axis=axis, min_count=min_count)
        n_groups = 2 if drop_smallest else 3
        assert result.shape == ((n_groups, 8) if axis == 0 else (30, n_groups))
        assert list(result.obs_names) == list(expected.obs_names)
        assert list(result.var_names) == list(expected.var_names)
        for f in ("sum", "mean", "var", "count_nonzero"):
            assert sp.issparse(result.layers[f]) == sp.issparse(expected.layers[f])
            np.testing.assert_allclose(
                _dense(result.layers[f]), _dense(expected.layers[f]), rtol=1e-12
            )
    finally:
        backed.file.close()

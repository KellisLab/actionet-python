"""What the docstrings of preprocessing and actionet.io say, checked against the code.

Each test covers one statement of a public docstring that a review found untested, or the
fix that made the code do what the docstring says.
"""

import os

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.io import mmwrite

import actionet as an
from actionet.io.anndata_io import ValidationError


def _counts(n_obs: int = 30, n_vars: int = 12, seed: int = 0) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    X = sp.random(n_obs, n_vars, density=0.5, format="csr", dtype=np.float32, random_state=rng)
    X.data = np.ceil(X.data * 10)
    obs = pd.DataFrame(index=[f"cell_{i}" for i in range(n_obs)])
    var = pd.DataFrame(index=[f"gene_{i}" for i in range(n_vars)])
    return ad.AnnData(X=X, obs=obs, var=var)


def _backed(tmp_path, adata: ad.AnnData | None = None, name: str = "data.h5ad", **write_kwargs):
    path = tmp_path / name
    (adata if adata is not None else _counts()).write_h5ad(path, **write_kwargs)
    return ad.read_h5ad(path, backed="r+")


def _inode(path) -> int:
    """A rewrite replaces the file by a new one, with another inode."""
    return os.stat(path).st_ino


# ---------------------------------------------------------------------------
# A selection that keeps every cell and gene in order writes nothing, except for a view
# ---------------------------------------------------------------------------


_KEEP_ALL = {
    "subset_anndata": lambda adata: an.subset_anndata(adata),
    "subset_backed_inplace": lambda adata: an.subset_backed_inplace(adata),
    "apply_filter": lambda adata: an.apply_filter(
        adata, np.ones(adata.n_obs, dtype=bool), np.ones(adata.n_vars, dtype=bool)
    ),
    "filter_anndata": lambda adata: an.filter_anndata(adata, min_cells_per_feat=1),
}


@pytest.mark.parametrize("name", sorted(_KEEP_ALL))
def test_keeping_everything_in_place_writes_nothing(tmp_path, name):
    adata = _backed(tmp_path)
    path = adata.filename
    assert an.compute_filter_masks(adata, min_cells_per_feat=1)[1].all()
    adata.obs["edit"] = "unsaved"
    before = _inode(path)

    _KEEP_ALL[name](adata)

    assert _inode(path) == before
    adata.file.close()
    assert "edit" not in ad.read_h5ad(path, backed="r").obs


@pytest.mark.parametrize("name", ["subset_anndata", "subset_backed_inplace"])
def test_keeping_everything_of_a_view_writes_the_view(tmp_path, name):
    parent = _backed(tmp_path)
    path = parent.filename
    view = parent[:10]
    before = _inode(path)

    _KEEP_ALL[name](view)

    assert _inode(path) != before
    reread = ad.read_h5ad(path, backed="r")
    assert reread.shape == (10, parent.n_vars)
    reread.file.close()


def test_subset_to_output_file_always_writes(tmp_path):
    adata = _backed(tmp_path)
    output = tmp_path / "copy.h5ad"
    an.subset_anndata(adata, output_file=str(output))
    assert output.exists()
    assert os.path.realpath(adata.filename) == os.path.realpath(output)


# ---------------------------------------------------------------------------
# checkpoint_backed(validate=True): a failed check raises ValueError and changes nothing
# ---------------------------------------------------------------------------


def test_checkpoint_validate_failure_is_a_value_error(tmp_path):
    adata = _backed(tmp_path)
    path = adata.filename
    adata.obsm["bad"] = np.full((adata.n_obs, 2), np.nan)
    before = _inode(path)

    with pytest.raises(ValueError, match="NaN"):
        an.checkpoint_backed(adata, validate=True)

    assert issubclass(ValidationError, ValueError)
    assert _inode(path) == before


# ---------------------------------------------------------------------------
# normalize_anndata: dtype_out
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype_out", ["foo", "int32"])
def test_normalize_rejects_a_bad_dtype_out_with_value_error(dtype_out):
    with pytest.raises(ValueError, match="dtype_out"):
        an.normalize_anndata(_counts(), dtype_out=dtype_out)


def test_normalize_dtype_out_applies_only_in_place_for_a_backed_object(tmp_path):
    adata = _backed(tmp_path)
    copy = an.normalize_anndata(adata, inplace=False, dtype_out="float32")
    assert not copy.isbacked
    assert copy.X.dtype == np.float64

    an.normalize_anndata(adata, dtype_out="float32")
    adata.file.close()
    assert ad.read_h5ad(adata.filename).X.dtype == np.float32


# ---------------------------------------------------------------------------
# compute_filter_masks: which values count as detected
# ---------------------------------------------------------------------------


def _with_stored_zero() -> ad.AnnData:
    X = sp.csr_matrix(np.array([[1, 0, 2], [0, 3, 0], [4, 5, 6]], dtype=np.float64))
    X.data[X.data == 5] = 0.0  # gene 1 is stored in cells 1 and 2, nonzero only in cell 1
    assert X.nnz == 6
    return ad.AnnData(X=X)


@pytest.mark.parametrize("backed", [False, True])
@pytest.mark.parametrize("compression", [None, "gzip"])
def test_a_stored_zero_counts_in_a_sparse_matrix(tmp_path, backed, compression):
    adata = _with_stored_zero()
    if backed:
        adata = _backed(tmp_path, adata, compression=compression)
    _, var_mask = an.compute_filter_masks(adata, min_cells_per_feat=2)
    np.testing.assert_array_equal(var_mask, [True, True, True])


@pytest.mark.parametrize("backed", [False, True])
def test_a_zero_does_not_count_in_a_dense_matrix(tmp_path, backed):
    adata = ad.AnnData(X=_with_stored_zero().X.toarray())
    if backed:
        adata = _backed(tmp_path, adata)
    _, var_mask = an.compute_filter_masks(adata, min_cells_per_feat=2)
    np.testing.assert_array_equal(var_mask, [True, False, True])


# ---------------------------------------------------------------------------
# LazyTransform and create_lazy_transform reject a view of a backed object
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("create", [an.LazyTransform, an.create_lazy_transform])
def test_lazy_transform_of_a_backed_view_is_a_value_error(tmp_path, create):
    adata = _backed(tmp_path)
    with pytest.raises(ValueError, match="view"):
        create(adata[:5])


# ---------------------------------------------------------------------------
# import_anndata_generic: a prefilter that leaves nothing
# ---------------------------------------------------------------------------


def test_import_prefilter_that_leaves_nothing_is_a_value_error(tmp_path):
    mmwrite(tmp_path / "matrix.mtx", sp.coo_matrix(np.ones((3, 4))))  # genes x cells
    pd.DataFrame([[f"g{i}"] for i in range(3)]).to_csv(
        tmp_path / "genes.tsv", sep="\t", header=False, index=False
    )
    pd.DataFrame([[f"c{i}"] for i in range(4)]).to_csv(
        tmp_path / "cells.tsv", sep="\t", header=False, index=False
    )
    with pytest.raises(ValueError, match="zero observations or variables"):
        an.import_anndata_generic(
            str(tmp_path), "matrix.mtx", "genes.tsv", "cells.tsv",
            prefilter=True, prefil_params={"min_umis_per_cell": 100},
        )

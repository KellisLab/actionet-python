"""Tests for subset_anndata and subset_backed_inplace.

Validates that backed AnnData subsetting correctly rewrites the HDF5 file
and refreshes the handle, so that downstream operations (e.g. reduce_kernel)
see consistent dimensions.
"""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import anndata as ad
import h5py
import os

import actionet
import actionet.io.python_writers as python_writers
import actionet.io.subset as subset_mod
from actionet.io import object_writer, rewrite


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_test_adata(n_obs: int = 200, n_var: int = 100, seed: int = 42) -> ad.AnnData:
    """Create a minimal sparse AnnData suitable for testing."""
    rng = np.random.default_rng(seed)
    X = sp.random(n_obs, n_var, density=0.3, random_state=rng, format="csr", dtype=np.float64)
    X.data = np.abs(X.data) * 100
    obs = pd.DataFrame(
        {"group": rng.choice(["A", "B", "C"], size=n_obs)},
        index=[f"cell_{i}" for i in range(n_obs)],
    )
    var = pd.DataFrame(index=[f"gene_{i}" for i in range(n_var)])
    return ad.AnnData(X=X, obs=obs, var=var)


def _write_backed(adata: ad.AnnData, path: str) -> ad.AnnData:
    """Write an in-memory AnnData to disk and reopen as backed r+."""
    adata.write_h5ad(path)
    return ad.read_h5ad(path, backed="r+")


def _make_dense_test_adata(
    n_obs: int = 40,
    n_var: int = 25,
    *,
    dtype=np.float32,
) -> ad.AnnData:
    """Create a minimal dense AnnData with configurable dtype."""
    rng = np.random.default_rng(13)
    X = rng.normal(size=(n_obs, n_var)).astype(dtype, copy=False)
    obs = pd.DataFrame(index=[f"cell_{i}" for i in range(n_obs)])
    var = pd.DataFrame(index=[f"gene_{i}" for i in range(n_var)])
    return ad.AnnData(X=X, obs=obs, var=var)


@pytest.fixture
def backed_adata(tmp_path):
    """Provide a backed AnnData in a temporary directory."""
    adata = _make_test_adata()
    path = str(tmp_path / "test.h5ad")
    return _write_backed(adata, path)


@pytest.fixture
def inmemory_adata():
    """Provide an in-memory AnnData."""
    return _make_test_adata()


# ---------------------------------------------------------------------------
# subset_anndata: backed mode
# ---------------------------------------------------------------------------

class TestSubsetAnndataBacked:
    def test_obs_subset_bool_mask(self, backed_adata):
        orig_n_obs = backed_adata.n_obs
        mask = np.zeros(orig_n_obs, dtype=bool)
        mask[:50] = True

        actionet.subset_anndata(backed_adata, obs_idx=mask, inplace=True)

        assert backed_adata.n_obs == 50
        assert backed_adata.shape[0] == 50
        assert backed_adata.isbacked

    def test_var_subset_bool_mask(self, backed_adata):
        orig_n_var = backed_adata.n_vars
        mask = np.zeros(orig_n_var, dtype=bool)
        mask[:30] = True

        actionet.subset_anndata(backed_adata, var_idx=mask, inplace=True)

        assert backed_adata.n_vars == 30
        assert backed_adata.shape[1] == 30
        assert backed_adata.isbacked

    def test_both_axes_int_indices(self, backed_adata):
        obs_sel = np.array([0, 5, 10, 15, 20], dtype=np.int64)
        var_sel = np.array([0, 1, 2, 3], dtype=np.int64)

        actionet.subset_anndata(backed_adata, obs_idx=obs_sel, var_idx=var_sel, inplace=True)

        assert backed_adata.n_obs == 5
        assert backed_adata.n_vars == 4
        assert backed_adata.isbacked

    def test_noop_subset_is_safe(self, backed_adata):
        """Passing None for both axes should be a no-op."""
        orig_shape = backed_adata.shape
        actionet.subset_anndata(backed_adata, inplace=True)
        assert backed_adata.shape == orig_shape

    def test_not_inplace_returns_new(self, backed_adata):
        mask = np.zeros(backed_adata.n_obs, dtype=bool)
        mask[:30] = True

        result = actionet.subset_anndata(backed_adata, obs_idx=mask, inplace=False)

        assert result is not None
        assert result.n_obs == 30
        assert not result.isbacked  # in-memory when output_file=None
        assert backed_adata.n_obs == 200  # original unchanged

    def test_not_inplace_no_output_file_returns_inmemory(self, backed_adata, tmp_path):
        """inplace=False, output_file=None → in-memory AnnData, source unchanged."""
        mask = np.zeros(backed_adata.n_obs, dtype=bool)
        mask[:40] = True
        source_path = str(backed_adata.filename)

        result = actionet.subset_anndata(backed_adata, obs_idx=mask, inplace=False)

        assert result is not None
        assert result.n_obs == 40
        assert not result.isbacked
        # Source file on disk must be unchanged
        assert backed_adata.n_obs == 200
        reopened = ad.read_h5ad(source_path, backed="r")
        assert reopened.n_obs == 200
        reopened.file.close()

    def test_not_inplace_with_output_file_returns_backed(self, backed_adata, tmp_path):
        """inplace=False, output_file=path → backed AnnData at given path."""
        mask = np.zeros(backed_adata.n_obs, dtype=bool)
        mask[:40] = True
        out_path = str(tmp_path / "out.h5ad")

        result = actionet.subset_anndata(
            backed_adata, obs_idx=mask, inplace=False, output_file=out_path,
        )

        assert result is not None
        assert result.n_obs == 40
        assert result.isbacked
        assert not result.is_view
        assert str(result.filename) == out_path
        # Source untouched
        assert backed_adata.n_obs == 200
        result.file.close()

    @pytest.mark.parametrize(
        "storage",
        ["dense", "csr"],
    )
    def test_native_backed_subset_preserves_duplicates_and_large_integers(
        self,
        tmp_path,
        storage,
    ):
        values = np.array(
            [
                [0, 2**53 + 3, 2, 3],
                [4, 5, 6, 7],
                [8, 9, 10, 11],
                [12, 13, 14, 15],
            ],
            dtype=np.int64,
        )
        matrix = values if storage == "dense" else sp.csr_matrix(values)
        source_path = tmp_path / f"native_{storage}.h5ad"
        output_path = tmp_path / f"native_{storage}_subset.h5ad"
        ad.AnnData(matrix).write_h5ad(source_path)
        backed = ad.read_h5ad(source_path, backed="r")
        rows = np.array([3, 0, 0], dtype=np.int64)
        columns = np.array([2, 1, 1], dtype=np.int64)

        with pytest.warns(UserWarning, match="duplicate"):
            result = actionet.subset_anndata(
                backed,
                obs_idx=rows,
                var_idx=columns,
                inplace=False,
                output_file=output_path,
            )

        observed = result.X[:]
        if sp.issparse(observed):
            observed = observed.toarray()
        np.testing.assert_array_equal(observed, values[rows][:, columns])
        assert observed.dtype == np.int64
        result.file.close()
        backed.file.close()

    def test_obs_dataframe_preserved(self, backed_adata):
        obs_sel = np.array([0, 1, 2], dtype=np.int64)
        expected_index = list(backed_adata.obs_names[obs_sel])

        actionet.subset_anndata(backed_adata, obs_idx=obs_sel, inplace=True)

        assert list(backed_adata.obs_names) == expected_index

    def test_file_dimensions_match_python(self, backed_adata):
        """The critical invariant: on-disk shape == Python shape after subset."""
        mask = np.zeros(backed_adata.n_obs, dtype=bool)
        mask[::2] = True  # keep every other cell
        expected_n = int(mask.sum())

        actionet.subset_anndata(backed_adata, obs_idx=mask, inplace=True)

        reopened = ad.read_h5ad(str(backed_adata.filename), backed="r")
        assert reopened.n_obs == expected_n
        assert reopened.n_obs == backed_adata.n_obs
        reopened.file.close()


# ---------------------------------------------------------------------------
# subset_anndata: in-memory mode
# ---------------------------------------------------------------------------

class TestSubsetAnndataInMemory:
    def test_obs_subset_inplace(self, inmemory_adata):
        mask = np.zeros(inmemory_adata.n_obs, dtype=bool)
        mask[:50] = True

        actionet.subset_anndata(inmemory_adata, obs_idx=mask, inplace=True)
        assert inmemory_adata.n_obs == 50

    def test_inplace_keeps_the_object(self, inmemory_adata):
        """raw and the file manager belong to the object itself, not to the copy that was selected."""
        adata = inmemory_adata
        adata.obsm["m"] = np.arange(adata.n_obs * 2, dtype=float).reshape(-1, 2)
        adata.layers["l"] = adata.X * 2
        adata.uns["u"] = {"k": 1}
        adata.raw = adata.copy()
        rows, cols = np.arange(0, 200, 3)[::-1], np.arange(0, 100, 2)
        expected = adata[rows, cols].copy()

        actionet.subset_anndata(adata, obs_idx=rows, var_idx=cols, inplace=True)

        assert adata.raw._adata is adata and adata.file._adata_ref() is adata
        assert adata.shape == (rows.size, cols.size) and adata.raw.shape == (rows.size, 100)
        pd.testing.assert_frame_equal(adata.obs, expected.obs)
        pd.testing.assert_frame_equal(adata.var, expected.var)
        np.testing.assert_array_equal(adata.X.toarray(), expected.X.toarray())
        np.testing.assert_array_equal(adata.obsm["m"], expected.obsm["m"])
        np.testing.assert_array_equal(adata.layers["l"].toarray(), expected.layers["l"].toarray())
        np.testing.assert_array_equal(adata.raw.X.toarray(), expected.raw.X.toarray())
        pd.testing.assert_frame_equal(adata.raw.var, expected.raw.var)
        assert adata.uns == expected.uns

    def test_both_axes_not_inplace(self, inmemory_adata):
        obs_sel = np.arange(0, 100, dtype=np.int64)
        var_sel = np.arange(0, 50, dtype=np.int64)

        result = actionet.subset_anndata(inmemory_adata, obs_idx=obs_sel, var_idx=var_sel, inplace=False)

        assert result.n_obs == 100
        assert result.n_vars == 50
        assert inmemory_adata.n_obs == 200  # unchanged

    def test_preserves_order_and_duplicates(self, inmemory_adata):
        obs_sel = np.array([5, 0, 0], dtype=np.int64)
        var_sel = np.array([8, 3, 3, 1], dtype=np.int64)

        result = actionet.subset_anndata(inmemory_adata, obs_idx=obs_sel, var_idx=var_sel, inplace=False)

        assert list(result.obs_names) == ["cell_5", "cell_0", "cell_0"]
        assert list(result.var_names) == ["gene_8", "gene_3", "gene_3", "gene_1"]


# ---------------------------------------------------------------------------
# subset_backed_inplace: error handling
# ---------------------------------------------------------------------------

class TestSubsetBackedInplaceErrors:
    def test_rejects_inmemory(self, inmemory_adata):
        with pytest.raises(ValueError, match="backed"):
            actionet.subset_backed_inplace(inmemory_adata, obs_idx=np.array([0, 1]))

    def test_rejects_readonly(self, tmp_path):
        adata = _make_test_adata(n_obs=20, n_var=10)
        path = str(tmp_path / "ro.h5ad")
        adata.write_h5ad(path)
        ro = ad.read_h5ad(path, backed="r")
        with pytest.raises(ValueError, match="read-only"):
            actionet.subset_backed_inplace(ro, obs_idx=np.array([0, 1]))
        ro.file.close()


# ---------------------------------------------------------------------------
# Integration: subset_anndata -> filter_anndata parity
# ---------------------------------------------------------------------------

class TestSubsetFilterParity:
    def test_filter_and_subset_produce_same_shape(self, tmp_path):
        """subset_anndata with the same masks as filter_anndata should yield identical shapes."""
        adata = _make_test_adata(n_obs=200, n_var=100)

        path_a = str(tmp_path / "a.h5ad")
        path_b = str(tmp_path / "b.h5ad")
        adata.write_h5ad(path_a)
        adata.write_h5ad(path_b)

        adata_a = ad.read_h5ad(path_a, backed="r+")
        adata_b = ad.read_h5ad(path_b, backed="r+")

        obs_mask, var_mask = actionet.compute_filter_masks(
            adata_a, min_cells_per_feat=5,
        )

        actionet.apply_filter(adata_a, obs_mask, var_mask, inplace=True)
        actionet.subset_anndata(adata_b, obs_idx=obs_mask, var_idx=var_mask, inplace=True)

        assert adata_a.shape == adata_b.shape
        assert list(adata_a.obs_names) == list(adata_b.obs_names)
        assert list(adata_a.var_names) == list(adata_b.var_names)

    def test_apply_filter_backed_not_inplace_keeps_source(self, tmp_path):
        adata = _make_test_adata(n_obs=80, n_var=30)
        path = str(tmp_path / "source.h5ad")
        adata.write_h5ad(path)
        backed = ad.read_h5ad(path, backed="r+")
        original_shape = backed.shape

        obs_mask = np.zeros(backed.n_obs, dtype=bool)
        obs_mask[:25] = True
        var_mask = np.zeros(backed.n_vars, dtype=bool)
        var_mask[:10] = True

        result = actionet.apply_filter(
            backed,
            obs_mask,
            var_mask,
            inplace=False,
            output_file=None,
        )

        assert result.shape == (25, 10)
        assert not result.isbacked

        reopened = ad.read_h5ad(path, backed="r")
        assert reopened.shape == original_shape
        reopened.file.close()
        backed.file.close()


class TestApplyFilterSelectors:
    """Regression: backed apply_filter read integer arrays as masks and accepted short masks."""

    @staticmethod
    def _apply(adata, obs_sel, var_sel, mode, tmp_path):
        if mode == "inplace":
            actionet.apply_filter(adata, obs_sel, var_sel, inplace=True)
            return adata
        if mode == "copy":
            return actionet.apply_filter(adata, obs_sel, var_sel, inplace=False)
        return actionet.apply_filter(
            adata, obs_sel, var_sel, inplace=False, output_file=str(tmp_path / "out.h5ad")
        )

    @pytest.mark.parametrize("mode", ["inplace", "copy", "output_file"])
    @pytest.mark.parametrize(
        "obs_sel",
        [np.array([0, 1, 2]), np.array([5, 0, 3]), np.array([-1, 4])],
        ids=["leading", "unordered", "negative"],
    )
    def test_integer_positions_match_in_memory(self, tmp_path, mode, obs_sel):
        adata = _make_test_adata(n_obs=12, n_var=8)
        var_sel = np.array([1, 0, 6])
        expected = adata[obs_sel, var_sel].copy()

        backed = _write_backed(adata, str(tmp_path / "source.h5ad"))
        result = self._apply(backed, obs_sel, var_sel, mode, tmp_path)

        assert list(result.obs_names) == list(expected.obs_names)
        assert list(result.var_names) == list(expected.var_names)
        x = result.X[:] if result.isbacked else result.X
        np.testing.assert_array_equal(
            sp.csr_matrix(x).toarray(), sp.csr_matrix(expected.X).toarray()
        )
        if result.isbacked:
            result.file.close()
        if backed.isbacked and backed is not result:
            backed.file.close()

    @pytest.mark.parametrize("mode", ["inplace", "copy", "output_file"])
    def test_short_mask_is_refused_when_backed(self, tmp_path, mode):
        adata = _make_test_adata(n_obs=12, n_var=8)
        backed = _write_backed(adata, str(tmp_path / "source.h5ad"))
        short = np.array([True, False, True])
        with pytest.raises(ValueError, match="obs_mask has length 3, expected 12"):
            self._apply(backed, short, np.ones(8, dtype=bool), mode, tmp_path)
        assert backed.shape == (12, 8)
        backed.file.close()

    def test_out_of_range_position_is_refused_when_backed(self, tmp_path):
        adata = _make_test_adata(n_obs=12, n_var=8)
        backed = _write_backed(adata, str(tmp_path / "source.h5ad"))
        with pytest.raises(ValueError, match="out of bounds"):
            actionet.apply_filter(backed, np.array([0, 12]), np.ones(8, dtype=bool))
        backed.file.close()


# ---------------------------------------------------------------------------
# Input validation edge cases
# ---------------------------------------------------------------------------

class TestSubsetInputValidation:
    """Guards for negative, OOB, duplicate, and empty indices."""

    def test_negative_indices_raises(self, inmemory_adata):
        with pytest.raises(ValueError, match="negative"):
            actionet.subset_anndata(
                inmemory_adata, obs_idx=np.array([0, -1, 5]), inplace=True,
            )

    def test_negative_var_indices_raises(self, inmemory_adata):
        with pytest.raises(ValueError, match="negative"):
            actionet.subset_anndata(
                inmemory_adata, var_idx=np.array([-3, 0, 2]), inplace=True,
            )

    def test_oob_obs_indices_raises(self, inmemory_adata):
        with pytest.raises(ValueError, match="axis size"):
            actionet.subset_anndata(
                inmemory_adata, obs_idx=np.array([0, 999]), inplace=True,
            )

    def test_oob_var_indices_raises(self, inmemory_adata):
        with pytest.raises(ValueError, match="axis size"):
            actionet.subset_anndata(
                inmemory_adata, var_idx=np.array([0, 100]), inplace=True,
            )

    def test_duplicate_indices_warns(self, inmemory_adata):
        with pytest.warns(UserWarning, match="duplicate"):
            actionet.subset_anndata(
                inmemory_adata, obs_idx=np.array([0, 0, 1, 1, 2]), inplace=True,
            )

    def test_empty_obs_mask_raises(self, inmemory_adata):
        mask = np.zeros(inmemory_adata.n_obs, dtype=bool)
        with pytest.raises(ValueError, match="zero"):
            actionet.subset_anndata(inmemory_adata, obs_idx=mask, inplace=True)

    def test_empty_var_indices_raises(self, inmemory_adata):
        with pytest.raises(ValueError, match="zero"):
            actionet.subset_anndata(
                inmemory_adata, var_idx=np.array([], dtype=np.int64), inplace=True,
            )

    def test_empty_backed_obs_raises(self, backed_adata):
        with pytest.raises(ValueError, match="zero"):
            actionet.subset_backed_inplace(
                backed_adata, obs_idx=np.array([], dtype=np.int64),
            )

    def test_empty_backed_var_raises(self, backed_adata):
        with pytest.raises(ValueError, match="zero"):
            actionet.subset_backed_inplace(
                backed_adata, var_idx=np.array([], dtype=np.int64),
            )


# ---------------------------------------------------------------------------
# materialize_backed
# ---------------------------------------------------------------------------

class TestMaterializeBacked:
    def test_view_materializes_in_place_by_default(self, backed_adata):
        """Default materialization rewrites parent file and refreshes handles."""
        parent_path = str(backed_adata.filename)
        view = backed_adata[10:20, :5]

        actionet.materialize_backed(view)

        assert not view.is_view
        assert view.isbacked
        assert view.n_obs == 10
        assert view.n_vars == 5
        assert str(view.filename) == parent_path

        assert backed_adata.shape == (10, 5)
        assert not backed_adata.is_view

    def test_reassigned_variable(self, tmp_path):
        """adata = adata[...]; materialize_backed(adata) works."""
        adata = _make_test_adata(n_obs=100, n_var=50)
        path = str(tmp_path / "test.h5ad")
        adata.write_h5ad(path)
        adata = ad.read_h5ad(path, backed="r+")

        adata = adata[5:25, :10]
        assert adata.is_view

        actionet.materialize_backed(adata)

        assert not adata.is_view
        assert adata.isbacked
        assert adata.n_obs == 20
        assert adata.n_vars == 10

        reopened = ad.read_h5ad(str(adata.filename), backed="r")
        assert reopened.shape == (20, 10)
        reopened.file.close()

    def test_noop_on_non_view(self, backed_adata):
        """Non-view backed AnnData is a no-op."""
        orig_path = str(backed_adata.filename)
        orig_shape = backed_adata.shape

        actionet.materialize_backed(backed_adata)

        assert backed_adata.shape == orig_shape
        assert str(backed_adata.filename) == orig_path

    def test_rejects_in_memory(self, inmemory_adata):
        with pytest.raises(ValueError, match="backed"):
            actionet.materialize_backed(inmemory_adata)

    def test_custom_filename(self, backed_adata, tmp_path):
        """materialize_backed respects an explicit filename argument."""
        view = backed_adata[:50, :30]
        dest = str(tmp_path / "custom_output.h5ad")

        actionet.materialize_backed(view, filename=dest)

        assert not view.is_view
        assert str(view.filename) == dest
        assert view.n_obs == 50
        assert view.n_vars == 30

    def test_data_integrity(self, tmp_path):
        """Materialized view contains the correct data values."""
        adata = _make_test_adata(n_obs=50, n_var=20)
        path = str(tmp_path / "test.h5ad")
        adata.write_h5ad(path)
        backed = ad.read_h5ad(path, backed="r+")

        expected_obs_names = list(backed.obs_names[5:15])
        expected_var_names = list(backed.var_names[:10])

        view = backed[5:15, :10]
        actionet.materialize_backed(view)

        assert list(view.obs_names) == expected_obs_names
        assert list(view.var_names) == expected_var_names

    def test_bool_view_materialization_preserves_selection(self, backed_adata):
        """Boolean-backed views materialize to the intended obs/var subsets."""
        obs_mask = np.zeros(backed_adata.n_obs, dtype=bool)
        obs_mask[[0, 2, 5, 7, 11]] = True
        var_mask = np.zeros(backed_adata.n_vars, dtype=bool)
        var_mask[[1, 4, 9, 15]] = True

        view = backed_adata[obs_mask, var_mask]
        expected_obs_names = list(backed_adata.obs_names[obs_mask])
        expected_var_names = list(backed_adata.var_names[var_mask])

        actionet.materialize_backed(view)

        assert not view.is_view
        assert list(view.obs_names) == expected_obs_names
        assert list(view.var_names) == expected_var_names

    def test_custom_filename_failure_keeps_existing_file(self, backed_adata, tmp_path, monkeypatch):
        """Writer failures must not delete or truncate a pre-existing destination."""
        view = backed_adata[:20, :10]
        dest = str(tmp_path / "existing_dest.h5ad")
        original_payload = b"existing-content"
        with open(dest, "wb") as fh:
            fh.write(original_payload)

        def _boom(*args, **kwargs):
            raise RuntimeError("synthetic write failure")

        monkeypatch.setattr(rewrite, "write_object", _boom)

        with pytest.raises(RuntimeError, match="synthetic"):
            actionet.materialize_backed(view, filename=dest)

        assert os.path.exists(dest)
        with open(dest, "rb") as fh:
            assert fh.read() == original_payload


# ---------------------------------------------------------------------------
# subset_anndata on backed views
# ---------------------------------------------------------------------------

class TestSubsetAnndataBackedView:
    def test_inplace_no_extra_subset(self, backed_adata):
        """subset_anndata on a view with no extra idx materializes the view."""
        view = backed_adata[10:30, :20]
        actionet.subset_anndata(view, inplace=True)

        assert not view.is_view
        assert view.isbacked
        assert view.n_obs == 20
        assert view.n_vars == 20

    def test_inplace_with_extra_subset(self, backed_adata):
        """subset_anndata on a view with additional obs_idx works."""
        view = backed_adata[10:30, :20]
        extra_obs = np.array([0, 2, 4], dtype=np.int64)

        actionet.subset_anndata(view, obs_idx=extra_obs, inplace=True)

        assert not view.is_view
        assert view.n_obs == 3
        assert view.n_vars == 20

    def test_not_inplace_returns_new(self, backed_adata):
        """subset_anndata(view, inplace=False) without output_file returns in-memory."""
        view = backed_adata[10:30, :20]
        obs_sel = np.array([0, 5, 10], dtype=np.int64)

        result = actionet.subset_anndata(view, obs_idx=obs_sel, inplace=False)

        assert result is not None
        assert result.n_obs == 3
        assert result.n_vars == 20
        assert not result.isbacked  # in-memory when output_file=None
        assert not result.is_view

        assert backed_adata.shape == (200, 100)

    def test_view_not_inplace_no_output_file_returns_inmemory(self, backed_adata):
        """Backed view + inplace=False + output_file=None → in-memory, parent unchanged."""
        view = backed_adata[:50, :30]

        result = actionet.subset_anndata(view, inplace=False)

        assert result is not None
        assert result.n_obs == 50
        assert result.n_vars == 30
        assert not result.isbacked
        assert backed_adata.shape == (200, 100)

    def test_view_not_inplace_with_output_file_returns_backed(self, backed_adata, tmp_path):
        """Backed view + inplace=False + output_file=path → backed at given path."""
        view = backed_adata[:50, :30]
        out_path = str(tmp_path / "view_out.h5ad")

        result = actionet.subset_anndata(view, inplace=False, output_file=out_path)

        assert result is not None
        assert result.n_obs == 50
        assert result.n_vars == 30
        assert result.isbacked
        assert not result.is_view
        assert str(result.filename) == out_path
        assert backed_adata.shape == (200, 100)
        result.file.close()


# ---------------------------------------------------------------------------
# Backed rewrite payload/regression checks
# ---------------------------------------------------------------------------

class TestBackedRewriteRegressions:
    def test_mixed_csr_index_dtypes_are_normalized_without_source_mutation(self):
        source = sp.csr_matrix(
            np.array(
                [
                    [1.0, 0.0, 2.0, 0.0],
                    [0.0, 3.0, 0.0, 4.0],
                    [5.0, 0.0, 0.0, 6.0],
                ]
            )
        )
        source.indptr = source.indptr.astype(np.int64)
        assert source.indices.dtype == np.int32
        assert source.indptr.dtype == np.int64

        normalized = python_writers._normalize_scipy_sparse_for_row_slicing(source)

        assert sp.isspmatrix_csr(normalized)
        assert normalized.indices.dtype == np.int32
        assert normalized.indptr.dtype == np.int32
        assert source.indices.dtype == np.int32
        assert source.indptr.dtype == np.int64
        assert np.shares_memory(normalized.data, source.data)
        assert np.shares_memory(normalized.indices, source.indices)
        np.testing.assert_array_equal(normalized.toarray(), source.toarray())

    def test_sparse_index_dtype_uses_int64_only_when_required(self):
        assert python_writers._sparse_index_dtype((100, 200), 1_000) == np.dtype(np.int32)
        assert python_writers._sparse_index_dtype(
            (100, python_writers._INT32_MAX + 1), 1_000
        ) == np.dtype(np.int64)
        assert python_writers._sparse_index_dtype(
            (100, 200), python_writers._INT32_MAX + 1
        ) == np.dtype(np.int64)

    def test_csc_nnz_estimation_is_orientation_safe(self):
        csr = sp.csr_matrix(
            np.array(
                [
                    [1.0, 0.0, 2.0],
                    [0.0, 3.0, 0.0],
                    [4.0, 5.0, 0.0],
                    [0.0, 0.0, 6.0],
                ]
            )
        )
        csc = csr.tocsc()
        rows = np.array([3, 0, 2], dtype=np.int64)

        assert python_writers._estimate_total_nnz(csc, rows, None) is None

        normalized = python_writers._normalize_scipy_sparse_for_row_slicing(csc)
        assert sp.isspmatrix_csr(normalized)
        assert python_writers._estimate_total_nnz(normalized, rows, None) == int(
            normalized[rows, :].nnz
        )

    def test_sparse_writer_preserves_selection_and_writes_coherent_indices(self, tmp_path):
        source = sp.csr_matrix(
            np.array(
                [
                    [1.0, 0.0, 2.0, 0.0, 3.0],
                    [0.0, 4.0, 0.0, 5.0, 0.0],
                    [6.0, 0.0, 7.0, 0.0, 8.0],
                    [0.0, 9.0, 0.0, 10.0, 0.0],
                    [11.0, 0.0, 12.0, 0.0, 13.0],
                    [0.0, 14.0, 0.0, 15.0, 0.0],
                ]
            )
        )
        source.indptr = source.indptr.astype(np.int64)
        obs_idx = np.array([5, 0, 5, 3], dtype=np.int64)
        var_idx = np.array([4, 1, 4, 0], dtype=np.int64)
        expected = source[obs_idx, :][:, var_idx].tocsr()
        events = []
        output = tmp_path / "mixed_indices.h5ad"

        with h5py.File(output, "w") as handle:
            python_writers._write_sparse_subsetted(
                handle,
                "graph",
                source,
                obs_idx,
                var_idx,
                chunk_size=3,
                profile_callback=events.append,
            )

        with h5py.File(output, "r") as handle:
            group = handle["graph"]
            actual = sp.csr_matrix(
                (group["data"][:], group["indices"][:], group["indptr"][:]),
                shape=tuple(group.attrs["shape"]),
            )
            assert group.attrs["encoding-type"] == "csr_matrix"
            assert group["indices"].dtype == np.dtype(np.int32)
            assert group["indptr"].dtype == np.dtype(np.int32)

        np.testing.assert_array_equal(actual.toarray(), expected.toarray())
        chunk_events = [event for event in events if event["event"] == "sparse_chunk"]
        assert len(chunk_events) == 2
        assert all(event["source_read_s"] >= 0 for event in chunk_events)
        assert all(event["selection_s"] >= 0 for event in chunk_events)
        assert all(event["destination_write_s"] >= 0 for event in chunk_events)
        component_event = next(
            event for event in events if event["event"] == "sparse_component"
        )
        assert component_event["nnz"] == expected.nnz
        assert component_event["chunk_size"] == 3

    def test_identity_var_selector_uses_fixed_sparse_allocation(self, tmp_path):
        source = sp.csr_matrix(np.eye(8, 5, dtype=np.float64))
        obs_idx = np.array([0, 2, 4, 6], dtype=np.int64)
        var_idx = np.arange(source.shape[1], dtype=np.int64)
        events = []

        with h5py.File(tmp_path / "identity_vars.h5ad", "w") as handle:
            python_writers._write_sparse_subsetted(
                handle,
                "X",
                source,
                obs_idx,
                var_idx,
                chunk_size=2,
                profile_callback=events.append,
            )

        chunks = [event for event in events if event["event"] == "sparse_chunk"]
        assert chunks
        assert all(event["selection_s"] == 0.0 for event in chunks)
        component = next(event for event in events if event["event"] == "sparse_component")
        assert component["fixed_allocation"] is True

    def test_filtered_writer_profiles_components_flush_and_close(self, tmp_path):
        adata = _make_test_adata(n_obs=30, n_var=12)
        graph = sp.eye(30, format="csr", dtype=np.float64)
        graph.indptr = graph.indptr.astype(np.int64)
        adata.obsp["graph"] = graph
        source_path = str(tmp_path / "profile_source.h5ad")
        dest_path = str(tmp_path / "profile_dest.h5ad")
        backed = _write_backed(adata, source_path)
        events = []

        try:
            object_writer.write_object(
                backed,
                dest_path,
                rows=np.arange(20, dtype=np.int64),
                cols=np.arange(10, dtype=np.int64),
                chunk_size=7,
                profile_callback=events.append,
            )
        finally:
            backed.file.close()

        matrix_component_events = {"sparse_component", "dense_component"}
        component_names = {
            event["component"]
            for event in events
            if event["event"] in matrix_component_events
            or event["event"] == "component"
        }
        assert {"X", "obs", "var", "obsp/graph"}.issubset(component_names)
        assert all(
            event["hdf5_flush_s"] >= 0
            for event in events
            if event["event"] in {"component", "component_flush"}
        )
        assert any(event["event"] == "close" for event in events)
        assert any(event["event"] == "filtered_write" for event in events)

        reopened = ad.read_h5ad(dest_path, backed="r")
        assert reopened.shape == (20, 10)
        assert reopened.obsp["graph"].shape == (20, 20)
        reopened.file.close()

    def test_subset_backed_preserves_raw_payload(self, tmp_path):
        adata = _make_test_adata(n_obs=60, n_var=35)
        adata.raw = adata.copy()
        expected_raw_var_names = list(adata.raw.var_names)
        path = str(tmp_path / "raw_payload.h5ad")
        adata.write_h5ad(path)
        backed = ad.read_h5ad(path, backed="r+")

        actionet.subset_backed_inplace(
            backed,
            obs_idx=np.arange(25, dtype=np.int64),
            var_idx=np.arange(10, dtype=np.int64),
        )

        reopened = ad.read_h5ad(path, backed="r")
        assert reopened.shape == (25, 10)
        assert reopened.raw is not None
        assert reopened.raw.shape == (25, 35)
        assert list(reopened.raw.var_names) == expected_raw_var_names
        reopened.file.close()
        backed.file.close()

    @pytest.mark.parametrize("dtype", [np.float32, np.int32])
    def test_subset_backed_dense_dtype_preserved(self, tmp_path, dtype):
        adata = _make_dense_test_adata(dtype=dtype)
        path = str(tmp_path / f"dense_{np.dtype(dtype).name}.h5ad")
        backed = _write_backed(adata, path)
        dtype_before = np.dtype(backed.X.dtype)

        actionet.subset_backed_inplace(
            backed,
            obs_idx=np.arange(20, dtype=np.int64),
            var_idx=np.arange(12, dtype=np.int64),
        )

        reopened = ad.read_h5ad(path, backed="r")
        assert np.dtype(reopened.X.dtype) == dtype_before
        reopened.file.close()
        backed.file.close()

    def test_pairwise_subsetting_path_does_not_use_np_ix(self, tmp_path, monkeypatch):
        adata = _make_test_adata(n_obs=70, n_var=40)
        obs_graph = sp.random(70, 70, density=0.15, random_state=0, format="csr")
        adata.obsp["obs_graph"] = (obs_graph + obs_graph.T).tocsr()
        var_graph = sp.random(40, 40, density=0.2, random_state=1, format="csr")
        adata.varp["var_graph"] = (var_graph + var_graph.T).tocsr()

        path = str(tmp_path / "pairwise.h5ad")
        backed = _write_backed(adata, path)

        def _forbid_ix(*args, **kwargs):
            raise AssertionError("np.ix_ should not be used in pairwise rewrite path")

        monkeypatch.setattr(subset_mod.np, "ix_", _forbid_ix)

        actionet.subset_backed_inplace(
            backed,
            obs_idx=np.arange(30, dtype=np.int64),
            var_idx=np.arange(18, dtype=np.int64),
        )

        assert backed.obsp["obs_graph"].shape == (30, 30)
        assert backed.varp["var_graph"].shape == (18, 18)

    def test_native_column_subset_reports_fsync_and_bounded_chunks(self, tmp_path):
        """Non-regression for the post-write linger fix.

        A column subset produces an extendable/chunked CSR output. The native
        writer must (1) expose ``destination_fsync_seconds`` so the durable
        writeback tail is attributable, and (2) size the destination data
        chunk to a bounded byte budget instead of the former tiny 64K-element
        default (which built an enormous chunk B-tree) or an inherited
        oversized source chunk.
        """
        from actionet import _core

        rng = np.random.default_rng(7)
        matrix = sp.random(
            400, 200, density=0.25, random_state=rng, format="csr", dtype=np.float64
        )
        matrix.data = np.abs(matrix.data) + 1.0
        source_path = tmp_path / "fsync_source.h5ad"
        dest_path = tmp_path / "fsync_dest.h5ad"
        ad.AnnData(matrix).write_h5ad(source_path)
        with h5py.File(dest_path, "w"):
            pass

        rows = np.arange(400, dtype=np.int64)
        cols = np.arange(0, 200, 2, dtype=np.int64)
        stats = dict(
            _core.h5ad_subset_matrix(
                str(source_path),
                "/X",
                str(dest_path),
                "/X",
                rows,
                cols,
                max_buffer_bytes=128 * 1024 * 1024,
                gap_merge_bytes=64 * 1024,
                max_rows_per_batch=16384,
                preserve_layout=True,
                collect_span_stats=False,
            )
        )

        # (1) The durable-flush attribution must be present and non-negative.
        assert "destination_fsync_seconds" in stats
        assert stats["destination_fsync_seconds"] >= 0.0

        # (2) The output data chunk must be bounded: not the old 64K default,
        # and small relative to a 16 MiB byte budget for float64 elements.
        with h5py.File(dest_path, "r") as handle:
            data = handle["X"]["data"]
            assert data.chunks is not None
            chunk_elems = int(data.chunks[0])
            budget_elems = (16 * 1024 * 1024) // 8
            assert chunk_elems != 65536
            assert chunk_elems <= budget_elems
            # Correctness: the subset round-trips exactly.
            actual = sp.csr_matrix(
                (data[:], handle["X"]["indices"][:], handle["X"]["indptr"][:]),
                shape=tuple(handle["X"].attrs["shape"]),
            )
        np.testing.assert_array_equal(
            actual.toarray(), matrix.toarray()[rows][:, cols]
        )


# ---------------------------------------------------------------------------
# Regression: anndata 0.12+ closes the parent's HDF5 handle when
# `.to_memory()` is called on a backed view. `subset_anndata` must reopen
# the file rather than surface `ValueError: Invalid file identifier`.
# ---------------------------------------------------------------------------


class TestSubsetAfterViewToMemory:
    """`view.to_memory()` closes the parent's backing file on anndata >= 0.12.

    After that call, `adata.isbacked` still reports True and `adata.filename`
    is still set, but `adata.file._file` is a closed h5py handle. Every
    entry point in :mod:`actionet.io.subset` that captures the raw handle must
    detect and reopen it.
    """

    def _prime(self, backed_adata) -> None:
        """Force the parent's HDF5 handle closed to simulate anndata 0.12's
        ``view.to_memory()`` side effect (removed in anndata 0.13)."""
        _ = backed_adata[:10, :].to_memory()
        if backed_adata.file.is_open:
            backed_adata.file.close()
        assert backed_adata.isbacked
        assert not backed_adata.file.is_open

    def test_subset_anndata_inplace_true_after_to_memory(self, backed_adata):
        self._prime(backed_adata)
        mask = np.zeros(backed_adata.n_obs, dtype=bool)
        mask[:40] = True

        actionet.subset_anndata(backed_adata, obs_idx=mask, inplace=True)

        assert backed_adata.n_obs == 40
        assert backed_adata.isbacked

    def test_subset_anndata_inplace_false_after_to_memory(self, backed_adata):
        self._prime(backed_adata)
        mask = np.zeros(backed_adata.n_obs, dtype=bool)
        mask[:30] = True

        result = actionet.subset_anndata(backed_adata, obs_idx=mask, inplace=False)

        assert result is not None
        assert result.n_obs == 30
        assert not result.isbacked
        assert backed_adata.n_obs == 200

    def test_subset_anndata_output_file_after_to_memory(self, backed_adata, tmp_path):
        self._prime(backed_adata)
        mask = np.zeros(backed_adata.n_obs, dtype=bool)
        mask[:25] = True
        out_path = str(tmp_path / "subset_out.h5ad")

        result = actionet.subset_anndata(
            backed_adata, obs_idx=mask, inplace=False, output_file=out_path,
        )

        assert result is not None
        assert result.n_obs == 25
        assert result.isbacked
        assert str(result.filename) == out_path
        result.file.close()

    def test_subset_view_inplace_true_after_to_memory(self, backed_adata):
        """Notebook pattern: `subset_anndata(adata[mask, :])` after `.to_memory()`."""
        self._prime(backed_adata)
        mask = backed_adata.obs["group"] == "A"

        actionet.subset_anndata(backed_adata[mask, :], inplace=True)

        assert backed_adata.isbacked
        assert backed_adata.n_obs == int(mask.sum())

    def test_subset_view_inplace_false_after_to_memory(self, backed_adata):
        """Notebook pattern: `subset_anndata(adata[mask, :], inplace=False)` after `.to_memory()`."""
        self._prime(backed_adata)
        mask = backed_adata.obs["group"] == "A"
        expected_n = int(mask.sum())

        result = actionet.subset_anndata(backed_adata[mask, :], inplace=False)

        assert result is not None
        assert result.n_obs == expected_n
        assert not result.isbacked
        assert backed_adata.n_obs == 200

    def test_materialize_backed_after_to_memory(self, backed_adata):
        self._prime(backed_adata)
        view = backed_adata[10:30, :20]

        actionet.materialize_backed(view)

        assert not view.is_view
        assert view.isbacked
        assert view.n_obs == 20
        assert view.n_vars == 20

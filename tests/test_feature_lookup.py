"""Tests for feature lookup helpers and duplicate-feature semantics."""

import warnings

import numpy as np
import pandas as pd
import pytest
import anndata as ad

from actionet._feature_lookup import (
    build_first_occurrence_lookup,
    resolve_feature_space,
    resolve_requested_features,
)


class TestResolveFeatureSpace:
    def test_unique_labels(self):
        adata = ad.AnnData(
            X=np.zeros((3, 4)),
            var=pd.DataFrame(index=["A", "B", "C", "D"]),
        )
        space = resolve_feature_space(adata, None, context="test")
        assert not space.has_duplicates
        assert space.lookup == {"A": 0, "B": 1, "C": 2, "D": 3}

    def test_duplicate_labels_first_match(self):
        adata = ad.AnnData(
            X=np.zeros((2, 4)),
            var=pd.DataFrame(index=["X", "Y", "X", "Z"]),
        )
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            space = resolve_feature_space(adata, None, context="test")
        assert space.has_duplicates
        assert space.lookup["X"] == 0  # first occurrence
        assert "X" in space.duplicated_labels

        # Warning only fires when requesting a duplicated feature
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            resolve_requested_features(["Y"], space, context="test")
        assert len(w) == 0

        with warnings.catch_warnings(record=True) as w2:
            warnings.simplefilter("always")
            resolve_requested_features(["X"], space, context="test")
        assert len(w2) == 1
        assert "X" in str(w2[0].message)

    def test_custom_column(self):
        adata = ad.AnnData(
            X=np.zeros((2, 3)),
            var=pd.DataFrame({"Gene": ["foo", "bar", "baz"]}, index=["a", "b", "c"]),
        )
        space = resolve_feature_space(adata, "Gene", context="test")
        assert space.lookup == {"foo": 0, "bar": 1, "baz": 2}

    def test_missing_column_raises(self):
        adata = ad.AnnData(
            X=np.zeros((2, 3)),
            var=pd.DataFrame(index=["a", "b", "c"]),
        )
        with pytest.raises(ValueError, match="not found"):
            resolve_feature_space(adata, "no_such_col", context="test")

    @pytest.mark.parametrize("dtype", ["Int64", "Int32"])
    def test_nullable_integer_column_with_na_preserves_integer_keys(self, dtype):
        adata = ad.AnnData(
            X=np.zeros((2, 4)),
            var=pd.DataFrame(
                {"entrez": pd.array([1, pd.NA, 2, 1], dtype=dtype)},
                index=["a", "b", "c", "d"],
            ),
        )
        space = resolve_feature_space(adata, "entrez", context="test")
        assert space.lookup == {"1": 0, "2": 2}
        assert "1.0" not in space.lookup
        assert space.has_duplicates
        assert space.duplicated_labels == frozenset({"1"})
        assert build_first_occurrence_lookup(space.labels) == space.lookup

    def test_integer_categorical_with_na_preserves_integer_keys(self):
        adata = ad.AnnData(
            X=np.zeros((2, 4)),
            var=pd.DataFrame(
                {"entrez": pd.Categorical([10, None, 20, 10])},
                index=["a", "b", "c", "d"],
            ),
        )
        space = resolve_feature_space(adata, "entrez", context="test")
        assert space.lookup == {"10": 0, "20": 2}
        assert "10.0" not in space.lookup
        assert space.has_duplicates
        assert space.duplicated_labels == frozenset({"10"})
        assert build_first_occurrence_lookup(space.labels) == space.lookup


class TestResolveRequestedFeatures:
    def test_basic_matching(self):
        adata = ad.AnnData(
            X=np.zeros((2, 5)),
            var=pd.DataFrame(index=["A", "B", "C", "D", "E"]),
        )
        space = resolve_feature_space(adata, None, context="test")
        res = resolve_requested_features(["C", "A", "Z"], space, context="test")
        assert res.matched_names == ["C", "A"]
        np.testing.assert_array_equal(res.matched_indices, [2, 0])
        assert res.missing_names == ["Z"]

    def test_duplicate_request_collapsed(self):
        adata = ad.AnnData(
            X=np.zeros((2, 3)),
            var=pd.DataFrame(index=["A", "B", "C"]),
        )
        space = resolve_feature_space(adata, None, context="test")
        res = resolve_requested_features(["A", "B", "A", "B"], space, context="test")
        assert res.matched_names == ["A", "B"]
        np.testing.assert_array_equal(res.matched_indices, [0, 1])

    def test_all_missing(self):
        adata = ad.AnnData(
            X=np.zeros((2, 2)),
            var=pd.DataFrame(index=["A", "B"]),
        )
        space = resolve_feature_space(adata, None, context="test")
        res = resolve_requested_features(["X", "Y"], space, context="test")
        assert len(res.matched_names) == 0
        assert res.missing_names == ["X", "Y"]

    def test_one_name_as_a_string(self):
        adata = ad.AnnData(X=np.zeros((2, 3)), var=pd.DataFrame(index=["ABC", "A", "B"]))
        res = resolve_requested_features("ABC", resolve_feature_space(adata))
        assert res.matched_names == ["ABC"] and res.missing_names == []


def _lookup_by_loop(labels):
    """The rule, one label at a time: skip missing labels, compare as strings, first one wins."""
    lookup, repeated = {}, set()
    for i, label in enumerate(labels):
        if label is None or label is pd.NA or label != label:
            continue
        if str(label) in lookup:
            repeated.add(str(label))
        else:
            lookup[str(label)] = i
    return lookup, repeated


@pytest.mark.parametrize("labels", [
    np.array(["b", "a", None, "b", np.nan, "c", "a", "b"], dtype=object),
    np.array(["1", 1, 2.0, "2.0", None], dtype=object),
    np.array([3, 1, 3, 2]),
    np.array([0.1, np.nan, 0.1, 2.0], dtype=np.float32),
    pd.array(["x", None, "x", "y"], dtype="string"),
    pd.array([3, pd.NA, 1, 3, 2], dtype="Int64"),
    pd.Categorical(["q", None, "p", "q"]),
    pd.Categorical([3, None, 1, 3, 2]),
    ["a", "b", "a"],
    [],
], ids=[
    "objects", "mixed", "integers", "float32", "string",
    "nullable_int64", "categorical", "int_categorical", "list", "empty",
])
def test_lookup_follows_the_rule(labels):
    lookup, repeated = _lookup_by_loop(labels)
    assert build_first_occurrence_lookup(labels) == lookup
    assert list(build_first_occurrence_lookup(labels)) == list(lookup)
    if len(labels):
        adata = ad.AnnData(X=np.zeros((1, len(labels))), var=pd.DataFrame({"name": labels}))
        space = resolve_feature_space(adata, "name")
        assert space.lookup == lookup
        assert space.duplicated_labels == repeated and space.has_duplicates == bool(repeated)

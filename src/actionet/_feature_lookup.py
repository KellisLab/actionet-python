"""First-match feature lookup utilities.

Centralises feature-name resolution for all public ACTIONet functions that
accept user-supplied gene/feature names.  Mirrors R's ``unique()`` +
``match()`` first-occurrence semantics so that Python and R front-ends
produce identical index mappings.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from anndata import AnnData


@dataclass(frozen=True)
class FeatureSpace:
    """Resolved feature-label vector with first-occurrence lookup."""

    labels: np.ndarray
    """Length-``n_vars`` array of raw feature labels."""

    lookup: dict
    """``{label: first_index}`` mapping (first occurrence wins)."""

    has_duplicates: bool
    """Whether *labels* contains any duplicated entries."""

    duplicated_labels: frozenset
    """Set of label strings that appear more than once."""


def _label_strings(labels: Sequence) -> tuple[pd.Index, np.ndarray]:
    """The labels as strings, without the missing ones, and their positions."""
    if isinstance(getattr(labels, "dtype", None), pd.CategoricalDtype):
        cat = labels.cat if isinstance(labels, pd.Series) else labels
        codes = np.asarray(cat.codes)
        positions = np.flatnonzero(codes >= 0)
        cats = [str(c) for c in cat.categories]
        return pd.Index([cats[c] for c in codes[positions]], dtype=object), positions

    if (
        isinstance(labels, (pd.Series, pd.Index, pd.api.extensions.ExtensionArray))
        and pd.api.types.is_extension_array_dtype(labels.dtype)
    ):
        values = labels.to_numpy(dtype=object, na_value=None)
    elif isinstance(labels, np.ndarray):
        values = labels
    else:
        values = pd.Series(list(labels), dtype=object).to_numpy()
    positions = np.flatnonzero(~pd.isna(values))
    return pd.Index([str(label) for label in values[positions]], dtype=object), positions


def build_first_occurrence_lookup(labels: Sequence) -> dict:
    """Return ``{str(label): first_index}`` for *labels* (skipping NaN entries).

    Mirrors :func:`resolve_feature_space` semantics without requiring an
    ``AnnData`` container. Useful when only a raw label array is available.
    """
    names, positions = _label_strings(labels)
    first = ~names.duplicated()
    return dict(zip(names[first], positions[first].tolist()))


def resolve_feature_space(
    adata: AnnData,
    features_use: Optional[str] = None,
    *,
    context: str = "",
) -> FeatureSpace:
    """Build a first-occurrence lookup map over the feature-label vector.

    Parameters
    ----------
    adata
        Annotated data object.
    features_use
        Column in ``adata.var`` to use.  ``None`` uses ``adata.var_names``.
    context
        Human-readable caller name included in duplicate warnings.

    Returns
    -------
    FeatureSpace
    """
    if features_use is None:
        series = adata.var_names
    else:
        if features_use not in adata.var.columns:
            raise ValueError(f"Column '{features_use}' not found in adata.var")
        series = adata.var[features_use]

    if isinstance(series.dtype, pd.CategoricalDtype):
        cat = series.cat if isinstance(series, pd.Series) else series
        codes = np.asarray(cat.codes)
        positions = np.flatnonzero(codes >= 0)
        cats = [str(c) for c in cat.categories]
        names = pd.Index([cats[c] for c in codes[positions]], dtype=object)
        if positions.size == codes.size:
            labels = series.to_numpy()
        else:
            raw_cats = cat.categories.to_numpy(dtype=object)
            labels = np.full(codes.size, None, dtype=object)
            labels[positions] = raw_cats[codes[positions]]
    elif pd.api.types.is_extension_array_dtype(series.dtype):
        labels = series.to_numpy(dtype=object, na_value=None)
        names, positions = _label_strings(labels)
    else:
        labels = series.to_numpy()
        names, positions = _label_strings(labels)

    repeated = names.duplicated()
    duplicated_labels = frozenset(names[repeated])
    return FeatureSpace(
        labels=labels,
        lookup=dict(zip(names[~repeated], positions[~repeated].tolist())),
        has_duplicates=bool(duplicated_labels),
        duplicated_labels=duplicated_labels,
    )


@dataclass(frozen=True)
class ResolvedFeatures:
    """Result of matching requested feature names against a FeatureSpace."""

    matched_names: List[str]
    """Feature names that were found, in first-request order (deduplicated)."""

    matched_indices: np.ndarray
    """Corresponding column indices (int64), same length as *matched_names*."""

    missing_names: List[str]
    """Requested names that were not found."""


def resolve_requested_features(
    requested: Union[str, Sequence[str]],
    space: FeatureSpace,
    *,
    context: str = "",
) -> ResolvedFeatures:
    """Match requested feature names against a :class:`FeatureSpace`.

    Duplicate requested names are collapsed to first occurrence (matching R).

    Parameters
    ----------
    requested
        User-supplied feature name or names.
    space
        Feature space from :func:`resolve_feature_space`.
    context
        Human-readable caller name for warning/error messages.

    Returns
    -------
    ResolvedFeatures
    """
    if isinstance(requested, str):
        requested = [requested]
    seen: set = set()
    matched_names: list = []
    matched_indices: list = []
    missing_names: list = []

    for name in requested:
        name_str = str(name)
        if name_str in seen:
            continue
        seen.add(name_str)
        idx = space.lookup.get(name_str)
        if idx is not None:
            matched_names.append(name_str)
            matched_indices.append(idx)
        else:
            missing_names.append(name_str)

    if missing_names:
        ctx = f" ({context})" if context else ""
        warnings.warn(
            f"Features missing{ctx}: {', '.join(missing_names)}",
            UserWarning,
            stacklevel=3,
        )

    if space.has_duplicates:
        hit_dups = [n for n in matched_names if n in space.duplicated_labels]
        if hit_dups:
            ctx = f" ({context})" if context else ""
            warnings.warn(
                f"Requested features have duplicate entries in the feature "
                f"labels{ctx}; using first occurrence for: "
                f"{', '.join(hit_dups)}",
                UserWarning,
                stacklevel=3,
            )

    return ResolvedFeatures(
        matched_names=matched_names,
        matched_indices=np.array(matched_indices, dtype=np.int64) if matched_indices else np.array([], dtype=np.int64),
        missing_names=missing_names,
    )

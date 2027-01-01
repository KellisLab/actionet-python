"""QC plotting utilities for ACTIONet."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from .utils import build_discrete_color_map, sort_categories

if TYPE_CHECKING:
    from ..io.matrix_source import MatrixSource
    from ..io.lazy_transform import LazyTransform


# ---------------------------------------------------------------------------
# Mitochondrial feature helpers (mirrors R .get_mito_feats)
# ---------------------------------------------------------------------------

#: Species aliases accepted by :func:`get_mito_feats`.
_SPECIES_ALIASES: dict[str, str] = {
    "human": "hsapiens",
    "mouse": "mmusculus",
    "hsapiens": "hsapiens",
    "mmusculus": "mmusculus",
}

#: Supported ``id_type`` values and the matching column in the feature table.
_ID_TYPE_COLUMNS: dict[str, str] = {
    "gene_name": "gene_name",
    "ensembl_id": "ensembl_id",
}


def get_mito_feats(
    id_type: Literal["gene_name", "ensembl_id"] = "gene_name",
    species: Literal["hsapiens", "mmusculus", "human", "mouse"] = "hsapiens",
    protein_coding: bool = False,
) -> list[str]:
    """Return the mitochondrial genes of human or mouse.

    The 37 genes of the mitochondrial genome in the Ensembl annotation: 13 protein-coding, 22 tRNA
    and 2 rRNA genes, from a table that comes with the package.

    Parameters
    ----------
    id_type : str
        One of `"gene_name"` or `"ensembl_id"`.
        Identifiers: gene symbols (`MT-ND1` in human, `mt-Nd1` in mouse) or Ensembl gene IDs.
    species : str
        One of `"hsapiens"`, `"mmusculus"`, `"human"` or `"mouse"`.
        Organism.
    protein_coding : bool
        Return only the 13 protein-coding genes.

    Returns
    -------
    list of str
        The identifiers of the genes.

    Raises
    ------
    ValueError
        For an unknown `id_type` or `species`.

    See Also
    --------
    - [`get_feature_abundance`][actionet.get_feature_abundance]: The fraction of counts of the genes
      in every cell.
    - [`plot_mito_violin`][actionet.plot_mito_violin]: Plot that fraction.

    Examples
    --------
    >>> import actionet as an
    >>> an.get_mito_feats(species="mouse", protein_coding=True)[:2]
    ['mt-Nd1', 'mt-Nd2']
    """
    id_type_lower = id_type.lower()
    if id_type_lower not in _ID_TYPE_COLUMNS:
        raise ValueError(
            f"id_type must be one of {list(_ID_TYPE_COLUMNS)}; got {id_type!r}."
        )

    species_lower = species.lower()
    if species_lower not in _SPECIES_ALIASES:
        raise ValueError(
            f"species must be one of {list(_SPECIES_ALIASES)}; got {species!r}."
        )
    canonical_species = _SPECIES_ALIASES[species_lower]

    from .._data import load_mito_features

    # The table `mito_human_mouse_biomart_240924` of actionet-r (R/sysdata.rda), as a CSV.
    df = load_mito_features()
    mask = df["species"] == canonical_species
    if protein_coding:
        mask = mask & (df["feature_type"] == "protein_coding")

    col = _ID_TYPE_COLUMNS[id_type_lower]
    return df.loc[mask, col].tolist()


# ---------------------------------------------------------------------------
# Feature-abundance computation (mirrors R getFeatureAbundance)
# ---------------------------------------------------------------------------

def _resolve_feature_indices(
    adata: AnnData,
    features: Union[str, Sequence[str], None],
    features_use: Optional[str] = None,
) -> Optional[np.ndarray]:
    """Return column indices for ``features``, or ``None`` when ``features="all"``.

    Parameters
    ----------
    adata
        AnnData object.
    features
        ``"all"`` to use all features; otherwise a sequence of feature names
        matched against the label vector selected by ``features_use``.
        Features not present in the label vector are silently skipped
        (matching R ``which(features_use %in% features)`` semantics).
    features_use
        Column of ``adata.var`` whose values are used as feature labels.
        ``None`` (default) uses ``adata.var_names`` (the index).

    Raises
    ------
    ValueError
        If ``features_use`` is not a column in ``adata.var``, if ``features``
        is empty, or if *none* of the requested features matched at all.
    """
    if features is None or (isinstance(features, str) and features == "all"):
        return None

    feat_list = [features] if isinstance(features, str) else list(features)
    if len(feat_list) == 0:
        raise ValueError("'features' must be 'all' or a non-empty list of feature names.")

    from .._feature_lookup import resolve_feature_space

    space = resolve_feature_space(adata, features_use, context="qc._resolve_feature_indices")
    label_desc = "adata.var_names" if features_use is None else f"adata.var['{features_use}']"

    found = np.array(
        [space.lookup[f] for f in feat_list if f in space.lookup],
        dtype=np.int64,
    )

    if found.size == 0:
        missing_sample = [f for f in feat_list if f not in space.lookup]
        raise ValueError(
            f"No features matched {label_desc}. "
            f"First few requested: {missing_sample[:5]}"
            + (" ..." if len(missing_sample) > 5 else "")
        )

    return found


def _apply_lazy_transform_to_block(
    block,
    row_slice: slice,
    row_scale_factors: np.ndarray,
    apply_log1p: bool,
    log_scale: float,
):
    """Apply lazy logcount transform to a single row block (in-place safe).

    A sparse block stays sparse: the transform keeps zeros.
    """
    scales = row_scale_factors[row_slice]  # (n_rows,)
    if sp.issparse(block):
        block = block.tocsr().astype(np.float64)
        block.data *= np.repeat(scales, np.diff(block.indptr))
        if apply_log1p:
            np.log1p(block.data, out=block.data)
            block.data *= log_scale
        return block
    block = np.asarray(block, dtype=np.float64)
    block = block * scales[:, np.newaxis]
    if apply_log1p:
        np.log1p(block, out=block)
        if log_scale != 1.0:
            block *= log_scale
    return block


def get_feature_abundance(
    adata: AnnData,
    features: Union[str, Sequence[str]] = "all",
    *,
    features_use: Optional[str] = None,
    nonzero: bool = False,
    metric: Literal["counts", "fraction", "percent", "ratio"] = "counts",
    layer: Optional[str] = None,
    lazy_transform: Optional["LazyTransform"] = None,
    groupby: Optional[str] = None,
    groups_use: Optional[Sequence[str]] = None,
    backed_chunk_size: int = 8192,
) -> Union[np.ndarray, dict[str, np.ndarray]]:
    """Compute a statistic of a set of features in every cell, such as its fraction of the counts.

    The matrix is read in blocks of rows, so a backed `adata` is not loaded into memory; it may be
    opened read-only.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    features : str or list of str
        Names of the features, or `"all"` (with `metric="counts"` only). Names that are not found
        are left out.
    features_use : str or None
        Column of `adata.var` with the names that `features` are matched against. `None` uses
        `adata.var_names`.
    nonzero : bool
        Count the nonzero values instead of summing them.
    metric : str
        Statistic of every cell: the sum over `features` (`"counts"`), its fraction of the sum over
        all features (`"fraction"`, or `"percent"`), or its ratio to the sum over the other
        features (`"ratio"`). Cells with a zero denominator get 0.
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]).
    lazy_transform : LazyTransform or None
        Normalization of a backed `X` as it is read, from
        [`create_lazy_transform`][actionet.create_lazy_transform]; not for layers or in-memory data.
        The statistic is then computed from the normalized values.
    groupby : str or None
        Column of `adata.obs` with groups of cells. `None` returns the values of all cells in one
        array.
    groups_use : list of str or None
        Groups of `groupby` to return. `None` returns all.
    backed_chunk_size : int
        Largest number of rows read at a time. With `lazy_transform` a block is dense, up to
        `backed_chunk_size` x genes values of 8 bytes.

    Returns
    -------
    numpy.ndarray or dict
        The statistic of every cell (`float64`). With `groupby`, a dict from group to the values of
        its cells, the groups in the order in which they first appear.

    Raises
    ------
    ValueError
        If `features="all"` with a `metric` other than `"counts"`, no feature is found, or `groupby`
        is not in `adata.obs`; if `lazy_transform` is given with `layer` or for an in-memory
        `adata`.

    See Also
    --------
    - [`get_mito_feats`][actionet.get_mito_feats]: The mitochondrial genes.
    - [`plot_qc_violin`][actionet.plot_qc_violin]: Plot the statistic by group.

    Examples
    --------
    >>> import actionet as an
    >>> mito = an.get_mito_feats(species="human")
    >>> adata.obs["pct_mito"] = an.get_feature_abundance(adata, mito, metric="percent")
    """
    from ..io.matrix_source import MatrixSource
    from ..io.lazy_transform import _validate_lazy_transform, _resolve_lazy_backed_transform

    if isinstance(features, str) and features == "all" and metric != "counts":
        raise ValueError(
            "metric must be 'counts' when features='all'. "
            "Use a feature list for fraction/percent/ratio metrics."
        )

    _validate_lazy_transform(lazy_transform, layer=layer, source=MatrixSource(adata, layer=layer))

    source = MatrixSource(adata, layer=layer)
    col_indices = _resolve_feature_indices(adata, features, features_use=features_use)

    # Resolve lazy transform scales (None if not used)
    row_scale_factors: Optional[np.ndarray] = None
    apply_log1p = False
    log_scale = 1.0
    if lazy_transform is not None:
        row_scale_factors, apply_log1p, log_scale = _resolve_lazy_backed_transform(
            source,
            lazy_transform=lazy_transform,
        )

    # --- streaming pass 1: per-cell total sum (needed for fraction / ratio) ---
    if metric in ("fraction", "percent", "ratio"):
        total_sums = _streaming_row_sums(
            source,
            col_indices=None,  # always total
            nonzero=nonzero,
            row_scale_factors=row_scale_factors,
            apply_log1p=apply_log1p,
            log_scale=log_scale,
            backed_chunk_size=backed_chunk_size,
        )
    else:
        total_sums = None

    # --- streaming pass 2: per-cell feature sum ---
    feature_sums = _streaming_row_sums(
        source,
        col_indices=col_indices,
        nonzero=nonzero,
        row_scale_factors=row_scale_factors,
        apply_log1p=apply_log1p,
        log_scale=log_scale,
        backed_chunk_size=backed_chunk_size,
    )

    # --- compute metric ---
    if metric == "counts":
        per_cell = feature_sums
    elif metric == "fraction":
        per_cell = np.divide(
            feature_sums, total_sums,
            out=np.zeros_like(feature_sums),
            where=total_sums > 0,
        )
    elif metric == "percent":
        per_cell = 100.0 * np.divide(
            feature_sums, total_sums,
            out=np.zeros_like(feature_sums),
            where=total_sums > 0,
        )
    elif metric == "ratio":
        denom = total_sums - feature_sums
        per_cell = np.divide(
            feature_sums, denom,
            out=np.zeros_like(feature_sums),
            where=denom > 0,
        )
    else:
        raise ValueError(f"Unknown metric: {metric!r}")

    # --- split by group if requested ---
    if groupby is None:
        return per_cell

    if groupby not in adata.obs:
        raise ValueError(f"groupby '{groupby}' not found in adata.obs.")

    labels = adata.obs[groupby].astype(str)
    unique_labels = list(dict.fromkeys(labels))  # insertion-order unique

    if groups_use is not None:
        groups_use_set = set(str(g) for g in groups_use)
        unique_labels = [g for g in unique_labels if g in groups_use_set]

    out: dict[str, np.ndarray] = {}
    for grp in unique_labels:
        mask = labels == grp
        out[grp] = per_cell[mask.to_numpy()]

    return out


def _streaming_row_sums(
    source: "MatrixSource",
    *,
    col_indices: Optional[np.ndarray],
    nonzero: bool,
    row_scale_factors: Optional[np.ndarray],
    apply_log1p: bool,
    log_scale: float,
    backed_chunk_size: int,
) -> np.ndarray:
    """Stream-compute per-row sums with optional column subset, binarisation, and transform."""
    out = np.zeros(source.n_obs, dtype=np.float64)

    for chunk in source.iter_row_chunks(chunk_size=backed_chunk_size, col_indices=col_indices):
        block = chunk.block
        start, end = chunk.start, chunk.end

        # Apply lazy transform before any other operation (only when scales are given)
        if row_scale_factors is not None:
            block = _apply_lazy_transform_to_block(
                block,
                slice(start, end),
                row_scale_factors,
                apply_log1p,
                log_scale,
            )
        elif not sp.issparse(block):
            block = np.asarray(block, dtype=np.float64)

        if nonzero:
            if sp.issparse(block) and row_scale_factors is not None:
                # As for a dense block: a stored value counts if it is above 0 once transformed.
                block.data = (block.data > 0).astype(np.float64)
                out[start:end] = np.asarray(block.sum(axis=1)).ravel()
                continue
            if sp.issparse(block):
                # Note: getnnz counts stored entries. For raw AnnData counts
                # (non-negative, no explicit zeros) this matches (block > 0).sum.
                out[start:end] = np.asarray(block.getnnz(axis=1)).ravel().astype(np.float64, copy=False)
                continue
            block = (block > 0).astype(np.float64)

        if sp.issparse(block):
            out[start:end] = np.asarray(block.sum(axis=1)).ravel()
        else:
            out[start:end] = np.asarray(block, dtype=np.float64).sum(axis=1)

    return out


# ---------------------------------------------------------------------------
# Shared helpers (also used by the legacy keys path)
# ---------------------------------------------------------------------------

def _resolve_group_labels(
    adata: AnnData, groupby: Optional[str]
) -> tuple[pd.Series, list[str]]:
    if groupby is None:
        labels = pd.Series(["all"] * adata.n_obs)
    else:
        if groupby not in adata.obs:
            raise ValueError(f"groupby '{groupby}' not found in adata.obs.")
        labels = adata.obs[groupby]
    labels = labels.astype("category")
    if labels.isna().any():
        labels = labels.cat.add_categories(["NA"]).fillna("NA")
    categories = sort_categories(list(labels.cat.categories))
    return labels.astype(str), categories


def _resolve_values(
    adata: AnnData, key: Union[str, Sequence, np.ndarray, pd.Series]
) -> np.ndarray:
    if isinstance(key, str):
        if key not in adata.obs:
            raise ValueError(f"key '{key}' not found in adata.obs.")
        return pd.to_numeric(adata.obs[key], errors="coerce").to_numpy()
    values = np.asarray(key)
    if values.shape[0] != adata.n_obs:
        raise ValueError("values length does not match number of observations.")
    return values.astype(float)


def _normalize_keys(
    keys: Union[str, Sequence[Union[str, Sequence, np.ndarray, pd.Series]], np.ndarray, pd.Series]
) -> list[Union[str, Sequence, np.ndarray, pd.Series]]:
    if isinstance(keys, str):
        return [keys]
    if isinstance(keys, (np.ndarray, pd.Series)):
        return [keys]
    return list(keys)


def _dispatch_multi_keys(
    plot_fn,
    adata: AnnData,
    keys,
    /,
    **kwargs: Any,
):
    """If ``keys`` expands to more than one key, recurse per key and return a dict.

    Returns ``None`` when there is nothing to dispatch (single-key case), so
    the caller falls through to the normal single-plot code path.
    """
    if keys is None:
        return None
    key_list = _normalize_keys(keys)
    if len(key_list) <= 1:
        return None
    figures: dict[str, Any] = {}
    for i, key in enumerate(key_list):
        name = key if isinstance(key, str) else getattr(key, "name", None)
        name = f"values_{i}" if name is None else str(name)
        if name in figures:
            name = f"{name}_{i}"
        figures[name] = plot_fn(adata, keys=key, **kwargs)
    return figures


def _apply_log_transform(values: np.ndarray, log_trans: str) -> np.ndarray:
    if log_trans == "none":
        return values
    # Zeros become 1 (and so plot as 0), as in R's plotFeatureDist.
    safe = values.copy()
    safe[safe == 0] = 1
    if log_trans == "log":
        return np.log(safe)
    if log_trans == "log2":
        return np.log2(safe)
    if log_trans == "log10":
        return np.log10(safe)
    raise ValueError("log_trans must be one of 'none', 'log', 'log2', 'log10'.")


# ---------------------------------------------------------------------------
# Shared data computation (used by both lets-plot and raster entry points)
# ---------------------------------------------------------------------------

def _compute_violin_data(
    adata: AnnData,
    *,
    features: Union[str, Sequence[str], None],
    groupby: Optional[str],
    features_use: Optional[str],
    metric: Literal["counts", "fraction", "percent", "ratio"],
    nonzero: bool,
    log_trans: Literal["none", "log", "log2", "log10"],
    layer: Optional[str],
    lazy_transform: Optional["LazyTransform"],
    groups_use: Optional[Sequence[str]],
    backed_chunk_size: int,
    keys: Optional[Union[str, Sequence[Union[str, Sequence, np.ndarray, pd.Series]], np.ndarray, pd.Series]],
    y_label: Optional[str],
) -> Union[list[tuple[pd.Series, np.ndarray, list[str], str]], None]:
    """Compute violin data, returning a list of (labels, values, categories, y_label) tuples.

    Returns None when ``keys`` contains multiple entries (caller must recurse).
    Otherwise returns a single-element list with the prepared tuple.
    """
    if keys is not None:
        key_list = _normalize_keys(keys)
        if len(key_list) > 1:
            return None  # signal caller to recurse per-key

        key = key_list[0]
        per_cell = _resolve_values(adata, key)
        per_cell = _apply_log_transform(per_cell, log_trans)
        labels, categories = _resolve_group_labels(adata, groupby)

        if groups_use is not None:
            groups_use_set = set(str(g) for g in groups_use)
            mask = labels.isin(groups_use_set)
            labels = labels[mask]
            per_cell = per_cell[mask.to_numpy()]
            categories = [c for c in categories if c in groups_use_set]

        eff_y = (key if isinstance(key, str) else "value") if y_label is None else y_label
        return [(labels, per_cell, categories, eff_y)]

    # On-the-fly computation path
    eff_features: Union[str, Sequence[str]] = "all" if features is None else features

    abundance = get_feature_abundance(
        adata,
        features=eff_features,
        features_use=features_use,
        nonzero=nonzero,
        metric=metric,
        layer=layer,
        lazy_transform=lazy_transform,
        groupby=groupby,
        groups_use=groups_use,
        backed_chunk_size=backed_chunk_size,
    )

    if y_label is None:
        eff_y = f"{log_trans}({metric})" if log_trans != "none" else metric
    else:
        eff_y = y_label

    if groupby is None:
        all_values = _apply_log_transform(np.asarray(abundance, dtype=np.float64), log_trans)
        labels = pd.Series(["all"] * adata.n_obs, dtype=str)
        categories: list[str] = ["all"]
        if groups_use is not None:
            if "all" not in [str(g) for g in groups_use]:
                labels = pd.Series([], dtype=str)
                all_values = np.array([], dtype=np.float64)
                categories = []
        return [(labels, all_values, categories, eff_y)]

    assert isinstance(abundance, dict)
    categories = sort_categories(list(abundance.keys()))
    all_labels: list[str] = []
    all_values_list: list[np.ndarray] = []
    for grp in categories:
        vals = _apply_log_transform(np.asarray(abundance[grp], dtype=np.float64), log_trans)
        all_labels.extend([grp] * len(vals))
        all_values_list.append(vals)

    labels_s = pd.Series(all_labels, dtype=str)
    values_arr = np.concatenate(all_values_list) if all_values_list else np.array([], dtype=np.float64)
    return [(labels_s, values_arr, categories, eff_y)]


# ---------------------------------------------------------------------------
# Main plotting function
# ---------------------------------------------------------------------------

def plot_qc_violin(
    adata: AnnData,
    # --- on-the-fly computation path (mirrors R plotFeatureDist) ---
    features: Union[str, Sequence[str], None] = None,
    groupby: Optional[str] = None,
    features_use: Optional[str] = None,
    metric: Literal["counts", "fraction", "percent", "ratio"] = "counts",
    nonzero: bool = False,
    log_trans: Literal["none", "log", "log2", "log10"] = "none",
    layer: Optional[str] = None,
    lazy_transform: Optional["LazyTransform"] = None,
    groups_use: Optional[Sequence[str]] = None,
    backed_chunk_size: int = 8192,
    # --- precomputed path (legacy / fast path) ---
    keys: Optional[Union[str, Sequence[Union[str, Sequence, np.ndarray, pd.Series]], np.ndarray, pd.Series]] = None,
    # --- visual options ---
    palette: Optional[Union[str, Sequence[str], dict]] = None,
    title: Optional[str] = None,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    fig_size: tuple[float, float] = (6, 4),
    fig_dpi: float = 100.0,
    boxplot: bool = True,
    legend: bool = False,
):
    """Plot the distribution of a per-cell statistic as violins, one per group, with lets-plot.

    The statistic is computed from the matrix by
    [`get_feature_abundance`][actionet.get_feature_abundance] (by default the total counts), or
    read from `adata.obs` with `keys`. The matrix is only read, so a backed `adata` may be opened
    read-only. Needs the [`plotting` extra][plotting] (`pip install ".[plotting]"`).

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    features : str or list of str or None
        Names of the features, or `"all"` (with `metric="counts"` only). Names that are not found
        are left out. `None` uses `"all"`.
    groupby : str or None
        Column of `adata.obs` with groups of cells, one violin each, in numeric order if the groups
        are numbers and in alphabetical order otherwise. `None` draws one violin of all cells.
    features_use : str or None
        Column of `adata.var` with the names that `features` are matched against. `None` uses
        `adata.var_names`.
    metric : str
        Statistic of every cell: the sum over `features` (`"counts"`), its fraction of the sum over
        all features (`"fraction"`, or `"percent"`), or its ratio to the sum over the other
        features (`"ratio"`). Cells with a zero denominator get 0.
    nonzero : bool
        Count the nonzero values instead of summing them.
    log_trans : str
        One of `"none"`, `"log"`, `"log2"` or `"log10"`.
        Logarithm of the plotted values. Zeros are replaced by 1 first, and so are plotted as 0.
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]).
    lazy_transform : LazyTransform or None
        Normalization of a backed `X` as it is read, from
        [`create_lazy_transform`][actionet.create_lazy_transform]; not for layers or in-memory data.
        The statistic is then computed from the normalized values.
    groups_use : list of str or None
        Groups of `groupby` to plot. `None` plots all.
    backed_chunk_size : int
        Largest number of rows read at a time. With `lazy_transform` a block is dense, up to
        `backed_chunk_size` x genes values of 8 bytes.
    keys : str or array_like of float or list of str or None
        Values to plot instead: a column of `adata.obs`, or one value per cell. A list of columns
        gives one figure each. `features`, `features_use`, `metric`, `nonzero`, `layer`,
        `lazy_transform` and `backed_chunk_size` are then not used.
    palette : str or list of str or dict or None
        Colors of the categories: `"tab20"`, `"Set1"`, `"Set2"` or `"Set3"`, a list of colors, or a
        dict from category to color. A short list is repeated; categories missing from a dict, and
        other names, get the colors of `"tab20"`. `None` uses `"tab20"`.
    title : str or None
        Title of the figure. `None` for no title.
    x_label : str or None
        Label of the x axis. `None` for no label.
    y_label : str or None
        Label of the y axis. `None` uses the column of `keys` (`"value"` for an array), or the
        metric, such as `"fraction"` or `"log10(counts)"`.
    fig_size : tuple of float
        Size of the figure in inches, (width, height).
    fig_dpi : float
        Dots per inch; the figure is `fig_size` times `fig_dpi` pixels.
    boxplot : bool
        Draw a box plot inside every violin.
    legend : bool
        Show the legend.

    Returns
    -------
    lets_plot.plot.core.PlotSpec or dict
        The lets-plot figure; with several `keys`, a dict from key to figure. A notebook shows it;
        `to_png(path)` and `to_pdf(path)` save it.

    Raises
    ------
    ValueError
        If `groupby` or a key is not in `adata.obs`, or no feature is found; if `features` is
        `"all"` with a `metric` other than `"counts"`; if `lazy_transform` is given with `layer` or
        for an in-memory `adata`.
    ImportError
        If lets-plot is not installed.

    Warns
    -----
    UserWarning
        If `palette` has fewer colors than there are groups (colors repeat).

    See Also
    --------
    - [`plot_qc_violin_raster`][actionet.plot_qc_violin_raster]: The same plot with matplotlib.
    - [`plot_mito_violin`][actionet.plot_mito_violin]: The mitochondrial fraction.
    - [`get_feature_abundance`][actionet.get_feature_abundance]: The statistic itself.

    Examples
    --------
    >>> import actionet as an
    >>> an.plot_qc_violin(adata, groupby="assigned_archetype", log_trans="log10")
    """
    multi = _dispatch_multi_keys(
        plot_qc_violin,
        adata,
        keys,
        groupby=groupby,
        groups_use=groups_use,
        palette=palette,
        log_trans=log_trans,
        title=title,
        x_label=x_label,
        y_label=y_label,
        fig_size=fig_size,
        fig_dpi=fig_dpi,
        boxplot=boxplot,
        legend=legend,
    )
    if multi is not None:
        return multi

    data = _compute_violin_data(
        adata,
        features=features,
        groupby=groupby,
        features_use=features_use,
        metric=metric,
        nonzero=nonzero,
        log_trans=log_trans,
        layer=layer,
        lazy_transform=lazy_transform,
        groups_use=groups_use,
        backed_chunk_size=backed_chunk_size,
        keys=keys,
        y_label=y_label,
    )
    assert data is not None
    labels, values, categories, eff_y = data[0]

    return _build_violin_plot(
        labels=labels,
        values=values,
        categories=categories,
        palette=palette,
        title=title,
        x_label=x_label,
        y_label=eff_y,
        fig_size=fig_size,
        fig_dpi=fig_dpi,
        boxplot=boxplot,
        legend=legend,
    )


# ---------------------------------------------------------------------------
# lets-plot rendering helper
# ---------------------------------------------------------------------------

def _build_violin_plot(
    *,
    labels: pd.Series,
    values: np.ndarray,
    categories: list[str],
    palette,
    title: Optional[str],
    x_label: Optional[str],
    y_label: Optional[str],
    fig_size: tuple[float, float],
    fig_dpi: float,
    boxplot: bool,
    legend: bool,
):
    """Construct a lets-plot violin figure from long-form data."""
    try:
        from lets_plot import (
            aes,
            element_rect,
            element_text,
            geom_boxplot,
            geom_violin,
            ggplot,
            ggsize,
            labs,
            scale_fill_manual,
            scale_x_discrete,
            theme,
        )
    except ImportError as exc:
        raise ImportError("lets-plot is required for QC violin plotting.") from exc

    plot_df = pd.DataFrame({"label": labels.to_numpy(), "value": values})
    plot_df["label"] = plot_df["label"].astype(str)

    color_map = build_discrete_color_map(categories, palette)
    color_map = {str(k): v for k, v in color_map.items()}

    base = ggplot(plot_df, aes(x="label", y="value", fill="label"))
    base = base + geom_violin(scale="width")
    if boxplot:
        base = base + geom_boxplot(width=0.2, fill="white", alpha=0.7, outlier_size=0.5)
    base = base + scale_fill_manual(values=color_map)
    base = base + scale_x_discrete(limits=[str(c) for c in categories])

    plot = base + labs(
        x="" if x_label is None else x_label,
        y="" if y_label is None else y_label,
    )
    plot = plot + theme(
        axis_text_x=element_text(angle=90, vjust=0.5, hjust=1),
        panel_border=element_rect(color="black", fill=None),
        legend_position="right" if legend else "none",
    )

    width_px = float(fig_size[0]) * fig_dpi
    height_px = float(fig_size[1]) * fig_dpi
    plot = plot + ggsize(width_px, height_px)

    if title:
        plot = plot + labs(title=title) + theme(plot_title=element_text(hjust=0.5))

    return plot


# ---------------------------------------------------------------------------
# Mitochondrial distribution plot (mirrors R plotMitoDist)
# ---------------------------------------------------------------------------

def _plot_mito_common(
    backend,
    *,
    adata: AnnData,
    groupby: Optional[str],
    id_type: Literal["gene_name", "ensembl_id"],
    species: Literal["hsapiens", "mmusculus", "human", "mouse"],
    protein_coding: bool,
    features_use: Optional[str],
    metric: Literal["counts", "fraction", "percent", "ratio"],
    log_trans: Literal["none", "log", "log2", "log10"],
    layer: Optional[str],
    lazy_transform: Optional["LazyTransform"],
    groups_use: Optional[Sequence[str]],
    backed_chunk_size: int,
    palette: Optional[Union[str, Sequence[str], dict]],
    title: Optional[str],
    x_label: Optional[str],
    y_label: Optional[str],
    fig_size: tuple[float, float],
    fig_dpi: float,
    boxplot: bool,
    legend: bool,
    **extra: Any,
) -> Any:
    """Resolve mito features + default title, then delegate to ``backend``.

    Shared body of :func:`plot_mito_violin` (lets-plot) and
    :func:`plot_mito_violin_raster` (matplotlib Agg).  ``extra`` carries
    backend-only kwargs (currently ``kde_points`` / ``bw_method`` for the
    raster variant).
    """
    mito_feats = get_mito_feats(id_type=id_type, species=species, protein_coding=protein_coding)

    if not mito_feats:
        raise ValueError(
            f"No mitochondrial features found for species={species!r}, "
            f"id_type={id_type!r}, protein_coding={protein_coding}."
        )

    if title is None:
        title = f"Mitochondrial features ({metric})"

    return backend(
        adata,
        features=mito_feats,
        features_use=features_use,
        groupby=groupby,
        metric=metric,
        nonzero=False,
        log_trans=log_trans,
        layer=layer,
        lazy_transform=lazy_transform,
        groups_use=groups_use,
        backed_chunk_size=backed_chunk_size,
        palette=palette,
        title=title,
        x_label=x_label,
        y_label=y_label,
        fig_size=fig_size,
        fig_dpi=fig_dpi,
        boxplot=boxplot,
        legend=legend,
        **extra,
    )


def plot_mito_violin(
    adata: AnnData,
    groupby: Optional[str] = None,
    id_type: Literal["gene_name", "ensembl_id"] = "gene_name",
    species: Literal["hsapiens", "mmusculus", "human", "mouse"] = "hsapiens",
    protein_coding: bool = False,
    features_use: Optional[str] = None,
    metric: Literal["counts", "fraction", "percent", "ratio"] = "fraction",
    log_trans: Literal["none", "log", "log2", "log10"] = "none",
    layer: Optional[str] = None,
    lazy_transform: Optional["LazyTransform"] = None,
    groups_use: Optional[Sequence[str]] = None,
    backed_chunk_size: int = 8192,
    palette: Optional[Union[str, Sequence[str], dict]] = None,
    title: Optional[str] = None,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    fig_size: tuple[float, float] = (6, 4),
    fig_dpi: float = 100.0,
    boxplot: bool = True,
    legend: bool = False,
):
    """Plot the mitochondrial fraction, or another statistic, as violins, with lets-plot.

    Same as [`plot_qc_violin`][actionet.plot_qc_violin], with the mitochondrial genes of
    [`get_mito_feats`][actionet.get_mito_feats] as `features`. The matrix is only read, so a backed
    `adata` may be opened read-only. Needs the [`plotting` extra][plotting]
    (`pip install ".[plotting]"`).

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    groupby : str or None
        Column of `adata.obs` with groups of cells, one violin each, in numeric order if the groups
        are numbers and in alphabetical order otherwise. `None` draws one violin of all cells.
    id_type : str
        One of `"gene_name"` or `"ensembl_id"`.
        Identifiers of the genes, matched against `features_use`: gene symbols (`MT-ND1` in human,
        `mt-Nd1` in mouse) or Ensembl gene IDs.
    species : str
        One of `"hsapiens"`, `"mmusculus"`, `"human"` or `"mouse"`.
        Organism.
    protein_coding : bool
        Use only the 13 protein-coding genes, not the tRNA and rRNA genes.
    features_use : str or None
        Column of `adata.var` with the names that the genes are matched against. `None` uses
        `adata.var_names`.
    metric : str
        Statistic of every cell: the sum over the genes (`"counts"`), its fraction of the sum over
        all features (`"fraction"`, or `"percent"`), or its ratio to the sum over the other
        features (`"ratio"`). Cells with a zero denominator get 0.
    log_trans : str
        One of `"none"`, `"log"`, `"log2"` or `"log10"`.
        Logarithm of the plotted values. Zeros are replaced by 1 first, and so are plotted as 0.
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]).
    lazy_transform : LazyTransform or None
        Normalization of a backed `X` as it is read, from
        [`create_lazy_transform`][actionet.create_lazy_transform]; not for layers or in-memory data.
        The statistic is then computed from the normalized values.
    groups_use : list of str or None
        Groups of `groupby` to plot. `None` plots all.
    backed_chunk_size : int
        Largest number of rows read at a time. With `lazy_transform` a block is dense, up to
        `backed_chunk_size` x genes values of 8 bytes.
    palette : str or list of str or dict or None
        Colors of the categories: `"tab20"`, `"Set1"`, `"Set2"` or `"Set3"`, a list of colors, or a
        dict from category to color. A short list is repeated; categories missing from a dict, and
        other names, get the colors of `"tab20"`. `None` uses `"tab20"`.
    title : str or None
        Title of the figure. `None` uses `"Mitochondrial features (<metric>)"`.
    x_label : str or None
        Label of the x axis. `None` for no label.
    y_label : str or None
        Label of the y axis. `None` uses the metric, such as `"fraction"` or `"log10(fraction)"`.
    fig_size : tuple of float
        Size of the figure in inches, (width, height).
    fig_dpi : float
        Dots per inch; the figure is `fig_size` times `fig_dpi` pixels.
    boxplot : bool
        Draw a box plot inside every violin.
    legend : bool
        Show the legend.

    Returns
    -------
    lets_plot.plot.core.PlotSpec
        The lets-plot figure. A notebook shows it; `to_png(path)` and `to_pdf(path)` save it.

    Raises
    ------
    ValueError
        If `groupby` is not in `adata.obs`, or none of the genes is found (see `id_type` and
        `features_use`); if `lazy_transform` is given with `layer` or for an in-memory `adata`.
    ImportError
        If lets-plot is not installed.

    Warns
    -----
    UserWarning
        If `palette` has fewer colors than there are groups (colors repeat).

    See Also
    --------
    - [`plot_mito_violin_raster`][actionet.plot_mito_violin_raster]: The same plot with matplotlib.
    - [`get_mito_feats`][actionet.get_mito_feats]: The mitochondrial genes.
    - [`get_feature_abundance`][actionet.get_feature_abundance]: The statistic itself.

    Examples
    --------
    >>> import actionet as an
    >>> an.plot_mito_violin(adata, groupby="assigned_archetype", species="mouse")
    """
    return _plot_mito_common(
        plot_qc_violin,
        adata=adata,
        groupby=groupby,
        id_type=id_type,
        species=species,
        protein_coding=protein_coding,
        features_use=features_use,
        metric=metric,
        log_trans=log_trans,
        layer=layer,
        lazy_transform=lazy_transform,
        groups_use=groups_use,
        backed_chunk_size=backed_chunk_size,
        palette=palette,
        title=title,
        x_label=x_label,
        y_label=y_label,
        fig_size=fig_size,
        fig_dpi=fig_dpi,
        boxplot=boxplot,
        legend=legend,
    )


# ---------------------------------------------------------------------------
# Matplotlib raster rendering helper
# ---------------------------------------------------------------------------

def _new_violin_raster_figure(
    *,
    fig_size: tuple[float, float],
    fig_dpi: float,
):
    """Create a matplotlib Figure backed by FigureCanvasAgg for violin plots."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as exc:
        raise ImportError("matplotlib is required for raster violin plotting.") from exc

    fig = Figure(figsize=fig_size, dpi=fig_dpi, facecolor="white")
    FigureCanvasAgg(fig)
    return fig


def _build_violin_raster(
    *,
    labels: pd.Series,
    values: np.ndarray,
    categories: list[str],
    palette,
    title: Optional[str],
    x_label: Optional[str],
    y_label: Optional[str],
    fig_size: tuple[float, float],
    fig_dpi: float,
    boxplot: bool,
    legend: bool,
    kde_points: int,
    bw_method: Optional[Union[str, float]],
) -> Any:
    """Render a violin plot as a rasterized matplotlib figure.

    Computes per-group kernel density estimates in-process via
    ``scipy.stats.gaussian_kde``, draws mirrored violin polygons with
    ``ax.fill_betweenx``, and optionally overlays a compact boxplot via
    ``ax.boxplot``.  All rendering is done with the Agg backend so no display
    is required.  The returned figure renders as PNG in Jupyter via
    matplotlib's built-in ``_repr_png_`` hook.
    """
    from scipy.stats import gaussian_kde

    fig = _new_violin_raster_figure(fig_size=fig_size, fig_dpi=fig_dpi)
    ax = fig.add_subplot(111)

    color_map = build_discrete_color_map(categories, palette)
    color_map = {str(k): v for k, v in color_map.items()}

    n_cats = len(categories)

    # Collect per-group data for the boxplot call
    bp_data: list[np.ndarray] = []

    for i, cat in enumerate(categories):
        mask = labels == str(cat)
        grp_vals = values[mask.to_numpy()] if isinstance(mask, pd.Series) else values[mask]
        grp_vals = grp_vals[np.isfinite(grp_vals)]

        x_pos = float(i)
        color = color_map.get(str(cat), "#888888")

        if grp_vals.size < 2:
            # Degenerate group — draw a thin line at the single value
            v = float(grp_vals[0]) if grp_vals.size == 1 else x_pos
            ax.plot([x_pos - 0.2, x_pos + 0.2], [v, v], color=color, linewidth=1)
            bp_data.append(grp_vals)
            continue

        kde = gaussian_kde(grp_vals, bw_method=bw_method)
        y_grid = np.linspace(grp_vals.min(), grp_vals.max(), kde_points)
        density = kde(y_grid)

        # Normalise to half-violin half-width of 0.4
        max_d = density.max()
        if max_d > 0:
            density = density / max_d * 0.4

        ax.fill_betweenx(
            y_grid,
            x_pos - density,
            x_pos + density,
            color=color,
            alpha=0.85,
            linewidth=0,
        )
        # Thin outline
        ax.plot(x_pos - density, y_grid, color=color, linewidth=0.6, alpha=0.9)
        ax.plot(x_pos + density, y_grid, color=color, linewidth=0.6, alpha=0.9)

        bp_data.append(grp_vals)

    if boxplot and bp_data:
        bp = ax.boxplot(
            bp_data,
            positions=list(range(n_cats)),
            widths=0.12,
            patch_artist=True,
            manage_ticks=False,
            flierprops=dict(marker="o", markersize=1.5, alpha=0.4, linestyle="none"),
            medianprops=dict(color="black", linewidth=1.5),
            boxprops=dict(facecolor="white", linewidth=0.8),
            whiskerprops=dict(linewidth=0.8),
            capprops=dict(linewidth=0.8),
        )
        # Ensure box faces stay white regardless of palette
        for patch in bp["boxes"]:
            patch.set_facecolor("white")
            patch.set_alpha(0.85)

    # Axes styling
    ax.set_xticks(range(n_cats))
    ax.set_xticklabels(
        [str(c) for c in categories],
        rotation=90,
        va="top",
        ha="center",
        fontsize=8,
    )
    ax.set_xlim(-0.6, n_cats - 0.4)

    # Draw a thin border on all four sides (matches lets-plot panel_border)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_edgecolor("black")
    ax.tick_params(axis="both", which="both", length=3, width=0.6)

    if x_label:
        ax.set_xlabel(x_label, fontsize=9)
    if y_label:
        ax.set_ylabel(y_label, fontsize=9)
    if title:
        ax.set_title(title, fontsize=10)

    if legend and n_cats > 0:
        from matplotlib.patches import Patch

        handles = [
            Patch(facecolor=color_map.get(str(c), "#888888"), label=str(c))
            for c in categories
        ]
        ax.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            borderaxespad=0,
            fontsize=7,
            frameon=False,
        )

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Raster violin public entry points
# ---------------------------------------------------------------------------

def plot_qc_violin_raster(
    adata: AnnData,
    # --- on-the-fly computation path ---
    features: Union[str, Sequence[str], None] = None,
    groupby: Optional[str] = None,
    features_use: Optional[str] = None,
    metric: Literal["counts", "fraction", "percent", "ratio"] = "counts",
    nonzero: bool = False,
    log_trans: Literal["none", "log", "log2", "log10"] = "none",
    layer: Optional[str] = None,
    lazy_transform: Optional["LazyTransform"] = None,
    groups_use: Optional[Sequence[str]] = None,
    backed_chunk_size: int = 8192,
    # --- precomputed path ---
    keys: Optional[Union[str, Sequence[Union[str, Sequence, np.ndarray, pd.Series]], np.ndarray, pd.Series]] = None,
    # --- visual options ---
    palette: Optional[Union[str, Sequence[str], dict]] = None,
    title: Optional[str] = None,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    fig_size: tuple[float, float] = (6, 4),
    fig_dpi: float = 100.0,
    boxplot: bool = True,
    legend: bool = False,
    # --- raster-specific options ---
    kde_points: int = 512,
    bw_method: Optional[Union[str, float]] = None,
) -> Any:
    """Plot the distribution of a per-cell statistic as violins, one per group, with matplotlib.

    Same as [`plot_qc_violin`][actionet.plot_qc_violin], drawn with matplotlib. Every violin is a
    Gaussian kernel density estimate of the values of its group (`scipy.stats.gaussian_kde`);
    values that are not finite are left out. Needs the [`plotting` extra][plotting]
    (`pip install ".[plotting]"`).

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    features : str or list of str or None
        Names of the features, or `"all"` (with `metric="counts"` only). Names that are not found
        are left out. `None` uses `"all"`.
    groupby : str or None
        Column of `adata.obs` with groups of cells, one violin each, in numeric order if the groups
        are numbers and in alphabetical order otherwise. `None` draws one violin of all cells.
    features_use : str or None
        Column of `adata.var` with the names that `features` are matched against. `None` uses
        `adata.var_names`.
    metric : str
        Statistic of every cell: the sum over `features` (`"counts"`), its fraction of the sum over
        all features (`"fraction"`, or `"percent"`), or its ratio to the sum over the other
        features (`"ratio"`). Cells with a zero denominator get 0.
    nonzero : bool
        Count the nonzero values instead of summing them.
    log_trans : str
        One of `"none"`, `"log"`, `"log2"` or `"log10"`.
        Logarithm of the plotted values. Zeros are replaced by 1 first, and so are plotted as 0.
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]).
    lazy_transform : LazyTransform or None
        Normalization of a backed `X` as it is read, from
        [`create_lazy_transform`][actionet.create_lazy_transform]; not for layers or in-memory data.
        The statistic is then computed from the normalized values.
    groups_use : list of str or None
        Groups of `groupby` to plot. `None` plots all.
    backed_chunk_size : int
        Largest number of rows read at a time. With `lazy_transform` a block is dense, up to
        `backed_chunk_size` x genes values of 8 bytes.
    keys : str or array_like of float or list of str or None
        Values to plot instead: a column of `adata.obs`, or one value per cell. A list of columns
        gives one figure each. `features`, `features_use`, `metric`, `nonzero`, `layer`,
        `lazy_transform` and `backed_chunk_size` are then not used.
    palette : str or list of str or dict or None
        Colors of the categories: `"tab20"`, `"Set1"`, `"Set2"` or `"Set3"`, a list of colors, or a
        dict from category to color. A short list is repeated; categories missing from a dict, and
        other names, get the colors of `"tab20"`. `None` uses `"tab20"`.
    title : str or None
        Title of the figure. `None` for no title.
    x_label : str or None
        Label of the x axis. `None` for no label.
    y_label : str or None
        Label of the y axis. `None` uses the column of `keys` (`"value"` for an array), or the
        metric, such as `"fraction"` or `"log10(counts)"`.
    fig_size : tuple of float
        Size of the figure in inches, (width, height).
    fig_dpi : float
        Dots per inch; the figure is `fig_size` times `fig_dpi` pixels.
    boxplot : bool
        Draw a box plot inside every violin.
    legend : bool
        Show the legend.
    kde_points : int
        Number of values at which every density is evaluated.
    bw_method : str or float or None
        Bandwidth of the densities: `"scott"`, `"silverman"` or a factor, as in
        `scipy.stats.gaussian_kde`. `None` uses `"scott"`.

    Returns
    -------
    matplotlib.figure.Figure or dict
        The figure; with several `keys`, a dict from key to figure.

    Raises
    ------
    ValueError
        If `groupby` or a key is not in `adata.obs`, or no feature is found; if `features` is
        `"all"` with a `metric` other than `"counts"`; if `lazy_transform` is given with `layer` or
        for an in-memory `adata`.
    ImportError
        If matplotlib is not installed.

    Warns
    -----
    UserWarning
        If `palette` has fewer colors than there are groups (colors repeat).

    See Also
    --------
    - [`plot_qc_violin`][actionet.plot_qc_violin]: The same plot with lets-plot.
    - [`plot_mito_violin_raster`][actionet.plot_mito_violin_raster]: The mitochondrial fraction.

    Notes
    -----
    The figure is not managed by pyplot: a notebook shows it when a cell returns it, and
    `fig.savefig(path)` saves it; `plt.show()` does not show it.
    """
    multi = _dispatch_multi_keys(
        plot_qc_violin_raster,
        adata,
        keys,
        groupby=groupby,
        groups_use=groups_use,
        palette=palette,
        log_trans=log_trans,
        title=title,
        x_label=x_label,
        y_label=y_label,
        fig_size=fig_size,
        fig_dpi=fig_dpi,
        boxplot=boxplot,
        legend=legend,
        kde_points=kde_points,
        bw_method=bw_method,
    )
    if multi is not None:
        return multi

    data = _compute_violin_data(
        adata,
        features=features,
        groupby=groupby,
        features_use=features_use,
        metric=metric,
        nonzero=nonzero,
        log_trans=log_trans,
        layer=layer,
        lazy_transform=lazy_transform,
        groups_use=groups_use,
        backed_chunk_size=backed_chunk_size,
        keys=keys,
        y_label=y_label,
    )
    assert data is not None
    labels, values, categories, eff_y = data[0]

    return _build_violin_raster(
        labels=labels,
        values=values,
        categories=categories,
        palette=palette,
        title=title,
        x_label=x_label,
        y_label=eff_y,
        fig_size=fig_size,
        fig_dpi=fig_dpi,
        boxplot=boxplot,
        legend=legend,
        kde_points=kde_points,
        bw_method=bw_method,
    )


def plot_mito_violin_raster(
    adata: AnnData,
    groupby: Optional[str] = None,
    id_type: Literal["gene_name", "ensembl_id"] = "gene_name",
    species: Literal["hsapiens", "mmusculus", "human", "mouse"] = "hsapiens",
    protein_coding: bool = False,
    features_use: Optional[str] = None,
    metric: Literal["counts", "fraction", "percent", "ratio"] = "fraction",
    log_trans: Literal["none", "log", "log2", "log10"] = "none",
    layer: Optional[str] = None,
    lazy_transform: Optional["LazyTransform"] = None,
    groups_use: Optional[Sequence[str]] = None,
    backed_chunk_size: int = 8192,
    palette: Optional[Union[str, Sequence[str], dict]] = None,
    title: Optional[str] = None,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    fig_size: tuple[float, float] = (6, 4),
    fig_dpi: float = 100.0,
    boxplot: bool = True,
    legend: bool = False,
    kde_points: int = 512,
    bw_method: Optional[Union[str, float]] = None,
) -> Any:
    """Plot the mitochondrial fraction, or another statistic, as violins, with matplotlib.

    Same as [`plot_mito_violin`][actionet.plot_mito_violin], drawn with matplotlib by
    [`plot_qc_violin_raster`][actionet.plot_qc_violin_raster]. Needs the
    [`plotting` extra][plotting] (`pip install ".[plotting]"`).

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    groupby : str or None
        Column of `adata.obs` with groups of cells, one violin each, in numeric order if the groups
        are numbers and in alphabetical order otherwise. `None` draws one violin of all cells.
    id_type : str
        One of `"gene_name"` or `"ensembl_id"`.
        Identifiers of the genes, matched against `features_use`: gene symbols (`MT-ND1` in human,
        `mt-Nd1` in mouse) or Ensembl gene IDs.
    species : str
        One of `"hsapiens"`, `"mmusculus"`, `"human"` or `"mouse"`.
        Organism.
    protein_coding : bool
        Use only the 13 protein-coding genes, not the tRNA and rRNA genes.
    features_use : str or None
        Column of `adata.var` with the names that the genes are matched against. `None` uses
        `adata.var_names`.
    metric : str
        Statistic of every cell: the sum over the genes (`"counts"`), its fraction of the sum over
        all features (`"fraction"`, or `"percent"`), or its ratio to the sum over the other
        features (`"ratio"`). Cells with a zero denominator get 0.
    log_trans : str
        One of `"none"`, `"log"`, `"log2"` or `"log10"`.
        Logarithm of the plotted values. Zeros are replaced by 1 first, and so are plotted as 0.
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]).
    lazy_transform : LazyTransform or None
        Normalization of a backed `X` as it is read, from
        [`create_lazy_transform`][actionet.create_lazy_transform]; not for layers or in-memory data.
        The statistic is then computed from the normalized values.
    groups_use : list of str or None
        Groups of `groupby` to plot. `None` plots all.
    backed_chunk_size : int
        Largest number of rows read at a time. With `lazy_transform` a block is dense, up to
        `backed_chunk_size` x genes values of 8 bytes.
    palette : str or list of str or dict or None
        Colors of the categories: `"tab20"`, `"Set1"`, `"Set2"` or `"Set3"`, a list of colors, or a
        dict from category to color. A short list is repeated; categories missing from a dict, and
        other names, get the colors of `"tab20"`. `None` uses `"tab20"`.
    title : str or None
        Title of the figure. `None` uses `"Mitochondrial features (<metric>)"`.
    x_label : str or None
        Label of the x axis. `None` for no label.
    y_label : str or None
        Label of the y axis. `None` uses the metric, such as `"fraction"` or `"log10(fraction)"`.
    fig_size : tuple of float
        Size of the figure in inches, (width, height).
    fig_dpi : float
        Dots per inch; the figure is `fig_size` times `fig_dpi` pixels.
    boxplot : bool
        Draw a box plot inside every violin.
    legend : bool
        Show the legend.
    kde_points : int
        Number of values at which every density is evaluated.
    bw_method : str or float or None
        Bandwidth of the densities: `"scott"`, `"silverman"` or a factor, as in
        `scipy.stats.gaussian_kde`. `None` uses `"scott"`.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.

    Raises
    ------
    ValueError
        If `groupby` is not in `adata.obs`, or none of the genes is found (see `id_type` and
        `features_use`); if `lazy_transform` is given with `layer` or for an in-memory `adata`.
    ImportError
        If matplotlib is not installed.

    Warns
    -----
    UserWarning
        If `palette` has fewer colors than there are groups (colors repeat).

    See Also
    --------
    - [`plot_mito_violin`][actionet.plot_mito_violin]: The same plot with lets-plot.

    Notes
    -----
    The figure is not managed by pyplot: a notebook shows it when a cell returns it, and
    `fig.savefig(path)` saves it; `plt.show()` does not show it.
    """
    return _plot_mito_common(
        plot_qc_violin_raster,
        adata=adata,
        groupby=groupby,
        id_type=id_type,
        species=species,
        protein_coding=protein_coding,
        features_use=features_use,
        metric=metric,
        log_trans=log_trans,
        layer=layer,
        lazy_transform=lazy_transform,
        groups_use=groups_use,
        backed_chunk_size=backed_chunk_size,
        palette=palette,
        title=title,
        x_label=x_label,
        y_label=y_label,
        fig_size=fig_size,
        fig_dpi=fig_dpi,
        boxplot=boxplot,
        legend=legend,
        kde_points=kde_points,
        bw_method=bw_method,
    )

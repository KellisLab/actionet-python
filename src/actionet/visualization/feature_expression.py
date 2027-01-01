"""Feature expression plotting utilities for ACTIONet."""

from __future__ import annotations

from typing import Any, Iterable, Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from .._feature_lookup import FeatureSpace, resolve_feature_space
from ..network import impute_features
from ..io.matrix_source import MatrixSource, read_columns
from ..io.lazy_transform import LazyTransform, _validate_lazy_transform
from .umap import (
    _prepare_umap_context,
    _render_umap_raster,
    plot_umap,
    plot_umap_raster,
)


def _flatten_features(features: Union[str, Sequence[Union[str, Iterable[str]]]]) -> list[str]:
    if isinstance(features, (str, bytes)) or not isinstance(features, Iterable):
        return [str(features)]
    out: list[str] = []
    for item in features:
        if isinstance(item, (str, bytes)) or not isinstance(item, Iterable):
            out.append(str(item))
        else:
            out.extend([str(val) for val in item])
    return out


def _resolve_feature_labels(adata: AnnData, features_use: Optional[str]) -> np.ndarray:
    return resolve_feature_space(adata, features_use).labels


def _select_features(
    adata: AnnData,
    features: Union[str, Sequence[Union[str, Iterable[str]]]],
    features_use: Optional[str],
    sort_features: bool,
    *,
    space: Optional[FeatureSpace] = None,
) -> list[str]:
    if space is None:
        space = resolve_feature_space(adata, features_use, context="plot_feature_expression")
    flat = _flatten_features(features)
    unique = list(dict.fromkeys(str(feat) for feat in flat))
    matched = [feat for feat in unique if feat in space.lookup]
    if sort_features:
        matched = sorted(matched)
    return matched


def _extract_expression(
    adata: AnnData,
    features: Sequence[str],
    features_use: Optional[str],
    layer: Optional[str],
    lazy_transform: Optional[LazyTransform] = None,
    backed_chunk_size: int = 8192,
    n_threads: int = 0,
    *,
    space: Optional[FeatureSpace] = None,
) -> pd.DataFrame:
    source = MatrixSource(adata, layer=layer)
    _validate_lazy_transform(lazy_transform, layer=layer, source=source)

    if space is None:
        space = resolve_feature_space(adata, features_use, context="plot_feature_expression")
    feature_names = [str(feat) for feat in features]
    feature_indices = np.array(
        [space.lookup[feat] for feat in feature_names], dtype=np.int64
    )

    expr = read_columns(
        source,
        feature_indices,
        context="plot_feature_expression",
        chunk_size=backed_chunk_size,
        lazy_transform=lazy_transform,
        n_threads=n_threads,
    )
    if sp.issparse(expr):
        expr = expr.toarray()
    return pd.DataFrame(np.asarray(expr), index=adata.obs_names, columns=feature_names)


def _grid_shape(n_plots: int) -> tuple[int, int]:
    ncol = int(np.ceil(np.sqrt(n_plots)))
    nrow = int(np.ceil(n_plots / ncol))
    return nrow, ncol


def _resolve_feature_profile(
    adata: AnnData,
    features: Union[str, Sequence[Union[str, Iterable[str]]]],
    features_use: Optional[str],
    method: Literal["diffusion", "pca", "archetypes", "none"],
    alpha: float,
    layer: Optional[str],
    network_key: str,
    sort_features: bool,
    archetype_profile_key: str,
    archetype_matrix_key: str,
    n_threads: int,
    backed_chunk_size: int,
    lazy_transform: Optional[LazyTransform],
) -> pd.DataFrame:
    """Resolve the feature set and compute the per-cell expression profile.

    Shared by :func:`plot_feature_expression` and
    :func:`plot_feature_expression_raster`.  Returns a DataFrame of shape
    ``(n_obs, len(matched_features))`` in the order that should drive
    downstream plotting.  Raises ``ValueError`` when no features match.
    """
    requested = _flatten_features(features)
    space = resolve_feature_space(adata, features_use, context="plot_feature_expression")
    marker_set = _select_features(
        adata, requested, features_use, sort_features, space=space
    )
    if len(marker_set) == 0:
        raise ValueError("No features found in 'features_use'.")

    # `alpha=0` also means no imputation, for backward compatibility. The archetype mode does
    # not use `alpha`, `layer`, `backed_chunk_size` or `lazy_transform` (not even validated).
    use_raw = method == "none" or (alpha == 0 and method != "archetypes")

    if use_raw:
        expr_profile = _extract_expression(
            adata,
            marker_set,
            features_use,
            layer,
            lazy_transform=lazy_transform,
            backed_chunk_size=backed_chunk_size,
            n_threads=n_threads,
            space=space,
        )
    else:
        expr_profile = impute_features(
            adata,
            features=requested,
            method=method,
            features_use=features_use,
            network_key=network_key,
            layer=layer,
            alpha=alpha,
            n_threads=n_threads,
            backed_chunk_size=backed_chunk_size,
            lazy_transform=lazy_transform,
            archetype_profile_key=archetype_profile_key,
            archetype_matrix_key=archetype_matrix_key,
        )
        if sort_features:
            expr_profile = expr_profile.loc[:, [f for f in marker_set if f in expr_profile.columns]]

    return expr_profile


def _render_feature_expression(
    plot_fn,
    adata: AnnData,
    expr_profile: pd.DataFrame,
    *,
    cmap,
    size: float,
    trans_attr,
    trans_fac: float,
    trans_th: float,
    basis: str,
    legend: bool,
) -> dict[str, Any]:
    """Call ``plot_fn`` once per feature column and collect the outputs."""
    out: dict[str, Any] = {}
    for feat_name in expr_profile.columns:
        values = expr_profile[feat_name].to_numpy()
        out[feat_name] = plot_fn(
            adata,
            color=values,
            color_source=None,
            cmap=cmap,
            size=size,
            trans_attr=trans_attr,
            trans_fac=trans_fac,
            trans_th=trans_th,
            basis=basis,
            legend=legend,
            title=feat_name,
        )
    return out


def plot_feature_expression(
    adata: AnnData,
    features: Union[str, Sequence[Union[str, Iterable[str]]]],
    features_use: Optional[str] = None,
    method: Literal["diffusion", "pca", "archetypes", "none"] = "diffusion",
    alpha: float = 0.9,
    layer: Optional[str] = None,
    trans_attr: Optional[Union[str, Sequence, np.ndarray]] = None,
    trans_th: float = -0.5,
    trans_fac: float = 3.0,
    cmap: Union[str, Sequence[str]] = "magma",
    size: float = 1.0,
    network_key: str = "actionet",
    basis: str = "umap_2d_actionet",
    single_plot: bool = False,
    legend: bool = False,
    sort_features: bool = True,
    archetype_profile_key: str = "archetype_feat_profile",
    archetype_matrix_key: str = "H_merged",
    n_threads: int = 0,
    backed_chunk_size: int = 8192,
    lazy_transform: Optional[LazyTransform] = None,
) -> Union[Any, dict[str, Any]]:
    """Plot the expression of features on the 2D layout, one lets-plot figure per feature.

    The expression is imputed first (see `method`), which smooths out dropouts. Each feature is
    drawn by [`plot_umap`][actionet.plot_umap] as continuous values, with the feature as title; the
    options of `plot_umap` that are not parameters here keep their defaults. Needs the
    [`plotting` extra][plotting] (`pip install ".[plotting]"`).

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    features : str or list of str
        Name, or names, of the features to plot; nested lists are flattened. Names that are not
        found are left out.
    features_use : str or None
        Column of `adata.var` with the names that `features` are matched against. `None` uses
        `adata.var_names`.
    method : str
        One of `"diffusion"`, `"pca"`, `"archetypes"` or `"none"`.
        Imputation, by [`impute_features`][actionet.impute_features]: diffusion over the network,
        smoothing of the kernel reduction `"action"` over the network (`"pca"`), or a mix of the
        profiles of the archetypes, with the weights of every cell (`"archetypes"`). `"none"` plots
        the expression itself.
    alpha : float
        Depth of the imputation, in [0, 1], for `"diffusion"` and `"pca"`; `0` plots the
        expression itself.
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]). Not used by `"archetypes"`.
    trans_attr : str or array_like of float or None
        Values, a key of `adata.obs` or one per cell, that make cells with low values transparent:
        the opacity of a cell whose z-score `z` is below `trans_th` is multiplied by
        `(1 + exp(-trans_fac * (z - trans_th))) ** -trans_fac`. `None` changes no opacity.
    trans_th : float
        z-score of `trans_attr` below which cells fade.
    trans_fac : float
        How fast cells fade below `trans_th` (see `trans_attr`).
    cmap : str or list of str
        Gradient of continuous values: a list of colors, or a name: `"viridis"`, `"magma"`,
        `"inferno"`, `"plasma"`, `"cividis"`, `"greys"`, `"BlGrRd"`, `"RdYlBu"`, `"Spectral"` or any
        matplotlib colormap.
    size : float
        Point size.
    network_key : str
        Key of the network in `adata.obsp`, for `"diffusion"` and `"pca"`.
    basis : str
        Key of the layout in `adata.obsm`; its first two columns are plotted. The default is the
        2D layout of [`run_actionet`][actionet.run_actionet];
        [`layout_network`][actionet.layout_network] writes `"X_umap"`.
    single_plot : bool
        Return one figure with a grid of the features, instead of a dict of figures.
    legend : bool
        Show the legend.
    sort_features : bool
        Plot the features in alphabetical order, instead of the order given.
    archetype_profile_key : str
        Key of `adata.varm` with the expression profiles of the archetypes, genes x archetypes, for
        `"archetypes"`; written by
        [`compute_archetype_feature_specificity`][actionet.compute_archetype_feature_specificity].
    archetype_matrix_key : str
        Key of `adata.obsm` with the weights of the archetypes in every cell, cells x archetypes,
        for `"archetypes"`; written by [`run_action`][actionet.run_action].
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
    backed_chunk_size : int
        Largest number of rows (columns of a CSC file) in a block read from a backed file.
    lazy_transform : LazyTransform or None
        Normalization of a backed `X` as it is read, from
        [`create_lazy_transform`][actionet.create_lazy_transform]; not for layers or in-memory data.
        Not used by `"archetypes"`.

    Returns
    -------
    lets_plot.plot.core.PlotSpec or lets_plot.plot.subplots.SupPlotsSpec or dict
        For one feature, its figure. For several, a dict from feature to figure, or with
        `single_plot` one figure (`SupPlotsSpec`) with all of them.

    Raises
    ------
    ValueError
        If no feature is found, or `basis`, the network or the keys of `"archetypes"` are missing;
        if `lazy_transform` is given with `layer` or for an in-memory `adata`.
    ImportError
        If lets-plot is not installed.

    Warns
    -----
    UserWarning
        If some of `features` are not found, when the expression is imputed.

    See Also
    --------
    - [`plot_feature_expression_raster`][actionet.plot_feature_expression_raster]: The same plots
      with matplotlib, for many cells.
    - [`impute_features`][actionet.impute_features]: The imputed expression itself.

    Examples
    --------
    >>> import actionet as an
    >>> an.plot_feature_expression(adata, ["CD3E", "MS4A1", "LYZ"], single_plot=True)
    """

    expr_profile = _resolve_feature_profile(
        adata,
        features=features,
        features_use=features_use,
        method=method,
        alpha=alpha,
        layer=layer,
        network_key=network_key,
        sort_features=sort_features,
        archetype_profile_key=archetype_profile_key,
        archetype_matrix_key=archetype_matrix_key,
        n_threads=n_threads,
        backed_chunk_size=backed_chunk_size,
        lazy_transform=lazy_transform,
    )

    out = _render_feature_expression(
        plot_umap,
        adata,
        expr_profile,
        cmap=cmap,
        size=size,
        trans_attr=trans_attr,
        trans_fac=trans_fac,
        trans_th=trans_th,
        basis=basis,
        legend=legend,
    )

    if single_plot and len(out) > 1:
        try:
            from lets_plot import gggrid
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("lets-plot is required for plot grids.") from exc
        nrow, ncol = _grid_shape(len(out))
        plots = list(out.values())
        total_cells = nrow * ncol
        if len(plots) < total_cells:
            plots.extend([None] * (total_cells - len(plots)))
        return gggrid(plots, ncol=ncol)

    if len(out) == 1:
        return next(iter(out.values()))
    return out


def plot_feature_expression_raster(
    adata: AnnData,
    features: Union[str, Sequence[Union[str, Iterable[str]]]],
    features_use: Optional[str] = None,
    method: Literal["diffusion", "pca", "archetypes", "none"] = "diffusion",
    alpha: float = 0.9,
    layer: Optional[str] = None,
    trans_attr: Optional[Union[str, Sequence, np.ndarray]] = None,
    trans_th: float = -0.5,
    trans_fac: float = 3.0,
    cmap: Union[str, Sequence[str]] = "magma",
    size: float = 1.0,
    network_key: str = "actionet",
    basis: str = "umap_2d_actionet",
    single_plot: bool = False,
    legend: bool = False,
    sort_features: bool = True,
    archetype_profile_key: str = "archetype_feat_profile",
    archetype_matrix_key: str = "H_merged",
    n_threads: int = 0,
    backed_chunk_size: int = 8192,
    lazy_transform: Optional[LazyTransform] = None,
) -> Union[Any, dict[str, Any]]:
    """Plot the expression of features on the 2D layout, one matplotlib figure per feature.

    Same as [`plot_feature_expression`][actionet.plot_feature_expression], drawn with matplotlib
    by [`plot_umap_raster`][actionet.plot_umap_raster]. Needs the [`plotting` extra][plotting]
    (`pip install ".[plotting]"`).

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    features : str or list of str
        Name, or names, of the features to plot; nested lists are flattened. Names that are not
        found are left out.
    features_use : str or None
        Column of `adata.var` with the names that `features` are matched against. `None` uses
        `adata.var_names`.
    method : str
        One of `"diffusion"`, `"pca"`, `"archetypes"` or `"none"`.
        Imputation, by [`impute_features`][actionet.impute_features]: diffusion over the network,
        smoothing of the kernel reduction `"action"` over the network (`"pca"`), or a mix of the
        profiles of the archetypes, with the weights of every cell (`"archetypes"`). `"none"` plots
        the expression itself.
    alpha : float
        Depth of the imputation, in [0, 1], for `"diffusion"` and `"pca"`; `0` plots the
        expression itself.
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]). Not used by `"archetypes"`.
    trans_attr : str or array_like of float or None
        Values, a key of `adata.obs` or one per cell, that make cells with low values transparent:
        the opacity of a cell whose z-score `z` is below `trans_th` is multiplied by
        `(1 + exp(-trans_fac * (z - trans_th))) ** -trans_fac`. `None` changes no opacity.
    trans_th : float
        z-score of `trans_attr` below which cells fade.
    trans_fac : float
        How fast cells fade below `trans_th` (see `trans_attr`).
    cmap : str or list of str
        Gradient of continuous values: a list of colors, or a name: `"viridis"`, `"magma"`,
        `"inferno"`, `"plasma"`, `"cividis"`, `"greys"`, `"BlGrRd"`, `"RdYlBu"`, `"Spectral"` or any
        matplotlib colormap.
    size : float
        Point size: the diameter, in points.
    network_key : str
        Key of the network in `adata.obsp`, for `"diffusion"` and `"pca"`.
    basis : str
        Key of the layout in `adata.obsm`; its first two columns are plotted. The default is the
        2D layout of [`run_actionet`][actionet.run_actionet];
        [`layout_network`][actionet.layout_network] writes `"X_umap"`.
    single_plot : bool
        Return one figure with a grid of the features, 6 x 5 inches each, instead of a dict of
        figures. In the grid, the point size is divided by the number of rows.
    legend : bool
        Show the legend.
    sort_features : bool
        Plot the features in alphabetical order, instead of the order given.
    archetype_profile_key : str
        Key of `adata.varm` with the expression profiles of the archetypes, genes x archetypes, for
        `"archetypes"`; written by
        [`compute_archetype_feature_specificity`][actionet.compute_archetype_feature_specificity].
    archetype_matrix_key : str
        Key of `adata.obsm` with the weights of the archetypes in every cell, cells x archetypes,
        for `"archetypes"`; written by [`run_action`][actionet.run_action].
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
    backed_chunk_size : int
        Largest number of rows (columns of a CSC file) in a block read from a backed file.
    lazy_transform : LazyTransform or None
        Normalization of a backed `X` as it is read, from
        [`create_lazy_transform`][actionet.create_lazy_transform]; not for layers or in-memory data.
        Not used by `"archetypes"`.

    Returns
    -------
    matplotlib.figure.Figure or dict
        For one feature, its figure. For several, a dict from feature to figure, or with
        `single_plot` one figure with all of them.

    Raises
    ------
    ValueError
        If no feature is found, or `basis`, the network or the keys of `"archetypes"` are missing;
        if `lazy_transform` is given with `layer` or for an in-memory `adata`.
    ImportError
        If matplotlib is not installed.

    Warns
    -----
    UserWarning
        If some of `features` are not found, when the expression is imputed.

    See Also
    --------
    - [`plot_feature_expression`][actionet.plot_feature_expression]: The same plots with lets-plot.
    - [`impute_features`][actionet.impute_features]: The imputed expression itself.

    Notes
    -----
    A new figure is not managed by pyplot: a notebook shows it when a cell returns it, and
    `fig.savefig(path)` saves it; `plt.show()` does not show it.
    """

    expr_profile = _resolve_feature_profile(
        adata,
        features=features,
        features_use=features_use,
        method=method,
        alpha=alpha,
        layer=layer,
        network_key=network_key,
        sort_features=sort_features,
        archetype_profile_key=archetype_profile_key,
        archetype_matrix_key=archetype_matrix_key,
        n_threads=n_threads,
        backed_chunk_size=backed_chunk_size,
        lazy_transform=lazy_transform,
    )

    out = _render_feature_expression(
        plot_umap_raster,
        adata,
        expr_profile,
        cmap=cmap,
        size=size,
        trans_attr=trans_attr,
        trans_fac=trans_fac,
        trans_th=trans_th,
        basis=basis,
        legend=legend,
    )

    if single_plot and len(out) > 1:
        try:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("matplotlib is required for raster UMAP plotting.") from exc
        nrow, ncol = _grid_shape(len(out))
        panel_width = 6.0
        panel_height = 5.0
        fig = Figure(
            figsize=(panel_width * ncol, panel_height * nrow),
            dpi=100.0,
            facecolor="white",
            layout="constrained",
        )
        FigureCanvasAgg(fig)
        axes = np.asarray(fig.subplots(nrow, ncol, squeeze=False))
        scale_size = size / max(nrow, 1)

        for ax, key in zip(axes.flat, list(expr_profile.columns)):
            ctx = _prepare_umap_context(
                adata,
                color=expr_profile[key].to_numpy(),
                color_source=None,
                color_type="continuous",
                basis=basis,
                alpha=1.0,
                fig_dpi=100.0,
                fig_size=(panel_width, panel_height),
                trans_attr=trans_attr,
                trans_fac=trans_fac,
                trans_th=trans_th,
                color_slot=None,
            )
            _render_umap_raster(
                ax,
                ctx,
                cmap=cmap,
                palette="tab20",
                size=scale_size,
                legend=legend,
                title=key,
                vmin=None,
                vmax=None,
                order=None,
                na_color="#cccccc",
                hide_na=False,
                text_labels=False,
                text_label_size=9.0,
                nudge_text=False,
            )

        total_cells = nrow * ncol
        if len(expr_profile.columns) < total_cells:
            for ax in axes.flat[len(expr_profile.columns):]:
                ax.set_visible(False)

        return fig

    if len(out) == 1:
        return next(iter(out.values()))
    return out

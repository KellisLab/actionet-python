"""UMAP plotting utilities for ACTIONet."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd
from anndata import AnnData

from .._warnings import warn
from .._keys import missing_key
from .utils import (
    apply_point_order,
    build_discrete_color_map,
    compute_transparency,
    ensure_rgb_hex,
    normalize_cmap_spec,
    resolve_embedding,
    resolve_numeric_vector,
    sort_categories,
)


@dataclass(frozen=True)
class _PreparedUmapContext:
    """Common UMAP plot inputs shared by lets-plot and raster renderers."""

    coords: np.ndarray
    values: Optional[Union[np.ndarray, pd.Series]]
    kind: Literal["none", "rgb", "categorical", "continuous"]
    categories: Optional[list[str]]
    alpha_values: np.ndarray
    alpha_is_array: bool
    alpha_arg: Optional[float]
    width_px: float
    height_px: float


def _prepare_alpha(alpha: Union[float, Sequence[float]], n_obs: int) -> np.ndarray:
    """Return per-point alpha values, validating length for vectors."""
    if isinstance(alpha, (list, tuple, np.ndarray, pd.Series)):
        values = np.asarray(alpha)
        if values.shape[0] != n_obs:
            raise ValueError("Alpha vector length does not match number of observations.")
        return values.astype(float)
    return np.full(n_obs, float(alpha), dtype=float)


def _fig_size_to_px(fig_size: tuple[float, float], dpi: float) -> tuple[float, float]:
    """Convert an inches-based fig_size to pixels for plotting backends."""
    return float(fig_size[0]) * dpi, float(fig_size[1]) * dpi


_CMAP_DEFAULT = "magma"


def _warn_cmap_ignored(kind: str, cmap) -> None:
    """Emit a warning when cmap is non-default but won't be used."""
    if cmap != _CMAP_DEFAULT and kind != "continuous":
        warn(
            f"'cmap' parameter has no effect when color kind is '{kind}'. "
            f"cmap only applies to continuous color variables. "
            f"Use 'palette' to control categorical colors.",
            UserWarning,
        )


#: With `color_type="auto"`, integers with at most this many distinct values are labels.
_MAX_INTEGER_CATEGORIES = 100


def _classify_color_values(
    values: Union[np.ndarray, Sequence, pd.Series],
    force: Optional[Literal["categorical", "continuous"]] = None,
) -> tuple[Union[np.ndarray, pd.Series], Literal["rgb", "categorical", "continuous"], Optional[list[str]]]:
    arr = np.asarray(values)
    if arr.ndim == 2 and arr.shape[1] == 3:
        return arr, "rgb", None

    series = pd.Series(values)

    if force == "categorical":
        categorical = series.astype("category")
        return categorical, "categorical", list(categorical.cat.categories)

    if force == "continuous":
        return series.to_numpy(), "continuous", None

    if series.dtype.name == "category":
        return series, "categorical", list(series.cat.categories)

    is_label = pd.api.types.is_bool_dtype(series) or (
        pd.api.types.is_integer_dtype(series) and series.nunique() <= _MAX_INTEGER_CATEGORIES
    )
    if is_label:
        categorical = series.astype("category")
        return categorical, "categorical", list(categorical.cat.categories)

    if pd.api.types.is_numeric_dtype(series):
        return series.to_numpy(), "continuous", None

    non_na = series.dropna()
    if not non_na.empty and non_na.map(lambda v: isinstance(v, str) and v.startswith("#")).all():
        return series, "rgb", None

    categorical = series.astype("category")
    return categorical, "categorical", list(categorical.cat.categories)



def _resolve_color_input(
    adata: AnnData,
    *,
    color: Optional[Union[str, Sequence, np.ndarray, pd.Series]],
    color_source: Optional[Literal["obs", "obsm"]],
    color_slot: Optional[str],
    color_type: Optional[Literal["auto", "categorical", "continuous"]] = "auto",
) -> tuple[Optional[Union[np.ndarray, pd.Series]], Literal["none", "rgb", "categorical", "continuous"], Optional[list[str]]]:
    force = None if (color_type is None or color_type == "auto") else color_type
    if isinstance(color, str):
        if color_source is None:
            raise ValueError("color_source must be set when color is a key string.")
        if color_source == "obs":
            if color not in adata.obs.columns:
                raise missing_key("Column", color, "adata.obs", adata.obs.columns)
            return _classify_color_values(adata.obs[color], force=force)
        if color_source == "obsm":
            if color not in adata.obsm:
                raise missing_key("Key", color, "adata.obsm", adata.obsm.keys())
            values = np.asarray(adata.obsm[color])
            if values.ndim == 2 and values.shape[1] == 3:
                return values, "rgb", None
            if values.ndim == 1:
                return _classify_color_values(values, force=force)
            raise ValueError("Unsupported obsm color shape; expected 1D or Nx3.")

    if color is not None:
        return _classify_color_values(color, force=force)

    if color_slot and color_slot in adata.obsm:
        slot_vals = np.asarray(adata.obsm[color_slot])
        if slot_vals.ndim == 2 and slot_vals.shape[1] == 3 and slot_vals.shape[0] == adata.n_obs:
            return slot_vals, "rgb", None

    return None, "none", None


def _prepare_umap_context(
    adata: AnnData,
    *,
    color: Optional[Union[str, Sequence, np.ndarray, pd.Series]],
    color_source: Optional[Literal["obs", "obsm"]],
    color_type: Optional[Literal["auto", "categorical", "continuous"]],
    basis: str,
    alpha: Union[float, Sequence[float]],
    fig_dpi: float,
    fig_size: tuple[float, float],
    trans_attr: Optional[Union[str, Sequence[float], np.ndarray]],
    trans_fac: float,
    trans_th: float,
    color_slot: Optional[str],
    n_dims: Literal[2, 3] = 2,
    fallback_basis: Optional[str] = None,
    alpha_reduction: Optional[Literal["mean"]] = None,
) -> _PreparedUmapContext:
    coords = resolve_embedding(adata, basis, n_dims=n_dims, fallback_basis=fallback_basis)
    values, kind, categories = _resolve_color_input(
        adata,
        color=color,
        color_source=color_source,
        color_slot=color_slot,
        color_type=color_type,
    )

    alpha_values = _prepare_alpha(alpha, adata.n_obs)
    if trans_attr is not None:
        trans_vals = resolve_numeric_vector(adata, trans_attr, "trans_attr")
        alpha_values = alpha_values * compute_transparency(trans_vals, trans_fac, trans_th)
    alpha_is_array = isinstance(alpha, (list, tuple, np.ndarray, pd.Series)) or trans_attr is not None
    if alpha_reduction == "mean":
        alpha_arg = float(np.mean(alpha_values)) if alpha_values.size else 1.0
        alpha_is_array = False
    else:
        alpha_arg = None if alpha_is_array else float(alpha_values[0])
    width_px, height_px = _fig_size_to_px(fig_size, fig_dpi)

    return _PreparedUmapContext(
        coords=coords,
        values=values,
        kind=kind,
        categories=categories,
        alpha_values=alpha_values,
        alpha_is_array=alpha_is_array,
        alpha_arg=alpha_arg,
        width_px=width_px,
        height_px=height_px,
    )


def _build_base_frame(ctx: _PreparedUmapContext) -> pd.DataFrame:
    data = {"x": ctx.coords[:, 0], "y": ctx.coords[:, 1]}
    if ctx.alpha_is_array:
        data["alpha"] = ctx.alpha_values
    return pd.DataFrame(data)


def _prepare_categorical_payload(
    values: Union[np.ndarray, pd.Series, Sequence],
    *,
    categories: Optional[Sequence[str]],
    palette: Optional[Union[str, Sequence[str], dict]],
    na_color: str,
) -> tuple[pd.Series, np.ndarray, list[str], dict[str, str]]:
    series = pd.Series(values).astype("category")
    had_na = bool(series.isna().any())
    if had_na:
        series = series.cat.add_categories(["NA"]).fillna("NA")
    categories_out = list(series.cat.categories) if categories is None else list(categories)
    if had_na and "NA" not in categories_out:
        categories_out.append("NA")
    categories_out = sort_categories(categories_out)
    color_map = build_discrete_color_map(categories_out, palette)
    if "NA" in color_map:
        color_map["NA"] = na_color
    color_map = {str(key): value for key, value in color_map.items()}
    labels = series.astype(str).to_numpy()
    return series, labels, categories_out, color_map


def _compute_label_positions(
    plot_df: pd.DataFrame,
    *,
    nudge_text: bool,
) -> pd.DataFrame:
    label_df = plot_df.groupby("color", as_index=False)[["x", "y"]].median()
    if nudge_text and not label_df.empty:
        x_range = plot_df["x"].max() - plot_df["x"].min()
        y_range = plot_df["y"].max() - plot_df["y"].min()
        label_df["x"] += (label_df["x"].rank() / len(label_df)) * x_range * 0.02
        label_df["y"] += (label_df["y"].rank() / len(label_df)) * y_range * 0.02
    return label_df


def _prepare_continuous_values(
    values: Union[np.ndarray, Sequence, pd.Series],
    *,
    vmin: Optional[float],
    vmax: Optional[float],
) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if vmin is not None:
        arr = np.maximum(arr, vmin)
    if vmax is not None:
        arr = np.minimum(arr, vmax)
    return arr


def _prepare_rgb_values(values: Union[np.ndarray, pd.Series, Sequence]) -> list[str]:
    arr = np.asarray(values)
    if arr.ndim == 2 and arr.shape[1] == 3:
        return ensure_rgb_hex(arr)
    return pd.Series(values).astype(str).tolist()


def _validate_sampling_args(
    sampling: Literal["none", "random"],
    sample_n: Optional[int],
    tooltips: Literal["none", "default"],
) -> None:
    if sampling not in {"none", "random"}:
        raise ValueError("sampling must be one of 'none' or 'random'.")
    if sampling == "random":
        if sample_n is None:
            raise ValueError("sample_n must be provided when sampling='random'.")
        if int(sample_n) <= 0:
            raise ValueError("sample_n must be a positive integer when sampling='random'.")
    if tooltips not in {"none", "default"}:
        raise ValueError("tooltips must be one of 'none' or 'default'.")


def _point_render_kwargs(
    *,
    size: float,
    alpha_arg: Optional[float],
    sampling: Literal["none", "random"],
    sample_n: Optional[int],
    sampling_seed: int,
    tooltips: Literal["none", "default"],
    sampling_random,
) -> dict:
    kwargs = {"size": size}
    if alpha_arg is not None:
        kwargs["alpha"] = alpha_arg
    if sampling == "random":
        kwargs["sampling"] = sampling_random(int(sample_n), seed=sampling_seed)
    else:
        kwargs["sampling"] = "none"
    if tooltips == "none":
        kwargs["tooltips"] = "none"
    return kwargs


def _mpl_to_rgba_array():
    try:
        from matplotlib.colors import to_rgba_array
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("matplotlib is required for raster UMAP plotting.") from exc
    return to_rgba_array


def _rgba_values(
    colors: Union[str, Sequence[str], np.ndarray],
    *,
    n_obs: int,
    alpha_values: Optional[np.ndarray],
    alpha_arg: Optional[float],
) -> np.ndarray:
    to_rgba_array = _mpl_to_rgba_array()
    if isinstance(colors, str):
        rgba = np.repeat(to_rgba_array([colors]), n_obs, axis=0)
    else:
        rgba = to_rgba_array(np.asarray(colors))
        if rgba.shape[0] == 1 and n_obs > 1:
            rgba = np.repeat(rgba, n_obs, axis=0)
    if alpha_values is not None:
        rgba[:, 3] = np.asarray(alpha_values, dtype=float)
    elif alpha_arg is not None:
        rgba[:, 3] = float(alpha_arg)
    return rgba


def _style_raster_axes(ax, *, title: Optional[str]) -> None:
    ax.set_aspect("auto")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title)


def _raster_marker_area(size: float) -> float:
    size = max(float(size), 0.1)
    return size * size


def _render_umap_raster(
    ax,
    ctx: _PreparedUmapContext,
    *,
    cmap: Optional[Union[str, Sequence[str]]],
    palette: Optional[Union[str, Sequence[str], dict]],
    size: float,
    legend: bool,
    title: Optional[str],
    vmin: Optional[float],
    vmax: Optional[float],
    order: Optional[Union[str, Sequence[int]]],
    na_color: str,
    hide_na: bool,
    text_labels: bool,
    text_label_size: float,
    nudge_text: bool,
) -> None:
    try:
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import LinearSegmentedColormap, Normalize
        from matplotlib.lines import Line2D
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("matplotlib is required for raster UMAP plotting.") from exc

    marker_area = _raster_marker_area(size)
    per_point_alpha = ctx.alpha_values if ctx.alpha_is_array else None
    scalar_alpha = None if ctx.alpha_is_array else ctx.alpha_arg

    if ctx.kind == "none":
        rgba = _rgba_values(
            "#4c72b0",
            n_obs=ctx.coords.shape[0],
            alpha_values=per_point_alpha,
            alpha_arg=scalar_alpha,
        )
        ax.scatter(
            ctx.coords[:, 0],
            ctx.coords[:, 1],
            s=marker_area,
            c=rgba,
            linewidths=0,
            edgecolors="none",
            rasterized=True,
        )

    elif ctx.kind == "rgb":
        colors = _prepare_rgb_values(ctx.values)
        rgba = _rgba_values(
            colors,
            n_obs=ctx.coords.shape[0],
            alpha_values=per_point_alpha,
            alpha_arg=scalar_alpha,
        )
        ax.scatter(
            ctx.coords[:, 0],
            ctx.coords[:, 1],
            s=marker_area,
            c=rgba,
            linewidths=0,
            edgecolors="none",
            rasterized=True,
        )

    elif ctx.kind == "categorical":
        _, labels, _, color_map = _prepare_categorical_payload(
            ctx.values,
            categories=ctx.categories,
            palette=palette,
            na_color=na_color,
        )
        plot_df = _build_base_frame(ctx)
        plot_df["color"] = labels
        if hide_na and "NA" in plot_df["color"].values:
            plot_df = plot_df[plot_df["color"] != "NA"].copy()
        point_colors = plot_df["color"].map(color_map).to_numpy()
        alpha_vec = plot_df["alpha"].to_numpy() if ctx.alpha_is_array else None
        rgba = _rgba_values(
            point_colors,
            n_obs=len(plot_df),
            alpha_values=alpha_vec,
            alpha_arg=scalar_alpha,
        )
        ax.scatter(
            plot_df["x"].to_numpy(),
            plot_df["y"].to_numpy(),
            s=marker_area,
            c=rgba,
            linewidths=0,
            edgecolors="none",
            rasterized=True,
        )

        if text_labels and not plot_df.empty:
            label_df = _compute_label_positions(plot_df, nudge_text=nudge_text)
            for _, row in label_df.iterrows():
                ax.text(row["x"], row["y"], row["color"], fontsize=text_label_size, color="black")

        if legend:
            present_labels = set(plot_df["color"].unique().tolist())
            legend_labels = [label for label in color_map if label in present_labels]
            handles = [
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="",
                    markerfacecolor=color_map[label],
                    markeredgecolor="none",
                    markersize=max(np.sqrt(marker_area), 4.0),
                    label=label,
                )
                for label in legend_labels
            ]
            if handles:
                ncol = 1 + len(handles) // 20
                ax.legend(
                    handles=handles,
                    loc="center left",
                    bbox_to_anchor=(1.02, 0.5),
                    frameon=False,
                    ncol=ncol,
                    fontsize=max(6.0, 9.0 - 0.5 * (ncol - 1)),
                )

    else:
        values = _prepare_continuous_values(ctx.values, vmin=vmin, vmax=vmax)
        base_df = _build_base_frame(ctx)
        plot_df = base_df.copy()
        plot_df["value"] = values
        non_na = plot_df[~np.isnan(values)].copy()
        na_df = base_df[np.isnan(values)].copy()

        order_use = "sort" if order is None else order
        non_na = apply_point_order(non_na, order_use, values[~np.isnan(values)])

        gradient = normalize_cmap_spec(cmap)
        cmap_obj = LinearSegmentedColormap.from_list("actionet_gradient", gradient)
        if non_na.empty:
            norm = Normalize(vmin=0.0, vmax=1.0)
        else:
            vmin_eff = float(np.nanmin(non_na["value"])) if vmin is None else float(vmin)
            vmax_eff = float(np.nanmax(non_na["value"])) if vmax is None else float(vmax)
            if np.isclose(vmin_eff, vmax_eff):
                vmax_eff = vmin_eff + 1e-12
            norm = Normalize(vmin=vmin_eff, vmax=vmax_eff)

        if not non_na.empty:
            if ctx.alpha_is_array:
                rgba = cmap_obj(norm(non_na["value"].to_numpy()))
                rgba[:, 3] = non_na["alpha"].to_numpy()
                ax.scatter(
                    non_na["x"].to_numpy(),
                    non_na["y"].to_numpy(),
                    s=marker_area,
                    c=rgba,
                    linewidths=0,
                    edgecolors="none",
                    rasterized=True,
                )
            else:
                ax.scatter(
                    non_na["x"].to_numpy(),
                    non_na["y"].to_numpy(),
                    s=marker_area,
                    c=non_na["value"].to_numpy(),
                    cmap=cmap_obj,
                    norm=norm,
                    alpha=scalar_alpha,
                    linewidths=0,
                    edgecolors="none",
                    rasterized=True,
                )

        if not na_df.empty:
            alpha_vec = na_df["alpha"].to_numpy() if ctx.alpha_is_array else None
            rgba = _rgba_values(
                na_color,
                n_obs=len(na_df),
                alpha_values=alpha_vec,
                alpha_arg=scalar_alpha,
            )
            ax.scatter(
                na_df["x"].to_numpy(),
                na_df["y"].to_numpy(),
                s=marker_area,
                c=rgba,
                linewidths=0,
                edgecolors="none",
                rasterized=True,
            )

        if legend and not non_na.empty:
            mappable = ScalarMappable(norm=norm, cmap=cmap_obj)
            mappable.set_array(non_na["value"].to_numpy())
            ax.figure.colorbar(mappable, ax=ax)

    _style_raster_axes(ax, title=title)


def plot_umap(
    adata: AnnData,
    color: Optional[Union[str, Sequence, np.ndarray, pd.Series]] = None,
    color_source: Optional[Literal["obs", "obsm"]] = "obs",
    color_type: Optional[Literal["auto", "categorical", "continuous"]] = "auto",
    basis: str = "umap_2d_actionet",
    cmap: Optional[Union[str, Sequence[str]]] = "magma",
    palette: Optional[Union[str, Sequence[str], dict]] = "tab20",
    size: float = 1.5,
    alpha: Union[float, Sequence[float]] = 1,
    legend: bool = True,
    fig_size: tuple[float, float] = (6, 5),
    fig_dpi: float = 100.0,
    title: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    order: Optional[Union[str, Sequence[int]]] = None,
    na_color: str = "#cccccc",
    trans_attr: Optional[Union[str, Sequence[float], np.ndarray]] = None,
    trans_fac: float = 3.0,
    trans_th: float = -0.5,
    hide_na: bool = False,
    color_slot: Optional[str] = "colors_actionet",
    text_labels: bool = False,
    text_label_size: float = 9.0,
    nudge_text: bool = False,
    sampling: Literal["none", "random"] = "none",
    sample_n: Optional[int] = None,
    sampling_seed: int = 37,
    tooltips: Literal["none", "default"] = "none",
) -> Any:
    """Plot the cells on a 2D layout, colored by a variable, with lets-plot.

    Colors are categorical (one per category, from `palette`), continuous (a gradient, from `cmap`)
    or given as RGB values. Without `color`, cells have the colors in `adata.obsm[color_slot]`,
    which [`run_actionet`][actionet.run_actionet] computes from its 3D layout. Needs the
    [`plotting` extra][plotting] (`pip install ".[plotting]"`).

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    color : str or array_like of values or None
        Values that color the cells: a key of `adata.obs` (or of `adata.obsm`, see `color_source`),
        or one value per cell. Cells x 3 RGB values, or strings that all start with `#`, are used as
        the colors. `None` uses `color_slot`.
    color_source : str
        One of `"obs"` or `"obsm"`.
        Where a key `color` is looked up. A key of `adata.obsm` must hold cells x 3 RGB values.
    color_type : str
        One of `"auto"`, `"categorical"` or `"continuous"`.
        One color per category, or a gradient. `"auto"` gives a gradient to numbers, except
        integers with at most 100 distinct values, such as `obs["assigned_archetype"]`, and
        categories to the rest.
    basis : str
        Key of the layout in `adata.obsm`; its first two columns are plotted. The default is the
        2D layout of [`run_actionet`][actionet.run_actionet] and
        [`layout_network`][actionet.layout_network].
    cmap : str or list of str
        Gradient of continuous values: a list of colors, or a name: `"viridis"`, `"magma"`,
        `"inferno"`, `"plasma"`, `"cividis"`, `"greys"`, `"BlGrRd"`, `"RdYlBu"`, `"Spectral"` or any
        matplotlib colormap.
    palette : str or list of str or dict
        Colors of the categories: `"tab20"`, `"Set1"`, `"Set2"` or `"Set3"`, a list of colors, or a
        dict from category to color. A short list is repeated; categories missing from a dict, and
        other names, get the colors of `"tab20"`.
    size : float
        Point size.
    alpha : float or array_like of float
        Opacity, from 0 (transparent) to 1: one value, or one per cell.
    legend : bool
        Show the legend.
    fig_size : tuple of float
        Size of the figure in inches, (width, height).
    fig_dpi : float
        Dots per inch; the figure is `fig_size` times `fig_dpi` pixels.
    title : str or None
        Title of the figure. `None` for no title.
    vmin : float or None
        Continuous values below it are drawn as `vmin`. `None` clips none.
    vmax : float or None
        Continuous values above it are drawn as `vmax`. `None` clips none.
    order : str or array_like of int or None
        Drawing order of the points with continuous values: `"sort"` draws the highest last (on
        top), `"random"` in random order, and an array gives positions among the cells that have a
        value. `None` uses `"sort"`.
    na_color : str
        Color of cells with a missing value.
    trans_attr : str or array_like of float or None
        Values, a key of `adata.obs` or one per cell, that make cells with low values transparent:
        the opacity of a cell whose z-score `z` is below `trans_th` is multiplied by
        `(1 + exp(-trans_fac * (z - trans_th))) ** -trans_fac`. `None` changes no opacity.
    trans_fac : float
        How fast cells fade below `trans_th` (see `trans_attr`).
    trans_th : float
        z-score of `trans_attr` below which cells fade.
    hide_na : bool
        Leave out the cells with a missing category.
    color_slot : str or None
        Key of `adata.obsm` with cells x 3 RGB colors, used when `color` is `None`; the default is
        that of [`run_actionet`][actionet.run_actionet] and
        [`compute_node_colors`][actionet.compute_node_colors]. Without it, all cells have one
        color.
    text_labels : bool
        Write every category at the median position of its cells.
    text_label_size : float
        Font size of the labels.
    nudge_text : bool
        Shift the labels a little, by their rank, against overlaps.
    sampling : str
        `"random"` draws `sample_n` cells, chosen at random by lets-plot; `"none"` draws all.
    sample_n : int or None
        Number of cells drawn with `sampling="random"`, where it is required.
    sampling_seed : int
        Seed of `sampling="random"`.
    tooltips : str
        `"default"` shows the tooltips of lets-plot on hover; `"none"` renders faster.

    Returns
    -------
    lets_plot.plot.core.PlotSpec
        The lets-plot figure. A notebook shows it; `to_png(path)` and `to_pdf(path)` save it.

    Raises
    ------
    ValueError
        If `basis` is not in `adata.obsm` or has fewer than two columns, or for an unknown `cmap`
        name; if `sampling="random"` without `sample_n`; if `color` is not in `adata.obs` (or
        `adata.obsm`).
    ImportError
        If lets-plot is not installed.

    Warns
    -----
    UserWarning
        If `cmap` is not the default and the colors are not continuous; if `palette` has fewer
        colors than there are categories (colors repeat).

    See Also
    --------
    - [`plot_umap_raster`][actionet.plot_umap_raster]: The same plot with matplotlib, for many
      cells.
    - [`plot_umap_interactive`][actionet.plot_umap_interactive]: An interactive plot with Plotly.
    - [`plot_feature_expression`][actionet.plot_feature_expression]: The expression of genes on the
      layout.

    Notes
    -----
    A notebook draws lets-plot figures with JavaScript; `LetsPlot.setup_html(no_js=True)` (from
    `lets_plot`) shows them as static SVG images instead, without tooltips.

    Every cell is a point of the figure, so the figures of many cells are large and slow to draw.
    [`plot_umap_raster`][actionet.plot_umap_raster] draws them several times faster, and
    `sampling="random"` draws a subset.

    Examples
    --------
    >>> import actionet as an
    >>> an.run_actionet(adata)
    >>> an.plot_umap(adata, color="assigned_archetype")
    """

    _validate_sampling_args(sampling, sample_n, tooltips)

    try:
        from lets_plot import (
            aes,
            element_blank,
            geom_point,
            geom_text,
            ggplot,
            ggsize,
            labs,
            sampling_random,
            scale_alpha_identity,
            scale_color_gradientn,
            scale_color_identity,
            scale_color_manual,
            theme,
            theme_void,
        )
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("lets-plot is required for static UMAP plotting.") from exc

    ctx = _prepare_umap_context(
        adata,
        color=color,
        color_source=color_source,
        color_type=color_type,
        basis=basis,
        alpha=alpha,
        fig_dpi=fig_dpi,
        fig_size=fig_size,
        trans_attr=trans_attr,
        trans_fac=trans_fac,
        trans_th=trans_th,
        color_slot=color_slot,
    )

    _warn_cmap_ignored(ctx.kind, cmap)

    point_kwargs = _point_render_kwargs(
        size=size,
        alpha_arg=ctx.alpha_arg,
        sampling=sampling,
        sample_n=sample_n,
        sampling_seed=sampling_seed,
        tooltips=tooltips,
        sampling_random=sampling_random,
    )

    def _base_aes(color_key: Optional[str] = None):
        mapping_kwargs = {}
        if color_key is not None:
            mapping_kwargs["color"] = color_key
        if ctx.alpha_is_array:
            mapping_kwargs["alpha"] = "alpha"
        return aes("x", "y", **mapping_kwargs)

    if ctx.kind == "none":
        plot_df = _build_base_frame(ctx)
        plot = ggplot() + geom_point(
            data=plot_df,
            mapping=_base_aes(),
            color="#4c72b0",
            inherit_aes=False,
            **point_kwargs,
        )

    elif ctx.kind == "rgb":
        plot_df = _build_base_frame(ctx)
        plot_df["color"] = _prepare_rgb_values(ctx.values)
        plot = ggplot(plot_df, _base_aes("color")) + geom_point(show_legend=legend, **point_kwargs)
        plot = plot + scale_color_identity()

    elif ctx.kind == "categorical":
        _, labels, _, color_map = _prepare_categorical_payload(
            ctx.values,
            categories=ctx.categories,
            palette=palette,
            na_color=na_color,
        )
        plot_df = _build_base_frame(ctx)
        plot_df["color"] = labels
        if hide_na and "NA" in plot_df["color"].values:
            plot_df = plot_df[plot_df["color"] != "NA"].copy()
        plot = ggplot(plot_df, _base_aes("color")) + geom_point(**point_kwargs)
        plot = plot + scale_color_manual(values=color_map)
        if text_labels and not plot_df.empty:
            label_df = _compute_label_positions(plot_df, nudge_text=nudge_text)
            plot = plot + geom_text(
                data=label_df,
                mapping=aes("x", "y", label="color"),
                size=text_label_size,
                color="black",
                show_legend=False,
                inherit_aes=False,
            )

    else:
        values = _prepare_continuous_values(ctx.values, vmin=vmin, vmax=vmax)
        base_df = _build_base_frame(ctx)
        plot_df = base_df.copy()
        plot_df["value"] = values
        non_na = plot_df[~np.isnan(values)].copy()
        na_df = base_df[np.isnan(values)].copy()
        order_use = "sort" if order is None else order
        non_na = apply_point_order(non_na, order_use, values[~np.isnan(values)])
        plot = ggplot(non_na, _base_aes("value")) + geom_point(**point_kwargs)
        if not na_df.empty:
            plot = plot + geom_point(
                data=na_df,
                mapping=_base_aes(),
                color=na_color,
                show_legend=False,
                inherit_aes=False,
                **point_kwargs,
            )
        plot = plot + scale_color_gradientn(colors=normalize_cmap_spec(cmap))

    if ctx.alpha_is_array:
        plot = plot + scale_alpha_identity()

    plot = plot + theme_void() + ggsize(ctx.width_px, ctx.height_px)
    plot = plot + theme(
        legend_position="right" if legend else "none",
        legend_title=element_blank(),
    )

    if title:
        plot = plot + labs(title=title)

    return plot


def plot_umap_raster(
    adata: AnnData,
    color: Optional[Union[str, Sequence, np.ndarray, pd.Series]] = None,
    color_source: Optional[Literal["obs", "obsm"]] = "obs",
    color_type: Optional[Literal["auto", "categorical", "continuous"]] = "auto",
    basis: str = "umap_2d_actionet",
    cmap: Optional[Union[str, Sequence[str]]] = "magma",
    palette: Optional[Union[str, Sequence[str], dict]] = "tab20",
    size: float = 1.5,
    alpha: Union[float, Sequence[float]] = 1,
    legend: bool = True,
    fig_size: tuple[float, float] = (6, 5),
    fig_dpi: float = 100.0,
    title: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    order: Optional[Union[str, Sequence[int]]] = None,
    na_color: str = "#cccccc",
    trans_attr: Optional[Union[str, Sequence[float], np.ndarray]] = None,
    trans_fac: float = 3.0,
    trans_th: float = -0.5,
    hide_na: bool = False,
    color_slot: Optional[str] = "colors_actionet",
    text_labels: bool = False,
    text_label_size: float = 9.0,
    nudge_text: bool = False,
    ax=None,
) -> Any:
    """Plot the cells on a 2D layout, colored by a variable, with matplotlib.

    Same as [`plot_umap`][actionet.plot_umap], drawn with matplotlib: the points are a bitmap, also
    in PDF and SVG files, which keeps the figures of many cells small and fast to draw. Needs the
    [`plotting` extra][plotting] (`pip install ".[plotting]"`).

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    color : str or array_like of values or None
        Values that color the cells: a key of `adata.obs` (or of `adata.obsm`, see `color_source`),
        or one value per cell. Cells x 3 RGB values, or strings that all start with `#`, are used as
        the colors. `None` uses `color_slot`.
    color_source : str
        One of `"obs"` or `"obsm"`.
        Where a key `color` is looked up. A key of `adata.obsm` must hold cells x 3 RGB values.
    color_type : str
        One of `"auto"`, `"categorical"` or `"continuous"`.
        One color per category, or a gradient. `"auto"` gives a gradient to numbers, except
        integers with at most 100 distinct values, such as `obs["assigned_archetype"]`, and
        categories to the rest.
    basis : str
        Key of the layout in `adata.obsm`; its first two columns are plotted. The default is the
        2D layout of [`run_actionet`][actionet.run_actionet] and
        [`layout_network`][actionet.layout_network].
    cmap : str or list of str
        Gradient of continuous values: a list of colors, or a name: `"viridis"`, `"magma"`,
        `"inferno"`, `"plasma"`, `"cividis"`, `"greys"`, `"BlGrRd"`, `"RdYlBu"`, `"Spectral"` or any
        matplotlib colormap.
    palette : str or list of str or dict
        Colors of the categories: `"tab20"`, `"Set1"`, `"Set2"` or `"Set3"`, a list of colors, or a
        dict from category to color. A short list is repeated; categories missing from a dict, and
        other names, get the colors of `"tab20"`.
    size : float
        Point size: the diameter, in points.
    alpha : float or array_like of float
        Opacity, from 0 (transparent) to 1: one value, or one per cell.
    legend : bool
        Show the legend.
    fig_size : tuple of float
        Size of the figure in inches, (width, height).
    fig_dpi : float
        Dots per inch; the figure is `fig_size` times `fig_dpi` pixels.
    title : str or None
        Title of the figure. `None` for no title.
    vmin : float or None
        Continuous values below it are drawn as `vmin`. `None` clips none.
    vmax : float or None
        Continuous values above it are drawn as `vmax`. `None` clips none.
    order : str or array_like of int or None
        Drawing order of the points with continuous values: `"sort"` draws the highest last (on
        top), `"random"` in random order, and an array gives positions among the cells that have a
        value. `None` uses `"sort"`.
    na_color : str
        Color of cells with a missing value.
    trans_attr : str or array_like of float or None
        Values, a key of `adata.obs` or one per cell, that make cells with low values transparent:
        the opacity of a cell whose z-score `z` is below `trans_th` is multiplied by
        `(1 + exp(-trans_fac * (z - trans_th))) ** -trans_fac`. `None` changes no opacity.
    trans_fac : float
        How fast cells fade below `trans_th` (see `trans_attr`).
    trans_th : float
        z-score of `trans_attr` below which cells fade.
    hide_na : bool
        Leave out the cells with a missing category.
    color_slot : str or None
        Key of `adata.obsm` with cells x 3 RGB colors, used when `color` is `None`; the default is
        that of [`run_actionet`][actionet.run_actionet] and
        [`compute_node_colors`][actionet.compute_node_colors]. Without it, all cells have one
        color.
    text_labels : bool
        Write every category at the median position of its cells.
    text_label_size : float
        Font size of the labels.
    nudge_text : bool
        Shift the labels a little, by their rank, against overlaps.
    ax : matplotlib.axes.Axes or None
        Axes to draw into; `fig_size` and `fig_dpi` are then not used. `None` draws into a new
        figure.

    Returns
    -------
    matplotlib.figure.Figure
        The figure: a new one, or that of `ax`.

    Raises
    ------
    ValueError
        If `basis` is not in `adata.obsm` or has fewer than two columns, or for an unknown `cmap`
        name; if `color` is not in `adata.obs` (or `adata.obsm`).
    ImportError
        If matplotlib is not installed.

    Warns
    -----
    UserWarning
        If `cmap` is not the default and the colors are not continuous; if `palette` has fewer
        colors than there are categories (colors repeat).

    See Also
    --------
    - [`plot_umap`][actionet.plot_umap]: The same plot with lets-plot.
    - [`plot_feature_expression_raster`][actionet.plot_feature_expression_raster]: The expression of
      genes on the layout.

    Notes
    -----
    The axes, labels and legend stay vectors in PDF and SVG files. A new figure is not managed by
    pyplot: a notebook shows it when a cell returns it, and `fig.savefig(path)` saves it;
    `plt.show()` does not show it.
    """
    if ax is None:
        try:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("matplotlib is required for raster UMAP plotting.") from exc
        # A bare Figure, not registered with pyplot, so that the inline backend shows it once
        # (not again at the end of the cell); the active backend is left as it is, which works in
        # Jupyter, VS Code, Qt/Tk sessions and headless jobs. Display in IPython relies on the
        # formatter of `register_figure_display_formatter` (utils.py).
        fig = Figure(figsize=fig_size, dpi=fig_dpi, facecolor="white", layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
    else:
        fig = ax.figure

    ctx = _prepare_umap_context(
        adata,
        color=color,
        color_source=color_source,
        color_type=color_type,
        basis=basis,
        alpha=alpha,
        fig_dpi=fig_dpi,
        fig_size=fig_size,
        trans_attr=trans_attr,
        trans_fac=trans_fac,
        trans_th=trans_th,
        color_slot=color_slot,
    )

    _warn_cmap_ignored(ctx.kind, cmap)

    _render_umap_raster(
        ax,
        ctx,
        cmap=cmap,
        palette=palette,
        size=size,
        legend=legend,
        title=title,
        vmin=vmin,
        vmax=vmax,
        order=order,
        na_color=na_color,
        hide_na=hide_na,
        text_labels=text_labels,
        text_label_size=text_label_size,
        nudge_text=nudge_text,
    )

    return fig


def plot_umap_interactive(
    adata: AnnData,
    color: Optional[Union[str, Sequence, np.ndarray, pd.Series]] = None,
    color_source: Optional[Literal["obs", "obsm"]] = "obs",
    color_type: Optional[Literal["auto", "categorical", "continuous"]] = "auto",
    basis: str = "umap_2d_actionet",
    cmap: Optional[Union[str, Sequence[str]]] = "magma",
    palette: Optional[Union[str, Sequence[str], dict]] = "tab20",
    size: float = 3,
    alpha: Union[float, Sequence[float]] = 1,
    legend: bool = True,
    hover_text: Optional[Union[str, Sequence, np.ndarray, pd.Series]] = None,
    title: Optional[str] = None,
    fig_size: tuple[Optional[int], Optional[int]] = (None, None),
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    na_color: str = "#cccccc",
    hide_na: bool = False,
    color_slot: Optional[str] = "colors_actionet",
    trans_attr: Optional[Union[str, Sequence[float], np.ndarray]] = None,
    trans_fac: float = 3.0,
    trans_th: float = -0.5,
    plot_3d: bool = False,
) -> Any:
    """Plot the cells on a 2D or 3D layout, colored by a variable, as an interactive Plotly figure.

    Like [`plot_umap`][actionet.plot_umap], with zoom and hover, drawn with WebGL. Needs the
    [`plotting` extra][plotting] (`pip install ".[plotting]"`).

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    color : str or array_like of values or None
        Values that color the cells: a key of `adata.obs` (or of `adata.obsm`, see `color_source`),
        or one value per cell. Cells x 3 RGB values, or strings that all start with `#`, are used as
        the colors. `None` uses `color_slot`.
    color_source : str
        One of `"obs"` or `"obsm"`.
        Where a key `color` is looked up. A key of `adata.obsm` must hold cells x 3 RGB values.
    color_type : str
        One of `"auto"`, `"categorical"` or `"continuous"`.
        One color per category, or a gradient. `"auto"` gives a gradient to numbers, except
        integers with at most 100 distinct values, such as `obs["assigned_archetype"]`, and
        categories to the rest.
    basis : str
        Key of the layout in `adata.obsm`; its first two columns (three with `plot_3d`) are
        plotted. The default is the 2D layout of [`run_actionet`][actionet.run_actionet] and
        [`layout_network`][actionet.layout_network].
    cmap : str or list of str
        Gradient of continuous values: a list of colors, or a name: `"viridis"`, `"magma"`,
        `"inferno"`, `"plasma"`, `"cividis"`, `"greys"`, `"BlGrRd"`, `"RdYlBu"`, `"Spectral"` or any
        matplotlib colormap.
    palette : str or list of str or dict
        Colors of the categories: `"tab20"`, `"Set1"`, `"Set2"` or `"Set3"`, a list of colors, or a
        dict from category to color. A short list is repeated; categories missing from a dict, and
        other names, get the colors of `"tab20"`.
    size : float
        Point size, in pixels.
    alpha : float or array_like of float
        Opacity, from 0 (transparent) to 1: one value, or one per cell. Plotly draws all cells with
        one opacity, the mean.
    legend : bool
        Show the legend of the categories. The color bar of continuous values is always shown.
    hover_text : str or array_like of values or None
        Text shown on hover: a key of `adata.obs`, or one value per cell. `None` shows the
        category, or the position of the cell (from 1).
    title : str or None
        Title of the figure. `None` for no title.
    fig_size : tuple of int or None
        Size of the figure in pixels, (width, height). `None` follows the size of the notebook cell
        or window.
    vmin : float or None
        Continuous values below it are drawn as `vmin`. `None` clips none.
    vmax : float or None
        Continuous values above it are drawn as `vmax`. `None` clips none.
    na_color : str
        Color of cells with a missing category.
    hide_na : bool
        Leave out the cells with a missing category.
    color_slot : str or None
        Key of `adata.obsm` with cells x 3 RGB colors, used when `color` is `None`; the default is
        that of [`run_actionet`][actionet.run_actionet] and
        [`compute_node_colors`][actionet.compute_node_colors]. Without it, all cells have one
        color.
    trans_attr : str or array_like of float or None
        Values, a key of `adata.obs` or one per cell, that make cells with low values transparent:
        the opacity of a cell whose z-score `z` is below `trans_th` is multiplied by
        `(1 + exp(-trans_fac * (z - trans_th))) ** -trans_fac`. `None` changes no opacity. Here
        the opacities are averaged (see `alpha`).
    trans_fac : float
        How fast cells fade below `trans_th` (see `trans_attr`).
    trans_th : float
        z-score of `trans_attr` below which cells fade.
    plot_3d : bool
        Plot the first three columns of `basis` in 3D. If `basis` has only two,
        `adata.obsm["umap_3d_actionet"]` is plotted, the 3D layout of
        [`run_actionet`][actionet.run_actionet] and of [`layout_network`][actionet.layout_network]
        with `n_components=3`.

    Returns
    -------
    plotly.graph_objects.Figure
        The Plotly figure. A notebook shows it; `write_html(path)` saves it.

    Raises
    ------
    ValueError
        If `basis` is not in `adata.obsm` or has too few columns, or for an unknown `cmap` name; if
        `hover_text` does not have one value per cell; if `color` or `hover_text` is not in
        `adata.obs` (or `adata.obsm`).
    ImportError
        If Plotly is not installed.

    Warns
    -----
    UserWarning
        If `cmap` is not the default and the colors are not continuous; if `palette` has fewer
        colors than there are categories (colors repeat).

    See Also
    --------
    - [`plot_umap`][actionet.plot_umap]: A static plot with lets-plot.
    """

    try:
        import plotly.express as px
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("plotly is required for interactive UMAP plotting.") from exc

    n_dims: Literal[2, 3] = 3 if plot_3d else 2
    ctx = _prepare_umap_context(
        adata,
        color=color,
        color_source=color_source,
        color_type=color_type,
        basis=basis,
        alpha=alpha,
        fig_dpi=100.0,
        fig_size=(0.0, 0.0),
        trans_attr=trans_attr,
        trans_fac=trans_fac,
        trans_th=trans_th,
        color_slot=color_slot,
        n_dims=n_dims,
        fallback_basis="umap_3d_actionet" if plot_3d else None,
        # Plotly's WebGL traces take one opacity per trace, not one per point.
        alpha_reduction="mean",
    )

    _warn_cmap_ignored(ctx.kind, cmap)

    scalar_alpha = ctx.alpha_arg if ctx.alpha_arg is not None else 1.0

    if plot_3d:
        plot_df = pd.DataFrame(
            {"x": ctx.coords[:, 0], "y": ctx.coords[:, 1], "z": ctx.coords[:, 2]}
        )
    else:
        plot_df = pd.DataFrame({"x": ctx.coords[:, 0], "y": ctx.coords[:, 1]})

    color_args = {}
    category_orders_arg: dict = {}
    marker: dict = {"size": size, "opacity": scalar_alpha}
    if ctx.kind == "none":
        plot_df["color"] = "default"
        color_args["color_discrete_map"] = {"default": "#4c72b0"}
        color_key = "color"
    elif ctx.kind == "rgb":
        # One trace with a color per point: a color column would make Plotly Express draw a
        # trace, and a legend entry, for every distinct color (nearly one per cell).
        marker["color"] = _prepare_rgb_values(ctx.values)
        color_key = None
    elif ctx.kind == "categorical":
        _, labels, categories_out, color_map = _prepare_categorical_payload(
            ctx.values,
            categories=ctx.categories,
            palette=palette,
            na_color=na_color,
        )
        plot_df["color"] = labels
        if hide_na and "NA" in plot_df["color"].values:
            plot_df = plot_df[plot_df["color"] != "NA"].copy()
            categories_out = [c for c in categories_out if c != "NA"]
        color_args["color_discrete_map"] = color_map
        category_orders_arg = {"color": [str(c) for c in categories_out]}
        color_key = "color"
    else:
        values = _prepare_continuous_values(ctx.values, vmin=vmin, vmax=vmax)
        plot_df["value"] = values
        color_args["color_continuous_scale"] = normalize_cmap_spec(cmap)
        if vmin is not None or vmax is not None:
            color_args["range_color"] = (
                vmin if vmin is not None else float(np.nanmin(values)),
                vmax if vmax is not None else float(np.nanmax(values)),
            )
        color_key = "value"

    if hover_text is not None:
        if isinstance(hover_text, str):
            ht_values = adata.obs[hover_text].values
            if hide_na and ctx.kind == "categorical":
                ht_values = ht_values[plot_df.index]
            plot_df["hover_text"] = ht_values
        else:
            ht = np.asarray(hover_text)
            if len(ht) != adata.n_obs:
                raise ValueError(
                    f"hover_text length ({len(ht)}) must match adata.n_obs ({adata.n_obs})."
                )
            if hide_na and ctx.kind == "categorical":
                ht = ht[plot_df.index]
            plot_df["hover_text"] = ht
    else:
        if ctx.kind == "categorical":
            plot_df["hover_text"] = plot_df["color"]
        else:
            plot_df["hover_text"] = np.arange(1, len(plot_df) + 1)

    _axis_hidden = {"title": "", "showgrid": False, "showticklabels": False, "zeroline": False}
    _axis_hidden_3d = {
        "title": "",
        "showgrid": False,
        "showticklabels": False,
        "zeroline": False,
        "backgroundcolor": "white",
    }

    if plot_3d:
        fig = px.scatter_3d(
            plot_df,
            x="x",
            y="y",
            z="z",
            color=color_key,
            custom_data=["hover_text"],
            category_orders=category_orders_arg or None,
            **color_args,
        )
        fig.update_traces(
            marker={**marker, "line": {"width": 0}},
            hovertemplate="%{customdata[0]}<extra></extra>",
        )
        fig.update_layout(
            width=fig_size[0],
            height=fig_size[1],
            scene={
                "xaxis": _axis_hidden_3d,
                "yaxis": _axis_hidden_3d,
                "zaxis": _axis_hidden_3d,
                "bgcolor": "white",
            },
            paper_bgcolor="white",
            showlegend=legend,
            legend_title_text="",
            coloraxis_colorbar_title_text="",
        )
    else:
        fig = px.scatter(
            plot_df,
            x="x",
            y="y",
            color=color_key,
            custom_data=["hover_text"],
            render_mode="webgl",
            category_orders=category_orders_arg or None,
            **color_args,
        )
        fig.update_traces(
            marker=marker,
            hovertemplate="%{customdata[0]}<extra></extra>",
        )
        fig.update_layout(
            width=fig_size[0],
            height=fig_size[1],
            xaxis=_axis_hidden,
            yaxis=_axis_hidden,
            plot_bgcolor="white",
            paper_bgcolor="white",
            showlegend=legend,
            legend_title_text="",
            coloraxis_colorbar_title_text="",
        )

    if title:
        fig.update_layout(title=title)

    return fig

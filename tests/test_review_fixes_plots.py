"""Regression tests for the plotting fixes of the docs review."""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

lets_plot = pytest.importorskip("lets_plot")
matplotlib = pytest.importorskip("matplotlib")

from actionet.visualization import (
    plot_feature_expression,
    plot_feature_expression_raster,
    plot_mito_violin_raster,
    plot_qc_violin,
    plot_qc_violin_raster,
)


def _make_adata(n_obs: int = 12) -> AnnData:
    rng = np.random.default_rng(0)
    x = rng.poisson(2.0, size=(n_obs, 3)).astype(np.int64)
    x[: n_obs // 2, 0] = 0  # no MT-ND1 counts in group "a"
    adata = AnnData(x)
    adata.var_names = pd.Index(["MT-ND1", "GeneB", "GeneC"])
    adata.obs_names = pd.Index([f"cell{i}" for i in range(n_obs)])
    adata.obs["grp"] = pd.Categorical(["a"] * (n_obs // 2) + ["b"] * (n_obs - n_obs // 2))
    adata.obsm["umap_2d_actionet"] = rng.normal(size=(n_obs, 2))
    return adata


def _scale_kinds(plot) -> list:
    return [scale.get("scale_mapper_kind") for scale in plot.as_dict().get("scales", [])]


def test_feature_expression_integer_counts_are_continuous() -> None:
    adata = _make_adata()
    assert np.issubdtype(adata.X.dtype, np.integer)

    plot = plot_feature_expression(adata, "GeneB", method="none")
    assert _scale_kinds(plot) == ["color_gradientn"]

    fig = plot_feature_expression_raster(adata, "GeneB", method="none")
    # A gradient: the points carry their values and a colormap, not one RGBA color per category.
    assert fig.axes[0].collections[0].get_array() is not None


def test_plot_umap_interactive_missing_hover_text_column_is_value_error() -> None:
    pytest.importorskip("plotly")
    from actionet.visualization import plot_umap_interactive

    with pytest.raises(ValueError, match="Column 'nope' not found in adata.obs"):
        plot_umap_interactive(_make_adata(), hover_text="nope")


def test_qc_violin_raster_constant_group_draws_a_line() -> None:
    adata = _make_adata()
    adata.obs["const"] = 1.0

    fig = plot_qc_violin_raster(adata, keys="const", groupby="grp", boxplot=False)

    lines = [tuple(line.get_ydata()) for line in fig.axes[0].lines]
    assert lines == [(1.0, 1.0), (1.0, 1.0)]


def test_qc_violin_raster_group_without_finite_values_draws_nothing() -> None:
    adata = _make_adata()
    adata.obs["val"] = np.where(adata.obs["grp"] == "a", 5.0, np.nan)

    fig = plot_qc_violin_raster(adata, keys="val", groupby="grp", boxplot=False)

    lines = [tuple(line.get_ydata()) for line in fig.axes[0].lines]
    assert lines == [(5.0, 5.0)]


def test_mito_violin_raster_group_without_mito_counts() -> None:
    fig = plot_mito_violin_raster(_make_adata(), groupby="grp")

    assert fig.axes[0].get_title() == "Mitochondrial features (fraction)"


@pytest.mark.parametrize("plot_fn", [plot_qc_violin, plot_qc_violin_raster])
def test_qc_violin_keys_list_of_numbers_is_value_error(plot_fn) -> None:
    adata = _make_adata()
    with pytest.raises(ValueError, match="pass values as a numpy array"):
        plot_fn(adata, keys=list(np.arange(adata.n_obs, dtype=float)))


@pytest.mark.parametrize("plot_fn", [plot_qc_violin, plot_qc_violin_raster])
def test_qc_violin_keys_list_of_arrays_names_the_figures(plot_fn) -> None:
    adata = _make_adata()
    values = np.arange(adata.n_obs, dtype=float)
    adata.obs["score"] = values

    figures = plot_fn(
        adata,
        keys=["score", values, pd.Series(values, name="named"), pd.Series(values)],
        groupby="grp",
    )

    assert list(figures) == ["score", "values_1", "named", "values_3"]

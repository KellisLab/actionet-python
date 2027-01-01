"""plot_umap_interactive: RGB colors are drawn as one trace.

Regression: RGB colors (`color_slot`, the default after run_actionet) were given to Plotly Express
as a discrete color column, which made one trace and legend entry per distinct color: 5000 cells
gave 5000 traces and took about 5 s.
"""

import numpy as np
import pytest
from anndata import AnnData

pytest.importorskip("plotly")

import actionet as an  # noqa: E402


N_CELLS = 500


def _adata() -> AnnData:
    rng = np.random.default_rng(0)
    adata = AnnData(np.zeros((N_CELLS, 2)))
    adata.obsm["umap_2d_actionet"] = rng.normal(size=(N_CELLS, 2))
    adata.obsm["umap_3d_actionet"] = rng.normal(size=(N_CELLS, 3))
    adata.obsm["colors_actionet"] = rng.random((N_CELLS, 3))
    return adata


def _hex(rgb: np.ndarray) -> list[str]:
    values = np.clip(np.rint(rgb * 255), 0, 255).astype(int)
    return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in values]


@pytest.mark.parametrize("plot_3d", [False, True])
def test_rgb_colors_are_one_trace_with_a_color_per_point(plot_3d):
    adata = _adata()
    fig = an.plot_umap_interactive(adata, plot_3d=plot_3d)

    assert len(fig.data) == 1
    trace = fig.data[0]
    assert not trace.showlegend
    basis = adata.obsm["umap_3d_actionet" if plot_3d else "umap_2d_actionet"]
    np.testing.assert_allclose(trace.x, basis[:, 0])
    np.testing.assert_allclose(trace.y, basis[:, 1])
    colors = [c.lower() for c in trace.marker.color]
    assert colors == _hex(adata.obsm["colors_actionet"])


def test_categorical_colors_keep_a_trace_per_category():
    adata = _adata()
    adata.obs["group"] = np.array(["a", "b", "c"])[np.arange(N_CELLS) % 3]
    fig = an.plot_umap_interactive(adata, color="group")
    assert sorted(trace.name for trace in fig.data) == ["a", "b", "c"]

"""Fixes of the docs review in layout_network, compute_node_colors and run_actionet.

compute_node_colors refuses a backed view or a read-only backed file before it computes, as the
other functions that store results do. The rest checks what the docstrings now say.
"""

import typing
import warnings

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

import actionet as an
from actionet import _core

N_OBS = 60


def _adata(n=N_OBS, seed=0):
    rng = np.random.default_rng(seed)
    adata = ad.AnnData(rng.random((n, 8)).astype(np.float32))
    G = sp.random(n, n, density=0.2, random_state=seed, format="csr", dtype=np.float64)
    adata.obsp["actionet"] = (G + G.T).tocsr().astype(np.float32)
    adata.obsm["umap_3d_actionet"] = rng.standard_normal((n, 3))
    adata.obsm["init"] = rng.standard_normal((n, 2))
    return adata


@pytest.fixture
def open_backed(tmp_path):
    path, opened = tmp_path / "a.h5ad", []
    _adata().write_h5ad(path)

    def _open(mode="r+"):
        opened.append(ad.read_h5ad(path, backed=mode))
        return opened[-1]

    yield _open
    for adata in opened:
        adata.file.close()


@pytest.fixture
def no_colors(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("the colors were computed")

    monkeypatch.setattr(_core, "compute_node_colors", fail)


# ---- compute_node_colors: refused before computing --------------------------------------------


def test_read_only_file_is_refused_before_the_colors(open_backed, no_colors):
    adata = open_backed("r")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="compute_node_colors: the backed AnnData was opened read-only"):
            an.compute_node_colors(adata, verbose=False)
    assert "colors_actionet" not in adata.obsm
    assert not [w for w in caught if "anndata" in type(w.message).__module__]


def test_backed_view_is_refused_before_the_colors(open_backed, no_colors):
    adata = open_backed()
    view = adata[:40]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="compute_node_colors: backed AnnData views are not supported"):
            an.compute_node_colors(view, verbose=False)
    assert view.is_view
    assert "colors_actionet" not in adata.obsm
    assert not [w for w in caught if "anndata" in type(w.message).__module__]


@pytest.mark.parametrize("subset", [False, True], ids=["read_only", "view"])
def test_return_raw_still_works_on_them(open_backed, subset):
    adata = open_backed("r")
    target = adata[:40] if subset else adata
    expected = an.compute_node_colors(np.asarray(target.obsm["umap_3d_actionet"]), verbose=False)
    colors = an.compute_node_colors(target, return_raw=True, verbose=False)
    np.testing.assert_array_equal(colors, expected)
    assert "colors_actionet" not in adata.obsm


def test_read_only_file_with_auto_persist_off_keeps_the_colors_in_memory(open_backed):
    adata = open_backed("r")
    an.set_auto_persist(adata, False)
    assert an.compute_node_colors(adata, verbose=False) is adata
    assert adata.obsm["colors_actionet"].shape == (N_OBS, 3)


def test_writable_file_gets_the_colors(open_backed):
    adata = open_backed()
    an.compute_node_colors(adata, verbose=False)
    colors = np.asarray(adata.obsm["colors_actionet"])
    reopened = ad.read_h5ad(adata.filename)
    np.testing.assert_array_equal(reopened.obsm["colors_actionet"], colors)


def test_compute_node_colors_never_returns_none():
    hint = typing.get_type_hints(an.compute_node_colors)["return"]
    assert type(None) not in typing.get_args(hint)
    assert set(typing.get_args(hint)) == {ad.AnnData, np.ndarray}


# ---- layout_network: what its docstring says ---------------------------------------------------


@pytest.mark.parametrize("method", ["tumap", "largevis"])
@pytest.mark.parametrize("bad", [{"spread": 0.0}, {"min_dist": -1.0}, {"a": 1.0}, {"b": 1.0}],
                         ids=lambda bad: "-".join(f"{k}={v}" for k, v in bad.items()))
def test_umap_settings_are_checked_for_every_method(method, bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        an.layout_network(_adata(), initial_coords="init", method=method, verbose=False, **bad)


@pytest.mark.parametrize("method", ["tumap", "largevis"])
def test_umap_settings_in_range_do_not_change_the_other_methods(method):
    kwargs = {"initial_coords": "init", "method": method, "n_epochs": 5, "n_threads": 1, "verbose": False}
    reference, changed = _adata(), _adata()
    an.layout_network(reference, **kwargs)
    an.layout_network(changed, spread=2.0, min_dist=5.0, a=2.0, b=2.0, **kwargs)
    key = f"{method}_2d_actionet"
    np.testing.assert_array_equal(changed.obsm[key], reference.obsm[key])


def test_missing_layer_raises_only_when_the_svd_starts_the_layout():
    with pytest.raises(ValueError, match="Layer 'nope' not found"):
        an.layout_network(_adata(), layer="nope", verbose=False)
    an.layout_network(_adata(), initial_coords="init", layer="nope", n_epochs=5, verbose=False)


def test_non_finite_initial_coords_raise():
    coords = np.random.default_rng(1).standard_normal((N_OBS, 2))
    coords[3, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        an.layout_network(_adata(), initial_coords=coords, verbose=False)


def test_copy_of_a_backed_adata_is_refused(open_backed, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("the layout ran")

    monkeypatch.setattr(_core, "layout_umap", fail)
    with pytest.raises(ValueError, match=r"layout_network\(inplace=False\) does not support backed"):
        an.layout_network(open_backed(), initial_coords="init", inplace=False, verbose=False)

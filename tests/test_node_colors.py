"""compute_node_colors: the SVD is oriented (D17), so the colors depend only on the geometry of the nodes.

LAPACK returns each singular vector with an arbitrary sign, and the sign differs between platforms and between
inputs that have the same left singular vectors. A flipped vector changes every color (by up to 1). The core
orients the left singular vectors alone, so reflecting, rotating or reordering the coordinates keeps each node's
color up to rounding.
"""

import itertools

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

import actionet as an

# Rounding of the SVD moves the colors by about 1e-13; a sign flip moves them by up to 1.
ATOL = 1e-9


def _layout(seed, n=600):
    """Off-center 3D cloud with two groups and well-separated singular values."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 3)) * np.array([6.0, 3.0, 1.5])
    X[: n // 3] += np.array([4.0, 1.0, -0.5])
    return X + np.array([0.5, -0.3, 0.2])


def _colors(X):
    return an.compute_node_colors(np.ascontiguousarray(X), verbose=False)


def _orthogonal(rng):
    Q, R = np.linalg.qr(rng.standard_normal((3, 3)))
    return Q * np.sign(np.diag(R))


@pytest.mark.parametrize("seed", [0, 1])
def test_colors_are_rgb_and_follow_the_layout(seed):
    X = _layout(seed)
    colors = _colors(X)

    assert colors.shape == (X.shape[0], 3)
    assert colors.dtype == np.float64
    assert np.all(np.isfinite(colors))
    assert colors.min() >= 0.0 and colors.max() <= 1.0
    assert np.all(np.ptp(colors, axis=0) > 0.2)

    # Neighbors in the layout get similar colors: a node's nearest neighbor is much closer in color than a random node.
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    nearest = d2.argmin(axis=1)
    random = np.random.default_rng(seed + 100).permutation(X.shape[0])
    near = np.linalg.norm(colors - colors[nearest], axis=1).mean()
    far = np.linalg.norm(colors - colors[random], axis=1).mean()
    assert near < 0.25 * far


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("signs", list(itertools.product([1.0, -1.0], repeat=3)), ids=lambda s: "".join("+-"[v < 0] for v in s))
def test_sign_flips_of_the_coordinates_keep_the_colors(seed, signs):
    # (-, -, -) is the global negation.
    X = _layout(seed)
    np.testing.assert_allclose(_colors(X * np.asarray(signs)), _colors(X), rtol=0, atol=ATOL)


@pytest.mark.parametrize("seed", [0, 1])
def test_rotations_and_reflections_keep_the_colors(seed):
    # They leave the left singular vectors unchanged up to sign. Without the orientation, LAPACK flips some of them
    # for most of these inputs.
    X = _layout(seed)
    reference = _colors(X)
    rng = np.random.default_rng(seed + 10)
    transforms = [np.eye(3)[:, list(p)] for p in itertools.permutations(range(3))]
    transforms += [_orthogonal(rng) for _ in range(8)]
    for Q in transforms:
        np.testing.assert_allclose(_colors(X @ Q), reference, rtol=0, atol=ATOL)


@pytest.mark.parametrize("seed", [0, 1])
def test_reordered_nodes_keep_their_colors(seed):
    X = _layout(seed)
    reference = _colors(X)
    rng = np.random.default_rng(seed + 20)
    for _ in range(8):
        order = rng.permutation(X.shape[0])
        np.testing.assert_allclose(_colors(X[order]), reference[order], rtol=0, atol=ATOL)


def test_anndata_and_array_give_the_same_colors():
    X = _layout(0)
    adata = ad.AnnData(np.zeros((X.shape[0], 2), dtype=np.float32))
    adata.obsm["layout_3d"] = X
    an.compute_node_colors(adata, embedding_key="layout_3d", verbose=False)
    np.testing.assert_array_equal(adata.obsm["colors_actionet"], _colors(X))


def test_default_key_is_the_one_plot_umap_reads():
    # `None` keeps the key built from the layout.
    X = _layout(0)
    adata = ad.AnnData(np.zeros((X.shape[0], 2), dtype=np.float32))
    adata.obsm["umap_3d_actionet"] = X
    an.compute_node_colors(adata, verbose=False)
    assert set(adata.obsm) == {"umap_3d_actionet", "colors_actionet"}

    an.compute_node_colors(adata, key_added=None, verbose=False)
    assert set(adata.obsm) == {"umap_3d_actionet", "colors_actionet", "colors_umap_3d_actionet"}
    colors = adata.obsm["colors_actionet"]
    np.testing.assert_array_equal(adata.obsm["colors_umap_3d_actionet"], colors)

    adata.obsm["layout_3d"] = X
    an.compute_node_colors(adata, embedding_key="layout_3d", key_added=None, verbose=False)
    assert "colors_layout_3d" in adata.obsm


def test_fewer_than_three_columns_raise():
    with pytest.raises(ValueError, match="at least 3 dimensions"):
        _colors(_layout(0)[:, :2])


@pytest.mark.parametrize("make", ["csr_matrix", "csr_array", "csc_array"])
def test_sparse_coordinates(make):
    """Sparse arrays too, which are no `spmatrix`, and sparse values in `obsm`."""
    coordinates = np.random.default_rng(0).normal(size=(40, 3))
    sparse = getattr(sp, make)(coordinates)
    expected = an.compute_node_colors(coordinates, verbose=False)
    np.testing.assert_array_equal(an.compute_node_colors(sparse, verbose=False), expected)
    adata = ad.AnnData(np.ones((40, 2), dtype=np.float32))
    adata.obsm["X"] = sparse
    colors = an.compute_node_colors(adata, embedding_key="X", return_raw=True, verbose=False)
    np.testing.assert_array_equal(colors, expected)

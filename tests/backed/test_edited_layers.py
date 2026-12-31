"""Layers of a backed AnnData are read from memory, where AnnData keeps the current copy.

AnnData leaves only ``X`` of a backed object on disk. An edit to a layer changes the
object, not the file, so a function that streams the file would use old values.
"""

from __future__ import annotations

import anndata as ad
import h5py
import numpy as np
import pytest
import scipy.sparse as sp

import actionet as an
from actionet.io.matrix_source import MatrixSource, read_columns

N_OBS, N_VARS = 240, 90


def _counts(seed: int, density: float = 0.3) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    matrix = sp.random(
        N_OBS, N_VARS, density=density, format="csr", random_state=seed,
        data_rvs=lambda size: rng.integers(1, 30, size).astype(np.float64),
    )
    matrix.sort_indices()
    return matrix


ORIGINAL = _counts(0)
EDITS = {
    "values": ORIGINAL.multiply(np.linspace(0.2, 3.0, N_VARS)).tocsr(),
    "pattern": _counts(1, density=0.4),
    # The same number of values in every row, in other columns.
    "columns": sp.csr_matrix(ORIGINAL.toarray()[:, ::-1]),
    "csc": _counts(2).tocsc(),
    "dense": _counts(3).toarray(),
}


@pytest.fixture
def make(tmp_path):
    """``make(edit)``: (backed object with an edited layer "L", in-memory object of the same data)."""
    opened = []
    rng = np.random.default_rng(5)
    H = rng.dirichlet(np.ones(4), N_OBS)

    def build(edit=None, *, mode="r+", layer="L"):
        base = ad.AnnData(ORIGINAL.copy())
        base.var_names = [f"g{i}" for i in range(N_VARS)]
        base.obs["batch"] = np.where(np.arange(N_OBS) % 3 == 0, "a", "b")
        base.obs["batch"] = base.obs["batch"].astype("category")
        base.obsm["H"] = H
        base.obsp["net"] = sp.csr_matrix(np.eye(N_OBS) + np.eye(N_OBS, k=1) + np.eye(N_OBS, k=-1))
        base.layers["L"] = ORIGINAL.copy()
        path = tmp_path / f"m{len(opened)}.h5ad"
        base.write_h5ad(path)
        backed = ad.read_h5ad(path, backed=mode)
        opened.append(backed)
        matrix = ORIGINAL if edit is None else EDITS[edit]
        backed.layers[layer] = matrix.copy()
        memory = base.copy()
        memory.layers[layer] = matrix.copy()
        return backed, memory

    yield build
    for adata in opened:
        adata.file.close()


def _dense(matrix):
    return matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)


def _stored(adata, layer):
    adata.file.close()
    with h5py.File(adata.filename, "r") as f:
        return _dense(ad.io.read_elem(f["layers"][layer]))


@pytest.mark.parametrize("algorithm", ["halko", "lanczos"])
@pytest.mark.parametrize("edit", EDITS)
def test_run_svd_uses_the_edited_layer(make, edit, algorithm):
    backed, memory = make(edit, mode="r")
    kwargs = dict(n_components=6, layer="L", algorithm=algorithm, verbose=False)
    got, want = an.run_svd(backed, **kwargs), an.run_svd(memory, **kwargs)
    for key in ("u", "d", "v"):
        np.testing.assert_array_equal(got[key], want[key])


def test_edit_in_place_is_seen(make):
    backed, _ = make()
    before = an.run_svd(backed, n_components=4, layer="L", algorithm="lanczos", verbose=False)["d"]
    backed.layers["L"].data *= 10  # leaves no trace on the object
    after = an.run_svd(backed, n_components=4, layer="L", algorithm="lanczos", verbose=False)["d"]
    np.testing.assert_allclose(after, 10 * before, rtol=1e-8)


def test_layer_that_was_never_written(make):
    backed, memory = make("pattern", mode="r", layer="new")
    kwargs = dict(n_components=4, layer="new", algorithm="lanczos", verbose=False)
    np.testing.assert_array_equal(an.run_svd(backed, **kwargs)["d"], an.run_svd(memory, **kwargs)["d"])


@pytest.mark.parametrize("edit", ["values", "pattern", "dense"])
def test_stored_reduction_describes_the_stored_layer(make, edit):
    """The reduction and the layer that the same call writes to the file belong together."""
    backed, memory = make(edit)
    kwargs = dict(n_components=5, layer="L", key_added="k", svd_algorithm="halko", verbose=False)
    an.reduce_kernel(backed, **kwargs)
    an.reduce_kernel(memory, **kwargs)
    np.testing.assert_array_equal(backed.obsm["k"], memory.obsm["k"])
    assert backed.uns["k_reduction_params"]["operator_mode"] is False
    np.testing.assert_array_equal(_stored(backed, "L"), _dense(EDITS[edit]))


def test_correction_uses_the_edited_layer(make):
    backed, memory = make("values")
    for adata in (backed, memory):
        an.reduce_kernel(adata, n_components=5, layer="L", key_added="k", svd_algorithm="halko", verbose=False)
        an.correct_batch_effect(adata, batch_key="batch", reduction_key="k", layer="L", svd_algorithm="halko")
    np.testing.assert_array_equal(backed.obsm["k_corrected"], memory.obsm["k_corrected"])


@pytest.mark.parametrize("edit", ["values", "pattern", "dense"])
def test_specificity_uses_the_edited_layer(make, edit):
    backed, memory = make(edit, mode="r")
    for function, args in (
        (an.compute_archetype_feature_specificity, ("H",)),
        (an.compute_feature_specificity, ("batch",)),
    ):
        got = function(backed, *args, layer="L", return_raw=True)
        want = function(memory, *args, layer="L", return_raw=True)
        assert got.keys() == want.keys()
        for key in want:
            np.testing.assert_array_equal(got[key], want[key])


@pytest.mark.parametrize("method", ["vision", "actionet"])
def test_annotation_uses_the_edited_layer(make, method):
    backed, memory = make("pattern", mode="r")
    markers = {"x": ["g1", "g2", "g3"], "y": ["g10", "g11", "g12"]}
    kwargs = dict(method=method, layer="L", network_key="net")
    got, want = an.annotate_cells(backed, markers, **kwargs), an.annotate_cells(memory, markers, **kwargs)
    np.testing.assert_allclose(got["enrichment"], want["enrichment"], rtol=1e-12)


@pytest.mark.native_gap(
    "backed normalization of a layer (AnnData loads layers into memory, so /layers/<key> is not file-backed; "
    "P9.3 lazy non-X open)"
)
@pytest.mark.parametrize("edit", EDITS)
@pytest.mark.parametrize("added", [None, "N"])
def test_normalize_uses_the_edited_layer(make, edit, added):
    """The stored indices follow the edit too, also where the row counts are those of the file."""
    backed, memory = make(edit)
    kwargs = dict(layer="L", layer_added=added, target_sum=1e4)
    an.normalize_anndata(backed, dtype_out="float64", **kwargs)
    an.normalize_anndata(memory, **kwargs)
    name = added or "L"
    want = _dense(memory.layers[name])
    np.testing.assert_allclose(_dense(backed.layers[name]), want, rtol=1e-12)
    np.testing.assert_allclose(_stored(backed, name), want, rtol=1e-12)


@pytest.mark.native_gap(
    "backed normalization of a layer (AnnData loads layers into memory, so /layers/<key> is not file-backed; "
    "P9.3 lazy non-X open)"
)
def test_normalize_writes_a_restructured_layer_with_auto_persist_off(make):
    backed, memory = make("columns")
    an.set_auto_persist(backed, False)
    an.normalize_anndata(backed, layer="L", layer_added="N", target_sum=1e4, dtype_out="float64")
    an.normalize_anndata(memory, layer="L", layer_added="N", target_sum=1e4)
    np.testing.assert_allclose(_stored(backed, "N"), _dense(memory.layers["N"]), rtol=1e-12)


def test_auto_keeps_the_default_of_backed_objects(make):
    """An unedited layer gives what a solve over the file gives: ``"auto"`` stays Halko."""
    backed, _ = make(mode="r")
    result = an.run_svd(backed, n_components=5, layer="L", verbose=False, return_operator_compatible=False)
    assert result["svd_algorithm_name"] == "halko"
    from_file = an.run_svd(backed, n_components=5, verbose=False)  # X holds the same matrix
    np.testing.assert_allclose(result["d"], from_file["d"], rtol=1e-12)


def test_what_is_read_from_the_file(make):
    backed, memory = make(mode="r")
    assert MatrixSource(backed).reads_file
    assert MatrixSource(backed[:10]).reads_file  # operators reject views
    assert not MatrixSource(backed, layer="L").reads_file
    assert not MatrixSource(memory).reads_file


@pytest.mark.parametrize("node, streamed", [("layers/L", True), ("X", False)])
def test_layer_that_is_a_handle_into_a_file(make, node, streamed):
    """Streamed if an operator over the backing file reads the same matrix, loaded otherwise."""
    backed, memory = make(mode="r")
    kwargs = dict(n_components=4, layer="L", algorithm="lanczos", verbose=False)
    backed.layers["L"] = ad.io.sparse_dataset(backed.file[node])
    assert MatrixSource(backed, layer="L").reads_file is streamed
    np.testing.assert_array_equal(an.run_svd(backed, **kwargs)["d"], an.run_svd(memory, **kwargs)["d"])


def test_lazy_transform_needs_the_file(make):
    backed, _ = make(mode="r")
    transform = an.create_lazy_transform(backed, target_sum=1e4)
    with pytest.raises(ValueError, match="in memory"):
        read_columns(MatrixSource(backed, layer="L"), [0], context="test", lazy_transform=transform)


def test_views_are_still_rejected(make):
    backed, _ = make(mode="r")
    with pytest.raises(ValueError, match="views are not supported"):
        an.run_svd(backed[:50], n_components=3, layer="L", verbose=False)

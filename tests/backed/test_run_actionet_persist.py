"""run_actionet on writable backed AnnData writes the file once, after the last step."""

import anndata as ad
import h5py
import numpy as np
import pytest

import actionet as an
import actionet.pipeline as pipeline
from actionet.io import checkpoint, persist, rewrite
from actionet.io.persist import get_auto_persist, set_auto_persist

from .conftest import make_test_adata, open_backed

RUN_KWARGS = {"k_min": 2, "k_max": 6, "layout_epochs": 20, "n_threads": 1, "seed": 1}
OBSM_KEYS = (
    "H_stacked",
    "H_merged",
    "archetype_footprint",
    "umap_2d_actionet",
    "umap_3d_actionet",
    "colors_actionet",
)
OBS_KEYS = ("assigned_archetype", "node_centrality")


@pytest.fixture()
def reduced():
    adata = make_test_adata(n_cells=120, n_genes=48, seed=5)
    an.normalize_anndata(adata)
    an.reduce_kernel(adata, n_components=8, seed=1, verbose=False)
    return adata


@pytest.fixture()
def rewrites(monkeypatch):
    calls = []
    original = rewrite.run_rewrite

    def counting(adata, *args, **kwargs):
        calls.append(adata.filename)
        return original(adata, *args, **kwargs)

    for module in (persist, checkpoint):
        monkeypatch.setattr(module, "run_rewrite", counting)
    return calls


def _reopen(path):
    return ad.read_h5ad(path, backed="r")


def test_backed_run_rewrites_file_once(tmp_path, reduced, rewrites):
    backed = open_backed(tmp_path, reduced)
    path = backed.filename
    try:
        an.run_actionet(backed, **RUN_KWARGS)
        assert get_auto_persist(backed)
        assert "_actionet_auto_persist" not in backed.uns
    finally:
        backed.file.close()
    assert len(rewrites) == 1

    in_memory = reduced.copy()
    an.run_actionet(in_memory, **RUN_KWARGS)

    reopened = _reopen(path)
    try:
        for key in OBSM_KEYS:
            np.testing.assert_array_equal(np.asarray(reopened.obsm[key]), in_memory.obsm[key])
        for key in OBS_KEYS:
            np.testing.assert_array_equal(reopened.obs[key].to_numpy(), in_memory.obs[key].to_numpy())
        np.testing.assert_array_equal(
            reopened.obsp["actionet"].toarray(), in_memory.obsp["actionet"].toarray()
        )
        assert "_actionet_auto_persist" not in reopened.uns
    finally:
        reopened.file.close()


def test_backed_run_leaves_pending_updates_when_auto_persist_off(tmp_path, reduced, rewrites):
    backed = open_backed(tmp_path, reduced)
    path = backed.filename
    set_auto_persist(backed, False)
    try:
        an.run_actionet(backed, **RUN_KWARGS)
        assert rewrites == []
        assert get_auto_persist(backed) is False
        assert all(key in backed.obsm for key in OBSM_KEYS)

        an.checkpoint_backed(backed)
        assert len(rewrites) == 1
    finally:
        backed.file.close()

    reopened = _reopen(path)
    try:
        assert all(key in reopened.obsm for key in OBSM_KEYS)
        assert all(key in reopened.obs for key in OBS_KEYS)
        assert "actionet" in reopened.obsp
    finally:
        reopened.file.close()


def test_backed_run_failure_restores_flag_without_writing(tmp_path, reduced, rewrites, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("simulated diffusion failure")

    monkeypatch.setattr(pipeline, "compute_network_diffusion", fail)
    backed = open_backed(tmp_path, reduced)
    path = backed.filename
    try:
        with pytest.raises(RuntimeError, match="simulated diffusion failure"):
            an.run_actionet(backed, **RUN_KWARGS)
        assert get_auto_persist(backed)
        assert "_actionet_auto_persist" not in backed.uns
        assert rewrites == []
        assert "H_stacked" in backed.obsm and "actionet" in backed.obsp

        reopened = _reopen(path)
        try:
            assert "H_stacked" not in reopened.obsm
        finally:
            reopened.file.close()

        an.checkpoint_backed(backed)
    finally:
        backed.file.close()

    reopened = _reopen(path)
    try:
        assert "H_stacked" in reopened.obsm and "actionet" in reopened.obsp
    finally:
        reopened.file.close()


def test_backed_run_rejects_inplace_false(tmp_path, reduced, rewrites):
    backed = open_backed(tmp_path, reduced)
    try:
        with pytest.raises(ValueError, match="to_memory"):
            an.run_actionet(backed, inplace=False, **RUN_KWARGS)
        assert "H_stacked" not in backed.obsm
    finally:
        backed.file.close()
    assert rewrites == []


def test_results_of_an_earlier_run_leave_the_file(tmp_path, reduced):
    """Keys that the new results do not have are deleted in the same rewrite (P5.8, P7.4)."""
    reduced.obs["batch"] = np.where(np.arange(reduced.n_obs) % 2 == 0, "a", "b")
    reduced.obs["cluster"] = np.where(np.arange(reduced.n_obs) % 4 < 2, "x", "y")
    backed = open_backed(tmp_path, reduced)
    path = backed.filename
    try:
        an.run_action(backed, k_min=2, k_max=4, return_c_matrices=True, n_threads=1)
        an.correct_batch_effect(backed, batch_key="batch", groups="cluster")
        with h5py.File(path, "r") as f:
            assert "C_stacked" in f["obsm"] and "action_corrected_groups" in f["obs"]
        an.run_action(backed, k_min=2, k_max=4, return_c_matrices=False, n_threads=1)
        an.correct_batch_effect(backed, batch_key="batch")
    finally:
        backed.file.close()
    with h5py.File(path, "r") as f:
        assert not {"C_stacked", "C_merged"} & set(f["obsm"])
        assert "action_corrected_groups" not in f["obs"]
        assert "H_stacked" in f["obsm"] and "action_corrected" in f["obsm"]

"""``decomp_action`` per-k results follow the k range the core actually ran."""

import numpy as np
import pytest

from actionet import _core
from actionet.action import decompose_action

N_CELLS = 7


@pytest.fixture(scope="module")
def S_r():
    rng = np.random.default_rng(0)
    S = rng.random((N_CELLS, 10)) + 0.05
    return np.ascontiguousarray(S / S.sum(axis=1, keepdims=True))


def _block_offsets(k_min, k_max):
    offsets, off = {}, 0
    for k in range(k_min, k_max + 1):
        offsets[k] = off
        off += k
    return offsets, off


def _assert_per_k_matches_stacked(res, k_min, k_max):
    ks = list(range(k_min, k_max + 1))
    offsets, total = _block_offsets(k_min, k_max)
    assert (res["k_min"], res["k_max"]) == (k_min, k_max)
    assert len(res["C"]) == len(res["H"]) == len(ks)
    assert res["C_stacked"].shape == (N_CELLS, total)
    assert res["H_stacked"].shape == (total, N_CELLS)
    for C, H, k in zip(res["C"], res["H"], ks):
        assert C.shape == (N_CELLS, k)
        assert H.shape == (k, N_CELLS)
        off = offsets[k]
        np.testing.assert_array_equal(C, res["C_stacked"][:, off:off + k])
        np.testing.assert_array_equal(H, res["H_stacked"][off:off + k, :])


@pytest.mark.parametrize(
    "k_min,k_max",
    [(1, N_CELLS + 5), (0, N_CELLS), (2, -1), (3, N_CELLS + 1)],
    ids=["below_2_and_above_n", "zero_to_n", "auto_k_max", "above_n"],
)
def test_binding_clamps_range(S_r, k_min, k_max):
    res = _core.decomp_action(S_r, k_min, k_max, 50, 1e-16, 1)
    _assert_per_k_matches_stacked(res, max(k_min, 2), N_CELLS)


def test_binding_valid_range_unchanged(S_r):
    res = _core.decomp_action(S_r, 3, 5, 50, 1e-16, 1)
    _assert_per_k_matches_stacked(res, 3, 5)
    # Same blocks as the closed-form offsets used before the core reported them.
    for k, C in zip(range(3, 6), res["C"]):
        off = (k - 3) * (3 + k - 1) // 2
        np.testing.assert_array_equal(C, res["C_stacked"][:, off:off + k])


def test_clamped_levels_equal_unclamped_run(S_r):
    clamped = _core.decomp_action(S_r, 1, N_CELLS + 5, 50, 1e-16, 1)
    exact = _core.decomp_action(S_r, 2, N_CELLS, 50, 1e-16, 1)
    for key in ("C_stacked", "H_stacked"):
        np.testing.assert_array_equal(clamped[key], exact[key])


def test_wrapper_clamps_k_max_to_n_cells(S_r):
    res = decompose_action(S_r, k_min=2, k_max=N_CELLS + 5, n_threads=1)
    _assert_per_k_matches_stacked(res, 2, N_CELLS)


@pytest.mark.parametrize("k_min,k_max", [(1, 5), (0, 5), (4, 3), (1, -1)])
def test_wrapper_rejects_invalid_range(S_r, k_min, k_max):
    with pytest.raises(ValueError, match="2 <= k_min <= k_max"):
        decompose_action(S_r, k_min=k_min, k_max=k_max)


def test_wrapper_k_max_minus_one_means_all_cells(S_r):
    res = decompose_action(S_r, k_min=2, k_max=-1, max_iter=50, n_threads=1)
    _assert_per_k_matches_stacked(res, 2, N_CELLS)

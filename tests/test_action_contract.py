"""Contracts of the ACTION entry points: failures, validation, k range, inputs and records.

An exception that escapes an OpenMP region ends the process, so those cases run
in a subprocess.
"""

import _thread
import os
import subprocess
import sys
import textwrap
import threading
import time
import warnings

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

import actionet as an
from actionet import _core

RTOL, ATOL = 1e-8, 1e-10  # ACTION contract for C and H


def _reduction(n_cells=300, d=8, seed=0):
    """Cells x d mixture of a few archetypes with noise, L1-normalized rows."""
    rng = np.random.default_rng(seed)
    corners = rng.normal(size=(d + 2, d))
    S = rng.dirichlet(np.full(d + 2, 0.2), size=n_cells) @ corners + 0.02 * rng.normal(size=(n_cells, d))
    return S / np.abs(S).sum(axis=1, keepdims=True)


def _run_isolated(code, threads):
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=300, env=env
    )


# ---------------------------------------------------------------------------
# Failures inside the parallel loops, and latency (P5.2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize(
    "call",
    [
        "_core.run_simplex_regression(1e3 * A, 1e2 * B, False)",
        "_core.run_simplex_regression(1e3 * A, 1e2 * B, True)",
        "_core.decomp_action(1e4 * A.T, 2, 3, 20, 1e-16, 0)",
    ],
    ids=["regression", "regression_gram", "k_loop"],
)
def test_solver_failure_reaches_python(call, threads):
    # Entries this large make the solver ask for more active columns than its
    # buffers hold. That used to write past them.
    proc = _run_isolated(
        f"""
        import numpy as np
        from actionet import _core
        rng = np.random.default_rng(0)
        A, B = rng.standard_normal((3, 60)), rng.standard_normal((3, 50))
        try:
            {call}
        except ValueError as exc:
            print("caught:", exc)
        """,
        threads,
    )
    assert proc.returncode == 0, proc.stderr
    assert "caught: activeSet" in proc.stdout and "active set is full (4 of 4 columns)" in proc.stdout


@pytest.mark.usefixtures("sigint_handler")
@pytest.mark.parametrize("threads", [1, 3, 12])
def test_interrupt_while_threads_share_a_level(threads):
    # One level and 6000 cells, so all threads but one can only help (P5.B3).
    S = _reduction(6000, d=30, seed=3)
    timer = threading.Timer(0.3, _thread.interrupt_main)
    start = time.perf_counter()
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            _core.decomp_action(S, 30, 30, 100000, 0.0, threads)
    finally:
        timer.cancel()
    assert time.perf_counter() - start < 1.3
    assert _core.decomp_action(S, 2, 3, 2, 1e-16, threads)["k_max"] == 3


def test_regression_rejects_mismatched_rows():
    with pytest.raises(ValueError, match="A has 3 rows and B has 4"):
        _core.run_simplex_regression(np.ones((3, 2)), np.ones((4, 2)))


def test_small_run_does_not_wait_for_the_progress_monitor():
    S = _reduction(60)
    start = time.perf_counter()
    _core.run_action(S, 2, 4, 10, 1e-16, -3.0, 1, 2, False)
    assert time.perf_counter() - start < 0.4  # its update interval is 0.5 s


# ---------------------------------------------------------------------------
# Validation and degenerate input (P5.3)
# ---------------------------------------------------------------------------


def _adata(S):
    a = ad.AnnData(sp.csr_matrix((S.shape[0], 1)))
    a.obsm["action"] = np.array(S)
    return a


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"k_min": 1}, "2 <= k_min <= k_max"),
        ({"k_min": 5, "k_max": 4}, "2 <= k_min <= k_max"),
        ({"k_max": 0}, "2 <= k_min <= k_max"),
        ({"max_iter": 0}, "max_iter must be at least 1, got 0"),
        ({"max_iter": -1}, "max_iter must be at least 1, got -1"),
        ({"tolerance": float("nan")}, "tolerance must not be NaN"),
        ({"min_observations": -1}, "min_observations"),
        ({"specificity_threshold": float("nan")}, "specificity_threshold"),
        ({"specificity_threshold": float("-inf")}, "specificity_threshold"),
        ({"reduction_key": "missing"}, "'missing' not found"),
    ],
)
def test_run_action_rejects_bad_arguments(kwargs, match):
    a = _adata(_reduction(40))
    with pytest.raises(ValueError, match=match):
        an.run_action(a, n_threads=1, **{"k_max": 4, **kwargs})
    assert list(a.obsm) == ["action"]


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_run_action_rejects_non_finite_reductions(value):
    S = _reduction(40)
    S[3, 2] = value
    with pytest.raises(ValueError, match="'action' has NaN or infinite values"):
        an.run_action(_adata(S), k_max=4, n_threads=1)


@pytest.mark.parametrize("value", [np.nan, -np.inf])
def test_low_level_functions_reject_non_finite_input(value):
    S = _reduction(40)
    trace = an.action.decompose_action(S, k_max=4, max_iter=5, n_threads=1)
    C, H = trace["C_stacked"], trace["H_stacked"]

    def bad(x):
        out = np.array(x)
        out[1, 2] = value
        return out

    calls = {
        "S_r": [
            lambda: an.action.decompose_action(bad(S), k_max=4, n_threads=1),
            lambda: an.action.merge_archetypes(bad(S), C, H, 1),
        ],
        "data": [
            lambda: an.action.run_archetypal_analysis(bad(S.T), S.T[:, :3]),
            lambda: an.action.run_spa(bad(S.T), 3),
        ],
        "W0": [lambda: an.action.run_archetypal_analysis(S.T, bad(S.T[:, :3]))],
        "C_stacked": [
            lambda: an.action.collect_archetypes(bad(C), H),
            lambda: an.action.merge_archetypes(S, bad(C), H, 1),
        ],
        "H_stacked": [
            lambda: an.action.collect_archetypes(C, bad(H)),
            lambda: an.action.merge_archetypes(S, C, bad(H), 1),
        ],
    }
    for name, functions in calls.items():
        for call in functions:
            with pytest.raises(ValueError, match=f"{name} has NaN or infinite values"):
                call()


@pytest.mark.parametrize("settings, match", [((0, 1e-6), "at least 1"), ((5, float("nan")), "NaN")])
def test_archetypal_analysis_rejects_bad_settings(settings, match):
    # The core checks too, for callers of _core and R. In decomp_action that is inside the k-loop.
    S = _reduction(40)
    for module, aa, decompose in (
        (an.action, "run_archetypal_analysis", "decompose_action"),
        (_core, "run_aa", "decomp_action"),
    ):
        with pytest.raises(ValueError, match=match):
            getattr(module, aa)(S.T, S.T[:, :3], *settings)
        with pytest.raises(ValueError, match=match):
            getattr(module, decompose)(S, 2, 4, *settings, 2)


def test_tolerances_of_zero_and_below_run_every_iteration():
    S = _reduction(60)
    reference = an.action.decompose_action(S, k_max=4, max_iter=30, tolerance=1e-100, n_threads=1)
    for tolerance in (0.0, -1.0, 1e-16):
        out = an.action.decompose_action(S, k_max=4, max_iter=30, tolerance=tolerance, n_threads=1)
        np.testing.assert_array_equal(out["C_stacked"], reference["C_stacked"])


def test_collect_does_not_depend_on_the_thread_count():
    S = _reduction(400, seed=1)
    trace = an.action.decompose_action(S, k_max=8, max_iter=30, n_threads=1)
    one, eight, auto = (
        an.action.collect_archetypes(trace["C_stacked"], trace["H_stacked"], min_observations=2, **kwargs)
        for kwargs in ({"n_threads": 1}, {"n_threads": 8}, {})
    )
    assert 0 < len(one["selected_archs"]) < trace["C_stacked"].shape[1]
    for other in (eight, auto):
        for key in one:
            np.testing.assert_array_equal(one[key], other[key], err_msg=key)


def test_all_pruned_raises():
    with pytest.raises(ValueError, match="all archetypes were pruned; lower specificity_threshold"):
        an.run_action(_adata(_reduction(40)), k_max=4, min_observations=41, n_threads=1)


def test_merge_without_archetypes_raises():
    S = _reduction(40)
    with pytest.raises(ValueError, match="no archetypes to merge"):
        _core.merge_archetypes(S, np.zeros((40, 0)), np.zeros((0, 40)), 1)


def test_merge_does_not_depend_on_the_thread_count():
    S = _reduction(400, seed=1)
    trace = _core.decomp_action(S, 2, 8, 30, 1e-16, 1)
    kept = _core.collect_archetypes(trace["C_stacked"], trace["H_stacked"], -3.0, 2)
    one, eight = (_core.merge_archetypes(S, kept["C_stacked"], kept["H_stacked"], t) for t in (1, 8))
    np.testing.assert_array_equal(one["assigned_archetypes"], eight["assigned_archetypes"])
    np.testing.assert_array_equal(one["selected_archetypes"], eight["selected_archetypes"])
    for key in ("C_merged", "H_merged"):
        np.testing.assert_allclose(one[key], eight[key], rtol=RTOL, atol=ATOL)


# ---------------------------------------------------------------------------
# SPA once at k_max, and the clamp to the reduction dimension (P5.1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("threads", [1, 4, 8])
def test_selected_cols_are_prefixes_of_spa_at_k_max(threads):
    S = _reduction(1500, d=25, seed=2)
    trace = _core.decomp_action(S, 2, 25, 1, 1e-16, threads)
    at_k_max = _core.run_spa(S.T, 25)["selected_cols"]
    assert len(np.unique(at_k_max)) == 25
    for k, selected in zip(range(2, 26), trace["selected_cols"]):
        np.testing.assert_array_equal(selected, at_k_max[:k])
        np.testing.assert_array_equal(selected, _core.run_spa(S.T, k)["selected_cols"])


def _outputs(a):
    return {**{k: np.asarray(v) for k, v in a.obsm.items()}, "assigned": a.obs["assigned_archetype"].to_numpy()}


def test_k_max_is_clamped_to_the_reduction_dimension():
    S = _reduction(300, d=8)
    exact, clamped, automatic = _adata(S), _adata(S), _adata(S)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        an.run_action(exact, k_max=8, n_threads=2)
        an.run_action(automatic, k_max=-1, n_threads=2)
    with pytest.warns(UserWarning, match=r"k_max=28 was lowered to 8.*n_components=8"):
        an.run_action(clamped, k_max=28, n_threads=2)
    for other in (clamped, automatic):
        for key, value in _outputs(exact).items():
            np.testing.assert_array_equal(value, _outputs(other)[key], err_msg=key)


def test_empty_k_range_after_the_clamp_raises():
    with pytest.raises(ValueError, match="no k to run: k_min is 9 and k_max is at most 8"):
        an.run_action(_adata(_reduction(50, d=8)), k_min=9, k_max=12, n_threads=1)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("rank", [3, 7])
def test_k_max_is_lowered_to_the_rank_of_the_reduction(rank, dtype):
    # Generic low-rank input: past the rank, SPA's residual is rounding noise, not exactly 0.
    rng = np.random.default_rng(rank)
    S = (_reduction(300, d=rank) @ rng.normal(size=(rank, 12))).astype(dtype)
    limited, automatic = _adata(S), _adata(S)
    with pytest.warns(UserWarning, match=rf"k_max=10 was lowered to {rank}.*n_components=12 and rank {rank}"):
        an.run_action(limited, k_max=10, n_threads=2)
    an.run_action(automatic, k_max=-1, n_threads=2)
    assert limited.uns["action_params"]["k_max_effective"] == rank
    for key, value in _outputs(limited).items():
        np.testing.assert_array_equal(value, _outputs(automatic)[key], err_msg=key)
    with pytest.raises(ValueError, match=f"the reduction has rank {rank}"):
        an.run_action(_adata(S), k_min=rank + 1, k_max=10, n_threads=1)


def test_decompose_action_warns_when_k_max_is_lowered():
    with pytest.warns(UserWarning, match="k_max=9 was lowered to 8"):
        assert an.action.decompose_action(_reduction(50, d=8), k_max=9, max_iter=5, n_threads=1)["k_max"] == 8


# ---------------------------------------------------------------------------
# Input layouts and copies (P5.4)
# ---------------------------------------------------------------------------


def _strided(S):
    wide = np.full((2 * S.shape[0], 3 * S.shape[1]), np.nan)
    wide[::2, ::3] = S
    return wide[::2, ::3]


def _unaligned(S):
    buffer = np.zeros(S.nbytes + 1, dtype=np.uint8)
    out = buffer[1:].view(np.float64).reshape(S.shape)
    out[...] = S
    return out


# Layout -> (conversion of a C-order float64 array, copies into cells-major float64)
LAYOUTS = {
    "c": (np.ascontiguousarray, 0),
    "f": (np.asfortranarray, 1),
    "strided": (_strided, 1),
    "negative": (lambda S: S[::-1].copy()[::-1], 1),
    "unaligned": (_unaligned, 1),
    "big_endian": (lambda S: S.astype(">f8"), 1),
    "float32": (lambda S: S.astype(np.float32), 1),
}


def _copies(fn, *args):
    _core._debug.marshal_stats(reset=True)
    out = fn(*args)
    return out, _core._debug.marshal_stats(reset=True)["passes"]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_action_input_layouts(layout):
    # float32-representable values, so every layout holds the same numbers.
    S = np.ascontiguousarray(_reduction(90, seed=5).astype(np.float32).astype(np.float64))
    convert, expected_copies = LAYOUTS[layout]
    X = convert(S)
    before = X.tobytes()

    reference = _core.run_action(S, 2, 6, 10, 1e-16, -3.0, 1, 2)
    out, copies = _copies(_core.run_action, X, 2, 6, 10, 1e-16, -3.0, 1, 2)
    assert copies == expected_copies
    trace, copies = _copies(_core.decomp_action, X, 2, 6, 10, 1e-16, 2)
    assert copies == expected_copies
    assert X.tobytes() == before

    assert out.keys() == reference.keys()
    for key in reference:
        np.testing.assert_array_equal(out[key], reference[key], err_msg=key)
    np.testing.assert_array_equal(trace["C_stacked"], _core.decomp_action(S, 2, 6, 10, 1e-16, 2)["C_stacked"])


def test_action_outputs_do_not_copy_or_alias_the_input():
    S = np.ascontiguousarray(_reduction(90))
    out, copies = _copies(_core.run_action, S, 2, 6, 10, 1e-16, -3.0, 1, 2)
    assert copies == 0
    for key in ("H_stacked", "H_merged"):
        assert out[key].flags.c_contiguous and out[key].shape[0] == 90
    for key in ("C_stacked", "C_merged"):
        assert out[key].flags.f_contiguous and out[key].shape[0] == 90
    assert not any(np.shares_memory(S, v) for v in out.values() if isinstance(v, np.ndarray))


@pytest.mark.parametrize("layout", LAYOUTS)
def test_prenormalize_reads_any_layout_in_one_pass(layout):
    raw = 20.0 * _reduction(90, seed=5) * np.random.default_rng(1).uniform(0.1, 3.0, size=(90, 1))
    raw[7] = 0.0  # a cell with norm 0 stays 0
    raw = np.ascontiguousarray(raw.astype(np.float32).astype(np.float64))
    convert, _ = LAYOUTS[layout]
    X = convert(raw)
    before = X.tobytes()

    # The fixed arithmetic: a sum in component order, then a division.
    norms = np.array([sum(abs(v) for v in row.tolist()) for row in raw])
    normalized = raw / np.where(norms == 0, 1, norms)[:, None]
    args = (2, 6, 10, 1e-16, -3.0, 1)
    reference = _core.run_action(normalized, *args, 1, True, False)
    for threads in (1, 4, 8):
        out, copies = _copies(_core.run_action, X, *args, threads, True, True)
        # Views cannot describe these two, so numpy converts them first.
        assert copies == (2 if layout in ("unaligned", "big_endian") else 1)
        for key in reference:
            np.testing.assert_array_equal(out[key], reference[key], err_msg=f"{key}, {threads} threads")
    assert X.tobytes() == before


def test_run_action_prenormalize_argument():
    S = 5.0 * _reduction(120, seed=6) * np.random.default_rng(2).uniform(0.5, 2.0, size=(120, 1))
    on, scaled, off = _adata(S), _adata(an.tools.l1_norm_scale(S, axis=1)), _adata(S)
    an.run_action(on, k_max=5, n_threads=1)
    an.run_action(scaled, k_max=5, n_threads=1, prenormalize=False)
    an.run_action(off, k_max=5, n_threads=1, prenormalize=False)
    np.testing.assert_array_equal(on.obsm["action"], S)
    np.testing.assert_array_equal(on.obs["assigned_archetype"], scaled.obs["assigned_archetype"])
    np.testing.assert_allclose(on.obsm["H_merged"], scaled.obsm["H_merged"], rtol=RTOL, atol=ATOL)
    assert off.obsm["H_stacked"].shape != on.obsm["H_stacked"].shape or not np.allclose(
        off.obsm["H_stacked"], on.obsm["H_stacked"]
    )


@pytest.mark.parametrize("order", ["F", "C"])
def test_post_processing_copies(order):
    S = np.ascontiguousarray(_reduction(90))
    trace = _core.decomp_action(S, 2, 6, 10, 1e-16, 1)
    C, H = (np.array(trace[k], order=order) for k in ("C_stacked", "H_stacked"))
    kept, copies = _copies(_core.collect_archetypes, C, H, -3.0, 1)
    assert copies == (0 if order == "F" else 2)
    C, H = (np.array(kept[k], order=order) for k in ("C_stacked", "H_stacked"))
    before = H.copy()
    _, copies = _copies(_core.merge_archetypes, S, C, H, 1)
    assert copies == (1 if order == "F" else 2)  # H is always copied: the core normalizes it in place
    np.testing.assert_array_equal(H, before)


# ---------------------------------------------------------------------------
# Parameter record and stale keys (P5.8)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backed", [False, True], ids=["memory", "backed"])
def test_parameter_record(backed, tmp_path):
    a = _adata(_reduction(80, d=6))
    a.obsm["other"] = a.obsm.pop("action")
    a.uns["action_reduction_params"] = {"sigma": np.arange(6.0)}
    if backed:
        a.write_h5ad(tmp_path / "a.h5ad")
        a = ad.read_h5ad(tmp_path / "a.h5ad", backed="r+")
    with pytest.warns(UserWarning, match="lowered to 6"):
        an.run_action(a, k_min=3, k_max=9, reduction_key="other", max_iter=7, tolerance=1e-9,
                      specificity_threshold=-2.5, min_observations=1, prenormalize=False, n_threads=1)
    if backed:
        a.file.close()
        a = ad.read_h5ad(tmp_path / "a.h5ad")
    params = dict(a.uns["action_params"])
    assert params == {
        "k_min": 3, "k_max": 9, "k_max_effective": 6, "max_iter": 7, "tolerance": 1e-9,
        "specificity_threshold": -2.5, "min_observations": 1, "prenormalize": False, "reduction_key": "other",
        "n_stacked": a.obsm["H_stacked"].shape[1], "n_merged": a.obsm["H_merged"].shape[1],
    }
    np.testing.assert_array_equal(a.uns["action_reduction_params"]["sigma"], np.arange(6.0))


def test_second_run_without_c_leaves_no_stale_c():
    a = _adata(_reduction(80, d=6))
    an.run_action(a, k_max=6, n_threads=1)
    assert {"C_stacked", "C_merged"} <= set(a.obsm)
    an.run_action(a, k_max=4, n_threads=1, return_c_matrices=False)
    assert not {"C_stacked", "C_merged"} & set(a.obsm)
    assert a.uns["action_params"]["k_max"] == 4


def test_failed_run_changes_nothing():
    a = _adata(_reduction(80, d=6))
    an.run_action(a, k_max=6, n_threads=1)
    before = {**_outputs(a), "params": dict(a.uns["action_params"])}
    with pytest.raises(ValueError, match="all archetypes were pruned"):
        an.run_action(a, k_max=4, n_threads=1, min_observations=81, return_c_matrices=False)
    after = {**_outputs(a), "params": dict(a.uns["action_params"])}
    assert before.pop("params") == after.pop("params") and before.keys() == after.keys()
    for key in before:
        np.testing.assert_array_equal(before[key], after[key])


def test_lower_level_action_wrappers_validate_inputs():
    from actionet.action import (
        collect_archetypes,
        decompose_action,
        merge_archetypes,
        run_archetypal_analysis,
        run_spa,
    )

    S = _reduction(50, d=5)
    trace = decompose_action(S, k_min=2, k_max=4, max_iter=10, n_threads=1)
    C_s, H_s = trace["C_stacked"], trace["H_stacked"]

    # Object-dtype array holding NaN must not bypass _check_finite.
    obj_nan = S.astype(object)
    obj_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        decompose_action(obj_nan, k_min=2, k_max=3)
    with pytest.raises(ValueError, match="NaN or infinite"):
        run_archetypal_analysis(obj_nan.T, S[:2].T)
    with pytest.raises(ValueError, match="NaN or infinite"):
        run_spa(obj_nan, 2)

    # collect_archetypes parameter validation.
    with pytest.raises(ValueError, match="NaN"):
        collect_archetypes(C_s, H_s, specificity_threshold=float("nan"))
    with pytest.raises(ValueError, match="non-negative"):
        collect_archetypes(C_s, H_s, min_observations=-1)

    # merge_archetypes rejects obsm-oriented (n_cells, T) H_stacked instead of crashing.
    with pytest.raises(ValueError, match="expected cells x archetypes"):
        merge_archetypes(S, C_s, H_s.T, n_threads=1)

    # run_spa rejects non-positive k and empty matrices.
    with pytest.raises(ValueError, match="at least 1"):
        run_spa(S, 0)
    with pytest.raises(ValueError, match="non-empty"):
        run_spa(np.zeros((0, 5)), 2)


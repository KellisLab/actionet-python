"""Per-step golden tests for the core-cleanup program (plans/core_cleanup P0.1).

Each step is recomputed and compared with its committed golden under
``tests/core_cleanup/goldens/<dataset>/``. Inputs of a step are rebuilt from the
upstream goldens ("golden-fed"), so a difference is attributed to the step that
produced it. Set ``ACTIONET_GOLDEN_FEED=0`` to recompute the whole chain instead.

Expected tiers:
- ``exact`` mode (environment fingerprint equals the manifest): every item T0;
- ``portable`` mode (other platform/BLAS/threads): per-step policy from
  ``tolerances.yaml``; ``soft:`` items xfail (non-strict) instead of failing;
- ``ACTIONET_GOLDEN_TIER=T0..T3`` forces one tier for all items.

``ACTIONET_HARNESS_THREADS`` overrides the thread count (default: the manifest's).
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import harness

pytestmark = pytest.mark.filterwarnings("ignore")

CASES = [(ds, step) for ds in harness.SYNTHETIC_DATASETS for step in harness.get_dataset(ds).golden_steps]


def harness_core():
    from actionet import _core

    return _core


def _feed_enabled() -> bool:
    return os.environ.get("ACTIONET_GOLDEN_FEED", "1").strip().lower() not in ("0", "false", "no")


@pytest.fixture(scope="session")
def runner_for(tmp_path_factory):
    runners = {}

    def get(dataset: str, threads: int, feed):
        key = (dataset, threads, str(feed))
        if key not in runners:
            workdir = tmp_path_factory.mktemp(f"golden_{dataset}")
            runners[key] = harness.Runner(dataset, threads=threads, workdir=workdir, feed=feed)
        return runners[key]

    yield get
    for r in runners.values():
        r.close()


@pytest.mark.parametrize("dataset,step", CASES, ids=[f"{d}-{s}" for d, s in CASES])
def test_step_matches_golden(dataset, step, runner_for):
    gdir = harness.GOLDEN_ROOT / dataset
    if step == "layout" and not hasattr(harness_core(), "layout_network"):
        pytest.skip("the `layout` goldens are uwot's, which is not in this build (LIBACTIONET_WITH_UWOT=OFF)")
    if not (gdir / f"{step}.npz").exists():
        pytest.skip(f"no golden {gdir.name}/{step}.npz; capture with tests/core_cleanup/capture_goldens.py")
    manifest = harness.load_manifest(gdir)
    recorded_threads = (manifest.get("steps", {}).get(step, {}) or {}).get("threads", manifest.get("threads", 1))
    threads = harness.harness_threads(default=recorded_threads)
    runner = runner_for(dataset, threads, gdir if _feed_enabled() else None)

    new = runner.run(step)
    golden = harness.load_step(gdir, step)
    tolerances = harness.load_tolerances(gdir)
    plan = harness.resolve_expectation(step, manifest, threads, tolerances)
    result = harness.compare(step, new, golden, tier=plan.policy, tolerances=tolerances, mode=plan.mode)
    report = f"{plan.mode}: {plan.reason}\n{result.format(only_interesting=True)}"
    print(report)

    if result.hard_failures:
        pytest.fail(f"{dataset}/{step} does not match its golden\n{report}", pytrace=False)
    if result.soft_failures:
        pytest.xfail(f"{dataset}/{step}: {len(result.soft_failures)} item(s) outside the soft "
                     f"cross-platform tier (report only)\n{report}")


def test_layout_actionet_is_equal_at_1_and_4_threads(runner_for):
    """The new engine's batch layouts are bitwise equal for every thread count (golden-fed inputs)."""
    gdir = harness.GOLDEN_ROOT / "synthetic_small"
    if not (gdir / "diffusion.npz").exists():
        pytest.skip("no diffusion golden to feed the layouts from")
    one = runner_for("synthetic_small", 1, gdir).run("layout_actionet")
    four = runner_for("synthetic_small", 4, gdir).run("layout_actionet")
    for name in ("umap_2d", "umap_3d"):
        a, b = np.asarray(one.items[name].value), np.asarray(four.items[name].value)
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), name

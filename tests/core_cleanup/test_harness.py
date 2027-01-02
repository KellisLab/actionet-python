"""Self-checks of the golden harness: storage round trip, tier classification, policy."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import harness
from harness import Item, StepResult


def _result(items, step="centrality"):
    return StepResult(step, items, params={"p": 1})


def test_storage_round_trip_is_lossless_and_deterministic(tmp_path):
    rng = np.random.default_rng(0)
    G = sp.random(300, 300, density=0.03, random_state=np.random.RandomState(1), format="csr")
    G = (G + G.T).tocsr()
    dense_sparse = np.where(rng.random((200, 40)) < 0.1, rng.normal(size=(200, 40)), 0.0)
    items = {
        "graph_sym": Item("graph_csr", G),
        "graph_asym": Item("graph_csr", sp.random(50, 60, density=0.1, random_state=np.random.RandomState(2), format="csr")),
        "dense_sparse": Item("float", dense_sparse),
        "dense_f": Item("embedding", np.asfortranarray(rng.normal(size=(100, 5)))),
        "labels": Item("labels", np.arange(10, dtype=np.int32)),
        "names": Item("index", np.array(["a", "bb", "ccc"])),
        "sha": Item("checksum", "abc"),
        "flag": Item("flag", True),
    }
    for sub in ("a", "b"):
        harness.save_step(tmp_path / sub, "toy", _result(items))
    harness.assert_dirs_equal(tmp_path / "a", tmp_path / "b")
    loaded = harness.load_step(tmp_path / "a", "centrality").items
    assert set(loaded) == set(items)
    for name, item in items.items():
        got = loaded[name]
        assert got.kind == item.kind
        if sp.issparse(item.value):
            assert harness._sparse_equal_exact(got.value.tocsr(), item.value.tocsr())
        else:
            a, b = np.asarray(got.value), np.asarray(item.value)
            assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    assert harness.compare("centrality", loaded, items, "T0").tier == "T0"


def test_tier_classification_ladder():
    rng = np.random.default_rng(0)
    g = rng.normal(size=(500, 6))
    gold = {"x": Item("float", g)}
    cases = {
        "T0": g.copy(),
        "T1": g * (1 + 1e-12),
        "T2": g + 1e-8 * np.abs(g).max(axis=0),
        "T3": g + 1e-3,
    }
    for expected, val in cases.items():
        assert harness.classify("centrality", {"x": Item("float", val)}, gold) == expected, expected


def test_embedding_sign_and_subspace_rotation():
    rng = np.random.default_rng(1)
    U = np.linalg.qr(rng.normal(size=(200, 5)))[0]
    flipped = U * np.array([1, -1, 1, -1, 1])
    assert harness.classify("x", {"e": Item("embedding", flipped)}, {"e": Item("embedding", U)}) == "T2"
    R = np.linalg.qr(rng.normal(size=(5, 5)))[0]
    assert harness.classify("x", {"u": Item("subspace", U @ R)}, {"u": Item("subspace", U)}) == "T2"
    other = np.linalg.qr(rng.normal(size=(200, 5)))[0]
    assert harness.classify("x", {"u": Item("subspace", other)}, {"u": Item("subspace", U)}) == "T3"


def test_graph_tiers():
    G = sp.random(400, 400, density=0.02, random_state=np.random.RandomState(3), format="csr")
    gold = {"g": Item("graph_csr", G)}
    assert harness.classify("x", {"g": Item("graph_csr", G.copy())}, gold) == "T0"
    H = G.copy()
    H.data = H.data * (1 + 1e-12)
    assert harness.classify("x", {"g": Item("graph_csr", H)}, gold) == "T1"
    D = G.tolil()
    r, c = G.nonzero()
    D[r[0], c[0]] = 0
    D = D.tocsr()
    D.eliminate_zeros()
    res = harness.compare("x", {"g": Item("graph_csr", D)}, gold, "T3")
    assert res.tier == "T2" and res.items[0].details["weight_corr"] == pytest.approx(1.0)
    N = G.copy()
    N.data = N.data + np.random.default_rng(0).normal(scale=1e-2, size=N.nnz)
    assert harness.classify("x", {"g": Item("graph_csr", N)}, gold) == "T3"


def test_exact_kinds_and_digest():
    gold = {"l": Item("labels", np.array([1, 2, 3])), "d": Item("digest", "aaa")}
    assert harness.classify("x", {"l": Item("labels", np.array([1, 2, 3], dtype=np.int32)),
                                  "d": Item("digest", "aaa")}, gold) == "T1"
    res = harness.compare("x", {"l": Item("labels", np.array([1, 2, 4])), "d": Item("digest", "bbb")}, gold,
                          {"l": "T0", "d": "T3"})
    by = {r.name: r for r in res.items}
    assert not by["l"].ok and by["l"].strict_tier == "T3"
    assert by["d"].ok and by["d"].strict_tier == "T1"


def test_layout_items_gate_on_shape_and_finiteness_only_without_gate_layout_values():
    rng = np.random.default_rng(2)
    g = rng.normal(size=(100, 2))
    gold = {"lay": Item("layout", g)}
    step = "ungated"
    assert harness.compare(step, {"lay": Item("layout", rng.normal(size=(100, 2)))}, gold, "T0").ok
    bad = g.copy()
    bad[0, 0] = np.nan
    assert not harness.compare(step, {"lay": Item("layout", bad)}, gold, "T0").ok
    assert not harness.compare(step, {"lay": Item("layout", g[:, :1])}, gold, "T2").ok


def test_policy_resolution(monkeypatch):
    tol = harness.load_tolerances()
    manifest = {"fingerprint": {"system": "elsewhere"}, "fingerprint_id": "nope", "steps": {}}
    monkeypatch.delenv("ACTIONET_GOLDEN_TIER", raising=False)
    plan = harness.resolve_expectation("batch_correction", manifest, 1, tol)
    assert plan.mode == "portable"
    assert str(harness.expectation_for("vanilla/correction_rank", plan.policy)) == "T0"
    assert str(harness.expectation_for("vanilla/S_r", plan.policy)) == "T2"
    assert str(harness.expectation_for("vanilla/A", plan.policy)) == "T2"
    assert str(harness.expectation_for("input/counts_sha256", plan.policy)) == "T0"
    imputation = harness.resolve_expectation("imputation", manifest, 1, tol)
    assert str(harness.expectation_for("pca/imputed", imputation.policy)) == "soft:T2"
    current = harness.environment_fingerprint(1)
    same = {"fingerprint": current, "fingerprint_id": harness.fingerprint_id(current), "steps": {}}
    assert harness.resolve_expectation("batch_correction", same, 1, tol).mode == "exact"
    assert harness.resolve_expectation("batch_correction", same, 2, tol).mode == "portable"
    monkeypatch.setenv("ACTIONET_GOLDEN_TIER", "t2")
    assert harness.resolve_expectation("batch_correction", same, 1, tol).mode == "forced:T2"


def test_frame_hash_ignores_string_dtype_flavor():
    import pandas as pd

    base = pd.DataFrame({"s": ["a", "bb", None], "n": [1.0, 2.0, 3.0],
                         "c": pd.Categorical(["x", "y", "x"]), "b": [True, False, True]},
                        index=pd.Index(["c0", "c1", "c2"], dtype=object))
    other = base.copy()
    other["s"] = other["s"].astype("string")
    other.index = other.index.astype("string")
    assert harness.sha256_frame(base) == harness.sha256_frame(other)
    changed = base.copy()
    changed.loc["c1", "n"] = 2.5
    assert harness.sha256_frame(base) != harness.sha256_frame(changed)


def test_parse_expectation():
    assert harness.parse_expectation("report") == harness.Expectation("T2", soft=True)
    assert harness.parse_expectation("soft:T3") == harness.Expectation("T3", soft=False)
    with pytest.raises(ValueError):
        harness.parse_expectation("T9")


def test_structural_failures_are_never_soft():
    gold_arr = np.ones((10, 3))
    gold = {"x": Item("float", gold_arr), "g": Item("graph_csr", sp.eye(6, format="csr"))}

    # Shape mismatch, NaN, missing key, and empty 0-edge graph must be hard failures even under report/soft:T2.
    bad_shape = harness.compare("colors", {"x": Item("float", np.ones((9, 3))), "g": gold["g"]}, gold, "report")
    assert len(bad_shape.hard_failures) == 1 and not bad_shape.soft_failures

    nan_arr = gold_arr.copy()
    nan_arr[0, 0] = np.nan
    bad_nan = harness.compare("colors", {"x": Item("float", nan_arr), "g": gold["g"]}, gold, "report")
    assert len(bad_nan.hard_failures) == 1 and not bad_nan.soft_failures

    missing = harness.compare("colors", {"g": gold["g"]}, gold, "report")
    assert len(missing.hard_failures) == 1 and not missing.soft_failures

    empty_g = harness.compare("build_network", {"x": gold["x"], "g": Item("graph_csr", sp.csr_matrix((6, 6)))}, gold,
                              "report")
    assert len(empty_g.hard_failures) == 1 and not empty_g.soft_failures

    # Ordinary finite value drift outside T2 stays a soft failure under report.
    drifted = harness.compare("colors", {"x": Item("float", gold_arr * 2.0), "g": gold["g"]}, gold, "report")
    assert not drifted.hard_failures and len(drifted.soft_failures) == 1



def test_layout_epochs_are_run_actionets_default():
    import inspect

    from actionet import pipeline

    assert harness.LAYOUT_EPOCHS == inspect.signature(pipeline.run_actionet).parameters["layout_epochs"].default


def test_gate_layout_values_gates_layout_items():
    gold = {"l": Item("layout", np.arange(6, dtype=np.float32).reshape(3, 2))}
    moved = {"l": Item("layout", gold["l"].value + 1.0)}
    tol = harness.load_tolerances(None)
    assert not harness.compare("ungated", moved, gold, "T0", tol).hard_failures
    assert harness.compare("layout", moved, gold, "T0", tol).hard_failures
    assert not harness.compare("layout", gold, gold, "T0", tol).hard_failures


def _fingerprint(system="Linux", machine="x86_64", avx2=False):
    return {"system": system, "machine": machine, "core_build_info": {"simd": {"macros": {"__AVX2__": avx2}}}}


def test_layout_values_are_gated_on_linux_x86_64_only(monkeypatch):
    """A baseline Linux build that moves the layout fails; other platforms and AVX2 builds report it."""
    monkeypatch.delenv("ACTIONET_GOLDEN_TIER", raising=False)
    gdir = harness.GOLDEN_ROOT / "synthetic_small"
    golden, manifest, tol = harness.load_step(gdir, "layout"), harness.load_manifest(gdir), harness.load_tolerances(gdir)
    moved = {name: Item(item.kind, item.value * np.linspace(1, 1.01, item.value.shape[0])[:, None])
             if item.kind == "layout" else item for name, item in golden.items.items()}
    for fp, gated in [(_fingerprint(), True), (_fingerprint(avx2=True), False),
                      (_fingerprint("Darwin", "arm64"), False)]:
        monkeypatch.setattr(harness, "environment_fingerprint", lambda threads, fp=fp: fp)
        plan = harness.resolve_expectation("layout", manifest, 1, tol)
        assert plan.mode == "portable"
        assert harness.compare("layout", golden, golden, plan.policy, tol).ok
        result = harness.compare("layout", moved, golden, plan.policy, tol)
        assert bool(result.hard_failures) is gated, fp
        assert bool(result.soft_failures) is not gated, fp


def test_fingerprint_ignores_the_commit_but_not_the_compiler(monkeypatch):
    monkeypatch.delenv("ACTIONET_GOLDEN_TIER", raising=False)
    info = harness._core_build_info()
    reference = harness.fingerprint_id(harness.environment_fingerprint(1))

    def with_info(**changes):
        monkeypatch.setattr(harness, "_core_build_info", lambda: {**info, **changes})
        return harness.fingerprint_id(harness.environment_fingerprint(1))

    assert with_info(git={"actionet_python": {"sha": "0", "dirty": True}}, version="9") == reference
    assert with_info(openmp={**info["openmp"], "max_threads": 999}) == reference
    assert with_info(compiler={**info["compiler"], "version": "0"}) != reference


def test_the_layout_golden_matches_in_its_own_environment(monkeypatch):
    monkeypatch.delenv("ACTIONET_GOLDEN_TIER", raising=False)
    manifest = harness.load_manifest(harness.GOLDEN_ROOT / "synthetic_small")
    assert harness.fingerprint_id(manifest["fingerprint"]) == manifest["fingerprint_id"]
    monkeypatch.setattr(harness, "environment_fingerprint", lambda threads: manifest["fingerprint"])
    assert harness.resolve_expectation("layout", manifest, 1).mode == "exact"

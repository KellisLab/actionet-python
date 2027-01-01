"""layout_network with both layout engines (spec plans/core_cleanup/PL_umap_layout_spec.md, §16.2).

Tests P1-P16. The uwot engine's cases need the uwot build (`requires_uwot`); the new engine
(`engine="actionet"`) is in every build.
"""

import math
import operator
import os
import subprocess
import sys
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.spatial import cKDTree

import actionet as an
import actionet.pipeline as pipeline
from actionet import _core
from actionet.visualization.layout import resolve_layout_engine

from test_const_inputs import _call_and_check
from test_parallel_safety import MAX_LATENCY, _interrupt_latency

UWOT = pytest.param("uwot", marks=pytest.mark.requires_uwot)
ENGINES = [UWOT, "actionet"]
METHODS = ["umap", "tumap", "largevis"]
N_OBS = 300

# The raw keys of uns[f"{key_added}_params"] that both engines write (§15.4).
SHARED_KEYS = {
    "engine", "network_key", "initial_coords", "method", "n_components", "spread", "min_dist", "n_epochs",
    "learning_rate", "repulsion_strength", "negative_sample_rate", "batch", "a", "b", "opt_method",
    "alpha", "beta1", "beta2", "eps", "seed",
}
# approx_pow has no effect with the new engine (spec §5.5), so only uwot's record has it.
UWOT_KEYS = {"approx_pow", "pcg_rand", "rng_type", "grain_size"}


def _graph(n=N_OBS, seed=0, density=0.03):
    G = sp.random(n, n, density=density, format="csr", random_state=seed, dtype=np.float64)
    G = (G + G.T).tocsr()
    G.setdiag(0)
    G.eliminate_zeros()
    return G.astype(np.float32)


def _adata(n=N_OBS, seed=0):
    rng = np.random.default_rng(seed)
    adata = ad.AnnData(rng.random((n, 20)).astype(np.float32))
    adata.obsp["actionet"] = _graph(n, seed)
    adata.obsm["init"] = rng.standard_normal((n, 3))
    return adata


def _default_key(method="umap", n_components=2):
    """The key of layout_network(key_added=None) on the network "actionet"."""
    return f"{method}_{n_components}d_actionet"


def _layout(adata, engine="actionet", **kwargs):
    kwargs.setdefault("initial_coords", "init")
    kwargs.setdefault("n_epochs", 30)
    kwargs.setdefault("verbose", False)
    kwargs.setdefault("n_threads", 1)
    an.layout_network(adata, engine=engine, **kwargs)
    key = kwargs.get("key_added") or _default_key(kwargs.get("method", "umap"), kwargs.get("n_components", 2))
    return adata.obsm[key]


@pytest.fixture
def adata():
    return _adata()


# ---- P1, P2: methods ---------------------------------------------------------------------------


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n_components", [2, 3])
def test_methods_give_finite_layouts(adata, engine, method, n_components):
    coords = _layout(adata, engine, method=method, n_components=n_components, key_added="X_test")
    assert coords.dtype == np.float64
    assert coords.shape == (N_OBS, n_components)
    assert np.isfinite(coords).all()
    assert adata.uns["X_test_params"]["engine"] == engine


@pytest.mark.parametrize("engine", ENGINES)
def test_invalid_method_raises(adata, engine):
    with pytest.raises(ValueError, match="method"):
        _layout(adata, engine, method="tsne")


@pytest.mark.parametrize("method", ["leopold", "leopold2"])
def test_leopold_raises_with_the_new_engine(adata, method):
    with pytest.raises(ValueError, match="engine='uwot'"):
        _layout(adata, "actionet", method=method, ai=np.ones(N_OBS), aj=np.ones(N_OBS))


# ---- P3: uwot-only arguments -------------------------------------------------------------------------


IGNORED = "The layout engine 'actionet' ignores"


def _ignored_warnings(record):
    return [w for w in record if str(w.message).startswith(IGNORED)]


UWOT_ONLY = {
    "pcg_rand": False,
    "rng_type": "pcg",
    "grain_size": 5,
    "ai": np.ones(N_OBS),
    "aj": np.ones(N_OBS),
}


@pytest.mark.parametrize("name", sorted(UWOT_ONLY))
def test_uwot_only_argument_warns_once_and_is_ignored(adata, name):
    reference = _layout(adata, key_added="X_ref").copy()
    with pytest.warns(UserWarning, match=IGNORED) as record:
        coords = _layout(adata, key_added="X_arg", **{name: UWOT_ONLY[name]})
    ours = _ignored_warnings(record)
    assert len(ours) == 1
    assert f"`{name}`" in str(ours[0].message)
    # The warning points at the caller of layout_network (here, _layout).
    assert Path(ours[0].filename).name == "test_layout_network.py"
    np.testing.assert_array_equal(coords, reference)


def test_uwot_only_arguments_give_one_warning(adata):
    with pytest.warns(UserWarning, match=IGNORED) as record:
        _layout(adata, **UWOT_ONLY)
    ours = _ignored_warnings(record)
    assert len(ours) == 1
    for name in UWOT_ONLY:
        assert f"`{name}`" in str(ours[0].message)


def test_defaults_and_perturbseq_arguments_do_not_warn(adata):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _layout(adata)
        # secondary_analysis.py passes these (rng_type="" is mapped to None before the call).
        _layout(adata, grain_size=1, rng_type=None, batch=True, opt_method="adam", pcg_rand=True)


def test_rng_type_is_validated(adata):
    for bad in ["", "mersenne"]:
        with pytest.raises(ValueError, match="Invalid `rng_type`"):
            _layout(adata, rng_type=bad)
    with pytest.raises(TypeError, match="`rng_type` must be a string"):
        _layout(adata, rng_type=3)


# ---- P4, P5: determinism and input forms -------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
def test_batch_output_is_independent_of_threads(adata, method):
    one = _layout(adata, method=method, n_threads=1, key_added="X_1").copy()
    four = _layout(adata, method=method, n_threads=4, key_added="X_4")
    np.testing.assert_array_equal(one, four)


def _run(G, init, **kwargs):
    adata = ad.AnnData(np.zeros((G.shape[0], 1), dtype=np.float32))
    adata.obsp["actionet"] = G
    return _layout(adata, initial_coords=init, **kwargs)


def test_input_forms_give_the_same_layout():
    G32 = _graph()
    rng = np.random.default_rng(5)
    init32 = rng.standard_normal((N_OBS, 4)).astype(np.float32)

    G64 = G32.astype(np.float64)  # float64 values that are widened float32 values
    G64.indices = G64.indices.astype(np.int32)
    G64.indptr = G64.indptr.astype(np.int32)
    reference = _run(G64, np.asfortranarray(init32[:, :2], dtype=np.float64))

    G_i64 = G32.copy()
    G_i64.indices = G_i64.indices.astype(np.int64)
    G_i64.indptr = G_i64.indptr.astype(np.int64)
    wide = np.zeros((N_OBS, 6))
    wide[:, ::3] = init32[:, :2]
    forms = {
        "float32 weights, int64 indices": (G_i64, np.asfortranarray(init32[:, :2], dtype=np.float64)),
        "CSC": (G32.tocsc(), np.asfortranarray(init32[:, :2], dtype=np.float64)),
        "C-order init": (G32, np.ascontiguousarray(init32[:, :2], dtype=np.float64)),
        "float32 init": (G32, init32),
        "strided init": (G32, wide[:, ::3]),
        "reversed rows": (G32, np.ascontiguousarray(init32[::-1, :2], dtype=np.float64)[::-1]),
    }
    for label, (G, init) in forms.items():
        np.testing.assert_array_equal(_run(G, init), reference, err_msg=label)


# ---- P6, P7, P8: interrupts, const inputs, silence -----------------------------------------------------


@pytest.mark.usefixtures("sigint_handler")
def test_ctrl_c_interrupts_a_long_layout():
    n = 20000
    adata = ad.AnnData(np.zeros((n, 1), dtype=np.float32))
    adata.obsp["actionet"] = _graph(n, seed=1, density=0.0005)
    adata.obsm["init"] = np.random.default_rng(1).standard_normal((n, 2))
    latency = _interrupt_latency(
        an.layout_network, adata, initial_coords="init", n_epochs=65536, n_threads=2, verbose=False,
        engine="actionet",
    )
    assert latency < MAX_LATENCY


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("order", ["C", "F"])
def test_inputs_are_unchanged(fmt, order):
    G = _graph(60).asformat(fmt)
    init = np.array(np.random.default_rng(3).standard_normal((60, 3)), order=order)
    coords, resolved = _call_and_check(
        _core.layout_umap, G=G, initial_coords=init, method="umap", n_components=2, spread=1.0, min_dist=1.0,
        a=0.0, b=0.0, n_epochs=10, learning_rate=1.0, repulsion_strength=1.0, negative_sample_rate=3.0,
        batch=True, alpha=-1.0, beta1=0.5, beta2=0.9, eps=1e-7, seed=0, thread_no=2, verbose=False,
    )
    assert coords.shape == (60, 2)
    assert resolved["n_epochs"] == 10


def test_verbose_false_prints_nothing(adata, capfd):
    capfd.readouterr()
    an.layout_network(adata, engine="actionet", verbose=False)
    captured = capfd.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_verbose_true_prints_the_engine_to_stderr(adata, capfd):
    capfd.readouterr()
    _layout(adata, verbose=True)
    captured = capfd.readouterr()
    assert captured.out == ""
    lines = captured.err.splitlines()
    assert 1 < len(lines) <= 11 and lines[0].startswith("layoutUmap:")


# ---- P9: the parameter record --------------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("batch", [True, False])
def test_parameter_record_of_the_new_engine(adata, method, batch):
    _layout(adata, method=method, batch=batch, n_epochs=0, learning_rate=0.5)
    params = adata.uns[f"{_default_key(method)}_params"]
    resolved = {key for key in params if key.startswith("resolved_")}
    assert set(params) - resolved == SHARED_KEYS
    assert params["engine"] == "actionet" and params["initial_coords"] == "init"
    assert params["n_epochs"] == 0 and params["a"] == 0.0 and params["b"] == 0.0 and params["alpha"] == -1.0
    assert params["resolved_n_epochs"] == 500  # n <= 10,000
    assert params["resolved_alpha"] == 0.5
    # The optimizer that ran: Adam in batch mode, SGD in place; the raw opt_method is the default "adam".
    assert params["opt_method"] == "adam"
    assert params["resolved_opt_method"] == ("adam" if batch else "sgd")
    expected = {"resolved_n_epochs", "resolved_alpha", "resolved_opt_method"}
    if method != "largevis":
        expected |= {"resolved_a", "resolved_b"}
    assert resolved == expected
    if method == "umap":
        # The fit for spread = 1, min_dist = 1 (spec §11.5).
        assert math.isclose(params["resolved_a"], 0.1149662837, rel_tol=1e-3)
        assert math.isclose(params["resolved_b"], 1.929295643, rel_tol=1e-3)
    if method == "tumap":
        assert params["resolved_a"] == 1.0 and params["resolved_b"] == 1.0


def test_resolved_values_are_the_engines(adata):
    _layout(adata, a=0.5, b=1.5, n_epochs=12, alpha=0.25)
    params = adata.uns[f"{_default_key()}_params"]
    assert (params["resolved_a"], params["resolved_b"], params["resolved_n_epochs"], params["resolved_alpha"]) == (
        0.5, 1.5, 12, 0.25,
    )


@pytest.mark.requires_uwot
def test_parameter_records_share_the_raw_keys(adata):
    _layout(adata, "uwot", key_added="X_u")
    _layout(adata, "actionet", key_added="X_a")
    uwot = adata.uns["X_u_params"]
    new = adata.uns["X_a_params"]
    assert set(uwot) == SHARED_KEYS | UWOT_KEYS
    assert {key for key in new if not key.startswith("resolved_")} == SHARED_KEYS
    for key in SHARED_KEYS - {"engine"}:
        assert uwot[key] == new[key], key


# ---- P10, P11: the pipeline ------------------------------------------------------------------------------


@pytest.fixture
def pipeline_input():
    rng = np.random.default_rng(6)
    adata = ad.AnnData(np.zeros((150, 1), dtype=np.float32))
    adata.obsm["action"] = rng.normal(size=(150, 6)) + 3 * (np.arange(150) % 3 == 0)[:, None]
    adata.obsm["init2"] = rng.normal(size=(150, 2))
    return adata


def _recorded_3d_init(monkeypatch, adata, engine, seed):
    """The initial coordinates run_actionet passes to its 3D layout."""
    recorded = {}
    original = pipeline.layout_network

    def recording(adata_, **kwargs):
        if kwargs["n_components"] == 3:
            recorded["init"] = np.array(kwargs["initial_coords"])
            recorded["engine"] = kwargs["engine"]
        return original(adata_, **kwargs)

    monkeypatch.setattr(pipeline, "layout_network", recording)
    monkeypatch.setenv("ACTIONET_LAYOUT_ENGINE", engine)
    an.run_actionet(
        adata, k_max=4, layout_epochs=6, layout_init_key="init2", n_threads=1, seed=seed, verbose=False
    )
    return recorded


@pytest.mark.parametrize("seed", [7, np.int64(5), np.int64(-1)])
def test_z_jitter_of_the_new_engine(monkeypatch, pipeline_input, seed):
    recorded = _recorded_3d_init(monkeypatch, pipeline_input, "actionet", seed)
    assert recorded["engine"] == "actionet"
    z = np.random.default_rng(operator.index(seed) % 2**64).normal(0.0, 1e-4, pipeline_input.n_obs)
    np.testing.assert_array_equal(recorded["init"][:, 2], z)
    assert np.isfinite(pipeline_input.obsm["umap_3d_actionet"]).all()


@pytest.mark.requires_uwot
def test_no_z_jitter_with_uwot(monkeypatch, pipeline_input):
    recorded = _recorded_3d_init(monkeypatch, pipeline_input, "uwot", 7)
    assert recorded["engine"] == "uwot"
    np.testing.assert_array_equal(recorded["init"][:, 2], np.zeros(pipeline_input.n_obs))


def test_backed_run_actionet_with_the_new_engine():
    """tests/backed/test_run_actionet_persist.py with ACTIONET_LAYOUT_ENGINE=actionet."""
    root = Path(__file__).resolve().parent
    env = dict(os.environ, ACTIONET_LAYOUT_ENGINE="actionet")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(root / "backed" / "test_run_actionet_persist.py")],
        cwd=root.parent, env=env, capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]


# ---- P12: quality ------------------------------------------------------------------------------------------


def _ring_of_clusters():
    """U14's recipe in numpy: 10 Gaussian clusters on a ring in 10-D, a fuzzy 15-NN graph, a random init."""
    rng = np.random.default_rng(3)
    points, labels = [], []
    for c in range(10):
        centre = np.zeros(10)
        centre[0], centre[1] = 8 * np.cos(2 * np.pi * c / 10), 8 * np.sin(2 * np.pi * c / 10)
        points.append(centre + rng.standard_normal((100, 10)))
        labels += [c] * 100
    X = np.vstack(points)
    init = rng.standard_normal((X.shape[0], 2))
    n, k = X.shape[0], 15

    dist = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(dist, np.inf)
    order = np.lexsort((np.broadcast_to(np.arange(n), (n, n)), dist), axis=1)[:, :k]
    knn = np.take_along_axis(dist, order, axis=1)
    rho = knn[:, :1]
    target = np.log2(k)
    lo, hi = np.zeros(n), np.ones(n)
    while True:
        low = np.exp(-np.maximum(knn - rho, 0) / hi[:, None]).sum(1) < target
        if not low.any():
            break
        hi[low] *= 2
    for _ in range(200):
        sigma = 0.5 * (lo + hi)
        total = np.exp(-np.maximum(knn - rho, 0) / sigma[:, None]).sum(1)
        if np.all(np.abs(total - target) < 1e-5):
            break
        lo = np.where(total < target, sigma, lo)
        hi = np.where(total < target, hi, sigma)
    W = np.zeros((n, n))
    np.put_along_axis(W, order, np.exp(-np.maximum(knn - rho, 0) / sigma[:, None]), axis=1)
    S = W + W.T - W * W.T
    G = sp.csr_matrix(S.astype(np.float32))
    G.sort_indices()
    adata = ad.AnnData(np.zeros((n, 1), dtype=np.float32))
    adata.obsp["actionet"] = G
    adata.obs["label"] = np.array(labels)
    return adata, init


def _quality(adata, Y, k=15):
    """Label purity and neighbourhood preservation at k = 15."""
    _, nbrs = cKDTree(Y).query(Y, k + 1)
    nbrs = nbrs[:, 1:]
    labels = adata.obs["label"].to_numpy()
    purity = (labels[nbrs] == labels[:, None]).mean()
    G = adata.obsp["actionet"]
    overlap = []
    for i in range(G.shape[0]):
        cols, weights = G.indices[G.indptr[i]:G.indptr[i + 1]], G.data[G.indptr[i]:G.indptr[i + 1]]
        top = cols[np.lexsort((cols, -weights))][:k]
        overlap.append(len(set(top) & set(nbrs[i])) / len(top))
    return purity, float(np.mean(overlap))


@pytest.fixture(scope="module")
def ring():
    return _ring_of_clusters()


@pytest.mark.parametrize("config", [{}, {"batch": False}], ids=["adam", "in-place"])
def test_quality_floors(ring, config):
    adata, init = ring
    _, init_np = _quality(adata, init)
    Y = _layout(adata, initial_coords=init, n_epochs=0, **config)
    purity, np_ = _quality(adata, Y)
    assert purity >= 0.9
    assert np_ >= 0.2 and np_ >= 10 * init_np


@pytest.mark.requires_uwot
def test_quality_against_uwot(ring):
    adata, init = ring
    scores = {"uwot": [], "actionet": []}
    for engine in scores:
        for seed in range(3):
            Y = _layout(adata, engine, initial_coords=init, n_epochs=0, seed=seed, key_added=f"X_{engine}")
            scores[engine].append(_quality(adata, Y))
    uwot, new = np.array(scores["uwot"]), np.array(scores["actionet"])
    margin = np.maximum(0.01, 2 * uwot.std(axis=0, ddof=1))
    assert (new.mean(axis=0) >= uwot.mean(axis=0) - margin).all(), (new.mean(axis=0), uwot.mean(axis=0))


# ---- P13, P14: the removed attraction switch, and numpy seeds ------------------------------------------------


def test_attraction_scale_variable_has_no_effect(adata, monkeypatch):
    """The attraction weight of batch mode is always 2; the benchmark switch of PL.5 is gone."""
    monkeypatch.delenv("ACTIONET_LAYOUT_ATTRACTION_SCALE", raising=False)
    default = _layout(adata, key_added="X_default").copy()
    default_inplace = _layout(adata, batch=False, key_added="X_default_ip").copy()
    for value in ["1", "0", "abc"]:
        monkeypatch.setenv("ACTIONET_LAYOUT_ATTRACTION_SCALE", value)
        assert _layout(adata, key_added="X_env").tobytes() == default.tobytes()
        assert _layout(adata, batch=False, key_added="X_env_ip").tobytes() == default_inplace.tobytes()
        for key in ("X_default_params", "X_env_params", "X_env_ip_params"):
            assert not any("attraction" in name for name in adata.uns[key])


@pytest.mark.parametrize("seed", [np.int64(5), np.int64(-1), np.uint64(7), np.int32(3), True])
def test_numpy_integer_seeds(adata, seed):
    numpy_seed = _layout(adata, seed=seed, key_added="X_np").copy()
    python_seed = _layout(adata, seed=operator.index(seed) % 2**64, key_added="X_py")
    np.testing.assert_array_equal(numpy_seed, python_seed)


@pytest.mark.parametrize("seed", [1.9, np.float64(1.2), "1"])
def test_non_integer_seeds_raise(adata, seed):
    with pytest.raises(TypeError, match="`seed` must be an integer"):
        _layout(adata, seed=seed)


@pytest.mark.parametrize("seed", [2**64 + 5, -(2**63) - 1])
def test_seeds_outside_the_storable_range_raise_before_the_layout(adata, seed, monkeypatch):
    from actionet.visualization import _layout_actionet

    def not_called(*args, **kwargs):
        raise AssertionError("the layout ran")

    monkeypatch.setattr(_layout_actionet._core, "layout_umap", not_called)
    with pytest.raises(ValueError, match="`seed`"):
        _layout(adata, seed=seed, key_added="X_out_of_range")
    assert "X_out_of_range" not in adata.obsm


@pytest.mark.parametrize("seed", [-(2**63), 2**63, 2**64 - 1])
def test_seeds_at_the_ends_of_the_range_round_trip(adata, seed, tmp_path):
    coords = _layout(adata, seed=seed).copy()
    np.testing.assert_array_equal(coords, _layout(adata, seed=seed % 2**64, key_added="X_mod"))
    path = tmp_path / "seed.h5ad"
    adata.write_h5ad(path)
    assert int(ad.read_h5ad(path).uns[f"{_default_key()}_params"]["seed"]) == seed


def test_seeds_change_the_layout(adata):
    zero = _layout(adata, seed=0, key_added="X_0").copy()
    one = _layout(adata, seed=1, key_added="X_1")
    assert not np.array_equal(zero, one)


# ---- P15: the optimizer ------------------------------------------------------------------------------------


def _forbid_the_layout(monkeypatch):
    from actionet.visualization import _layout_actionet

    def not_called(*args, **kwargs):
        raise AssertionError("the layout ran")

    monkeypatch.setattr(_layout_actionet._core, "layout_umap", not_called)


def _stored(adata):
    return {name: set(getattr(adata, name)) for name in ("obsm", "uns", "obsp", "layers")}


@pytest.mark.parametrize("initial_coords", ["init", None], ids=["obsm", "svd"])
@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize("opt_method", ["sgd", " SGD "])
def test_batch_sgd_raises_before_the_layout_and_writes_nothing(adata, monkeypatch, opt_method, inplace,
                                                               initial_coords):
    _forbid_the_layout(monkeypatch)
    before = _stored(adata)
    with pytest.raises(ValueError, match=r"opt_method='adam'`, or `batch=False` for SGD in place") as err:
        an.layout_network(adata, engine="actionet", initial_coords=initial_coords, opt_method=opt_method,
                          batch=True, inplace=inplace, verbose=False)
    assert "batch=True" in str(err.value)
    assert _stored(adata) == before


def test_check_arguments_checks_the_optimizer():
    from actionet.visualization import _layout_actionet

    base = dict(method="umap", pcg_rand=True, rng_type=None, grain_size=1, ai=None, aj=None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _layout_actionet.check_arguments(**base)  # opt_method="adam", batch=True by default
        _layout_actionet.check_arguments(**base, opt_method=" Adam ", batch=True)
        for opt_method in ("adam", "sgd", " SGD "):
            _layout_actionet.check_arguments(**base, opt_method=opt_method, batch=False)
    with pytest.raises(ValueError, match=r"opt_method='adam'`, or `batch=False` for SGD in place"):
        _layout_actionet.check_arguments(**base, opt_method="sgd", batch=True)
    for batch in (True, False):
        with pytest.raises(ValueError, match="`opt_method` must be 'adam' or 'sgd'"):
            _layout_actionet.check_arguments(**base, opt_method="adamw", batch=batch)
        with pytest.raises(TypeError, match="`opt_method` must be a string"):
            _layout_actionet.check_arguments(**base, opt_method=None, batch=batch)


# layout_network does not pass opt_method and batch to check_arguments yet, so its SVD init runs before
# compute_layout raises. Remove the marker once it does: the test then passes (strict).
@pytest.mark.xfail(
    raises=AssertionError, strict=True,
    reason="layout.py does not pass opt_method and batch to _layout_actionet.check_arguments yet",
)
@pytest.mark.parametrize(
    "opt_method, batch, error", [("sgd", True, ValueError), ("adamw", False, ValueError), (None, True, TypeError)]
)
def test_optimizer_errors_come_before_the_svd_init(adata, monkeypatch, opt_method, batch, error):
    import actionet.visualization.layout as layout_module

    def no_svd(*args, **kwargs):
        raise AssertionError("the SVD init ran")

    monkeypatch.setattr(layout_module, "run_svd", no_svd)
    _forbid_the_layout(monkeypatch)
    before = _stored(adata)
    with pytest.raises(error, match="opt_method"):
        an.layout_network(adata, engine="actionet", initial_coords=None, opt_method=opt_method, batch=batch,
                          verbose=False)
    assert _stored(adata) == before


@pytest.mark.parametrize("batch", [True, False])
def test_other_opt_methods_raise_before_the_layout(adata, monkeypatch, batch):
    _forbid_the_layout(monkeypatch)
    before = _stored(adata)
    for bad in ["adamw", "", "momentum"]:
        with pytest.raises(ValueError, match="`opt_method` must be 'adam' or 'sgd'"):
            _layout(adata, batch=batch, opt_method=bad)
    with pytest.raises(TypeError, match="`opt_method` must be a string"):
        _layout(adata, batch=batch, opt_method=None)
    assert _stored(adata) == before


@pytest.mark.parametrize("opt_method", ["adam", "sgd", " Adam "])
def test_in_place_runs_sgd_with_either_opt_method(adata, opt_method):
    reference = _layout(adata, batch=False, key_added="X_ref").copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        coords = _layout(adata, batch=False, opt_method=opt_method, key_added="X_ip")
    assert coords.tobytes() == reference.tobytes()
    params = adata.uns["X_ip_params"]
    assert params["opt_method"] == opt_method  # the raw value, as given
    assert params["resolved_opt_method"] == "sgd"


def test_batch_mode_records_adam(adata):
    _layout(adata, opt_method=" ADAM ")
    params = adata.uns[f"{_default_key()}_params"]
    assert params["batch"] is True and params["resolved_opt_method"] == "adam"


# ---- P16: approx_pow ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("batch", [True, False])
@pytest.mark.parametrize("method", METHODS)
def test_approx_pow_has_no_effect(adata, method, batch):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        exact = _layout(adata, method=method, batch=batch, approx_pow=False, key_added="X_exact").copy()
        default = _layout(adata, method=method, batch=batch, approx_pow=True, key_added="X_default")
    assert exact.tobytes() == default.tobytes()
    for key in ("X_exact_params", "X_default_params"):
        assert not any(name.startswith("resolved_") and "pow" in name for name in adata.uns[key])


@pytest.mark.parametrize("approx_pow", [True, False])
def test_compute_layout_reports_no_approx_pow(approx_pow):
    from actionet.visualization import _layout_actionet

    G = _graph(60)
    init = np.random.default_rng(4).standard_normal((60, 2))
    _, resolved = _layout_actionet.compute_layout(
        G, init, method="umap", n_components=2, spread=1.0, min_dist=1.0, n_epochs=10, learning_rate=1.0,
        repulsion_strength=1.0, negative_sample_rate=3.0, approx_pow=approx_pow, batch=True, a=0.0, b=0.0,
        opt_method="adam", alpha=-1.0, beta1=0.5, beta2=0.9, eps=1e-7, seed=0, n_threads=1, verbose=False,
    )
    assert set(resolved) == {
        "resolved_n_epochs", "resolved_alpha", "resolved_opt_method", "resolved_a", "resolved_b",
    }


def test_default_engine_of_this_build(monkeypatch):
    monkeypatch.delenv("ACTIONET_LAYOUT_ENGINE", raising=False)
    engines = _core.build_info()["layout_engines"]
    assert "actionet" in engines
    assert resolve_layout_engine() == ("uwot" if "uwot" in engines else "actionet")

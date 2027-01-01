"""Bad input raises ValueError before anything is computed, and messages can be silenced."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import actionet as an
from actionet import _core


def _adata(n=60, m=20, seed=0):
    rng = np.random.default_rng(seed)
    adata = ad.AnnData(
        sp.csr_matrix(rng.poisson(1.0, (n, m)).astype(np.float32)),
        obs=pd.DataFrame({"group": [f"g{i % 3}" for i in range(n)]}, index=[f"c{i}" for i in range(n)]),
        var=pd.DataFrame(index=[f"G{i}" for i in range(m)]),
    )
    adata.obsm["H_merged"] = rng.random((n, 4))
    adata.obsm["action"] = rng.random((n, 5))
    G = sp.random(n, n, density=0.2, random_state=seed, format="csr")
    adata.obsp["actionet"] = (G + G.T).tocsr()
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


# Bad input -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "options",
    [{"algorithm": "nope"}, {"distance_metric": "nope"}, {"M": 1}, {"density": 0.0}, {"algorithm": "knn", "k": -1}],
)
def test_build_network_options_raise_value_error(options):
    with pytest.raises(ValueError):
        an.build_network(_adata(), obsm_key="H_merged", verbose=False, **options)


def test_reduce_kernel_of_zeros_says_so():
    adata = _adata()
    adata.X = sp.csr_matrix(adata.shape, dtype=np.float32)
    with pytest.raises(ValueError, match="mean of every gene is zero"):
        an.reduce_kernel(adata, n_components=3, verbose=False)


def test_reduce_kernel_from_svd_checks_the_svd():
    adata = _adata()
    svd = an.run_svd(adata, n_components=4, verbose=False)
    with pytest.raises(ValueError, match="cells"):
        an.reduce_kernel_from_svd(adata[:50].copy(), svd, verbose=False)
    with pytest.raises(ValueError, match="'v'"):
        an.reduce_kernel_from_svd(adata, {"u": svd["u"], "d": svd["d"]}, verbose=False)


@pytest.mark.parametrize(
    "call",
    [
        lambda a: an.reduce_kernel(a, n_components=3, layer="nope", verbose=False),
        lambda a: an.compute_feature_specificity(a, "group", layer="nope"),
        lambda a: an.matrix_sums(a, axis=1, layer="nope"),
        lambda a: an.aggregate_anndata(a, by="group", layer="nope"),
        lambda a: an.normalize_anndata(a, layer="nope"),
    ],
)
def test_missing_layer_is_named_with_the_layers_there_are(call):
    adata = _adata()
    adata.layers["counts"] = adata.X.copy()
    with pytest.raises(ValueError, match=r"Layer 'nope' not found in adata\.layers\. Available: 'counts'"):
        call(adata)


def test_missing_column_is_named():
    with pytest.raises(ValueError, match=r"Column 'nope' not found in adata\.obs\. Available: 'group'"):
        an.aggregate_anndata(_adata(), by=["group", "nope"])


# Early checks ----------------------------------------------------------------------------------

STORES = {
    "run_action": lambda a, **k: an.run_action(a, **k),
    "run_label_propagation": lambda a, **k: an.run_label_propagation(a, "group", **k),
    "compute_feature_specificity": lambda a, **k: an.compute_feature_specificity(a, "group", **k),
    "compute_archetype_feature_specificity": lambda a, **k: an.compute_archetype_feature_specificity(
        a, "H_merged", **k
    ),
    "build_network": lambda a, **k: an.build_network(a, obsm_key="H_merged", **k),
    "compute_network_diffusion": lambda a, **k: an.compute_network_diffusion(a, "H_merged", **k),
    "compute_network_centrality": lambda a, **k: an.compute_network_centrality(a, **k),
    "cluster_network": lambda a, **k: an.cluster_network(a, **k),
    "run_actionet": lambda a, **k: an.run_actionet(a, **k),
}


@pytest.fixture
def no_computation(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("the computation started")

    for name in dir(_core):
        if name.startswith(("run_", "compute_", "build_", "archetype_")):
            monkeypatch.setattr(_core, name, fail)


@pytest.mark.parametrize("name", STORES)
def test_read_only_file_is_refused_before_computing(name, open_backed, no_computation):
    with pytest.raises(ValueError, match=rf"{name}: the backed AnnData was opened read-only"):
        STORES[name](open_backed("r"))


@pytest.mark.parametrize("name", STORES)
def test_backed_view_is_refused_before_computing(name, open_backed, no_computation):
    with pytest.raises(ValueError, match="backed AnnData views are not supported"):
        STORES[name](open_backed()[:40])


def test_read_only_file_works_with_auto_persist_off_and_with_return_raw(open_backed):
    adata = open_backed("r")
    raw = an.compute_feature_specificity(adata, "group", return_raw=True, verbose=False)
    an.set_auto_persist(adata, False)
    an.compute_feature_specificity(adata, "group", verbose=False)
    np.testing.assert_array_equal(adata.varm["specificity_upper"], raw["upper_significance"])


# Calls that did nothing ------------------------------------------------------------------------


def test_calls_that_had_no_effect_raise(open_backed, tmp_path):
    adata = open_backed()
    with pytest.raises(ValueError, match="setting of its parent"):
        an.set_auto_persist(adata[:10], False)
    assert an.get_auto_persist(adata)
    with pytest.raises(ValueError, match="is not a view"):
        an.materialize_backed(adata, tmp_path / "copy.h5ad")
    an.materialize_backed(adata)  # nothing to do, and nothing was asked for
    with pytest.raises(ValueError, match="view of a backed AnnData"):
        an.create_lazy_transform(adata[:10])


# Messages --------------------------------------------------------------------------------------


def _correctable():
    adata = _adata()
    adata.obs["batch"] = ["a", "b"] * (adata.n_obs // 2)
    an.reduce_kernel(adata, n_components=4, verbose=False)
    return adata


MARKERS = {"A": ["G0", "G1"], "B": ["G2", "G3"]}
PRINTING = {
    "compute_feature_specificity": lambda a, v: an.compute_feature_specificity(a, "group", verbose=v),
    "compute_archetype_feature_specificity": lambda a, v: an.compute_archetype_feature_specificity(
        a, "H_merged", verbose=v
    ),
    "find_markers": lambda a, v: an.find_markers(a, "group", verbose=v),
    "annotate_clusters": lambda a, v: an.annotate_clusters(a, MARKERS, cluster_key="group", verbose=v),
    "correct_batch_effect": lambda a, v: an.correct_batch_effect(a, batch_key="batch", verbose=v),
    "correct_basal_expression": lambda a, v: an.correct_basal_expression(a, ["G0", "G1"], verbose=v),
}


@pytest.mark.parametrize("name", PRINTING)
def test_verbose_controls_the_messages_of_the_core(name, capfd):
    adata = _correctable()
    capfd.readouterr()
    PRINTING[name](adata, False)
    assert capfd.readouterr().out == ""
    PRINTING[name](adata, True)
    assert "done" in capfd.readouterr().out


def test_backed_specificity_is_silent_too(open_backed, capfd):
    adata = open_backed()
    an.compute_feature_specificity(adata, "group", return_raw=True, verbose=False)
    assert capfd.readouterr().out == ""


def test_groups_left_out_by_min_count_are_a_warning(capsys):
    adata = _adata()
    adata.obs["group"] = ["rare"] * 2 + ["common"] * (adata.n_obs - 2)
    with pytest.warns(UserWarning, match="fewer than 5 members are left out: rare") as caught:
        out = an.aggregate_anndata(adata, by="group", func="sum", min_count=5)
    assert list(out.obs_names) == ["common"]
    assert caught[0].filename == __file__
    assert capsys.readouterr().out == ""


def test_missing_path_in_the_file_prints_no_hdf5_error_stack(open_backed, capfd):
    """The stack goes to stderr, next to an error that already says what is missing."""
    path = str(open_backed("r").filename)
    with pytest.raises(RuntimeError, match="path not found: /layers/nope"):
        _core.create_backed_operator(file_path=path, group_path="/layers/nope")
    assert "HDF5-DIAG" not in capfd.readouterr().err


def test_lazy_transform_errors_name_the_parameters(open_backed):
    adata = open_backed()
    for options, name in [({"target_sum": 0}, "target_sum"), ({"log_base": 1}, "log_base"), ({"pseudocount": 2}, "pseudocount")]:
        with pytest.raises(ValueError, match=f"`{name}"):
            an.create_lazy_transform(adata, **options)

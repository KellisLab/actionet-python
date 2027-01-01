"""Aggregation, normalization, subsets, QC, guide calling and import: inputs that failed or differed."""

import tracemalloc
import warnings

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import actionet as an
from actionet import _core


def _adata(n=40, m=15, seed=0, fmt="csr"):
    rng = np.random.default_rng(seed)
    X = rng.poisson(0.8, (n, m)).astype(np.float32)
    X[:, 0] += 1  # no empty cell
    adata = ad.AnnData(X if fmt == "dense" else sp.csr_matrix(X).asformat(fmt))
    adata.obs_names = [f"c{i}" for i in range(n)]
    adata.var_names = [f"G{i}" for i in range(m)]
    adata.obs["group"] = pd.Categorical([f"g{i % 3}" for i in range(n)])
    return adata


@pytest.fixture
def backed(tmp_path):
    opened = []

    def _open(adata, name="a.h5ad", mode="r+"):
        path = tmp_path / name
        if not path.exists():
            adata.write_h5ad(path)
        opened.append(ad.read_h5ad(path, backed=mode))
        return opened[-1]

    yield _open
    for adata in opened:
        if adata.isbacked:
            adata.file.close()


def _dense(X):
    X = X[()] if isinstance(X, h5py.Dataset) else X.to_memory() if hasattr(X, "to_memory") else X
    return X.toarray() if sp.issparse(X) else np.asarray(X)


# Aggregation -----------------------------------------------------------------------------------


@pytest.mark.parametrize("labels", [["a", None, "b"], ["a", np.nan, "b"], [1.0, np.nan, 2.0], pd.Categorical(["a", None, "b"])])
def test_missing_group_labels_raise(labels):
    with pytest.raises(ValueError, match="NA values in group_vec"):
        an.aggregate_matrix(np.eye(3), labels)
    adata = ad.AnnData(np.eye(3))
    adata.obs["g"] = labels
    with pytest.raises(ValueError, match=r"Column 'g' of adata\.obs has 1 missing value"):
        an.aggregate_anndata(adata, by="g")


def test_combinations_with_one_joined_label_stay_apart():
    adata = ad.AnnData(np.arange(8.0).reshape(4, 2))
    adata.obs["first"], adata.obs["second"] = ["a_b", "a", "a_b", "x"], ["c", "b_c", "c", "y"]
    with pytest.warns(UserWarning, match="same joined label"):
        out = an.aggregate_anndata(adata, by=["first", "second"], func="sum")
    assert out.obs_names.is_unique and out.n_obs == 3
    sums = {tuple(k): v for k, v in zip(out.obs[["first", "second"]].to_numpy(), out.layers["sum"].tolist())}
    assert sums == {("a_b", "c"): [4.0, 6.0], ("a", "b_c"): [2.0, 3.0], ("x", "y"): [6.0, 7.0]}


def test_labels_of_combinations_are_unchanged_without_a_collision():
    adata = _adata()
    adata.obs["half"] = np.arange(adata.n_obs) % 2
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*joined label")
        out = an.aggregate_anndata(adata, by=["group", "half"], func="sum", min_count=7)
    counts = (adata.obs["group"].astype(str) + "_" + adata.obs["half"].astype(str)).value_counts()
    assert list(out.obs_names) == sorted(counts[counts >= 7].index)
    assert out.obs["n_obs"].to_dict() == counts[counts >= 7].to_dict()


def test_nan_in_a_list_of_strings_is_missing_everywhere():
    adata = _adata()
    labels = ["a"] * 20 + ["b"] * 18 + [np.nan] * 2
    G = sp.csr_matrix(np.ones((40, 40)) - np.eye(40))
    raw = an.compute_feature_specificity(adata, labels, return_raw=True, verbose=False)
    assert raw["upper_significance"].shape[1] == 2
    assert list(an.find_markers(adata, labels, verbose=False).columns) == ["a", "b"]
    with pytest.warns(UserWarning, match="2 of 40 cells have a missing label"):
        an.compute_network_centrality(G, "local_coreness", labels=labels)
    assert "nan" not in set(map(str, an.run_label_propagation(G, labels, sig_threshold=0, verbose=False)[:38]))


# Normalization ---------------------------------------------------------------------------------


@pytest.mark.parametrize("pseudocount", [0.5, 1.0, 3.0])
def test_normalize_is_the_same_for_every_storage(backed, monkeypatch, pseudocount):
    options = dict(target_sum=100.0, pseudocount=pseudocount, log_base=2)
    counts = _adata(fmt="dense").X.astype(float)
    scaled = counts * (100.0 / counts.sum(axis=1, keepdims=True))
    expected = np.where(counts > 0, np.log(scaled + pseudocount) / np.log(2), 0)
    for fmt in ("dense", "csr", "csc"):
        adata = _adata(fmt=fmt)
        an.normalize_anndata(adata, **options)
        np.testing.assert_allclose(_dense(adata.X), expected, atol=1e-12)
        for engine in ("native", "python"):
            monkeypatch.setenv("ACTIONET_BACKED_IO_ENGINE", engine)
            on_disk = backed(_adata(fmt=fmt), f"{fmt}_{engine}.h5ad")
            an.normalize_anndata(on_disk, dtype_out="float64", **options)
            np.testing.assert_allclose(_dense(on_disk.X), expected, atol=1e-12)


@pytest.mark.parametrize("options", [{"dtype_out": "float16"}, {"dtype_out": "int32"}, {"log_base": 1}, {"log_base": 1.0}])
def test_normalize_refuses_options_that_gave_broken_results(options, backed):
    for adata in (_adata(), backed(_adata())):
        before = _dense(adata.X)
        with pytest.raises(ValueError):
            an.normalize_anndata(adata, **options)
        np.testing.assert_array_equal(_dense(adata.X), before)


# None in uns -----------------------------------------------------------------------------------


def test_none_in_uns_is_stored_without_a_warning(backed, tmp_path):
    adata = backed(_adata())
    an.create_lazy_transform(adata, key_added="lazy")
    adata.uns["nothing"] = None
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*None.*")
        an.checkpoint_backed(adata, validate=True)
    adata.file.close()
    stored = ad.read_h5ad(tmp_path / "a.h5ad").uns
    assert "nothing" in stored and stored["nothing"] is None
    assert "log_base" in stored["lazy"] and stored["lazy"]["log_base"] is None


# Accepted inputs -------------------------------------------------------------------------------


@pytest.mark.parametrize("make", [list, tuple, np.array, pd.Index])
def test_features_of_any_sequence(make):
    adata, names = _adata(), ["G1", "G2"]
    expected = _dense(adata.X)[:, [1, 2]].sum(axis=1)
    np.testing.assert_allclose(an.get_feature_abundance(adata, make(names)), expected)
    percent = an.get_feature_abundance(adata, make(names), metric="percent")
    np.testing.assert_allclose(percent, 100 * expected / _dense(adata.X).sum(axis=1), rtol=1e-6)


@pytest.mark.parametrize("plot", ["plot_qc_violin", "plot_qc_violin_raster"])
def test_violins_of_several_arrays(plot):
    pytest.importorskip("lets_plot" if plot == "plot_qc_violin" else "matplotlib")
    adata = _adata()
    adata.obs["total"] = np.arange(adata.n_obs)
    values = np.arange(adata.n_obs, dtype=float)
    figures = getattr(an, plot)(adata, keys=["total", values, pd.Series(values, name="mine"), values], groupby="group")
    assert list(figures) == ["total", "values_1", "mine", "values_3"]
    assert an.__dict__[plot](adata, features=np.array(["G1", "G2"]), groupby="group") is not None


def test_sparse_memberships_and_scores():
    rng = np.random.default_rng(0)
    H = rng.random((40, 4)) * (rng.random((40, 4)) > 0.4) + 0.01 * np.eye(40, 4)
    H[:, 0] += 0.1
    graphs, diffused = [], []
    for value in (H, sp.csr_matrix(H)):
        adata = _adata()
        adata.obsm["H_merged"] = value
        an.build_network(adata, obsm_key="H_merged", deterministic=True, verbose=False)
        graphs.append(adata.obsp["actionet"].toarray())
        diffused.append(an.compute_network_diffusion(adata, "H_merged", return_raw=True))
    np.testing.assert_array_equal(*graphs)
    np.testing.assert_array_equal(*diffused)
    np.testing.assert_array_equal(diffused[0], an.compute_network_diffusion(sp.csr_matrix(graphs[0]), sp.csc_matrix(H)))


# Subsets ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("on_disk", [False, True])
@pytest.mark.parametrize("inplace", [True, False])
def test_empty_selection_raises_everywhere(on_disk, inplace, backed, tmp_path):
    adata = backed(_adata()) if on_disk else _adata()
    nothing, everything = np.zeros(adata.n_obs, dtype=bool), np.ones(adata.n_vars, dtype=bool)
    calls = [
        lambda: an.subset_anndata(adata, nothing, inplace=inplace),
        lambda: an.apply_filter(adata, nothing, everything, inplace=inplace),
        lambda: an.filter_anndata(adata, min_umis_per_cell=10**6, inplace=inplace),
    ]
    if on_disk:
        out = str(tmp_path / "out.h5ad")
        calls.append(lambda: an.apply_filter(adata, nothing, everything, inplace=inplace, output_file=out))
        calls.append(lambda: an.subset_anndata(adata, nothing, inplace=inplace, output_file=out))
    for call in calls:
        with pytest.raises(ValueError, match="selects zero observations or variables"):
            call()
    assert adata.shape == (40, 15) and not (tmp_path / "out.h5ad").exists()


@pytest.mark.parametrize("on_disk", [False, True])
def test_selectors_of_apply_filter_raise_the_same_error(on_disk, backed):
    adata = backed(_adata()) if on_disk else _adata()
    everything = np.ones(adata.n_vars, dtype=bool)
    for bad in (np.ones(3, dtype=bool), np.array([0, 40])):
        with pytest.raises(ValueError):
            an.apply_filter(adata, bad, everything)


@pytest.mark.parametrize("mode", ["r+", "r"])
def test_subset_in_place_to_another_file(mode, backed, tmp_path):
    adata = backed(_adata(), mode=mode)
    expected = _dense(adata.X)[:10]
    an.subset_anndata(adata, np.arange(10), output_file=str(tmp_path / "out.h5ad"))
    assert adata.shape == (10, 15) and adata.filename.name == "out.h5ad"
    np.testing.assert_array_equal(_dense(adata.X), expected)
    assert ad.read_h5ad(tmp_path / "a.h5ad").shape == (40, 15)


# QC with a lazy transform ----------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("nonzero", [False, True])
@pytest.mark.parametrize("metric", ["counts", "percent"])
def test_lazy_qc_equals_the_normalized_matrix(fmt, nonzero, metric, backed):
    source = _adata(fmt=fmt)
    source.X.data[3] = 0  # a stored zero is not a detected gene
    adata = backed(source)
    lazy = an.create_lazy_transform(adata)
    normalized = ad.AnnData(_dense(source.X).copy(), var=source.var)
    an.normalize_anndata(normalized)
    options = dict(metric=metric, nonzero=nonzero)
    np.testing.assert_allclose(
        an.get_feature_abundance(adata, ["G1", "G2"], lazy_transform=lazy, **options),
        an.get_feature_abundance(normalized, ["G1", "G2"], **options),
        rtol=1e-6,
    )


def test_lazy_qc_does_not_make_blocks_dense(backed):
    n, m = 4000, 5000
    X = sp.random(n, m, density=0.01, format="csr", random_state=0, dtype=np.float32)
    adata = backed(ad.AnnData(X))
    lazy = an.create_lazy_transform(adata)
    tracemalloc.start()
    an.get_feature_abundance(adata, "all", lazy_transform=lazy)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < n * m * 8 / 10  # a dense block is n * m * 8 bytes


# Guide calling ---------------------------------------------------------------------------------


def _guides(n=300, guides=4):
    rng = np.random.default_rng(1)
    counts = rng.poisson(12, (n, guides)) * (rng.random((n, guides)) < 0.9)
    counts += (rng.random((n, guides)) < 0.3) * rng.poisson(400, (n, guides))
    return sp.csr_matrix(counts.astype(np.float64))


@pytest.mark.parametrize("given", ["background", "foreground"])
def test_one_given_threshold_derives_the_other(given):
    X, other = _guides(), {"background": "foreground", "foreground": "background"}[given]
    derived = an.guide_call_gmm(X)
    out = an.guide_call_gmm(X, **{f"{given}_thresholds": np.full(4, 50.0)})
    np.testing.assert_array_equal(out["threshold_arrays"][given], 50.0)
    np.testing.assert_array_equal(out["threshold_arrays"][other], derived["threshold_arrays"][other])
    np.testing.assert_array_equal(out["thresholds"][given], 50.0)
    assert out["metadata"]["fit_performed"] and out["metadata"]["threshold_method"] == "quantile"
    both = an.guide_call_gmm(X, background_thresholds=np.full(4, 50.0), foreground_thresholds=np.full(4, 60.0))
    assert not both["metadata"]["fit_performed"] and both["metadata"]["threshold_method"] == "explicit"


def test_n_threads_reaches_the_calls(monkeypatch):
    seen, apply = [], _core.apply_guide_thresholds_sparse
    monkeypatch.setattr(_core, "apply_guide_thresholds_sparse", lambda *a, **k: seen.append(k["n_threads"]) or apply(*a, **k))
    one, three = (an.guide_call_gmm(_guides(), n_threads=t) for t in (1, 3))
    assert seen == [1, 3]
    assert (one["assignments"]["foreground"] != three["assignments"]["foreground"]).nnz == 0


@pytest.mark.parametrize("name", ["fit_guides_gmm", "guide_call_gmm"])
def test_guide_errors_name_the_function(name, backed):
    view = backed(ad.AnnData(_guides()))[:50]
    with pytest.raises(ValueError, match=f"^{name}: "):
        getattr(an, name)(view)


# Corrections -----------------------------------------------------------------------------------


@pytest.mark.parametrize("fails", [True, False])
def test_estimated_groups_are_written_with_the_correction(fails, monkeypatch):
    adata = _adata(n=200, m=30)
    adata.obs["batch"] = ["a", "b"] * 100
    an.reduce_kernel(adata, n_components=5, verbose=False)
    if fails:
        def fail(*args, **kwargs):
            raise RuntimeError("the solve failed")

        monkeypatch.setattr(_core, "orthogonalize", fail)
    run = lambda: an.correct_batch_effect(  # noqa: E731
        adata, batch_key="batch", groups="auto", group_kwargs={"key_added": "estimated"}, verbose=False
    )
    if fails:
        with pytest.raises(RuntimeError, match="the solve failed"):
            run()
    else:
        run()
    assert ("estimated" in adata.obs) is not fails


# Import ----------------------------------------------------------------------------------------


def test_import_without_headers_can_be_written(tmp_path):
    from scipy.io import mmwrite

    mmwrite(tmp_path / "m.mtx", sp.coo_matrix(np.arange(6).reshape(3, 2)))
    (tmp_path / "genes.tsv").write_text("g1\tA\ng2\tB\ng3\tC\n")
    (tmp_path / "cells.tsv").write_text("c1\nc2\n")
    adata = an.import_anndata_generic(str(tmp_path), "m.mtx", "genes.tsv", "cells.tsv")
    assert list(adata.var.columns) == ["0", "1"] and list(adata.obs.columns) == ["0"]
    adata.write_h5ad(tmp_path / "out.h5ad")
    assert list(ad.read_h5ad(tmp_path / "out.h5ad").var["1"]) == ["A", "B", "C"]

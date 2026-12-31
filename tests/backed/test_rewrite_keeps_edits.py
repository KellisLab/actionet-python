"""A rewrite of a backed file stores the object as it is in memory, and the object keeps its content (P9.0).

Until P9, normalization, decompression and subsets with unsaved results took everything except
``X`` from the file, and then replaced the content of the object by it: direct edits were lost.
"""

from __future__ import annotations

import importlib

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import actionet as an
from actionet.io import object_writer, rewrite
from actionet.io.object_writer import stored_equals
from actionet.io.persist import persist_updates

N, M = 60, 40


@pytest.fixture(params=["copy", "clone"], autouse=True)
def method(request, monkeypatch):
    """Every test runs with complete new files and, where the file system has clones, with changed clones."""
    monkeypatch.setattr(rewrite, "_MAX_STALE_FRACTION", -1.0 if request.param == "copy" else 1.0)
    return request.param


@pytest.fixture
def make(tmp_path):
    """``make(**write)``: a writable backed object with something in every slot."""
    opened = []

    def build(mode="r+", change=None, **write):
        rng = np.random.default_rng(1)
        counts = sp.random(N, M, density=0.4, format="csr", random_state=1, data_rvs=lambda k: rng.integers(1, 9, k)).astype(np.float64)
        a = ad.AnnData(
            counts,
            obs=pd.DataFrame({"kind": pd.Categorical(np.where(np.arange(N) % 2 == 0, "a", "b")), "score": rng.random(N)},
                             index=[f"c{i}" for i in range(N)]),
            var=pd.DataFrame({"gc": rng.random(M)}, index=[f"g{i}" for i in range(M)]),
        )
        a.obsm["pca"], a.varm["load"] = rng.random((N, 4)), rng.random((M, 4)).astype(np.float32)
        a.obsp["net"], a.varp["genes"] = sp.identity(N, format="csr") * 2.0, sp.identity(M, format="csc") * 3.0
        a.layers["other"] = counts * 0.5
        a.uns["params"] = {"k": 3, "w": np.arange(5.0)}
        a.uns["note"] = "text"
        a.raw = a[:, : M - 5].copy()
        if change is not None:
            change(a)
        path = tmp_path / f"f{len(opened)}.h5ad"
        a.write_h5ad(path, **write)
        opened.append(ad.read_h5ad(path, backed=mode))
        return opened[-1]

    yield build
    for a in opened:
        a.file.close()


def _dense(value):
    if hasattr(value, "to_memory"):
        value = value.to_memory()
    return value.toarray() if sp.issparse(value) else np.asarray(value)


def _assert_equal(a, b, where):
    if isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b, check_dtype=False, check_index_type=False, check_column_type=False)
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), where
        for key in a:
            _assert_equal(a[key], b[key], f"{where}/{key}")
    else:
        np.testing.assert_array_equal(_dense(a), _dense(b), err_msg=where)


def assert_is_stored(adata):
    """The object equals what a new session reads from its file."""
    stored = ad.read_h5ad(adata.filename, backed="r")
    try:
        assert adata.shape == stored.shape
        for slot in ("obs", "var"):
            _assert_equal(getattr(adata, slot), getattr(stored, slot), slot)
        for slot in ("obsm", "varm", "obsp", "varp", "layers", "uns"):
            held, found = (dict((k, v) for k, v in getattr(x, slot).items() if k is not None) for x in (adata, stored))
            _assert_equal(held, found, slot)
        _assert_equal(adata.X[...], stored.X[...], "X")
        assert (adata.raw is None) == (stored.raw is None)
        if adata.raw is not None:
            _assert_equal(adata.raw.X[...], stored.raw.X[...], "raw/X")
            _assert_equal(adata.raw.var, stored.raw.var, "raw/var")
    finally:
        stored.file.close()


# --------------------------------------------------------------------------- every edit, every rewrite


def _new_column(a):
    a.obs["user"] = np.arange(a.n_obs) * 1.5


def _changed_values(a):
    a.obs["score"] = -a.obs["score"].to_numpy()
    a.var["gc"] = -a.var["gc"].to_numpy()


def _new_keys(a):
    a.obsm["user"], a.varm["user"] = np.ones((a.n_obs, 2)), np.ones((a.n_vars, 3))
    a.uns["user"] = {"alpha": 0.5}
    a.layers["user"] = sp.csr_matrix(np.eye(a.n_obs, a.n_vars))


def _changed_in_place(a):
    a.obsm["pca"][3, 1] = np.nan  # no trace on the object
    a.obsp["net"].data[5] = 77.0
    a.layers["other"].data[:] += 1.0
    a.uns["params"]["w"][2] = -4.0


def _deleted(a):
    del a.obs["score"], a.var["gc"]
    del a.obsm["pca"], a.varm["load"], a.obsp["net"], a.varp["genes"], a.layers["other"]
    a.uns.pop("params")


def _emptied_uns(a):
    a.uns.clear()


def _dropped_raw(a):
    del a.raw


EDITS = [_new_column, _changed_values, _new_keys, _changed_in_place, _deleted, _emptied_uns, _dropped_raw]


def _subset(a):
    an.subset_anndata(a, np.arange(0, a.n_obs, 2), np.arange(a.n_vars)[::-1])


REWRITES = {
    "persist": lambda a: persist_updates(a, obs={"result": np.zeros(a.n_obs)}),
    "checkpoint": an.checkpoint_backed,
    "compact": lambda a: an.checkpoint_backed(a, compact=True),
    "normalize": an.normalize_anndata,
    "normalize_to_layer": lambda a: an.normalize_anndata(a, layer_added="norm"),
    "normalize_layer": lambda a: an.normalize_anndata(a, layer="user" if "user" in a.layers else None),
    "decompress": lambda a: an.decompress_backed_storage(a, verbose=False),
    "decompress_file": lambda a: an.decompress_backed_storage(a, scope="file", verbose=False),
    "subset": _subset,
    "subset_rows": lambda a: an.subset_anndata(a, np.arange(5, 25), None),
}


@pytest.mark.parametrize("auto_persist", [True, False])
@pytest.mark.parametrize("name", REWRITES)
@pytest.mark.parametrize("edit", EDITS, ids=lambda f: f.__name__.strip("_"))
def test_edit_survives(make, edit, name, auto_persist):
    adata = make(compression="gzip")
    an.set_auto_persist(adata, auto_persist)
    if not auto_persist:
        persist_updates(adata, obsm={"pending": np.full((N, 2), 4.0)})
    edit(adata)
    # What the object must have afterwards, apart from what the operation itself computes.
    expected = adata.to_memory()
    if name == "persist" and not auto_persist:
        REWRITES[name](adata)
        an.checkpoint_backed(adata)
    else:
        REWRITES[name](adata)

    assert_is_stored(adata)
    if name == "subset":
        expected = expected[::2, ::-1].copy()
    elif name == "subset_rows":
        expected = expected[5:25].copy()
    held = adata.obs.drop(columns="result", errors="ignore")
    pd.testing.assert_frame_equal(held, expected.obs, check_dtype=False, check_index_type=False, check_categorical=False)
    pd.testing.assert_frame_equal(adata.var, expected.var, check_dtype=False, check_index_type=False)
    for slot in ("obsm", "varm", "obsp", "varp", "uns"):
        _assert_equal(dict(getattr(adata, slot).items()), dict(getattr(expected, slot).items()), slot)
    if name != "normalize_layer":
        layers = {k: v for k, v in adata.layers.items() if k not in (None, "norm")}
        _assert_equal(layers, {k: v for k, v in expected.layers.items() if k is not None}, "layers")
    assert (adata.raw is None) == (expected.raw is None)


@pytest.mark.parametrize("edit", EDITS, ids=lambda f: f.__name__.strip("_"))
def test_edit_reaches_a_new_file(make, tmp_path, edit):
    """A subset written to another file has the edits; the source file and object stay as they are."""
    adata = make()
    before = open(adata.filename, "rb").read()
    edit(adata)
    new = an.subset_anndata(adata, np.arange(10), None, inplace=False, output_file=str(tmp_path / "new.h5ad"))
    assert_is_stored(new)
    _assert_equal(dict(new.obsm.items()), {k: v[:10] for k, v in adata.obsm.items()}, "obsm")
    assert new.uns.keys() == adata.uns.keys()
    new.obsm["added"] = np.ones((10, 1))
    for key in new.varm:  # not selected, so it could be the same array
        assert not np.shares_memory(new.varm[key], adata.varm[key])
    new.file.close()
    assert open(adata.filename, "rb").read() == before


def test_read_only_source_with_edits(make, tmp_path):
    adata = make(mode="r")
    _new_column(adata)
    new = an.subset_anndata(adata, np.arange(10), None, inplace=False, output_file=str(tmp_path / "new.h5ad"))
    np.testing.assert_array_equal(new.obs["user"], np.arange(10) * 1.5)
    new.file.close()
    for operation in (an.normalize_anndata, an.checkpoint_backed, _subset):
        with pytest.raises(ValueError, match="read-only|writable"):
            operation(adata)


# --------------------------------------------------------------------------- the object


@pytest.mark.parametrize("name", REWRITES)
def test_nothing_is_read_again(make, name, monkeypatch):
    """No rewrite loads the file again, and arrays that it does not change stay the same objects."""
    adata = make(compression="gzip")
    pca = adata.obsm["pca"]
    monkeypatch.setattr(ad, "read_h5ad", lambda *args, **kwargs: pytest.fail("read_h5ad was called"))
    REWRITES[name](adata)
    if not name.startswith("subset"):
        assert adata.obsm["pca"] is pca


def test_the_object_keeps_working_after_a_rewrite(make):
    adata = make()
    for _ in range(3):
        persist_updates(adata, obsm={"x": np.random.default_rng().random((N, 2))})
        assert adata.file.is_open and adata.isbacked
        assert adata.X[:5].shape == (5, M) and adata.raw.X[:5].shape == (5, M - 5)
    view = adata[:7]
    an.normalize_anndata(adata)
    np.testing.assert_array_equal(_dense(view.X), _dense(adata.X[:7]))


def test_layer_that_is_a_handle_gets_a_new_one(make):
    adata = make()
    adata.layers["other"] = ad.io.sparse_dataset(adata.file["layers/other"])
    before = _dense(adata.layers["other"])
    persist_updates(adata, obs={"x": np.zeros(N)})
    assert hasattr(adata.layers["other"], "group")
    np.testing.assert_array_equal(_dense(adata.layers["other"]), before)
    _subset(adata)
    np.testing.assert_array_equal(_dense(adata.layers["other"]), before[::2, ::-1])
    assert_is_stored(adata)


@pytest.mark.parametrize("extra", [None, np.array([4, 0, 2])])
def test_view_in_place_is_one_rewrite_and_its_parent_follows(make, extra, monkeypatch):
    adata = make()
    calls = []
    original = rewrite.write_object
    monkeypatch.setattr(rewrite, "write_object", lambda *a, **k: calls.append(1) or original(*a, **k))
    view = adata[10:30, 5:]
    names = view.obs_names if extra is None else view.obs_names[extra]
    an.subset_anndata(view, extra, None)
    assert calls == [1]
    for obj in (view, adata):
        assert not obj.is_view and list(obj.obs_names) == list(names) and obj.n_vars == M - 5
        assert_is_stored(obj)
    view.obsm["pca"][0, 0] = 123.0
    assert adata.obsm["pca"][0, 0] != 123.0


def test_view_that_selects_everything(make):
    adata = make()
    view = adata[np.ones(N, dtype=bool)]
    an.materialize_backed(view)
    other = adata[:, :]
    an.subset_anndata(other)
    for obj in (other, adata):
        assert not obj.is_view and obj.shape == (N, M)
        assert_is_stored(obj)
    other.obsm["pca"][0, 0] = 5.0
    assert adata.obsm["pca"][0, 0] != 5.0


# --------------------------------------------------------------------------- an object and another file


def _stale(adata):
    """``adata`` after another object replaced its file with rows in another order."""
    other = ad.read_h5ad(adata.filename, backed="r+")
    an.subset_anndata(other, np.arange(adata.n_obs)[::-1], None)
    other.file.close()


@pytest.mark.parametrize("reopen", [False, True])
def test_an_object_whose_file_was_replaced_is_refused(make, reopen):
    """Its annotations and the X of the new file do not belong together."""
    adata = make()
    persist_updates(adata, obs={"x": np.zeros(N)})
    _stale(adata)
    if reopen:  # as operators do, and AnnData 0.12 after view.to_memory()
        adata.file.close()
        adata.file.open(filemode="r+")
    before = open(adata.filename, "rb").read()
    adata.obs["mine"] = 1
    for operation in (an.checkpoint_backed, an.normalize_anndata, _subset,
                      lambda a: persist_updates(a, obs={"y": np.zeros(N)}),
                      lambda a: an.subset_anndata(a, np.arange(5), None, inplace=False),
                      lambda a: an.run_svd(a, n_components=2, verbose=False),
                      lambda a: an.compute_filter_masks(a, min_feats_per_cell=1)):
        with pytest.raises(RuntimeError, match="was replaced after the object was opened"):
            operation(adata)
    assert open(adata.filename, "rb").read() == before
    assert "mine" in adata.obs


def test_an_object_opened_by_the_user_whose_file_was_replaced(make):
    adata = make()  # nothing of the package has seen it yet
    _stale(adata)
    with pytest.raises(RuntimeError, match="was replaced"):
        an.checkpoint_backed(adata)
    assert adata.to_memory().shape == (N, M)


def test_parent_and_view_are_refused_only_after_the_other_wrote(make):
    adata = make()
    view = adata[:20]
    an.subset_anndata(view)
    persist_updates(view, obs={"x": np.zeros(20)})
    assert_is_stored(view)
    with pytest.raises(RuntimeError, match="was replaced"):
        persist_updates(adata, obs={"x": np.zeros(20)})
    persist_updates(view, obs={"y": np.zeros(20)})
    assert_is_stored(view)


def test_an_object_that_anndata_wrote_to_another_file(make, tmp_path):
    adata = make()
    persist_updates(adata, obs={"x": np.zeros(N)})
    adata.write_h5ad(tmp_path / "elsewhere.h5ad")  # the object belongs to the new file afterwards
    if str(adata.filename).endswith("elsewhere.h5ad"):
        persist_updates(adata, obs={"y": np.ones(N)})
        assert_is_stored(adata)


# --------------------------------------------------------------------------- content that cannot be read back


@pytest.mark.parametrize("slot", ["obsm", "varm", "obsp", "varp", "layers"])
def test_a_key_with_a_slash_is_refused(make, slot):
    adata = make()
    before = open(adata.filename, "rb").read()
    n, m = (N, M) if slot in ("obsm", "obsp", "layers") else (M, N)
    getattr(adata, slot)["a/b"] = np.ones((n, {"obsp": N, "varp": M, "layers": M}.get(slot, 2)))
    for operation in (an.checkpoint_backed, _subset):
        with pytest.raises(ValueError, match="a/b.*cannot be stored"):
            operation(adata)
    assert open(adata.filename, "rb").read() == before


@pytest.mark.parametrize("operation", [an.checkpoint_backed, an.normalize_anndata, _subset], ids=["checkpoint", "normalize", "subset"])
def test_a_frame_with_the_old_cell_names_is_refused(make, operation):
    """AnnData 0.13 cannot read such a file. Renaming through ``obs_names`` keeps both together."""
    adata = make()
    adata.obsm["qc"] = pd.DataFrame({"q": np.arange(N)}, index=adata.obs_names)
    an.checkpoint_backed(adata)
    before = open(adata.filename, "rb").read()
    names = pd.Index([f"x{i}" for i in range(N)])
    adata.obs.index = names
    with pytest.raises(ValueError, match="index"):
        operation(adata)
    assert open(adata.filename, "rb").read() == before and adata.shape == (N, M)

    adata = make()
    adata.obsm["qc"] = pd.DataFrame({"q": np.arange(N)}, index=adata.obs_names)
    adata.obs_names = names
    operation(adata)
    assert_is_stored(adata)


def test_columns_with_a_slash_are_kept(make):
    adata = make()
    adata.obs["B/T ratio"] = np.arange(N) * 0.5
    adata.var["a/b"] = 1
    adata.obsm["frame"] = pd.DataFrame({"x/y": np.arange(N)}, index=adata.obs_names)
    for operation in (an.checkpoint_backed, an.normalize_anndata, _subset):
        operation(adata)
        assert_is_stored(adata)
    assert "B/T ratio" in adata.obs


def test_tuples_are_stored_like_lists(make):
    adata = make()
    adata.uns["range"] = (1, 5)
    adata.uns["nested"] = {"names": ("a", "b")}
    an.checkpoint_backed(adata)
    assert adata.uns["range"] == (1, 5)
    stored = ad.read_h5ad(adata.filename)
    assert list(stored.uns["range"]) == [1, 5] and list(stored.uns["nested"]["names"]) == ["a", "b"]


@pytest.mark.parametrize("added", [None, "new"])
def test_a_failed_normalization_leaves_the_layer(make, added):
    """A second try must not normalize the values twice."""
    adata = make()
    before = adata.layers["other"].copy()
    adata.uns["bad"] = object()
    with pytest.raises(Exception):
        an.normalize_anndata(adata, layer="other", layer_added=added)
    np.testing.assert_array_equal(_dense(adata.layers["other"]), _dense(before))
    assert "new" not in adata.layers


# --------------------------------------------------------------------------- the file


@pytest.mark.parametrize("fail", ["compare", "value", "native", "validation", "replace"])
def test_a_failed_rewrite_changes_nothing(make, tmp_path, monkeypatch, fail, method):
    adata = make()
    path = adata.filename
    before = open(path, "rb").read()

    def boom(*args, **kwargs):
        raise RuntimeError("synthetic failure")

    if fail == "native" and method == "clone":
        pytest.skip("a clone copies no matrix")
    target = {"compare": (object_writer, "stored_equals"), "value": (object_writer.ad.io, "write_elem"),
              "native": (object_writer, "native_matrix_info"), "validation": (rewrite, "validate_h5ad_structure"),
              "replace": (rewrite.os, "replace")}[fail]
    _new_column(adata)
    with monkeypatch.context() as patch:
        patch.setattr(*target, boom)
        with pytest.raises(RuntimeError, match="synthetic"):
            an.checkpoint_backed(adata)
    assert open(path, "rb").read() == before
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".actionet")] == []
    np.testing.assert_array_equal(adata.obs["user"], np.arange(N) * 1.5)
    assert adata.X[:3].shape == (3, M)
    an.checkpoint_backed(adata)
    assert_is_stored(adata)


def test_a_value_that_cannot_be_stored_raises_and_keeps_the_file(make):
    adata = make()
    before = open(adata.filename, "rb").read()
    adata.uns["bad"] = object()
    with pytest.raises(Exception):
        an.normalize_anndata(adata)
    assert open(adata.filename, "rb").read() == before
    del adata.uns["bad"]
    an.normalize_anndata(adata)
    assert_is_stored(adata)


def _filters(path):
    out = {}
    with h5py.File(path, "r") as f:
        f.visititems(lambda name, node: out.__setitem__(name, node.compression) if isinstance(node, h5py.Dataset) and node.shape else None)
    return out


def test_compression_is_kept_by_a_persist_and_dropped_on_request(make):
    adata = make(compression="gzip")
    adata.obsm["pca"][0, 0] = 9.0  # an element that is written again, not copied
    persist_updates(adata, obsm={"new": np.ones((N, 3))})
    filters = _filters(adata.filename)
    for name in ("X/data", "obsm/pca", "obsp/net/data", "obs/score", "uns/params/w", "layers/other/data", "raw/X/data"):
        assert filters[name] == "gzip", name
    assert filters["obsm/new"] is None
    an.decompress_backed_storage(adata, verbose=False)
    filters = _filters(adata.filename)
    assert filters["X/data"] is None and filters["obsm/pca"] == "gzip"
    an.decompress_backed_storage(adata, scope="file", verbose=False)
    assert set(_filters(adata.filename).values()) == {None}
    assert_is_stored(adata)


@pytest.mark.parametrize("name", ["persist", "checkpoint"])
def test_a_string_replaces_an_element_with_the_shuffle_filter(make, name):
    """The shuffle filter is kept for arrays. A string cannot have it, also inside a mapping."""
    written = make()
    path = written.filename
    written.file.close()
    with h5py.File(path, "r+") as f:
        for key, value in (("uns/params", {"w": np.arange(100.0)}), ("uns/note", np.arange(100.0)),
                           ("obsm/pca", ad.io.read_elem(f["obsm/pca"]))):
            parent, _, child = key.rpartition("/")
            del f[key]
            ad.io.write_elem(f[parent], child, value, dataset_kwargs={"compression": "gzip", "shuffle": True})
    adata = ad.read_h5ad(path, backed="r+")
    try:
        adata.uns["params"] = {"method": "halko", "w": np.arange(100.0)}
        adata.uns["note"] = "text"
        adata.obsm["pca"] = adata.obsm["pca"] * 2.0
        REWRITES[name](adata)
        assert_is_stored(adata)
        with h5py.File(path, "r") as f:
            pca, weights = f["obsm/pca"], f["uns/params/w"]
            assert (pca.compression, pca.shuffle) == ("gzip", True)
            assert weights.compression == "gzip" and f["uns/params/method"][()] == b"halko"
    finally:
        adata.file.close()


@pytest.mark.parametrize("native_copy", [False, True])
def test_shared_indices_stay_shared(make, monkeypatch, native_copy):
    if native_copy:  # for layers of any size
        monkeypatch.setattr(object_writer, "_NATIVE_COPY_BYTES", 0)
    adata = make()

    def shared():
        with h5py.File(adata.filename, "r") as f:
            return f["X/indices"] == f["layers/norm/indices"]

    an.normalize_anndata(adata, layer_added="norm")
    assert shared()
    persist_updates(adata, obs={"x": np.zeros(N)})
    an.checkpoint_backed(adata, compact=True)
    assert shared()
    assert_is_stored(adata)
    adata.layers["norm"].data[0] = -1.0  # another matrix now, stored on its own
    an.checkpoint_backed(adata)
    assert_is_stored(adata)


def test_unknown_top_level_objects_are_copied(make):
    adata = make()
    with h5py.File(adata.filename, "r+") as f:
        f.create_dataset("extra/data", data=np.arange(4))
    for operation in (an.checkpoint_backed, an.normalize_anndata, _subset):
        operation(adata)
        np.testing.assert_array_equal(adata.file["extra/data"][...], np.arange(4))


def test_strings_with_missing_values(make):
    adata = make()
    values = np.array(["q", None] * (N // 2), dtype=object)
    adata.obs["objects"] = values
    adata.obs["strings"] = pd.Series(values, index=adata.obs.index, dtype="string")
    adata.uns["frame"] = pd.DataFrame({"s": pd.array(["a", None], dtype="string")})
    an.normalize_anndata(adata)
    stored = ad.read_h5ad(adata.filename, backed="r")
    for column in ("objects", "strings"):
        assert stored.obs[column].isna().sum() == N // 2 and set(stored.obs[column].dropna()) == {"q"}
    assert list(stored.uns["frame"]["s"].isna()) == [False, True]
    stored.file.close()


def test_object_without_x(tmp_path):
    a = ad.AnnData(None, obs=pd.DataFrame({"v": np.arange(N)}, index=[f"c{i}" for i in range(N)]),
                   var=pd.DataFrame(index=[f"g{i}" for i in range(M)]))
    a.obsm["m"], a.layers["l"] = np.random.default_rng(0).random((N, 2)), sp.identity(N, format="csr")[:, :M]
    a.write_h5ad(tmp_path / "a.h5ad")
    adata = ad.read_h5ad(tmp_path / "a.h5ad", backed="r+")
    persist_updates(adata, obs={"x": np.ones(N)})
    an.checkpoint_backed(adata, compact=True)
    an.normalize_anndata(adata, layer="l")
    an.subset_anndata(adata, np.arange(9, -1, -1), None)
    new = an.subset_anndata(adata, np.arange(3), None, inplace=False, output_file=str(tmp_path / "b.h5ad"))
    memory = an.subset_anndata(adata, np.arange(3), None, inplace=False)
    adata.file.close()
    for path, rows in ((adata.filename, 10), (new.filename, 3)):
        stored = ad.read_h5ad(path)
        assert stored.X is None and stored.shape == (rows, M)
        np.testing.assert_array_equal(stored.obs["v"], np.arange(9, 9 - rows, -1))
        assert stored.layers["l"].shape == (rows, M) and stored.obsm["m"].shape == (rows, 2)
    assert memory.X is None and memory.shape == (3, M)
    new.file.close()


# --------------------------------------------------------------------------- locks and scratch files


def _lock_while_open(monkeypatch, module, name, handle_of):
    """Make a native call fail like on a network file system: while AnnData has the file open."""
    original, refused = getattr(module, name), []

    def call(*args, **kwargs):
        if handle_of().is_open:
            refused.append(name)
            raise an.io.BackedFileLockError("unable to lock file")
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, call)
    return refused


@pytest.mark.parametrize("engine", ["auto", "native"])
def test_a_locked_file_is_read_without_the_handle_of_anndata(make, tmp_path, monkeypatch, engine):
    from actionet import _core

    monkeypatch.setenv("ACTIONET_BACKED_IO_ENGINE", engine)
    adata = make()
    counts = adata.X[...]
    refused = []
    for name in ("h5ad_inspect_matrix", "h5ad_subset_matrix", "h5ad_copy_matrix", "h5ad_transform_matrix"):
        refused.append(_lock_while_open(monkeypatch, _core, name, lambda: adata.file))
    new = an.subset_anndata(adata, np.arange(10)[::-1], None, inplace=False, output_file=str(tmp_path / "n.h5ad"))
    np.testing.assert_array_equal(_dense(new.X), _dense(counts)[9::-1])
    new.file.close()
    an.checkpoint_backed(adata, compact=True)
    an.normalize_anndata(adata, layer_added="norm")
    an.compute_filter_masks(adata, min_feats_per_cell=2)
    assert all(refused) and adata.file.is_open
    assert_is_stored(adata)
    np.testing.assert_array_equal(_dense(adata.X), _dense(counts))


def _lock_once(monkeypatch, name):
    """Make a native call fail once, like on a network file system."""
    from actionet import _core

    original, refused = getattr(_core, name), []

    def call(*args, **kwargs):
        if not refused:
            refused.append(name)
            raise an.io.BackedFileLockError("unable to lock file")
        return original(*args, **kwargs)

    monkeypatch.setattr(_core, name, call)
    return refused


def test_handles_into_the_file_work_after_a_lock(make):
    """The read without AnnData's handle closes the file; handles into it get new ones, others stay."""
    from actionet.io.backed_adapter import BackedAnnDataAdapter
    from actionet.io.native_h5ad import read_natively

    adata, other = make(), make()
    adata._layers["other"] = ad.io.sparse_dataset(adata.file._file["layers/other"])
    adata._obsm["pca"] = adata.file._file["obsm/pca"]
    foreign = adata._layers["foreign"] = ad.io.sparse_dataset(other.file._file["layers/other"])
    calls = []

    def read():
        calls.append(adata.file.is_open)
        if len(calls) == 1:
            raise an.io.BackedFileLockError("unable to lock file")
        return "read"

    assert read_natively(BackedAnnDataAdapter(adata), read, backoff_seconds=0) == "read"
    assert calls == [True, False] and adata.file.is_open
    np.testing.assert_array_equal(_dense(adata.layers["other"][0:2]), _dense(foreign[0:2]))
    np.testing.assert_array_equal(adata.obsm["pca"][0:2], other.obsm["pca"][0:2])
    assert adata._layers["foreign"] is foreign
    an.checkpoint_backed(adata)
    assert_is_stored(adata)


@pytest.mark.parametrize("operation", ["subset", "subset_to_file", "compact"])
def test_a_lock_during_a_rewrite(make, tmp_path, monkeypatch, operation):
    monkeypatch.setenv("ACTIONET_BACKED_IO_ENGINE", "auto")
    adata = make()
    adata._layers["other"] = ad.io.sparse_dataset(adata.file._file["layers/other"])
    expected = _dense(adata.layers["other"][...])
    refused = _lock_once(monkeypatch, "h5ad_inspect_matrix")
    if operation == "subset":
        _subset(adata)
        expected = expected[::2, ::-1]
    elif operation == "subset_to_file":
        new = an.subset_anndata(adata, np.arange(10), None, inplace=False, output_file=str(tmp_path / "n.h5ad"))
        np.testing.assert_array_equal(_dense(new.layers["other"]), expected[:10])
        new.file.close()
    else:
        an.checkpoint_backed(adata, compact=True)
    assert refused and adata.file.is_open
    np.testing.assert_array_equal(_dense(adata.layers["other"][...]), expected)
    assert_is_stored(adata)


@pytest.mark.parametrize("operation", ["subset", "subset_to_file", "compact"])
def test_a_handle_to_another_path_survives_a_lock(make, tmp_path, monkeypatch, operation):
    """A layer that is a handle into the file at another path is read by its path, also after a lock."""
    monkeypatch.setenv("ACTIONET_BACKED_IO_ENGINE", "auto")
    adata = make()
    adata._layers["alias"] = ad.io.sparse_dataset(adata.file._file["layers/other"])
    expected = _dense(adata.layers["alias"][...])
    refused = _lock_once(monkeypatch, "h5ad_inspect_matrix")
    if operation == "subset":
        _subset(adata)
        expected = expected[::2, ::-1]
    elif operation == "subset_to_file":
        new = an.subset_anndata(adata, np.arange(10), None, inplace=False, output_file=str(tmp_path / "n.h5ad"))
        with h5py.File(new.filename, "r") as f:
            np.testing.assert_array_equal(_dense(ad.io.read_elem(f["layers/alias"])), expected[:10])
        new.file.close()
    else:
        an.checkpoint_backed(adata, compact=True)
    assert refused and adata.file.is_open
    np.testing.assert_array_equal(_dense(adata.layers["alias"][...]), expected)
    if operation != "subset_to_file":  # that one leaves the file of adata as it was
        with h5py.File(adata.filename, "r") as f:
            np.testing.assert_array_equal(_dense(ad.io.read_elem(f["layers/alias"])), expected)
        assert_is_stored(adata)


def test_a_file_that_stays_locked_raises(make, monkeypatch):
    from actionet import _core
    from actionet.io import native_h5ad

    monkeypatch.setenv("ACTIONET_BACKED_IO_ENGINE", "auto")
    monkeypatch.setattr(native_h5ad.time, "sleep", lambda seconds: None)
    adata = make()
    before = open(adata.filename, "rb").read()

    def locked(*args, **kwargs):
        raise an.io.BackedFileLockError("unable to lock file")

    monkeypatch.setattr(_core, "h5ad_inspect_matrix", locked)
    with pytest.raises(an.io.BackedFileLockError):
        _subset(adata)
    assert adata.file.is_open and adata.shape == (N, M)
    assert open(adata.filename, "rb").read() == before


def test_scratch_directory(make, tmp_path, monkeypatch):
    adata = make(compression="gzip")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("ACTIONET_SCRATCH_DIR", str(scratch))
    seen, original = [], rewrite.scratch_file

    def record(*args, **kwargs):
        seen.append(original(*args, **kwargs))
        return seen[-1]

    for module in ("actionet.preprocessing.filter", "actionet.decomposition.svd"):
        monkeypatch.setattr(importlib.import_module(module), "scratch_file", record)
    from_file = an.run_svd(adata, n_components=3, verbose=False)
    memory = an.subset_anndata(adata, np.arange(5), None, inplace=False)
    assert memory.shape == (5, M) and len(from_file["d"]) == 3
    assert len(seen) == 2 and all(p.startswith(str(scratch.resolve())) or p.startswith(str(scratch)) for p in seen)
    assert list(scratch.iterdir()) == []
    persist_updates(adata, obs={"x": np.zeros(N)})  # never in the scratch directory
    monkeypatch.setenv("ACTIONET_SCRATCH_DIR", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="ACTIONET_SCRATCH_DIR"):
        an.subset_anndata(adata, np.arange(5), None, inplace=False)


# --------------------------------------------------------------------------- the auto-persist setting


def test_auto_persist_belongs_to_the_object(make):
    adata = make()
    an.set_auto_persist(adata, False)
    assert not an.get_auto_persist(adata) and not an.get_auto_persist(adata[:5])
    persist_updates(adata, obsm={"late": np.ones((N, 1))})
    an.checkpoint_backed(adata)
    assert not an.get_auto_persist(adata)
    again = ad.read_h5ad(adata.filename, backed="r+")
    assert object_writer.AUTO_PERSIST_UNS_KEY not in again.uns and an.get_auto_persist(again)
    again.file.close()
    _subset(adata)
    assert not an.get_auto_persist(adata)
    an.set_auto_persist(adata, True)
    assert an.get_auto_persist(adata)


def test_a_setting_stored_by_an_earlier_version_is_ignored_and_dropped(make):
    adata = make(change=lambda a: a.uns.__setitem__(object_writer.AUTO_PERSIST_UNS_KEY, False))
    assert an.get_auto_persist(adata)
    persist_updates(adata, obsm={"x": np.ones((N, 1))})
    assert object_writer.AUTO_PERSIST_UNS_KEY not in adata.uns
    assert_is_stored(adata)


# --------------------------------------------------------------------------- comparison with the file


@pytest.mark.parametrize("value, other", [
    (np.array([1.0, np.nan]), np.array([1.0, 2.0])),
    (np.array([0.0, 1.0]), np.array([-0.0, 1.0])),
    (np.array([1, 2], dtype=np.int32), np.array([1, 2], dtype=np.int64)),
    (np.array([True, False]), np.array([True, True])),
    (np.array([1 + 2j]), np.array([1 + 3j])),
    (np.zeros((2, 3)), np.zeros((3, 2))),
    (np.zeros((0, 3)), np.zeros((0, 2))),
    (np.asfortranarray(np.arange(6.0).reshape(2, 3)), np.arange(6.0).reshape(2, 3) + 1),
    (sp.csr_matrix(np.eye(3)), sp.csc_matrix(np.eye(3))),
    (sp.csr_matrix(np.eye(3)), np.eye(3)),
    (sp.csr_matrix(np.eye(3)), sp.csr_matrix(np.eye(3)[:, ::-1])),
    (sp.csr_matrix(np.eye(3)), sp.csr_matrix(np.eye(3, 4))),
])
def test_stored_equals(tmp_path, value, other):
    with h5py.File(tmp_path / "x.h5", "w") as f:
        ad.io.write_elem(f, "x", value)
        assert stored_equals(f["x"], value.copy())
        assert not stored_equals(f["x"], other)


def test_stored_equals_ignores_the_index_width(tmp_path):
    matrix = sp.csr_matrix(np.eye(3))
    with h5py.File(tmp_path / "x.h5", "w") as f:
        ad.io.write_elem(f, "x", matrix)
        matrix.indices, matrix.indptr = matrix.indices.astype(np.int64), matrix.indptr.astype(np.int64)
        assert stored_equals(f["x"], matrix)


# --------------------------------------------------------------------------- clones


def _clones(tmp_path):
    """Whether this file system can clone files."""
    path = tmp_path / "clone_probe"
    path.write_bytes(b"x" * 10000)
    with rewrite.RewriteTransaction(str(path), str(path)) as transaction:
        return transaction.clone_source()


@pytest.fixture
def events(monkeypatch):
    """Profile events of every rewrite."""
    out = []
    original = rewrite._emit
    monkeypatch.setattr(rewrite, "_emit", lambda callback, event, **details: out.append({"event": event, **details}) or original(callback, event, **details))
    return out


def _methods(events):
    return [event["method"] for event in events if event["event"] == "transaction_commit"]


def test_a_full_copy_decodes_no_values(make, monkeypatch):
    """X, raw.X and unchanged large elements are copied as they are stored."""
    stats, original = [], object_writer.native_copy_matrix
    monkeypatch.setenv("ACTIONET_BACKED_IO_ENGINE", "auto")
    monkeypatch.setattr(object_writer, "native_copy_matrix", lambda *a, **k: stats.append(original(*a, **k)) or stats[-1])
    monkeypatch.setattr(object_writer, "_NATIVE_COPY_BYTES", 0)
    adata = make(compression="gzip")
    persist_updates(adata, obs={"x": np.zeros(N)})
    an.checkpoint_backed(adata, compact=True)
    assert stats and all(s["bytes_decoded"] == 0 and s["bytes_copied_raw"] > 0 for s in stats)
    assert_is_stored(adata)


def test_which_rewrites_use_a_clone(make, tmp_path, events, method):
    expected = "clone" if method == "clone" and _clones(tmp_path) else "copy"
    adata = make(compression="gzip")
    persist_updates(adata, obs={"x": np.zeros(N)})
    an.normalize_anndata(adata, layer_added="norm")
    an.checkpoint_backed(adata)
    assert _methods(events) == [expected] * 3
    events.clear()
    an.checkpoint_backed(adata, compact=True)
    an.decompress_backed_storage(adata, verbose=False)
    _subset(adata)
    assert _methods(events) == ["copy"] * 3
    assert _filters(adata.filename)["X/data"] is None
    assert_is_stored(adata)


def test_unused_space_is_limited(make, tmp_path, events, monkeypatch):
    """Repeated results are written into clones until a tenth of the file is unused, then into a new file."""
    if not _clones(tmp_path):
        pytest.skip("no clones on this file system")
    monkeypatch.setattr(rewrite, "_MAX_STALE_FRACTION", 0.1)
    adata = make(change=lambda a: a.obsm.__setitem__("large", np.random.default_rng(0).random((N, 20000))))
    sizes = []
    for i in range(24):
        # About 5% of the file, and growing, so that it does not fit into the space of its predecessor.
        persist_updates(adata, obsm={"x": np.random.default_rng(i).random((N, 900 + 20 * i))})
        sizes.append(adata.filename.stat().st_size)
    assert_is_stored(adata)
    methods = _methods(events)
    assert methods.count("clone") > methods.count("copy") > 0
    an.checkpoint_backed(adata, compact=True)
    assert max(sizes) < 1.2 * adata.filename.stat().st_size


def test_large_replacements_write_a_new_file(make, tmp_path, events, monkeypatch):
    monkeypatch.setattr(rewrite, "_MAX_STALE_FRACTION", 0.1)
    adata = make()
    an.normalize_anndata(adata)  # replaces X
    assert _methods(events) == ["copy"]


def test_newest_hdf5_format(make, tmp_path, method):
    """A file with superblock version 3 is marked while it is open for writing, so its clone cannot be opened."""
    adata = make()
    path = tmp_path / "latest.h5ad"
    with h5py.File(adata.filename, "r") as old, h5py.File(path, "w", libver="latest") as new:
        new.attrs.update(old.attrs)
        for name in old:
            old.copy(name, new)
    latest = ad.read_h5ad(path, backed="r+")
    for _ in range(2):
        persist_updates(latest, obs={"x": np.random.default_rng().random(N)})
        assert_is_stored(latest)
    latest.file.close()


def test_a_file_system_without_clones(make, monkeypatch):
    def refuse(self):
        self.empty_temp()
        return False

    monkeypatch.setattr(rewrite.RewriteTransaction, "clone_source", refuse)
    adata = make()
    persist_updates(adata, obs={"x": np.zeros(N)})
    assert_is_stored(adata)


def test_mode_of_the_file_is_kept(make):
    adata = make()
    adata.filename.chmod(0o640)
    persist_updates(adata, obs={"x": np.zeros(N)})
    assert adata.filename.stat().st_mode & 0o777 == 0o640

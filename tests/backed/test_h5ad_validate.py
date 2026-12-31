"""The structural check that a rewrite runs on its new file."""

from __future__ import annotations

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from actionet.io._h5ad_validate import validate_h5ad_structure

SHAPE = (12, 8)


@pytest.fixture(params=["csr", "csc", "dense"])
def path(tmp_path, request):
    X = sp.random(*SHAPE, density=0.5, format="csr", random_state=0)
    a = ad.AnnData(
        X.toarray() if request.param == "dense" else X.asformat(request.param),
        obs=pd.DataFrame({"c": pd.Categorical(["a", "b"] * 6), "s": [f"s{i}" for i in range(12)],
                          "n": pd.array([1, None] * 6, dtype="Int64")}, index=[f"c{i}" for i in range(12)]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(8)]),
    )
    a.obsm["m"], a.varm["m"], a.obsm["one"] = np.ones((12, 2)), np.ones((8, 2)), np.ones(12)
    a.obsm["frame"] = pd.DataFrame({"x": np.ones(12)}, index=a.obs_names)
    a.obsm["sparse"] = sp.csr_matrix(np.ones((12, 3)))
    a.obsp["g"], a.varp["g"] = sp.identity(12, format="csr"), np.eye(8)
    a.layers["l"] = X.tocsc()
    a.uns["d"] = {"x": 1, "y": {"z": np.arange(3), "t": "text", "f": pd.DataFrame({"q": [1, 2]})}, "none": True}
    a.raw = a.copy()
    out = tmp_path / "a.h5ad"
    a.write_h5ad(out)
    return str(out)


def test_valid_file_passes_and_nothing_is_loaded(path, monkeypatch):
    monkeypatch.setattr(ad, "read_h5ad", lambda *a, **k: pytest.fail("read_h5ad was called"))
    validate_h5ad_structure(path, SHAPE)


@pytest.mark.parametrize("deep", [True, None])
def test_deep_mode_reads_the_file(path, monkeypatch, deep):
    calls, original = [], ad.read_h5ad
    monkeypatch.setattr(ad, "read_h5ad", lambda *a, **k: calls.append(1) or original(*a, **k))
    monkeypatch.setenv("ACTIONET_H5AD_DEEP_VALIDATE", "0" if deep else "1")
    validate_h5ad_structure(path, SHAPE, deep=deep)
    assert calls == [1]


def _shorten(name):
    def change(f):
        values, attrs = f[name][...][:-1], dict(f[name].attrs)
        del f[name]
        f[name] = values
        f[name].attrs.update(attrs)

    return change


def _set(name, index, value):
    def change(f):
        f[name][index] = value

    return change


def _delete(name):
    return lambda f: f.__delitem__(name)


def _shorten_index(f):
    """AnnData 0.13 stores the index as a nullable string array (a group), 0.12 and 0.14 as one dataset."""
    _shorten("var/_index/values" if isinstance(f["var/_index"], h5py.Group) else "var/_index")(f)


CASES = {
    "short index": (_shorten_index, "var/_index has 7"),
    "missing column": (_delete("obs/s"), "obs/s is missing"),
    "short categorical": (_shorten("obs/c/codes"), "obs/c has 11"),
    "short nullable": (_shorten("obs/n/values"), "obs/n has 11"),
    "missing obs": (_delete("obs"), "obs is missing"),
    "short offsets": (_shorten("layers/l/indptr"), "layers/l/indptr has 8"),
    "decreasing offsets": (_set("layers/l/indptr", 2, 10**6), "layers/l/indptr does not run"),
    "wrong last offset": (_set("layers/l/indptr", -1, 3), "layers/l/indptr does not run"),
    "fewer values": (_shorten("obsp/g/data"), "obsp/g has 11 values and 12 indices"),
    "missing array": (_delete("obsp/g/indices"), "obsp/g has no indices"),
    "short obsm": (_shorten("obsm/m"), "obsm/m has 11"),
    "short obsm frame": (_shorten("obsm/frame/x"), "obsm/frame/x has 11"),
    "short varp": (_shorten("varp/g"), r"varp/g has shape \(7, 8\)"),
    "wrong sparse shape": (lambda f: f["obsm/sparse"].attrs.__setitem__("shape", [11, 3]), "obsm/sparse"),
    "raw rows": (lambda f: f["raw/var"].attrs.__setitem__("_index", "nothing"), "raw/var has no index"),
    "nested key": (lambda f: f.move("obsm/m", "obsm/a/b"), "obsm/a is a group without encoding-type"),
    "uns without encoding": (lambda f: f["uns/d/y/z"].attrs.__delitem__("encoding-type"), "uns/d/y/z has no encoding-type"),
}


@pytest.mark.parametrize("case", CASES)
def test_damage_is_found_and_named(path, case):
    change, message = CASES[case]
    with h5py.File(path, "r+") as f:
        change(f)
    with pytest.raises(ValueError, match=message):
        validate_h5ad_structure(path, SHAPE)


def test_wrong_shape(path):
    with pytest.raises(ValueError, match="obs/_index has 12 entries, expected 11"):
        validate_h5ad_structure(path, (11, 8))

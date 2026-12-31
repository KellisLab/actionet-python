"""Sparse matrices that a rewrite writes can be extended where their source can.

AnnData writes ``data``, ``indices`` and ``indptr`` with an unlimited first dimension, so that
``ad.io.sparse_dataset(group).append(...)`` works on its files. A rewrite keeps that under every engine.
A copy or a normalization keeps a fixed size where the source has one. A subset whose number of values
is known only once it is written may grow, so its ``data`` and ``indices`` can be unlimited either way.
"""

from __future__ import annotations

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import actionet as an

N, M = 40, 30
ROWS, COLS = np.arange(0, N, 2)[::-1], np.arange(0, M, 3)

OPERATIONS = {
    "subset": lambda a, path: an.subset_anndata(a, ROWS, COLS),
    "subset_rows": lambda a, path: an.subset_anndata(a, ROWS, None),
    "subset_to_file": lambda a, path: an.subset_anndata(a, ROWS, COLS, inplace=False, output_file=path),
    "compact": lambda a, path: an.checkpoint_backed(a, compact=True),
    "normalize": lambda a, path: an.normalize_anndata(a),
    "normalize_to_layer": lambda a, path: an.normalize_anndata(a, layer_added="norm"),
    "decompress": lambda a, path: an.decompress_backed_storage(a, verbose=False),
}


def _write(path, fmt: str, fixed_x: bool) -> str:
    """An AnnData file with gzip; with ``fixed_x`` its ``X`` is stored again in datasets of a fixed size."""
    rng = np.random.default_rng(0)
    counts = sp.random(N, M, density=0.3, format="csr", random_state=0, data_rvs=lambda k: rng.integers(1, 9, k))
    counts = counts.astype(np.float64).asformat(fmt)
    a = ad.AnnData(counts, obs=pd.DataFrame(index=[f"c{i}" for i in range(N)]),
                   var=pd.DataFrame(index=[f"g{i}" for i in range(M)]))
    a.layers["counts"] = counts.copy()
    a.obsp["net"] = sp.identity(N, format="csr")
    a.raw = a.copy()
    a.write_h5ad(path, compression="gzip")
    if fixed_x:
        with h5py.File(path, "r+") as f:
            for name in ("data", "indices", "indptr"):
                values = f["X"][name][...]
                del f["X"][name]
                f["X"].create_dataset(name, data=values, compression="gzip")
    return str(path)


def _sparse_groups(f) -> list[str]:
    found = []

    def visit(name, node):
        encoding = node.attrs.get("encoding-type", "")
        if isinstance(node, h5py.Group) and (encoding.decode() if isinstance(encoding, bytes) else encoding) in (
            "csr_matrix", "csc_matrix"):
            found.append(name)

    f.visititems(visit)
    return found


@pytest.mark.parametrize("engine", ["auto", "native", "python"])
@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("source", ["anndata", "fixed_x"])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_sparse_outputs_are_extendable_like_their_source(tmp_path, monkeypatch, fmt, source, operation, engine):
    monkeypatch.setenv("ACTIONET_BACKED_IO_ENGINE", engine)
    path = _write(tmp_path / "a.h5ad", fmt, fixed_x=source == "fixed_x")
    adata = ad.read_h5ad(path, backed="r+")
    new = OPERATIONS[operation](adata, str(tmp_path / "new.h5ad"))
    adata.file.close()
    if new is not None:
        new.file.close()
        path = new.filename
    # Matrices that come from X: X itself, and a layer that a normalization adds.
    from_x = {"X", "layers/norm"}
    subset = operation.startswith("subset")
    with h5py.File(path, "r+") as f:
        groups = _sparse_groups(f)
        assert {"X", "layers/counts", "obsp/net", "raw/X"} <= set(groups)
        for group in groups:
            for name in ("data", "indices", "indptr"):
                dataset = f[group][name]
                if source == "fixed_x" and group in from_x:
                    if not (subset and name in ("data", "indices")):
                        assert dataset.maxshape == dataset.shape, f"{group}/{name}"
                else:
                    assert dataset.maxshape == (None,), f"{group}/{name}"
        if source == "anndata":
            X = ad.io.sparse_dataset(f["X"])
            n_obs, n_vars = X.shape
            before = X.to_memory()
            extra = sp.csr_matrix(np.eye(2, n_vars)) if X.format == "csr" else sp.csc_matrix(np.eye(n_obs, 2))
            X.append(extra)
            stacked = sp.vstack([before, extra]) if X.format == "csr" else sp.hstack([before, extra])
            np.testing.assert_array_equal(X.to_memory().toarray(), stacked.toarray())


@pytest.mark.parametrize("extendable", [True, False])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_python_writer_keeps_values_and_extendability(tmp_path, fmt, extendable):
    """The Python writer's output equals the selection, and is unlimited at least where its source is."""
    from actionet.io import python_writers

    matrix = sp.random(N, M, density=0.3, format="csr", random_state=0)
    matrix.data[::7] = 0.0  # stored zeros stay
    source = matrix.asformat(fmt)
    with h5py.File(tmp_path / "in.h5", "w") as f:
        if extendable:
            ad.io.write_elem(f, "X", source)
        else:
            group = f.create_group("X")
            group.attrs.update({"encoding-type": f"{fmt}_matrix", "encoding-version": "0.1.0", "shape": source.shape})
            for name in ("data", "indices", "indptr"):
                group[name] = getattr(source, name)
    rng = np.random.default_rng(1)
    selections = [(np.arange(N), None), (rng.permutation(N)[:15], None), (np.array([3, 3, 1, 39]), rng.permutation(M)[:12]),
                  (np.arange(N), np.array([5, 5, 0, 29])), (np.arange(10), np.array([], dtype=np.int64))]
    with h5py.File(tmp_path / "in.h5", "r") as f:
        for rows, cols in selections:
            with h5py.File(tmp_path / "out.h5", "w") as out:
                python_writers._write_sparse_subsetted(out, "Y", ad.io.sparse_dataset(f["X"]), rows, cols, 7)
                expected = matrix[rows][:, slice(None) if cols is None else cols]
                written = ad.io.read_elem(out["Y"])
                np.testing.assert_array_equal(written.toarray(), expected.toarray())
                assert written.nnz == expected.nnz
                if extendable:
                    for name in ("data", "indices", "indptr"):
                        assert out["Y"][name].maxshape == (None,), name
                else:
                    assert out["Y"]["indptr"].maxshape == out["Y"]["indptr"].shape

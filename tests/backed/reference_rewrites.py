"""Hashes of rewritten H5AD files, to compare two builds dataset by dataset.

Writes small ``.h5ad`` fixtures (and optionally uses a large file), runs the native
transfers and the public operations that rewrite a file, and stores, for every dataset
of each output, one hash of its values and one of its layout (dtype, shape, chunks,
filters, attributes).

    python tests/backed/reference_rewrites.py --write base.json
    python tests/backed/reference_rewrites.py --compare base.json
    python tests/backed/reference_rewrites.py --compare base.json --large data/.../scale_subset_25k.h5ad

There is no reference file in the repository: write one with the build before a change
and compare the build after it, on the same machine (``normalize`` uses the ``log1p``
of the C library). The script imports nothing from the tests, so a copy of it can run
with another build.

``--only native`` runs the transfers of ``_core`` alone: subsets and copies of one
matrix. ``--only object`` runs ``subset_anndata``, ``checkpoint_backed(compact=True)``,
``normalize_anndata`` and ``decompress_backed_storage`` on whole objects.
``--threads`` and ``--buffers`` repeat the native part for several thread counts and
batch budgets (bytes); no hash depends on them, so they share their keys and a
difference between two of them is an error of its own.

``--compare`` prints the differences by operation, by kind (values or layout) and by
the part of the file (``X``, ``raw``, or the rest), and exits with 1 when the values or
the layout of ``X`` or ``raw/X`` differ. Differences elsewhere are listed; they are an
error with ``--strict``.

Used by the core-cleanup P9 gates (plans/core_cleanup/P9_IMPLEMENTATION_PLAN.md).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import warnings
from collections import defaultdict

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

import actionet as an
import actionet._core as _core

SHAPE = (1200, 700)
DENSITY = 0.08


# --------------------------------------------------------------------------- hashes


def _attrs(node) -> list:
    out = []
    for key in sorted(node.attrs):
        value = node.attrs[key]
        value = value.tolist() if hasattr(value, "tolist") else value
        out.append((key, value.decode() if isinstance(value, bytes) else value))
    return out


def _layout(ds) -> str:
    plist = ds.id.get_create_plist()
    filters = [plist.get_filter(i)[0::2] for i in range(plist.get_nfilters())]
    return repr((str(ds.dtype), ds.shape, ds.maxshape, ds.chunks, filters, _attrs(ds)))


def _values(ds) -> str:
    h = hashlib.sha256()
    if ds.shape is None:
        return "null"
    if h5py.check_string_dtype(ds.dtype) is not None:
        h.update(json.dumps(np.asarray(ds.asstr()[()]).tolist()).encode())
    elif ds.ndim == 0:
        h.update(np.asarray(ds[()]).tobytes())
    else:
        step = max(1, (1 << 24) // max(1, int(np.prod(ds.shape[1:]))))
        for start in range(0, ds.shape[0], step):
            h.update(np.ascontiguousarray(ds[start:start + step]).tobytes())
    return h.hexdigest()


def digest_file(path) -> dict[str, str]:
    """``{"<object>|values": hash, "<object>|layout": hash}`` for every object of a file."""
    out = {}

    def visit(name, node):
        if isinstance(node, h5py.Dataset):
            out[f"{name}|values"] = _values(node)
            out[f"{name}|layout"] = hashlib.sha256(_layout(node).encode()).hexdigest()
        else:
            out[f"{name}|layout"] = hashlib.sha256(repr(_attrs(node)).encode()).hexdigest()

    with h5py.File(path, "r") as f:
        out["/|layout"] = hashlib.sha256(repr(_attrs(f)).encode()).hexdigest()
        f.visititems(visit)
    return out


# --------------------------------------------------------------------------- fixtures


def _counts(rng) -> sp.csr_matrix:
    X = sp.random(*SHAPE, density=DENSITY, random_state=rng, format="csr", dtype=np.float64)
    X.data = np.ceil(X.data * 40.0)
    X = sp.csr_matrix(X.multiply(rng.random((SHAPE[0], 1)) > 0.05))  # some empty rows and columns
    X = sp.csr_matrix(X.multiply(rng.random((1, SHAPE[1])) > 0.05))
    X.eliminate_zeros()
    X.sort_indices()
    return X


def _replace(group, name, values, **kwargs):
    attrs = _attrs(group[name])
    del group[name]
    ds = group.create_dataset(name, data=values, **kwargs)
    for key, value in attrs:
        ds.attrs[key] = value


def _with_duplicates(X):
    """The same matrix with every third stored value split into two entries of the same column."""
    indptr, indices, data = [0], [], []
    for r in range(X.shape[0]):
        idx, val = X.indices[X.indptr[r]:X.indptr[r + 1]], X.data[X.indptr[r]:X.indptr[r + 1]]
        times = np.where(np.arange(idx.size) % 3 == 0, 2, 1)
        indices.append(np.repeat(idx, times))
        data.append(np.repeat(val / times, times))
        indptr.append(indptr[-1] + int(times.sum()))
    return np.concatenate(data), np.concatenate(indices), np.asarray(indptr)


def make_fixtures(workdir) -> dict[str, str]:
    rng = np.random.default_rng(20261231)
    counts = _counts(rng)
    n, m = SHAPE
    out = {}

    def add(name, X, *, change=None, extras=False, **write):
        path = os.path.join(workdir, f"{name}.h5ad")
        out[name] = path
        if os.path.exists(path):
            return
        side = np.random.default_rng(5)
        a = ad.AnnData(
            X=X,
            obs=pd.DataFrame({"group": pd.Categorical(np.where(np.arange(n) % 3 == 0, "a", "b"), categories=["a", "b", "z"]),
                              "score": side.random(n), "name": [f"n{i % 17}" for i in range(n)]},
                             index=[f"c{i}" for i in range(n)]),
            var=pd.DataFrame({"gc": side.random(m)}, index=[f"g{i}" for i in range(m)]),
        )
        a.obsm["pca"] = side.standard_normal((n, 5))
        a.varm["load"] = side.standard_normal((m, 5)).astype(np.float32)
        a.obsp["net"] = sp.random(n, n, density=0.01, format="csr", random_state=1)
        a.uns["params"] = {"k": 3, "name": "x", "weights": np.arange(4.0)}
        if extras:
            a.raw = a[:, : m - 50].copy()
            a.layers["scaled"] = sp.csr_matrix(counts * 0.5)
        a.write_h5ad(path, **write)
        if change is not None:
            with h5py.File(path, "r+") as f:
                change(f["X"])

    def as_type(dtype):
        Y = counts.copy()
        Y.data = Y.data.astype(dtype)
        return Y

    def wide(g):
        for name in ("indices", "indptr"):
            _replace(g, name, g[name][:].astype(np.int64))

    def chunked(g):
        for name in ("data", "indices"):
            _replace(g, name, g[name][:], chunks=(997,), maxshape=(None,))

    def gzipped(g):
        for name in ("data", "indices"):
            _replace(g, name, g[name][:], chunks=(1024,), compression="gzip", compression_opts=4, shuffle=True)

    def duplicated(g):
        data, indices, indptr = _with_duplicates(counts)
        for name, values in (("data", data), ("indices", indices.astype(np.int32)), ("indptr", indptr.astype(np.int32))):
            _replace(g, name, values)

    dense = counts.toarray().astype(np.float32)
    add("csr_f64", counts, extras=True)
    add("csc_f64", sp.csc_matrix(counts), extras=True)
    add("csr_f32_i64", as_type(np.float32), change=wide)
    add("csc_i32", sp.csc_matrix(as_type(np.int32)))
    add("csr_i64_chunked", as_type(np.int64), change=chunked)
    add("csr_gzip", counts, change=gzipped)
    add("csc_gzip", sp.csc_matrix(counts), change=gzipped)
    add("csr_all_gzip", counts, extras=True, compression="gzip")
    add("csr_duplicates", counts, change=duplicated)
    add("dense_f32", dense)
    add("dense_f64_gzip", dense.astype(np.float64), compression="gzip")
    return out


def selectors(n, m, seed=3) -> dict[str, tuple]:
    """``{name: (rows, columns)}``; ``None`` selects the whole axis."""
    rng = np.random.default_rng(seed)
    rows, cols = np.sort(rng.choice(n, n // 2, replace=False)), np.sort(rng.choice(m, m // 2, replace=False))
    few = np.sort(rng.choice(n, max(1, n // 100), replace=False))
    return {
        "rows": (rows, None),
        "rows_few": (few, None),
        "rows_all_but_one": (np.delete(np.arange(n), n // 3), None),
        "rows_reversed": (rows[::-1].copy(), None),
        "rows_shuffled": (rng.permutation(rows), None),
        "rows_duplicates": (np.sort(np.concatenate([rows, rng.choice(rows, max(1, rows.size // 50))])), None),
        "rows_shuffled_duplicates": (rng.choice(n, n, replace=True), None),
        "rows_one_repeated": (np.full(50, n // 2), None),
        "cols": (None, cols),
        "cols_reversed": (None, cols[::-1].copy()),
        "cols_duplicates": (None, rng.choice(m, m, replace=True)),
        "both": (rows, cols),
        "both_shuffled": (rng.permutation(rows), rng.permutation(cols)),
        "both_duplicates": (rng.choice(n, n // 2, replace=True), rng.choice(m, m // 2, replace=True)),
        "identity": (None, None),
    }


# --------------------------------------------------------------------------- cases


class Results(dict):
    """Hashes by key; a key that is written twice must get the same hashes."""

    conflicts: list[str]

    def __init__(self):
        super().__init__()
        self.conflicts = []

    def add(self, key, hashes):
        for name, value in hashes.items():
            full = f"{key}|{name}"
            if self.setdefault(full, value) != value:
                self.conflicts.append(full)


def _openmp_threads(count):
    if count == 0:
        return contextlib.nullcontext()
    from threadpoolctl import threadpool_limits

    return threadpool_limits(limits=count, user_api="openmp")


def run_native(files, results, workdir, *, threads, buffers):
    target = os.path.join(workdir, "native.h5")
    for name, path in files.items():
        with h5py.File(path, "r") as f:
            X = f["X"]
            n, m = (int(v) for v in (X.attrs["shape"] if isinstance(X, h5py.Group) else X.shape))
        cases = dict(selectors(n, m))
        cases["none"] = (np.empty(0, dtype=np.int64), None)
        for count in threads:
            for buffer in buffers:
                for sel, (rows, cols) in cases.items():
                    h5py.File(target, "w").close()
                    with _openmp_threads(count):
                        _core.h5ad_subset_matrix(
                            path, "/X", target, "/X",
                            np.arange(n) if rows is None else rows.astype(np.int64),
                            np.arange(m) if cols is None else cols.astype(np.int64),
                            max_buffer_bytes=buffer, gap_merge_bytes=65536, max_rows_per_batch=16384,
                            preserve_layout=True, collect_span_stats=False,
                        )
                    results.add(f"native|{name}|{sel}", digest_file(target))
                for preserve in (True, False):
                    h5py.File(target, "w").close()
                    with _openmp_threads(count):
                        _core.h5ad_copy_matrix(path, "/X", target, "/X", max_buffer_bytes=buffer,
                                               max_rows_per_batch=16384, preserve_layout=preserve, collect_span_stats=False)
                    results.add(f"native|{name}|copy_{'preserve' if preserve else 'plain'}", digest_file(target))


def run_object(files, results, workdir, *, names=None):
    work, target = os.path.join(workdir, "work.h5ad"), os.path.join(workdir, "out.h5ad")
    for name, path in files.items():
        def fresh():
            shutil.copyfile(path, work)
            return ad.read_h5ad(work, backed="r+")

        with h5py.File(path, "r") as f:
            n, m = (int(v) for v in (f["X"].attrs["shape"] if isinstance(f["X"], h5py.Group) else f["X"].shape))
        for sel, (rows, cols) in selectors(n, m).items():
            if names is not None and sel not in names:
                continue
            if sel == "identity":
                continue
            a = ad.read_h5ad(path, backed="r")
            try:
                an.subset_anndata(a, rows, cols, inplace=False, output_file=target).file.close()
            except Exception as error:
                results.add(f"subset_file|{name}|{sel}", {"error": type(error).__name__})
                continue
            finally:
                a.file.close()
            results.add(f"subset_file|{name}|{sel}", digest_file(target))
            if sel in ("rows", "both", "both_shuffled"):
                a = fresh()
                an.subset_anndata(a, rows, cols, inplace=True)
                a.file.close()
                results.add(f"subset_inplace|{name}|{sel}", digest_file(work))
        def in_place(key, operation, *args, **kwargs):
            a = fresh()
            try:
                operation(a, *args, **kwargs)
            except Exception as error:  # an operation that an engine does not support is a result too
                results.add(key, {"error": type(error).__name__})
            else:
                a.file.close()
                results.add(key, digest_file(work))
            finally:
                a.file.close()

        a = fresh()
        view = a[np.arange(0, n, 2), :]
        an.materialize_backed(view, target)
        view.file.close()
        a.file.close()
        results.add(f"materialize|{name}|every_second", digest_file(target))

        in_place(f"checkpoint|{name}|compact", an.checkpoint_backed, compact=True)
        for scope in ("matrix", "file"):
            in_place(f"decompress|{name}|{scope}", an.decompress_backed_storage, scope=scope, verbose=False)
        for label, kwargs in {
            "X": {}, "layer_added": {"layer_added": "norm"},
            "X_f64_base2": {"dtype_out": "float64", "log_base": 2.0},
            **({"of_layer": {"layer": "scaled", "layer_added": "norm"}} if name in ("csr_f64", "csc_f64") else {}),
        }.items():
            in_place(f"normalize|{name}|{label}", an.normalize_anndata, **kwargs)
    for leftover in (work, target):
        if os.path.exists(leftover):
            os.unlink(leftover)


# --------------------------------------------------------------------------- comparison


def compare(new, ref, *, strict) -> bool:
    different = sorted(k for k in new if k in ref and new[k] != ref[k])
    missing, added = sorted(k for k in ref if k not in new), sorted(k for k in new if k not in ref)
    print(f"{len(new)} hashes, {len(new) - len(added)} with a reference, {len(different)} differ, "
          f"{len(missing)} missing, {len(added)} without a reference")
    groups = defaultdict(list)
    for how, keys in (("differ", different), ("missing", missing), ("new", added)):
        for key in keys:
            operation, _, _, obj, kind = (key + "|").split("|")[:5]
            top = obj.split("/")[0] or "/"
            part = "X" if top == "X" or obj.startswith("raw/X") else top
            groups[(part, kind, how, operation)].append(key)
    core = False
    for (part, kind, how, operation), keys in sorted(groups.items()):
        print(f"  {part:7s} {kind:7s} {how:8s} {operation:15s} {len(keys):5d}, e.g. {keys[0]}")
        core = core or (part == "X" and how == "differ")
    return core or len(added) == len(new) or (strict and bool(different or missing or added))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", help="store the hashes in this JSON file")
    parser.add_argument("--compare", help="compare the hashes with this JSON file")
    parser.add_argument("--only", choices=("native", "object"), help="run one part")
    parser.add_argument("--large", help="also run the native part and three subsets on this .h5ad file")
    parser.add_argument("--workdir", help="directory for the fixtures and outputs (default: a temporary directory)")
    parser.add_argument("--threads", default="0", help="OpenMP threads of the native part, comma-separated (0: all)")
    parser.add_argument("--buffers", default=str(128 << 20), help="batch budgets of the native part in bytes, comma-separated")
    parser.add_argument("--strict", action="store_true", help="fail on any difference, and on missing or new keys")
    args = parser.parse_args()
    threads, buffers = ([int(v) for v in text.split(",")] for text in (args.threads, args.buffers))
    warnings.simplefilter("ignore")
    results, start = Results(), time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        workdir = args.workdir or tmp
        os.makedirs(workdir, exist_ok=True)
        files = make_fixtures(workdir)
        if args.only != "object":
            run_native(files, results, workdir, threads=threads, buffers=buffers)
        if args.only != "native":
            run_object(files, results, workdir)
        if args.large:
            large = {"large:" + os.path.basename(args.large): args.large}
            if args.only != "object":
                run_native(large, results, workdir, threads=threads[:1], buffers=buffers[:1])
            if args.only != "native":
                run_object(large, results, workdir, names=("rows", "cols", "rows_shuffled"))
    print(f"{len(results)} hashes in {time.perf_counter() - start:.0f} s")
    failed = bool(results.conflicts)
    if failed:
        print(f"{len(results.conflicts)} depend on the threads or the budget, e.g. {results.conflicts[0]}")
    if args.write:
        with open(args.write, "w") as f:
            json.dump(results, f, indent=0, sort_keys=True)
    if args.compare:
        with open(args.compare) as f:
            failed = compare(results, json.load(f), strict=args.strict) or failed
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

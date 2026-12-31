"""Hashes of backed-operator results, to compare two builds bit for bit.

Writes small CSR, CSC and dense ``.h5ad`` fixtures (and optionally uses a large
file), runs every operator method over several chunk sizes, thread counts and
block widths, and stores the SHA-256 of each result.

    python tests/backed/reference_products.py --write base.json
    python tests/backed/reference_products.py --compare base.json
    python tests/backed/reference_products.py --compare base.json --large /data/.../scale_subset_25k.h5ad

The script imports nothing from the tests, so a copy of it can run with another
build. Builds in which the test hooks are not yet in ``_core._debug`` need the
script of their own commit.

**References.** There is no reference file in the repository: write one with the
build before a change and compare the build after it, on the same machine and
with the same thread settings. The hashes belong to the machine: dense products
run in BLAS, whose result depends on the library, on the CPU and on its thread
count (``OPENBLAS_NUM_THREADS``, ``OMP_NUM_THREADS``), the solves use BLAS and
LAPACK too, and the transforms use the ``log1p`` of the C library. ``--memory`` needs no reference:
it checks every untransformed product against the in-memory kernels of the same
build, sparse ones bit for bit::

    python tests/backed/reference_products.py --memory

``--compare`` prints how many cases have a reference and those that differ,
grouped by kind. It exits with 1 when a hash differs, or when no case has a
reference (a file of another script or of other options compares nothing). Keys
that are missing on one side are listed but are not an error (``--strict-keys``
makes them one).

``--resident`` creates every operator with resident mode forced on (the sparse
operators keep their decoded blocks; dense ones ignore it). The hashes must be
those of the streaming run:

    python tests/backed/reference_products.py --resident --compare base.json

``--fuse-normal on|off`` creates every operator with that ``fuse_normal`` option
(``default`` leaves the default of the core, which is on). With the option on,
Halko runs its fused variant on CSR files that have at least as many rows as
columns (the small CSR fixtures: 3000 x 2000), so their ``svd_halko`` hashes
differ from those of an unfused run, in the last digits of the results. Every
other hash is the same, and so is every hash of a CSR file with fewer rows than
columns (``scale_subset_25k``: 25,000 x 31,728), of a CSC file and of a dense
file. With ``off``, every hash is that of an unfused run:

    python tests/backed/reference_products.py --fuse-normal off --compare unfused.json
    python tests/backed/reference_products.py --compare fused.json

``--prefetch on|off`` creates every operator with that ``prefetch`` option. No
hash depends on it, with and without ``--resident``.

Used by the core-cleanup P8 gates (plans/core_cleanup/P8_IMPLEMENTATION_PLAN.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from collections import defaultdict

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

import actionet._core as _core

SMALL_SHAPE = (3000, 2000)
SMALL_DENSITY = 0.05
DENSE_SHAPE = (600, 400)
WIDTHS = (1, 8, 40)
SMALL_CHUNKS = (1, 137, 100_000)
LARGE_CHUNKS = (1000, 8192)
THREADS = (1, 8, 48)


def digest(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        if sp.issparse(a):
            c = sp.csc_matrix(a)
            c.sort_indices()
            parts = (np.asarray(c.shape, dtype=np.int64), c.indptr.astype(np.int64),
                     c.indices.astype(np.int64), np.asarray(c.data, dtype=np.float64))
        else:
            arr = np.ascontiguousarray(a)
            parts = (np.asarray(arr.shape, dtype=np.int64), arr)
            h.update(str(arr.dtype).encode())
        for p in parts:
            h.update(np.ascontiguousarray(p).tobytes())
    return h.hexdigest()


def _write(path, X):
    n_obs, n_var = X.shape
    obs = pd.DataFrame(index=[f"c{i}" for i in range(n_obs)])
    var = pd.DataFrame(index=[f"g{i}" for i in range(n_var)])
    ad.AnnData(X=X, obs=obs, var=var).write_h5ad(path)


def _retype(path, *, indices=None, data=None):
    """Rewrite the index or value datasets of a sparse /X with another dtype."""
    with h5py.File(path, "r+") as f:
        g = f["X"]
        if indices is not None:
            for name in ("indices", "indptr"):
                values = g[name][:].astype(indices)
                del g[name]
                g.create_dataset(name, data=values)
        if data is not None:
            values = g["data"][:].astype(data)
            del g["data"]
            g.create_dataset("data", data=values)


def make_fixtures(workdir):
    """Return {name: (path, in-memory matrix in float64)}."""
    rng = np.random.default_rng(20261229)
    counts = sp.random(*SMALL_SHAPE, density=SMALL_DENSITY, random_state=rng, format="csr", dtype=np.float64)
    counts.data = np.ceil(counts.data * 9.0)
    # Leave some rows and columns empty.
    counts = sp.csr_matrix(counts.multiply(rng.random((SMALL_SHAPE[0], 1)) > 0.02))
    counts = sp.csr_matrix(counts.multiply(rng.random((1, SMALL_SHAPE[1])) > 0.02))
    counts.eliminate_zeros()
    counts.sort_indices()
    real = counts.copy()
    real.data = real.data + rng.random(real.nnz)

    dense = rng.random(DENSE_SHAPE) * 4.0
    dense[rng.random(DENSE_SHAPE) > 0.3] = 0.0

    out = {}

    def add(name, X, **retype):
        path = os.path.join(workdir, f"{name}.h5ad")
        if not os.path.exists(path):
            _write(path, X)
            if retype:
                _retype(path, **retype)
        memory = X if not sp.issparse(X) else X.astype(np.float64)
        if retype.get("data") == "float32":
            memory = memory.copy()
            memory.data = memory.data.astype(np.float32).astype(np.float64)
        out[name] = (path, memory)

    add("csr_f64", real)
    add("csc_f64", sp.csc_matrix(real))
    add("csr_i64idx", real, indices="int64")
    add("csr_f32", real, data="float32")
    add("csc_f32", sp.csc_matrix(real), data="float32")
    add("csr_int", counts, data="int32")
    add("dense_f64", dense)
    add("dense_f32", dense.astype(np.float32))
    return out


def transforms(n_obs, rng):
    scale = 0.5 + rng.random(n_obs)
    return {
        "raw": {},
        "lognorm": {"row_scale_factors": scale, "apply_log1p": True, "log_scale": 1.0 / np.log(2.0)},
        "scaled": {"row_scale_factors": scale},
    }


# Budget of ``--resident``: larger than any matrix, so every sparse operator keeps its blocks.
RESIDENT_KEEP = 2**64 - 1


def run_cases(name, path, memory, *, chunks, threads, widths, heavy, check_memory, results, mismatches,
              resident=False, fuse_normal=None, prefetch=None):
    n_obs, n_var = memory.shape
    is_sparse = sp.issparse(memory)
    rng = np.random.default_rng(7)
    blocks_fwd = {q: np.asfortranarray(rng.standard_normal((n_var, q))) for q in widths}
    blocks_t = {q: np.asfortranarray(rng.standard_normal((n_obs, q))) for q in widths}
    labels = np.stack([rng.integers(-1, 5, n_obs), rng.integers(0, 3, n_obs)], axis=1).astype(np.int64)
    levels = [5, 3]
    spec_labels = (rng.integers(0, 4, n_obs) + 1).astype(np.int32)
    H = rng.random((n_obs, 4))
    cols = np.array([5, 0, n_var - 1, 5, 17, 3], dtype=np.int64)
    cols_many = rng.choice(n_var, size=min(200, n_var), replace=False).astype(np.int64)
    rows = rng.choice(n_obs, size=n_obs // 3, replace=False).astype(np.int64)
    tf = transforms(n_obs, np.random.default_rng(11))

    for tname, targs in tf.items():
        for chunk in chunks:
            for nt in threads:
                op = _core.create_backed_operator(file_path=path, group_path="/X", chunk_size=int(chunk),
                                                  n_threads=int(nt),
                                                  resident_budget_bytes=RESIDENT_KEEP if resident else 0,
                                                  **({} if fuse_normal is None else {"fuse_normal": fuse_normal}),
                                                  **({} if prefetch is None else {"prefetch": prefetch}),
                                                  **targs)
                if prefetch and is_sparse:
                    _core._debug.set_backed_prefetch_min_bytes(op, 0)  # the fixtures' blocks are small
                key = f"{name}|{tname}|chunk={chunk}|threads={nt}"
                if resident and is_sparse and not op.resident_capable:
                    mismatches.append(f"{key}: the operator is not resident")
                # A sparse operator on a CSR file with rows >= columns fuses, unless the option is off.
                option_on = _core.BACKED_FUSE_NORMAL_DEFAULT if fuse_normal is None else fuse_normal
                if op.normal_matmat_is_fused != (option_on and bool(getattr(op, "is_csr", False)) and n_obs >= n_var):
                    mismatches.append(f"{key}: normal_matmat_is_fused is {op.normal_matmat_is_fused} "
                                      f"with fuse_normal={fuse_normal}")
                try:
                    for q in widths:
                        Y = _core._debug.operator_product(op, blocks_fwd[q], "forward")
                        results[f"{key}|forward|q={q}"] = digest(Y)
                        Z = _core._debug.operator_product(op, blocks_t[q], "transpose")
                        results[f"{key}|transpose|q={q}"] = digest(Z)
                        if check_memory and tname == "raw":
                            Ym = _core._debug.operator_product(memory, blocks_fwd[q], "forward")
                            Zm = _core._debug.operator_product(memory, blocks_t[q], "transpose")
                            if is_sparse and not (np.array_equal(Y, Ym) and np.array_equal(Z, Zm)):
                                mismatches.append(f"{key}|q={q}: backed product differs from the in-memory kernel")
                            if not is_sparse and not (np.allclose(Y, Ym, rtol=1e-12, atol=1e-12)
                                                      and np.allclose(Z, Zm, rtol=1e-12, atol=1e-12)):
                                mismatches.append(f"{key}|q={q}: backed dense product differs from memory")
                    G = _core.design_product(op, labels=labels, n_levels=levels)
                    results[f"{key}|indicator"] = digest(G)
                    if check_memory and tname == "raw" and is_sparse:
                        Gm = _core.design_product(memory, labels=labels, n_levels=levels)
                        if not np.array_equal(G, Gm):
                            mismatches.append(f"{key}: backed indicator product differs from the in-memory kernel")
                    results[f"{key}|rowstats"] = digest(*_core._debug.backed_row_stats(op))
                    results[f"{key}|take_dense"] = digest(_core.backed_take_columns(op, cols))
                    results[f"{key}|take_dense_rows"] = digest(_core.backed_take_columns(op, cols_many, row_indices=rows))
                    results[f"{key}|take_sparse"] = digest(_core.backed_take_columns(op, cols_many, prefer_sparse=True))
                    results[f"{key}|take_sparse_rows"] = digest(
                        _core.backed_take_columns(op, cols, row_indices=rows, prefer_sparse=True))
                    if heavy and chunk > 1:
                        if is_sparse:
                            a = _core.compute_feature_specificity_backed_operator(op, spec_labels, int(nt))
                            b = _core.archetype_feature_specificity_backed_operator(op, H, int(nt))
                        else:
                            a = _core.compute_feature_specificity_backed_dense_operator(op, spec_labels, int(nt))
                            b = _core.archetype_feature_specificity_backed_dense_operator(op, H, int(nt))
                        results[f"{key}|specificity_labels"] = digest(*[a[k] for k in sorted(a)])
                        results[f"{key}|specificity_archetypes"] = digest(*[b[k] for k in sorted(b)])
                        for alg, alg_name in ((0, "lanczos"), (1, "halko")):
                            s = _core.run_svd(op, k=10, seed=0, algorithm=alg, verbose=False)
                            results[f"{key}|svd_{alg_name}"] = digest(s["u"], s["d"], s["v"])
                finally:
                    _core.close_backed_operator(op)


def compare(new, ref, strict_keys):
    different = sorted(k for k in new if k in ref and new[k] != ref[k])
    missing = sorted(k for k in ref if k not in new)
    added = sorted(k for k in new if k not in ref)
    by_kind = defaultdict(list)
    for k in different:
        parts = k.split("|")
        by_kind[(parts[1], parts[4])].append(k)
    matched = len(new) - len(added)
    print(f"{len(new)} cases, {matched} with a reference, {len(different)} differ, {len(missing)} missing, "
          f"{len(added)} without a reference")
    if matched == 0:
        print("  nothing was compared: no case of this run is in the reference file")
    for (tname, kind), keys in sorted(by_kind.items()):
        print(f"  {tname:8s} {kind:24s} {len(keys):4d} differ, e.g. {keys[0]}")
    if missing:
        print(f"  missing, e.g. {missing[0]}")
    return matched == 0 or bool(different) or (strict_keys and bool(missing or added))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", help="store the hashes in this JSON file")
    parser.add_argument("--compare", help="compare the hashes with this JSON file")
    parser.add_argument("--workdir", help="directory for the fixtures (default: a temporary directory)")
    parser.add_argument("--large", help="also run this sparse .h5ad file (products and takes only)")
    parser.add_argument("--memory", action="store_true", help="check untransformed products against the in-memory kernels")
    parser.add_argument("--threads", default=",".join(map(str, THREADS)))
    parser.add_argument("--strict-keys", action="store_true")
    parser.add_argument("--resident", action="store_true",
                        help="create every operator with resident mode on (kept decoded blocks)")
    parser.add_argument("--fuse-normal", choices=("default", "on", "off"), default="default",
                        help="the fuse_normal option of every operator (default: that of the core, on); "
                             "with 'off' the svd_halko hashes of CSR files with rows >= columns are those of "
                             "an unfused run")
    parser.add_argument("--prefetch", choices=("default", "on", "off"), default="default",
                        help="the prefetch option of every operator; 'on' reads every block ahead, however small. "
                             "No hash depends on it")
    args = parser.parse_args()
    threads = tuple(int(t) for t in args.threads.split(","))
    fuse_normal = {"default": None, "on": True, "off": False}[args.fuse_normal]
    prefetch = {"default": None, "on": True, "off": False}[args.prefetch]

    results: dict[str, str] = {}
    mismatches: list[str] = []
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        workdir = args.workdir or tmp
        os.makedirs(workdir, exist_ok=True)
        for name, (path, memory) in make_fixtures(workdir).items():
            run_cases(name, path, memory, chunks=SMALL_CHUNKS, threads=threads, widths=WIDTHS, heavy=True,
                      check_memory=args.memory, results=results, mismatches=mismatches, resident=args.resident,
                      fuse_normal=fuse_normal, prefetch=prefetch)
        if args.large:
            with h5py.File(args.large, "r") as f:
                g = f["X"]
                shape = tuple(int(v) for v in g.attrs["shape"])
                fmt = sp.csr_matrix if g.attrs["encoding-type"] == "csr_matrix" else sp.csc_matrix
                memory = fmt((g["data"][:].astype(np.float64), g["indices"][:], g["indptr"][:]), shape=shape)
            run_cases("large:" + os.path.basename(args.large), args.large, memory, chunks=LARGE_CHUNKS,
                      threads=threads, widths=WIDTHS, heavy=False, check_memory=args.memory, results=results,
                      mismatches=mismatches, resident=args.resident, fuse_normal=fuse_normal, prefetch=prefetch)
    mode = "resident" if args.resident else "streaming"
    print(f"{len(results)} cases in {time.perf_counter() - start:.0f} s ({mode}, fuse_normal={args.fuse_normal}, "
          f"prefetch={args.prefetch})")

    failed = False
    if mismatches:
        failed = True
        print(f"{len(mismatches)} checks failed (products against the in-memory kernels, resident operators, "
              f"fused flags), e.g. {mismatches[0]}")
    if args.write:
        with open(args.write, "w") as f:
            json.dump(results, f, indent=0, sort_keys=True)
    if args.compare:
        with open(args.compare) as f:
            failed = compare(results, json.load(f), args.strict_keys) or failed
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

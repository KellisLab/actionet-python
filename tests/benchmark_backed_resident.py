"""Resident mode of backed solves: wall time, peak memory, and the cost of single passes.

Six commands, each for one ``.h5ad`` file with a sparse ``/X``:

``solve``
    One solve in this process, with ``backed_resident`` on (``"auto"``) or off:
    ``run_svd`` on the stored values, or ``reduce_kernel`` on normalized values.
    Prints the wall time of the call and the peak resident memory of the
    process. Run each configuration in its own process; the peak is that of the
    whole process::

        python tests/benchmark_backed_resident.py solve FILE --kind svd --algorithm halko --threads 48 --resident on
        python tests/benchmark_backed_resident.py solve FILE --kind reduce --algorithm lanczos --threads 8 \\
            --resident off --workdir /scratch

    ``reduce_kernel`` writes its result, so it runs on a copy of the file in
    ``--workdir``. With ``--normalization persisted`` (the default) the copy is
    the one that ``prepare`` normalized, as in the ``reduce_kernel_backed`` step
    of ``tests/core_cleanup/perf_baseline.py``; with ``lazy`` it is a plain copy
    and the solve gets a lazy transform with the same parameters (its setup
    reads the matrix once, before the timed call, and raises the peak memory of
    the process by itself).

    ``--fuse on|off`` sets the ``fuse_normal`` option of the operator the solve
    opens (slice D2); ``default`` leaves the default, which is on. With the
    option on, Halko makes one pass per power iteration instead of two over a
    CSR file with at least as many cells as genes. ``off`` forces two passes.
    The row reports ``fused`` (what the operator did) and the passes.

    ``--max-iter N`` is the ``max_iter`` of the call: Halko's number of power
    iterations (0: the default, 5). ``wall_s`` is the whole call; ``solve_s`` is
    the part with the operator open, without the write of the result.

    ``--reference REF.npz`` (from ``reference``) adds the accuracy of the result:
    the largest and the mean relative error of the singular values and how many
    are more than 1% off, and for the cell side (left) and the gene side (right)

    - ``*_sine_20``: how far the leading 20 vectors stick out of the span of the
      30 reference vectors (largest sine), ``*_sine_30``: the same for all 30;
    - ``*_vector_20``: the largest angle (sine) between one of the leading 20
      vectors and its reference vector.

    The left vectors of ``reduce_kernel`` are rounded to a grid, which puts a
    floor of about 3e-3 under their sines.

``reference``
    Singular triplets of the matrix of a ``solve`` from ARPACK
    (``scipy.sparse.linalg.svds``, ``tol=1e-13``), on the matrix in memory:
    of ``FILE`` itself for ``--kind svd``, of the reduced kernel of its
    normalized copy for ``--kind reduce``. Writes ``--out`` (``.npz``), and the
    singular values as text next to it (``.sigma.txt``), for
    ``bench_lanczos_block_size`` of libactionet. A file and its CSC copy have
    the same reference::

        python tests/benchmark_backed_resident.py reference FILE --kind svd --out ref_svd.npz

``csc``
    Write a copy of the file with ``/X`` stored by column (``--out``). Needs
    about three times the size of the matrix in memory.

``prepare``
    Copy the file to ``--workdir`` and normalize the copy with
    ``normalize_anndata`` (defaults: library-size factors, natural log,
    float32), for ``solve --kind reduce``. Run once per file.

``passes``
    One product ``S' D`` of 1, 8 and 40 columns: a streamed pass, the pass that
    fills the resident store, a later pass over the store, and the in-memory
    kernel on the same matrix (``_core._debug.operator_product`` on a scipy matrix).
    The in-memory kernel takes its thread count from the OpenMP runtime, so
    ``--threads`` also sets ``OMP_NUM_THREADS`` for this process::

        python tests/benchmark_backed_resident.py passes FILE --threads 48

``budget``
    The memory state and the default resident budget of this process.

Part of core-cleanup P8, slices D1 to D3 and G (``plans/core_cleanup/RESULTS.md``).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import resource
import shutil
import statistics
import subprocess
import sys
import time

RESIDENT_KEEP = 2**64 - 1


def _peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024.0 * 1024.0) if sys.platform == "darwin" else peak / 1024.0


def _emit(row: dict, path: str | None) -> None:
    print(json.dumps(row))
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")


def _working_copy(source: str, workdir: str, prefix: str) -> str:
    """A writable copy of ``source`` in ``workdir``, made once."""
    os.makedirs(workdir, exist_ok=True)
    target = os.path.join(workdir, prefix + os.path.basename(source))
    if not os.path.exists(target):
        partial = target + ".partial"
        done = subprocess.run(["cp", "--reflink=auto", source, partial], capture_output=True)
        if done.returncode != 0:
            shutil.copyfile(source, partial)
        os.chmod(partial, 0o644)
        os.replace(partial, target)
    return target


def _normalized_copy(source: str, workdir: str) -> str:
    return os.path.join(workdir, "resident_bench_normalized_" + os.path.basename(source))


def prepare(args) -> None:
    import anndata as ad

    import actionet as an

    target = _normalized_copy(args.file, args.workdir)
    if os.path.exists(target):
        print(f"{target} exists")
        return
    staging = _working_copy(args.file, args.workdir, "resident_bench_staging_")
    adata = ad.read_h5ad(staging, backed="r+")
    start = time.perf_counter()
    an.normalize_anndata(adata)
    seconds = time.perf_counter() - start
    adata.file.close()
    os.replace(staging, target)
    print(f"{target}: normalized in {seconds:.1f} s")


def _read_matrix(path: str):
    """``/X`` of a file as a scipy matrix in the format of the file."""
    import h5py
    import scipy.sparse as sp

    with h5py.File(path, "r") as f:
        g = f["X"]
        fmt = sp.csr_matrix if g.attrs["encoding-type"] == "csr_matrix" else sp.csc_matrix
        return fmt((g["data"][:], g["indices"][:], g["indptr"][:]), shape=tuple(int(v) for v in g.attrs["shape"]))


def csc(args) -> None:
    import h5py

    if os.path.exists(args.out):
        print(f"{args.out} exists")
        return
    matrix = _read_matrix(args.file).tocsc()
    matrix.sort_indices()
    partial = args.out + ".partial"
    with h5py.File(args.file, "r") as source, h5py.File(partial, "w") as target:
        target.attrs.update(source.attrs)
        for key in source:
            if key != "X":
                source.copy(key, target)
        g = target.create_group("X")
        g.attrs.update(source["X"].attrs)
        g.attrs["encoding-type"] = "csc_matrix"
        for key in ("data", "indices", "indptr"):  # the types and chunk sizes of the source
            stored = source["X"][key]
            chunks = None if stored.chunks is None else (min(stored.chunks[0], len(getattr(matrix, key))),)
            g.create_dataset(key, data=getattr(matrix, key).astype(stored.dtype, copy=False), chunks=chunks)
    os.replace(partial, args.out)
    print(f"{args.out}: {matrix.shape[0]} x {matrix.shape[1]}, {matrix.nnz} stored values by column")


def reference(args) -> None:
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.linalg import LinearOperator, svds

    path = args.file if args.kind == "svd" else _normalized_copy(args.file, args.workdir)
    S = _read_matrix(path).tocsr().astype(np.float64)
    St = sp.csr_matrix(S.T)
    if args.kind == "svd":
        A = C = np.zeros((S.shape[1], 0))
    else:
        # The kernel is S (I + C A'), with A = [a1, 1] and C from A as in historyFilter of libactionet.
        mean = np.asarray(S.sum(axis=0)).ravel()
        A = np.column_stack([mean / np.linalg.norm(mean), np.ones(S.shape[1])])
        C = -A.copy()
        C[:, 1] = A[:, 0].mean() * A[:, 0] - 1.0 / A.shape[0]

    def forward(x):
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        return S @ (x + C @ (A.T @ x))

    def transposed(y):
        w = St @ np.asarray(y, dtype=np.float64).reshape(-1)
        return w + A @ (C.T @ w)

    k = args.components
    v0 = np.random.default_rng(0).standard_normal(min(S.shape))
    start = time.perf_counter()
    u, s, vt = svds(LinearOperator(S.shape, matvec=forward, rmatvec=transposed, dtype=np.float64), k=k, tol=1e-13,
                    ncv=min(min(S.shape) - 1, 4 * k), v0=v0)
    order = np.argsort(s)[::-1]
    u, s, v = u[:, order], s[order], vt[order].T
    residual = max(max(np.linalg.norm(forward(v[:, i]) - s[i] * u[:, i]),
                       np.linalg.norm(transposed(u[:, i]) - s[i] * v[:, i])) for i in range(k)) / s[0]
    np.savez(args.out, u=u, d=s, v=v)
    np.savetxt(os.path.splitext(args.out)[0] + ".sigma.txt", s, fmt="%.17g")
    print(f"{args.out}: {time.perf_counter() - start:.0f} s, largest residual {residual:.1e} of sigma_1, "
          f"sigma_1 {s[0]:.6g}, sigma_{k} {s[-1]:.6g}")


def _accuracy(left, sigma, right, path: str) -> dict:
    """The accuracy fields of ``solve`` (see the top of this file)."""
    import numpy as np

    ref = np.load(path)
    sigma = np.asarray(sigma, dtype=float).ravel()
    error = np.abs(sigma - ref["d"]) / ref["d"]
    out = {"sigma_error_max": float(error.max()), "sigma_error_mean": float(error.mean()),
           "sigma_over_1pct": int((error > 0.01).sum()), "sigma_error": [float(f"{e:.3e}") for e in error]}

    def sine(vectors, basis):  # how far the span of `vectors` sticks out of that of the orthonormal `basis`
        q, _ = np.linalg.qr(vectors)
        return float(np.linalg.svd(q - basis @ (basis.T @ q), compute_uv=False)[0])

    for side, vectors, basis in (("left", left, ref["u"]), ("right", right, ref["v"])):
        vectors = np.asarray(vectors, dtype=float)
        vectors = vectors / np.linalg.norm(vectors, axis=0)
        off = vectors[:, :20] - basis[:, :20] * np.sum(vectors[:, :20] * basis[:, :20], axis=0)
        out[f"{side}_sine_20"] = sine(vectors[:, :20], basis)
        out[f"{side}_sine_30"] = sine(vectors, basis)
        out[f"{side}_vector_20"] = float(np.linalg.norm(off, axis=0).max())
    return {key: float(f"{v:.4g}") if isinstance(v, float) else v for key, v in out.items()}


def solve(args) -> None:
    import anndata as ad

    import actionet as an
    from actionet import _core
    from actionet.decomposition import svd as svd_module

    # What the solve opened: whether the matrix was kept, and the passes it made.
    opened: list[dict] = []
    original = svd_module.open_backed_operator_for

    @contextlib.contextmanager
    def recording(*a, **kw):
        if args.fuse != "default":
            kw["fuse_normal"] = args.fuse == "on"
        if args.prefetch != "default":
            kw["prefetch"] = args.prefetch == "on"
        with original(*a, **kw) as op:
            opened_at = time.perf_counter()
            yield op
            solve_s = time.perf_counter() - opened_at
            profile = _core._debug.backed_block_profile(op)
            opened.append({
                "solve_s": round(solve_s, 2),
                "fused": bool(op.normal_matmat_is_fused),
                "resident": bool(op.resident_capable),
                "decoded_mb": round(op.resident_decoded_bytes / 2**20, 1),
                "kept_mb": round(op.resident_bytes / 2**20, 1),
                "passes": round(profile["blocks_loaded"] / max(profile["n_blocks"], 1), 2),
                "passes_read": round(profile["blocks_read"] / max(profile["n_blocks"], 1), 2),
                "read_s": round(profile["read_seconds"], 3),
                "decode_s": round(profile["decode_seconds"], 3),
                "product_s": round(profile["visit_seconds"], 3),
                "blocks_read": profile["blocks_read"],
                "blocks_prefetched": profile["blocks_prefetched"],
                "prefetch_read_s": round(profile["prefetch_read_seconds"], 3),
                "prefetch_wait_s": round(profile["prefetch_wait_seconds"], 3),
            })

    svd_module.open_backed_operator_for = recording
    resident = "auto" if args.resident == "on" else False
    if args.kind == "svd":
        adata = ad.read_h5ad(args.file, backed="r")
        rss_before = _peak_rss_mb()
        start = time.perf_counter()
        result = an.run_svd(adata, n_components=args.components, algorithm=args.algorithm, max_iter=args.max_iter,
                            seed=args.seed, verbose=False, backed_n_threads=args.threads, backed_resident=resident)
        wall = time.perf_counter() - start
        peak_rss = _peak_rss_mb()
        triplets = (result["u"], result["d"], result["v"])
    else:
        if args.normalization == "lazy":
            adata = ad.read_h5ad(_working_copy(args.file, args.workdir, "resident_bench_"), backed="r+")
            lazy = an.create_lazy_transform(adata)
        else:
            normalized = _normalized_copy(args.file, args.workdir)
            if not os.path.exists(normalized):
                raise SystemExit(f"{normalized} is missing: run the `prepare` command first")
            adata = ad.read_h5ad(normalized, backed="r+")
            lazy = None
        rss_before = _peak_rss_mb()
        start = time.perf_counter()
        an.reduce_kernel(adata, n_components=args.components, svd_algorithm=args.algorithm, max_iter=args.max_iter,
                         seed=args.seed, verbose=False, backed_n_threads=args.threads, lazy_transform=lazy,
                         backed_resident=resident)
        wall = time.perf_counter() - start
        peak_rss = _peak_rss_mb()
        triplets = (adata.obsm["action"], adata.uns["action_reduction_params"]["sigma"], adata.varm["action_U"])
    adata.file.close()
    accuracy = _accuracy(*triplets, args.reference) if args.reference else {}
    (entry,) = opened
    kind = args.kind if args.kind == "svd" else f"reduce_{args.normalization}"
    _emit({"file": os.path.basename(args.file), "kind": kind, "algorithm": args.algorithm,
           "threads": args.threads, "backed_resident": args.resident, "fuse_normal": args.fuse,
           "prefetch": args.prefetch, "max_iter": args.max_iter, "seed": args.seed,
           "wall_s": round(wall, 2),
           "peak_rss_mb": round(peak_rss, 1), "peak_rss_before_mb": round(rss_before, 1), **entry,
           **accuracy}, args.json)


def passes(args) -> None:
    # Before the extension is loaded: the in-memory kernel uses the runtime's thread count.
    if args.threads > 0:
        os.environ["OMP_NUM_THREADS"] = str(args.threads)
    import numpy as np

    from actionet import _core

    def timed(fn, repeats):
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            fn()
            times.append(time.perf_counter() - start)
        return statistics.median(times)

    prefetch = {} if args.prefetch == "default" else {"prefetch": args.prefetch == "on"}

    def operator(budget):
        return _core.create_backed_operator(file_path=args.file, group_path="/X", chunk_size=args.chunk_size,
                                            n_threads=args.threads, resident_budget_bytes=budget, **prefetch)

    memory = _read_matrix(args.file)
    shape = memory.shape
    rng = np.random.default_rng(0)
    for q in (int(w) for w in args.widths.split(",")):
        X = np.asfortranarray(rng.standard_normal((shape[0], q)))
        op = operator(0)
        _core._debug.operator_product(op, X, "transpose")  # the buffers and the page cache
        streamed = timed(lambda: _core._debug.operator_product(op, X, "transpose"), args.repeats)
        reference = _core._debug.operator_product(op, X, "transpose")
        _core.close_backed_operator(op)

        fills = []
        for _ in range(args.repeats):
            op = operator(RESIDENT_KEEP)
            start = time.perf_counter()
            first = _core._debug.operator_product(op, X, "transpose")
            fills.append(time.perf_counter() - start)
            if len(fills) < args.repeats:
                _core.close_backed_operator(op)
        later = timed(lambda: _core._debug.operator_product(op, X, "transpose"), max(args.repeats, 5))
        kept = _core._debug.operator_product(op, X, "transpose")
        decoded_mb = op.resident_decoded_bytes / 2**20
        _core.close_backed_operator(op)

        _core._debug.operator_product(memory, X, "transpose")
        in_memory = timed(lambda: _core._debug.operator_product(memory, X, "transpose"), max(args.repeats, 5))
        same = bool(np.array_equal(first, reference) and np.array_equal(kept, reference)
                    and np.array_equal(_core._debug.operator_product(memory, X, "transpose"), reference))
        _emit({"file": os.path.basename(args.file), "threads": args.threads, "columns": q, "prefetch": args.prefetch,
               "streamed_pass_s": round(streamed, 4), "filling_pass_s": round(statistics.median(fills), 4),
               "later_pass_s": round(later, 4), "in_memory_s": round(in_memory, 4),
               "decoded_mb": round(decoded_mb, 1), "bitwise_equal": same}, args.json)


def budget(args) -> None:
    from actionet.io import _resident

    state = _resident.memory_state()
    _emit({"physical_gib": None if state.physical is None else round(state.physical / 2**30, 2),
           "cgroup_limit_gib": None if state.cgroup_limit is None else round(state.cgroup_limit / 2**30, 2),
           "limit_gib": None if state.limit is None else round(state.limit / 2**30, 2),
           "available_gib": None if state.available is None else round(state.available / 2**30, 2),
           "default_budget_gib": round(_resident.default_resident_budget_bytes(state) / 2**30, 2)}, args.json)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("solve")
    p.add_argument("file")
    p.add_argument("--kind", choices=("svd", "reduce"), default="svd")
    p.add_argument("--algorithm", choices=("halko", "lanczos"), default="halko")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--resident", choices=("on", "off"), default="on")
    p.add_argument("--fuse", choices=("default", "on", "off"), default="default",
                   help="the fuse_normal option of the operator: Halko's fused pass on a CSR file with "
                        "cells >= genes (default: that of the core, on)")
    p.add_argument("--prefetch", choices=("default", "on", "off"), default="default",
                   help="the prefetch option of the operator: read the next block on a thread of its own")
    p.add_argument("--components", type=int, default=30)
    p.add_argument("--max-iter", type=int, default=0,
                   help="max_iter of the call: Halko's power iterations, Lanczos's restarts (0: the default)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reference", help="the .npz file of the `reference` command: report the accuracy")
    p.add_argument("--normalization", choices=("persisted", "lazy"), default="persisted")
    p.add_argument("--workdir", default=".")
    p.add_argument("--json", help="append the result to this JSON-lines file")
    p.set_defaults(run=solve)

    p = commands.add_parser("reference")
    p.add_argument("file")
    p.add_argument("--kind", choices=("svd", "reduce"), default="svd")
    p.add_argument("--components", type=int, default=30)
    p.add_argument("--workdir", default=".", help="where `prepare` put the normalized copy (--kind reduce)")
    p.add_argument("--out", required=True, help=".npz file to write")
    p.set_defaults(run=reference)

    p = commands.add_parser("csc")
    p.add_argument("file")
    p.add_argument("--out", required=True)
    p.set_defaults(run=csc)

    p = commands.add_parser("prepare")
    p.add_argument("file")
    p.add_argument("--workdir", default=".")
    p.set_defaults(run=prepare)

    p = commands.add_parser("passes")
    p.add_argument("file")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--widths", default="1,8,40")
    p.add_argument("--chunk-size", type=int, default=8192)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--prefetch", choices=("default", "on", "off"), default="default")
    p.add_argument("--json")
    p.set_defaults(run=passes)

    p = commands.add_parser("budget")
    p.add_argument("--json")
    p.set_defaults(run=budget)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

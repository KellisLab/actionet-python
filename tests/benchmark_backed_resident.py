"""Resident mode of backed solves: wall time, peak memory, and the cost of single passes.

Four commands, each for one ``.h5ad`` file with a sparse ``/X``:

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

``prepare``
    Copy the file to ``--workdir`` and normalize the copy with
    ``normalize_anndata`` (defaults: library-size factors, natural log,
    float32), for ``solve --kind reduce``. Run once per file.

``passes``
    One product ``S' D`` of 1, 8 and 40 columns: a streamed pass, the pass that
    fills the resident store, a later pass over the store, and the in-memory
    kernel on the same matrix (``_core.operator_product`` on a scipy matrix).
    The in-memory kernel takes its thread count from the OpenMP runtime, so
    ``--threads`` also sets ``OMP_NUM_THREADS`` for this process::

        python tests/benchmark_backed_resident.py passes FILE --threads 48

``budget``
    The memory state and the default resident budget of this process.

Part of core-cleanup P8, slice D1 (``plans/core_cleanup/RESULTS.md``).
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
            yield op
            profile = _core.backed_block_profile(op)
            opened.append({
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
        an.run_svd(adata, n_components=args.components, algorithm=args.algorithm, seed=0, verbose=False,
                   backed_n_threads=args.threads, backed_resident=resident)
        wall = time.perf_counter() - start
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
        an.reduce_kernel(adata, n_components=args.components, svd_algorithm=args.algorithm, seed=0, verbose=False,
                         backed_n_threads=args.threads, lazy_transform=lazy, backed_resident=resident)
        wall = time.perf_counter() - start
    adata.file.close()
    (entry,) = opened
    kind = args.kind if args.kind == "svd" else f"reduce_{args.normalization}"
    _emit({"file": os.path.basename(args.file), "kind": kind, "algorithm": args.algorithm,
           "threads": args.threads, "backed_resident": args.resident, "fuse_normal": args.fuse,
           "prefetch": args.prefetch,
           "wall_s": round(wall, 2),
           "peak_rss_mb": round(_peak_rss_mb(), 1), "peak_rss_before_mb": round(rss_before, 1), **entry}, args.json)


def passes(args) -> None:
    # Before the extension is loaded: the in-memory kernel uses the runtime's thread count.
    if args.threads > 0:
        os.environ["OMP_NUM_THREADS"] = str(args.threads)
    import h5py
    import numpy as np
    import scipy.sparse as sp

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

    with h5py.File(args.file, "r") as f:
        g = f["X"]
        shape = tuple(int(v) for v in g.attrs["shape"])
        fmt = sp.csr_matrix if g.attrs["encoding-type"] == "csr_matrix" else sp.csc_matrix
        memory = fmt((g["data"][:], g["indices"][:], g["indptr"][:]), shape=shape)
    rng = np.random.default_rng(0)
    for q in (int(w) for w in args.widths.split(",")):
        X = np.asfortranarray(rng.standard_normal((shape[0], q)))
        op = operator(0)
        _core.operator_product(op, X, "transpose")  # the buffers and the page cache
        streamed = timed(lambda: _core.operator_product(op, X, "transpose"), args.repeats)
        reference = _core.operator_product(op, X, "transpose")
        _core.close_backed_operator(op)

        fills = []
        for _ in range(args.repeats):
            op = operator(RESIDENT_KEEP)
            start = time.perf_counter()
            first = _core.operator_product(op, X, "transpose")
            fills.append(time.perf_counter() - start)
            if len(fills) < args.repeats:
                _core.close_backed_operator(op)
        later = timed(lambda: _core.operator_product(op, X, "transpose"), max(args.repeats, 5))
        kept = _core.operator_product(op, X, "transpose")
        decoded_mb = op.resident_decoded_bytes / 2**20
        _core.close_backed_operator(op)

        _core.operator_product(memory, X, "transpose")
        in_memory = timed(lambda: _core.operator_product(memory, X, "transpose"), max(args.repeats, 5))
        same = bool(np.array_equal(first, reference) and np.array_equal(kept, reference)
                    and np.array_equal(_core.operator_product(memory, X, "transpose"), reference))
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
    p.add_argument("--normalization", choices=("persisted", "lazy"), default="persisted")
    p.add_argument("--workdir", default=".")
    p.add_argument("--json", help="append the result to this JSON-lines file")
    p.set_defaults(run=solve)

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

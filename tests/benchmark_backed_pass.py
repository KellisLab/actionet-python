"""Cost of single passes over a backed matrix.

For one ``.h5ad`` file, times

- one product ``S' D`` through a backed operator, for several block widths and
  thread counts, with and without a lazy transform, reporting wall time, user
  and system time, and minor page faults; on builds that have
  ``_core._debug.backed_block_profile`` (core-cleanup P8, slice C), also the seconds of
  the pass spent in HDF5 reads, in the decode and in the products;
- column takes (dense and sparse output) for 1, 10, 100 and 1000 columns;
- the peak resident memory of the process up to that point;
- the raw read of the sparse ``data`` and ``indices`` datasets with h5py.

    python tests/benchmark_backed_pass.py FILE [--threads 48,8,1] [--json OUT]

It uses only ``_core.create_backed_operator``, ``_core.design_product`` and
``_core.backed_take_columns``, so it also runs on builds from before the
core-cleanup phase P8 and gives that phase's before/after numbers.
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import sys
import time

import h5py
import numpy as np

import actionet._core as _core


def _peak_rss_kib() -> float:
    """Peak resident memory of the process so far (``ru_maxrss``: KiB on Linux, bytes on macOS)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024.0 if sys.platform == "darwin" else float(peak)


def _measure(fn, repeats, op=None):
    """Medians over ``repeats`` calls. With a sparse operator ``op``, also its block profile per call."""
    profiled = op is not None and hasattr(_core._debug, "backed_block_profile") and isinstance(
        op, _core.BackedSparseMatrixOperator)
    rows = []
    phases = []
    for _ in range(repeats):
        if profiled:
            _core._debug.backed_block_profile(op, reset=True)
        r0 = resource.getrusage(resource.RUSAGE_SELF)
        t0 = time.perf_counter()
        fn()
        wall = time.perf_counter() - t0
        r1 = resource.getrusage(resource.RUSAGE_SELF)
        rows.append((wall, r1.ru_utime - r0.ru_utime, r1.ru_stime - r0.ru_stime, r1.ru_minflt - r0.ru_minflt))
        if profiled:
            p = _core._debug.backed_block_profile(op)
            phases.append((p["read_seconds"], p["decode_seconds"], p["visit_seconds"], p["blocks_read"],
                           p.get("prefetch_read_seconds", 0.0), p.get("prefetch_wait_seconds", 0.0)))
    wall, user, system, faults = (statistics.median(c) for c in zip(*rows))
    out = {"wall_s": round(wall, 3), "user_s": round(user, 2), "sys_s": round(system, 2), "minor_faults": int(faults)}
    if phases:
        read, decode, product, blocks, ahead, waited = (statistics.median(c) for c in zip(*phases))
        out.update(read_s=round(read, 3), decode_s=round(decode, 3), product_s=round(product, 3),
                   blocks_read=int(blocks), prefetch_read_s=round(ahead, 3), prefetch_wait_s=round(waited, 3))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file")
    parser.add_argument("--group", default="/X")
    parser.add_argument("--threads", default="48,8,1")
    parser.add_argument("--widths", default="1,8,40")
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--prefetch", choices=("default", "on", "off"), default="default",
                        help="the prefetch option of the operators (builds that have it)")
    parser.add_argument("--passes-only", action="store_true", help="skip the column takes and the raw read")
    parser.add_argument("--json")
    args = parser.parse_args()
    threads = [int(t) for t in args.threads.split(",")]
    widths = [int(w) for w in args.widths.split(",")]
    prefetch = {} if args.prefetch == "default" else {"prefetch": args.prefetch == "on"}
    out: dict[str, object] = {"file": args.file, "chunk_size": args.chunk_size, "prefetch": args.prefetch}

    with h5py.File(args.file, "r") as f:
        g = f[args.group]
        n_obs, n_var = (int(v) for v in g.attrs["shape"])
        nnz = int(g["data"].shape[0])
        out.update(shape=[n_obs, n_var], nnz=nnz, encoding=str(g.attrs["encoding-type"]),
                   data_dtype=str(g["data"].dtype), indices_dtype=str(g["indices"].dtype))
    print(f"{args.file}: {n_obs} x {n_var}, {nnz} nonzeros, {out['encoding']}, {out['data_dtype']}/{out['indices_dtype']}")

    rng = np.random.default_rng(0)
    scale = 0.5 + rng.random(n_obs)
    blocks = {q: np.asfortranarray(rng.standard_normal((n_obs, q))) for q in widths}
    warm = _core.create_backed_operator(file_path=args.file, group_path=args.group, chunk_size=args.chunk_size,
                                        n_threads=threads[0])
    _core.design_product(warm, dense=blocks[widths[0]])  # fills the page cache
    _core.close_backed_operator(warm)
    passes = []
    for label, kwargs in (("raw", {}), ("lognorm", {"row_scale_factors": scale, "apply_log1p": True})):
        for nt in threads:
            op = _core.create_backed_operator(file_path=args.file, group_path=args.group, chunk_size=args.chunk_size,
                                              n_threads=nt, **kwargs, **prefetch)
            for q in widths:
                row = {"transform": label, "threads": nt, "columns": q,
                       **_measure(lambda: _core.design_product(op, dense=blocks[q]), args.repeats, op)}
                passes.append(row)
                phases = ""
                if "read_s" in row:
                    phases = (f"  read {row['read_s']:.3f}  decode {row['decode_s']:.3f}  "
                              f"products {row['product_s']:.3f}  ({row['blocks_read']} blocks)")
                    if row["prefetch_read_s"]:
                        phases += f"  ahead {row['prefetch_read_s']:.3f}  waited {row['prefetch_wait_s']:.3f}"
                print(f"pass {label:8s} threads={nt:2d} columns={q:2d}  {row['wall_s']:7.3f} s  "
                      f"user {row['user_s']:6.2f}  sys {row['sys_s']:5.2f}  faults {row['minor_faults']}{phases}")
            _core.close_backed_operator(op)
    out["passes"] = passes
    if args.passes_only:
        if args.json:
            with open(args.json, "w") as f:
                json.dump(out, f, indent=1)
        return

    takes = []
    op = _core.create_backed_operator(file_path=args.file, group_path=args.group, chunk_size=args.chunk_size,
                                      n_threads=threads[0])
    for n_cols in (1, 10, 100, 1000):
        cols = np.sort(rng.choice(n_var, size=min(n_cols, n_var), replace=False)).astype(np.int64)
        for sparse in (False, True):
            row = {"columns": n_cols, "sparse_output": sparse,
                   **_measure(lambda: _core.backed_take_columns(op, cols, prefer_sparse=sparse), args.repeats)}
            takes.append(row)
            print(f"take {n_cols:4d} columns, {'sparse' if sparse else 'dense '} output  {row['wall_s']:7.3f} s  "
                  f"sys {row['sys_s']:5.2f}  faults {row['minor_faults']}")
    _core.close_backed_operator(op)
    out["takes"] = takes

    # Before the raw read below, which holds both datasets in memory.
    out["peak_rss_mb"] = round(_peak_rss_kib() / 1024.0, 1)
    print(f"peak RSS {out['peak_rss_mb']} MB")

    with h5py.File(args.file, "r") as f:
        g = f[args.group]

        def raw_read():
            g["data"][:]
            g["indices"][:]

        out["raw_read"] = _measure(raw_read, args.repeats)
    print(f"raw read of data and indices: {out['raw_read']}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

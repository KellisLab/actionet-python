"""Cost per block of a backed pass, by block size and thread count.

A pass alternates, per block, a serial HDF5 read with a decode pass and a kernel
call that run on the thread team. With GNU OpenMP a region that uses every CPU
after a serial gap has a fixed cost, because the team has to be woken. This
script measures it in the real setting: one ``S' D`` pass over a sparse ``.h5ad``
file for several ``chunk_size`` values (blocks from a few thousand nonzeros to
the default size), at several thread counts, with the time per block spent in
the read, the decode and the product (``_core._debug.backed_block_profile``).

    python tests/benchmark_backed_block_overhead.py FILE [--threads 1,8,48] [--json OUT]

The fixed cost of the team shows as the difference between the decode and
product time of a block and the time of the same work on one thread divided by
the thread count.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import h5py
import numpy as np

import actionet._core as _core


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file")
    parser.add_argument("--group", default="/X")
    parser.add_argument("--threads", default="1,8,48")
    parser.add_argument("--chunk-sizes", default="4,16,64,256,1024,8192")
    parser.add_argument("--widths", default="1,8")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--lognorm", action="store_true", help="with a lazy log1p transform")
    parser.add_argument("--json")
    args = parser.parse_args()
    threads = [int(t) for t in args.threads.split(",")]
    chunk_sizes = [int(c) for c in args.chunk_sizes.split(",")]
    widths = [int(w) for w in args.widths.split(",")]

    with h5py.File(args.file, "r") as f:
        n_obs, n_var = (int(v) for v in f[args.group].attrs["shape"])
        nnz = int(f[args.group]["data"].shape[0])
    print(f"{args.file}: {n_obs} x {n_var}, {nnz} nonzeros")
    rng = np.random.default_rng(0)
    blocks = {q: np.asfortranarray(rng.standard_normal((n_obs, q))) for q in widths}
    kwargs = {}
    if args.lognorm:
        kwargs = {"row_scale_factors": 0.5 + rng.random(n_obs), "apply_log1p": True}

    rows = []
    print(f"{'chunk':>6} {'blocks':>7} {'nnz/block':>10} {'thr':>4} {'k':>3} {'pass s':>8} "
          f"{'read us':>9} {'decode us':>10} {'product us':>11} {'per block us':>13}")
    for chunk in chunk_sizes:
        for nt in threads:
            op = _core.create_backed_operator(file_path=args.file, group_path=args.group, chunk_size=chunk,
                                              n_threads=nt, **kwargs)
            try:
                _core.design_product(op, dense=blocks[widths[0]])  # page cache and buffers
                for q in widths:
                    samples = []
                    for _ in range(args.repeats):
                        _core._debug.backed_block_profile(op, reset=True)
                        t0 = time.perf_counter()
                        _core.design_product(op, dense=blocks[q])
                        wall = time.perf_counter() - t0
                        p = _core._debug.backed_block_profile(op)
                        samples.append((wall, p["read_seconds"], p["decode_seconds"], p["visit_seconds"], p["blocks_read"]))
                    wall, read, decode, product, n_blocks = (statistics.median(c) for c in zip(*samples))
                    n_blocks = max(int(n_blocks), 1)
                    row = {
                        "chunk_size": chunk, "blocks": n_blocks, "nnz_per_block": nnz // n_blocks, "threads": nt,
                        "columns": q, "pass_s": round(wall, 4),
                        "read_us": round(1e6 * read / n_blocks, 1), "decode_us": round(1e6 * decode / n_blocks, 1),
                        "product_us": round(1e6 * product / n_blocks, 1),
                        "block_us": round(1e6 * wall / n_blocks, 1),
                    }
                    rows.append(row)
                    print(f"{chunk:6d} {n_blocks:7d} {row['nnz_per_block']:10d} {nt:4d} {q:3d} {wall:8.3f} "
                          f"{row['read_us']:9.1f} {row['decode_us']:10.1f} {row['product_us']:11.1f} "
                          f"{row['block_us']:13.1f}")
            finally:
                _core.close_backed_operator(op)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"file": args.file, "shape": [n_obs, n_var], "nnz": nnz, "lognorm": args.lognorm,
                       "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()

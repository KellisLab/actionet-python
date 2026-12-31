"""Time today's native subset against transfer_prototype, and compare the outputs.

    python compare.py scale_subset_200k.h5ad SCRATCH_DIR

transfer_prototype must be built in this folder. X must be CSR with float64 data and int32 indices, unfiltered.
"""
import os
import subprocess
import sys
import time

import h5py
import numpy as np

from actionet import _core

source, scratch = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
program = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transfer_prototype")
today, new, row_file, col_file = (os.path.join(scratch, name) for name in ("today.h5", "prototype.h5", "rows.bin", "cols.bin"))
with h5py.File(source) as f:
    n, m = (int(v) for v in f["X"].attrs["shape"])
rng = np.random.default_rng(0)
half = np.sort(rng.choice(n, n // 2, replace=False))
half_cols = np.sort(rng.choice(m, m // 2, replace=False)).astype(np.int64)
cases = {
    "50% rows, ordered": (half, None),
    "the same, 1% duplicates": (np.sort(np.r_[half, rng.choice(half, n // 200)]), None),
    "50% rows, shuffled": (rng.permutation(half), None),
    "50% columns": (np.arange(n), half_cols),
    "99.9% rows": (np.sort(rng.choice(n, n - n // 1000, replace=False)), None),
}
settings = {  # batch MB, sync every MB (0: only at the end), HDF5 chunk cache
    "sync at the end": ("64", "0", "0"),
    "sync every 512 MB": ("64", "512", "0"),
    "with the chunk cache": ("64", "0", "1"),
}


def equal(a, b, piece=1 << 24):
    return a.shape == b.shape and all(np.array_equal(a[i : i + piece], b[i : i + piece]) for i in range(0, a.shape[0], piece))


for name, (rows, cols) in cases.items():
    rows = rows.astype(np.int64)
    rows.tofile(row_file)
    if cols is not None:
        cols.tofile(col_file)
    h5py.File(today, "w").close()
    start = time.perf_counter()
    _core.h5ad_subset_matrix(
        source, "/X", today, "/X", rows, np.arange(m) if cols is None else cols, max_buffer_bytes=128 << 20,
        gap_merge_bytes=65536, max_rows_per_batch=16384, preserve_layout=True, collect_span_stats=False,
    )
    print(f"{name}\n   {'today':22s} {time.perf_counter() - start:5.2f} s", flush=True)
    for label, options in settings.items():
        run = subprocess.run([program, source, new, row_file, "-" if cols is None else col_file, *options], capture_output=True, text=True)
        print(f"   {label:22s} {run.stdout.strip()}{run.stderr.strip()}", flush=True)
    with h5py.File(today) as a, h5py.File(new) as b:
        print("   output equal to today's:", all(equal(a[f"X/{part}"], b[f"X/{part}"]) for part in ("data", "indices", "indptr")))
for path in (today, new, row_file, col_file):
    if os.path.exists(path):
        os.unlink(path)

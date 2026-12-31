"""Cost of a guarded HDF5 section, with and without the outer lock.

One pass ``S' D`` over a small CSR file with ``chunk_size=1`` reads every row on
its own: two guarded sections per row (``data`` and ``indices``). The pass is
timed

- without an outer lock (the core's mutex only),
- with ``h5py._objects.phil`` as the outer lock (what ``check_hdf5_runtime``
  installs when h5py and ``_core`` share one libhdf5),
- and, with ``--busy-thread``, the same two while another Python thread keeps
  the GIL busy. Each section then waits twice for the interpreter's switch
  interval (5 ms by default), so use few rows: ``--busy-thread --rows 300``.

The two settings alternate for ``--rounds`` rounds. The difference of their
medians, divided by the number of sections, is what the outer lock costs per
section: two GIL round trips and two calls of the lock.

    python tests/benchmark_backed_hdf5_guard.py [--file FILE] [--rows 20000] [--json OUT]

Without ``--file`` a file is written to ``--workdir``. The outer lock that was
installed before the run is put back at the end.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import tempfile
import threading
import time

import anndata as ad
import h5py
import numpy as np
import scipy.sparse as sp

import actionet._core as _core
from actionet.io._hdf5_runtime import check_hdf5_runtime


def _write_fixture(path: str, rows: int, cols: int, per_row: int) -> None:
    rng = np.random.default_rng(0)
    indices = np.sort(rng.integers(0, cols, size=(rows, per_row)), axis=1).astype(np.int32).ravel()
    data = rng.random(rows * per_row)
    indptr = np.arange(0, rows * per_row + 1, per_row, dtype=np.int64)
    X = sp.csr_matrix((data, indices, indptr), shape=(rows, cols))
    X.sum_duplicates()
    ad.AnnData(X=X).write_h5ad(path)


def _time_passes(op, block: np.ndarray, repeats: int, record: dict) -> None:
    """Append the wall time and the section counts of ``repeats`` passes to ``record``."""
    for _ in range(repeats):
        before = _core._debug.hdf5_guard_counters()
        t0 = time.perf_counter()
        _core.design_product(op, dense=block)
        record["times"].append(time.perf_counter() - t0)
        after = _core._debug.hdf5_guard_counters()
        record["sections"].append(after["guarded_sections"] - before["guarded_sections"])
        record["outer"].append(after["outer_lock_sections"] - before["outer_lock_sections"])


def _summary(record: dict) -> dict:
    wall = statistics.median(record["times"])
    sections = statistics.median(record["sections"])
    return {
        "wall_s": round(wall, 5),
        "min_wall_s": round(min(record["times"]), 5),
        "sections": int(sections),
        "outer_lock_sections": int(statistics.median(record["outer"])),
        "us_per_section": round(1e6 * wall / max(1, sections), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file")
    parser.add_argument("--workdir", default=tempfile.gettempdir())
    parser.add_argument("--rows", type=int, default=20000)
    parser.add_argument("--cols", type=int, default=2000)
    parser.add_argument("--per-row", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5, help="passes per setting and round")
    parser.add_argument("--rounds", type=int, default=5, help="alternations of the two settings")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--busy-thread", action="store_true", help="also time with a Python thread that keeps the GIL")
    parser.add_argument("--json")
    args = parser.parse_args()

    path = args.file
    if path is None:
        path = os.path.join(args.workdir, f"hdf5_guard_{args.rows}x{args.cols}x{args.per_row}.h5ad")
        if not os.path.exists(path):
            _write_fixture(path, args.rows, args.cols, args.per_row)
    with h5py.File(path, "r") as f:
        n_obs, n_var = (int(v) for v in f["X"].attrs["shape"])
        nnz = int(f["X"]["data"].shape[0])

    check_hdf5_runtime()
    previous = _core.hdf5_outer_lock()
    libraries = [str(p) for p in _core.loaded_hdf5_libraries()]
    out: dict[str, object] = {
        "file": path, "shape": [n_obs, n_var], "nnz": nnz, "threads": args.threads,
        "libhdf5": libraries, "core_hdf5": _core.hdf5_version(), "h5py_hdf5": h5py.version.hdf5_version,
        "installed_by_check": "h5py._objects.phil" if previous is h5py._objects.phil else str(previous),
    }
    print(f"{path}: {n_obs} x {n_var}, {nnz} nonzeros; libhdf5 copies: {len(libraries)}; "
          f"outer lock installed by the check: {out['installed_by_check']}")

    block = np.asfortranarray(np.random.default_rng(1).standard_normal((n_obs, 1)))
    stop = threading.Event()

    def spin() -> None:
        x = 0
        while not stop.is_set():
            x += 1

    try:
        settings = [("idle", False)] + ([("busy Python thread", True)] if args.busy_thread else [])
        for label, busy in settings:
            spinner = None
            if busy:
                stop.clear()
                spinner = threading.Thread(target=spin, daemon=True)
                spinner.start()
            records = {name: {"times": [], "sections": [], "outer": []} for name in ("mutex", "phil")}
            op = _core.create_backed_operator(file_path=path, group_path="/X", chunk_size=1, n_threads=args.threads)
            try:
                _core.design_product(op, dense=block)  # warm
                for _ in range(args.rounds):
                    _core.clear_hdf5_outer_lock()
                    _time_passes(op, block, args.repeats, records["mutex"])
                    _core.set_hdf5_outer_lock(h5py._objects.phil)
                    _time_passes(op, block, args.repeats, records["phil"])
            finally:
                _core.close_backed_operator(op)
                if spinner is not None:
                    stop.set()
                    spinner.join()
            mutex_only, with_phil = _summary(records["mutex"]), _summary(records["phil"])
            extra = 1e6 * (with_phil["wall_s"] - mutex_only["wall_s"]) / max(1, with_phil["sections"])
            out[label] = {"mutex_only": mutex_only, "outer_lock_phil": with_phil,
                          "outer_lock_us_per_section": round(extra, 3)}
            print(f"[{label}] mutex only: {mutex_only['wall_s']:.4f} s, {mutex_only['sections']} sections, "
                  f"{mutex_only['us_per_section']:.2f} us per section")
            print(f"[{label}] outer lock: {with_phil['wall_s']:.4f} s, {with_phil['sections']} sections "
                  f"({with_phil['outer_lock_sections']} with the lock), {with_phil['us_per_section']:.2f} us per section")
            print(f"[{label}] the outer lock costs {extra:.2f} us per section")
    finally:
        if previous is None:
            _core.clear_hdf5_outer_lock()
        else:
            _core.set_hdf5_outer_lock(previous)

    if args.json:
        with open(args.json, "w") as handle:
            json.dump(out, handle, indent=1)


if __name__ == "__main__":
    main()

"""Benchmark: backed ``normalize_anndata`` by phase, for one or more builds in alternation.

    python tests/benchmark_backed_normalize.py FILE.h5ad [FILE.h5ad ...] [--rounds 3] [--threads 48 8 1]
        [--build old=/path/to/old/venv/bin/python new=/path/to/venv/bin/python] [--cold] [--workdir DIR] [--json OUT]

Every call runs in a process of its own on a fresh copy of the file in ``--workdir`` (created if missing), which needs
room for two copies.
The copy is read into the page cache first (``--cold``: dropped from it). Files are never changed. Run it alone on the
machine. Phases: the row sums, the native transform (HDF5 reads, value loop, HDF5 writes, waiting for the disk), and
the rest (other parts of the file, validation, commit). ``bits`` is a hash of the stored X; it must be the same for all
builds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import warnings
from pathlib import Path

PHASES = ("total", "row_sums", "transform", "read", "loop", "write", "disk", "rest")


def _child(source: str, copy: str, cold: bool) -> None:
    import importlib
    import resource

    import anndata as ad
    import h5py

    import actionet as an

    warnings.simplefilter("ignore")
    normalize = importlib.import_module("actionet.preprocessing.normalize")
    shutil.copyfile(source, copy)
    descriptor = os.open(copy, os.O_RDWR)
    os.fsync(descriptor)
    if cold and hasattr(os, "posix_fadvise"):
        os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(descriptor)
    if not cold:
        with open(copy, "rb") as handle:
            while handle.read(1 << 26):
                pass

    seconds = {"row_sums": 0.0, "transform": 0.0}
    native: dict = {}

    def timed(owner, name: str, phase: str) -> None:
        function = getattr(owner, name)

        def wrapper(*args, **kwargs):
            started = time.perf_counter()
            result = function(*args, **kwargs)
            seconds[phase] += time.perf_counter() - started
            if phase == "transform":
                native.update(result)
            return result

        setattr(owner, name, wrapper)

    timed(normalize.MatrixSource, "row_sums", "row_sums")
    timed(normalize, "native_transform_matrix", "transform")
    os.environ["ACTIONET_BACKED_IO_ENGINE"] = "native"
    adata = ad.read_h5ad(copy, backed="r+")
    cpu = os.times()
    started = time.perf_counter()
    an.normalize_anndata(adata)
    total = time.perf_counter() - started
    cpu_after = os.times()
    adata.file.close()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)

    digest = hashlib.sha256()
    with h5py.File(copy) as handle:
        x = handle["X"]
        for dataset in [x] if isinstance(x, h5py.Dataset) else [x[name] for name in ("data", "indices", "indptr")]:
            digest.update(f"{dataset.dtype} {dataset.shape} {dataset.chunks} {dataset.compression}".encode())
            step = 1 << 24 if dataset.ndim == 1 else 4096
            for start in range(0, dataset.shape[0], step):
                digest.update(dataset[start:start + step].tobytes())
    os.unlink(copy)
    print("RESULT " + json.dumps({
        "total": total, **seconds, "rest": total - sum(seconds.values()),
        "read": native.get("source_read_seconds", 0.0), "loop": native.get("packing_seconds", 0.0),
        "write": native.get("destination_write_seconds", 0.0), "disk": native.get("destination_fsync_seconds", 0.0),
        "user": cpu_after.user - cpu.user, "system": cpu_after.system - cpu.system, "peak_gb": peak,
        "bits": digest.hexdigest()[:16],
    }))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--build", nargs="+", default=[f"this={sys.executable}"], metavar="NAME=PYTHON")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--threads", nargs="+", type=int, default=[os.cpu_count() or 1])
    parser.add_argument("--cold", action="store_true", help="drop the copy from the page cache first (Linux)")
    parser.add_argument("--workdir", default=".")
    parser.add_argument("--json", help="also append every run to this file, one JSON object per line")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        _child(args.files[0], args.files[1], args.cold)
        return

    builds = [item.split("=", 1) for item in args.build]
    Path(args.workdir).mkdir(parents=True, exist_ok=True)
    copy = str(Path(args.workdir) / f"benchmark_backed_normalize_{os.getpid()}.h5ad")
    try:
        for file in args.files:
            for threads in args.threads:
                runs: dict[str, list[dict]] = {name: [] for name, _ in builds}
                for _ in range(args.rounds):
                    for name, python in builds:
                        command = [python, __file__, file, copy, "--child", *(["--cold"] if args.cold else [])]
                        output = subprocess.run(command, env={**os.environ, "OMP_NUM_THREADS": str(threads)},
                                                capture_output=True, text=True)
                        if output.returncode != 0:
                            raise SystemExit(output.stderr)
                        line = next(x for x in output.stdout.splitlines() if x.startswith("RESULT "))
                        run = json.loads(line[len("RESULT "):])
                        runs[name].append(run)
                        if args.json:
                            with open(args.json, "a") as handle:
                                handle.write(json.dumps({"file": Path(file).name, "build": name, "threads": threads,
                                                         "cold": args.cold, **run}) + "\n")
                print(f"\n{Path(file).name}, {threads} threads{', cold cache' if args.cold else ''}")
                print(f"  {'build':8s}" + "".join(f"{p:>10s}" for p in PHASES) + "   peak GB  bits              totals")
                for name, results in runs.items():
                    middle = {p: statistics.median(r[p] for r in results) for p in PHASES}
                    print(f"  {name:8s}" + "".join(f"{middle[p]:10.2f}" for p in PHASES)
                          + f"{max(r['peak_gb'] for r in results):10.2f}  {'/'.join(sorted({r['bits'] for r in results}))}"
                          + "  " + " ".join(f"{r['total']:.2f}" for r in results), flush=True)
                if len({r["bits"] for results in runs.values() for r in results}) != 1:
                    raise SystemExit("the stored bits differ")
    finally:
        Path(copy).unlink(missing_ok=True)


if __name__ == "__main__":
    main()

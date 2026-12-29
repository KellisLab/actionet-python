#!/usr/bin/env python3
"""Halko oversampling and power iterations: singular-value error and wall time (P4.5, D6).

The library fixes the oversampling at 10. Halko returns the leading columns of one SVD of a
(k + oversampling)-wide sketch, so oversampling ``p >= 10`` at rank ``k`` is measured exactly by
asking for ``k + p - 10`` components and keeping the first ``k``. The 2026-12-25 sweep, which
includes 2 and 5, ran at b08aefb, where the library's value was 2.

Targets, each with Lanczos at rank ``k`` as the reference:
  svd        run_svd on the normalized matrix
  kernel     reduce_kernel
  corrected  correct_batch_effect (batch only) on the reduction of the same width

Errors are |sigma - sigma_ref| / sigma_ref per component, over all seeds: the worst
component and the largest number of components more than 1% off.

Usage:
  python tests/benchmark_halko_oversampling.py --datasets synthetic_small scale_25k --out DIR
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "core_cleanup"))

import actionet as an  # noqa: E402
import harness  # noqa: E402

LIBRARY_OVERSAMPLE = 10
TARGETS = ("svd", "kernel", "corrected")


@contextlib.contextmanager
def _quiet():
    """Silence the C++ progress output."""
    sys.stdout.flush()
    saved, null = os.dup(1), os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 1)
        yield
    finally:
        os.dup2(saved, 1)
        os.close(saved)
        os.close(null)


def load(name: str):
    if name == "synthetic_small":
        adata, batch_key = harness.make_synthetic_adata("csr"), "batch"
    else:
        import anndata as ad

        root = Path(os.environ.get("ACTIONET_BENCHMARK_DATA_DIR", "/data/actionet_benchmark"))
        adata, batch_key = ad.read_h5ad(root / f"scale_subset_{name.removeprefix('scale_')}.h5ad"), "UID"
    harness.op_normalize(adata)
    return adata, batch_key


def solve(adata, batch_key: str, target: str, algorithm: str, k: int, max_iter: int, seed: int):
    """Singular values and seconds of one solve (the reduction before a correction is not timed)."""
    kw = dict(max_iter=max_iter, seed=seed)
    with _quiet():
        if target == "svd":
            t0 = time.perf_counter()
            out = an.run_svd(adata.X, n_components=k, algorithm=algorithm, verbose=False, **kw)
            return np.asarray(out["d"]).ravel(), time.perf_counter() - t0
        t0 = time.perf_counter()
        an.reduce_kernel(adata, n_components=k, svd_algorithm=algorithm, key_added="r", verbose=False, **kw)
        if target == "kernel":
            return np.asarray(adata.uns["r_reduction_params"]["sigma"]).ravel(), time.perf_counter() - t0
        t0 = time.perf_counter()
        an.correct_batch_effect(adata, batch_key=batch_key, reduction_key="r", svd_algorithm=algorithm, **kw)
        return np.asarray(adata.uns["r_corrected_reduction_params"]["sigma"]).ravel(), time.perf_counter() - t0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=["synthetic_small", "scale_25k"])
    p.add_argument("--targets", nargs="+", default=list(TARGETS), choices=TARGETS)
    p.add_argument("--oversample", nargs="+", type=int, default=[10, 20])
    p.add_argument("--iters", nargs="+", type=int, default=[5, 10])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("-k", type=int, default=30)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if min(args.oversample) < LIBRARY_OVERSAMPLE:
        p.error(f"--oversample must be at least {LIBRARY_OVERSAMPLE}")
    warnings.simplefilter("ignore")
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    lines = ["| dataset | target | iterations | oversampling | worst error | components > 1% off | median s | Lanczos s |",
             "|---|---|---|---|---|---|---|---|"]
    print("\n".join(lines), flush=True)
    for name in args.datasets:
        adata, batch_key = load(name)
        for target in args.targets:
            solve(adata, batch_key, target, "lanczos", args.k, 0, 0)  # warm-up
            ref_runs = [solve(adata, batch_key, target, "lanczos", args.k, 0, 0) for _ in args.seeds]
            ref = ref_runs[0][0]
            ref_s = float(np.median([s for _, s in ref_runs]))
            for iters in args.iters:
                for over in args.oversample:
                    errors, seconds = [], []
                    for seed in args.seeds:
                        sigma, s = solve(adata, batch_key, target, "halko",
                                         args.k + over - LIBRARY_OVERSAMPLE, iters, seed)
                        errors.append(np.abs(sigma[: args.k] / ref - 1.0))
                        seconds.append(s)
                    row = dict(dataset=name, target=target, iters=iters, oversample=over, k=args.k, seeds=args.seeds,
                               worst=float(np.max(errors)), n_over_1pct=int(max((e > 0.01).sum() for e in errors)),
                               median_s=float(np.median(seconds)), lanczos_s=ref_s,
                               errors=[e.tolist() for e in errors])
                    rows.append(row)
                    lines.append(f"| {name} | {target} | {iters} | {over} | {100 * row['worst']:.2f}% | "
                                 f"{row['n_over_1pct']} | {row['median_s']:.2f} | {ref_s:.2f} |")
                    print(lines[-1], flush=True)
                    (args.out / "results.json").write_text(json.dumps(rows, indent=1))
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

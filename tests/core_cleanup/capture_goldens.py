#!/usr/bin/env python
"""Capture, compare and classify core-cleanup goldens (plans/core_cleanup P0.1).

Examples
--------
Capture the committed synthetic goldens (threads=1)::

    python tests/core_cleanup/capture_goldens.py --dataset synthetic

Determinism check (two captures must be bitwise identical)::

    python tests/core_cleanup/capture_goldens.py --dataset synthetic_small --out /tmp/g1
    python tests/core_cleanup/capture_goldens.py --dataset synthetic_small --out /tmp/g2
    python tests/core_cleanup/capture_goldens.py --compare-dirs /tmp/g1 /tmp/g2

Classify a new capture against a reference (per-step tier table)::

    python tests/core_cleanup/capture_goldens.py --classify /tmp/g_new tests/core_cleanup/goldens
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import harness  # noqa: E402

DATASET_CHOICES = ("synthetic", "synthetic_small", "synthetic_backed", "scale_25k", "scale_200k") + tuple(
    d for d in harness.LOCAL_DATASETS if d not in ("scale_25k", "scale_200k")
)


def _expand(dataset: str):
    return list(harness.SYNTHETIC_DATASETS) if dataset == "synthetic" else [dataset]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=DATASET_CHOICES, help="dataset to capture (synthetic = both synthetic sets)")
    p.add_argument("--out", type=Path, default=None,
                   help="golden root; files go to <out>/<dataset>/ (default: goldens/ for synthetic, goldens_local/ otherwise)")
    p.add_argument("--steps", default=None, help="comma-separated subset of steps (default: all golden steps of the dataset)")
    p.add_argument("--threads", type=int, default=None,
                   help="thread count (default 1 for synthetic; ACTIONET_HARNESS_THREADS or 4 for local datasets)")
    p.add_argument("--feed-from", type=Path, default=None,
                   help="golden root to rebuild each step's inputs from (isolates per-step differences)")
    p.add_argument("--compare-dirs", nargs=2, type=Path, metavar=("A", "B"),
                   help="assert two golden directories are bitwise identical")
    p.add_argument("--classify", nargs=2, type=Path, metavar=("NEW_DIR", "GOLDEN_DIR"),
                   help="print the per-step tier of NEW_DIR against GOLDEN_DIR")
    p.add_argument("-v", "--verbose", action="store_true", help="with --classify, print per-item details")
    args = p.parse_args(argv)

    if args.compare_dirs:
        a, b = args.compare_dirs
        try:
            harness.assert_dirs_equal(a, b)
        except AssertionError as exc:
            print(f"DIFFERENT: {exc}")
            return 1
        print(f"IDENTICAL: {a} == {b}")
        return 0

    if args.classify:
        new_dir, gold_dir = args.classify
        rows = harness.classify_dirs(new_dir, gold_dir)
        if not rows:
            print(f"no common datasets with goldens under {new_dir} and {gold_dir}")
            return 1
        print(harness.format_classification(rows))
        if args.verbose:
            for row in rows:
                if row["result"] is not None:
                    print(f"\n## {row['dataset']}/{row['step']}\n" + row["result"].format())
        return 0

    if not args.dataset:
        p.error("--dataset is required unless --compare-dirs or --classify is given")
    steps = [s.strip() for s in args.steps.split(",") if s.strip()] if args.steps else None
    if steps:
        unknown = [s for s in steps if s not in harness.STEPS]
        if unknown:
            p.error(f"unknown steps {unknown}; canonical names: {', '.join(harness.STEPS)}")
    status = 0
    for ds in _expand(args.dataset):
        ok, why = harness.dataset_available(ds)
        if not ok:
            print(f"SKIP {ds}: {why}")
            continue
        spec = harness.get_dataset(ds)
        ds_steps = [s for s in steps if s in spec.golden_steps] if steps else None
        if steps and not ds_steps:
            print(f"SKIP {ds}: none of {steps} are golden steps of {ds} ({', '.join(spec.golden_steps)})")
            continue
        out_root = args.out if args.out is not None else harness.default_out_root(ds)
        out_dir = harness.capture(ds, out_root=out_root, steps=ds_steps, threads=args.threads,
                                  feed_from=args.feed_from)
        total = sum(f.stat().st_size for f in out_dir.glob("*.npz"))
        print(f"captured {ds} -> {out_dir} ({total / 1e6:.2f} MB of .npz)")
    return status


if __name__ == "__main__":
    sys.exit(main())

"""Step 4 of PL_LINUX_CHECK.md: Linux small_full coordinates (one thread) against the macOS ones.

    python cross_platform.py <repo> <linux results dir> <linux coords dir> <out.md>

macOS: PL_reference (uwot) and PL6_final (the new engine as PL.6 left it); PL_gate (the engine before
PL.6, with the approximate power) is listed for completeness. Inputs are compared by SHA-256 first.
"""

import json
import sys
from pathlib import Path

import numpy as np

repo, res, coords, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
sys.path.insert(0, str(repo / "tests" / "core_cleanup"))
from harness import _procrustes_error  # noqa: E402

B = repo / "tests" / "benchmark_results" / "core_cleanup"
REFS = [("uwot", "PL_reference", "uwot"), ("actionet", "PL6_final", "actionet"), ("actionet", "PL_gate", "actionet")]
M = ("neighborhood_preservation", "label_purity", "trustworthiness")
lines = ["| Engine | macOS reference | Seed | Dims | Inputs equal | Procrustes error | "
         "d neighborhood pres. | d label purity | d trustworthiness |", "|---|---|---|---|---|---|---|---|---|"]
for engine, ref, key in REFS:
    z = np.load(B / ref / "coords_small_full.npz")
    for seed in (0, 1, 2):
        lin = json.loads((res / "runs" / f"small_full__{engine}__t1__s{seed}.json").read_text())
        mac = json.loads((B / ref / "runs" / f"small_full__{engine}__t1__s{seed}.json").read_text())
        same_in = lin["inputs_sha256"] == mac["inputs_sha256"]
        for d in (2, 3):
            ka = f"{key}_s{seed}_{d}d_t1-4-14"
            if ka not in z:
                continue
            Y = np.load(coords / "small_full" / engine / f"t1_s{seed}_{d}d.npy")
            err = _procrustes_error(Y, z[ka])
            ml, mm = lin["dims"][str(d)]["metrics"], mac["dims"][str(d)]["metrics"]
            dm = " | ".join(f"{ml[m] - mm[m]:+.4f}" for m in M)
            lines.append(f"| {engine} | {ref} | {seed} | {d}D | {'yes' if same_in else 'NO'} | {err:.4f} | {dm} |")
out.write_text("\n".join(lines) + "\n")
print("\n".join(lines))

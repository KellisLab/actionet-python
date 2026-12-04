# Core cleanup - results ledger

One section per phase, appended when the phase lands. Each section records:

- the date and both commit SHAs (parent and `src/libactionet`);
- the parity tier outcome per work item (T0/T1/T2/T3), from `tests/core_cleanup/test_goldens.py`;
- perf and RSS deltas against the P0 baseline (`tests/core_cleanup/perf_baseline.py`);
- decisions taken (with links to `DECISIONS.md` entries) and deferred items.

Template:

```markdown
## Pn - <title> (<date>)

- Parent: `<sha>` on `core-cleanup/pn-...`; libactionet: `<sha>`
- Build: <compiler>, <BLAS>, <OpenMP runtime>, <flags>

| Item | Tier | Evidence |
|---|---|---|

| Step | Dataset | Threads | Wall before -> after | Peak RSS before -> after |
|---|---|---|---|---|

Decisions: ...
Deferred: ...
```

---

## P0 - Baselines (complete except the atlas subset profile, which needs the Linux server)

- Parent: `873008f` + `b27dc23` on `core-cleanup/p0-baselines` (base `0024f6d`, `dev`); libactionet:
  `bcd3bfd` (`dev-core-cleanup`, unchanged in P0)
- Build: Apple Clang (`/usr/bin/clang++`), Release, no extra flags, `BLA_VENDOR=All` (Accelerate),
  editable scikit-build-core install rebuilt 2026-11-30 at these SHAs. Python 3.14.5, NumPy 2.5.4,
  AnnData 0.13.4.

### P0.1 Golden harness

- `tests/core_cleanup/` contains `harness.py`, `capture_goldens.py`, `test_goldens.py`,
  `test_harness.py`, `tolerances.yaml` and `README.md`. Committed goldens: `synthetic_small` (11
  steps) and `synthetic_backed` (2 steps), 4.4 MB, captured at threads=1.
- `pytest tests/core_cleanup -q`: 20 passed in 12.7 s. Two threads=1 captures are bitwise identical.
- Comparison modes: *exact* (same environment, so T0), *portable* (another platform, BLAS, thread
  count or engine; per-step policies) and *forced* (`ACTIONET_GOLDEN_TIER`). Inputs come from the
  upstream goldens, so a difference is pinned to the step that caused it.
- Thread sensitivity (threads=4 against the threads=1 goldens): every step is T0 except
  `build_network`, which is T2 because HNSW isn't deterministic across threads (Jaccard 0.9999). With
  the full chain recomputed, the steps downstream of the graph are T3.
- Not yet verified: Linux/OpenBLAS (CI), where every step runs in portable mode.

### P0.2 Perf baseline

- `tests/core_cleanup/perf_baseline.py` runs one child process per step, with prerequisites cached in
  `data/_p0_scratch/perf_cache/`.
- Official run complete (180/180 cases): `tests/benchmark_results/core_cleanup/BASELINE.md`, rendered
  from `20261201T001110Z_0024f6df/` (14 cores, 51.5 GB, Accelerate, libomp).
- `scale_200k` highlights (wall s at threads 1 / 4 / 14):
  - in-memory Halko 219 / 219 / 210 (no scaling); IRLB 69 / 48 / 42;
  - `run_action` 1218 / 490 / 213;
  - `build_network` k*nn 988 / 334 / 149 (30x the 25k time for 8x the cells);
  - backed `run_actionet` end to end 2801 / 1007 / 515 with 17-18 GB peak above baseline;
  - diffusion and layout each add about 12 GB; local coreness adds 6 GB;
  - batch correction 23-34 s at every thread count.
- `scale_25k` highlights (wall s at threads 1 / 4 / 14):

  | Step | t=1 | t=4 | t=14 | dRSS | Note |
  |---|---|---|---|---|---|
  | `reduce_kernel` IRLB (in memory) | 7.4 | 5.1 | 4.5 | 3.45 GB | Weak scaling; RSS about 4.4x the matrix (P4.6) |
  | `reduce_kernel` Halko (in memory) | 17.0 | 17.5 | 17.6 | 3.45 GB | **No thread scaling**: serial `sp_mat` products (P3.4, P4.6) |
  | `reduce_kernel_backed` (Halko) | 22.0 | 8.6 | 6.2 | 0.2-0.8 GB | |
  | `run_action` | 137.4 | 52.6 | 21.0 | 0.5-0.7 GB | 6.5x at 14 threads (P1.10, P5) |
  | `build_network` k*nn | 32.8 | 9.8 | 3.9 | 0.6 GB | |
  | `layout` 2D | 15.2 | 5.2 | 2.8 | 0.75 GB | (uwot, out of scope) |
  | `batch_correction` vanilla / grouped | 1.7 / 2.6 | 1.8 / 2.6 | 1.8 / 2.6 | 3.5 GB | **No thread scaling; 3.5 GB of copies** (P7.1) |
  | `imputation` specificity | 2.4 | 1.5 | 1.3 | 3.4 GB | |
  | `subset_backed` obs50 / var50 | 0.67 / 0.97 | | | 0.2-0.3 GB | I/O-bound |
  | `run_actionet` end to end (in memory) | 205.8 | | 34.8 | 3.6-3.9 GB | |
  | `run_actionet_backed` end to end | 227.2 | | 43.6 | 1.7-1.8 GB | |

### P0.3 CI and engine inventory

- `.github/workflows/tests.yml`: Python 3.12/3.14 x engine default/native/python on Linux conda-forge
  with OpenBLAS, plus a C++ test job. actionlint passes. Not yet run on GitHub (branch not pushed).
- Local runs on this machine:

  | Leg | Passed | Failed | Skipped | Xfailed |
  |---|---|---|---|---|
  | default | 679 | 1 | 1 | 0 |
  | native | 693 | 1 | 1 | 6 |
  | python | 676 | 4 | 1 | 0 |

  The native count includes the 20 golden tests.
- The 6 native xfails are all the layer gap from follow-ups Q5. They use the `native_gap` marker from
  `tests/conftest.py`, which applies `xfail(strict=True, raises=NativeCapabilityError)` in the native
  leg only.
- Failures that remain:
  - a stale test double, failing in all legs (now P1.13);
  - three Python-engine divergences: CSC rewritten as CSR (2 tests), and a dense subset rejecting
    unordered selectors (1 test). These are D13 in P9.9.
- Both C++ tests build and pass locally.

### P0.4 Backed-subset profile (local; atlas run pending)

- Report: `tests/benchmark_results/core_cleanup/subset_profile_2026-11-30.md`.
- Locally, on the 200k file, the native X transfer plus its fsync is about 91% of subset time, which
  contradicts P9's opening claim.
- Persist is a full rewrite (3.10 s for one `obs` column), and a pending flush makes a subset 3.0x
  slower.
- Unordered selectors are 2-3.7x slower natively (new P9.11).
- P9's priorities were re-ranked provisionally, until the atlas run.

### Findings that changed the plan

| Finding | Where it went |
|---|---|
| Truncation loss in the low-rank updates. The kernel reduction's last component is degenerate (`scale_25k`: sigma_30 37 against 184). Batch correction with 26 samples leaves 9/30 components more than 5% off. Inherited from the original ACTIONet. The ACTION change from the fix is inside the spread from changing k by one | New P4.9, P7 note; D14 (investigated; deferred until P4/P7 start) |
| Halko has 4-5% sigma error on a flat-tailed spectrum (oversampling 2) | D6 evidence |
| ACTION discrete output is very sensitive to reduction changes (ARI 0.67-0.77 between k=29, 30 and 31) | P4.9; affects how every T3 reduction change is read |
| In-memory `reduce_kernel` peaks about 4.4x the normalized matrix's size in RSS | P4.6 target |
| Grouped correction raises at the default `max_batch_frac` with 3 batches | P1.12 evidence |
| Stale test double; `benchmark_support` creates `/data/...` at import | New P1.13 |
| Sandboxed CMake compiled `ARMA_OPENMP_THREADS=1` | P2.3 evidence |
| `dev` extra missing test dependencies; `test_xicor_enrichment` not in ctest | P2.12 |
| Native path: unordered selectors slow; persist/flush dominate; LZF can't decode natively; two libhdf5 copies | P9 findings, P9.11, P9.4/D4 |
| Python-engine orientation and selector bugs; the engines give different backed normalization | P9.9, D13 |
| Native-forced runs still use the Python writer for in-memory non-X content | D16 |
| CI h5py source | D15 |

---

## P1 - Critical hotfixes (2026-12-01)

- Parent: `a71371c` on `core-cleanup/p1-hotfixes` (from `b27dc23`); libactionet: `c84fde3` on
  `core-cleanup/p1-hotfixes` (from `bcd3bfd`). Local only, not pushed.
- Build: same as P0 (Apple Clang, Release, Accelerate, libomp, `ARMA_OPENMP_THREADS=12`); one editable
  rebuild after all slices landed.

| Item | Tier | Evidence |
|---|---|---|
| P1.1 active-set iteration cap and offsets | T0 | 64-bit `active_set_max_iterations` (3e9 at p = 30M, compile-time check); `ptrdiff_t` column offsets |
| P1.2 inline small-dense kernel offsets | T0 | `small_dense::offset` in `gemv`, `symv_upper`, `rank_one_update` |
| P1.3 IRLB buffer sizes | T0 | 64-bit sizes, offsets and byte counts; `std::length_error` guard for unaddressable workspaces |
| P1.4 centrality with missing labels | T0 valid labels; X.1.3 otherwise | No hang; missing cells get 0 with a `UserWarning`; binding and C++ length/label guards; `compute_archetype_centrality` rerouted through `compute_network_centrality` (now persists) |
| P1.5 `decomp_action` k range | T0 valid range; X.1.3 otherwise | `ResACTION.k_min/k_max/col_offset`; binding slices the clamped range; empty range throws; wrapper validates and accepts `k_max=-1` (all cells) |
| P1.6 stride-safe readers | T0 | `unchecked<1>` / `c_style` readers, including the scipy-to-Armadillo sparse converter; audit of every raw-pointer read in the bindings; 38 stride tests |
| P1.7 CSC auto chunk target | T0 (planned T2 for CSC) | Orientation-independent target with a 256 MiB cap; bitwise equal across partitions; `target_chunk_nnz` property |
| P1.8 specificity walker | T0 | Uses the operator's NNZ-capped block partition |
| P1.9 diagonal fill | T0 for C++ and R; Python X.1.3 | One sparse add; Python `normalize_graph` now gets the documented fill (the converter read stale CSC arrays before; it now calls `sync()`) |
| P1.10 ACTION schedule | T0 | Largest-k-first dynamic schedule; each level bitwise equal to a standalone SPA+AA run at 1 and 4 threads |
| P1.11 deferred persist in `run_actionet` | T0 | 7 full-file rewrites -> 1; backed `inplace=False` fails early |
| P1.12 `max_batch_frac` | T3 (approved) | Effective threshold `max(frac, min(0.95, 1.5 / n_batches))`, recorded; default works for 2-4 batches; 5+ unchanged; reference fixture and existing golden items unchanged. Factor 1.5 provisional (D10) |
| P1.13 test health | tests only | Stale test double fixed; `benchmark_support` creates nothing at import (env -> `/data/actionet_benchmark` if present -> repo-local) |

Gate:
- Full suite: default 773 passed; native 767 passed + 6 expected `native_gap` xfails; python 770 passed +
  the 3 known D13 failures (P9.9).
- Goldens: all 11 steps T0 (golden-fed capture at threads 1). `batch_correction` gained a
  default-`max_batch_frac` variant; its pre-existing items are byte-identical.
- C++: ctest 5/5 (new `index_overflow`, `action_decomp`, `graph_diagonal_fill`); `test_xicor_enrichment`
  11/11. A scratch harness dumped 260 C++ outputs; all were bitwise equal before and after.

| Step | Dataset | Threads | Wall before -> after (s) | Peak dRSS before -> after (MB) |
|---|---|---|---|---|
| run_action | scale_200k | 4 / 14 | 490 -> 351 / 213 -> 197 | 3501 -> 4210 / 4530 -> 4310 |
| diffusion | scale_200k | 4 / 14 | 12.7 -> 6.4 / 10.1 -> 4.0 | 11635 -> 6132 / 11649 -> 6138 |
| run_actionet_backed total | scale_200k | 4 / 14 | 1007 -> 861 / 515 -> 474 | 16859 -> 13416 / 18468 -> 15180 |

Details: `tests/benchmark_results/core_cleanup/P1_hotfixes_perf.md`.

Decisions: D10 shipped provisional; the user kept it provisional on 2026-12-01, and the
share-relative threshold is evaluated in P7.8 (evidence in X.1.4).
P1.9's Python-visible change and the P1.4/P1.5 out-of-range behavior are listed in X.1.3.
Deferred: `decompACTION` with `k_max` above the reduction rank still aborts inside the OpenMP loop
(P5.1); index-only specificity support loads (P8).

After the push (2026-12-03):
- **GitHub CI is red on both branches, for a reason that predates P1.** The Linux conda-forge jobs share
  one libhdf5 between h5py and `_core`, so native opens of files that anndata holds open fail with a
  file-locking flag mismatch. The C++ job passes, and so do the golden tests in the default and Python
  legs (16 passed, 4 xfailed). Evidence and the fix are in P2.8.
- **Fresh pip install validated on macOS.** Both branches were installed from GitHub with only the
  package's declared dependencies (plus `psutil` and `pyyaml`). P1: 773 passed with
  `HDF5_USE_FILE_LOCKING=FALSE`; goldens 20/20; P1 against P0 T0 on all 11 steps.
- **`scale_25k` perf (P1/P0 wall, at 4 threads and at 14):**
  - `run_action`: 0.69 and 1.00;
  - `diffusion`: 0.46 and 0.38;
  - `run_actionet_backed` total: 0.77 and 0.85;
  - other steps: between 0.9 and 1.1.
- **Linux check (2026-12-03):** instructions in `linux_mkl/P1_LINUX_CHECK.md`; results in
  `linux_mkl/P1_LINUX_RESULTS.md`. P0 and P1 were each built in two configurations on a 24-core Xeon
  (GCC 13): OpenBLAS with libgomp, and MKL with libiomp5 and the optimized flags.
  - P1 suite 773 passed in both, and the native leg 767 passed plus 6 xfails. Goldens 17 passed, 3
    soft xfails.
  - P1 against P0: T0 on all 11 steps, including the full `scale_25k` chain.
  - `scale_200k` P1/P0 wall at 4 threads and at 48:
    - `run_action` 0.65-0.69 and 0.98-0.99;
    - `diffusion` 0.65-0.66 and 0.53, with 0.43x the memory;
    - backed `run_actionet` total 0.79-0.81 and 0.73-0.75, with 4.3-4.5 GB less memory.
  - No regressions. A repeated-trial A/B in both orders shows that the small `reduce_kernel` deltas
    are drift.
  - Configs: MKL and OpenBLAS are within 4% with the same flags. `-march=native` alone gives the
    optimized build's gains (`build_network` 1.6x faster from the hnswlib SIMD kernels, `run_action` 12% faster).
    The other `install_optimized.sh` flags make Halko 21% slower, IRLB 13% and batch correction
    9-15% (P2.11).
  - Four pre-existing build issues go to P2:
    - MKL headers missing, so the build uses the generic `cblas.h`;
    - the MKL `_core` RUNPATH needs the oneAPI environment;
    - LTO `-Wodr` warnings, which confirm P2.1;
    - libgomp detection on Ubuntu.

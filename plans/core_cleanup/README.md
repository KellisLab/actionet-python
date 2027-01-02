# Core cleanup and optimization program

Date: 2026-11-30
Status (2027-01-01): P0-P7 and PI are complete. P8 and P9 are complete on Linux and macOS, audited and merged into `dev-core-cleanup`. PL removed uwot in Stage 3 (2027-01-01), merged into `dev-core-cleanup` on 2027-01-02; `actionet-r`'s adoption is the one PL item left.

| Phases | State | Branch |
|---|---|---|
| P0-P5 with P5.B and the P0-P5 audit | Complete, checked on Linux | `dev` (since 2026-12-26) |
| P6, P7, D22 (no thread contention between the SVD and OpenBLAS) | Complete, checked on Linux | `dev-core-cleanup` |
| P6-7 audit, vendored-code update, PI and its audit | Complete, checked on Linux | `dev-core-cleanup` |
| P8 (without slice E, dense files; with faster backed normalization) | Complete, checked on Linux with GCC, Clang, MKL and `actionet-r` ([linux_mkl/P8_LINUX_RESULTS.md](linux_mkl/P8_LINUX_RESULTS.md)). Audited on 2026-12-31 ([RESULTS.md](RESULTS.md), "Audit after P8"). Checked on macOS ([P8_MACOS_RESULTS.md](P8_MACOS_RESULTS.md)). CI passes | `dev-core-cleanup` (since 2026-12-31) |
| P9 (without lazy opening, P9.3) | Complete, checked on macOS and on Linux with the atlas ([linux_mkl/P9_LINUX_RESULTS.md](linux_mkl/P9_LINUX_RESULTS.md)): backed rewrites keep the user's edits; subsets, saves and filters are faster ([RESULTS.md](RESULTS.md), "P9"). Plan and decisions: [P9_IMPLEMENTATION_PLAN.md](P9_IMPLEMENTATION_PLAN.md). Files that are not in the page cache are read ahead on Linux since the check (Finding 1). Those changes were tested on macOS too ("macOS after the Linux check"). Audited on 2026-12-31, with the fixes and support for anndata 0.14 ([RESULTS.md](RESULTS.md), "Audit after P9"). CI passes | `dev-core-cleanup` (since 2026-12-31) |
| PL | **uwot removed (Stage 3, 2027-01-01).** Stage 1 (the new engine, opt-in; PL.5 gate, PL.6 defaults, the Linux check [linux_mkl/PL_LINUX_RESULTS.md](linux_mkl/PL_LINUX_RESULTS.md)) was merged on 2027-01-01. The maintainer signed off on the field tests the same day, closing Stage 2 ([PL_FIELD_TESTS.md](PL_FIELD_TESTS.md)). Stage 3 deleted every uwot and pcg file and their glue, left one engine with no selector, removed the uwot-only arguments without a deprecation period, and added `THIRD_PARTY_NOTICES.md` and PEP 639 `license-files`. The new engine's outputs are bitwise unchanged; the `layout` and `colors` goldens are the new engine's. `actionet-r`'s adoption follows separately ([PL_umap_layout.md](PL_umap_layout.md), ledger D24) | `dev-core-cleanup` (Stage 1 since 2027-01-01, Stage 3 since 2027-01-02); CI passes |

**Before P8 and PL:** the checks of [linux_mkl/PRE_P8_LINUX_CHECK.md](linux_mkl/PRE_P8_LINUX_CHECK.md) ran on 2026-12-29 ([linux_mkl/PRE_P8_LINUX_RESULTS.md](linux_mkl/PRE_P8_LINUX_RESULTS.md)).
The last two are done too: the OpenBLAS ACTION workflow (check 7) passed on GitHub on 2026-12-29 and 2026-12-31 with both builds of OpenBLAS, and the atlas subset profile (check 10) ran on 2026-12-31 with P9. Merging `dev-core-cleanup` into `dev` is a separate step that needs approval.

The D13 gaps of the `python` engine and the gaps of the `native` one were closed in P9; no backed test is an expected failure any more. Results are in [RESULTS.md](RESULTS.md). PL (UMAP
layout rewrite) was added on 2026-12-13 and took over P6's layout slice.

This directory holds the phased plan for a cleanup, bug-fix, speed/memory, and GPU-seam pass over the
`run_actionet()` core path and the routines around it:
- kernel reduction and SVD;
- ACTION;
- network construction and downstream steps;
- batch correction and imputation;
- backed compute operators;
- backed subset, read, and persist;
- the Python/C++ boundary and build;
- the network layout (UMAP).

The whole uwot repository is GPL-3, so every uwot-derived file in libactionet is treated as GPL-3,
whatever its header says (maintainer decision, 2026-12-10). PL removes all of it and replaces it with
an independent UMAP layout, under a provenance protocol: a cited spec, a fresh implementer, and an
independence scan. IRLB had the same problem (derived from the GPL-3 R package `irlba`); it has been
deleted and replaced by a clean-room Thick-Restart Block Golub-Kahan-Lanczos solver in PI
([PI_irlb_cleanroom.md](PI_irlb_cleanroom.md), [PI_lanczos_spec.md](PI_lanczos_spec.md)), passing its
token-shingle independence audit on 2026-12-28.

Each phase file is self-contained so it can be delegated on its own. Each one lists scope, file ownership,
evidence, work items, tests, validation commands, acceptance criteria, and the `DECISIONS.md` and doc
updates it owes.

## Branches

| Repo | Branch | Base | Base commit |
|---|---|---|---|
| `actionet-python` (parent) | `dev-core-cleanup` | `dev` | `0024f6d` |
| `libactionet` (submodule `src/libactionet`) | `dev-core-cleanup` | `dev` | `bcd3bfd` |

Both branches are pushed to `origin`.

**History rewritten on 2026-12-31.** Co-author lines were removed from the commit messages, so every commit from P8 slice D3 on has a new hash with the same content. These
files name the new ones. GitHub shows runs from before that under the earlier hashes, and so do builds and raw data.
- Parent, earlier -> now: `9cfa73a` -> `bc78403`, `be96ad3` -> `2745237`, `f088834` -> `85d586b`, `94010db` -> `a374e7f`, `bfbd54d` -> `cebc305`, `9f8a6c4` -> `296f4c3`, `b87bb62` -> `908e1be`, `de1f1f1` -> `2f8fd9d`.
- libactionet: `2fe7f75` -> `7dd6558`, `f64f46b` -> `621ccfd`, `36bf7a1` -> `09e0f9b`, `f40a35e` -> `fddeb4f`, `54087ac` -> `eed8a96`, `e51b511` -> `150e4ab`, `e50a863` -> `38b9d99`.

Rules:

- C++ changes are committed in the submodule on `dev-core-cleanup`. The parent then commits the updated
  submodule pointer in the same logical change, so Python never builds against a mismatched core.
- Phase work happens on short-lived topic branches cut from `dev-core-cleanup` in both repos. Name them
  the same in both repos, for example `core-cleanup/p1-hotfixes`, and merge them back into
  `dev-core-cleanup`. Merging `dev-core-cleanup` into `dev` is a separate, human-approved step.
- Line numbers in these files were taken at the base commits above. Re-check them before editing,
  because earlier phases shift lines.

## Phase index

| Phase | File | Primary repo | Summary |
|---|---|---|---|
| P0 | [P0_baselines_and_ci.md](P0_baselines_and_ci.md) | parent | Golden/perf harness, native-engine CI job, atlas subset profile |
| P1 | [P1_critical_hotfixes.md](P1_critical_hotfixes.md) | both | Small fixes for crashes, hangs, silent corruption, and out-of-memory, with tests |
| P2 | [P2_build_abi_hygiene.md](P2_build_abi_hygiene.md) | both (mostly CMake) | OpenMP/Armadillo ODR fix, thread cap, visibility, MKL, HDF5, packaging |
| P3 | [P3_shared_cpp_seams.md](P3_shared_cpp_seams.md) | both | `ExecutionPolicy`, safe OpenMP loops, zero-copy views, parallel sparse kernels, marshalling |
| P4 | [P4_kernel_reduction_svd.md](P4_kernel_reduction_svd.md) | both | Portable RNG, IRLB robustness, block QR, unified Halko driver, zero-copy sparse SVD |
| P5 | [P5_action.md](P5_action.md) | both | ACTION robustness, zero-copy I/O, AA/active-set hygiene, GPU kernel seam |
| P6 | [P6_network_downstream.md](P6_network_downstream.md) | both | Faster JSD kernel, edge assembly, copy-free diffusion and coreness, float32 graph, deterministic option, pipeline messages (layout and colors moved to PL) |
| PL | [PL_umap_layout.md](PL_umap_layout.md) | both (+ `actionet-r` glue) | Remove all uwot-derived code; independent UMAP layout on the P3 seams; zero-copy, cancellable, deterministic across thread counts |
| PI | [PI_irlb_cleanroom.md](PI_irlb_cleanroom.md) | both | Complete (2026-12-28): clean-room Thick-Restart Block Lanczos SVD (`ALG_LANCZOS`, `"lanczos"`), shared `CpuOperatorBackend`, block-only `MatrixOperator`, `cache_transpose()` deleted, pybind consolidation. Audited the same day: C++ `tol`, cleanup, corrected benchmarks ([RESULTS.md](RESULTS.md), "PI audit") |
| P7 | [P7_batch_correction_imputation.md](P7_batch_correction_imputation.md) | both | One orthogonalization core, designs without dense matrices, reproducible history columns, semantics fixes, batched imputation |
| P8 | [P8_backed_compute_operators.md](P8_backed_compute_operators.md) | both | Exact log1p, decode rewrite, row-parallel kernels, fused Halko, prefetch, selective reads; then the backed solver default and Lanczos block size (from the PI audit) |
| P9 | [P9_backed_subset_read_persist.md](P9_backed_subset_read_persist.md) | parent (+ native I/O) | Rewrites that keep the user's edits; faster subset transfers, persist and filter; raw-chunk copies |
| X | [X_decisions_docs_r_coordination.md](X_decisions_docs_r_coordination.md) | both | `DECISIONS.md` entries, doc updates, R front-end follow-ups |

```mermaid
flowchart TD
    P0["P0 Baselines and CI"] --> P1["P1 Critical hotfixes"]
    P0 --> P2["P2 Build and ABI hygiene"]
    P1 --> P3["P3 Shared C++ seams"]
    P2 --> P3
    P3 --> P4["P4 Kernel reduction and SVD"]
    P3 --> P5["P5 ACTION"]
    P3 --> P6["P6 Network and downstream"]
    P3 --> P7["P7 Batch correction and imputation"]
    P3 --> P8["P8 Backed compute operators"]
    P3 --> PL["PL UMAP layout rewrite"]
    P4 --> PI["PI Clean-room Lanczos"]
    PI --> P8
    P6 --> P7
    P6 --> PL
    P1 --> P9["P9 Backed subset, read, persist"]
    P0 --> P9
```

Notes on dependencies:

- P1 and P2 can run in parallel once the P0 harness exists. P1 items are independent of each other.
- P4, P5, P6, P7 and P8 each depend on P3. Each also has a "pre-P3" slice that can land earlier (marked in each file).
- P7's batched imputation relies on P6's diffusion, which prepares a graph without copying it. P8's fused Halko uses the unified Halko driver from P4.
- P9 is mostly Python I/O. It depends only on P0 (profiling evidence) and P1 (deferred-persist fix).
- PL's code depends only on P3. It took over P6's layout items, and its reference layouts start from P6's graphs.
- P8 and PL can run in parallel: they share no source files. Both edit `DECISIONS.md`, `RESULTS.md`, `vendor/vendored.toml` and the C++
  `tests/CMakeLists.txt`.

## Parity tiers

Every work item declares one tier. Tests must enforce it.

| Tier | Meaning | Typical check |
|---|---|---|
| T0 | Bitwise-identical outputs | `np.array_equal` / exact compare against the P0 goldens |
| T1 | Identical discrete decisions (SPA picks, archetype assignment, graph edge set); C/H numerically equal | ACTION contract: `rtol=1e-8, atol=1e-10` |
| T2 | Tolerance-level change (summation order, parallel reduction, QR variant) | Per-item tolerance stated in the phase file; singular value correlation >= 0.999999 for SVD |
| T3 | Intentional output change | Needs a `DECISIONS.md` entry, regenerated references, and a changelog note. Items 1-9 below were approved on 2026-11-30, item 10 on 2026-12-10 |

T3 items approved for this program, each landing in its own phase:

1. Portable Halko sketch RNG (P4).
2. Fused backed Halko and kernel terms, 14 to 7 passes (P8, driver in P4).
3. Tolerance-level kernel changes: parallel sparse products, diffusion SpMM, JSD entropy precompute, block QR (P3, P4, P6, P7, P8).
4. Exact zero-preserving `log1p` replacing `fastlog` in lazy transforms (P8).
5. Lazy non-X elements for backed AnnData (P9). Left out (user, 2026-12-31).
6. float32 `obsp` graph weights (P6).
7. `max_batch_frac` validation and diagnostic semantics (P1).
8. Smoothing and PCA imputation on corrected reductions undo only the centering columns (P7).
9. Sign orientation after `perturbedSVD` (P4).
10. New UMAP layout, which changes the `layout` and `colors` outputs (PL). Approved in principle on
    2026-12-10; the final sign-off is at the PL.5 quality gate.
11. Direct solves for the kernel reduction and every correction, in place of the truncated Brand update
    (P4.9). Approved on 2026-12-24.
12. Halko oversampling 10, was 2 (P4.5, D6). Approved on 2026-12-25.
13. ACTION `k_max` clamped to the reduction dimension (P5.1). Changes output only for `k_max` above
    `n_components`. Approved on 2026-12-25.
14. Batch correction with missing batch labels raises, as grouped correction does (P7.4, D1). Approved on 2026-12-27.
15. Reproducible correction columns in `varm[*_A]` and `obsm[*_B]` (P7.2, D20). Approved on 2026-12-27.
16. Dominance threshold of within-group correction relative to each batch's share of cells (P7.8, D21). Approved on
    2026-12-27.
17. Last digits of every IRLB result on sparse and backed input (D22). T1. Approved on 2026-12-27.
18. Clean-room Thick-Restart Block Lanczos SVD replacing GPL-3 IRLB (`ALG_IRLB -> ALG_LANCZOS`,
    `svdIRLB -> svdLanczos`, `"irlb" -> "lanczos"`), shared `CpuOperatorBackend`, block-only
    `MatrixOperator`, and deletion of `cache_transpose()` (PI). T3 for all Lanczos solves; T0 for
    dense Halko. Completed 2026-12-28.
19. ACTION `k_max` lowered to the numerical rank of the reduction (P5, "Rank tolerance"). Changes output only for low-rank
    reductions. Approved on 2026-12-28.
20. Normalization of layers in memory of backed objects, and of the Python engine, rounds once like the native engine (P9.9). Last
    digit of about 6% of the float32 values. Approved on 2026-12-31.
21. Node colors from an oriented SVD (D17, taken out of PL.6). Changes `colors` wherever LAPACK returned a vector with the other
    sign. Approved on 2026-12-31.

## Evidence labels

Each finding is tagged with how firm its evidence is:

- **Verified**: the planning agent read the cited code and confirmed the claim.
- **Reported**: comes from a subagent audit with file:line evidence, but was not re-read by the planning
  agent. The implementer must confirm it before changing code. If it is wrong, record that in the phase
  file rather than forcing a change.

## Non-negotiable constraints (from `context/`)

- Read `context/AGENT_PLAYBOOK.md`, `context/PROJECT_CONTEXT.md` and `context/DECISIONS.md` before
  starting any phase. Do not re-litigate recorded decisions except through the approved T3 items above.
- OpenMP is a hard requirement. Builds must work in de-containerized conda/venv environments with
  GCC or Clang.
- Public SVD algorithms are `lanczos` and `halko` only (`irlb` was replaced by clean-room Block Lanczos in PI). GPU is an execution backend, not an algorithm.
- Backed I/O safety boundaries (`plans/NATIVE_HDF5_BACKED_IO_CLEANUP_FOLLOWUPS.md` section 6):
  - atomic publication;
  - source read-only policy;
  - fingerprint verification;
  - exact transfer dtypes;
  - ordered selector semantics, including duplicates and reordering;
  - filter preflight before mutation;
  - sparse orientation preservation;
  - no `hid_t` across the Python boundary;
  - no concurrent HDF5 calls under OpenMP.
- R parity: `libactionet` APIs consumed by `actionet-r` keep their current signatures as shims. New
  typed or struct APIs sit alongside them. Each shim kept for R is logged in `src/libactionet/TODO.md`.
- ACTION reproducibility contract: identical discrete decisions under a controlled input, and C/H
  compared at `rtol=1e-8, atol=1e-10` (DECISIONS "ACTION numerical decision stability").
- No uwot-derived code, in any phase (maintainer decision, 2026-12-10). Layout work follows PL's
  provenance protocol: the implementer works from PL's spec and its cited sources, never from uwot
  or umappp.

## Common build and test commands

```bash
# From the parent repo root, with the project venv active (.venv, Python 3.14)
pip install -e ".[dev]" -v            # rebuilds the extension (scikit-build-core, Release)
pytest tests/ -q                      # full Python suite
pytest tests/backed -q                # backed I/O suite
ACTIONET_BACKED_IO_ENGINE=native pytest tests/backed -q   # native-engine strict run (P0 adds this to CI)

# libactionet C++ tests (from src/libactionet)
cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build -j
./build/tests/test_xicor_enrichment && ./build/tests/test_h5ad_matrix_io
```

Benchmarks live in `tests/benchmark_*.py` and are opt-in (`-m benchmark`). P0 adds a per-step
golden/perf harness that every later phase uses to state its parity tier and performance delta.

## Definition of done for every phase

1. Every work item is either implemented with its tier-appropriate test, or explicitly deferred in the
   phase file with a reason.
2. The full Python suite passes, plus the C++ tests if the submodule changed.
3. The P0 harness is re-run, and the parity tier and the perf/RSS delta are recorded in the phase file's
   "Results" section.
4. The `DECISIONS.md`, docs and `TODO.md` updates listed in the phase file are made (see also `X_*`).
5. The submodule pointer is updated in the parent, and both repos are committed on matching topic branches.

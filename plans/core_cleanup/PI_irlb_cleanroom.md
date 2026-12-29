# PI: clean-room replacement for IRLB

**Status:** complete (2026-12-28). Recorded 2026-12-28; specification in [PI_lanczos_spec.md](PI_lanczos_spec.md); full results in [RESULTS.md](RESULTS.md) ("PI").
Audited the same day (`core-cleanup/pi-audit`); both are merged into `dev-core-cleanup`, not in `dev` yet.
**Linux (2026-12-29):** passes with OpenBLAS, MKL and `actionet-r`, and is 1.1-2.3x faster than IRLB on real data. Small sparse input was up to about
15x slower at 48 threads with libgomp; after a fix it takes up to 2.4x as long as with IRLB, tens of ms ([linux_mkl/PRE_P8_LINUX_RESULTS.md](linux_mkl/PRE_P8_LINUX_RESULTS.md), Finding 1).
**Topic branch:** `core-cleanup/pi-lanczos-svd`, in both repos.

## Why

- **License.** libactionet's IRLB was derived from the C code of the R package `irlba`, which is GPL-3 (confirmed by the
  maintainer, 2026-12-28). The package declares MIT. Replacing it removes the GPL-3 SVD dependency (leaving only uwot / phase PL before the package is MIT/BSD-only).
- **Quality.** The backend grew by patching that code. A clean-room block method built directly on our parallel sparse/dense kernels and shared `CpuOperatorBackend` is both cleaner and substantially faster.

IRLB was the default for in-memory sparse input in `run_svd`, `reduce_kernel` and the corrections; `actionet-r` uses the same core.

## Scope

- Replaced `src/decomposition/svd_irbla.cpp` and `include/decomposition/svd_irbla.hpp` (deleted in `src/libactionet/`).
- Traced moved code since the first import (`473ce1d`): removed the single-vector broken-arrow helper `svd_lanczos` in
  `utils_internal/utils_decomp.{hpp,cpp}`; retained the in-house MIT helpers (`svd_small` / `svd_bidiagonal_` and `kernels/dense_kernels`, authored in D22 commits `5b8d87c`/`2080449`).
- Audited `_EXCLUDE/extra/` (updated `_EXCLUDE/extra/r_wrapper_ext.cpp`). *Correction (PI audit, 2026-12-28):* this line also
  listed `wrappers_r/`. That directory was deleted on 2026-07-21 (`3b71a8b`), before PI, so there was nothing there to audit.
- Rewriting git history is out of scope, as in PL.

## Provenance rules

Followed the protocol in [PL_umap_layout.md](PL_umap_layout.md): a spec with cited sources ([PI_lanczos_spec.md](PI_lanczos_spec.md)), an independent spec reviewer, a fresh implementer who saw only the spec after `svd_irbla.{hpp,cpp}` was deleted, and a separate independence reviewer who compared old and new code.

- **Off limits for the spec and the implementer:** `irlba`, our retired IRLB code and its history, and
  [CppIrlba](https://github.com/libscran/irlba). CppIrlba is MIT, but its README says it is derived from irlba's C code.
- **Implementer:** a fresh agent who had not read any of these.
- **Authoritative sources used in the spec:**
  - Golub and Kahan (1965), Lanczos bidiagonalization (`[GK65]`);
  - Golub, Luk and Overton (1981), block Lanczos SVD (`[GLO81]`);
  - Daniel, Gragg, Kaufman and Stewart (1976), DGKS reorthogonalization (`[DGKS76]`);
  - Wu and Simon (2000), thick-restart Lanczos (`[WS00]`);
  - Baglama and Reichel (2005), augmented restarted Lanczos bidiagonalization (`[BR05]`, published equations only);
  - Hernandez, Roman and Tomas (2008), parallel restarted Lanczos SVD (`[HRT08]`).

## Decisions taken

1. **Method:** **Thick-Restart Block Golub-Kahan-Lanczos** (`block_size = 8`, `w = 64` at `k = 30`, full two-sided per-column DGKS, scale-invariant breakdown recovery, non-locked cluster-guarded thick restart) in `include/decomposition/lanczos_driver.hpp` and `include/decomposition/svd_lanczos.{hpp,cpp}`.
2. **Name:** Renamed cleanly from `irlb` to `lanczos`: `ALG_IRLB = 0` -> `ALG_LANCZOS = 0`, `svdIRLB` -> `svdLanczos`, Python `algorithm="irlb"` -> `algorithm="lanczos"` (allowed set `{auto, halko, lanczos}`). Auto-selection structure unchanged: sparse in-memory -> `"lanczos"`, dense in-memory -> `"halko"`, backed HDF5 -> `"halko"`.
3. **Order & module consolidation:** Landed before P8 and the GPU backend on the shared `CpuOperatorBackend` (`include/decomposition/svd_backend.hpp`), unifying `lanczos_driver.hpp` and `halko_driver.hpp`. Made `MatrixOperator` block-only (`matvec`/`rmatvec` are non-virtual 1-column wrappers over `matmat`/`rmatmat`, deleting 10 overrides), made `RightFilteredOperator` block filters honor `Engine::Team`, deleted `SparseMatrixOperator::cache_transpose()` / `mirror_` / pybind `caches_transpose()`, consolidated 9 pybind SVD/kernel entry points into 3 (`_core.run_svd`, `_core.reduce_kernel`, `_core.reduce_kernel_from_svd`), and removed `orthogonalization.cpp`'s `k_solve = k + 2` special case.

## Contracts verified

From `context/DECISIONS.md` ("SVD algorithm strategy"):

- **Accuracy:** singular values within 1e-6 of ARPACK, like retired IRLB. *Correction (PI audit):* not better everywhere. Measured
  side by side, Lanczos is less accurate on `scale_25k` at `k = 30` (`1.5e-7` vs `5e-9`) and after batch correction (`3.1e-9` vs
  `7e-13`), equal in the kernel, and more accurate at `k = 50` and on the flat spectrum (max relative error vs ARPACK, as first recorded: `1.45e-7` on `scale_25k` `run_svd`, `1.25e-8` on `reduce_kernel`, `3.11e-9` on `correct_batch_effect` with `7.7e-15` leakage, `2.09e-9` / `1.39e-9` on synthetic flat spectrum at `k = 30 / 50`).
- **Thread-count determinism (D22):** bitwise identical across thread counts on sparse and backed-sparse operators via `Engine::Team` in `CpuOperatorBackend`, with zero BLAS/LAPACK calls and zero thread-pool contention.
- **Diagnostics & partial SVD:** `svd_converged`, `svd_n_restarts`, `svd_n_matvec`, `RuntimeWarning`, and valid partial SVD at `max_iter` preserved.
- **Portability & safety:** seeded `mt19937_64` + `aarand` start blocks, `orient_svd` signs, `CancellationScope` / Ctrl-C, and `check_svd_request` / `check_svd_axis_dimensions` / workspace overflow guards preserved.
- **Operators:** dense, sparse, backed, and right-filtered operators supported uniformly via `CpuOperatorBackend`.
- **Speed & memory:** faster and lower-memory than retired IRLB everywhere — e.g. `scale_200k` sparse `run_svd` `3.92-4.10 s` (`+222 MB`, `0.035x`) vs old IRLB `7.98 s` (`+6.5 GB`, `1.05x`), `reduce_kernel` `3.81 s` (`+277 MB`, saving 5.9 GB / 22.3x overhead vs mirror), `correct_batch_effect` `6.03 s` (`+541 MB`) vs `12.31 s` (`+5.85 GB`), synthetic flat spectrum `1.4-1.5x` faster (first recorded as
  18-19x, against an outdated IRLB timing), backed sparse `4.1-4.4x` faster. Side-by-side table: [RESULTS.md](RESULTS.md), "PI audit".

## Results & sign-off

- **Independence audit:** passed (2026-12-28). Against original GPL-3 import (`5785927:svd_irbla.cpp`): 27 shared 5-grams (Jaccard `0.0048`) and 2 shared 8-grams (`i = 0 ; i < n ;`, `std :: min ( m , n )`), zero algorithmic overlap. Against pre-deletion `HEAD`: pooled 5-gram Jaccard `0.0343` (209 shared), 8-gram Jaccard `0.0107` (81 shared), all public API / Armadillo boilerplate or in-house MIT helpers from `5b8d87c`/`2080449`. Zero forbidden symbols in active source. Full sign-off in [PI_lanczos_spec.md](PI_lanczos_spec.md) §10.2.
- **Full benchmark tables & ledger:** [docs/svd_algorithm_benchmark.md](../../docs/svd_algorithm_benchmark.md) and [RESULTS.md](RESULTS.md) ("PI").
- **Decisions & R follow-up:** `context/DECISIONS.md`, `src/libactionet/context/DECISIONS.md`, and `src/libactionet/TODO.md` (T3 for all Lanczos solves; `actionet-r` updates `ALG_IRLB -> ALG_LANCZOS`, `svdIRLB -> svdLanczos`, `"irlb" -> "lanczos"`).

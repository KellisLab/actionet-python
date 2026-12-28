# PI: clean-room replacement for IRLB

**Status:** to-do, not scheduled. Recorded 2026-12-28.

## Why

- **License.** libactionet's IRLB is derived from the C code of the R package `irlba`, which is GPL-3 (confirmed by the
  maintainer, 2026-12-28). The package declares MIT. Until this is replaced, treat builds as containing GPL-3 code, as with uwot:
  phase PL alone does not make the package MIT/BSD-only.
- **Quality.** The backend grew by patching that code. A design made for our operators and threading could probably be better.

IRLB is the default for in-memory sparse input in `run_svd`, `reduce_kernel` and the corrections. `actionet-r` uses the same core.

## Scope

- Replace `src/decomposition/svd_irbla.cpp` and `include/decomposition/svd_irbla.hpp` (paths in `src/libactionet/`).
- Trace the code that has moved out of them since the first import (`473ce1d`). Candidates: `svd_lanczos` in
  `utils_internal/utils_decomp`, and the vector helpers in `kernels/dense_kernels` (D22). Replace whatever is derived.
- Check `_EXCLUDE/extra/` and `wrappers_r/` for copies.
- Rewriting git history is out of scope, as in PL.

## Provenance rules

Follow the protocol in [PL_umap_layout.md](PL_umap_layout.md): a spec with cited sources, an implementer who sees only the spec, and
a separate reviewer who compares old and new code.

- **Off limits for the spec and the implementer:** `irlba`, our current IRLB code and its history, and
  [CppIrlba](https://github.com/libscran/irlba). CppIrlba is MIT, but its README says it is derived from irlba's C code.
- **Implementer:** a fresh agent or person who has not read any of these.
- **Candidate sources** (check each license before reading code):
  - Baglama and Reichel (2005), the paper behind the method;
  - Golub and Kahan (1965), Lanczos bidiagonalization;
  - Wu and Simon (2000), thick restart; Simon and Zha (2000), one-sided reorthogonalization;
  - Hernandez, Roman and Tomas (2008), restarted Lanczos SVD in SLEPc;
  - Musco and Musco (2015), randomized block Krylov.

## Decide first

1. **Method.** Either restarted Lanczos again, or a block method. Our sparse kernels are much faster on blocks than on single
   vectors, so block Krylov or block Lanczos deserves a prototype. A third option is to drop IRLB and use Halko with more
   iterations; `docs/svd_algorithm_benchmark.md` has its current accuracy and speed.
2. **Name.** Whether `algorithm="irlb"` keeps its name if the method changes.
3. **Order.** Before the public MIT release. Coordinate with P8 (fused backed passes) and the GPU plan, which share the operators.

## Contracts to keep

From `context/DECISIONS.md` ("SVD algorithm strategy"):

- Accuracy at least that of today's IRLB, on the matrices of `docs/svd_algorithm_benchmark.md`.
- Bitwise the same result for every thread count on sparse input (D22), and no competition with BLAS threads.
- Convergence diagnostics (`svd_converged`, `svd_n_restarts`, `svd_n_matvec`), the warning, and a valid partial SVD at the iteration limit.
- Seeded and portable start vectors, oriented signs, Ctrl-C, and errors for invalid requests.
- Dense, sparse, backed and right-filtered input through `MatrixOperator`.
- Time and peak memory no worse than now on `scale_25k` and `scale_200k`.

Before removing anything, capture reference results, timings and memory. Results will change (T3), so this needs a `DECISIONS.md` entry, new
goldens and an R note. Existing tests: `tests/test_svd_robustness.py`, `test_irlb_svd_parity.py`, `test_direct_reduction.py`; C++
`test_dense_kernels`, `test_decomp_utils`, `test_kernel_correction`, `test_index_overflow`.

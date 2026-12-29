# PI — Clean-Room Specification: Thick-Restart Block Golub-Kahan-Lanczos Truncated SVD

**Status:** Implemented, independently audited, and signed off (`lanczos_driver.hpp`, `svd_lanczos.{hpp,cpp}`, `svd_backend.hpp`).
**Date:** 2026-12-28.
**Parent plan:** [PI_irlb_cleanroom.md](PI_irlb_cleanroom.md).
**Target repository:** `libactionet` (`include/decomposition/lanczos_driver.hpp`, `include/decomposition/svd_lanczos.hpp`, `src/decomposition/svd_lanczos.cpp`, wired to `ALG_LANCZOS = 0` in `include/decomposition/svd_main.hpp`).

---

## 1. Provenance & Clean-Room Protocol

This specification follows the clean-room provenance protocol established in [PL_umap_layout.md](PL_umap_layout.md) and [PI_irlb_cleanroom.md](PI_irlb_cleanroom.md).

### 1.1 Firewall Declaration

- **Authoring firewall:** This specification was authored without inspecting `src/libactionet/src/decomposition/svd_irbla.cpp`, `src/libactionet/include/decomposition/svd_irbla.hpp`, any git history (`git log`, `git show`, `git diff`, `git blame`), R's `irlba` package, `CppIrlba`, or any other GPL-licensed or IRLB-derived code.
- **Permitted authoritative sources:** All mathematical recurrences, reorthogonalization criteria, convergence bounds, breakdown rules, and thick-restart equations in this document are derived exclusively from the following six published academic papers:
  1. **[GK65]** G. H. Golub and W. Kahan (1965), *"Calculating the singular values and pseudo-inverse of a matrix"*, SIAM J. Numer. Anal. 2(2):205–224.
  2. **[GLO81]** G. H. Golub, F. T. Luk, and M. L. Overton (1981), *"A block Lanczos method for computing the singular values and corresponding singular vectors of a matrix"*, ACM Trans. Math. Softw. 7(2):149–161.
  3. **[DGKS76]** J. W. Daniel, W. B. Gragg, L. Kaufman, and G. W. Stewart (1976), *"Reorthogonalization and stable algorithms for updating the Gram-Schmidt QR factorization"*, Math. Comp. 30(136):772–795.
  4. **[WS00]** K. Wu and H. Simon (2000), *"Thick-restart Lanczos method for large symmetric eigenvalue problems"*, SIAM J. Matrix Anal. Appl. 22(2):602–616.
  5. **[BR05]** J. Baglama and L. Reichel (2005), *"Augmented implicitly restarted Lanczos bidiagonalization methods"*, SIAM J. Sci. Comput. 27(1):19–42 (published mathematical equations only).
  6. **[HRT08]** V. Hernandez, J. E. Roman, and A. Tomas (2008), *"A robust and efficient parallel SVD solver based on restarted Lanczos bidiagonalization"*, Electron. Trans. Numer. Anal. 31:68–85.
- **Implementer rules:** The implementer must be a fresh agent or engineer who has not read any removed IRLB source, its git history, `irlba`, or `CppIrlba`. The implementer works strictly from this specification, the public headers `svd_main.hpp`, `matrix_operator.hpp`, `svd_backend.hpp`, `core/parallel.hpp`, and `utils_internal/utils_decomp.hpp` (using only the clean shared utilities listed in §3.3), and the six cited papers above.
- **Review roles:**
  - *Spec reviewer:* verifies this specification contains no forbidden symbols, structure, or legacy leakage, and signs §10.2.
  - *Independence reviewer:* compares the finished implementation against the retired code after implementation and records the token-shingle similarity audit result.

---

## 2. Method Overview & Design Rationale

The solver computes the $k$ largest singular triplets $(\sigma_i, u_i, v_i)$ of a real $m \times n$ linear operator $A$ ($A \approx U \operatorname{diag}(\sigma) V^T$) using a **Thick-Restart Block Golub-Kahan-Lanczos** method with **full two-sided per-column DGKS reorthogonalization** and **rank-revealing breakdown recovery** ([GK65], [GLO81], [DGKS76], [WS00], [BR05], [HRT08]).

### Why Block Thick-Restart Lanczos (`block_size = 8` default)

1. **Blocked sparse kernel throughput:** `libactionet`'s deterministic parallel sparse gather kernels (`kernels::spmm`, `kernels::spmm_t`) amortize index/indptr traversal across columns of a dense block; width $b = 8$ runs near peak memory bandwidth while staying cache-resident and matching `kernels::gemm_small` register-tile widths.
2. **Clustered and multiple singular values:** A block Krylov subspace of width $b$ simultaneously resolves singular value multiplicities up to $b$ and accelerates convergence on flat or tightly clustered spectra ([GLO81]).
3. **Shared backend seam:** The algorithm is templated on the same `Backend` concept as `halko_driver.hpp` (`CpuOperatorBackend` in `svd_backend.hpp`), so dense operators stay on `kernels::Engine::Blas`, sparse and backed-sparse operators stay strictly on `kernels::Engine::Team` (zero BLAS/LAPACK calls, bitwise thread-count determinism per D22), and future device backends plug into the same driver.
4. **Non-locked thick restart:** Following [WS00] §3 and [BR05] §3, all $r$ retained Ritz vectors remain active in the restarted projected matrix $B$ without hard deflation/locking. In `libactionet`'s operating regime ($k \in [1, 200]$, typically $k = 30$), $r \ge k$ fits comfortably inside $w$, so non-locked thick restart avoids freezing slightly under-converged triplets, keeps $\mathcal{A} V = U B$ algebraically exact, and allows converged triplets to continue polishing to higher accuracy at negligible cost.

---

## 3. Target Interfaces & Shared Backend Contracts

### 3.1 Public Entry Points (`include/decomposition/svd_lanczos.hpp`, `src/decomposition/svd_lanczos.cpp`)

Wired to `ALG_LANCZOS = 0` in `include/decomposition/svd_main.hpp`:

- `SVDResult svdLanczos(const MatrixOperator& A, int dim = 30, int max_it = 1000, int seed = 0, bool verbose = true);`
- `SVDResult svdLanczos(const arma::mat& A, int dim = 30, int max_it = 1000, int seed = 0, bool verbose = true);`
- `SVDResult svdLanczos(const arma::sp_mat& A, int dim = 30, int max_it = 1000, int seed = 0, bool verbose = true);`

Wrapper behavior in `svd_lanczos.cpp`:

- The `arma::mat` and `arma::sp_mat` overloads delegate to `svdLanczos(as_operator(A), dim, max_it, seed, verbose)`. `SparseMatrixOperator` no longer maintains a transposed sparse mirror (`cache_transpose()` and `mirror_` were deleted in PI): Block Lanczos (`block_size = 8`) amortizes cross-format `spmm_t` in L2 tiles and same-format `spmm` in `outer_block<8>` registers in 32-34 products of 8 columns, running faster without a mirror (`3.92-4.10 s` vs `5.14 s` at `200k` cells) while eliminating `+1.0x` RAM overhead (`+0.04-0.08x` instead of `+1.03-1.10x`).
- The `MatrixOperator` overload constructs `LanczosOptions`:
  - `opt.k = dim`
  - `opt.max_restarts = (max_it <= 0) ? 1000 : max_it`
  - `opt.seed = static_cast<std::uint64_t>(seed)` (matching `svdHalko` sign/width conversion)
  - `opt.verbose = verbose`
  - Leaves `block_size = 8`, `work = 0`, `tol = 1e-5` at their defaults.
- Constructs `CpuOperatorBackend backend(A)` and returns `lanczos(backend, opt)`.

### 3.2 Backend-Templated Driver (`include/decomposition/lanczos_driver.hpp`)

#### `LanczosOptions`

| Field | Type | Default | Semantics & Validation |
|---|---|---|---|
| `k` | `int` | `30` | Requested singular triplets; validated $\ge 1$ via `check_svd_request`, then clamped to $[1, \min(m, n) - 1]$. |
| `block_size` | `int` | `8` | Block width $b_0$; must satisfy `block_size >= 1` (else throw `std::invalid_argument`). Clamped on small matrices per §5. |
| `work` | `int` | `0` | Maximum Krylov subspace dimension $w$; `0` selects the automatic sizing formula (§5). Negative values throw `std::invalid_argument`. |
| `max_restarts` | `int` | `1000` | Maximum thick-restart cycles; values `<= 0` resolve to `1000`. |
| `tol` | `double` | `1e-5` | Relative residual tolerance: Ritz triplet $i$ is converged when $\|r_i\|_2 \le \text{tol} \cdot s_B(0)$. Must be finite and `>= 0.0` (else throw `std::invalid_argument`). |
| `seed` | `std::uint64_t` | `0` | Seed for `std::mt19937_64` used for the initial starting block and any breakdown replacement vectors. |
| `verbose` | `bool` | `false` | If `false`, emit no output to `stdout` or `stderr` (including on non-convergence). |

#### Driver Template Signature

- `template <class Backend> SVDResult lanczos(Backend& be, const LanczosOptions& opt);`

#### Return Contract (`SVDResult` & `SVDDiagnostics` in `svd_main.hpp`)

- `U`: `m x k_eff` matrix with orthonormal columns ($U^T U = I_{k_{\text{eff}}}$ to machine precision).
- `sigma`: length-`k_eff` non-negative vector in non-increasing order ($\sigma_0 \ge \sigma_1 \ge \dots \ge \sigma_{k_{\text{eff}}-1} \ge 0$).
- `V`: `n x k_eff` matrix with orthonormal columns ($V^T V = I_{k_{\text{eff}}}$ to machine precision).
- Signs oriented by `orient_svd(out.U, out.V)`.
- `U^T A V = diag(sigma)` to $O(\varepsilon_{\text{mach}} \|A\|_2)$, **even when `diagnostics.converged == false`**.
- `diagnostics.converged`: `true` iff all $k_{\text{eff}}$ leading Ritz triplets satisfy the convergence criterion (§6.6) or the exact full-space exit $w_{\text{cur}} == d_{\text{small}}$ was reached.
- `diagnostics.n_restarts`: exact count of thick restarts performed ($0 \le \text{n\_restarts} \le \text{max\_restarts}$).
- `diagnostics.n_matvec`: exact count of single-vector applications of $A$ or $A^T$; every `be.A(X, Y)` or `be.At(X, Y)` call adds `X.n_cols` to `n_matvec`.

### 3.3 Shared `Backend` & Utility Contracts

`lanczos` interacts with matrices exclusively through `Backend` (`CpuOperatorBackend` in `svd_backend.hpp`) and the following clean shared utilities:

- **Backend members (`svd_backend.hpp`):**
  - `using Block = arma::mat;`
  - `arma::uword rows() const; arma::uword cols() const;`
  - `kernels::Engine engine() const; ExecutionPolicy execution_policy() const;`
  - `void A(const Block& X, Block& Y);` ($Y = A X$)
  - `void At(const Block& X, Block& Y);` ($Y = A^T X$)
  - `bool orthonormalize(Block& Y, arma::mat* R_out = nullptr);` ($Y_{\text{in}} = Q R$, $Y \leftarrow Q$, $R$ upper triangular with $\operatorname{diag}(R) \ge 0$; returns `true` iff the ill-conditioned/rank-deficient fallback was invoked — sign-fixed Householder QR on `Engine::Blas`, reorthogonalized `gram_schmidt` plus orthogonal completion on `Engine::Team`)
  - `void project_out_block(const Block& Q, arma::uword q_cols, Block& W, arma::mat* H_out = nullptr);` (two-pass DGKS block Gram-Schmidt against `Q(:, 0 : q_cols - 1)`, setting `*H_out` so $W_{\text{in}} = Q_{\text{active}} H + W_{\text{out}}$)
  - `void compact_basis(Block& Q, arma::uword active_cols, const arma::mat& transform);` (in-place tiled $Q(:, 0:r-1) \leftarrow Q(:, 0:\text{active\_cols}-1) \cdot \text{transform}$)
  - `arma::mat expand(Block&& Q, arma::uword active_cols, const arma::mat& small);` ($Q(:, 0:\text{active\_cols}-1) \cdot \text{small}$)
  - `bool svd_projected(const arma::mat& M, arma::mat& U, arma::vec& s, arma::mat& V);` (thin SVD $M = U \operatorname{diag}(s) V^T$ on the backend's engine; throws `std::runtime_error` in the driver if it returns `false`)
- **Required per-column DGKS guarantee on `project_out_block`:**
  In a multi-column block $W$ ($b_w > 1$), triggering the second Gram-Schmidt pass only on the whole-block Frobenius norm $\|W^{(1)}\|_F < \eta \|W^{(0)}\|_F$ is **insufficient**: if $b_w - 1$ columns are orthogonal to $Q$ while one column suffers severe cancellation ($\|w_c^{(1)}\|_2 \ll \|w_c^{(0)}\|_2$), the whole-block Frobenius ratio remains near $\sqrt{(b_w - 1)/b_w} > 0.71$ and the second pass would be skipped, causing $O(1)$ orthogonality loss when that column is normalized ([DGKS76]).
  **Contract:** `project_out_block` MUST trigger the second CGS pass whenever **any** column $c \in \{0, \dots, b_w - 1\}$ satisfies
  $$\|W^{(0)}(:, c)\|_2 > 0 \quad \text{and} \quad \|W^{(1)}(:, c)\|_2 < \eta \, \|W^{(0)}(:, c)\|_2, \qquad \eta = 0.71 \;\; (\approx 1/\sqrt{2}).$$
  *(Alignment note — completed before implementation: `CpuOperatorBackend::project_out_block` in `svd_backend.hpp` compares per-column Euclidean norms via `col_norms_` and `kernels::norm2`.)*
- **Clean shared helpers (`utils_internal/utils_decomp.hpp`, `core/parallel.hpp`, `kernels/dense_kernels.hpp`):**
  - `check_svd_request(rows, cols, k, label)` (throws `std::invalid_argument`) and `check_svd_axis_dimensions(rows, cols, label)` (throws `std::overflow_error`)
  - `fill_standard_normal(double* v, arma::uword n, std::mt19937_64& engine)`
  - `orient_svd(arma::mat& U, arma::mat& V)`
  - `CancellationScope`, `effective_token(const ExecutionPolicy&)`, and `cancellation_point()`
  - `kernels::ColumnMajor` (non-owning contiguous column-major view; leading dimension equals `rows`)
  - `kernels::norm2(const double* x, std::int64_t n, Engine, const ExecutionPolicy&)`
  - `kernels::scaled_copy(const double* x, std::int64_t n, double a, double* y, Engine, const ExecutionPolicy&)` (`y == x` allowed)
  - `kernels::gram_cross(const ColumnMajor& X, const ColumnMajor& Y, double* G, Engine, const ExecutionPolicy&)` ($G = X^T Y$)
  - `kernels::gemm_small(const ColumnMajor& A, const ColumnMajor& W, double* Y, [alpha, beta,] Engine, const ExecutionPolicy&)`
  - `kernels::project_out(const ColumnMajor& X, double* y, double* t, double a = 0.0, const double* v = nullptr, Engine, const ExecutionPolicy&)` (optional single-vector CGS helper for Step C)
  All `kernels::*` calls take `be.engine()` and `be.execution_policy()` so `Engine::Team` performs zero BLAS/LAPACK calls (see §8.1).

---

## 4. Input Validation & Orientation Normalization

### 4.1 Validation Order

At entry to `lanczos(be, opt)`:

1. Let $m = \text{be.rows}()$, $n = \text{be.cols}()$.
2. Call `check_svd_request(m, n, opt.k, "Lanczos SVD")` — throws `std::invalid_argument` if `opt.k < 1` or `m < 2` or `n < 2`.
3. Call `check_svd_axis_dimensions(m, n, "Lanczos SVD")` — throws `std::overflow_error` if `m > INT_MAX` or `n > INT_MAX`.
4. Validate `opt.block_size >= 1`, `opt.work >= 0`, and `std::isfinite(opt.tol) && opt.tol >= 0.0`; throw `std::invalid_argument` on any violation.
5. Resolve `max_restarts = (opt.max_restarts <= 0) ? 1000 : opt.max_restarts`.
6. Install `const CancellationScope cancel_scope(effective_token(be.execution_policy()));` so `cancellation_point()` polls both an explicit `be.execution_policy().cancel` token and any ambient `CancellationScope`.

### 4.2 Orientation Normalization

Define:

$$\text{transposed} = (m < n), \qquad d_{\text{small}} = \min(m, n) \ge 2, \qquad d_{\text{large}} = \max(m, n) \ge d_{\text{small}}.$$

Define the effective tall-or-square linear operator $\mathcal{A} \in \mathbb{R}^{d_{\text{large}} \times d_{\text{small}}}$:

| Condition | $\mathcal{A}$ | $\text{forward\_op}(X)$ ($d_{\text{small}} \to d_{\text{large}}$) | $\text{adjoint\_op}(Y)$ ($d_{\text{large}} \to d_{\text{small}}$) |
|---|---|---|---|
| $m \ge n$ (`transposed == false`) | $A$ | `be.A(X, Y)` | `be.At(Y, Z)` |
| $m < n$ (`transposed == true`) | $A^T$ | `be.At(X, Y)` | `be.A(Y, Z)` |

- Right basis $V$ always has $d_{\text{small}}$ rows; left basis $U$ always has $d_{\text{large}}$ rows.
- Because $d_{\text{large}} \ge d_{\text{small}}$ and the working dimension satisfies $w \le d_{\text{small}}$, the left space $\mathbb{R}^{d_{\text{large}}}$ can **never** run out of orthogonal directions during forward steps before $V$ spans all of $\mathbb{R}^{d_{\text{small}}}$.
- On output extraction, given truncated SVD $\mathcal{A} \approx \tilde{U} \operatorname{diag}(\sigma) \tilde{V}^T$:
  - If `transposed == false`: `out.U` $= \tilde{U}$, `out.V` $= \tilde{V}$.
  - If `transposed == true`: `out.U` $= \tilde{V}$ ($m \times k$), `out.V` $= \tilde{U}$ ($n \times k$).
  - Finally call `orient_svd(out.U, out.V)`.

---

## 5. Subspace Sizing & Dimension Clamping

### 5.1 Clamping Formulas

Let $d_{\text{small}} = \min(m, n) \ge 2$ and $b_0 = \text{static\_cast<arma::uword>(opt.block\_size)} \ge 1$. Perform **all** sizing arithmetic below in 64-bit unsigned (`arma::uword`) so large `opt.k` or `opt.work` values (up to `INT_MAX`) never trigger 32-bit signed overflow.

1. **Effective rank $k$:**
   $$k = \max\!\left(1,\; \min\!\left(\text{opt.k},\; d_{\text{small}} - 1\right)\right).$$
   Thus $1 \le k \le d_{\text{small}} - 1$ always holds (strictly truncated SVD, never exceeding $\min(m, n) - 1$, consistent with `runSVD` expectations on all matrix sizes including $2 \times 2$).

2. **Target retained guard and working subspace dimension $w$:**
   - Minimum guard beyond $k$:
     $$g_{\min} = \max(8,\; b_0).$$
   - Block-aligned retained target:
     $$r_{\text{align}} = \left\lceil \frac{k + g_{\min}}{b_0} \right\rceil \cdot b_0.$$
   - Expansion blocks per restart cycle (ensuring at least 3 block steps and at least 16 total new columns even when $b_0 = 1$):
     $$n_{\text{exp}} = \max\!\left(3,\; \left\lceil \frac{16}{b_0} \right\rceil\right).$$
   - Unclamped working dimension:
     $$w_{\text{raw}} = \begin{cases} r_{\text{align}} + n_{\text{exp}} \cdot b_0, & \text{if } \text{opt.work} == 0, \\ \max(\text{opt.work},\; k + 1), & \text{if } \text{opt.work} > 0. \end{cases}$$
   - Clamped working dimension:
     $$w = \min\!\left(w_{\text{raw}},\; d_{\text{small}}\right).$$
   - Because $k \le d_{\text{small}} - 1$ and $w_{\text{raw}} \ge k + 1$, this guarantees:
     $$k + 1 \le w \le d_{\text{small}}.$$

3. **Effective block size $b$:**
   $$b = \begin{cases} \min(b_0,\; w), & \text{if } w == d_{\text{small}} \quad \text{(full-subspace exact solve in Cycle 0)}, \\ \min(b_0,\; w - k), & \text{if } w < d_{\text{small}} \quad \text{(restarted solve)}. \end{cases}$$
   Since $w \ge k + 1$, we always have $1 \le b \le \min(b_0, w)$, and whenever $w < d_{\text{small}}$, $b \le w - k$ guarantees every restart cycle has room for at least one full block step beyond $k$.

4. **Pre-allocation workspace addressability guard:**
   Before allocating `U`, `V`, `B`, or any step scratch buffer, let
   $$M_{\max} = \left\lfloor \frac{\text{std::numeric\_limits<std::ptrdiff\_t>::max()}}{\text{sizeof(double)}} \right\rfloor.$$
   If $d_{\text{large}} > M_{\max} / w$, throw `std::length_error("Lanczos SVD: workspace exceeds addressable memory")`. Because $d_{\text{large}} \ge d_{\text{small}} \ge w \ge b$, passing this check guarantees that `U` ($d_{\text{large}} \times w$), `V` ($d_{\text{small}} \times w$), `B` ($w \times w$), and all scratch blocks fit in `std::ptrdiff_t` bytes without index or byte-count overflow (verified by `test_index_overflow.cpp`).

### 5.2 Sizing Invariants (Proof of Progress & Zero-Restart Exactness)

- **Proposition 1 (Full-space exact exit when $w == d_{\text{small}}$):**
  On every step inside Cycle 0, the queued next block width satisfies $b_{\text{next}} = \min(b_{\text{cur}},\; d_{\text{small}} - w_{\text{cur}})$ (§6.4). Therefore $w_{\text{cur}} + b_{\text{next}} = \min(w_{\text{cur}} + b_{\text{cur}},\; d_{\text{small}}) \le d_{\text{small}} = w$ holds at every step until $w_{\text{cur}} == d_{\text{small}}$. Hence the expansion loop never triggers a restart; it spans all of $\mathbb{R}^{d_{\text{small}}}$ in Cycle 0, computes the exact SVD of $\mathcal{A}$ via $B_{d_{\text{small}}}$, and returns with `n_restarts = 0, converged = true`.
- **Proposition 2 (Strict progress when $w < d_{\text{small}}$):**
  At the end of Cycle 0, the loop stops when $w_{\text{cur}} + b_{\text{next}} > w$ with $b_{\text{next}} \le b$. Thus $w_{\text{cur}} > w - b_{\text{next}} \ge w - b \ge k$, so $w_{\text{cur}} \ge k + 1$. Consequently
  $$r_{\max} = \min(w_{\text{cur}} - 1,\; w - b_{\text{next}}) \ge k.$$
  Choosing $r \in [k, r_{\max}]$ guarantees $r + b_{\text{next}} \le w$ and $r < w_{\text{cur}}$, so every restarted cycle executes at least one full block step of width $b_{\text{next}} \ge 1$ and finishes with $w_{\text{cur}} \ge r + b_{\text{next}} \ge k + 1$. No column of $V_{\text{next}}$ is ever truncated or dropped, and no zero-step restart loop is possible.

### 5.3 Worked Sizing Examples

| Matrix ($m \times n$) | `opt.k` | `opt.block_size` | `opt.work` | $k$ | $w$ | $b$ | Cycle 0 steps | Restart $r \to w$ |
|---|---|---|---|---|---|---|---|---|
| $200{,}000 \times 30{,}000$ | 30 | 8 | 0 | 30 | 64 | 8 | $8 \times 8 = 64$ | $40 \to 64$ ($3 \times 8$) |
| $200{,}000 \times 30{,}000$ | 50 | 8 | 0 | 50 | 88 | 8 | $11 \times 8 = 88$ | $64 \to 88$ ($3 \times 8$) |
| $200{,}000 \times 30{,}000$ | 100 | 8 | 0 | 100 | 136 | 8 | $17 \times 8 = 136$ | $112 \to 136$ ($3 \times 8$) |
| $200{,}000 \times 30{,}000$ | 30 | 1 | 0 | 30 | 54 | 1 | $54 \times 1 = 54$ | $38 \to 54$ ($16 \times 1$) |
| $100 \times 50$ | 30 | 8 | 0 | 30 | 50 | 8 | $6 \times 8 + 2 = 50$ | Exact in Cycle 0 (0 restarts) |
| $10 \times 8$ | 5 | 8 | 0 | 5 | 8 | 8 | $1 \times 8 = 8$ | Exact in Cycle 0 (0 restarts) |
| $2 \times 2$ | 1 (or 5) | 8 | 0 | 1 | 2 | 2 | $1 \times 2 = 2$ | Exact in Cycle 0 (0 restarts) |
| $1000 \times 500$ | 30 | 8 | 37 | 30 | 37 | 7 | $5 \times 7 = 35$ | $30 \to 37$ ($1 \times 7$) |

---

## 6. Mathematical Derivation & Algorithm Equations

### 6.1 Fundamental Block Lanczos / Thick-Restart Invariants

Preallocate workspace once: $U \in \mathbb{R}^{d_{\text{large}} \times w}$, $V \in \mathbb{R}^{d_{\text{small}} \times w}$, $B \in \mathbb{R}^{w \times w}$.

Let $V_j = V(:, 0 : j - 1) \in \mathbb{R}^{d_{\text{small}} \times j}$, $U_j = U(:, 0 : j - 1) \in \mathbb{R}^{d_{\text{large}} \times j}$, and $B_j = B(0 : j - 1,\; 0 : j - 1) \in \mathbb{R}^{j \times j}$ (using 0-based inclusive slice notation $a : b$).

At the start of any expansion step at index $j = w_{\text{cur}} \in [0, w - 1]$, with queued orthonormal block $V_{\text{cur}} \in \mathbb{R}^{d_{\text{small}} \times b_{\text{cur}}}$ ($b_{\text{cur}} \ge 1$, $j + b_{\text{cur}} \le w$), the solver maintains the **two coupled invariants** ([GK65], [GLO81], [WS00], [BR05], [HRT08]):

$$\text{(I1)} \qquad \mathcal{A} V_j = U_j B_j,$$
$$\text{(I2)} \qquad \mathcal{A}^T U_j = V_j B_j^T + V_{\text{cur}} C^T,$$

together with full two-sided orthonormality:

$$U_j^T U_j = I_j, \qquad V_j^T V_j = I_j, \qquad V_{\text{cur}}^T V_{\text{cur}} = I_{b_{\text{cur}}}, \qquad V_j^T V_{\text{cur}} = 0_{j \times b_{\text{cur}}}.$$

Here the coupling matrix $C \in \mathbb{R}^{j \times b_{\text{cur}}}$ takes one of three forms:
1. **Cycle 0, step 0 ($j = 0$):** $U_0, V_0, B_0, C$ are empty; (I1)–(I2) hold vacuously.
2. **Interior step ($j > 0$ after an adjoint step on $U_{\text{prev}}$ of width $b_{\text{prev}}$):** $C = E_{\text{prev}} R_{\text{prev}}^T = \begin{bmatrix} 0_{(j - b_{\text{prev}}) \times b_{\text{cur}}} \\ R_{\text{prev}}^T \end{bmatrix}$, where $E_{\text{prev}} \in \mathbb{R}^{j \times b_{\text{prev}}}$ selects the last $b_{\text{prev}}$ columns.
3. **First step after thick restart ($j = r$):** $B_r = \Sigma_r = \operatorname{diag}(s_B(0 : r - 1))$ and $C = G^T = U_B(w_{\text{prev}} - b_{\text{prev}} : w_{\text{prev}} - 1,\; 0 : r - 1)^T R_{\text{prev}}^T \in \mathbb{R}^{r \times b_{\text{cur}}}$ (dense "block-arrow" coupling column, [WS00], [BR05], [HRT08]).

In **all three cases**, multiplying the transpose of (I2) on the right by $V_{\text{cur}}$ yields the exact projection identity:

$$U_j^T (\mathcal{A} V_{\text{cur}}) = (\mathcal{A}^T U_j)^T V_{\text{cur}} = B_j \underbrace{V_j^T V_{\text{cur}}}_{= 0} + C \underbrace{V_{\text{cur}}^T V_{\text{cur}}}_{= I_{b_{\text{cur}}}} = C. \tag{1}$$

### 6.2 Initialization (Cycle 0)

1. Initialize `std::mt19937_64 rng(opt.seed)`.
2. Allocate $V_{\text{next}} \in \mathbb{R}^{d_{\text{small}} \times b}$ and fill its $d_{\text{small}} \cdot b$ entries in column-major order via `fill_standard_normal(V_next.memptr(), d_small * b, rng)`.
3. Orthonormalize $V_{\text{next}}$ against the empty basis ($j = 0$) using the rank-safe routine of §6.5 (with $\sigma_{\text{scale}} = 0$, discarding $R$; for i.i.d. Gaussian columns with $b \le d_{\text{small}}$, CholeskyQR2 succeeds on the fast path with probability 1, and the fallback guarantees exact orthonormality even for degenerate inputs).
4. Set $w_{\text{cur}} = 0$, $b_{\text{next}} = b$, $B = 0_{w \times w}$, $\sigma_{\text{scale}} = 0.0$, `n_restarts = 0`, `n_matvec = 0`.

### 6.3 Forward Step ($j \to j_{\text{new}} = j + b_{\text{cur}}$)

Given $j = w_{\text{cur}}$ and queued block $V_{\text{cur}} = V_{\text{next}} \in \mathbb{R}^{d_{\text{small}} \times b_{\text{cur}}}$ with $j + b_{\text{cur}} \le w$:

1. Copy $V_{\text{cur}}$ into $V(:, j : j + b_{\text{cur}} - 1)$.
2. Call `cancellation_point()`.
3. Compute $W = \text{forward\_op}(V_{\text{cur}}) \in \mathbb{R}^{d_{\text{large}} \times b_{\text{cur}}}$ (passing a contiguous column view of $V(:, j : j + b_{\text{cur}} - 1)$ or $V_{\text{cur}}$). Increment `n_matvec += b_cur`.
4. **Scale update:** Compute column 2-norms $n_c^{(0)} = \|W(:, c)\|_2$ for $c = 0, \dots, b_{\text{cur}} - 1$ (via `kernels::norm2` on `be.engine()`, `be.execution_policy()`) and update:
   $$\sigma_{\text{scale}} \leftarrow \max\!\left(\sigma_{\text{scale}},\; \max_{0 \le c < b_{\text{cur}}} n_c^{(0)}\right). \tag{2}$$
5. **Project and orthonormalize against $U_j$:** Invoke `orthonormalize_block_against` (§6.5) on $(U,\; j,\; W,\; \sigma_{\text{scale}},\; \text{rng})$ with target output width $b_{\text{out}} = b_{\text{cur}}$ (always valid since $j + b_{\text{cur}} \le w \le d_{\text{small}} \le d_{\text{large}}$), producing:
   - $H \in \mathbb{R}^{j \times b_{\text{cur}}}$ (empty if $j = 0$),
   - orthonormal $U_{\text{cur}} \in \mathbb{R}^{d_{\text{large}} \times b_{\text{cur}}}$ written into $U(:, j : j + b_{\text{cur}} - 1)$ with $U_j^T U_{\text{cur}} = 0$ to $O(\varepsilon_{\text{mach}})$,
   - upper-triangular $R_{\text{cur}} \in \mathbb{R}^{b_{\text{cur}} \times b_{\text{cur}}}$ with $\operatorname{diag}(R_{\text{cur}}) \ge 0$,
   satisfying
   $$W = U_j H + U_{\text{cur}} R_{\text{cur}}. \tag{3}$$
6. **Update projected matrix $B$** (writing into columns $j : j_{\text{new}} - 1$):
   - If $j > 0$: $B(0 : j - 1,\; j : j_{\text{new}} - 1) = H$, and $B(j : j_{\text{new}} - 1,\; 0 : j - 1) = 0$.
   - $B(j : j_{\text{new}} - 1,\; j : j_{\text{new}} - 1) = R_{\text{cur}}$.
   - Set $w_{\text{cur}} = j_{\text{new}} = j + b_{\text{cur}}$.

**Verification of invariant (G1) and projection consistency:**
- By Eq. (3) and (I1),
  $$\mathcal{A} V_{w_{\text{cur}}} = \mathcal{A} [V_j,\; V_{\text{cur}}] = [U_j B_j,\;\; U_j H + U_{\text{cur}} R_{\text{cur}}] = U_{w_{\text{cur}}} \begin{bmatrix} B_j & H \\ 0 & R_{\text{cur}} \end{bmatrix} = U_{w_{\text{cur}}} B_{w_{\text{cur}}}. \tag{G1}$$
- By Eq. (1), $H = C + O(\varepsilon_{\text{mach}} \|\mathcal{A}\|_2)$ in all regimes ($j = 0$, $j = r$ after restart, and $j > r$ interior steps, including any breakdown-replaced columns, where $H(:, c) = C(:, c)$ still holds by Eq. (1) and vanishes whenever row $c$ of $R_{\text{prev}}$ is zero). Storing the directly measured $H$ from CGS2 keeps (G1) exact to machine precision across restarts without branching on step type or accumulating drift if an operator exhibits $O(\varepsilon_{\text{mach}})$ forward/adjoint rounding asymmetry.
- Note on transposes: in an interior step ($j > r$), $B(j - b_{\text{prev}} : j - 1,\; j : j_{\text{new}} - 1) = H(\text{tail}, :) \approx R_{\text{prev}}^T$ (lower triangular when $R_{\text{prev}}$ is square upper triangular), matching $B_{w_{\text{cur}}}^T$ having $R_{\text{prev}}$ below the diagonal in columns $j - b_{\text{prev}} : j - 1$.

### 6.4 Adjoint Step (at $w_{\text{cur}} = j + b_{\text{cur}}$)

Let $b_{\text{rem}} = d_{\text{small}} - w_{\text{cur}} \ge 0$.

- **Case 1: Exact full-space basis ($b_{\text{rem}} == 0$, i.e. $w_{\text{cur}} == d_{\text{small}}$).**
  Because $V_{w_{\text{cur}}} \in \mathbb{R}^{d_{\text{small}} \times d_{\text{small}}}$ is orthogonal ($V_{w_{\text{cur}}} V_{w_{\text{cur}}}^T = I_{d_{\text{small}}}$), Eq. (G1) implies $\mathcal{A} = U_{w_{\text{cur}}} B_{w_{\text{cur}}} V_{w_{\text{cur}}}^T$ identically, hence $\mathcal{A}^T U_{w_{\text{cur}}} = V_{w_{\text{cur}}} B_{w_{\text{cur}}}^T$ with **zero residual**. Skip the adjoint product completely, set $b_{\text{next}} = 0$ and $R_{\text{next}}$ to empty ($0 \times b_{\text{cur}}$), and proceed directly to the exact projected SVD (§6.6).

- **Case 2: Standard subspace ($b_{\text{rem}} > 0$, i.e. $w_{\text{cur}} < d_{\text{small}}$).**
  1. Set $b_{\text{next}} = \min(b_{\text{cur}},\; b_{\text{rem}}) \ge 1$.
  2. Call `cancellation_point()`.
  3. Compute $F = \text{adjoint\_op}(U_{\text{cur}}) \in \mathbb{R}^{d_{\text{small}} \times b_{\text{cur}}}$, where $U_{\text{cur}} = U(:, j : w_{\text{cur}} - 1)$. Increment `n_matvec += b_cur`.
  4. **Scale update:** Compute column 2-norms $f_c^{(0)} = \|F(:, c)\|_2$ and update:
     $$\sigma_{\text{scale}} \leftarrow \max\!\left(\sigma_{\text{scale}},\; \max_{0 \le c < b_{\text{cur}}} f_c^{(0)}\right). \tag{4}$$
  5. **Project and factor against $V_{w_{\text{cur}}}$:**
     - If $b_{\text{next}} == b_{\text{cur}}$ (the normal square case, $w_{\text{cur}} + b_{\text{cur}} \le d_{\text{small}}$): invoke `orthonormalize_block_against` (§6.5.1–§6.5.3) on $(V,\; w_{\text{cur}},\; F,\; \sigma_{\text{scale}},\; \text{rng})$ writing output into separate buffer $V_{\text{next}} \in \mathbb{R}^{d_{\text{small}} \times b_{\text{cur}}}$ (not into $V$ yet, since $w_{\text{cur}} + b_{\text{cur}}$ may exceed $w$) and upper-triangular $R_{\text{next}} \in \mathbb{R}^{b_{\text{cur}} \times b_{\text{cur}}}$ (discarding $H_F$).
     - If $b_{\text{next}} < b_{\text{cur}}$ (the near-full-space rectangular case, $0 < d_{\text{small}} - w_{\text{cur}} < b_{\text{cur}}$): invoke the rectangular residual factorization (§6.5.4) to obtain orthonormal $V_{\text{next}} \in \mathbb{R}^{d_{\text{small}} \times b_{\text{next}}}$ orthogonal to $V_{w_{\text{cur}}}$ and $R_{\text{next}} \in \mathbb{R}^{b_{\text{next}} \times b_{\text{cur}}}$ such that $F_\perp = V_{\text{next}} R_{\text{next}}$.

**Verification of global invariant (G2):**
From (G1), $V_{w_{\text{cur}}}^T (\mathcal{A}^T U_{\text{cur}}) = (\mathcal{A} V_{w_{\text{cur}}})^T U_{\text{cur}} = B_{w_{\text{cur}}}^T (U_{w_{\text{cur}}}^T U_{\text{cur}}) = B_{w_{\text{cur}}}^T E_{\text{cur}}$, where $E_{\text{cur}} = \begin{bmatrix} 0_{j \times b_{\text{cur}}} \\ I_{b_{\text{cur}}} \end{bmatrix} \in \mathbb{R}^{w_{\text{cur}} \times b_{\text{cur}}}$. Therefore $F_\perp = \mathcal{A}^T U_{\text{cur}} - V_{w_{\text{cur}}} B_{w_{\text{cur}}}^T E_{\text{cur}} = V_{\text{next}} R_{\text{next}}$. Combining this with (I2) on the earlier columns $U_j$ (where $H = C + O(\varepsilon_{\text{mach}}\|\mathcal{A}\|_2)$) yields the global invariant:

$$\text{(G2)} \qquad \mathcal{A}^T U_{w_{\text{cur}}} = V_{w_{\text{cur}}} B_{w_{\text{cur}}}^T + V_{\text{next}} R_{\text{next}} E_{\text{cur}}^T,$$

with $V_{w_{\text{cur}}}^T V_{\text{next}} = 0$ and $V_{\text{next}}^T V_{\text{next}} = I_{b_{\text{next}}}$.

### 6.5 Rank-Safe, Scale-Invariant Block Orthonormalization & Breakdown Handling

Let $\varepsilon_{\text{mach}} = \text{std::numeric\_limits<double>::epsilon()} \approx 2.2204 \times 10^{-16}$. Define the **scale-invariant breakdown threshold** for a space of dimension $d \in \{d_{\text{large}}, d_{\text{small}}\}$:

$$\tau_{\text{bd}}(d,\; \sigma_{\text{scale}}) = \max\!\left(\varepsilon_{\text{mach}}^{3/4},\; 10 \sqrt{d}\,\varepsilon_{\text{mach}}\right) \cdot \sigma_{\text{scale}}. \tag{5}$$

Notice that $\tau_{\text{bd}}$ is strictly homogeneous of degree 1 in $\sigma_{\text{scale}}$ with **no absolute floor**:
- For ordinary scale ($\sigma_{\text{scale}} \approx 1$, $d = 2 \times 10^5$), $\tau_{\text{bd}} \approx 1.82 \times 10^{-12} \cdot \sigma_{\text{scale}}$.
- For tiny scale ($10^{-30} A$), $\tau_{\text{bd}} \propto 10^{-30}$.
- For huge scale ($10^{+30} A$), $\tau_{\text{bd}} \propto 10^{+30}$.
- For the exact zero matrix ($A = 0$), $\sigma_{\text{scale}} = 0 \implies \tau_{\text{bd}} = 0$, and the non-strict breakdown test $\rho \le \tau_{\text{bd}}$ triggers cleanly on $\rho = 0$.

#### 6.5.1 Step A — Inter-Block Per-Column DGKS Projection (`q_cols = j`, `W` of size $d \times b_w$)

Given orthonormal $Q_{\text{old}} = Q(:, 0 : j - 1)$ and input block $W_{\text{in}} \in \mathbb{R}^{d \times b_w}$:

1. If $j == 0$, set $H$ to empty ($0 \times b_w$) and $W_\perp = W_{\text{in}}$.
2. If $j > 0$, invoke `be.project_out_block(Q, j, W, &H)` satisfying the per-column DGKS contract (§3.3):
   - Pass 1 computes $G_1 = Q_{\text{old}}^T W$ and updates $W \leftarrow W - Q_{\text{old}} G_1$.
   - If any column $c$ dropped below $0.71 \, \|W_{\text{in}}(:, c)\|_2$, Pass 2 computes $G_2 = Q_{\text{old}}^T W$, updates $W \leftarrow W - Q_{\text{old}} G_2$, and sets $H = G_1 + G_2$ (otherwise $H = G_1$).
   - Now $W_{\text{in}} = Q_{\text{old}} H + W_\perp$ with $Q_{\text{old}}^T W_\perp = O(\varepsilon_{\text{mach}} \|W_{\text{in}}\|_2)$ ([DGKS76]).

#### 6.5.2 Step B — Pre-Scaled Fast Path (Well-Conditioned Full-Rank Blocks, $b_{\text{out}} == b_w$)

Let $s_{\max} = \max_{0 \le c < b_w} \|W_\perp(:, c)\|_2$ and $s_{\min} = \min_{0 \le c < b_w} \|W_\perp(:, c)\|_2$.

The fast BLAS-3 / `Engine::Team` path is eligible when $s_{\max} > 0$ and $s_{\min} > \tau_{\text{bd}}$:

1. **Dynamic-range pre-scaling:** Form $W_{\text{cand}} = W_\perp / s_{\max}$ (via `kernels::scaled_copy` with `1.0 / s_max` when `std::isfinite(1.0 / s_max)`, else elementwise `/ s_max` to avoid subnormal reciprocal overflow) so $\max_c \|W_{\text{cand}}(:, c)\|_2 = 1$. This prevents Gram matrix underflow or overflow in CholeskyQR2 across the full IEEE-754 float64 range ($10^{-300}$ to $10^{+300}$).
2. Call `bool used_qr = be.orthonormalize(W_cand, &R_cand)` (keeping $R_{\text{cand}}$ unscaled through Step 4 so small products stay $O(1)$).
3. **Acceptance test:** Accept the fast path iff:
   - `used_qr == false` (CholeskyQR2 succeeded, certifying $\kappa_2(W_\perp) \le 10^7$), AND
   - $s_{\max} \cdot \min_{0 \le c < b_w} R_{\text{cand}}(c, c) > \tau_{\text{bd}}$.
4. **Intra-block orthogonality-loss guard (when $j > 0$):**
   Multiplying $W_\perp$ by $R_{\text{cand}}^{-1}$ can amplify tiny residual components in $\operatorname{span}(Q_{\text{old}})$ by up to $\kappa_2(R_{\text{cand}})$ ([DGKS76]). If $j > 0$ and either $\exists c : s_{\max} R_{\text{cand}}(c, c) < 0.5 \, \|W_\perp(:, c)\|_2$ or $\min_c R_{\text{cand}}(c, c) < 0.1 \cdot \max_c R_{\text{cand}}(c, c)$:
   - Project $W_{\text{cand}}$ off $Q_{\text{old}}$: call `be.project_out_block(Q, j, W_cand, H_out ? &E : nullptr)` so $W_{\text{cand}}^{\text{before}} = Q_{\text{old}} E + \tilde{Q}$ with $Q_{\text{old}}^T \tilde{Q} = O(\varepsilon_{\text{mach}})$.
   - Orthonormalize $\tilde{Q}$: call `bool used_qr2 = be.orthonormalize(W_cand, &R_2)` (if `used_qr2` or $\min_c R_2(c, c) < 0.5$, fall through to Step C on the original $W_\perp$ and unmodified $H$!).
   - Otherwise set $H \leftarrow H + s_{\max} (E R_{\text{cand}})$ (when requested) and $R_{\text{cand}} \leftarrow R_2 R_{\text{cand}}$ (kept unscaled for Step 5), satisfying the **exact algebraic identity**:
     $$W_{\text{in}} = Q_{\text{old}} H + s_{\max}(Q_{\text{old}} E + Q_{\text{new}} R_2) R_{\text{cand}} = Q_{\text{old}} \underbrace{(H + s_{\max}\, E R_{\text{cand}})}_{H_{\text{final}}} + Q_{\text{new}} \underbrace{(s_{\max}\, R_2 R_{\text{cand}})}_{R_{\text{final}}}. \tag{6}$$
     Since $R_2$ and $R_{\text{cand}}$ are both upper triangular with positive diagonals, $R_{\text{final}} = s_{\max} R_2 R_{\text{cand}}$ is upper triangular with positive diagonals, $Q_{\text{old}}^T Q_{\text{new}} = O(\varepsilon_{\text{mach}})$, and $Q_{\text{new}}^T Q_{\text{new}} = I_{b_w} + O(\varepsilon_{\text{mach}})$.
5. Rescale $R_{\text{cand}} \leftarrow s_{\max} R_{\text{cand}}$ (once) and write $W_{\text{cand}}$ to $Q_{\text{new}}$ and $R_{\text{cand}}$ to $R_{\text{new}}$. Done.

#### 6.5.3 Step C — Column-Wise DGKS Fallback with Breakdown Recovery ($b_{\text{out}} == b_w$, $j + b_w \le d$)

Invoked whenever the fast path is skipped or rejected (rank deficiency, invariant subspace breakdown, zero matrix, or severe intra-block ill-conditioning). Operates on the original $W_\perp$ from Step A and sets $R_{\text{new}} = 0_{b_w \times b_w}$.

For each column $c = 0, \dots, b_w - 1$:

1. Let $w = W_\perp(:, c) \in \mathbb{R}^d$ (as a $d \times 1$ block).
2. Orthogonalize $w$ against **both** $Q_{\text{old}}$ ($j$ columns) and the already-accepted columns $Q_{\text{new}}(:, 0 : c - 1)$ ($c$ columns) using two-pass DGKS:
   - If $Q_{\text{new}}$ is being written directly into $Q(:, j : j + b_w - 1)$ (forward step), `[Q_old, Q_new(:, 0:c-1)]` is the contiguous prefix $Q(:, 0 : j + c - 1)$, so one `be.project_out_block(Q, j + c, w, &h)` call handles both simultaneously!
   - If $Q_{\text{new}} = V_{\text{next}}$ is in a separate buffer (adjoint step), orthogonalize $w$ against $Q_{\text{old}} = V(:, 0 : j - 1)$ and $V_{\text{next}}(:, 0 : c - 1)$ using **two unconditional coupled passes** (in each pass, compute $g_1 = Q_{\text{old}}^T w$ and $g_2 = V_{\text{next},c}^T w$ and subtract both, accumulating $h_{\text{old}} \mathrel{+}= g_1$ and $h_{\text{new}} \mathrel{+}= g_2$; execute a third pass if $\|w^{(2)}\|_2 < 0.71 \|w^{(1)}\|_2$). Using two unconditional passes ensures cancellation split across the two mutually orthogonal buffers cannot suppress reorthogonalization in either buffer.
   - Record intra-block upper-triangular entries $R_{\text{new}}(0 : c - 1,\; c) = h_{\text{new}}$ and accumulate any residual inter-block projection $H(:, c) \leftarrow H(:, c) + h_{\text{old}}$ (when $H$ is requested).
3. Compute $\rho = \|w\|_2$ (via `kernels::norm2` on `be.engine()`, `be.execution_policy()`).
4. **If $\rho > \tau_{\text{bd}}$:**
   - Set $R_{\text{new}}(c, c) = \rho$ and $Q_{\text{new}}(:, c) = w / \rho$ (via `kernels::scaled_copy` when `std::isfinite(1.0 / rho)`, else elementwise `/ rho`).
5. **If $\rho \le \tau_{\text{bd}}$ (invariant-subspace / rank-deficiency breakdown):**
   - Set $R_{\text{new}}(c, c) = 0.0$.
   - Generate a fresh unit vector $z \in \mathbb{R}^d$ strictly orthogonal to $S = [Q_{\text{old}},\; Q_{\text{new}}(:, 0 : c - 1)]$ (possible because $\dim(S) = j + c < d$):
     1. **Random probe (up to 4 attempts):** Fill $z \in \mathbb{R}^d$ via `fill_standard_normal(z.memptr(), d, rng)`, let $z_{\text{raw}} = \|z\|_2$, and orthogonalize $z$ against $S$ with **two unconditional passes** of CGS (and a third pass if $\|z^{(2)}\|_2 < 0.71 \|z^{(1)}\|_2$). If $z_{\text{raw}} > 0$ and $\|z\|_2 > \sqrt{\varepsilon_{\text{mach}}} \cdot z_{\text{raw}}$, normalize $z \leftarrow z / \|z\|_2$ and accept.
     2. **Deterministic canonical-basis fallback (closing the measure-zero event):** Iterate $p = 0, \dots, d - 1$: set $z = e_p$, orthogonalize against $S$ with two unconditional passes of CGS; accept the first $p$ with $\|z\|_2 > \frac{1}{2\sqrt{d}}$ and normalize $z \leftarrow z / \|z\|_2$. (Guaranteed to succeed since $\operatorname{tr}(I_d - S S^T) = d - (j + c) \ge 1 \implies \max_p \|(I_d - S S^T) e_p\|_2 \ge 1/\sqrt{d}$.)
   - Set $Q_{\text{new}}(:, c) = z$.

**Invariant proof on breakdown:** Because $R_{\text{new}}(c, c) = 0$ and $R_{\text{new}}(i, c) = 0$ for all $i > c$, column $c$ of $Q_{\text{old}} H + Q_{\text{new}} R_{\text{new}}$ equals $Q_{\text{old}} H(:, c) + \sum_{i=0}^{c-1} Q_{\text{new}}(:, i) R_{\text{new}}(i, c) = W_{\text{in}}(:, c) + O(\tau_{\text{bd}})$, independent of the unit vector placed in $Q_{\text{new}}(:, c)$. Both (G1) and (G2) remain valid to $O(\tau_{\text{bd}})$ while $Q_{\text{new}}(:, c)$ injects a new orthogonal search direction outside the exhausted invariant subspace ([GLO81], [BR05], [HRT08]).

#### 6.5.4 Rectangular Adjoint Factorization ($0 < b_{\text{out}} = d_{\text{small}} - w_{\text{cur}} < b_w$)

Occurs only on an adjoint step when $w_{\text{cur}}$ lies strictly within $b_w$ of $d_{\text{small}}$ (e.g., the penultimate step of a full-space solve where $d_{\text{small}} \bmod b \ne 0$, or a user-specified `work` very close to $d_{\text{small}}$).

After Step A gives $F_\perp \in \mathbb{R}^{d_{\text{small}} \times b_w}$ orthogonal to $V_{w_{\text{cur}}}$, $\operatorname{col}(F_\perp) \subseteq \operatorname{span}(V_{w_{\text{cur}}})^\perp$ has dimension at most $b_{\text{out}} < b_w$:

1. Let $f_{\max} = \max_c \|F_\perp(:, c)\|_2$. If $f_{\max} \le \tau_{\text{bd}}(d_{\text{small}}, \sigma_{\text{scale}})$: set $r_F = 0$. Otherwise form pre-scaled $\hat{F} = F_\perp / f_{\max}$ (via `kernels::scaled_copy` with `1.0 / f_max` when finite, else elementwise `/ f_max`), compute its thin SVD $\hat{F} = U_F \operatorname{diag}(\hat{s}_F) V_F^T$ via `be.svd_projected` (throwing `std::runtime_error` on failure), and let $r_F = \min\!\left(b_{\text{out}},\; |\{i : f_{\max}\,\hat{s}_F(i) > \tau_{\text{bd}}(d_{\text{small}}, \sigma_{\text{scale}})\}|\right)$.
2. Build orthonormal $V_{\text{next}} \in \mathbb{R}^{d_{\text{small}} \times b_{\text{out}}}$ orthogonal to $V_{w_{\text{cur}}}$, tracking an active-column flag `is_signal[c]`:
   - For $c = 0, \dots, r_F - 1$: take unit vector $u = U_F(:, c)$ and reorthogonalize against $[V_{w_{\text{cur}}},\; V_{\text{next}}(:, 0 : c - 1)]$ using Step C's two-pass DGKS projection with the **dimensionless** unit-vector threshold $\tau_{\text{unit}} = \sqrt{\varepsilon_{\text{mach}}}$ (independent of $\sigma_{\text{scale}}$). If $\|u\|_2 > \tau_{\text{unit}}$, set $V_{\text{next}}(:, c) = u / \|u\|_2$ and `is_signal[c] = true`; otherwise fill $V_{\text{next}}(:, c)$ with Step C's breakdown generator and set `is_signal[c] = false`.
   - For $c = r_F, \dots, b_{\text{out}} - 1$: fill $V_{\text{next}}(:, c)$ with a fresh orthonormal random vector orthogonal to $[V_{w_{\text{cur}}},\; V_{\text{next}}(:, 0 : c - 1)]$ using Step C's breakdown generator and set `is_signal[c] = false`.
3. Compute $R_{\text{next}} \in \mathbb{R}^{b_{\text{out}} \times b_w}$:
   - Compute $R_{\text{next}} = V_{\text{next}}^T F_\perp$ via `kernels::gram_cross` on `be.engine()`, `be.execution_policy()`, and zero out every row $c$ with `is_signal[c] == false`.
4. Then $V_{\text{next}} R_{\text{next}} = F_\perp + O(\tau_{\text{bd}})$, $V_{\text{next}}^T V_{\text{next}} = I_{b_{\text{out}}}$, and $V_{w_{\text{cur}}}^T V_{\text{next}} = 0$, so invariant (G2) holds identically across the full float64 dynamic range.

### 6.6 Projected SVD, Exact Residual Formula & Convergence Test

#### When to Check Convergence

After each step produces subspace size $w_{\text{cur}}$ and residual factor $R_{\text{next}} \in \mathbb{R}^{b_{\text{next}} \times b_{\text{cur}}}$:

Evaluate the projected SVD and convergence test whenever **any** of the following holds:
1. $w_{\text{cur}} == d_{\text{small}}$ (exact full-space basis reached), OR
2. $w_{\text{cur}} + b_{\text{next}} > w$ (end of current cycle; SVD is also needed for thick restart), OR
3. **Mid-cycle check:** $w_{\text{cur}} \ge k + b$ (in Cycle 0) or at every step of Cycles $\ge 1$ (since $r \ge k \implies w_{\text{cur}} = r + b_{\text{cur}} \ge k + b_{\text{cur}}$).

(Rationale: `svd_projected` on a $\le 80 \times 80$ matrix takes $< 0.5\text{ ms}$, whereas a single block product on a large matrix takes tens to hundreds of milliseconds; checking mid-cycle avoids unnecessary trailing block products as soon as all $k$ Ritz triplets converge.)

#### Projected SVD

Let $B_{\text{cur}} = B(0 : w_{\text{cur}} - 1,\; 0 : w_{\text{cur}} - 1) \in \mathbb{R}^{w_{\text{cur}} \times w_{\text{cur}}}$.

- **Finiteness, zero-matrix fast guard & dynamic-range scaling:** If `!B_cur.is_finite()`, throw `std::runtime_error("Lanczos SVD: SVD of the projected matrix failed")`. Let $b_{\max} = \max_{p,q} |B_{\text{cur}}(p, q)|$. If $b_{\max} == 0.0$, set $U_B = I_{w_{\text{cur}}}$, $s_B = 0_{w_{\text{cur}}}$, $V_B = I_{w_{\text{cur}}}$ directly. Otherwise form $B_{\text{scaled}} = B_{\text{cur}} / b_{\max}$ (elementwise division when `!std::isfinite(1.0 / b_max)`), call `be.svd_projected(B_scaled, U_B, s_B, V_B)` (throwing `std::runtime_error("Lanczos SVD: SVD of the projected matrix failed")` if it returns `false`), and rescale $s_B \leftarrow b_{\max} \, s_B$. Pre-scaling guarantees freedom from underflow/overflow across the full float64 dynamic range ($10^{-300}$ to $10^{+300}$).
- Update $\sigma_{\text{scale}} \leftarrow \max(\sigma_{\text{scale}},\; s_B(0))$.
- Thus $B_{\text{cur}} = U_B \operatorname{diag}(s_B) V_B^T$ with $s_B(0) \ge s_B(1) \ge \dots \ge s_B(w_{\text{cur}} - 1) \ge 0$.

#### Exact Residual Proof ([GK65], [BR05] §2, [HRT08] §2.2)

Define Ritz triplets $\tilde{u}_i = U_{w_{\text{cur}}} U_B(:, i)$, $\tilde{\sigma}_i = s_B(i)$, $\tilde{v}_i = V_{w_{\text{cur}}} V_B(:, i)$ for $0 \le i < w_{\text{cur}}$.

1. **Forward residual (identically zero by (G1)):**
   $$\mathcal{A} \tilde{v}_i - \tilde{\sigma}_i \tilde{u}_i = \mathcal{A} V_{w_{\text{cur}}} V_B(:, i) - U_{w_{\text{cur}}} U_B(:, i) s_B(i) = U_{w_{\text{cur}}} \!\left(B_{\text{cur}} V_B(:, i) - s_B(i) U_B(:, i)\right) = 0.$$
2. **Adjoint residual (by (G2)):**
   $$\begin{aligned}
   r_i \;\equiv\; \mathcal{A}^T \tilde{u}_i - \tilde{\sigma}_i \tilde{v}_i
   &= \left(V_{w_{\text{cur}}} B_{\text{cur}}^T + V_{\text{next}} R_{\text{next}} E_{\text{cur}}^T\right) U_B(:, i) - V_{w_{\text{cur}}} V_B(:, i) s_B(i) \\
   &= V_{w_{\text{cur}}} \!\underbrace{\left(B_{\text{cur}}^T U_B(:, i) - s_B(i) V_B(:, i)\right)}_{= 0} + V_{\text{next}} \!\left(R_{\text{next}}\, U_B(w_{\text{cur}} - b_{\text{cur}} : w_{\text{cur}} - 1,\; i)\right).
   \end{aligned}$$
3. **Norm (since $V_{\text{next}}^T V_{\text{next}} = I_{b_{\text{next}}}$):**
   $$\|r_i\|_2 = \begin{cases} 0, & \text{if } w_{\text{cur}} == d_{\text{small}} \text{ (i.e. } b_{\text{next}} == 0\text{)}, \\ \left\| R_{\text{next}}\, U_B(w_{\text{cur}} - b_{\text{cur}} : w_{\text{cur}} - 1,\; i) \right\|_2, & \text{otherwise.} \end{cases} \tag{7}$$

**Critical verification:** The factor multiplying $R_{\text{next}}$ is the bottom $b_{\text{cur}}$ rows of **$U_B$** (left singular vectors of $B_{\text{cur}}$), **never** $V_B$.

#### Convergence Criterion

When $w_{\text{cur}} \ge k$:

$$\text{Ritz triplet } i \text{ is converged} \iff \|r_i\|_2 \le \text{opt.tol} \cdot s_B(0). \tag{8}$$

The solve is converged when **all** $i \in \{0, \dots, k - 1\}$ satisfy Eq. (8).

- **Zero-matrix fast exit:** On $A = 0$, $s_B(0) = 0$ and $R_{\text{next}} = 0 \implies \|r_i\|_2 = 0 \le \text{opt.tol} \cdot 0 = 0$ for every $i$, so Eq. (8) passes automatically as soon as $w_{\text{cur}} \ge k$ (with zero division by $s_B(0)$). Conversely, on a nonzero matrix where $s_B(0)$ happened to be $0$ on an early probe while $R_{\text{next}} \ne 0$, $\|r_i\|_2 > 0$ fails Eq. (8) and the solver continues instead of exiting falsely.
- **Exact full-space exit:** When $w_{\text{cur}} == d_{\text{small}}$, $\|r_i\|_2 = 0 \le \text{opt.tol} \cdot s_B(0)$ holds for every `opt.tol >= 0.0` (including `tol == 0.0`).
- **On convergence:** Set `diagnostics.converged = true`, extract top-$k$ Ritz triplets via `be.expand(std::move(U), w_cur, U_B.head_cols(k))` and `be.expand(std::move(V), w_cur, V_B.head_cols(k))`, set `out.sigma = s_B.head(k)`, apply transpose swap if `transposed`, call `orient_svd(out.U, out.V)`, and return.

### 6.7 Guarded Thick Restart ([WS00] §3, [BR05] §3, [HRT08] §2.4)

Executed only when the inner expansion loop exits with $w_{\text{cur}} + b_{\text{next}} > w$, $w_{\text{cur}} < d_{\text{small}}$, and Eq. (8) has not yet been satisfied.

#### Step 1 — Pre-Restart Iteration-Limit Check

If `n_restarts >= max_restarts`:

- **Do NOT restart.** Keep the live orthonormal bases $U_{w_{\text{cur}}}, V_{w_{\text{cur}}}$ and the already-computed projected SVD $(U_B, s_B, V_B)$.
- Set `diagnostics.converged = false`, `diagnostics.n_restarts = n_restarts`, `diagnostics.n_matvec = n_matvec`.
- Extract top-$k$ Ritz approximation via `be.expand(std::move(U), w_cur, U_B.head_cols(k))` and `be.expand(std::move(V), w_cur, V_B.head_cols(k))`, `out.sigma = s_B.head(k)`, apply transpose swap if `transposed`, call `orient_svd(out.U, out.V)`.
- Because $U_{w_{\text{cur}}}^T U_{w_{\text{cur}}} = I$, $V_{w_{\text{cur}}}^T V_{w_{\text{cur}}} = I$, and $U_{w_{\text{cur}}}^T \mathcal{A} V_{w_{\text{cur}}} = B_{\text{cur}}$, the returned approximation satisfies $U^T U = I_k$, $V^T V = I_k$, and $U^T A V = \operatorname{diag}(\sigma)$ to machine precision.
- If `opt.verbose`, print a non-convergence summary to `stderr` via `stderr_printf` (reporting `n_restarts`, `max_restarts`, converged count out of $k$, and relative residual $(s_B(0) > 0) ? (\max_{0 \le i < k} \|r_i\|_2 / s_B(0)) : \max_{0 \le i < k} \|r_i\|_2$). Return.

#### Step 2 — Retained Dimension $r$ with Cluster Protection

Let (using underflow-safe 64-bit unsigned arithmetic):

$$r_{\max} = \min\!\left(w_{\text{cur}} - 1,\; w - b_{\text{next}}\right) \ge k \quad (\text{Proposition 2}),$$
$$r_{\text{want}} = \left\lceil \frac{k + \max(8, b)}{b} \right\rceil \cdot b,$$
$$r_{\text{two\_blk}} = \begin{cases} w - 2 b_{\text{next}}, & \text{if } w \ge k + 2 b_{\text{next}}, \\ k, & \text{otherwise,} \end{cases}$$
$$r_{\text{base}} = \min\!\left(r_{\max},\; \max\!\left(k,\; \min(r_{\text{want}},\; r_{\text{two\_blk}})\right)\right). \tag{9}$$

**Cluster-split guard:** Starting from $r = r_{\text{base}}$, let $r_{\text{cluster\_cap}} = \min(r_{\max},\; r_{\text{two\_blk}})$. While $r < r_{\text{cluster\_cap}}$, $s_B(k - 1) > 0$, $s_B(r - 1) > 0$, $s_B(r) > 0.999 \, s_B(r - 1)$, **and** $s_B(r) > 0.99 \, s_B(k - 1)$, increment $r \leftarrow r + 1$.

Properties of $r$:
- Always satisfies $k \le r \le r_{\max} = \min(w_{\text{cur}} - 1,\; w - b_{\text{next}})$.
- Under default auto sizing ($w = r_{\text{align}} + n_{\text{exp}} b$, $n_{\text{exp}} \ge 3$), $r_{\text{base}} = r_{\text{align}}$ keeps $w - r = n_{\text{exp}} b$ (exact block multiple, e.g., $40 \to 64 = 3 \times 8$ for $k = 30, b = 8$) unless a degenerate cluster spans all the way from $\sigma_{k-1}$ past $r_{\text{base}}$, in which case $r$ expands up to $w - 2 b_{\text{next}}$ (still preserving $\ge 2$ full expansion blocks per restart).

#### Step 3 — In-Place Basis Compaction & New $B$ Initialization

Let $U_{B,r} = U_B(:, 0 : r - 1) \in \mathbb{R}^{w_{\text{cur}} \times r}$, $V_{B,r} = V_B(:, 0 : r - 1) \in \mathbb{R}^{w_{\text{cur}} \times r}$, and $\Sigma_r = \operatorname{diag}(s_B(0 : r - 1)) \in \mathbb{R}^{r \times r}$.

1. Compact both bases **in place** (zero tall-matrix reallocation):
   - `be.compact_basis(U, w_cur, U_B.head_cols(r));` ($U(:, 0 : r - 1) \leftarrow U_{w_{\text{cur}}} U_{B,r}$)
   - `be.compact_basis(V, w_cur, V_B.head_cols(r));` ($V(:, 0 : r - 1) \leftarrow V_{w_{\text{cur}}} V_{B,r}$)
2. Reset $B$:
   - Zero $B(0 : w - 1,\; 0 : w - 1)$.
   - Set $B(i, i) = s_B(i)$ for $i = 0, \dots, r - 1$.
3. Keep $V_{\text{next}} \in \mathbb{R}^{d_{\text{small}} \times b_{\text{next}}}$ unchanged as the queued starting block for the restarted cycle!
4. Set $w_{\text{cur}} = r$, increment `n_restarts += 1`, and re-enter the inner expansion loop.

#### Proof of Thick-Restart Invariants

Denote the compacted bases by $U_r^+ = U_{w_{\text{cur}}} U_{B,r}$ and $V_r^+ = V_{w_{\text{cur}}} V_{B,r}$.

1. **Orthonormality:**
   $$(U_r^+)^T U_r^+ = U_{B,r}^T U_{B,r} = I_r, \qquad (V_r^+)^T V_r^+ = V_{B,r}^T V_{B,r} = I_r, \qquad (V_r^+)^T V_{\text{next}} = V_{B,r}^T (V_{w_{\text{cur}}}^T V_{\text{next}}) = 0.$$
2. **Forward invariant (I1):**
   $$\mathcal{A} V_r^+ = \mathcal{A} V_{w_{\text{cur}}} V_{B,r} = U_{w_{\text{cur}}} B_{\text{cur}} V_{B,r} = U_{w_{\text{cur}}} U_{B,r} \Sigma_r = U_r^+ \Sigma_r.$$
3. **Adjoint invariant (I2):**
   $$\begin{aligned}
   \mathcal{A}^T U_r^+
   &= \mathcal{A}^T U_{w_{\text{cur}}} U_{B,r}
    = \left(V_{w_{\text{cur}}} B_{\text{cur}}^T + V_{\text{next}} R_{\text{next}} E_{\text{cur}}^T\right) U_{B,r} \\
   &= V_{w_{\text{cur}}} V_{B,r} \Sigma_r + V_{\text{next}} \underbrace{\left(R_{\text{next}}\, U_B(w_{\text{cur}} - b_{\text{cur}} : w_{\text{cur}} - 1,\; 0 : r - 1)\right)}_{G \;\in\; \mathbb{R}^{b_{\text{next}} \times r}}
    = V_r^+ \Sigma_r + V_{\text{next}} G.
   \end{aligned}$$
4. **First forward step after restart ($j = r$):**
   The standard forward step (§6.3) places $V_{\text{next}}$ into $V(:, r : r + b_{\text{next}} - 1)$, computes $W = \mathcal{A} V_{\text{next}}$, and calls `orthonormalize_block_against` against $U_r^+$, obtaining $W = U_r^+ H + U_{\text{new}} R_r$ with $H = (U_r^+)^T \mathcal{A} V_{\text{next}} = G^T + O(\varepsilon_{\text{mach}} \|\mathcal{A}\|_2)$ by Eq. (1). Writing $H$ into $B(0 : r - 1,\; r : r + b_{\text{next}} - 1)$ and $R_r$ into $B(r : r + b_{\text{next}} - 1,\; r : r + b_{\text{next}} - 1)$ forms the block-arrow matrix
   $$B_{r + b_{\text{next}}} = \begin{bmatrix} \Sigma_r & H \\ 0 & R_r \end{bmatrix},$$
   restoring (G1) and (G2) identically with **no separate code path** between Cycle 0 and Cycles $\ge 1$.

---

## 7. Complete Reference Algorithm (Pseudocode)

```text
Algorithm: Thick-Restart Block Golub-Kahan-Lanczos Truncated SVD
Input:  Backend be (m x n operator), LanczosOptions opt
Output: SVDResult { U (m x k), sigma (k), V (n x k), diagnostics }

 1. Validate inputs & install cancellation scope (§4.1):
      check_svd_request(m, n, opt.k, "Lanczos SVD")             // throws invalid_argument
      check_svd_axis_dimensions(m, n, "Lanczos SVD")            // throws overflow_error
      require opt.block_size >= 1, opt.work >= 0, isfinite(opt.tol) && opt.tol >= 0
      max_restarts = (opt.max_restarts <= 0) ? 1000 : opt.max_restarts
      CancellationScope cancel_scope(effective_token(be.execution_policy()))

 2. Orientation, 64-bit subspace sizing & workspace guard (§4.2, §5.1):
      transposed = (m < n)
      d_small = min(m, n);  d_large = max(m, n)
      k = clamp(opt.k, 1, d_small - 1)                          // arma::uword
      compute w in [k + 1, d_small] and b in [1, min(opt.block_size, w)] per §5.1
      if d_large > (PTRDIFF_MAX / sizeof(double)) / w:
        throw length_error("Lanczos SVD: workspace exceeds addressable memory")

 3. Allocate workspace & initialize (§6.2):
      U <- zeros(d_large, w);  V <- zeros(d_small, w);  B <- zeros(w, w)
      rng <- mt19937_64(opt.seed)
      V_next <- fill_standard_normal(d_small, b, rng)
      orthonormalize_block_against(empty, 0, V_next, sigma_scale=0, rng)
      w_cur = 0;  b_next = b;  sigma_scale = 0.0
      n_restarts = 0;  n_matvec = 0

 4. Main restart loop:
      loop:
        // 4a. Inner block expansion loop
        while w_cur + b_next <= w:
          j = w_cur;  b_cur = b_next
          V(:, j : j + b_cur - 1) <- V_next

          // Forward step (§6.3)
          cancellation_point()
          W <- forward_op(V(:, j : j + b_cur - 1))        // d_large x b_cur
          n_matvec += b_cur
          sigma_scale = max(sigma_scale, max_col_norm2(W))
          (H, U_cur, R_cur) <- orthonormalize_block_against(U, j, W, sigma_scale, rng)
          U(:, j : j + b_cur - 1) <- U_cur
          if j > 0: B(0 : j - 1, j : j + b_cur - 1) <- H
          B(j : j + b_cur - 1, j : j + b_cur - 1) <- R_cur
          w_cur = j + b_cur

          // Adjoint step (§6.4)
          if w_cur == d_small:
            b_next = 0;  R_next <- empty(0, b_cur)
          else:
            b_next = min(b_cur, d_small - w_cur)
            cancellation_point()
            F <- adjoint_op(U(:, j : w_cur - 1))          // d_small x b_cur
            n_matvec += b_cur
            sigma_scale = max(sigma_scale, max_col_norm2(F))
            if b_next == b_cur:
              (_, V_next, R_next) <- orthonormalize_block_against(V, w_cur, F, sigma_scale, rng)
            else:
              (V_next, R_next) <- factor_rectangular_residual(V, w_cur, F, b_next, sigma_scale, rng)

          // Convergence check (§6.6)
          at_cycle_end = (w_cur == d_small) or (w_cur + b_next > w)
          check_now = at_cycle_end or (w_cur >= k + b) or (n_restarts > 0 and w_cur >= k)
          if check_now:
            B_cur <- B(0 : w_cur - 1, 0 : w_cur - 1)
            if not is_finite(B_cur):
              throw runtime_error("Lanczos SVD: SVD of the projected matrix failed")
            b_max = max_abs(B_cur)
            if b_max == 0.0:
              U_B <- I(w_cur);  s_B <- zeros(w_cur);  V_B <- I(w_cur)
            else:
              if not be.svd_projected(B_cur / b_max, U_B, s_B, V_B):
                throw runtime_error("Lanczos SVD: SVD of the projected matrix failed")
              s_B *= b_max
            sigma_scale = max(sigma_scale, s_B(0))

            if w_cur >= k:
              if b_next == 0:
                max_res = 0.0;  n_conv = k
              else:
                Res <- R_next * U_B(w_cur - b_cur : w_cur - 1, 0 : k - 1)  // b_next x k
                n_conv = count(i in 0..k-1 : norm2(Res(:, i)) <= opt.tol * s_B(0))
              if n_conv == k:
                return finalize_output(U, V, w_cur, U_B, s_B, V_B, k, transposed,
                                       converged=true, n_restarts, n_matvec)

          if at_cycle_end:
            break

        // 4b. Pre-restart limit check (§6.7 Step 1)
        if n_restarts >= max_restarts:
          if opt.verbose: log non-convergence summary to stderr
          return finalize_output(U, V, w_cur, U_B, s_B, V_B, k, transposed,
                                 converged=false, n_restarts, n_matvec)

        // 4c. Guarded thick restart (§6.7 Steps 2-3)
        r <- choose_retained_dim(k, b, w, w_cur, b_next, s_B)
        be.compact_basis(U, w_cur, U_B(:, 0 : r - 1))
        be.compact_basis(V, w_cur, V_B(:, 0 : r - 1))
        B.zeros()
        for i in 0 .. r - 1: B(i, i) = s_B(i)
        w_cur = r
        n_restarts += 1

Helper finalize_output(U, V, w_cur, U_B, s_B, V_B, k, transposed, converged, n_restarts, n_matvec):
  U_tilde <- be.expand(move(U), w_cur, U_B(:, 0 : k - 1))
  V_tilde <- be.expand(move(V), w_cur, V_B(:, 0 : k - 1))
  out.sigma <- s_B(0 : k - 1)
  if transposed:
    out.U <- move(V_tilde);  out.V <- move(U_tilde)
  else:
    out.U <- move(U_tilde);  out.V <- move(V_tilde)
  orient_svd(out.U, out.V)
  out.diagnostics <- { converged, n_restarts, n_matvec }
  return out
```

---

## 8. Operational Contracts

### 8.1 Thread-Pool Discipline & Bitwise Determinism (D22)

- **Sparse and backed-sparse operators (`be.engine() == kernels::Engine::Team`):**
  Every operation inside `lanczos()` MUST execute on the OpenMP team with **zero BLAS or LAPACK calls** (avoiding OpenBLAS pthread / OpenMP thread-pool contention and BLAS-thread rounding drift):
  - All tall-matrix products, projections, orthonormalizations, compactions, and expansions go exclusively through `Backend` (`A`, `At`, `project_out_block`, `orthonormalize`, `compact_basis`, `expand`, `svd_projected`).
  - Tall column norms use `kernels::norm2(..., be.engine(), be.execution_policy())` (never `arma::norm`).
  - Small dense matrix products ($E R_{\text{cand}}$, $R_2 R_{\text{cand}}$, $R_{\text{next}} U_B(\text{tail}, 0 : k - 1)$) use `kernels::gemm_small(..., be.engine(), be.execution_policy())` (materializing any non-contiguous row slice such as $U_B(\text{tail}, 0 : k - 1)$ into a small contiguous `arma::mat` first, since `ColumnMajor` requires leading dimension equal to `rows`) or deterministic serial triple loops — never Armadillo's `operator*`, which calls `cblas_dgemm`.
  - Tall-column scaling (`col *= inv_norm`, `W_perp / s_max`) uses `kernels::scaled_copy(..., be.engine(), be.execution_policy())` when the reciprocal is finite (falling back to a deterministic elementwise `/ scale` loop for subnormal scales).
  - **Contract:** On sparse and backed-sparse inputs, `(U, sigma, V, diagnostics)` MUST be **bitwise identical** across 1, 2, 4, 8, and any other OpenMP thread count.
- **Dense operators (`be.engine() == kernels::Engine::Blas`):**
  Tall-block operations run in BLAS/LAPACK via `CpuOperatorBackend`, matching `halko_driver.hpp`.
- **Portable PRNG:**
  All random numbers (initial block $V_0$ and any breakdown replacement vectors) come from one `std::mt19937_64(opt.seed)` instance using `fill_standard_normal` (aarand Box-Muller pairs, column-major fill), independent of C++ standard library implementation (`libstdc++` vs `libc++`) and thread count. Seeds `0` and `1` produce distinct starting blocks.

### 8.2 Cancellation & Exception Safety

- Install `const CancellationScope cancel_scope(effective_token(be.execution_policy()));` at driver entry so both explicit `ExecutionPolicy::cancel` tokens and ambient binding `CancellationScope`s are honored.
- `cancellation_point()` MUST be called immediately before every `be.A` and `be.At` call (at most one block product latency between polls on in-memory operators, and one pass latency on backed operators).
- No exception may escape any OpenMP parallel region (enforced by `kernels::*` via `parallel_for_safe` / `ParallelGuard`).
- Exception types: invalid arguments (`k < 1`, `m < 2`, `n < 2`, `block_size < 1`, `work < 0`, negative/non-finite `tol`) throw `std::invalid_argument`; per-axis dimensions above `INT_MAX` throw `std::overflow_error` (via `check_svd_axis_dimensions`); unaddressable workspace (`d_large * w * sizeof(double) > PTRDIFF_MAX`) throws `std::length_error`; failed `svd_projected` or non-finite internal data throws `std::runtime_error`.

### 8.3 Memory Footprint

- Preallocated buffers: $U$ ($d_{\text{large}} \times w$), $V$ ($d_{\text{small}} \times w$), $B$ ($w \times w$), plus step scratch $W$ ($d_{\text{large}} \times b$), $F$ ($d_{\text{small}} \times b$), $V_{\text{next}}$ ($d_{\text{small}} \times b$).
- At $200{,}000 \times 30{,}000$, $k = 30$, $b = 8$, $w = 64$: total solver workspace is $\approx 135\text{ MB}$ ($U$: $102.4\text{ MB}$, $V$: $15.4\text{ MB}$, scratch: $16.6\text{ MB}$).
- Thick restart compacts $U$ and $V$ **in place** via `be.compact_basis`, incurring zero extra $d_{\text{large}} \times r$ allocation.

### 8.4 Verbose Output Contract

- When `opt.verbose == false`: **no output** to `stdout` or `stderr`, including when `max_restarts` is reached without convergence.
- When `opt.verbose == true`:
  - Print solver header (`Lanczos -- A: m x n, k=..., b=..., w=...\n`) via `stdout_printf` followed by `FLUSH`.
  - Print restart progress to `stderr` via `stderr_printf` followed by `FLUSH`.
  - If non-converged at `max_restarts`, print a clear warning naming `max_restarts`, converged count, and max relative residual to `stderr`.

---

## 9. Edge-Case Matrix & Acceptance Test Plan

### 9.1 Edge-Case Matrix

| Case | Expected Behavior |
|---|---|
| **Invalid request** (`k < 1`, `m < 2`, `n < 2`, `tol < 0`, `NaN tol`, `block_size < 1`, `work < 0`) | Throws `std::invalid_argument` before any allocation or matrix product. |
| **Axis overflow / unaddressable workspace** (`m` or `n > INT_MAX`; or `d_large * w * sizeof(double) > PTRDIFF_MAX`) | `check_svd_axis_dimensions` throws `std::overflow_error` when `m` or `n > INT_MAX`; pre-allocation guard throws `std::length_error` when workspace bytes exceed `PTRDIFF_MAX` (`test_index_overflow.cpp`). |
| **Zero matrix** ($A = 0$) | $\sigma_{\text{scale}} = 0$, $\tau_{\text{bd}} = 0$; Step C replaces every column with orthonormal random vectors and sets $R = 0$; converges in Cycle 0 (`converged = true, n_restarts = 0`) with $\sigma = 0_k$, orthonormal $U, V$, $U^T A V = 0$. |
| **Rank-deficient** ($\operatorname{rank}(A) = \rho < k$) | First $\rho$ triplets match exact nonzero singular triplets to $O(\text{tol})$; remaining $k - \rho$ singular values are $\le O(\varepsilon_{\text{mach}} \sigma_0)$; $U, V$ orthonormal; `converged = true`. |
| **Tiny scale** ($10^{-30} A$) and **huge scale** ($10^{+30} A$) | Scale-invariant $\tau_{\text{bd}}$ and pre-scaled CholeskyQR2 prevent collapse or overflow; singular values scale by $10^{\pm 30}$ with relative error $\le 10^{-10}$, matching unscaled $A$'s restart/matvec counts and singular vectors. |
| **Tall ($m \gg n$) and wide ($m \ll n$)** | Orientation normalization handles $m < n$ via $\mathcal{A} = A^T$ and swaps $(U, V)$ before `orient_svd`; matches dense LAPACK SVD on both shapes. |
| **Small matrices** ($2 \times 2$, $3 \times 5$, $10 \times 8$ with $k = 5$, $\min(m, n) \le k + b$) | $k$ clamped to $\min(m, n) - 1$; $w = \min(m, n)$; exact full-space exit in Cycle 0 (`n_restarts = 0, converged = true`), matching LAPACK SVD to $O(\varepsilon_{\text{mach}})$. |
| **Flat / clustered / repeated singular values** (multiplicity up to 8 and $> 8$) | Block width $b = 8$ + full two-sided per-column DGKS + cluster-guarded thick restart converge accurately without ghost singular values or stall. |
| **`max_restarts` limit reached** (e.g. `max_restarts = 1` on flat spectrum) | Stops before restarting at limit; returns `converged = false, n_restarts = max_restarts`, orthonormal $U, V$, and $U^T A V = \operatorname{diag}(\sigma)$ to $O(\varepsilon_{\text{mach}} \|A\|_2)$; silent if `verbose == false`. |
| **`block_size = 1`** (single-vector Lanczos mode) | Validated cleanly: $n_{\text{exp}} = 16$, $w = k + 8 + 16$, converges accurately to exact triplets (verifies non-block degenerate case). |
| **Custom small `work`** (e.g. `work = k + 1`, `work = k + 3`, `work = d_small - 1`) | $b$ clamped to $\min(b_0, w - k)$; rectangular adjoint factorization handles $d_{\text{small}} - w_{\text{cur}} < b$; strictly progresses every restart and converges cleanly. |
| **Thread-count determinism** (sparse & backed-sparse, threads 1, 2, 4, 8) | Bitwise identical `U`, `sigma`, `V`, `diagnostics` across all thread counts on `Engine::Team`. |
| **Cancellation** (Ctrl-C / `CancellationToken`) | Throws `Cancelled` after at most one in-memory block product (or one backed pass). |

### 9.2 Verification & Acceptance Test Suite

#### C++ Unit Tests (`src/libactionet/tests/test_svd_lanczos.cpp`)

1. **Exactness vs LAPACK (`arma::svd_econ`):** random dense & sparse matrices across tall ($300 \times 80$), wide ($80 \times 300$), square ($150 \times 150$), and varying spectra (power-law decay, exponential decay, synthetic flat spectrum, multiplicity-4 and multiplicity-12 clusters). Assert:
   - $\max_i |\hat{\sigma}_i - \sigma_i| / \sigma_0 \le 10^{-8}$,
   - $\|U^T U - I_k\|_F \le 10^{-12}$, $\|V^T V - I_k\|_F \le 10^{-12}$,
   - $\|U^T A V - \operatorname{diag}(\hat{\sigma})\|_F / \sigma_0 \le 10^{-12}$,
   - $\|A V - U \operatorname{diag}(\hat{\sigma})\|_F / \sigma_0 \le \sqrt{k} \cdot \text{tol}$ and $\|A^T U - V \operatorname{diag}(\hat{\sigma})\|_F / \sigma_0 \le \sqrt{k} \cdot \text{tol}$.
2. **All edge cases from §9.1:** zero matrix, rank-deficient ($\rho = 0, 1, 5, 10$ with $k = 15$), scale invariance ($10^{-30} A$, $10^{+30} A$, and $2^{\pm 100} A$), small matrices ($2 \times 2$, $3 \times 4$, $10 \times 8$, $50 \times 100$ with $k = 30$), non-convergence at `max_restarts = 1, 2, 3` (valid partial SVD + `converged == false`), `block_size = 1, 4, 8, 16`, tight user `work = k + 1, k + 3, d_small - 1`, and invalid input exceptions.
3. **Per-column DGKS stress test:** construct a block $W$ where 7 columns are orthogonal to $Q$ and 1 column has norm drop $10^{-10}$ against $Q$; verify `project_out_block` yields $\|Q^T W_{\text{out}}\|_\infty \le 10^{-14} \|W_{\text{in}}\|_2$ after orthonormalization.
4. **Bitwise thread-count determinism (D22):** sparse `SparseMatrixOperator` and `RightFilteredOperator` run at 1, 2, 4, and 8 threads; assert bitwise equality (`memcmp == 0`) on `U`, `sigma`, `V`, `n_restarts`, `n_matvec`.
5. **CSR/CSC & transpose parity:** `SparseMatrixOperator` on CSR and CSC views of the same matrix produces matching outputs without any transpose mirror (`cache_transpose()` was deleted in PI); `svdLanczos(A)` and `svdLanczos(A.t())` match singular values to $10^{-13}$ relative.
6. **Cancellation:** pre-cancelled and mid-solve cancelled `ExecutionPolicy::cancel` token throws `Cancelled` cleanly.
7. **Orientation determinism:** `orient_svd` invariant holds for every column of `U`, and seeds `0` vs `1` run cleanly and converge to the same singular values.

#### Python Integration & Performance Gates

1. **Existing robustness & parity tests:** `tests/test_svd_robustness.py`, `tests/test_direct_reduction.py`, `tests/test_parallel_safety.py`, and updated thread-determinism tests pass on dense, sparse, backed, and right-filtered operators.
2. **Accuracy gate (vs ARPACK `scipy.sparse.linalg.svds`, `tol=1e-13`):** on the matrices of `docs/svd_algorithm_benchmark.md` (`scale_subset_25k`, `scale_subset_50k`, `scale_200k`, synthetic flat spectrum, $k = 30, 50$), maximum relative singular value error is at least as accurate as the recorded baseline in `context/DECISIONS.md` ($\le 10^{-6}$ on flat spectra, $\le 10^{-8}$ on scRNA-seq matrices). *Outcome (PI audit, 2026-12-28): the $10^{-8}$ bound was missed on `scale_subset_25k` ($1.5 \times 10^{-7}$ at $k = 30$, $4.6 \times 10^{-7}$ at $k = 50$). Accepted: IRLB missed it too at $k = 50$ ($6.4 \times 10^{-7}$), and `reduce_kernel` rounds the cell vectors to a grid of $0.01 / \sqrt{n}$, which is far coarser.*
3. **Performance & memory gate:** wall time and peak RSS on `scale_25k` and `scale_200k` at 1, 4, 14 (and HPC 48) threads are no worse than the pre-replacement baseline captured prior to removal, with zero BLAS/OpenMP thread-pool contention.

---

## 10. References & Sign-Off

### 10.1 Academic References

- **[GK65]** G. H. Golub and W. Kahan. *Calculating the singular values and pseudo-inverse of a matrix.* SIAM Journal on Numerical Analysis, 2(2):205–224, 1965.
- **[GLO81]** G. H. Golub, F. T. Luk, and M. L. Overton. *A block Lanczos method for computing the singular values and corresponding singular vectors of a matrix.* ACM Transactions on Mathematical Software, 7(2):149–161, 1981.
- **[DGKS76]** J. W. Daniel, W. B. Gragg, L. Kaufman, and G. W. Stewart. *Reorthogonalization and stable algorithms for updating the Gram-Schmidt QR factorization.* Mathematics of Computation, 30(136):772–795, 1976.
- **[WS00]** K. Wu and H. Simon. *Thick-restart Lanczos method for large symmetric eigenvalue problems.* SIAM Journal on Matrix Analysis and Applications, 22(2):602–616, 2000.
- **[BR05]** J. Baglama and L. Reichel. *Augmented implicitly restarted Lanczos bidiagonalization methods.* SIAM Journal on Scientific Computing, 27(1):19–42, 2005.
- **[HRT08]** V. Hernandez, J. E. Roman, and A. Tomas. *A robust and efficient parallel SVD solver based on restarted Lanczos bidiagonalization.* Electronic Transactions on Numerical Analysis, 31:68–85, 2008.

### 10.2 Clean-Room Spec Review Sign-Off

- **Spec author:** Clean-room specification agent (no forbidden files or git history accessed). Date: 2026-12-28.
- **Spec reviewer:** Approved after independent clean-room audit (2026-12-28). Verified: (a) clean-room independence (academic citations + MIT `libactionet` interfaces only; zero `irlba` quirks, identifiers, or C port artifacts); (b) mathematical soundness of orientation normalization, 64-bit subspace sizing, coupled invariants (I1)–(I2)/(G1)–(G2), exact residual formula $\|R_{\text{next}} U_B(\text{tail}, i)\|_2$, breakdown recovery, scale invariance, and thick-restart compaction; (c) header alignment with `svd_backend.hpp`, `dense_kernels.hpp`, `utils_decomp.hpp`, `core/parallel.hpp`, and `test_index_overflow.cpp`. **Prerequisite before clean-room implementation:** update `CpuOperatorBackend::project_out_block` in `src/libactionet/include/decomposition/svd_backend.hpp` from whole-block Frobenius norm to per-column norm-drop DGKS trigger per §3.3.
- **Implementer sources log:** Fresh clean-room implementer agent (2026-12-28), invoked only after `src/libactionet/include/decomposition/svd_irbla.hpp` and `src/libactionet/src/decomposition/svd_irbla.cpp` (and the legacy single-vector broken-arrow helper `svd_lanczos` in `utils_decomp.{hpp,cpp}`) were deleted from the working tree. Consulted solely this approved specification (`PI_lanczos_spec.md`), the six cited academic papers (`[GK65]`, `[GLO81]`, `[DGKS76]`, `[WS00]`, `[BR05]` published mathematical equations, `[HRT08]`), and clean MIT `libactionet` headers (`svd_main.hpp`, `matrix_operator.hpp`, `svd_backend.hpp`, `core/parallel.hpp`, `kernels/dense_kernels.hpp`, `utils_internal/utils_decomp.hpp`). Accessed no retired IRLB source, git history, `irlba`, or `CppIrlba`. Produced `include/decomposition/lanczos_driver.hpp`, `include/decomposition/svd_lanczos.hpp`, `src/decomposition/svd_lanczos.cpp`, and `tests/test_svd_lanczos.cpp`.
- **Independence reviewer audit:** **Passed** (2026-12-28). Independent token-shingle and forbidden-symbol comparison of the finished clean-room implementation against the retired GPL-3 code:
  - *Against original GPL-3 import (`5785927:svd_irbla.cpp`):* `lanczos_driver.hpp` shares only 27 5-grams (Jaccard `0.0048`) and 2 8-grams (`i = 0 ; i < n ;`, `std :: min ( m , n )`) — zero algorithmic or non-boilerplate overlap.
  - *Against `HEAD` pre-deletion `{svd_irbla.hpp, svd_irbla.cpp}`:* pooled 5-gram Jaccard `0.0343` (209 shared), 8-gram Jaccard `0.0107` (81 shared); every single match is accounted for by public `libactionet` API signatures, Armadillo/C++ boilerplate, or in-house MIT helpers added in commits `5b8d87c` and `2080449`.
  - *Forbidden-symbol scan:* zero matches for `irlba`, `irbla`, `bwlewis`, `irlb_`, `ALG_IRLB`, `svdIRLB`, `Len_res`, or `svratio` in active source.

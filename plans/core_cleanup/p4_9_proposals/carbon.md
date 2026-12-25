# P4.9 / D14 Proposal (`carbon`): Unified Implicit `ProjectedKernelOperator`

## Executive Summary

Replace post-hoc Brand low-rank SVD deflation in **both** `reduce_kernel` and `correct_batch_effect` / `correct_basal_expression` with a single `MatrixOperator` decorator, `ProjectedKernelOperator`, representing $K_{\text{corr}} = (S + B_0 A_0^\top)(I_g - Z_{\text{corr}} Z_{\text{corr}}^\top) = S(I_g - Z_{\text{corr}} Z_{\text{corr}}^\top) + B_0 A_0^\top$, solved directly by the unified `svdIRLB` and `svdHalko` drivers (`[measured]`). Pair this with: (1) **2 internal Ritz guard vectors** in IRLB (`dim_internal = k + 2`, slicing `:k`), cutting near-doublet matvecs by **2.0x–4.7x** while reaching `<1e-12` error; (2) **half-step-conditioned fused `normal_matmat` Halko** (`K^\top Q_Y = Z R_Y^{-1}`) with default **`oversample = 10`** (revising D6), cutting backed `reduce_kernel` I/O from **14 passes to 7** and backed corrections to **6–7 passes**; and (3) **dropping $B_{\text{corr}} = -S Z_{\text{corr}}$ materialization/storage** (`obsm["{key}_B"]` stays $m \times 2$ $B_0$; `varm["{key}_A"]` stores $[A_0, Z_{\text{corr}}]$), saving $r$ sparse matvecs and **1.21 GB** of dense `obsm` RAM/disk per reduction at 1.15M cells $\times$ 130 donors (`[measured]`). **Main risk**: corrections become iterative/randomized SVDs (~5–7s on 25k sparse vs ~0.7–1.5s Brand today) requiring `svd_algorithm`/`seed`/`max_it` inheritance, and keeping `_B` at $m \times 2$ requires relaxing the `A.n_cols == B.n_cols` check in Python, C++, and `actionet-r` (`[read in code]`).

---

## Evidence Key & Scratch Artifacts

Every claim below is tagged `[measured]`, `[read in code]`, `[taken from brief]`, or `[assumed]`. Raw scripts and outputs live in `data/_p4_scratch/p49_carbon/`:
- `00_inspect_data.py` $\to$ `00_inspect_data.json` (shapes, covariates, build info)
- `01a_build_refs.py` $\to$ `refs_reduce_kernel.npz` (exact dense SVD on `synthetic`; `svds(tol=1e-12)` on `scale_25k_norm`)
- `01b_reduce_kernel_experiments.py` $\to$ `01b_reduce_kernel_results.json` (`reduce_kernel` mechanisms, Brand $k+p$, implicit IRLB/Halko, fused half-step)
- `02_corrections_and_many_batches.py` $\to$ `02_corrections_results.json` (vanilla, grouped, basal, chained, 120/130-donor, headroom $h \in [0, 50]$, 1-pass vs 2-pass Brand, `decorrelate_from_reduction`)
- `03_halko_consumers_and_50k.py` $\to$ `03_halko_consumers_50k.json` (5-seed Halko sweeps, parasitic batch leakage, `smooth_kernel`, `precomputed_svd`, 50k check)

---

## 1. Mathematical Mechanism

### 1.1 `reduce_kernel` centering (`src/libactionet/src/action/reduce_kernel.cpp:59-73, 106-132`)
Given normalized $S \in \mathbb{R}^{m \times g}$ (`cells x genes`), `computeKernelPerturbationTerms*` forms $\mu = \frac{1}{m} S^\top 1_m$, $a_1 = \mu / \|\mu\|_2$, $b_1 = -S a_1$, $c = \frac{1}{g} S 1_g$, $\bar{a}_1 = \frac{1}{g} 1_g^\top a_1$, $b_2 = -(\bar{a}_1 b_1 + c)$, $A_0 = [a_1, 1_g] \in \mathbb{R}^{g \times 2}$, $B_0 = [b_1, b_2] \in \mathbb{R}^{m \times 2}$ (`[read in code]`). Algebraically:
$$K_0 = S + B_0 A_0^\top = S(I_g - a_1 a_1^\top)\!\left(I_g - \tfrac{1}{g} 1_g 1_g^\top\right) = S P_1 H_g, \qquad K_0 1_g = 0,\quad 1_m^\top K_0 = 0.$$
Let $u_1 = \frac{1}{\sqrt{g}} 1_g$ and $\cos\phi = u_1^\top a_1 = \frac{\|\mu\|_1}{\sqrt{g}\|\mu\|_2}$. On $\operatorname{span}(u_1, a_1)$, $P_1 H_g$ has singular values **$0$ and $\cos\phi$** (on $\{\operatorname{span}(u_1, a_1)\}^\perp$ it is the identity) (`[measured]`, exact algebra):
- On non-negative log-counts, $\angle(a_1, v_1(S))$ is small (`1.18°` on `synthetic`, `4.07°` on `scale_25k`) and $\cos\phi$ is moderate (`0.737` on `synthetic`, `0.550` on `scale_25k`), so **1 dominant mode is annihilated** and a second direction is attenuated by $\cos\phi$ (`[measured]`, `01b`).
- When $\cos\phi \to 0$ (e.g., pre-centered inputs where $\bar{a}_1 \approx 0$, or highly sparse disjoint marker genes), $P_1 H_g$ kills **2 full dimensions** (`[read in code]`, algebraic).

**Why P4.9's "compute $k+2$ on $S$, Brand $\to k$" is NOT exact** (`[measured]`, refuting P4.9 line 325):
Applying `perturbedSVD` (`src/libactionet/src/decomposition/svd_main.cpp:105-204`) to the exact rank-$(k+p)$ truncation $S_{k+p}$ with full-$S$ $B_0$ factorizes:
$$M_{k+p} = S_{k+p} + B_0 A_0^\top = S_{k+p} P_1 H_g - S_{>k+p}(I_g - P_1 H_g).$$
Two errors persist for any small $p$:
1. **Row-centering failure (tail leakage)**: $(S_{k+p} + B_0 A_0^\top) u_1 = -S_{>k+p} u_1 \ne 0$. Because $u_1 = \frac{1}{\sqrt{g}} 1_g$ weights all $g$ genes equally, $\|S_{>k+p} u_1\|_2$ barely decays with $p$: on `scale_25k`, it is **`74.44` at $r=30$, `73.26` at $r=32$, and `68.40` at $r=40$** (`41.83 -> 37.48` on `synthetic`) (`[measured]`, `01b`).
2. **Subspace mixing**: Even replacing $M_{k+p}$ by $S_{k+p} P_1 H_g$ omits $S_{>k+p} P_1 H_g$. Feeding the **exact** rank-$(k+2)$ SVD of $S$ into `_core.perturbed_svd` gives `max_rel_err = 4.32e-4` (`last_u_cos = 0.9948`) on `synthetic` ($p=1$ gives **`last_u_cos = 0.2622`**!) and **`max_rel_err = 1.19e-3`, `min_u_cos = 0.9261` (~$22^\circ$ interior vector rotation)** on `scale_25k` — **1,190x worse than P4.9's `1e-6` gate** even at $p=2$, and still `8.76e-4` at $p=15$ (`[measured]`, `01b`, `03`).

### 1.2 Batch & basal orthogonalization (`src/libactionet/src/decomposition/orthogonalization.cpp:73-145`)
`prior_gene_basis_` and `correction_basis_` form $W = \operatorname{orth}([A_{\text{prior}}, 1_g])$ and project $Z_{\text{raw}}$ ($S^\top D$ for batch, `basal` for basal) off $W$ twice with SVD rank threshold `1e-10`, yielding $Z \in \mathbb{R}^{g \times r}$ with $Z^\top Z = I_r$ and **$A_0^\top Z = 0$** (`max |A0' Z| <= 1.2e-14` across all tests) (`[read in code]`, `[measured]`, `02`). Thus $B_{\text{corr}} = -S Z = -K_0 Z$.

**Exact Block-Orthogonal Decomposition of Brand Correction** (`[measured]`, `02`, `03`):
Starting from a rank-$(k+h)$ truncation $K_0 = K_{k+h} + K_{>k+h}$, `orthogonalize_core_` computes the SVD of:
$$M_{\text{Brand}} = K_{k+h} - K_0 Z Z^\top = \underbrace{K_{k+h}(I_g - Z Z^\top)}_{M_1:\ \operatorname{col} \subseteq U_{k+h},\ \operatorname{row} \subseteq Z^\perp} \;+\; \underbrace{(-K_{>k+h} Z Z^\top)}_{M_2:\ \operatorname{col} \subseteq U_{>k+h},\ \operatorname{row} \subseteq \operatorname{span}(Z)}.$$
Because $U_{k+h}^\top U_{>k+h} = 0$ and $(I_g - Z Z^\top) Z = 0$, **$M_1^\top M_2 = 0$ and $M_1 M_2^\top = 0$ identically**. Hence $\operatorname{SVD}(M_{\text{Brand}}) = \operatorname{SVD}(M_1) \sqcup \operatorname{SVD}(M_2)$:
- Every singular triple of $M_{\text{Brand}}$ comes **either** from zero-pass $M_1 = K_{k+h}(I_g - Z Z^\top)$ (confirming to 15 digits that $B_{\text{corr}} = -S Z$ contributes zero accuracy to valid modes; `[measured]`, `02`) **or** from $M_2 = -K_{>k+h} Z Z^\top$.
- Whenever removing $Z$ deflates modes of $K_{k+h}$ below $\sigma_1(K_{>k+h} Z)$, **Brand sorts parasitic singular triples of $M_2$ into the top-$k$ output whose right singular vectors lie 100% inside the batch subspace $\operatorname{span}(Z)$**! On `scale_25k` (`Sample_ID`, $r=25$), current `correct_batch_effect` outputs **`||Z' V_corr||_2 = 1.000000`**, with 4 of the last 5 gene-loading vectors 99.95%–100.00% pure batch (`[0.9995, 0.9999, 0.0009, 1.0000, 0.9995]`) (`[measured]`, `03`).

---

## 2. `reduce_kernel` Options, IRLB Matvec Diagnosis, and Backed Pass Fusion

### 2.1 Option 1 (Oversampled $S$ + Brand) vs Option 2 (Implicit `PerturbedOperator` on $K_0$)

| Dataset ($k=30$) | Method | Matvecs / Passes | `>5%` err | `max_rel_err` | `min_u_cos` | `last_u_cos` |
|---|---|---:|---:|---:|---:|---:|
| `synthetic` | Current IRLB (`S` at $k$ + Brand) | 200 mv | 1 | `6.69e-1` | `0.0108` | `0.0108` |
| `synthetic` | Oversampled IRLB (`S` at $k+2$ + Brand) | 344 mv | 0 | `4.32e-4` | `0.9945` | `0.9945` |
| `synthetic` | Implicit $K_0$ IRLB (`dim=30, work=37`) | 1614 mv (1404 C++) | 0 | `2.81e-8` | `0.9999` | `0.9999` |
| `synthetic` | **Implicit $K_0$ IRLB (`dim=32->30, work=39`)** | **344 mv** | **0** | **`7.39e-13`** | **`1.0000`** | **`1.0000`** |
| `scale_25k` | Current IRLB (`S` at $k$ + Brand) | 144 mv | 1 | `7.19e-1` | `0.0948` | `0.0948` |
| `scale_25k` | Oversampled IRLB (`S` at $k+2$ + Brand) | 204 mv | 0 | `1.19e-3` | `0.9260` | `0.9986` |
| `scale_25k` | Implicit $K_0$ IRLB (`dim=30, work=37`) | 158 mv | 0 | `3.17e-9` | `1.0000` | `1.0000` |
| `scale_25k` | **Implicit $K_0$ IRLB (`dim=32->30, work=39`)** | **162 mv** | **0** | **`2.62e-13`** | **`1.0000`** | **`1.0000`** |
| `scale_50k` | Current IRLB (`S` at $k$ + Brand) | 144 mv | 1 | `7.93e-1` | `0.0409` | `0.0409` |
| `scale_50k` | **Implicit $K_0$ IRLB (`dim=30` / `32->30`)** | **158 / 204 mv** | **0** | **`1.04e-8` / `1.74e-14`** | **`1.0000`** | **`1.0000`** |

All rows `[measured]` (`01b`, `03`). **Conclusion**: Option 2 (`ProjectedKernelOperator` with $Z=\varnothing$) beats Option 1 on **both** accuracy (`2.6e-13` vs `1.2e-3` on `scale_25k`) and cost (`158–162` matvecs vs `204` matvecs on `scale_25k`), and uses the exact same operator needed for corrections.

### 2.2 Why IRLB took 7x / 2.7x more matvecs — and how to tame it (`src/libactionet/src/decomposition/svd_irbla.cpp:35, 315-325`)
Two mechanisms explain the matvec jump (`[read in code]`, `[measured]`, `01b`, `02`):
1. **Primary cause — restart truncation across boundary doublets (`svd_irbla.cpp:324`)**: On `synthetic` $K_0$ (28 latent programs + 8 cell types entering Poisson noise), $(\sigma_{30}, \sigma_{31}) = (126.466, 126.432)$ has a near-zero relative gap of **`2.69e-4`** (vs `9.89e-3` at $\sigma_{29}/\sigma_{30}$ and `1.51e-2` on `scale_25k` $K_0$). Line 324 clamps retained Ritz vectors at `if (k > dim) k = dim;` (`30`). Discarding Ritz vector 31 at every restart mixes the $(\sigma_{30}, \sigma_{31})$ doublet across **110 restarts (`1614` matvecs; `1404` in C++)**. The same boundary-doublet thrashing hits `scale_25k` `Sample_ID` $K_{\text{corr}}$ (`452` matvecs at `dim=30`; `396` in brief).
2. **Secondary cause — `Smax` drop (`svd_irbla.cpp:35`)**: Convergence checks `|res[j]| < tol * Smax` where `Smax` $= \sigma_1$. Centering removes the huge positive mean mode, reducing $\sigma_1$ by `5.73x` on `synthetic` (`1427 -> 249`) and `2.56x` on `scale_25k` (`10811 -> 4231`), tightening the absolute residual floor proportionally. Loosening `tol` to `1e-4` only drops `synthetic` matvecs to `1026` while degrading `last_u_cos` to `0.995` (`[measured]`, `01b`).

**Fix**: Run `svdIRLB_core` with **`dim_internal = min(dim + 2, min(m, n) - 1)`** (so `work = min(dim + 9, min(m, n))` and restart width keeps `dim + 2` Ritz vectors; optionally stop as soon as the first `dim` Ritz pairs satisfy `tol`/`svtol`) and slice the returned SVD to `:dim`. This keeps `tol = 1e-5` intact, slashes `synthetic` $K_0$ matvecs from **`1614` $\to$ `344` (4.7x faster)**, slashes `scale_25k` `Sample_ID` $K_{\text{corr}}$ from **`452` $\to$ `232` (2.0x faster)**, and costs only +4 matvecs (`158` $\to$ `162`) on `scale_25k` $K_0$ (`[measured]`, `01b`, `02`).

### 2.3 Backed pass fusion (correcting P4.9 line 370 & P8.10 line 240)
P4.9 and P8.10 claim `reduce_kernel` backed passes drop from **14 to 6** by folding $B_0, A_0$ into Halko's first pass (`[read in code]`). **That has a data-dependency bug**: $a_1 = \mu / \|\mu\|_2$ depends on the full-matrix column mean $\mu = \frac{1}{m} S^\top 1_m$, which is unknown until all rows of $S$ have been streamed once; thus $b_1 = -S a_1$ and $K_0 R$ cannot be evaluated in Pass 1 (`[read in code]`).

**Exact 7-pass fused backed `reduce_kernel` (at `iters = 5`)**:
- **Pass 1 (scalar row/col sums, 0 GEMMs)**: Stream $S$ once to accumulate $\mu = \frac{1}{m} S^\top 1_m$ and $c = \frac{1}{g} S 1_g \implies A_0 = [a_1, 1_g]$.
- **Pass 2 (fused $B_0, C_0$ + first `normal_matmat`)**: Stream row chunks $S_b$ once, computing $s_b = S_b a_1$ and $Y_{b,S} = S_b R$ ($l$ cols), and accumulating $z_s = \sum_b S_b^\top s_b$, $z_c = \sum_b S_b^\top c_b$, and $Z_{0,S} = \sum_b S_b^\top Y_{b,S}$. End of Pass 2 yields $B_0$, **$C_0 = S^\top B_0 \in \mathbb{R}^{g \times 2}$**, $Y_0 = K_0 R$, and $Z_0 = K_0^\top Y_0$.
- **Passes 3–7 (`iters = 5` calls to `normal_matmat(P, Y, Z)`)**: Each call streams $S$ once for $Y_S = S P, Z_S = S^\top Y_S$ and applies the exact rank-2 correction $W = A_0^\top P$, $Y = Y_S + B_0 W$, $Z = Z_S + C_0 W + A_0(B_0^\top Y)$.

**Half-step conditioning inside `svdHalko` (`fused_halfstep`)**: P8.10's naive `P = orth(Z)` (`orth(K' K P)`) loses 1 polynomial degree (`2*iters+1` vs `2*iters+2`) and squares singular values, worsening `scale_25k` `max_rel_err` from `0.0506` to `0.0640` (`[measured]`, `01b`). Instead, since `normal_matmat(P, Y, Z)` already returns **both** $Y = K P$ and $Z = K^\top Y$ (`include/anchoring/matrix_operator.hpp:97`), factor $Y = Q_Y R_Y$ via `CholeskyQR2` and solve the tiny $l \times l$ triangular system **$K^\top Q_Y = Z R_Y^{-1}$**. This achieves **exact degree `2*iters + 2 = 12` and half-step conditioning in `iters + 1 = 6` operator passes**, matching 12-pass unfused Halko to 4+ significant digits across every seed and dataset (`0.0506` vs `0.0506`, `0.0344` vs `0.0344` on `scale_25k`; `[measured]`, `01b`, `03`).

---

## 3. Batch, Grouped, Basal, Chained, and 100+ Donor Corrections

### 3.1 Headroom vs `ProjectedKernelOperator` (`[measured]`, `02`)

| Scenario ($k=30$) | Rank $r$ | Current `max_err` (`>5%`) | Headroom $h=10$ (`>5%`) | Headroom $h=20$ (`>5%`) | Headroom $h=50$ (`>5%`) | **Implicit IRLB `k=32->30`** (`mv`) |
|---|---:|---:|---:|---:|---:|---:|
| `syn` vanilla `batch` | 2 | `6.97e-1` (3) | `3.86e-4` (0) | `2.31e-4` (0) | `1.36e-4` (0) | **`7.49e-15`** (442 mv) |
| `syn` chained batch+basal | 3 | `6.40e-1` (3) | `3.47e-4` (0) | `2.16e-4` (0) | `1.29e-4` (0) | **`2.93e-14`** (330 mv) |
| `syn` **120 donors** | 89 | `1.41e-1` (29) | `1.44e-1` (27) | `1.07e-1` (22) | `5.32e-2` (2) | **`6.41e-11`** (302 mv) |
| `s25` vanilla `Sample_ID` | 25 | `3.00e-1` (10) | `4.86e-2` (0, 16 `>1%`) | `3.29e-2` (0, 15 `>1%`) | `2.07e-2` (0, 11 `>1%`) | **`5.65e-13`** (232 mv) |
| `s25` grouped `Sample_ID x CellClass` | 22 | `2.77e-1` (7) | `2.94e-2` (0) | `2.54e-2` (0) | `1.73e-2` (0) | **`4.55e-15`** (204 mv) |
| `s25` chained `Sample_ID`+basal | 26 | `2.99e-1` (9) | `4.77e-2` (0) | `3.28e-2` (0) | `2.06e-2` (0) | **`1.20e-13`** (232 mv) |
| `s25` **130 donors** | 129 | `2.03e-1` (19) | **`2.78e-1` (17)** | **`2.70e-1` (11)** | **`3.80e-2` (0, `sin_u=0.83`)** | **`5.16e-15`** (246 mv) |

**Why stored headroom is rejected**:
1. **Fails at 26–130 donors**: Even on 26 samples (`Sample_ID`, $r=25$), $h=10$ has `4.86%` max error and `min_u_cos = 0.014` (`subspace_sin_u = 0.726`). At 130 donors ($r=129$, matching real 100+ donor cohorts in `DECISIONS.md`), $h=10$ and $h=20$ still have **17 and 11 singular values wrong by >5%** (with parasitic batch vectors `subspace_sin_v = 1.000`), and even storing $k+50=80$ components leaves `3.8%` error (`subspace_sin_u = 0.828`) (`[measured]`, `02`).
2. **1-pass subspace-only projection $K_{k+h}(I_g - Z Z^\top)$ also fails**: Collapses to `73.6%–79.7%` error for $h \le 20$ at 130 donors, and equals 2-pass Brand for $h \ge 30$ (`[measured]`, `02`).

### 3.2 Unified Exact Solution: `ProjectedKernelOperator`
After any sequence of vanilla, grouped/design, or basal corrections, the stacked gene basis $Z_{\text{corr}} = [Z_1, Z_2, \dots] \in \mathbb{R}^{g \times r_{\text{tot}}}$ has orthonormal columns orthogonal to $A_0 = [a_1, 1_g]$. Because $A_0^\top Z_{\text{corr}} = 0$, the exact corrected operator is:
$$K_{\text{corr}} = (S + B_0 A_0^\top)(I_g - Z_{\text{corr}} Z_{\text{corr}}^\top) = S(I_g - Z_{\text{corr}} Z_{\text{corr}}^\top) + B_0 A_0^\top.$$
- **`matmat(X)` ($g \times b$)**: $\tilde{X} = X - Z_{\text{corr}}(Z_{\text{corr}}^\top X)$ in gene space ($O(g r_{\text{tot}} b)$), then $S \tilde{X} + B_0(A_0^\top \tilde{X})$.
- **`rmatmat(Y)` ($m \times b$)**: $W_0 = S^\top Y + A_0(B_0^\top Y)$, then $W = W_0 - Z_{\text{corr}}(Z_{\text{corr}}^\top W_0)$.
- **`normal_matmat(P, Y, Z)` ($g \times l$, 1 pass over $S$)**: $\tilde{P} = P - Z_{\text{corr}}(Z_{\text{corr}}^\top P)$; stream $S$ once for $Y_S = S \tilde{P}, Z_S = S^\top Y_S$; apply rank-2 $(A_0, B_0, C_0)$ update; project $Z \leftarrow Z_0 - Z_{\text{corr}}(Z_{\text{corr}}^\top Z_0)$.
- **Post-SVD cleanup**: Re-project $V_{\text{out}} \leftarrow \operatorname{orth}(V_{\text{out}} - Z_{\text{corr}}(Z_{\text{corr}}^\top V_{\text{out}}))$ once so $\|Z_{\text{corr}}^\top V_{\text{out}}\|_2 < 10^{-15}$ (removing random-start residual `4.75e-8` in IRLB; `[measured]`, `03`).

**Scaling with 100–1,000 donors**:
- $Z_{\text{corr}}$ lives in **gene space** ($15\text{k} \times 130 = \mathbf{15.7\text{ MB}}$; at $r=500$, **60 MB**), and at $g=15\text{k}, r=130, l=40$, $Z_{\text{corr}}(Z_{\text{corr}}^\top P)$ costs just $1.6 \times 10^8$ flops (~1.5 ms/pass).
- Eliminating $B_{\text{corr}} = -S Z_{\text{corr}}$ saves **$r$ sparse/backed matvecs** (129 matvecs at 130 donors) and **1,205 MB** of dense `obsm` RAM/disk per reduction at 1.15M cells $\times$ 130 donors (`25.8 MB` at 25k) (`[measured]`, `02`).
- Backed pass count is **independent of donor count $r$**: 1 pass for $Z_{\text{raw}} = S^\top D$ (**0 passes** for `correct_basal_expression`, where $Z_{\text{raw}}$ is already in gene space!) + 6 passes of `fused_halfstep` Halko using cached $C_0 = S^\top B_0$ (+1 narrow 2-column pass only if $C_0$ was not cached) = **6–7 passes total** (`[read in code]`, `[measured]`).

---

## 4. Halko Accuracy on the Default Backed Path & D6 (`oversample`)

With Brand removed, 5-seed sweeps (`seeds 0..4`, `03_halko_consumers_and_50k.py`) isolate pure Halko solver error (`[measured]`):

| Matrix ($k=30$, `fused_halfstep`, 6 passes at `it=5`) | `os` | `iters` | Passes | Mean `max_rel_err` (worst) | Head-25 `max_err` | Mean `# >5%` | Fro energy deficit |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s25` $K_0$ | 2 (D6) | 5 | 6 | `7.81%` (`9.13%`) | `1.01%` | 2.8 | `9.30e-4` (99.91% cap.) |
| `s25` $K_0$ | **10** | **5** | **6** | **`3.55%` (`4.70%`)** | **`0.37%`** | **0.0** | **`3.22e-4` (99.97% cap.)** |
| `s25` $K_0$ | 10 | 7 | 8 | `1.04%` (`1.53%`) | `0.04%` | 0.0 | `7.79e-5` (99.99% cap.) |
| `s25` $K_{\text{corr}}$ (`Sample_ID`) | 2 (D6) | 5 | 6 | `8.33%` (`10.2%`) | `4.81%` | 5.2 | `5.65e-3` (99.43% cap.) |
| `s25` $K_{\text{corr}}$ (`Sample_ID`) | **10** | **5** | **6** | **`5.81%` (`6.16%`)** | **`2.30%`** | **2.2** | **`3.21e-3` (99.68% cap.)** |
| `s25` $K_{\text{corr}}$ (`Sample_ID`) | 15 | 5 | 6 | `4.62%` (`4.83%`) | `1.99%` | 0.0 | `2.44e-3` (99.76% cap.) |
| `s25` $K_{\text{corr}}$ (`Sample_ID`) | 10 | 7 | 8 | `2.54%` (`3.07%`) | `0.55%` | 0.0 | `1.07e-3` (99.89% cap.) |
| `scale_50k` $K_0$ (seed 0) | 2 / **10** | 5 | 6 | `3.76%` / **`2.37%`** | `0.90%` / **`0.14%`** | 0 / **0** | — |

**Diagnosis & D6 Recommendation**:
- Removing Brand eliminates the catastrophic `71.7%–79.5%` garbage mode (`last_v_cos = 1e-6`), and even `oversample = 2` captures `99.4%–99.9%` of optimal rank-30 Frobenius variance (`[measured]`, `03`).
- However, D6's `oversample = 2` (`svd_halko.cpp:27, 73`, chosen from uncentered benchmarks where $\sigma_1$ dominated) leaves 2.8–5.2 tail singular values with `>5%` downward bias on centered/batch-deflated spectra where $\sigma_{25}/\sigma_{35} \approx 1.08$.
- **Update D6**: Change Halko's default `oversample` from `2` to **`10`** (`l = dim + 10`, keeping `iters = 5`) and expose `oversample` on `svdHalko` / `run_svd`. With 6-pass `fused_halfstep`, `l = 40` does **240 block-col reads+writes vs 384 unfused today** (still **37.5% less total I/O** and **50% fewer passes** than today's `os = 2`!) while cutting `s25` $K_0$ `>5%` errors to **0 across all 5 seeds** (`mean_rel_err = 0.33%`) (`[measured]`, `03`).

---

## 5. Architecture, API, and Storage Design

### 5.1 C++ Operator & Solver Changes (`src/libactionet/`)
1. **`ProjectedKernelOperator` (`include/decomposition/projected_kernel_operator.hpp`, subclassing `MatrixOperator` in `include/anchoring/matrix_operator.hpp:30-115`)**:
   Wraps any `const MatrixOperator& S_op` (`SparseMatrixOperator` from P4.6, `DenseMatrixOperator`, `BackedH5ADOperator`, or future `GpuMatrixOperator`), holding `B0` ($m \times 2$), `A0` ($g \times 2$), optional `Z_corr` ($g \times r_{\text{tot}}$), and optional `C0` ($g \times 2 = S^\top B_0$). Implements `matvec`, `rmatvec`, `matmat`, `rmatmat`, and `normal_matmat` (`has_normal_matmat() -> bool` delegated to `S_op`).
2. **`svdIRLB_core` (`src/decomposition/svd_irbla.cpp:136-378`)**:
   Run internal Lanczos with `dim_internal = std::min(dim + 2, min_mn - 1)` and `work = std::min(dim_internal + 7, min_mn)`, checking convergence on the leading `dim` Ritz values (`len_res` counted over `0..dim-1`) while retaining up to `dim_internal` Ritz vectors across restarts (`if (k > dim_internal) k = dim_internal;`), then slice `U, d, V` to `:dim`.
3. **`svdHalko` (`src/decomposition/svd_halko.cpp`, unified in P4.5)**:
   Default `oversample = 10`. When `op.has_normal_matmat()` is true (all row-chunked CSR backed operators), execute the 6-pass `fused_halfstep` loop (`CholeskyQR2` returning `(Q_Y, R_Y)`, solving `Kt_QY = Z * inv(R_Y)`).
4. **`reduce_kernel.cpp` & `orthogonalization.cpp`**:
   - `reduceKernel(const MatrixOperator& S_op, ...)`: compute `(A0, B0, C0)` (fusing Pass 2 with initial Halko sketch when `alg == HALKO && S_op.has_normal_matmat()`), construct `ProjectedKernelOperator(S_op, B0, A0)`, call unified `runSVD`, apply `orient_svd` + `applyKernelPostSVD` (`S_r` rounding, `out.C0 = C0`).
   - `orthogonalizeBatchEffect` / `orthogonalizeBasal` (`orthogonalization.cpp`): compute `Z_new = correction_basis_(Z_raw, old_A)` (`Z_raw = S_op.rmatmat(D)` for batch, `basal` directly for basal), form `Z_corr = join_rows(old_A.cols(2, end), Z_new)`, construct `ProjectedKernelOperator(S_op, old_B.cols(0, 1), old_A.cols(0, 1), Z_corr, C0_ptr)`, call `runSVD`, re-orthogonalize `V` against `Z_corr`, and apply `orient_svd` + `applyKernelPostSVD` (fixing the current bug where `reduce_kernel` rounds `S_r` while `orthogonalization.cpp:62` did not; `[read in code]`).

### 5.2 Python / R Signatures & `AnnData` Storage Contract
- **`correct_batch_effect` & `correct_basal_expression` (`src/actionet/tools/batch_correction.py:466, 705`)**:
  Add `svd_algorithm: str | None = None`, `max_it: int = 0`, `seed: int | None = None`, `verbose: bool = False`. When `svd_algorithm` or `seed` is `None`, inherit from `adata.uns[f"{reduction_key}_params"]` (defaulting to `"irlb"` in-memory / `"halko"` backed and `seed = 0` if absent). Persist `svd_algorithm`, `seed`, `svd_n_matvec`, `svd_n_restarts`, `svd_converged`, and `C0` ($g \times 2$) in `{corrected_key}_params`.
- **Storage layout**:
  - `obsm[key]` ($m \times k$ `S_r`), `varm[f"{key}_U"]` ($g \times k$ gene loadings, orthogonal to $Z_{\text{corr}}$).
  - `obsm[f"{key}_B"]`: **$m \times 2$ ($B_0$ only)** — never grows with donor count $r$.
  - `varm[f"{key}_A"]`: **$g \times (2 + r_{\text{tot}})$ ($[A_0, Z_{\text{corr}}]$)** — exact prior basis for chained corrections.
  - `uns[f"{key}_params"]["C0"]`: $g \times 2$ ($S^\top B_0$, ~240 KB at $g=15\text{k}$).
  - **Backward compatibility**: `_load_reduction_state` (`batch_correction.py:24-45`) accepts `B.shape[1] == 2` with `A.shape[1] >= 2` **and** legacy files with `B.shape[1] == A.shape[1] > 2` (slicing `B[:, :2]`).

---

## 6. Impact on Other Consumers

1. **`smooth_kernel` (`src/actionet/decomposition/kernel.py:330-414`) & `impute_features(method="pca")` (`src/actionet/network/imputation.py:192-206`)**:
   Because $K_{\text{corr}} - B_0 A_0^\top = S(I_g - Z_{\text{corr}} Z_{\text{corr}}^\top)$, reversing **only** $(A_0, B_0)$ (`A[:, :2], B[:, :2]`) reconstructs uncentered batch-free expression with **`0.0` relative batch leakage**, whereas current `smooth_kernel` reverses all of $(A, B)$ and re-injects **`39.4%` batch norm** (`[measured]`, `03`). Keeping `_B` at $m \times 2$ aligns automatically with P7.4. Note `smooth_kernel`'s own `_core.perturbed_svd` call **adds** the dominant mean mode back (rank-expanding, not deflating), so Brand inside `smooth_kernel` does not suffer deflation garbage (`[read in code]`, `[measured]`).
2. **`build_batch_design(..., decorrelate_from_reduction=True)` (`batch_correction.py:347-356`)**:
   Keeping `_B` at $m \times 2$ ($B_0$) makes chained corrections match its documented contract (decorrelating from cell-side centering terms `[1_m, B_0]`). Today's stacked `_B` also projects $D_2$ off $-S Z_1$ in cell space before $S^\top D_2$, rotating the step-2 basis by `sin_theta = 0.978` on `scale_25k` (`[measured]`, `02`).
3. **`precomputed_svd` & `reduce_kernel_from_svd` (`kernel.py:201-243, 290-328`, `reduce_kernel.cpp:170-202`)**:
   - C++ `reduceKernelFromSVD` has zero callers in Python or `actionet-r` (`[read in code]`).
   - `reduce_kernel(n_components=k, precomputed_svd=...)` currently fails to slice output to `n_components` (`rank_in=32` outputs 32 columns! `[measured]`, `03`) and retains Brand's `~1.2e-3` error floor even when `len(d) >= k + 2` (`71.9%` error when `len(d) == k`). **Fix**: slice output to `n_components`, emit `UserWarning` when `len(d) < n_components + 2`, and document `precomputed_svd` / `reduce_kernel_from_svd` as approximate (`~1e-3` when oversampled by $\ge 2$).
4. **Rounding in `applyKernelPostSVD` (`reduce_kernel.cpp:150-156`)**:
   Quantization `0.01 / sqrt(m)` introduces `||U'U - I||_2 = 2.5e-4` on `scale_25k` (`1.3e-3` on `synthetic`, `Sr` rel Fro err `2.88e-3`; `[measured]`, `01b`). Because `ProjectedKernelOperator` corrections recompute the SVD from $(S, A_0, B_0, Z_{\text{corr}})$ without reading `old_S_r`, **rounding error no longer compounds across chained corrections** (`[read in code]`).
5. **`actionet-r` (`../actionet-r/`)**:
   `src/wr_action.cpp` (`C_reduceKernel*`), `src/wr_decomposition.cpp` (`C_orthogonalizeBatchEffect*`, `C_orthogonalizeBasal*`), `R/r_reduction.R` (`smoothKernel`), `R/batch_correct.R`, and `R/utils_anndata_adapter.R` share the same `libactionet` entry points and `A.n_cols == B.n_cols` check (`[read in code]`).

---

## 7. Cost Summary

| Operation (`k=30`) | In-Memory IRLB Matvecs (Today $\to$ Proposed) | Backed HDF5 Passes (`iters=5`, Today $\to$ Proposed) | Extra Memory ($1.15\text{M} \times 15\text{k}$, $r=130$) |
|---|---|---|---|
| `reduce_kernel` (`s25` / `s50`) | `144` $\to$ **`162` / `204`** (`158` without guard) | `14` ($l=32$) $\to$ **`7`** (1 scalar + 6 fused, $l=40$) | $B_0$: 18.4 MB, $A_0, C_0$: 0.5 MB |
| `reduce_kernel` (`synthetic`) | `200` $\to$ **`344`** (`1404` without guard!) | `14` $\to$ **`7`** | < 0.1 MB |
| `correct_batch_effect` ($r=25$) | `25` (`S*Z`) + Brand $\to$ **`25` + `232` mv** (~6–7s on `s25`) | `3` (CSR+CSC) $\to$ **`7`** (`S'D` + 6 fused; **`8`** w/o `C0`) | Saves **230 MB** (`B_corr` dropped) |
| `correct_batch_effect` ($r=129$) | `129` (`S*Z`) + Brand $\to$ **`129` + `246` mv** | `3` $\to$ **`7`** (independent of $r$!) | Saves **1,187 MB** (`15.7 MB` $Z$ vs `1,205 MB` $B$) |
| `correct_basal_expression` | `r` (`S*Z`) + Brand $\to$ **`204–232` mv** (0 `S*Z`!) | `2` $\to$ **`6`** (0 `S'D` passes!) | Saves $8 m r$ bytes |

All matvec counts `[measured]` (`01b`, `02`, `03`); pass counts `[read in code]` + `[measured]`; 1.15M-cell memory exact arithmetic (`[measured]` formula in `02`).

---

## 8. Accuracy Targets & Test Thresholds

- **IRLB (`reduce_kernel` & all corrections)**: Against `scipy.sparse.linalg.svds(..., tol=1e-12)` on the exact operator $K_{\text{corr}}$:
  - Singular values: `np.allclose(sigma, sigma_ref, rtol=1e-6)` (measured `7.4e-13` on `synthetic`, `2.6e-13` on `s25` $K_0$, `4.6e-15`–`5.7e-13` across all `s25` corrections including 130 donors; `[measured]`).
  - Subspace & batch orthogonality: principal-angle $\sin\theta_{\max}(V_k, V_{\text{ref},k}) < 10^{-4}$ when $\mathrm{gap}_k > 10^{-3}$, and **$\|Z_{\text{corr}}^\top V_k\|_2 < 10^{-12}$** (catches parasitic batch re-injection directly!).
- **Halko (`oversample=10, iters=5`, `fused_halfstep`)**:
  - Frobenius captured energy: $1 - \|K V_k\|_F^2 / \sum_{i=1}^k \sigma_i^2 < 5 \times 10^{-3}$ (`3.2e-4` on `s25` $K_0$, `3.2e-3` on `s25` $K_{\text{corr}}$; `[measured]`).
  - Singular values: leading $\lfloor 0.8 k \rfloor$ singular values within `3%` (`0.37%` on `s25` $K_0$, `2.3%` on `s25` $K_{\text{corr}}$), max across all $k$ within `7%`, and $\|Z_{\text{corr}}^\top V_k\|_2 < 10^{-12}$.

---

## 9. Ordering & Interactions Across P4, P7, P8, and GPU Plan

1. **Absorbs P8.10 into P4/P7 with one operator**: `ProjectedKernelOperator` implements `normal_matmat` once, delivering both the numerical fix (P4.9) and backed pass fusion (P8.10) simultaneously without writing throwaway `PerturbedOperator` vs `ProjectedOperator` classes.
2. **Requires P4.5 (unified Halko) & benefits from P4.6 (zero-copy `SparseMatrixOperator`)**: Land P4.5 (with `fused_halfstep` and `oversample=10`) + P4.6 first so `reduce_kernel` and `orthogonalization` both dispatch through `MatrixOperator` with zero sparse copies and OpenMP-parallel CSR/CSC matvecs (note current `sp_mat` IRLB in C++ is single-threaded Armadillo; P4.6's parallel `SparseMatrixOperator` offsets the extra matvecs in corrections!).
3. **Aligns directly with P7.4 (`smooth_kernel` / `pca` imputation)**: Keeping `_B` as $m \times 2$ ($B_0$) makes `smooth_kernel` and `pca` imputation batch-safe automatically; still slice `:2` defensively for legacy `.h5ad` files.
4. **GPU Backend (`src/libactionet/plans/GPU_BACKEND_PLAN.md`)**: `ProjectedKernelOperator` wraps `GpuMatrixOperator` unchanged or pushes tiny $(A_0, B_0, Z_{\text{corr}})$ device GEMMs (`cublasDgemm`) around `cusparseSpMM`, avoiding any custom Brand GPU kernel (`[read in code]`).
5. **Re-baselining (`tests/core_cleanup/harness.py`)**: Because component $k$ (and trailing 3–19 components of corrected reductions) were numerical garbage, downstream `ACTION` archetypes, graph edges, and UMAP coordinates will shift slightly (`ARI > 0.90` expected, bit-identical parity impossible). Re-record baselines right after landing D14.

---

## 10. Risks & Unknowns

1. **Correction wall-time increase for small-$r$ in-memory workflows**: On `scale_25k`, current Brand correction takes `0.66s–1.47s` (`[measured]`, `02`), whereas 204–246 sparse IRLB matvecs take ~5–7s (~2.5s once P4.6 parallelizes sparse matvecs `[assumed]`). For interactive sweeps over batch parameters, 5s is modest compared to downstream `run_actionet` (~30–60s), and eliminates `100%` batch contamination in trailing components.
2. **Extreme flat spectra on Halko corrections**: When strong donor effects flatten $\sigma_{20}\dots\sigma_{40}$, `oversample=10, iters=5` still has `~5.8%` max $\sigma$ bias on `s25` `Sample_ID` (`99.68%` Frobenius energy captured). Exposing `oversample` and `max_it` lets users request tighter accuracy when needed.
3. **Unverified at >50k cells**: Pass-count and memory formulas were verified analytically and up to `50,000 x 31,728` (`nnz = 130M`, `[measured]`, `03`), not timed end-to-end on the 1.15M-cell atlas due to brief compute limits.

---

## Slice-by-Slice Implementation Plan

1. **Slice C (`libactionet` SVD drivers — extends P4.5 + P4.2 followup)**:
   - Add 2 internal Ritz guard vectors (`dim_internal = min(dim + 2, min_mn - 1)`) in `svdIRLB_core` (`svd_irbla.cpp`).
   - Unify `svdHalko` (`svd_halko.cpp`) on `MatrixOperator` with `oversample = 10` default and the 6-pass `fused_halfstep` `normal_matmat` path (`CholeskyQR2` returning `R_Y`, solving `Z * inv(R_Y)`).
2. **Slice D (`SparseMatrixOperator` + `ProjectedKernelOperator` + `reduce_kernel` — P4.6–P4.9a)**:
   - Land zero-copy `SparseMatrixOperator` / `DenseMatrixOperator` (P4.6).
   - Add `ProjectedKernelOperator` (`include/decomposition/projected_kernel_operator.hpp`) with exact `matvec`, `rmatvec`, `matmat`, `rmatmat`, `normal_matmat`, and 7-pass fused setup for `reduce_kernel`.
   - Switch `reduce_kernel.cpp` to `ProjectedKernelOperator` (`Z = empty`), persist `C0` and SVD diagnostics (P4.8), fix `precomputed_svd` truncation/warning.
3. **Slice E (Batch & Basal Orthogonalization + P7.4 — P4.9b + P7.4)**:
   - Switch `orthogonalization.cpp` (`orthogonalizeBatchEffect`, `orthogonalizeBasal`) to `ProjectedKernelOperator` (`B` stays $m \times 2$ $B_0$, `A` = $[A_0, Z_{\text{corr}}]$, post-project `V`, unify `applyKernelPostSVD` rounding).
   - Add `svd_algorithm`, `max_it`, `seed`, `verbose` inheritance to `correct_batch_effect` and `correct_basal_expression`; update `_load_reduction_state` and `smooth_kernel` (`:2` slice for legacy files).
   - Mirror `A`/`B` contract and C++ signatures in `actionet-r` (`wr_action.cpp`, `wr_decomposition.cpp`, `utils_anndata_adapter.R`).

---

## Open Decisions for the Maintainer

1. **D14a — Drop `B_corr` from `obsm["{key}_B"]` (Recommended: Yes)**: Keep `obsm["{key}_B"]` at $m \times 2$ ($B_0$ only) while `varm["{key}_A"]` stores $[A_0, Z_{\text{corr}}]$ ($g \times (2+r_{\text{tot}})$). Saves $r$ matvecs + 1.21 GB at 1.15M cells $\times$ 130 donors and fixes `decorrelate_from_reduction=True` chaining and `smooth_kernel` automatically, at the cost of relaxing `A.n_cols == B.n_cols` in Python/C++/R.
2. **D14b / D6 — Revise Halko default `oversample` from `2` to `10` (Recommended: `10`, expose parameter)**: Eliminates `>5%` singular value errors on `s25`/`s50` $K_0$ while still cutting total backed passes from 14 to 7.
3. **D14c — IRLB 2 guard Ritz vectors (`dim_internal = dim + 2`)**: Adopt internally inside `svdIRLB_core` for all callers (recommended; fixes near-doublet restart stalls everywhere) vs only inside `ProjectedKernelOperator` callers.
4. **D14d — `S_r` quantization parity**: Keep `applyKernelPostSVD` `0.01/sqrt(m)` rounding and apply it consistently to both `reduce_kernel` and `correct_*` (today `correct_*` omits it), or deprecate `S_r` rounding altogether.
5. **D14e — `precomputed_svd` contract**: Keep as a documented `~1e-3` approximate fast-path (truncating output to `n_components` and warning if `len(d) < n_components + 2`) vs deprecating `reduce_kernel_from_svd`.

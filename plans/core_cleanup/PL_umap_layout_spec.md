# PL — Clean-Room Specification: UMAP, t-UMAP and LargeVis Layout Engine (`layoutUmap`)

**Status:** Draft for spec review (PL.1). Not implemented. PL.3 starts only after §18 is signed.
**Date:** 2026-12-31.
**Parent plan:** [PL_umap_layout.md](PL_umap_layout.md) ("Design", "Provenance protocol", PL.3, PL.4).
**Model:** [PI_lanczos_spec.md](PI_lanczos_spec.md).
**Targets:**
- libactionet: new `include/visualization/umap_layout.hpp`; new `src/visualization/{umap_layout.cpp, _umap_gradients.hpp, _umap_optimizers.hpp, _umap_rng.hpp, umap_curve_fit.hpp, umap_curve_fit.cpp}`; new `tests/test_umap_layout.cpp`.
- actionet-python: new `src/actionet/bindings/wp_layout_umap.cpp`; `src/actionet/visualization/_layout_actionet.py`; `src/actionet/pipeline.py` (D9 only); new `tests/test_layout_network.py`.

**Conventions.** "Must" is a requirement. **Choice:** marks a decision the sources leave open, made here with a short reason. **Design over [UL]:** marks a place where this spec follows the binding "Design" section of the parent plan instead of umap-learn. Citation keys are defined in §1.2. Indices are 0-based. "float" is IEEE-754 binary32, "double" is binary64.

---

## 1. Provenance and firewall

### 1.1 Firewall declaration

- **Not opened, read, grepped or viewed through git history** by the spec author: `src/libactionet/include/extern/uwot/`, `src/libactionet/include/extern/pcg/`, `src/libactionet/src/visualization/{_UmapFactory.hpp, _uwot_rng.hpp, _uwot_parallel.hpp, uwot_actionet.cpp, find_ab.cpp, layout_network.cpp}`, `src/libactionet/include/visualization/{uwot_actionet.hpp, UwotArgs.hpp, OptimizerArgs.hpp, find_ab.hpp, layout_network.hpp}`, `src/libactionet/_EXCLUDE/`, `src/actionet/bindings/wp_visualization.cpp`. No `git log -p`, `git show`, `git cat-file` or `git blame` was run.
- **No uwot or umappp material in any form** (repository, CRAN, documentation, blog posts) was fetched or read. No other GPL source was read.
- **Disclosure (for the spec reviewer).** Three search commands scanned directories that contain scope files, with a filter applied before display:
  1. `grep -rn "stderr_printf" include/ --include=*.hpp | grep -v "extern/uwot|extern/pcg|uwot_actionet|UwotArgs|OptimizerArgs|find_ab|layout_network"` (in `src/libactionet`);
  2. `grep -rn "\.verbose\b|pol\.seed|policy\.seed|\.seed\b" src include --include=*.cpp --include=*.hpp | grep -v "extern/|uwot|UwotArgs|OptimizerArgs|find_ab|layout_network|_UmapFactory|_EXCLUDE"` (in `src/libactionet`);
  3. `grep -rn "make_policy" src/actionet/bindings/*.cpp | head -5`, whose file list includes `wp_visualization.cpp`.

  The filters removed every line from a scope file before display. Command 3 displayed only lines of `wp_action.cpp` and `wp_network.cpp`. No line of a scope file was ever displayed to the spec author.
- Every formula and constant below is cited to a source in §1.2, or is marked **Choice:**.

### 1.2 Citation keys

- **[UMAP]** L. McInnes, J. Healy, J. Melville (2018), *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction*, arXiv:1802.03426. §2.3 (Definition 10, fuzzy set cross entropy), §3.2 (graph layout, forces, ε = 0.001), §4.1 (Definition 11, Φ and Ψ, nonlinear least-squares fit of a, b; Eq. (1); Algorithm 5, SGD with edge and negative sampling and linearly decaying learning rate).
- **[UL]** umap-learn, BSD-3-Clause, https://github.com/lmcinnes/umap, tag `release-0.5.7`:
  - [UL-lay] `umap/layouts.py`: `clip`, `rdist`, `_optimize_layout_euclidean_single_epoch`, `optimize_layout_euclidean`.
  - [UL-umap] `umap/umap_.py`: `find_ab_params`, `make_epochs_per_sample`, `simplicial_set_embedding`, `noisy_scale_coords`, `compute_membership_strengths`, `fuzzy_simplicial_set`, `UMAP._validate_parameters`, `UMAP.fit`.
- **[LV]** J. Tang, J. Liu, M. Zhang, Q. Mei (2016), *Visualizing Large-scale and High-dimensional Data*, WWW '16, arXiv:1602.00370. §3.2 (Eq. (3) edge probability, Eq. (5) likelihood with γ, Eq. (6) negative sampling), §4.3 (ρ_t = ρ(1 − t/T), M = 5, γ = 7).
- **[LV-code]** LargeVis reference implementation, Apache-2.0, https://github.com/lferry007/LargeVis, `Linux/LargeVis.cpp`, `visualize_thread`.
- **[ADAM]** D. P. Kingma, J. Ba (2015), *Adam: A Method for Stochastic Optimization*, ICLR 2015, arXiv:1412.6980, §2, Algorithm 1.
- **[SM64]** G. L. Steele, D. Lea, C. H. Flood (2014), *Fast splittable pseudorandom number generators*, OOPSLA 2014; S. Vigna, `splitmix64.c` (public domain), https://prng.di.unimi.it/splitmix64.c.
- **[LEM]** D. Lemire (2019), *Fast Random Integer Generation in an Interval*, ACM TOMACS 29(1), arXiv:1805.10941.
- **[LM]** K. Levenberg (1944), *A method for the solution of certain non-linear problems in least squares*, Q. Appl. Math. 2:164-168; D. W. Marquardt (1963), *An algorithm for least-squares estimation of nonlinear parameters*, J. SIAM 11(2):431-441.

### 1.3 Sources consulted (exactly what was read)

The web tool returns a model-written summary of a page, with short excerpts. It does not return files verbatim. The spec author therefore saw summaries and short excerpts of the umap-learn and LargeVis files, not the full text.

**Web:**
1. https://raw.githubusercontent.com/lmcinnes/umap/master/umap/layouts.py (first 100,000 characters, summary). Superseded by item 2 because `master` has restructured the optimizer.
2. https://raw.githubusercontent.com/lmcinnes/umap/release-0.5.7/umap/layouts.py (summary of the functions in [UL-lay]).
3. https://raw.githubusercontent.com/lmcinnes/umap/release-0.5.7/umap/umap_.py: three reads (from character 0, 60,000 and 100,000), summaries of the functions in [UL-umap].
4. https://raw.githubusercontent.com/lferry007/LargeVis/master/Linux/LargeVis.cpp (summary of `visualize_thread`, `init_alias_table`, `init_neg_table`, `sample_an_edge`, `run`).
5. https://ar5iv.labs.arxiv.org/html/1602.00370 (LargeVis paper, section and equation numbers).
6. https://arxiv.org/pdf/1802.03426 (fetched, not readable as text) and https://ar5iv.labs.arxiv.org/html/1802.03426 (UMAP paper, section numbers).
7. https://prng.di.unimi.it/splitmix64.c (constants and license).
8. https://arxiv.org/abs/1805.10941 (Lemire, title and venue).
9. https://ar5iv.labs.arxiv.org/html/1412.6980v9 and neighbours (Adam): no content was returned. **Adam's Algorithm 1 is cited from the published paper without being re-read in this session**; the reviewer should check §9 against it.
10. [LM]: not consulted online. The damped normal equations in §11 are Marquardt's textbook form. They were validated numerically (§11.4).

**ACTIONet files (all outside the licensing scope):**
- `AGENTS.md`; `context/AGENT_PLAYBOOK.md`; `context/PROJECT_CONTEXT.md`; `context/DECISIONS.md`: "Graph weights are float32", "Network determinism", "Thread count follows the OpenMP runtime", "Portable build defaults" (by grep), "Parallel execution and the Python/C++ boundary" (all four subsections), and "Parameter records in `uns`".
- `plans/core_cleanup/PL_umap_layout.md`, `plans/core_cleanup/PI_lanczos_spec.md`.
- `src/actionet/visualization/layout.py` (all), `src/actionet/pipeline.py` (lines 280-380 and a grep for layout, seed and scale), `src/actionet/tools/scale.py` (all).
- `src/libactionet/include/core/{execution_policy.hpp, parallel.hpp, views.hpp, checks.hpp}` (all); `include/core/views_arma.hpp` (lines 135-170 and a grep); `include/kernels/sparse_kernels.hpp` (lines 30-60); `src/kernels/sparse_kernels.cpp` (lines 605-661); `src/network/network_measures.cpp` (all); `include/libactionet_config.hpp` (lines 50-75).
- `src/actionet/bindings/wp_utils.h` (lines 80-200), `src/actionet/bindings/wp_network.cpp` (lines 60-80).
- Greps: `CMakeLists.txt` files for compiler flags; `tests/test_parallel_safety.py` and `tests/test_const_inputs.py` for the helper names `_interrupt_latency` and `_call_and_check`.
- `../PerturbseqPipeline/src/pertpipeline/stages/secondary_analysis.py` (lines 380-412, and a grep for `rng_type`, `grain_size` and `opt_method`): the `layout_network` call site named in the parent plan's Goal 3.

**Computations** (scratch scripts, Python 3.14.5, numpy 2.5.4, scipy 1.18.1): the RNG test vectors and χ² values (§10), the a/b reference grid and the validation of the LM algorithm (§11), the float32 schedule replay (§6.4), and the D9 reference draws (§12).

### 1.4 Rules for the implementer and the code reviewer

- Work only in the clean-room clone (`../actionet-python-umap-cleanroom`, parent plan "Working setup"), from this specification, the sources in §1.2, and these ACTIONet files: `core/{execution_policy.hpp, parallel.hpp, views.hpp, views_arma.hpp, checks.hpp}`, `kernels/sparse_kernels.hpp`, `libactionet_config.hpp`, `network/network_measures.cpp` (the pattern), `src/actionet/bindings/{wp_utils.h, wp_network.cpp}`, `src/actionet/visualization/layout.py`, `src/actionet/pipeline.py`.
- The off-limits list of §1.1 applies unchanged, including git history and web copies of uwot and umappp.
- Record every source consulted in the parent plan's "Results". If umap-learn source was used, Stage 3 credits it (BSD-3) in `THIRD_PARTY_NOTICES.md`.

---

## 2. Scope, method overview and terminology

### 2.1 Scope

The engine computes a low-dimensional embedding $Y \in \mathbb{R}^{n \times d}$ of a weighted directed graph $G$ ($n$ vertices) by stochastic optimization of the UMAP objective [UMAP §2.3, §4.1], or of the LargeVis objective [LV §3.2], from a caller-supplied initial embedding. It does not build the graph, symmetrize it, or compute an initialization (spectral or otherwise). Those belong to the caller.

### 2.2 Method overview

1. **Prepare edges** (§4): read the CSR rows of $G$ once, validate them, drop self loops and zero weights, prune weak edges (`w < w_max / N`), and store one 16-byte record per kept edge with its sampling period $\varepsilon_q = w_{\max} / w_q$.
2. **Fit** $a, b$ (§11) if the method is `umap` and the caller did not give them.
3. **Run $N$ epochs** (§6). In epoch $e$, each edge that is due contributes one attractive term and a number of repulsive terms against uniformly drawn vertices. The draws are counter-based (§10).
   - **Batch mode** (`batch = true`, default; §7): all terms are evaluated at the coordinates of the start of the epoch and summed per head vertex. One optimizer step (Adam or SGD, §9) is then applied to all coordinates. The result is bitwise identical for every thread count.
   - **In-place mode** (`batch = false`; §8): Hogwild-style SGD that moves head and tail as in [UL-lay]. It is deterministic only on one thread.
4. **Write** the float32 state into the caller's float64 output.

### 2.3 Terminology

| Symbol | Meaning |
|---|---|
| $n$ | number of vertices (`G.rows == G.cols`) |
| $d$ | `n_components` |
| stored entry $p$ | an entry of the CSR arrays: row $i$, column `indices[p]`, value `values[p]` |
| head $i$ | the row vertex of an entry. Only the head receives the gradient of an entry in batch mode |
| tail $j$ | the column vertex of an entry |
| negative $k$ | a vertex drawn uniformly at random as a repulsive partner of head $i$ |
| $q$ | position of a kept edge in the prepared arrays (§4.4), $0 \le q < m$ |
| $m$ | number of kept edges |
| $w_q$, $w_{\max}$ | weight of kept edge $q$, and the largest weight of any candidate edge (§4.2) |
| $N$ | resolved number of epochs (§6.1) |
| $e$ | epoch index, $0 \le e < N$. $t = e + 1$ is the epoch's *time* (§6.2) |
| $r$ | `negative_sample_rate` |
| $\gamma$ | `repulsion_strength` |
| $Y$, $\hat{Y}$ | float32 working coordinates (row $y_i \in \mathbb{R}^d$); $\hat{Y}$ = $Y$ at the start of the current epoch |
| $\Delta$, $s$ | $\Delta = y_i - y_t$ for a head $i$ and partner $t$; $s = \lVert \Delta \rVert_2^2$ |
| $G$ (buffer) | the batch-mode gradient accumulator, $n \times d$ float32 (not to be confused with the graph; called `grad` in pseudocode) |

### 2.4 Summary of differences from umap-learn

| Topic | [UL] | This spec |
|---|---|---|
| Epoch numbering | `n = 0 .. N-1`, due if `next <= n`; epoch 0 samples nothing | $t = e + 1$; epoch $e$ behaves as [UL]'s epoch $n = e + 1$; $N$ productive epochs (§6.2) |
| Pruning | only if `n_epochs > 10`, else with the default epochs | always `w < w_max / N` (**Design over [UL]**, §4.3) |
| a/b grid | `linspace(0, 3*spread, 300)`, includes 0 | 300 points in $(0, 3\,\text{spread}]$ (**Design over [UL]**, §11.1) |
| `min_dist` limit | `min_dist <= spread` | `min_dist <= 2 * spread`, only when fitting (§11.3) |
| Initial rescale | every init is rescaled to $[0, 10]$ per column | no rescaling (§12.2) |
| Random numbers | Tausworthe state per thread or vertex | SplitMix64 finalizer on $(\text{seed}, e, q, s)$ (**Design**, §10) |
| Update | in place, `move_other=True` | batch mode (default, **Design**) or in place (§8) |
| Optimizer | SGD | Adam (default) or SGD (**Design**, §9) |
| LargeVis | not provided | [LV-code] gradient constants, clip 4, uniform negatives (§5.4) |

### 2.5 Open questions for the maintainer

Each has a default in this spec. The spec can be implemented as it stands; an answer changes one constant or rule.

- **Q1 — Batch attraction scale.** This spec uses factor 1 (§7.2), the gradient of the paper's undirected objective. umap-learn's in-place update, on a symmetric graph, applies the attraction twice per due edge relative to the repulsion. If PL.5's quality gate falls short, the first thing to try is `kBatchAttractionScale = 2`.
- **Q2 — LargeVis fidelity.** Clip 4 (Design) against the reference's 5; uniform negatives against degree$^{0.75}$; default $\gamma = 1$ against the paper's 7 (§5.4).
- **Q3 — Seed and verbose placement.** `params.seed` is used and `ExecutionPolicy::seed` is ignored; verbose is `params.verbose && pol.verbose` (§3.2, §3.7).
- **Q4 — Fit domain.** `min_dist <= 2 * spread` when fitting (umap-learn: `<= spread`). Calls that the uwot path accepts beyond it would raise with the new engine (§11.3).
- **Q5 — Strict a/b rule.** Both zero or both positive; a half-given pair raises (§3.2).
- **Q6 — `negative_sample_rate <= 100`.** Imposed by the 8-bit sample field of the RNG counter (§10.2).
- **Q7 — `held_dense_any` instead of `held_dense`** in the binding (§15.3).
- **Q8 — Epoch numbering.** $N$ productive epochs instead of umap-learn's $N - 1$ (§6.2). The pipeline's `layout_epochs` (100, and 50 for 3D) therefore buys one more productive epoch than in umap-learn.
- **Q9 — Self loops dropped** (§4.2). If ACTIONet graphs carry meaningful self loops, they no longer count toward $w_{\max}$.

---

## 3. Public interfaces and contracts

### 3.1 Header `include/visualization/umap_layout.hpp`

The header includes `core/execution_policy.hpp`, `core/views.hpp` and Armadillo (for the arma overload). It declares, in `namespace actionet`:

```cpp
enum class UmapMethod : std::uint8_t { Umap = 0, Tumap = 1, LargeVis = 2 };
enum class UmapOptimizer : std::uint8_t { Adam = 0, Sgd = 1 };

struct UmapLayoutParams { /* fields of §3.2, with their defaults as member initializers */ };

struct UmapLayoutResolved {
    double a;        // curve parameter used (1 for Tumap; 0 for LargeVis, where it is unused)
    double b;        // curve parameter used (1 for Tumap; 0 for LargeVis, where it is unused)
    int n_epochs;    // N, after the n_epochs = 0 rule
    double alpha;    // initial step size alpha_0 (§9.1)
};

UmapLayoutResolved resolveUmapLayout(const UmapLayoutParams& params, std::int64_t n_vertices);

void layoutUmap(const SparseView& G, const DenseView& init, DenseView out,
                const UmapLayoutParams& params, const ExecutionPolicy& pol);

arma::mat layoutUmap(const arma::sp_mat& G, const arma::mat& init,
                     const UmapLayoutParams& params = {}, const ExecutionPolicy& pol = {});
```

- `UmapLayoutParams` is a plain value type: no reference or pointer members, copyable, with the defaults of §3.2.
- **Choice:** `resolveUmapLayout` is an addition to the Design's surface. It validates `params` (§3.4 V1) and returns the values that `layoutUmap` will use. The binding calls it to fill the parameter record (§15.4) without changing `layoutUmap`'s `void` signature. `layoutUmap` must use exactly the values `resolveUmapLayout` returns for the same `params` and `n`.
- The arma overload builds `view_of(G)` (a CSC view with uint64 indices, `core/views_arma.hpp`) and `view_of(init)`, allocates `arma::mat out(n, d)`, calls the view overload with a writable view of `out`, and returns `out`. It exists for the R glue in Stage 3.
- `layoutNetwork` (uwot) is not changed by PL.3.

### 3.2 `UmapLayoutParams` fields

Defaults match the public Python defaults of `layout_network` (`layout.py:13-45`) wherever the parameter exists there.

| Field | Type | Default | Valid values | Python name |
|---|---|---|---|---|
| `method` | `UmapMethod` | `Umap` | `Umap`, `Tumap`, `LargeVis` | `method` |
| `n_components` | `int` | `2` | $\ge 1$ | `n_components` |
| `spread` | `double` | `1.0` | finite, $> 0$ | `spread` |
| `min_dist` | `double` | `1.0` | finite, $\ge 0$; $\le 2\,\text{spread}$ when $a, b$ are fitted (§11.3) | `min_dist` |
| `a` | `double` | `0.0` | see the rule below | `a` |
| `b` | `double` | `0.0` | see the rule below | `b` |
| `n_epochs` | `int` | `0` | `0` (auto, §6.1) or $1 \le N \le 2^{20} = 1{,}048{,}576$ | `n_epochs` |
| `learning_rate` | `double` | `1.0` | finite, $> 0$ | `learning_rate` |
| `repulsion_strength` | `double` | `1.0` | finite, $\ge 0$ | `repulsion_strength` |
| `negative_sample_rate` | `double` | `3.0` | finite, $0 < r \le 100$ | `negative_sample_rate` |
| `approx_pow` | `bool` | `true` | | `approx_pow` |
| `batch` | `bool` | `true` | | `batch` |
| `optimizer` | `UmapOptimizer` | `Adam` | `Adam`, `Sgd` | `opt_method` |
| `alpha` | `double` | `-1.0` | finite and $\ne 0$. Negative means "use `learning_rate`" | `alpha` |
| `beta1` | `double` | `0.5` | finite, $[0, 1)$ | `beta1` |
| `beta2` | `double` | `0.9` | finite, $[0, 1)$ | `beta2` |
| `eps` | `double` | `1e-7` | finite, $> 0$ | `eps` |
| `seed` | `std::uint64_t` | `0` | any | `seed` |
| `verbose` | `bool` | `true` | | `verbose` |

**Rule for `a` and `b`.**
- Both exactly `0`: fit them from `spread` and `min_dist` (§11), for `method == Umap`.
- Both finite and $> 0$: use them as given.
- Anything else (one zero and one not, a negative value, a non-finite value): `std::invalid_argument`.
- For `Tumap`, $a = b = 1$ whatever the fields hold. For `LargeVis`, $a$ and $b$ are unused. In both cases the fields are still validated by the rule above.
- **Choice:** the rule is stricter than [UL-umap] (`UMAP.fit` refits both when either is `None`). A half-given pair is then an error rather than being silently dropped.

**Choice:** `seed` is a field of `UmapLayoutParams` (it is recorded with the other layout parameters, §15.4). `ExecutionPolicy::seed` is ignored by `layoutUmap`.

**Choice:** `repulsion_strength = 0` is allowed (no repulsion). `beta1`, `beta2` and `eps` are validated whatever the optimizer, so that a call's validity does not depend on another field.

### 3.3 `resolveUmapLayout(params, n_vertices)`

1. Validate `params` (§3.4 V1). Throw `std::invalid_argument` on any violation.
2. $N$ = `params.n_epochs` if it is $> 0$, else 500 if `n_vertices` $\le 10{,}000$, else 200 (§6.1).
3. $(a, b)$: `Umap` with both zero: `fit_ab(spread, min_dist)` (§11). `Umap` with both positive: as given. `Tumap`: $(1, 1)$. `LargeVis`: $(0, 0)$.
4. $\alpha_0$ = `alpha` if `alpha > 0`, else `learning_rate` (§9.1).

It is cheap (one fit of 300 points, well under 1 ms) and has no side effects.

### 3.4 Input validation

All violations throw `std::invalid_argument` (through `actionet::throw_if`, `core/checks.hpp`), with messages that start with `"layoutUmap: "` and name the argument. The checks run in this order, and V1 to V4 run before any allocation proportional to $n$ or nnz.

**V1 — parameters** (`resolveUmapLayout`):
- `method` and `optimizer` hold one of their enumerators (a value cast from an integer may not).
- Each field is within its range in §3.2, including the rule for `a` and `b`.
- When fitting: `min_dist <= 2 * spread` (§11.3).

**V2 — graph shape:**
- `kernels::check_sparse_input(G, "layoutUmap")` (structure and dtypes).
- `G.rows == G.cols`; $n = $ `G.rows` $< 2^{32}$.
- `G.nnz` $< 2^{36}$ (the RNG counter field of §10.2).
- Index dtype int32, int64 or uint64, the same for `indptr` and `indices` (`with_indices`).
- Values float32, float64, or implicit ones (`values == nullptr`).

**V3 — init:**
- `validate(init, ...)`; `is_floating(init.dtype)`; `init.rows == n`; `init.cols >= d`. Any strides.

**V4 — out:**
- `out.dtype == F64`, `out.writable`, `out.rows == n`, `out.cols == d`.
- Distinct elements. The view must satisfy: ($n \le 1$ or `rs != 0`), ($d \le 1$ or `cs != 0`), and (`|rs| >= d * |cs|` or `|cs| >= n * |rs|`). This covers C order, F order, and their slices with any sign of step.
- No overlap: the byte range of `out` (from its strides, as `overlaps` in `sparse_kernels.cpp` computes it) must not intersect the byte ranges of `init`, `G.indptr` ($n + 1$ entries), `G.indices` and `G.values` (nnz entries each).

**V5 — contents:**
- `indptr[0] == 0`, `indptr[outer] == nnz`, and `indptr` is non-decreasing.
- Every inner index lies in $[0, n)$.
- Every stored value is finite and $\ge 0$. This covers all stored entries, including explicit zeros and self loops.
- Every `init(i, c)` with $c < d$ is finite and $|\text{init}(i, c)| \le$ `FLT_MAX`. Columns $c \ge d$ are not read.

V5 runs inside the parallel passes (§4.2, §12.1). An error found there is captured by `parallel_for_safe` and rethrown after the region. If several rows are invalid, which message is reported may depend on the threads. The exception type does not. For CSC input, V5 on the graph runs over the CSC arrays **before** the conversion of §4.1, because the conversion uses the indices as positions.

### 3.5 Output contract

- On return, `out(i, c)` = `(double) Y[i][c]` for all $i < n$, $c < d$, where $Y$ is the float32 state after epoch $N - 1$. Every value is finite.
- `out` is written only after the last epoch. If any exception is thrown, including `Cancelled`, `out` is left unmodified.
- The run always performs $N$ epochs. There is no early stopping.
- A vertex with no kept out-edge (an isolated vertex, or one whose edges were all pruned) keeps `(double)(float) init(i, c)` in batch mode. In in-place mode the same holds unless it is the tail of a kept edge of another row.
- $n = 0$: returns at once, `out` is $0 \times d$. If no edge is kept ($m = 0$): no epoch is run and `out` = `(double)(float) init[:, :d]`.

### 3.6 Const-ness and aliasing

- `G` and `init` are read through const views and are never written ("Boundary views alias only into const consumers", `DECISIONS.md`). The engine makes no copy of `G` except the one-time CSC-to-CSR conversion (§4.1).
- `out` must not alias any input (V4).
- `params` and `pol` are taken by const reference and not retained after the call.

### 3.7 Verbose contract

- **Choice:** the engine prints if and only if `params.verbose && pol.verbose`. The binding sets both from Python's `verbose` (`make_policy(thread_no, verbose)`, `wp_utils.h`). Either switch silences the engine.
- All output goes to stderr through `stderr_printf`, followed by `FLUSH` (`libactionet_config.hpp`), from the calling thread only, and never inside a parallel region.
- Content: one header line (method, $n$, $m$ kept of nnz stored, $d$, $a$, $b$, $N$, optimizer, mode), then at most 10 progress lines, printed after the epochs $e$ with $e + 1 = \lceil kN/10 \rceil$ for $k = 1, \dots, 10$ (duplicates printed once). The exact wording is not a contract.
- When not printing: **nothing** is written to stdout or stderr, including warnings.

---

## 4. Edge preparation

### 4.1 CSR access

- CSR input is read in place through `with_indices`, with no copy.
- CSC input is converted once to CSR with `kernels::other_format(G, pol)`. V5 runs over the CSC arrays first (§3.4). The copy takes 8 (float32) or 12 (float64) bytes per stored entry with int32 indices (4 more with the int64 indices it uses at $2^{31}$ entries or more; 4 fewer with implicit ones), plus $4(n + 1)$ or $8(n + 1)$ bytes for `indptr`, and is freed when §4.4 is done.
- Implicit ones (`values == nullptr`) give $w = 1$ for every entry.
- Weights are read as double. Widening float32 is exact.
- The result of §4.4 is identical for a CSR input and the CSC input of the same matrix when both are canonical. For canonical input, the conversion yields the canonical CSR arrays, so the same entries come in the same order.

**Choice:** duplicate entries (non-canonical input) are not merged by the engine: each stored entry is its own edge. The Python binding canonicalizes non-canonical input, summing duplicates (`held_sparse`; `DECISIONS.md`, "Non-canonical sparse input is canonicalized"), which matches [UL-umap] `simplicial_set_embedding` (`graph.sum_duplicates()`).

### 4.2 Candidates and $w_{\max}$ (pass 1, parallel over rows)

For each stored entry $p$ of row $i$, with tail $j$ and weight $w$:
- Validate V5 (index range, finite and non-negative weight).
- The entry is a **candidate** if and only if $w > 0$ and $j \ne i$.

Let $w_{\max}$ be the largest candidate weight, and 0 if there is none. A maximum does not depend on the order of evaluation, so any parallel reduction gives the same value.

- **Choice:** explicit zeros are dropped. [UL-umap] eliminates zeros (`eliminate_zeros`), and a zero weight would give $\varepsilon = \infty$.
- **Choice:** self loops are dropped, and do not count toward $w_{\max}$. [UL-umap] `compute_membership_strengths` gives a vertex's own neighbor weight 0.0, so UMAP graphs have none. A self loop would also give an attractive term with $s = 0$, which is zero (§5.1).

### 4.3 Pruning (pass 2, parallel over rows)

If $w_{\max} = 0$, then $m = 0$ (§3.5). Otherwise, with $\theta = w_{\max} / N$ computed in double, a candidate is **kept** if and only if $w \ge \theta$ in double. Equivalently, it is pruned if $w < \theta$ [UL-umap] `simplicial_set_embedding`: `graph.data[graph.data < (graph.data.max() / float(n_epochs_max))] = 0.0`.

**Design over [UL]:** [UL] prunes with `n_epochs` only when `n_epochs > 10`, and with the default epochs otherwise. This spec always uses $N$. The pruned edges are exactly those with sampling period $\varepsilon > N$, which could never be sampled in $N$ epochs (§6.3).

Pass 2 stores the kept count of each row, `count[i]`.

### 4.4 Row offsets and edge records (pass 3, parallel over rows)

- `offsets[0] = 0` and `offsets[i + 1] = offsets[i] + count[i]`, in uint64; $m$ = `offsets[n]`. The prefix sum is exact integer arithmetic, so any method gives the same result. **Test seam:** the offset helper must be callable on synthetic counts whose sum exceeds $2^{32}$ (§16, T9).
- Row $i$'s kept edges occupy positions $q \in [\text{offsets}[i], \text{offsets}[i + 1])$, **in the order of the stored entries**.
- Each kept edge has a 16-byte record (AoS or SoA is left to the implementer; 16 bytes per edge is a requirement):

| Field | Type | Initial value | Source |
|---|---|---|---|
| `tail` | `uint32` | $j$ | |
| `eps` ($\varepsilon_q$) | `float` | `(float)(w_max / w_q)`, the division in double | [UL-umap] `make_epochs_per_sample`: `n_epochs / (n_epochs * w / w_max)` = $w_{\max} / w$ |
| `next_s` | `float` | $\varepsilon_q$ | [UL-lay] `optimize_layout_euclidean`: `epoch_of_next_sample = epochs_per_sample.copy()` |
| `next_n` | `float` | $\varepsilon_q \oslash r_f$ (float division, $r_f$ = `(float) r`) | [UL-lay]: `epoch_of_next_negative_sample = epochs_per_negative_sample.copy()`, with `epochs_per_negative_sample = epochs_per_sample / negative_sample_rate` |

Here $\oslash$ denotes float division. Because $w_q \le w_{\max}$, $\varepsilon_q \ge 1$. Because $w_q \ge w_{\max} / N$, $\varepsilon_q \le N$ in exact arithmetic (float rounding can exceed $N$ by one unit in the last place, in which case the edge is never sampled; this is harmless).

- Rows without kept edges are empty. Their vertices are still drawn as negatives (§6.5).
- **Memory:** $16m$ bytes of records plus $8(n + 1)$ bytes of offsets. `count` can live in the offsets array.

### 4.5 Symmetric and non-symmetric input

The engine does not symmetrize. Each stored entry $(i, j)$ is a directed edge: in batch mode it contributes an attractive term **to head $i$ only** (§7), and it draws negatives for head $i$ only. A symmetric graph stores both directions, $(i, j)$ and $(j, i)$, with equal weights. UMAP's fuzzy union produces such a graph ([UL-umap] `fuzzy_simplicial_set`: $A + A^T - A \circ A^T$). Both directions then have identical $\varepsilon$ and are due in the same epochs, so each endpoint receives the attraction of the edge once per due epoch (Proposition B2, §7.3). For a non-symmetric graph, a vertex is attracted only by its own out-edges.

---

## 5. Objective and gradients

### 5.1 Terms and the clip

For a head $i$ and a partner $t$ (a tail $j$ or a negative $k$):
- $\Delta_c = y_{i,c} - y_{t,c}$ in float, for $c = 0, \dots, d - 1$.
- $s = \sum_c \Delta_c^2$, accumulated in float in increasing $c$ [UL-lay] `rdist`.
- If $s = 0$, the term contributes nothing (its coefficient is 0). [UL-lay] sets `grad_coeff = 0.0` when `dist_squared` is not $> 0$, for both the attractive and the repulsive term.
- Otherwise, the contribution to the head's update direction is, per component,
  $$h_c = \operatorname{clip}(\kappa(s)\,\Delta_c),$$
  where $\kappa$ is the attractive coefficient $\kappa_{\text{att}}$ or the repulsive coefficient $\kappa_{\text{rep}}$ of §5.2 to §5.4.

The clip is per component and per term, **before** accumulation [UL-lay] `clip`, with bound $B = 4$ (**Design**):
$$\operatorname{clip}(x) = \begin{cases} 4 & x > 4 \\ -4 & x < -4 \\ 0 & x \text{ is NaN} \\ x & \text{otherwise.} \end{cases}$$

**Choice:** NaN maps to 0. The only source of NaN is $\pm\infty \cdot 0$ or $\infty/\infty$ on overflow at extreme $s$ (e.g. a subnormal $s$ with $b < 1$). The mathematical limit there is a zero component. Infinite coefficients with $\Delta_c \ne 0$ clip to $\pm 4$. Coordinates therefore stay finite. `std::min`/`std::max` do not map NaN to 0, so they must not be used alone for this clip.

[UL-lay] applies the clip to the repulsive term only when its coefficient is positive, and uses 0 otherwise. With $\gamma \ge 0$, $\kappa_{\text{rep}} \ge 0$, and $\operatorname{clip}(0) = 0$, so the rule above is the same.

**Choice:** all term arithmetic is in float. Constants are rounded to float once per call: $a_f$ = `(float) a`, $b_f$ = `(float) b`, $C_{\text{att}}$ = `(float)(2ab)` and $C_{\text{rep}}$ = `(float)(2γb)` (the products in double), $\varepsilon_f$ = `(float) ε`.

### 5.2 Method `umap`

Low-dimensional similarity $\Phi(s) = 1/(1 + a\,s^b)$, with $s = \lVert y_i - y_t \rVert^2$ [UMAP §4.1 Definition 11; UL-umap `find_ab_params`: `1 / (1 + a * x ** (2 * b))` with $x$ the distance].

Let $P = s^b$ (§5.5). Then:
$$\kappa_{\text{att}}(s) = -\frac{C_{\text{att}} \cdot (P / s)}{1 + a_f P}, \qquad \kappa_{\text{rep}}(s) = \frac{C_{\text{rep}}}{(\varepsilon_U + s)(1 + a_f P)}, \qquad \varepsilon_U = 0.001.$$

- Sources: [UL-lay] `_optimize_layout_euclidean_single_epoch`: attraction `-2.0 * a * b * pow(dist_squared, b - 1) / (a * pow(dist_squared, b) + 1.0)`; repulsion `2.0 * gamma * b / ((0.001 + dist_squared) * (a * pow(dist_squared, b) + 1))`. ε = 0.001 also in [UMAP §3.2].
- **Choice:** $s^{b-1}$ is computed as $P/s$, so each term needs one power. This is exact in real arithmetic and differs from a second power by a few units in the last place.
- The float operations are evaluated in the order written: $P/s$, times $C_{\text{att}}$, divided by $(1 + a_f P)$, negated.

### 5.3 Method `tumap`

UMAP with $a = b = 1$ (**Design**). No power is computed and `approx_pow` has no effect:
$$\kappa_{\text{att}}(s) = -\frac{2}{1 + s}, \qquad \kappa_{\text{rep}}(s) = \frac{2\gamma_f}{(\varepsilon_U + s)(1 + s)}, \qquad \varepsilon_U = 0.001,$$
with $\gamma_f$ = `(float) γ`, so that $2\gamma_f$ is exact.

### 5.4 Method `largevis`

$f(s) = 1/(1 + s)$ [LV §3.2 Eq. (3) with $f(x) = 1/(1 + x^2)$, the best kernel in LV §4.3.1]:
$$\kappa_{\text{att}}(s) = -\frac{2}{1 + s}, \qquad \kappa_{\text{rep}}(s) = \frac{2\gamma_f}{(1 + s)(\varepsilon_L + s)}, \qquad \varepsilon_L = 0.1.$$

- Source: [LV-code] `visualize_thread`: `g = -2 / (1 + f)` for the edge, `g = 2 * gamma / (1 + f) / (0.1 + f)` for a negative sample, with `f` the squared distance.
- **Design over [LV-code]:** the clip bound is 4 (the reference uses `grad_clip = 5.0`).
- **Choice:** negatives are uniform over all vertices, as for `umap` (§6.5). [LV-code] draws them from a table proportional to weighted degree$^{0.75}$ and skips a draw equal to the tail. A shared schedule keeps one sampling path, and the $10^8$-entry table would cost 400 MB.
- **Choice:** $\gamma$ is `repulsion_strength` (default 1), for every method. [LV] recommends $\gamma = 7$ (§4.3), which the caller can pass.
- [LV-code] moves the tail and the negatives too. In batch mode only the head moves (§7); in in-place mode the tail moves and negatives do not (§8), for every method.

### 5.5 The power $P = s^b$ (`umap` only)

- `approx_pow = false`: $P$ = `std::pow(s, b_f)` with float arguments (the float overload).
- `approx_pow = true`: $P$ = `exp2f(b_f * log2f(s))`, the product in float (**Design**).
- The error of the approximation grows with $|b \log_2 s|$: its relative error is about $\ln 2 \cdot |b \log_2 s| \cdot 2^{-24}$ plus a few units in the last place, below $10^{-5}$ for $10^{-8} \le s \le 10^{8}$ and $b \le 4$. If PL.5 measures no speed difference against `std::pow`, the flag stays accepted and becomes a no-op in this engine (**Design**). Until then both paths must exist.

### 5.6 Potentials (for the finite-difference tests)

Each term's coefficient is $\kappa(s) = -2\,\ell'(s)$ for a potential $\ell(s)$, so that
$$h = -\nabla_{y_i}\, \ell(\lVert y_i - y_t \rVert^2) = -2\,\ell'(s)\,\Delta = \kappa(s)\,\Delta$$
before clipping. The potentials are:

| Method | $\ell_{\text{att}}(s)$ | $\ell_{\text{rep}}(s)$ with regularizer $\varepsilon$ | closed form at $\varepsilon = 0$ |
|---|---|---|---|
| `umap` | $\log(1 + a s^b)$ $= -\log \Phi$ | $\gamma \int_s^\infty \dfrac{b\,d\tau}{(\varepsilon + \tau)(1 + a\tau^b)}$ | $-\gamma \log \dfrac{a s^b}{1 + a s^b}$ $= -\gamma\log(1 - \Phi)$ |
| `tumap` | $\log(1 + s)$ | $\dfrac{\gamma}{1 - \varepsilon} \log \dfrac{1 + s}{\varepsilon + s}$ | $-\gamma \log \dfrac{s}{1 + s}$ |
| `largevis` | $\log(1 + s)$ | $\dfrac{\gamma}{1 - \varepsilon} \log \dfrac{1 + s}{\varepsilon + s}$ | $-\gamma \log \dfrac{s}{1 + s}$ |

- Check for `umap`: $\ell_{\text{att}}' = ab\,s^{b-1}/(1 + as^b)$ gives $\kappa_{\text{att}}$; $\ell_{\text{rep}}' = -\gamma b/((\varepsilon + s)(1 + as^b))$ gives $\kappa_{\text{rep}}$. At $\varepsilon = 0$ the integral is $-\gamma \log(a s^b / (1 + a s^b))$ (substitute $u = \tau^b$).
- These are the per-pair terms of the UMAP cross entropy, $-w\log\Phi - (1 - w)\log(1 - \Phi)$ [UMAP §2.3 Definition 10, §4.1 Eq. (1)], and of the LargeVis log-likelihood [LV §3.2 Eqs. (5)-(6)]. The regularizer $\varepsilon$ replaces $s$ by $\varepsilon + s$ in the pole of the repulsive force only [UMAP §3.2].
- **Test seam:** the term functions must take the constants ($a$, $b$, $\gamma$, $\varepsilon$, `approx_pow`, the clip bound) as arguments, so that tests can set $\varepsilon = 0$ and remove the clip (§16, T2 and T3).

---

## 6. Schedules

### 6.1 Number of epochs

$N$ = `n_epochs` if it is $> 0$. Otherwise $N = 500$ if $n \le 10{,}000$, and $N = 200$ if $n > 10{,}000$. [UL-umap] `simplicial_set_embedding`: `if graph.shape[0] <= 10000: default_epochs = 500 else 200`. $N \le 2^{20}$ (V1, §10.2).

### 6.2 Epoch time

Epoch $e \in \{0, \dots, N - 1\}$ has time $t_e = e + 1$, held as float (exact for $e < 2^{24}$).

**Choice:** [UL-lay] loops over `n = 0 .. N-1` and tests `epoch_of_next_sample <= n`. Since every $\varepsilon \ge 1$, its epoch `n = 0` samples nothing, so it has $N - 1$ productive epochs. This spec's epoch $e$ processes exactly what [UL]'s epoch $n = e + 1$ would: the same due edges, the same negative counts and the same learning rate $\alpha_0(1 - e/N)$ (§6.6). The run thus has $N$ productive epochs, and its last epoch ($t = N$) uses $\alpha_0 / N$.

### 6.3 Which edges are due (the epoch-accumulator rule)

Edge $q$ is **due** in epoch $e$ if and only if `next_s[q] <= t_e` (float comparison) [UL-lay]: `if epoch_of_next_sample[i] <= n`. Since $\varepsilon_q \ge 1$, an edge is due at most once per epoch. Over $N$ epochs it is due $\lfloor N / \varepsilon_q \rfloor$ times in exact arithmetic, once at each $t = \lceil k\varepsilon_q \rceil$, $k = 1, 2, \dots$, i.e. $w_q / w_{\max}$ times per epoch on average [UMAP §4.1: edges sampled in proportion to their weight].

### 6.4 The schedule step

When edge $q$ is due at time $t$, all in float, in this order (with $r_f$ = `(float) r`):

```text
SCHEDULE_STEP(q, t):                         // caller has checked next_s[q] <= t
    next_s[q] <- next_s[q] + eps[q]          // [UL-lay] epoch_of_next_sample[i] += epochs_per_sample[i]
    epn       <- eps[q] / r_f                // float division, as at initialization (§4.4)
    x         <- (t - next_n[q]) / epn
    n_neg     <- (x > 0) ? trunc(x) : 0      // [UL-lay] int((n - epoch_of_next_negative_sample[i]) / epochs_per_negative_sample[i])
    next_n[q] <- next_n[q] + float(n_neg) * epn   // [UL-lay] epoch_of_next_negative_sample[i] += n_neg_samples * epochs_per_negative_sample[i]
    return n_neg
```

- **Bound.** In exact arithmetic, $0 \le n_{\text{neg}} \le 2r + 1 \le 201$ for $r \le 100$. The gap between two due times is below $\varepsilon + 1$, and `next_n` trails $t$ by less than one period. The implementation must still check $n_{\text{neg}} \le 255$ (the field width of §10.2) and throw `std::logic_error` otherwise. This cannot happen for valid input.
- **Totals.** If the last due time of edge $q$ is $t_{\text{last}}$, the edge receives $\max(0, \lfloor t_{\text{last}} / \text{epn} \rfloor - 1)$ negatives in total, in exact arithmetic. The "$-1$" comes from [UL]'s initial value `next_n = epn`. For $\varepsilon = 1$ and integer $r$, that is $r$ per sample except $r - 1$ at the first.
- **Float effects** (measured with a float32 replay over 50,000 random edges, $N \le 800$, $r \in \{0.25, \dots, 100\}$):
  - the sample count is within 1 of $\lfloor N / \varepsilon_q \rfloor$;
  - each due epoch is within 1 of $\lceil k\varepsilon_q \rceil$;
  - the negative total is within 1 of $\lfloor t_{\text{last}} / \text{epn} \rfloor - 1$, with $t_{\text{last}}$ the replay's own last due time.

  Example (float arithmetic without fused multiply-add): with $\varepsilon = 1$ and $r = 3$, float gives $(1 - 0.33333334)/0.33333334 = 1.9999999$, so the first sample gets 1 negative instead of 2 and every later one gets 3 (28 over 10 epochs; exact arithmetic gives 29).

  A shifted last due epoch can change an edge's negative total by up to about $r/\varepsilon$ against the exact-arithmetic prediction from $N$, which is why the tests use the replay's own $t_{\text{last}}$ (§16, T4).
- **Test seam:** the step is one internal function, used by both modes and by the tests. Its float results may differ between builds (fused multiply-add on arm64, "Portable build defaults"), but never between thread counts of one build.

### 6.5 Negative samples

For a due edge $q$ in epoch $e$, the engine draws $n_{\text{neg}}$ negatives. Draw $s \in \{0, \dots, n_{\text{neg}} - 1\}$ is
$$k_{e,q,s} = \text{bounded}(\text{draw64}(\text{seed}, \text{ctr}(e, q, s)),\; n) \qquad (\S 10).$$

- **Choice:** draws are uniform over all $n$ vertices, with no rejection of the head, the tail, or neighbours. This is [UL-lay]'s behavior: `k = tau_rand_int(...) % n_vertices`. [UL-lay] skips a draw $k$ equal to the head ("`elif j == k: continue`", where $s = 0$); here $k = i$ gives $s = 0$ and contributes nothing (§5.1), which is the same. Every draw consumes its index $s$, so the counters do not depend on coordinates.
- The repulsive term uses the head and $k$ (§5), with $\gamma$ already in $\kappa_{\text{rep}}$.

### 6.6 Learning rate

$$\alpha_e = \alpha_0 \left(1 - \frac{e}{N}\right), \qquad e = 0, \dots, N - 1,$$
computed in double and rounded to float once per epoch. [UL-lay] `optimize_layout_euclidean`: `alpha = initial_alpha * (1.0 - (float(n) / float(n_epochs)))` after epoch `n`, used by epoch `n + 1` (see §6.2); [UMAP §4.1 Algorithm 5]; [LV §4.3] $\rho_t = \rho(1 - t/T)$. $\alpha_0$ is defined in §9.1. The decayed rate is the optimizer's step size: it multiplies the SGD step (§9.2) and Adam's step (§9.3). Adam's moment rates do not decay.

### 6.7 Driver

```text
layoutUmap(G, init, out, params, pol):
    R = resolveUmapLayout(params, G.rows)                       // V1
    validate V2, V3, V4
    install CancellationScope(effective_token(pol))
    if n == 0: return
    csr = (G.fmt == CSR) ? G : [V5 on CSC arrays; other_format(G, pol)]
    E = PREPARE(csr, n, R.n_epochs, params.negative_sample_rate, pol)   // §4, V5 for CSR input
    release csr copy (if any)
    Y = float copy of init[:, 0:d]                              // §12.1, V5 for init
    if verbose: print header
    if E.m > 0:
        allocate grad (batch), Adam m1, m2 (batch and Adam), zero-filled
        for e in 0 .. N-1:
            cancellation_point()
            t = float(e + 1); alpha_e = float(R.alpha * (1 - e / N))
            if params.batch: BATCH_EPOCH(e, t, alpha_e)        // §7
            else:            INPLACE_EPOCH(e, t, alpha_e)      // §8
            if verbose and e is a progress epoch: print progress
    out(i, c) = double(Y[i][c])                                 // §3.5
```

---

## 7. Batch mode

### 7.1 Per-epoch algorithm

```text
BATCH_EPOCH(e, t, alpha_e):
    // Pass A: gradient. Y is not written in this pass, so Y is the snapshot Y_hat.
    parallel_for_safe over rows i (Schedule::Dynamic, any row-block size), pol:
        g[0..d) = 0                                        // float, local to the row
        for q in offsets[i] .. offsets[i+1]-1:             // stored order
            if not (next_s[q] <= t): continue
            n_neg = SCHEDULE_STEP(q, t)
            g += TERM(att, Y[i], Y[tail[q]])               // §5, clipped per component
            for s in 0 .. n_neg-1:
                k = bounded(draw64(seed, ctr(e, q, s)), n)
                g += TERM(rep, Y[i], Y[k])
        grad[i] = g
    // Pass B: one optimizer step over all n*d coordinates (§9)
    parallel_for_safe over vertex blocks (Schedule::Static), pol:
        for each coordinate x = (i, c): Y[x] <- STEP(Y[x], grad[x], m1[x], m2[x], e, alpha_e)
```

- Every term of the epoch uses the start-of-epoch coordinates $\hat{Y}$. Pass A reads $Y$ and writes only `grad` and the records of row $i$'s own edges. Pass B writes $Y$. No copy of $Y$ is needed.
- The accumulation order within a row is fixed: edges in stored order; for each due edge, its attractive term, then its negatives in the order of $s$. Each addition is a float addition of a clipped term.
- The records of row $i$ are written only by the thread that processes row $i$. There are no data races.
- **Recommended** (not a contract): store $Y$, `grad` and the moments row-major (vertex $i$'s $d$ values contiguous), and specialize $d = 2$ and $d = 3$.

### 7.2 The objective of a batch step

Let $D_e$ be the set of edges due in epoch $e$. It depends only on the schedule, not on $Y$. For $q \in D_e$ let $i_q$ be its head, $j_q$ its tail, and $k_{q,s}$ its negatives. Define the **frozen-tail epoch objective**
$$\Phi_e(Y;\hat{Y}) = \sum_{q \in D_e} \Big[\, \ell_{\text{att}}\big(\lVert y_{i_q} - \hat{y}_{j_q}\rVert^2\big) + \sum_{s < n_{\text{neg}}(q, e)} \ell_{\text{rep}}\big(\lVert y_{i_q} - \hat{y}_{k_{q,s}}\rVert^2\big) \Big],$$
with the potentials of §5.6 and $\varepsilon = \varepsilon_U$ or $\varepsilon_L$.

**Proposition B1.** Without clipping, `grad[i]` $= -\nabla_{y_i} \Phi_e(Y; \hat{Y})\big|_{Y = \hat{Y}}$.

*Proof.* A term of $\Phi_e$ depends on $y_i$ only if $i = i_q$, since tails and negatives are frozen at $\hat{Y}$. Its gradient is $2\ell'(s)(y_i - \hat{y}_t) = -\kappa(s)\Delta$ (§5.6). $\square$

So the batch SGD step $Y \leftarrow \hat{Y} + \alpha_e\,\text{grad}$ is exactly one gradient-descent step of size $\alpha_e$ on $\Phi_e$, with each term's gradient clipped per component. Adam applies its update rule to the same gradient.

**Proposition B2 (symmetric graphs).** Suppose every kept $(i, j)$ has a kept $(j, i)$ of equal weight. Then the attractive part of `grad` equals $-\nabla_Y L^{\text{att}}_e(Y)\big|_{Y = \hat{Y}}$, where
$$L^{\text{att}}_e(Y) = \sum_{\{i, j\} \text{ due in } e} \ell_{\text{att}}\big(\lVert y_i - y_j \rVert^2\big)$$
counts **each undirected edge once**, with no frozen argument. This is the attractive part of UMAP's cross entropy [UMAP §2.3, §4.1 Eq. (1)], sampled with edge frequencies $w/w_{\max}$ (§6.3).

*Proof.* Both directions have the same $\varepsilon$ (same float computation of $w_{\max}/w$), so they are due in the same epochs. $\nabla_{y_i}\ell_{\text{att}}(\lVert y_i - y_j\rVert^2)$ is the head term of $(i, j)$, and $\nabla_{y_j}$ of the same term is the head term of $(j, i)$. $\square$

**Consequences for the scaling.**
- There is no factor 2 and no division by the degree. The expected attraction per epoch is $\sum_{\{i, j\}} (w_{ij}/w_{\max})\,\ell_{\text{att}}$, the cross entropy's weights up to the global factor $1/w_{\max}$, which the step size absorbs.
- The repulsion is the negative-sampling estimate of the cross entropy's repulsive term [UMAP §4.1; LV §3.2 Eq. (6)]: about $r$ uniform negatives per due entry. Its gradient is the frozen-tail one: a negative receives no reaction. In [UL-lay], too, negative samples never move the sampled vertex.
- **Choice (factor 1), and its relation to [UL].** [UL-umap] calls `optimize_layout_euclidean(..., move_other=True)` on a symmetric COO graph. Each due undirected edge then moves each endpoint twice (as the head of one direction and the tail of the other), with the same number of negatives as here. [UL]'s attraction-to-repulsion balance is therefore twice this spec's batch balance. This spec keeps factor 1 because it is the gradient of the paper's objective (B1, B2). PL.5 measures the effect against uwot (§2.5, Q1). The factor is one named constant in the implementation (`kBatchAttractionScale = 1`), so PL.5 can revisit it without restructuring.

### 7.3 Finite-difference checks (used by T3)

- **FD-E (frozen tails).** Take a small random graph (e.g. $n = 12$, 40 kept entries, random weights), $d \in \{2, 3\}$, and random $\hat{Y}$ with all pairwise $s \in [0.25, 9]$. Set the clip bound to $+\infty$ and $\varepsilon = 0$ (through the term seam), and pick an epoch $e$ and a schedule state by replaying $e$ epochs of SCHEDULE_STEP. Compute the engine's `grad` for epoch $e$. In double, with the same due set and draws, compute the central difference
  $$-\frac{\Phi_e(\hat{Y} + h\,\mathbf{e}_{i,c};\hat{Y}) - \Phi_e(\hat{Y} - h\,\mathbf{e}_{i,c};\hat{Y})}{2h}, \qquad h = 10^{-4},$$
  where only the head argument $y$ moves and tails and negatives stay at $\hat{Y}$. Require agreement within $10^{-4}\,|\text{value}| + 10^{-5} \cdot (\text{number of terms of row } i)$.
- **FD-S (undirected objective).** A symmetric random graph, $\gamma = 0$, the same setup. The engine's `grad` must equal the central difference of $L^{\text{att}}_e$ (perturbing $y_i$ in every term that contains it), with the same tolerance.
- For `tumap` and `largevis` the regularized closed forms of §5.6 allow FD-E with the engine's real $\varepsilon$ as well.

### 7.4 Determinism and cancellation

- **Determinism.** The output is bitwise identical for every `n_threads`, every row-block size and every OpenMP schedule, on one build and one machine:
  - every row is computed by one thread, with a fixed order of operations;
  - the random draws are keyed by $(\text{seed}, e, q, s)$, never by a thread, chunk or global counter;
  - the edge records of a row are owned by that row;
  - pass B is elementwise.
  
  The implementation must not let the arithmetic of a row or coordinate depend on its chunk, e.g. through vectorization across rows or coordinates whose remainder path rounds or fuses differently from the main path. Use the same code path for every element. This matters on arm64, where portable builds fuse multiply-adds ("Portable build defaults", `DECISIONS.md`).
- **Cancellation.** `cancellation_point()` runs at the start of every epoch, outside the parallel regions. In addition, `parallel_for_safe` polls the token inside passes A and B and stops them early. Either way, `Cancelled` is thrown no later than the end of the epoch in which the request is seen, and `out` is untouched (§3.5). A cancelled epoch may leave edge records or $Y$ half-updated, but they are discarded.

---

## 8. In-place mode (`batch = false`)

### 8.1 Update

```text
INPLACE_EPOCH(e, t, alpha_e):
    threads = pol.deterministic ? 1 : pol.resolved_threads()
    parallel_for_safe over rows i (or blocks of edges), with that thread count:
        for q in offsets[i] .. offsets[i+1]-1:
            if not (next_s[q] <= t): continue
            n_neg = SCHEDULE_STEP(q, t)
            j = tail[q]
            Delta = Y[i] - Y[j]; s = |Delta|^2; kappa = (s > 0) ? kappa_att(s) : 0
            for c: h = clip(kappa * Delta[c]); Y[i][c] += alpha_e * h; Y[j][c] -= alpha_e * h
            for s_idx in 0 .. n_neg-1:
                k = bounded(draw64(seed, ctr(e, q, s_idx)), n)
                Delta = Y[i] - Y[k]; s = |Delta|^2; kappa = (s > 0) ? kappa_rep(s) : 0
                for c: Y[i][c] += alpha_e * clip(kappa * Delta[c])
```

- Source: [UL-lay] `_optimize_layout_euclidean_single_epoch` with `move_other=True`: `current[d] += grad_d * alpha`, `other[d] += -grad_d * alpha` for the edge; only `current` moves for a negative.
- $\Delta$ and $s$ of a term are computed from the current values before the term updates any component. The negatives of an edge see the head after its attractive update, as in [UL-lay].
- The same schedule, draws and coefficients as batch mode. The optimizer field is ignored: this mode is plain SGD with step $\alpha_e$.
- **Choice:** `optimizer = Adam` with `batch = false` runs SGD without a warning, because Adam is the default and warning on it would be noise. The documentation says so.

### 8.2 Thread-count dependence

- With more than one thread, rows (or edge blocks) run concurrently and read and write shared coordinates without synchronization (Hogwild). The result depends on thread timing, even with a fixed seed (**Design**).
- **Choice:** coordinates are accessed with plain loads and stores. This is a data race in the C++ memory model. It is accepted by the Design ("lock-free and therefore racy"), documented in the source, and needs a ThreadSanitizer suppression if TSan runs over this file. Atomics would cost a compare-and-swap loop per float add.
- With `pol.deterministic == true`, or when the resolved thread count is 1, the mode runs on one thread and is deterministic, with results independent of `n_threads`.
- The schedule state stays race-free: each edge is processed by exactly one thread.

---

## 9. Optimizers

### 9.1 Step size

$\alpha_0$ = `alpha` if `alpha > 0`; `learning_rate` if `alpha < 0`; `alpha == 0` is invalid (V1).
- **Choice:** the same $\alpha_0$ is used for Adam and SGD and for both modes. `-1` is the documented sentinel; any negative value has the same meaning.
- $\alpha_e$ decays as in §6.6.

### 9.2 SGD (batch)

$$y \leftarrow y + \alpha_e\, g$$
per coordinate, in float, where $g$ = `grad` (the negative gradient of $\Phi_e$, §7.2). No state.

### 9.3 Adam (batch)

Let $g$ = `grad` $= -\nabla\Phi_e$, and let $m_1, m_2$ be float arrays of size $n \times d$, initialized to 0 [ADAM §2, Algorithm 1]. In epoch $e$, with step count $\tau = e + 1$:
$$m_1 \leftarrow \beta_1 m_1 + (1 - \beta_1)\, g, \qquad m_2 \leftarrow \beta_2 m_2 + (1 - \beta_2)\, g^2,$$
$$\hat{m}_1 = m_1 \cdot c_1, \quad \hat{m}_2 = m_2 \cdot c_2, \qquad c_1 = \frac{1}{1 - \beta_1^{\tau}}, \quad c_2 = \frac{1}{1 - \beta_2^{\tau}},$$
$$y \leftarrow y + \alpha_e\, \frac{\hat{m}_1}{\sqrt{\hat{m}_2} + \epsilon}.$$

- This is Algorithm 1 applied to the loss gradient $-g$. Its update $\theta \leftarrow \theta - \alpha\,\hat{m}/(\sqrt{\hat{v}} + \epsilon)$ becomes $+$ because $m_1$ accumulates $g$; $m_2$ is sign-independent.
- $\beta_1^\tau$ and $\beta_2^\tau$ are running products in double (updated once per epoch). $c_1$, $c_2$, $\beta_1$, $1 - \beta_1$, $\beta_2$, $1 - \beta_2$ and $\epsilon$ are rounded to float once per epoch or call. Per-coordinate arithmetic is in float, with `sqrtf`.
- $\beta_1 = 0$ or $\beta_2 = 0$ are valid ($c = 1$).
- The bias correction is part of the Design ("Adam uses bias correction"). Defaults $\beta_1 = 0.5$, $\beta_2 = 0.9$, $\epsilon = 10^{-7}$ are ACTIONet's public defaults, not Adam's ($0.9$, $0.999$, $10^{-8}$).
- A vertex with no due edge in an epoch has $g = 0$ but still moves by its momentum, as in Adam. A vertex that never has a due edge has $m_1 = m_2 = 0$ throughout and does not move ($0 / (0 + \epsilon) = 0$).
- **State:** $2nd$ floats ($8nd$ bytes), plus `grad` ($4nd$) in batch mode.

---

## 10. Random numbers

### 10.1 SplitMix64 finalizer [SM64]

With all arithmetic modulo $2^{64}$:
$$\text{mix64}(z):\quad z \leftarrow (z \oplus (z \gg 30)) \cdot \texttt{0xBF58476D1CE4E5B9};\quad z \leftarrow (z \oplus (z \gg 27)) \cdot \texttt{0x94D049BB133111EB};\quad \text{return } z \oplus (z \gg 31).$$
$$\Gamma = \texttt{0x9E3779B97F4A7C15}.$$
These are the constants and shifts of Vigna's `splitmix64.c`, whose `next()` is `x += Γ; return mix64(x)`.

### 10.2 Keyed, counter-based draws

$$K(\text{seed}) = \text{mix64}(\text{seed} + \Gamma),$$
$$\text{ctr}(e, q, s) = e \cdot 2^{44} + q \cdot 2^{8} + s, \qquad 0 \le e < 2^{20},\; 0 \le q < 2^{36},\; 0 \le s < 2^{8},$$
$$\text{draw64}(\text{seed}, c) = \text{mix64}\big(K(\text{seed}) + (c + 1)\,\Gamma\big),$$
$$\text{bounded}(u, n) = \big((u \gg 32) \cdot n\big) \gg 32 \quad \text{(64-bit product)}, \qquad 1 \le n < 2^{32}.$$

- **Reference equivalences** (for cross-checking against Vigna's code): $K(\text{seed})$ is the first output of `splitmix64.c` with `x = seed`. $\text{draw64}(\text{seed}, c)$ is the $(c + 1)$-th output of `splitmix64.c` with `x = K(seed)`.
- **Collision-freedom.** For a fixed seed, distinct $(e, q, s)$ within the ranges give distinct counters (disjoint bit fields). $c \mapsto K + (c + 1)\Gamma$ is a bijection modulo $2^{64}$ ($\Gamma$ is odd), and mix64 is a bijection. So **no two draws of one call share a 64-bit value**.
- **Limits enforced by V1 and V2:** $N \le 2^{20}$, nnz $< 2^{36}$ (hence $m < 2^{36}$), $n < 2^{32}$, $r \le 100$ (hence $n_{\text{neg}} \le 201 < 2^8$, §6.4).
- **Choice:**
  - the key is the prepared-edge position $q$ in both modes (the Design allows "head vertex or edge");
  - the seed is pre-mixed by $K$, so that seeds 0, 1, 2 give unrelated streams;
  - the bounded draw uses the **high** 32 bits of the 64-bit output, and the low 32 bits are unused.
- **Bounded draw** [LEM]: multiply-shift without the rejection step (**Design**). Its bias is below $n/2^{32}$ relative per value (about $2.3 \cdot 10^{-4}$ at $n = 10^6$), which is negligible for negative sampling.
- Draws depend only on integers. They are identical on every platform and compiler, independent of thread count and chunking, and usable as they are in a future CUDA kernel (**Design**).

### 10.3 Test vectors

Computed by a script that was cross-checked against an iterative implementation of `splitmix64.c`: $\text{draw64}(\text{seed}, c)$ equals the $(c + 1)$-th `next()` from `x = K(seed)`, for $c < 50$ and seeds $0, 1, 12345, 2^{64} - 1$.

Reference outputs of `splitmix64.c` with `x = 0`: `0xe220a8397b1dcdaf`, `0x6e789e6aa1b965f4`, `0x06c45d188009454f`. Also $\text{mix64}(0) = 0$ and $\text{mix64}(1) = \texttt{0x5692161d100b05e5}$.

| seed | $e$ | $q$ | $s$ | ctr (hex) | $K(\text{seed})$ (hex) | draw64 (hex) | high 32 bits (hex) | $n$ | bounded |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | `0x0000000000000000` | `0xe220a8397b1dcdaf` | `0xa706dd2f4d197e6f` | `0xa706dd2f` | 10 | 6 |
| 0 | 0 | 0 | 1 | `0x0000000000000001` | `0xe220a8397b1dcdaf` | `0xb382a305f4414f5e` | `0xb382a305` | 10 | 7 |
| 0 | 0 | 1 | 0 | `0x0000000000000100` | `0xe220a8397b1dcdaf` | `0xe3606a48a21a7608` | `0xe3606a48` | 10 | 8 |
| 0 | 1 | 0 | 0 | `0x0000100000000000` | `0xe220a8397b1dcdaf` | `0xa529d2b94c4a3984` | `0xa529d2b9` | 10 | 6 |
| 1 | 0 | 0 | 0 | `0x0000000000000000` | `0x910a2dec89025cc1` | `0x5e41ab087439611e` | `0x5e41ab08` | 10 | 3 |
| 0 | 499 | 123456 | 2 | `0x001f300001e24002` | `0xe220a8397b1dcdaf` | `0x4004413b4ad7b589` | `0x4004413b` | 200000 | 50012 |
| 42 | 7 | 5 | 3 | `0x0000700000000503` | `0xbdd732262feb6e95` | `0x3e932412ce8911da` | `0x3e932412` | 25000 | 6110 |
| 18446744073709551615 | 199 | 68719476735 | 255 | `0x000c7fffffffffff` | `0xe4d971771b652c20` | `0x2bfca6067f7b802b` | `0x2bfca606` | 4294967295 | 737977861 |
| 12345 | 1048575 | 987654321 | 17 | `0xfffff03ade68b111` | `0x22118258a9d111a0` | `0xd433e5594fc98951` | `0xd433e559` | 1000003 | 828919 |
| 0 | 0 | 0 | 0 | `0x0000000000000000` | `0xe220a8397b1dcdaf` | `0xa706dd2f4d197e6f` | `0xa706dd2f` | 1 | 0 |
| 7 | 3 | 11 | 0 | `0x0000300000000b00` | `0x63cbe1e459320dd7` | `0x5a9b400c15ad2d00` | `0x5a9b400c` | 7 | 2 |
| 123456789 | 250 | 3000000000 | 4 | `0x000fa0b2d05e0004` | `0x223c74d93deb7679` | `0x1d472682b1a2b5c5` | `0x1d472682` | 1150000 | 131521 |

The row with $q = 3{,}000{,}000{,}000 > 2^{31}$ and the row with $q = 2^{36} - 1$ exercise the wide counter fields.

### 10.4 Uniformity property

Bounded draws of $10^6$ consecutive counters, tallied into $n$ bins, with the $\chi^2$ statistic $\sum_b (\text{count}_b - 10^6/n)^2 / (10^6/n)$:

| Stream | $n$ | $\chi^2$ (exact, this stream) | df | threshold ($p = 10^{-6}$) |
|---|---|---|---|---|
| A: seed 0, $e = 3$, $q = 0 \dots 999{,}999$, $s = 0$ | 7 | 4.8001 | 6 | 38.26 |
| A | 10 | 5.7805 | 9 | 44.81 |
| A | 1000 | 900.7740 | 999 | 1226.05 |
| B: seed 1, $q = 0$, counters $e \cdot 2^{44} + s$ for the first $10^6$ pairs $(e, s)$ in lexicographic order ($s = 0 \dots 255$ fastest) | 7 | 2.5660 | 6 | 38.26 |
| B | 10 | 5.6129 | 9 | 44.81 |
| B | 1000 | 944.4360 | 999 | 1226.05 |

The streams are fixed, so a test may compare the statistic with these values (to $10^{-3}$) as well as with the threshold. Means of (high 32 bits)$/2^{32}$: A 0.499421, B 0.499855. Every bounded value lies in $[0, n)$, and $n = 1$ always gives 0.

---

## 11. The a/b curve fit

### 11.1 Target and grid

Target [UL-umap] `find_ab_params`; [UMAP §4.1 Definition 11]: with $x$ a distance,
$$\Psi(x) = \begin{cases} 1 & x < \text{min\_dist} \\ \exp\!\big(-(x - \text{min\_dist})/\text{spread}\big) & x \ge \text{min\_dist}, \end{cases} \qquad \text{model } \Phi(x; a, b) = \frac{1}{1 + a\,x^{2b}}.$$

Least squares over the grid, with no weights.

**Design over [UL]:** the grid is 300 points in $(0, 3\,\text{spread}]$, $x_i = 3\,\text{spread} \cdot i / 300$ for $i = 1, \dots, 300$. [UL] uses `np.linspace(0, spread * 3, 300)`, which includes $x = 0$ (a point where the residual is 0 for every $b > 0$, but where $\partial\Phi/\partial b$ involves $\log 0$). The two grids give parameters within $1.3 \cdot 10^{-4}$ relative of each other on the reference grid (§11.5).

### 11.2 Scale-free form

**Choice:** fit in the scale-free variable $z = x/\text{spread}$. With $\mu = \text{min\_dist}/\text{spread}$, $z_i = 3i/300$, and $\psi_i = 1$ if $z_i < \mu$, else $\exp(-(z_i - \mu))$, fit $\hat{\Phi}(z; \hat{a}, b) = 1/(1 + \hat{a}\, z^{2b})$, then return
$$b, \qquad a = \hat{a} \cdot \text{spread}^{-2b} = \hat{a}\,\exp(-2b \log \text{spread}).$$

- This is exact in real arithmetic, since $a\,x^{2b} = a\,\text{spread}^{2b} z^{2b}$. Only the rounding of the grid differs.
- It makes the fit depend on $\mu$ alone, so one start value works for every `spread`. On the $x$ grid from $(1, 1)$, convergence depended on `spread`: at `spread = 20` the fit failed from $\mu = 2.5$ on (716 iterations at $\mu = 2.5$, no convergence within 1,000 above), at other spreads from about $\mu = 2.9$ on.
- It gives an exact test invariant: $b(\text{spread}, \text{min\_dist}) = b(1, \mu)$ and $a(\text{spread}, \text{min\_dist}) \cdot \text{spread}^{2b} = a(1, \mu)$.

### 11.3 Domain

**Choice:** fitting requires $\mu = \text{min\_dist}/\text{spread} \le 2$ (V1); beyond it, pass $a$ and $b$.
- Measured: for $\mu \le 2$, the algorithm of §11.4 converges in at most 35 iterations, within $3 \cdot 10^{-8}$ relative of a tightly converged bounded reference solver.
- For $\mu \to 3$ the target becomes constant 1 on the grid, and the fit degenerates ($\hat{a} \to 0$, $b \to \infty$). At $\mu = 2.75$ it did not converge in 200 iterations. At $\mu = 2.5$, $b = 7.17$.
- [UL-umap] `UMAP._validate_parameters` is stricter (`min_dist > spread` raises "min_dist must be less than or equal to spread"). ACTIONet's defaults sit at $\mu = 1$.

### 11.4 Levenberg-Marquardt iteration [LM]

All in double. With $L_i = \log z_i$:

```text
FIT_AB(spread, min_dist):
    mu = min_dist / spread
    for i = 1..300: z_i = 3.0 * i / 300.0; L_i = log(z_i); psi_i = (z_i < mu) ? 1 : exp(-(z_i - mu))
    SSE(a, b)   = sum_i (f_i - psi_i)^2,  f_i = 1 / (1 + a * u_i),  u_i = exp(2 * b * L_i)
    (a, b) = (1, 1); lambda = 1e-3; S = SSE(a, b)                    // start as scipy curve_fit's default p0
    for it = 1 .. 200:
        r_i = f_i - psi_i
        Ja_i = -u_i * f_i^2;  Jb_i = -2 * a * u_i * L_i * f_i^2      // d f_i / d a, d f_i / d b
        A00 = sum Ja^2; A01 = sum Ja*Jb; A11 = sum Jb^2; g0 = sum Ja*r; g1 = sum Jb*r
        accepted = false
        while lambda <= 1e16:
            D00 = A00 * (1 + lambda); D11 = A11 * (1 + lambda)      // Marquardt: (J'J + lambda diag(J'J)) delta = -J'r
            det = D00 * D11 - A01^2
            if det > 0 and finite(det):
                da = (-g0 * D11 + g1 * A01) / det
                db = (-g1 * D00 + g0 * A01) / det
                (a', b') = (a + da, b + db)
                if a' > 0 and b' > 0 and finite(a', b') and SSE(a', b') < S:
                    accepted = true; break
            lambda = 10 * lambda
        if not accepted: break                                        // no decrease possible: converged
        dS = S - SSE(a', b'); (a, b) = (a', b'); S = SSE(a, b)
        lambda = max(lambda / 10, 1e-12)
        if (|da| <= 1e-12 * |a| and |db| <= 1e-12 * |b|) or dS <= 1e-15 * S: break
    return (a * exp(-2 * b * log(spread)), b)
```

- The iterate is always finite and positive, because every accepted step keeps $a, b > 0$. If the 200-iteration limit is reached, the current iterate is returned. This never happens for $\mu \le 2$.
- A Python prototype of exactly this iteration agrees with a tightly converged reference (scipy `least_squares`, `ftol = xtol = gtol = 1e-15`) to $\le 1.1 \cdot 10^{-8}$ relative on the grid of §11.5, and to $\le 2.7 \cdot 10^{-8}$ for every $\mu \in [0, 2]$ tested (0, $10^{-6}$, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2), at `spread` from 0.05 to 20.
- `scipy.optimize.curve_fit` (the PL.1 reference) is itself within $9.1 \cdot 10^{-6}$ relative of that optimum. The test tolerance is $10^{-3}$.

### 11.5 Reference values

Columns:
- "ref": `scipy.optimize.curve_fit(Φ, x, Ψ(x))` with no `p0`, on this spec's grid $x_i = 3\,\text{spread}\,i/300$ — the PL.1 reference.
- "optimum": tightly converged least squares on the same grid.
- "UL grid": `curve_fit` on umap-learn's `linspace(0, 3*spread, 300)`.

Tests compare the engine's fit with "ref" at `rtol = 1e-3`.

| spread | min_dist | $a$ (ref) | $b$ (ref) | $a$ (optimum) | $b$ (optimum) | $a$ (UL grid) | $b$ (UL grid) |
|---|---|---|---|---|---|---|---|
| 0.5 | 0.001 | 5.776289403 | 0.7925144939 | 5.776286431 | 0.7925140414 | 5.776298988 | 0.7925153077 |
| 0.5 | 0.01 | 5.720232040 | 0.8108760106 | 5.720229535 | 0.8108755442 | 5.720240829 | 0.8108767593 |
| 0.5 | 0.1 | 5.069329278 | 1.003010648 | 5.069329330 | 1.003010655 | 5.069309328 | 1.003005423 |
| 0.5 | 0.5 | 1.667715769 | 1.929298937 | 1.667716724 | 1.929293826 | 1.667716867 | 1.929240435 |
| 0.5 | 1.0 | 0.09567094608 | 3.891458008 | 0.09567181574 | 3.891442336 | 0.09568352025 | 3.891226529 |
| 1.0 | 0.001 | 1.929072367 | 0.7915037191 | 1.929073036 | 0.7915034171 | 1.929073395 | 0.7915045331 |
| 1.0 | 0.01 | 1.895604893 | 0.8006370414 | 1.895605394 | 0.8006368244 | 1.895605866 | 0.8006378440 |
| 1.0 | 0.1 | 1.576941905 | 0.8950619386 | 1.576942058 | 0.8950617804 | 1.576943461 | 0.8950608782 |
| 1.0 | 0.5 | 0.5830179846 | 1.334189043 | 0.5830177719 | 1.334189430 | 0.5830300208 | 1.334166992 |
| 1.0 | 1.0 | 0.1149662837 | 1.929295643 | 0.1149665942 | 1.929293816 | 0.1149756827 | 1.929237148 |
| 2.0 | 0.001 | 0.6449713154 | 0.7909983322 | 0.6449711077 | 0.7909984993 | 0.6449709311 | 0.7909991474 |
| 2.0 | 0.01 | 0.6353447874 | 0.7955520809 | 0.6353446284 | 0.7955522200 | 0.6353444077 | 0.7955528902 |
| 2.0 | 0.1 | 0.5446604888 | 0.8420551026 | 0.5446606782 | 0.8420550302 | 0.5446605406 | 0.8420554263 |
| 2.0 | 0.5 | 0.2588746466 | 1.057507392 | 0.2588747072 | 1.057507252 | 0.2588787411 | 1.057499700 |
| 2.0 | 1.0 | 0.09171081330 | 1.334188610 | 0.09171063741 | 1.334189435 | 0.09171550999 | 1.334166560 |

- ACTIONet's defaults (`spread = 1`, `min_dist = 1`; `run_actionet`'s `layout_spread` and `layout_min_dist`) are the row (1.0, 1.0).
- **umap-learn's well-known value** for `spread = 1`, `min_dist = 0.1` ($a \approx 1.577$, $b \approx 0.895$). Reproduced here by umap-learn's own recipe (UL grid, `curve_fit`, scipy 1.18.1): $a = 1.5769434606$, $b = 0.8950608782$. The test checks the engine's fit against this pair at `rtol = 1e-3` too; this spec's fit is within $1.2 \cdot 10^{-6}$ of it.
- Rows with equal $\mu$ share $b$, and $a \cdot \text{spread}^{2b}$. For example, (0.5, 0.5) and (1, 1): $b = 1.92929$; (1, 0.5) and (2, 1): $b = 1.33419$. This is the §11.2 invariant.
- For $\mu$ between the table's values, the fitted $b$ rises from 0.790 ($\mu = 0$) through 1.929 ($\mu = 1$) to 3.891 ($\mu = 2$).

---

## 12. Initialization and D9

### 12.1 Engine

- $Y[i][c]$ = `(float) init(i, c)` for $c < d$, round to nearest, read straight from the view (float32 or float64, any strides) into the float buffer. Float32 input is copied bit for bit. Columns $c \ge d$ are ignored.
- V5 requires finite values within float32 range. **Choice:** a finite double that overflows float32 is rejected rather than turned into $\pm\infty$.
- This pass is parallel over rows and deterministic.

### 12.2 No rescaling

[UL-umap] `simplicial_set_embedding` rescales every initial embedding to $[0, 10]$ per column: `10.0 * (embedding - min) / (max - min)`. After spectral or PCA initialization it also adds $N(0, 10^{-4})$ noise (`noisy_scale_coords`, `noise=0.0001`). For a user array with duplicate rows it adds noise of scale `0.001 * nndist`.

**Choice:** the engine does none of this. It uses `init` as given. ACTIONet's pipeline standardizes its initial coordinates with `scale` (column mean 0, sample standard deviation 1; `tools/scale.py`) before the layout. The scale of the initialization interacts with $a$, $b$ and `min_dist`, and the pipeline, not the engine, owns that choice. The Python wrapper's SVD initialization already standardizes (`layout.py`).

### 12.3 D9 (z-jitter), in the Python pipeline

**Why.** With a 3D initialization whose third column is constant, every $\Delta_z = 0$, so every term's z-component is 0 (§5.1: $h_c \propto \Delta_c$), and Adam and SGD never move z. The 3D layout would stay planar. A small seeded jitter breaks that symmetry.

**Rule** (`pipeline.py`, step 6 of `run_actionet`; **approved for the new engine only**):
- Applies when the resolved layout engine (§15.1) is `"actionet"` and `initial_coordinates.shape[1] < 3`, where `initial_coordinates` is the init matrix of step 5.
- Then, with the pipeline's `seed` and `n_obs` = `adata.n_obs`:
  ```python
  init_3d = scale(np.column_stack([adata.obsm[layout_2d_key], np.zeros(n_obs)]))   # z column is 0 after scale
  z = np.random.default_rng(seed % 2**64).normal(loc=0.0, scale=1e-4, size=n_obs)
  init_3d[:, 2] += z                                                                  # after scale: stays at 1e-4
  ```
- `scale` maps a zero-variance column to 0 (it divides by 1), so adding after `scale` keeps the jitter at standard deviation $10^{-4}$. The amplitude follows [UL-umap] `noisy_scale_coords` (`noise=0.0001`).
- **Choice:** `seed % 2**64` makes any Python integer a valid `default_rng` seed. Negative seeds map as the C++ side maps them (two's complement, §15.3).
- With `engine="uwot"` the z column stays 0, and uwot's output does not change.
- Reference draws, informative only. numpy does not promise that `Generator` streams stay the same across releases (NEP 19), so tests recompute the draws with the installed numpy rather than compare with this table (numpy 2.5.4):

| seed | first 5 values of `default_rng(seed % 2**64).normal(0, 1e-4, 5)` |
|---|---|
| 0 | 1.2573022109e-05, -1.3210486329e-05, 6.4042265044e-05, 1.0490011715e-05, -5.3566937316e-05 |
| 1 | 3.4558419206e-05, 8.2161814350e-05, 3.3043707618e-05, -1.3031572316e-04, 9.0535586667e-05 |
| -1 | 7.2133645708e-05, -9.7079616895e-05, 6.9226504857e-06, -2.9658368621e-05, -2.4826016880e-06 |

---

## 13. Threading, determinism and cancellation (`ExecutionPolicy`)

| Field | Use |
|---|---|
| `n_threads` | Threads of every parallel region, through `pol.resolved_threads()` (0 = all available, 1 = serial, more = cap). Inside an outer parallel region, regions run serially. |
| `deterministic` | Batch mode: no effect (always deterministic). In-place mode: forces one thread (§8.2). |
| `seed` | Ignored (**Choice**, §3.2): the seed is `params.seed`. |
| `cancel` | Explicit token. `layoutUmap` installs `CancellationScope(effective_token(pol))` at entry, so `cancellation_point()` sees the explicit token, or else the binding's ambient scope. |
| `verbose` | ANDed with `params.verbose` (§3.7). |
| `memory_budget_bytes`, `min_parallel_work` | Ignored. |
| `backend` | Must be `Cpu` (the only value). |

- **Parallel regions** use `parallel_for_safe` only (`core/parallel.hpp`): the preparation passes 1 to 3, the init copy, passes A and B of every epoch, and the in-place epoch. No exception escapes an OpenMP region. The first exception in a body (for example V5's `std::invalid_argument`) stops the region's remaining iterations and is rethrown after the region ("Execution policy and parallel safety", `DECISIONS.md`).
- **Cancellation:**
  - `cancellation_point()` at the start of each epoch, plus the polling inside `parallel_for_safe`;
  - the token's poll runs only on its owner thread, at most every 200 ms for the binding's token;
  - `Cancelled` surfaces as `KeyboardInterrupt` in Python through `interruptible()`;
  - latency is bounded by one epoch plus the poll interval.
- **Determinism guarantees:**
  - Batch mode: `out` bitwise identical for every `n_threads` and schedule, on one build and machine (§7.4).
  - In-place mode: bitwise identical only on one thread.
  - The random stream (§10) is identical on every platform.
  - Coordinates across platforms or builds are T2 (libm `exp2f`/`log2f`/`powf` and fused multiply-add differ). The cross-platform goldens are T2 (parent plan PL.6).
  - The prepared edges (§4) are identical for CSR and CSC input of the same canonical matrix, for float32 and float64 values of the same (float32-representable) weights, and for int32, int64 and uint64 indices. So is `out`.

---

## 14. Memory and complexity

Let $m$ be the kept edges, nnz the stored entries, $n$ the vertices, $d$ the dimensions. All buffers are owned by the engine; the caller's graph, init and output are not counted.

| Buffer | Bytes | Lifetime |
|---|---|---|
| Edge records | $16m$ | whole call |
| Row offsets (uint64) | $8(n + 1)$ | whole call |
| CSC-to-CSR copy (CSC input only) | $8\,\text{nnz} + 4(n+1)$ (float32 values, int32 indices) up to $16\,\text{nnz} + 8(n+1)$ (float64, int64) | preparation only |
| $Y$ | $4nd$ | epochs |
| `grad` (batch) | $4nd$ | epochs |
| Adam $m_1$, $m_2$ (batch, Adam) | $8nd$ | epochs |

- Per-vertex bytes in the epoch phase: $16d + 8$ (batch, Adam), $8d + 8$ (batch, SGD), $4d + 8$ (in place).
- Peak:
  $$M_{\text{peak}} = 16m + 8(n+1) + \max\big(C_{\text{csc}},\; c_d\, n d\big), \qquad c_d \in \{16, 8, 4\},$$
  with $C_{\text{csc}}$ the conversion copy (0 for CSR input).
- Example (illustrative sizes): $n = 200{,}000$, $m = 10^7$, $d = 3$, batch Adam, CSR input: $160 + 1.6 + 9.6 \approx 171$ MB. The P0 baseline of the uwot path was 12.0 GB dRSS at 200k cells.
- **Time:**
  - Per epoch: $O(m)$ to test due edges, $O(n d)$ for pass B, and $O\big(\sum_{q \in D_e} (1 + n_{\text{neg}})\, d\big)$ for the terms.
  - Over the run: $O\big(N(m + nd) + (1 + r)\, d \sum_q \lfloor N/\varepsilon_q \rfloor\big)$, with $\sum_q \lfloor N/\varepsilon_q\rfloor \le N \sum_q w_q / w_{\max}$.
  - Preparation: $O(\text{nnz} + n)$, parallel.
  - Curve fit: $O(300 \times \text{iterations})$.
- No 32-bit edge limit: offsets and positions are uint64, and counters hold $q < 2^{36}$.

---

## 15. Python surface (PL.4)

### 15.1 Engine selection (PL.2, restated for completeness)

- `layout_network(..., engine=None)` resolves the engine on every call: the argument, then `ACTIONET_LAYOUT_ENGINE`, then `"uwot"` (or `"actionet"` in a build without uwot).
- Names are compared after `.strip().lower()`. An unknown name raises `ValueError` listing the valid ones. `"uwot"` in a build without uwot raises `ValueError`.
- `run_actionet(..., layout_engine=None)` resolves it once with the same function and passes it to both layout steps and to D9.

### 15.2 Rules for `engine="actionet"` (`_layout_actionet.py`)

- **Shared checks first:** the argument checks common to both engines (method string, `rng_type` type and values, `initial_coords` shape, `n_components` columns) run as today, before the engine-specific rules.
- **Methods:**
  - `"umap"`, `"tumap"` and `"largevis"` map to `UmapMethod`.
  - `"leopold"` and `"leopold2"` raise `ValueError` naming `engine="uwot"` as the engine that supports them.
  - Any other value raises `ValueError`, as today.
- **`opt_method`:** `"adam"` or `"sgd"` maps to `UmapOptimizer`. Any other value raises `ValueError`.
- **uwot-only arguments** are ignored. **One** `UserWarning` per call (`stacklevel=2`) lists every one that is set to a non-default value:
  - `pcg_rand` is not `True`;
  - `rng_type` is not `None`. The shared check already rejects `""` and unknown names, as today. The Perturb-seq pipeline maps its default `""` to `None` before the call (`secondary_analysis.py:402`, `rng_type=args.umap_rng_type or None`), so its defaults do not warn;
  - `grain_size != 1`;
  - `ai is not None`;
  - `aj is not None`.

  With this engine, `ai` and `aj` are not coerced or length-checked.
- **C++ validation:** all other values go to the engine unchanged. Its `std::invalid_argument` surfaces as `ValueError`.

### 15.3 Binding `wp_layout_umap.cpp` (always compiled)

- **Signature:** `_core.layout_umap(G, initial_coords, method, n_components, spread, min_dist, a, b, n_epochs, learning_rate, repulsion_strength, negative_sample_rate, approx_pow, batch, opt_method, alpha, beta1, beta2, eps, seed, thread_no, verbose)`. It returns `(coords, resolved)`:
  - `coords`: a float64 C-order `(n, n_components)` array;
  - `resolved`: a dict with the keys `a`, `b`, `n_epochs` and `alpha` from `resolveUmapLayout`.
- **With the GIL held:**
  1. `held_sparse(G, "G")`. It views f32/f64 and i32/i64 with no copy, and canonicalizes non-canonical input.
  2. `held_dense_any(init, "initial_coords")`, where the wrapper passes `initial_coords[:, :n_components]`, a numpy view.
  3. Build `UmapLayoutParams`. `seed` arrives as `int64` and is stored as `static_cast<std::uint64_t>` (two's complement).
  4. `resolveUmapLayout` (ValueError on invalid input).
  5. Allocate the output array and a writable `DenseView` of it.
- **Compute:** `interruptible(make_policy(thread_no, verbose), [&](const ExecutionPolicy& pol) { layoutUmap(graph, init, out, params, pol); })`. This follows the pattern of `wp_network.cpp:65-76`.
- **Choice:** `held_dense_any`, not `held_dense` as the parent plan's PL.4 says. `held_dense` materializes float32 or strided input into a float64 copy, while `held_dense_any` keeps the dtype and strides, so float32 init is read straight into the engine's float buffer (**Design**, "Memory"). For float64 input the two are equivalent.

### 15.4 Outputs and the parameter record

- `obsm[key_added]`: the returned float64 `(n_obs, n_components)` C-contiguous array, the same key and dtype as the uwot path.
- `uns[f"{key_added}_params"]`: a dict of scalars, written in the same `persist_updates` call as the coordinates. Keys and values:
  - `engine`: `"actionet"`;
  - `method`, `opt_method`: str;
  - `n_components`, `n_epochs` (resolved), `seed`: int;
  - `spread`, `min_dist`, `a`, `b` (resolved: fitted or given; 1.0 for tumap), `learning_rate`, `repulsion_strength`, `negative_sample_rate`, `alpha` (the resolved $\alpha_0$), `beta1`, `beta2`, `eps`: float;
  - `approx_pow`, `batch`: bool.
  
  **Choice:** for `largevis`, `a` and `b` are omitted, because they do not apply and `None` does not round-trip in `uns`. PL.2 uses the same key set on the uwot path, so that records of the two engines can be compared key by key.
- With `verbose=False`, nothing reaches stdout or stderr. With `verbose=True`, the wrapper's own lines (e.g. "Computing initial coordinates ...") keep going to stdout, and the engine's go to stderr.

---

## 16. Test obligations

### 16.1 C++ (`src/libactionet/tests/test_umap_layout.cpp`, registered with `test_common.hpp` as in `tests/CMakeLists.txt:58-60`)

| ID | Obligation | Sections |
|---|---|---|
| T1 | Curve fit matches every "ref" row of §11.5 at `rtol = 1e-3`, and umap-learn's value for (1, 0.1) at `rtol = 1e-3`. Scale invariance of §11.2 holds to $10^{-9}$. $\mu \le 2$ converges; `min_dist > 2*spread` with $a = b = 0$ raises `invalid_argument`. | §11 |
| T2 | For each method and for `approx_pow` true and false: the unclipped term $\kappa(s)\Delta$ matches the central difference (in double, $h = 10^{-4}$) of $-\ell(\lVert y_i - y_t\rVert^2)$ w.r.t. $y_i$, for $s \in \{0.01, 0.3, 1, 2.5, 10, 100\}$ and random directions, at `rtol = 1e-4` (umap with $\varepsilon = 0$ against the closed form; tumap and largevis also with their real $\varepsilon$). Also $\kappa_{\text{rep}}(s;\varepsilon)\cdot(\varepsilon + s)/s = \kappa_{\text{rep}}(s; 0)$ to float precision. $s = 0$ gives 0. The clip maps NaN to 0 and $\pm\infty$ to $\pm 4$. | §5 |
| T3 | FD-E and FD-S of §7.3 (batch scaling, Propositions B1 and B2). | §7.2-7.3 |
| T4 | For random $\varepsilon \in [1, N]$, $N \in [1, 800]$ and $r \in \{0.25, 0.5, 1, 3, 5, 7.3, 100\}$, running the schedule step over $N$ epochs: the sample count is within 1 of $\lfloor N/\varepsilon\rfloor$; each due epoch is within 1 of $\lceil k\varepsilon\rceil$; the negative total is within 1 of $\max(0, \lfloor t_{\text{last}}/\text{epn}\rfloor - 1)$; every $n_{\text{neg}} \le 2r + 2$. Example: $\varepsilon = 1$, $r = 3$, $N = 10$ gives 10 samples and 28 negatives (per sample 1, then 3). | §6.3-6.4 |
| T5 | RNG: every row of §10.3; `splitmix64.c` equivalences; the $\chi^2$ values of §10.4 (to $10^{-3}$) and their thresholds; bounded values in $[0, n)$. | §10 |
| T6 | Edge preparation equals a brute-force reference (serial, in double, straight from §4) on random graphs with empty rows, fully pruned rows, self loops, explicit zeros and implicit ones; float32 and float64 values; int32, int64 and uint64 indices; CSR and CSC. Errors: negative, NaN or infinite weights; column index out of range (including negative); bad `indptr`. All are `invalid_argument`. | §4, §3.4 |
| T7 | Batch output bitwise equal (`memcmp`) at 1, 2, 4 and 8 threads, for each method and optimizer. Equal for CSR and CSC input, and for float32 and float64 weights. In-place mode with `deterministic = true` is bitwise equal across `n_threads`. | §7.4, §8.2, §13 |
| T8 | Cancellation: a pre-cancelled token throws `Cancelled` and leaves `out` unchanged. A token requested from another thread during a long run throws within one epoch plus 100 ms. An exception thrown in the parallel body (an out-of-range index found in pass 1) surfaces after the region as `invalid_argument`. | §13, §3.5 |
| T9 | The offset helper on synthetic row counts summing above $2^{32}$ (e.g. three rows of $2^{31} + 5$) gives exact uint64 offsets. Counter packing with $q \ge 2^{32}$ matches §10.3. | §4.4, §10.2 |
| T10 | Each V1 to V4 violation throws `invalid_argument` before any work, and `out` is unchanged: every parameter range; non-square G; init rows or columns; out dtype, shape, writability, element-distinctness and overlap with init. | §3.4 |
| T11 | Optimizer units: SGD and Adam steps against hand-computed values; at $\tau = 1$ Adam's step is $\alpha_e\, g/(|g| + \epsilon)$; $\beta = 0$ edge cases; `alpha < 0` uses `learning_rate`; `alpha == 0` raises. | §9 |
| T12 | With `verbose = false` (either switch), nothing is written to stdout or stderr. With both true, all output is on stderr and there are at most 11 lines. | §3.7 |
| T13 | Output contract: isolated vertices keep `(double)(float) init`; $n = 0$; $n = 1$; $m = 0$; $d = 1$; init with extra columns (ignored, and not validated); strided and negative-stride init and out; all outputs finite. | §3.5, §12.1 |

### 16.2 Python (`tests/test_layout_network.py`, parametrized by engine where the behavior is shared)

| ID | Obligation | Sections |
|---|---|---|
| P1 | The three methods run with both engines and give finite float64 `(n, d)` output under `key_added`. | §15.4 |
| P2 | An invalid method raises `ValueError`; with `engine="actionet"`, `leopold` and `leopold2` do too. | §15.2 |
| P3 | With `engine="actionet"`, each uwot-only argument at a non-default value produces the single warning and does not change the output. The defaults, and the Perturb-seq call's arguments (`grain_size=1`, `rng_type=None`, `batch`, `opt_method`), do not warn. | §15.2 |
| P4 | Batch output identical at `n_threads` 1 and 4 (`engine="actionet"`). | §7.4 |
| P5 | float32 weights, int64 indices, and strided or C-order init give the same output as float64, int32 and F-order. | §13, §15.3 |
| P6 | Ctrl-C interrupts a long layout (`tests/test_parallel_safety.py`'s `_interrupt_latency`). | §13 |
| P7 | Inputs unchanged after the call (`tests/test_const_inputs.py`'s `_call_and_check`). | §3.6 |
| P8 | `verbose=False` prints nothing (capture both streams, including C-level stderr). | §3.7 |
| P9 | `uns[f"{key_added}_params"]` has the keys of §15.4, with resolved `a`, `b`, `n_epochs` and `alpha` equal to `resolveUmapLayout`'s. | §15.4 |
| P10 | D9: with `ACTIONET_LAYOUT_ENGINE=actionet` and a two-column `layout_init_key`, the z column of the 3D init equals `default_rng(seed % 2**64).normal(0, 1e-4, n_obs)`, recomputed in the test; with uwot it is 0. | §12.3 |
| P11 | `tests/backed/test_run_actionet_persist.py` passes with `ACTIONET_LAYOUT_ENGINE=actionet`: backed and in-memory runs are equal at one thread. | §13 |

---

## 17. Parameter table (`layout_network`)

"Ignored, warns" means: accepted, no effect, one `UserWarning` when not at its default (§15.2).

| Parameter | Default | Valid values | `engine="uwot"` | `engine="actionet"` |
|---|---|---|---|---|
| `engine` (new, PL.2) | `None` | `None`, `"uwot"`, `"actionet"` | selects | selects |
| `network_key` | `"actionet"` | key of `obsp` | used | used |
| `initial_coords` | `None` | `None`, `obsm` key, array $(n, \ge d)$ | used | used (first $d$ columns) |
| `layer` | `None` | layer name | used (SVD init) | used (SVD init) |
| `method` | `"umap"` | uwot: `umap`, `tumap`, `largevis`, `leopold`, `leopold2`; actionet: `umap`, `tumap`, `largevis` | used | `leopold*` raise `ValueError` |
| `n_components` | `2` | $\ge 1$ (2 or 3 in practice) | used | used |
| `spread` | `1.0` | $> 0$ | used | used |
| `min_dist` | `1.0` | $\ge 0$; $\le 2\,$`spread` when fitting | used | used |
| `n_epochs` | `0` | 0 (auto: 500 if $n \le 10^4$, else 200) or $1 \dots 2^{20}$ | used | used |
| `learning_rate` | `1.0` | $> 0$ | used | used |
| `repulsion_strength` | `1.0` | $\ge 0$ | used | used ($\gamma$) |
| `negative_sample_rate` | `3.0` | $> 0$; actionet: $\le 100$ | used | used |
| `approx_pow` | `True` | bool | used | used (`umap` only; see §5.5) |
| `pcg_rand` | `True` | bool | used | ignored, warns |
| `rng_type` | `None` | `None`, `"pcg"`, `"tausworthe"`, `"deterministic"` | used | ignored, warns when not `None` |
| `batch` | `True` | bool | used | used |
| `grain_size` | `1` | int | used | ignored, warns |
| `a`, `b` | `0.0`, `0.0` | both 0 (fit) or both $> 0$ | used | used (strict rule, §3.2) |
| `opt_method` | `"adam"` | `"adam"`, `"sgd"` | used | used (batch mode only) |
| `alpha` | `-1.0` | $< 0$ (use `learning_rate`) or $> 0$ | used | used (§9.1) |
| `beta1` | `0.5` | $[0, 1)$ | used | used |
| `beta2` | `0.9` | $[0, 1)$ | used | used |
| `eps` | `1e-7` | $> 0$ | used | used |
| `ai`, `aj` | `None` | arrays of length $n$ | used (leopold) | ignored, warns |
| `seed` | `0` | int in $[-2^{63}, 2^{63})$ | used | used (§10) |
| `n_threads` | `0` | $\ge 0$ | used | used (§13) |
| `verbose` | `True` | bool | used | used (§3.7) |
| `key_added` | `"X_umap"` | str | used | used |
| `inplace` | `True` | bool | used | used |

---

## 18. Reviewer sign-off

- **Reviewer:**
- **Date:**
- **Verdict:**
- **Notes:**

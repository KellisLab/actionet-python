# PL spec: technical review (PL.1)

**Spec reviewed:** `PL_umap_layout_spec.md` at commit `63ee035` (draft).
**Date:** 2026-12-31.
**Reviewer role:** technical spec reviewer, clean room.
**Verdict:** **ready with changes.** No blocking findings. The mathematics, constants, RNG, schedule and curve fit are correct and reproduce numerically. The changes below are contract gaps, mostly at the Python surface, plus tolerance and seam fixes in the tests. An implementer working from the spec alone would otherwise turn them into bugs.

## 0. Provenance of this review

- **Not read:** any file in the off-limits list of the coordinator's brief (uwot, pcg, the scope files in `src/visualization/` and `include/visualization/`, `_EXCLUDE/`, `wp_layout_uwot.cpp`), any git history, and uwot or umappp in any form. Greps over libactionet ran on a file list built *before* the grep, with every scope path removed (`find ... | grep -v <scope>` into a file list, then `xargs grep`). No scope file was opened, even with filtered output.
- **Sources consulted:**
  - the UMAP paper (ar5iv HTML, Algorithm 5, Definition 10, §3.2);
  - umap-learn `release-0.5.7` `umap/layouts.py` (web summary with quoted lines);
  - LargeVis `Linux/LargeVis.cpp` (web summary with quoted lines);
  - the Adam paper (arXiv PDF v9, Algorithm 1 text extracted locally);
  - ACTIONet's own files: `core/{execution_policy,parallel,views,views_arma,checks}.hpp`, `kernels/sparse_kernels.{hpp,cpp}` (overlap, `check_sparse_input`, `other_format`), `network/network_measures.cpp`, `network/neighbor_graph.{hpp,cpp}`, `network/build_network*.{hpp,cpp}` (greps), `libactionet_config.hpp`, `bindings/{wp_utils.h,wp_network.cpp}`, `visualization/{layout.py,_layout_actionet.py}`, `pipeline.py`, `tools/scale.py`, the DECISIONS sections named in the brief, and the Perturb-seq call site.
- **Scripts and outputs:** `/private/tmp/claude-501/s/893874695028/scratchpad/techreview/` (`rng.py`, `chi2.py`, `fit.py`, `grad.py`, `sched.py`, `proto.py`).
- **Process gap:** the parent plan's role table assigns the spec reviewer a read of uwot, to check the spec for leakage (`PL_umap_layout.md`, "Roles": "Spec reviewer | Yes. It compares the spec with uwot and the glue"). This review was clean by instruction, so **no one has yet compared the spec with uwot.** See S4.

## 1. What was verified and needs no change

| Item | Check | Result |
|---|---|---|
| §5.2-5.4 gradients | κ = −2ℓ′ for every method, derived by hand; central differences in double for s ∈ {0.01, 0.3, 1, 2.5, 10, 100}, including umap's regularized repulsion by numerical integration | all agree, worst relative error 9.0e-7 |
| §5.6 ε identity | κ_rep(s; ε)(ε + s)/s = κ_rep(s; 0) | exact to 1e-16 |
| Constants vs [UL-lay] 0.5.7 | attraction `-2ab d²^(b-1)/(a d²^b + 1)`; repulsion `2γb/((0.001 + d²)(a d²^b + 1))`; `grad_coeff = 0` at d² = 0; `elif j == k: continue`; `grad_d = 0` when the repulsive coefficient is not > 0 (not 4.0); clip ±4; `move_other` moves the tail, negatives never move; schedule lines; `alpha = initial_alpha * (1 - n/n_epochs)` | match §5, §6 and §8 |
| Constants vs [LV-code] | edge `g = -2/(1+f)`, negative `g = 2γ/(1+f)/(0.1+f)`, `grad_clip = 5.0`, γ default 7, degree^0.75 table, draw equal to the tail skipped, tail and negatives move | match §5.4 |
| §5.5 approx_pow | float32 `exp2(b·log2 s)` against exact, s ∈ [1e-8, 1e8], b ∈ {0.79, 1.93, 3.89, 4} | max relative error 7.0e-6 (< 1e-5 as stated); ≤ 9e-7 on the FD-E range s ∈ [0.25, 9] |
| §6.2, §6.6 epoch mapping | spec epoch e ≡ [UL] epoch n = e + 1: same due test, same negative count, rate α0(1 − e/N) | correct. [UL]'s `int()` of x ∈ (−1, 0] is 0, so the spec's clamp is equivalent |
| §6.4 bound | exact arithmetic: n_neg < r(1 + 1/ε) + 1 ≤ 2r + 1 | correct |
| §6.4 float claims, T4 | float32 replay of SCHEDULE_STEP, 7 values of r × 40 values of N ≤ 800 × 200 edges | sample counts exact; due epochs within 1; negative totals within 1 (with epn as float or exact); every n_neg ≤ 2r + 2; example ε = 1, r = 3, N = 10 gives 10 samples and 28 negatives |
| §7.2 B1, B2 | proofs checked | correct. ACTIONet graphs are exactly symmetric with no diagonal (`assembleGraph`, `neighbor_graph.hpp`: "Symmetric CSR graph (sorted, without diagonal)"; both directions get the same float), so B2 applies to every pipeline graph |
| §7.4 determinism | driver, preparation (max reduction, integer prefix sum), `other_format` (counting transpose, identical output for any task count), passes A and B, RNG keying | sound. No thread-count dependence found |
| §9.3 Adam | against Algorithm 1 text: m ← β1 m + (1−β1) g; v ← β2 v + (1−β2) g²; m̂ = m/(1−β1^t); v̂ = v/(1−β2^t); θ ← θ − α m̂/(√v̂ + ε); β ∈ [0, 1); defaults 0.001/0.9/0.999/1e-8 | §9.3 is exactly Algorithm 1 applied to the loss −g (ε outside the root, t = e + 1). The decaying rate is α, as stated |
| §10 RNG | SplitMix64 and the counter packing re-implemented in Python | all 12 rows of §10.3, `splitmix64.c` outputs, mix64(0), mix64(1) and both equivalences (c < 50, 4 seeds) reproduce exactly. χ² of §10.4 reproduce to 4 decimals (4.8001, 5.7805, 900.7740, 2.5660, 5.6129, 944.4360), as do both means |
| §10 extra | epoch stream (fixed q and s, all 2^20 epochs, stride 2^44·Γ); q stream (stride 256·Γ); χ² at n ∈ {2, 7, 1000, 65536}; lag 1/2/16 correlations; per-bit balance; consecutive-pair χ² (4096 cells) | no structure: p from 0.32 to 0.97, correlations within 1.1 standard errors |
| §11 LM fit | §11.4 implemented line for line | reproduces the "optimum" column to ≤ 1.1e-8, "ref" to ≤ 9.1e-6, at most 35 iterations. scipy `curve_fit` reproduces the "ref" and "UL grid" columns to ≤ 4e-10. umap-learn's (1, 0.1) value 1.5769434606 / 0.8950608782 reproduces. μ = 2.25 and 2.5 converge in 56 and 109 iterations; μ = 2.75 hits the 200 limit |
| §12.3 D9 | `default_rng(seed % 2**64).normal(0, 1e-4, 5)` with numpy 2.5.4 | all three rows reproduce |
| §3.2 defaults | against `layout.py:49-81` | all match |

## 2. Findings

Ordered by severity. There are no blocking findings. S = should fix, N = nit.

### S1. The Python surface cannot be implemented without editing `layout.py`, which PL.4 does not own (§0 Targets, §15.2-15.4, plan "File ownership")

- **Problem.** Three requirements depend on code in `layout.py`, the shared wrapper. Yet the spec's targets, and the plan's PL.4 row, list only `_layout_actionet.py`, the binding and `pipeline.py`:
  1. `layout.py:261` runs `initial_coords = np.ascontiguousarray(initial_coords, dtype=np.float64)` for both engines, before the dispatch. A float32 init, or a wide strided init (the Perturb-seq call passes every column of `archetype_footprint`), is therefore copied to float64 before `_layout_actionet` sees it. §15.3's `held_dense_any` rationale ("float32 init is read straight into the engine's float buffer") and the Design's "init is read straight into the float buffer" do not hold. P5 becomes trivially true for the init, because Python has already normalized it.
  2. `compute_layout` returns one array (stub docstring, and `coords = _layout_actionet.compute_layout(...)` at `layout.py:294`). The binding returns `(coords, resolved)`, and the record must use the resolved values (§15.4, P9). The record is built in `layout.py:319-347`, with the caller's raw `n_epochs`, `a`, `b` and `alpha`.
  3. The `rng_type` check lives inside `if engine == "uwot":` (`layout.py:169-179`). See S3.
- **Proposed change.** Add `layout.py` to PL.4's targets (spec header and the plan's "File ownership"), limited to:
  - (a) moving the float64 C-order conversion into the uwot branch. This is T0 for uwot: it is the same call, on the same array;
  - (b) `compute_layout` returning `(coords, resolved: dict)`, merged into the record as S2 defines;
  - (c) the `rng_type` check of S3.

  State in §15.3 that the array passed to the binding is `initial_coords[:, :n_components]` of the caller's array, in its own dtype, with no copy.

### S2. The `uns` record of §15.4 contradicts the record PL.2 already writes

- **Problem.** PL.2's record (`layout.py:319-343`) has the keys `engine`, `network_key`, `initial_coords`, `method`, `n_components`, `spread`, `min_dist`, `n_epochs`, `learning_rate`, `repulsion_strength`, `negative_sample_rate`, `approx_pow`, `batch`, `a`, `b`, `opt_method`, `alpha`, `beta1`, `beta2`, `eps` and `seed`, plus `pcg_rand`, `rng_type` and `grain_size` for uwot. Values are the caller's raw arguments (`n_epochs=0`, `a=b=0`, `alpha=-1`), and `a` and `b` are written for every method. §15.4 has a different key set: no `network_key` or `initial_coords`, resolved values under the same names, and `a`/`b` omitted for largevis. It still claims that "PL.2 uses the same key set on the uwot path, so that records of the two engines can be compared key by key". Under the same key, one engine would then record the raw argument and the other the resolved value: `n_epochs` is 0 for uwot and 500 for actionet.
- **Proposed change.** Both engines keep PL.2's raw keys exactly as they are. The actionet engine adds `resolved_n_epochs`, `resolved_alpha` and, except for largevis, `resolved_a` and `resolved_b`, from `resolveUmapLayout`. The "omitted for largevis" rule then applies only to the `resolved_*` keys; the raw `a = b = 0.0` floats round-trip fine. P9 then checks the `resolved_*` keys. Drop the "same key set" sentence, or restate it as "the raw keys are the same for both engines".

### S3. §15.2's "shared checks" do not exist for `rng_type`, and the check order is stated wrongly

- **Problem.** §15.2 says "the argument checks common to both engines (method string, `rng_type` type and values, `initial_coords` shape, `n_components` columns) run as today, before the engine-specific rules", and "The shared check already rejects `""` and unknown names". In PL.2's `layout.py`:
  - only the `method` check is shared;
  - the `rng_type` type and value check is uwot-only;
  - `check_arguments` runs before the `initial_coords` shape checks, not after them.

  An implementer who relies on the stated shared check would accept `rng_type=""`, or `rng_type=3`, with a warning or silently.
- **Proposed change.** Say that `_layout_actionet.check_arguments` applies the uwot branch's `rng_type` rules itself, with the same messages: `TypeError` for a non-string, `ValueError` for `""` and unknown names after `.strip().lower()`. It warns only for valid non-`None` values. Alternatively, S1(c) moves the `rng_type` check above the engine branch, with unchanged messages (T0 for uwot). State the actual order: method check, engine checks and warnings, then the `initial_coords` checks.

### S4. Provenance lists are out of date, the implementer's whitelist is too narrow, and the spec-vs-uwot leakage check is unassigned (§1.1, §1.4)

- **Problem.**
  - §1.1 and §1.4 list `src/actionet/bindings/wp_visualization.cpp` but not `wp_layout_uwot.cpp`. After PL.2 the uwot binding lives in `wp_layout_uwot.cpp`: the plan's sparse patterns exclude it, and so does this review's brief. Pre-PL.2 revisions of `wp_visualization.cpp` still contain the uwot binding (plan: "moves from `wp_visualization.cpp:37-79,94-106`"), but §1.1 does not say that this file's history is off limits.
  - §1.4 is a whitelist ("work only from ... these ACTIONet files"). It omits files the implementer must edit or run under the plan's File ownership and §16: `_core.cpp`, the parent `CMakeLists.txt`, `src/libactionet/CMakeLists.txt` and `tests/CMakeLists.txt`, `tests/test_common.hpp`, `include/libactionet.hpp`, `wp_utils.cpp` (`held_sparse`, `held_dense_any`), `tests/test_parallel_safety.py`, `tests/test_const_inputs.py` and `tests/backed/test_run_actionet_persist.py`.
  - The plan gives the spec reviewer the leakage read of uwot. This review did not do it.
- **Proposed change.**
  - Add `src/actionet/bindings/wp_layout_uwot.cpp` to §1.1.
  - Add the history of `wp_visualization.cpp` before the PL.2 split to the history prohibition. The file itself can be read once the split has landed.
  - Replace §1.4's whitelist with "any file present in the clean-room clone; the clone's sparse patterns and §1.1 are the firewall".
  - Decide who checks the spec against uwot before §18 is signed: a separate uwot-reading reviewer, or an amended role table that leaves leakage to the PL.5 independence scan alone.

### S5. Q1: the batch and in-place modes apply different attraction balances, and "factor 1 is the paper's gradient" is overstated (§7.2, §8, Q1)

- **Problem.**
  - On a symmetric graph, the spec's in-place mode moves the head and the tail of every due entry, as [UL] does. Each endpoint then receives 2 attractions against r repulsions per due undirected edge. Batch mode with factor 1 applies 1 against r. The two modes of one engine therefore converge to different balances for the same parameters.
  - §7.2 keeps factor 1 "because it is the gradient of the paper's objective". The objective does not fix the ratio. Summing the cross entropy over ordered rather than unordered pairs scales both parts by 2. The negative-sampling estimate of the repulsive part carries a free weight (r and γ) that no normalization pins down.
  - The sources split. The paper's Algorithm 5 updates only y_a ("y_a ← y_a + α·∇(log(Φ))(y_a, y_b)", ar5iv §4.1); applied to both orientations, that is factor 1. umap-learn's `move_other=True` is factor 2.
  - Under Adam the choice is nearly a reparametrization: factor 2 with γ gives twice the gradient of factor 1 with γ/2, and Adam is invariant to the scale of g up to ε.
  - A toy check (`proto.py`: 4 Gaussian blobs, n = 1200, a fuzzy 15-NN graph, spec defaults, batch Adam, N = 500) gave neighbour preservation 0.153 against 0.137 and cluster separation 6.3 against 7.3, for factors 1 and 2. In-place SGD gave 0.137, like factor 2. The effect is real but modest, so the choice is empirical.
- **Proposed change.**
  - Set `kBatchAttractionScale = 2` by default. This is the balance of [UL] and of the spec's own in-place mode, under which the default a, b, r and γ were tuned.
  - Make PL.5 run both values on every dataset (one extra configuration) and keep the better one.
  - Rewrite the §7.2 paragraph with the points above.
  - Write FD-S as `grad_att = kBatchAttractionScale · (−∇L_att)`.
  - Add one sentence to §8 comparing the two modes' balance.

### S6. Parameters that are valid doubles but degenerate floats produce non-finite coordinates (§3.2, §3.4 V1, §3.5)

- **Problem.** V1 checks ranges in double. The engine then rounds to float.
  - `eps` in (0, ~1.4e-45) gives ε_f = 0. A vertex that is never due has m1 = m2 = 0, so its step is 0/(0 + 0) = NaN. This violates §3.5 ("Every value is finite").
  - `alpha` or `learning_rate` above FLT_MAX gives α_e = inf. With SGD, inf · 0 = NaN for any vertex with g = 0.
  - `negative_sample_rate` below FLT_MIN gives r_f = 0 or a subnormal. Then epn = inf and next_n picks up NaN: harmless, but unintended.
- **Proposed change.** In V1, require `FLT_MIN <= eps <= 1` (or `(float)eps` normal and positive); `alpha` and `learning_rate` at most `FLT_MAX`, or a sane cap such as 1e6; and `negative_sample_rate >= 1e-6` (any bound that keeps epn ≤ N·1e6 finite). Add these to T10.

### S7. The final write of `out` must not be cancellable (§3.5, §6.7)

- **Problem.** §3.5 promises that `out` is untouched if any exception, `Cancelled` included, is thrown. §6.7 ends with `out(i, c) = double(Y[i][c])`, and §13 says every parallel region uses `parallel_for_safe`. Written that way, the copy polls the token on every iteration (`Worker::run` → `cancel_requested()`). A request that arrives during the copy then throws `Cancelled` after part of `out` is written. Passing a policy with `cancel = nullptr` does not help, because `effective_token` falls back to the `CancellationScope` that `layoutUmap` installed.
- **Proposed change.** Add to §6.7 and §13: "The output write is a plain loop with no cancellation check and no throwing body. It is serial, or `#pragma omp parallel for` without `parallel_for_safe`, and runs after the last cancellation point." n·d doubles are cheap. Add to T8: cancel during the last epoch and check that `out` is unchanged or complete, never partial.

### S8. Batch SGD: the clip bounds a term, not a step (§5.1, §7.1, §9.2)

- **Problem.** In batch mode the per-term clip of ±4 is summed over a row's terms, so one step can reach α_e · 4 · deg · (1 + r) per coordinate. In the toy run, batch SGD at α0 = 1 took steps of up to 35-39 units in a layout with a standard deviation of about 8. In-place SGD moves a vertex by at most 4α per term and sees its own moves. Adam normalizes the step, so this concerns SGD only. The Perturb-seq pipeline exposes `--umap_opt_method sgd` together with `--umap_batch`.
- **Proposed change.**
  - State in §7.1 and §9.2 that in batch mode the clip applies per term before accumulation. The summed step is not clipped, and batch SGD therefore needs a smaller α than in-place SGD.
  - Say so in the `opt_method` docstring for `engine="actionet"`.
  - Include batch SGD in the PL.5 gate.
  - Do not add a clip of the sum: it would break B1.

### S9. FD-E and FD-S need a gradient-pass seam and a rule for self draws (§7.3, T3)

- **Problem.** "Compute the engine's `grad` for epoch e" has no seam: §5.6 exposes the term functions and §6.4 the schedule step, but pass A is internal. Reconstructing `grad` from an SGD step loses precision (Y + α g in float). FD-E also draws uniform negatives over n = 12, so about 1 in 12 draws is the head itself (k = i, s = 0). With ε = 0, ℓ_rep(0) is infinite. The engine gives 0 for that term, and the double reference needs the same rule.
- **Proposed change.**
  - Specify an internal function `batch_gradient(prepared_edges, Y, e, t, consts, pol) -> grad` (pass A alone). It advances the schedule exactly as BATCH_EPOCH does, and T3, T7 and the FD tests call it.
  - In §7.2 define Φ_e to exclude terms with k = i, and note that they contribute 0 in the engine (§5.1).
  - State that FD-E holds Ŷ fixed while perturbing the head argument only.

### S10. T1's scale-invariance tolerance fails, and "converges" cannot be observed (§11.2, §16 T1)

- **Problem.** T1 requires the §11.2 invariance "to 1e-9". Measured: 9.1e-9 at spread 0.05 and 0.1 with μ = 1.5. The cause is that `min_dist / spread` is not bit-identical to μ there (0.075/0.05 ≠ 1.5). ψ then differs in the last bit, and the stopping rule `dS <= 1e-15·S` leaves the iterate about 1e-8 from the optimum. For every case with an exact μ, the invariance holds to about 1e-15. Separately, "μ ≤ 2 converges" is not observable, because `fit_ab` returns only (a, b).
- **Proposed change.**
  - Test the invariance with power-of-two spreads (0.25, 0.5, 2, 4) and `min_dist = μ·spread` exact, at 1e-12, or use any spread at 1e-7.
  - Give `fit_ab` a test seam that returns the iteration count and the exit reason. T1 then requires an exit by the convergence test or by "no decrease", in at most 50 iterations, for μ on a grid over [0, 2].

### S11. Test obligations: four missing tests (§16)

- **(a) Quality regression.** The only end-to-end quality check is PL.5, outside the test suite, and nothing ensures that a layout actually optimizes. A sign error in STEP (y − α g) would pass T2 and T3. Add a C++ test (T14) on a small structured graph, for example a fuzzy 15-NN graph of a 2-D grid or a ring of clusters embedded in 10-D, n ≈ 1,000, a fixed seed. Check each method with the default optimizer and mode: label purity at k = 15 ≥ 0.95, and neighbourhood preservation at k = 15 above a provisional threshold, frozen from the first clean run. Add a Python twin (P12) that computes the PL.5 neighbourhood-preservation metric on a small synthetic `AnnData`. Under `requires_uwot`, it also checks the PL.5 margin against uwot.
- **(b) Resolved values.** §3.1 requires that `layoutUmap` use exactly what `resolveUmapLayout` returns, but nothing tests it. Add: `a = b = 0`, `n_epochs = 0` and `alpha = -1` must give output bitwise equal to passing the resolved a, b, N and α0 explicitly.
- **(c) In-place semantics.** No test checks that the head moves by +α_e h and the tail by −α_e h, and that negatives move only the head (§8.1). Add a unit test on a two-vertex graph through the schedule and term seams.
- **(d) T12 mechanism.** Say that T12 captures at the file-descriptor level (`dup2` on fds 1 and 2), because `stderr_printf` is `fprintf(stderr, ...)`.

### Nits

- **N1. Symbol collisions.**
  - *s* is the squared distance (§2.3, §5) and also the sample index (§6.5, §7.1, §10.2; §8.1 already works around it with `s_idx`).
  - Φ is the similarity (§5.2) and also the epoch objective Φ_e (§7.2).
  - *G* is the graph and also the gradient buffer (§2.3).
  - "T2" is a test ID (§16) and also a tolerance tier (§13: "Coordinates across platforms ... are T2").

  Rename the sample index (e.g. σ), the epoch objective (J_e) and the test IDs (e.g. U1-U13).
- **N2. `FLUSH` (§3.7).** It is `fflush(stdout)` in non-R builds (`libactionet_config.hpp:68`), so "stderr_printf ... followed by FLUSH" flushes the wrong stream. stderr is unbuffered, so this is harmless. Write `fflush(stderr)`, or drop the requirement outside R.
- **N3. Policy comment.** `ExecutionPolicy::verbose`'s comment says "progress messages on stdout", and the libactionet modules that take a policy print to stdout. The engine's stderr choice comes from the plan (P6.9). Note the exception in `umap_layout.hpp`.
- **N4. V5 redundancies (§3.4, §4.1).**
  - `kernels::check_sparse_input` already checks `indptr[0] == 0`, `indptr[outer] == nnz` and monotonicity, serially (`sparse_kernels.cpp:690-704`), so V5's indptr bullets repeat V2.
  - `other_format`'s counting transpose already range-checks the indices before it scatters (`views_arma.hpp`, `counting_transpose_`). The real reasons for the CSC pre-pass are the `"layoutUmap: "` message prefix and the weight checks. Say so.
  - Note that `overlaps` in `sparse_kernels.cpp` is file-local and takes an `arma::mat`, so the engine needs its own byte-range helper.
- **N5. V4 arithmetic.** Compute `d·|cs|` and `n·|rs|` overflow-safely (divide instead of multiplying, or use `__int128`).
- **N6. §14 memory.** `other_format` also allocates per-task column histograms of `n_tasks × n` counts. n_tasks ≤ min(threads, nnz/n), which means up to about 30 × 4n bytes for an average degree of 30. Add this for CSC input.
- **N7. Float32 schedule at large N.**
  - Measured sampling-rate drift of float32 `next_s`:
    - ε = 1.1: 1.1e-4 at N = 10^4, 5.9e-4 at N = 2^16, 9.1e-3 at N = 2^20;
    - negative totals drift by 0.6%.
  - T4 covers only N ≤ 800.
  - Either document the drift beyond about 10^4 epochs, or cap N at 2^16. That still fits the RNG field and costs no one anything.
- **N8. In-place race (§8.2).** "Atomics would cost a compare-and-swap loop per float add" holds only for atomic read-modify-write. Hogwild needs only relaxed loads and stores, which compile to plain moves on x86-64 and arm64 and remove the undefined behaviour and the TSan suppression. In C++17 that is `std::atomic<float>` storage for the in-place buffer, or `__atomic_load`/`__atomic_store` with `__ATOMIC_RELAXED`. This is optional; the Design accepts the race.
- **N9. T11 precision.** (1 − β2)·c2 ≠ 1 in float (0.1f · 10.0f), so the "α_e g/(|g| + ε) at τ = 1" check needs a tolerance, about 4 ulp, or an exact replay of the float operations.
- **N10. T7 weights.** "Equal ... for float32 and float64 weights" holds only when the float64 weights are widened float32 values (as §13 says). Repeat the qualifier in T7 and P5.
- **N11. §17 valid-values column.** The strict a/b rule and `min_dist <= 2·spread` appear as valid values for both engines. Prefix them with "actionet:", as the `negative_sample_rate` row already is.
- **N12. §15.3 binding types.** Give the types of `method` and `opt_method` (strings validated in the binding, or enumerator ints that V1 re-checks). A seed outside int64 raises `TypeError` from pybind11, not `ValueError`; document it, or reduce the seed modulo 2^64 in Python before the call.
- **N13. §15.1 restatement.** PL.2's `run_actionet` passes `layout_engine` unresolved. D9 needs the resolved name, so PL.4 must call `resolve_layout_engine(layout_engine)` once before step 5. The restatement presents this as done in PL.2; mark it as a PL.4 change.
- **N14. §5.4 rationale.** degree^0.75 sampling does not need the 10^8-entry table: an alias table over n vertices takes 8n bytes, and each draw needs one counter draw (high 32 bits for the bucket, low 32 bits for the coin). Keep uniform negatives (Q2), but correct the stated reason.
- **N15. Backend check (§13).** "`backend` must be `Cpu`": either add it to V1, since a cast can produce another value, or drop "must".
- **N16. Early validation (optional).** `run_actionet` could validate its layout arguments before step 1, for example `min_dist <= 2·spread` and `n_epochs <= 2^20` when the engine is `"actionet"`, so a bad value does not fail after ACTION and the network have run.
- **N17. D9 stream stability (optional).** NEP 19 does not promise that `Generator.normal` streams stay the same across numpy releases, so PL.6's 3D goldens for the new engine would depend on the numpy version. An integer jitter would be stable for good: SplitMix64 in numpy uint64 keyed by (seed, cell), mapped to a uniform of matching standard deviation, or through Box-Muller. The approved D9 says "N(0, 1e-4)", so this would be a small amendment.
- **N18. §4.5 citation.** Cite `assembleGraph`'s contract (symmetric, no diagonal) so that B2 and Q9 rest on ACTIONet's own graphs, not only on UMAP's fuzzy union.
- **N19. Warnings and `verbose`.** §15.4 says "With `verbose=False`, nothing reaches stdout or stderr", but §15.2's `UserWarning` goes to stderr whatever `verbose` is. Add "except the §15.2 warning", and have P8 use default arguments.

## 3. Positions on Q1-Q9 (§2.5)

| Q | Recommendation | Reason |
|---|---|---|
| Q1 | **Factor 2** by default (named constant), with PL.5 measuring both | The objective leaves the attraction-to-repulsion weight free. Factor 2 is umap-learn's update and matches the spec's own in-place mode; under Adam it is equivalent to factor 1 with γ/2. Details in S5 |
| Q2 | **Keep** clip 4, uniform negatives, and γ = `repulsion_strength` (default 1) | One sampling path, the Design's clip, and one shared parameter. Fix the table rationale (N14). Revisit degree^0.75 only if PL.5 shows largevis lagging |
| Q3 | **Keep `params.seed`; keep verbose = `params.verbose && pol.verbose`** | No libactionet module reads `ExecutionPolicy::seed`; seeded modules carry their seed in their options (`LanczosOptions`, `HalkoOptions`, `GuideGMMFitParams`). Modules that take a policy use `pol.verbose` alone, with no verbose field in their params (`BuildNetworkParams`, `DiffusionParams`), but the Design lists `verbose` as a field. The AND is the safe reconciliation; dropping the field would match the codebase better, and needs a Design amendment |
| Q4 | **Keep** μ ≤ 2 when fitting | The fit is measured reliable there (≤ 35 iterations). Beyond 2.25 it degenerates, and a, b can be passed explicitly. Pipeline defaults sit at μ = 1. Consider N16 |
| Q5 | **Keep** the strict a/b rule | A half-given pair silently refitted hides a caller error. No current caller passes a or b |
| Q6 | **Keep** r ≤ 100 | ACTIONet uses 3 and umap-learn 5. The limit keeps n_neg < 2^8 with a margin |
| Q7 | **Agree** (`held_dense_any`) | Only if S1(a) also stops `layout.py` from converting the init to float64 for this engine; otherwise the choice has no effect |
| Q8 | **Agree** (N productive epochs) | Exact mapping to [UL]'s epochs 1..N, simpler than reproducing an empty epoch 0. Pruning uses N as [UL] does for N > 10 |
| Q9 | **Agree** (self loops dropped) | ACTIONet graphs have no diagonal (`assembleGraph`), so pipeline results are unaffected. UMAP graphs have none either |

---

## Revision 1 check (commit `55d6780`)

**Date:** 2026-12-31.
**Verdict:** **ready with changes.** Revision 1 resolves S1-S11 and every nit it applied. The math of the new items is right, and the numbers it quotes reproduce. Three small items remain (R1-R3): a Python bug that numpy integer seeds trigger, and two test obligations that would pass a broken engine. Each is a one-paragraph text fix. None needs another review round.

**Scope and provenance.**
- Read: the spec from `63ee035` to `55d6780`, all of §1-§17.
- The working tree also holds an uncommitted addition to §18, the provenance reviewer's own "Revision 1 check". It changes nothing in §1-§17.
- Also read: commit `938bc3a` (`layout.py`, `_layout_actionet.py`) and the plan's "File ownership".
- Same clean-room rules as before. No scope file, uwot, umappp or history was read. §18 cites uwot by file and line only, and none of those locations was opened.
- Scripts: `rev1num.py`, `rev1fit.py`, `proto2.py` and `proto3.py` in `/private/tmp/claude-501/s/893874695028/scratchpad/techreview/`.

### Status of the first review's items

| Item | Status | Where / note |
|---|---|---|
| S1 | resolved | `938bc3a` moves the float64 conversion into the uwot branch, passes `np.asarray(initial_coords)` to `compute_layout`, and expects `(coords, resolved)`. §15 says PL.4 does not change `layout.py` |
| S2 | resolved | §15.4: raw keys identical for both engines (checked against `layout.py:319-347`), plus `resolved_*` for actionet, with no `resolved_a`/`resolved_b` for largevis. P9 matches |
| S3 | resolved | §15.2: the check order matches `layout_network` step for step. `check_arguments` validates `rng_type` with the uwot branch's messages, then warns. P3(3) tests it |
| S4 | resolved | §1.1 and §1.4 list `wp_layout_uwot.cpp` and the histories. §1.4 is now a list of files to edit, a list of files to read, and the off-limits set. The leakage check was done by the provenance reviewer (§18) |
| S5 | resolved | η = 2, with §7.2's argument rewritten (it cites this review's toy numbers correctly). §8.1 compares the two modes' balance; FD-S is scaled by η |
| S6 | resolved, numerics checked | §3.2 float-safe ranges. With `eps ≥ FLT_MIN`, rates and η ≤ 1e6, and `r ≥ 1e-6`, no 0/0 or ∞·0 reaches the optimizer. Remaining degenerate-but-finite cases are in R5 |
| S7 | resolved | §3.5, §6.7 and §13: the divergence guard is the last throwing step, and the output write is a plain loop. U8(3) covers it |
| S8 | resolved | §5.1 gives the step bound `4α_e(η n_due + n_rep)`; also §9.2, the §15.2 documentation, and the §16.3 gate |
| S9 | resolved | `batch_gradient` seam (§7.1); J_e excludes k = i; FD-E holds Ŷ fixed (§7.3); U3 runs η ∈ {1, 2} |
| S10 | resolved, numerics checked | U1 uses power-of-two spreads at 1e-12 and arbitrary spreads at 1e-7, plus the exit seam. Measured: invariance 6.7e-16 with power-of-two spreads (spec: 1.4e-15) and 9.1e-9 otherwise. At most 35 iterations on the 0.01 μ grid (spec: 36) and on a 0.05 grid × 7 spreads; every exit is `converged` or `no_decrease`. U1's 50-iteration bound has ample room |
| S11 | resolved, with R2 | U14, U15, U16 and the `dup2` capture in U12 are added. U15 and U16 are sound. U14 and P12 need R2 |
| N1-N15, N18, N19 | resolved | symbols (σ, J_e, `grad`, U-IDs, `period`, `neg_period`, `n_draws`); `FLUSH`; the stderr note; V2/V5 de-duplicated with the correct CSC rationale; overflow-safe V4; histogram memory; the 65,536 epoch cap; relaxed atomics (`__atomic_load`/`__atomic_store` are the generic GCC/Clang builtins, valid for `float`); U11 at 4 ulp; the widened-float32 qualifier; "actionet:" prefixes; binding types; engine resolution as a PL.4 change; the LargeVis rationale; V0; the `assembleGraph` citation; warnings versus `verbose` |
| N16, N17 | not applied, accepted | N16 belongs outside PL.4's files. For N17 the spec relies on numpy keeping `Generator.normal` stable; not verified here, and any change would show as a PL.6 golden diff |

### New items checked

- **§5.2 and §5.5: Q = s^(b−1), P = Q·s.**
  - Correct, as Q·s = s^b exactly in real arithmetic, and it is used consistently in κ_att, κ_rep and D.
  - Accuracy, in float32 over s ∈ [1e-8, 1e8], against exact s^b:
    - approx P max 4.70e-6 at b = 4, 4.62e-6 at b = 3.89, 1.33e-6 at b = 1.93;
    - `powf` P ≤ 1.15e-7;
    - on s ∈ [0.25, 9]: 6.5e-7 at b = 4 and 2.2e-7 at b = 1.93.

    These match §5.5's 4.7e-6, 1.3e-6 and 1.2e-7. The parenthetical "6.3e-7 on [0.25, 9]" is the b ≈ 4 value, not the b = 1.93 one (R7).
  - Overflow at b = 4:
    - P overflows first, at s^4 > FLT_MAX (s > 4.3e9), giving κ_att = −0, the right limit;
    - Q overflows at s^3 > FLT_MAX (s ≈ 7.0e12), giving κ = NaN, then clip 0.

    This matches §5.1's "s ≳ 7e12 for b = 4". The b < 0.14 subnormal case is also right.
- **η after the clip (§7.1, §7.2).**
  - Correct, and consistent with [UL]: each `move_other` step is a separately clipped move, so a due undirected edge gives the head 2·clip(κΔ) from the snapshot.
  - B1 holds with η inside J_e: scaling after the clip equals scaling before it when the clip is off.
  - η = 2 is exact in float.
  - The in-place mode ignores η (§8.1), which is consistent with P13's "changes batch, not in-place".
  - The S8 step bound is updated with η.
- **Float bounds (§3.2).** `eps` in [FLT_MIN, 1], rates and η ≤ 1e6, and r ≥ 1e-6 (so the negative period is at most 6.6e10) are sufficient for their stated purposes.
  - Under these caps, batch SGD cannot overflow: at most about 2.6e19 of growth per coordinate over 65,536 epochs, even for η = 1e6 and 100 due edges per row.
  - Adam can overflow. With β1 = 0.99, β2 = 0.01, eps = FLT_MIN, and one gradient of 4 followed by zeros, y becomes inf at τ = 89, because m̂/√v̂ grows like (β1/√β2)^τ until √v̂ < ε. This confirms the guard's stated example (β1² ≥ β2 with a tiny eps).
- **Epoch cap (§6.1).** A sweep over periods T ∈ [1, 50] at N = 65,536 gives a worst sampling-rate drift of 6.3e-4 (at T = 1.025) and a negative-total drift of 5.5e-4. So "keeps the drift below 6e-4" is slightly optimistic (R6).
- **Divergence guard (§3.5).** Placed correctly (before the write, after the last epoch), and it may be parallel. U13(6) does not exercise it (R3).
- **`ACTIONET_LAYOUT_ATTRACTION_SCALE` (§15.2, P13).** The parsing rules and the tests are consistent. `""` raises through `float("")`, which matches how `ACTIONET_LAYOUT_ENGINE` treats an empty value.
- **U14 and P12.** Prototyped: see R2.

### Remaining findings

**R1 (should fix). §15.2 step 5.3 and §12.3: `seed % 2**64` raises for numpy integer seeds.**
- **Problem.** Under numpy 2, `np.int64(-1) % 2**64`, `np.int64(5) % 2**64`, `np.uint64(7) % 2**64` and `np.int32(3) % 2**64` all raise `OverflowError: Python int too large to convert to C long`. The Python int 2^64 cannot be converted to the numpy type (checked with numpy 2.5.4). A caller passing `seed=rng.integers(...)` would then fail with `engine="actionet"`, while the uwot path accepts it (pybind11 takes `__index__`). D9's `default_rng(seed % 2**64)` fails the same way.
- **Proposed change.** Write `int(seed) % 2**64` in §15.2 step 5.3, §12.3's code block and §17's `seed` row. Optionally, reject `bool` (`int(True)` is 1). Add a numpy-integer seed to P10 and to a P-test of `layout_network`.

**R2 (should fix). U14 and P12 would pass an engine that never moves a point, and their threshold is self-referential.**
- **Problem.** The prototype (`proto2.py`, `proto3.py`) used a fuzzy 15-NN graph of 10 Gaussian clusters on a ring in 10-D, with n = 1000 and the spec's defaults (η = 2, N = 500).

  | Layout | Label purity at k = 15 | Neighbourhood preservation at k = 15 |
  |---|---|---|
  | PCA init, not optimized | 0.974 | 0.286 |
  | random N(0, 1) init, not optimized | 0.099 | 0.014 |
  | correct runs (umap, tumap, largevis; batch Adam; also batch SGD at α0 = 1 and 0.1; from either init) | 0.968-0.979 | 0.34-0.42 |
  | sign-flipped step (y − αg) | 0.087-0.095 | ≤ 0.007 |
  | no-op (α0 = 0), random init | 0.101 | 0.017 |

  The problems:
  - **(a) The init decides.** With a PCA or SVD init, purity ≥ 0.95 holds before any epoch, so an engine whose step is never applied passes. P12 goes through `layout_network`, whose default init is an SVD, so it has the same hole.
  - **(b) The threshold is self-referential.** A neighbourhood threshold "frozen from the first clean run" freezes whatever that run produces, a broken run included.
  - **(c) "Or of a 2-D grid" is untestable.** A grid has no labels for purity.
  - **(d) Coverage is narrow.** Only the default optimizer and mode are covered, so a sign error in the SGD step or the in-place update would go unnoticed.
- **Proposed change.**
  - Fix one dataset: the ring of clusters above, with a fixed generator and seed. A simpler alternative for the C++ side is a symmetric stochastic block graph with the same labels.
  - Use a **random init**: seeded N(0, 1), or uniform noise.
  - Require absolute floors: purity ≥ 0.9, and neighbourhood preservation ≥ 0.2 and ≥ 10 × the init's value. A tighter frozen value may be added later, on top of these floors.
  - Run batch Adam, batch SGD (α0 = 0.1) and in-place SGD (one thread).
  - P12 passes the same random init as an `initial_coords` array. Its uwot comparison uses seeds 0-2 for both engines, so that the PL.5 margin `max(0.01, 2·sd)` is defined.

**R3 (should fix). U13(6) cannot reach the divergence guard.**
- **Problem.** Under the §3.2 caps, batch SGD with α = 1e6 stays finite (at most about 2.6e19 per coordinate), so U13(6) always takes its "finishes finite" branch. The guard's throw, and the rule that `out` stays unchanged when it throws, go untested.
- **Proposed change.** Give U13(6) a run that diverges deterministically: Adam with β1 = 0.99, β2 = 0.01, `eps = FLT_MIN`, on a graph where some vertex's only edge is due once (a weak edge of period N/2 next to strong ones), N ≥ 200. It must throw `runtime_error`, with `out` unchanged. Keep the α = 1e6 SGD run as a "stays finite" check.

**Nits.**
- **R4. Record η while the switch exists (§15.2).** η is not recorded in `uns`, so a layout made with `ACTIONET_LAYOUT_ATTRACTION_SCALE=1` looks identical in its record to a default one. Adding `resolved_batch_attraction_scale` in batch mode costs one key and goes with the switch.
- **R5. Degenerate float ranges that stay finite (§3.2).**
  - A given `a` below FLT_MIN rounds to a_f = 0 (or a subnormal). Then C_att = (float)(2ab) can be 0 and the attraction silently vanishes.
  - A given or fitted `a` above FLT_MAX is infinite as a float. A fit at `spread` ≲ 1e-30 gives that, because a = â·spread^(−2b). Both terms then become 0 and the layout freezes.
  - γ above FLT_MAX gives C_rep = inf, and every repulsive component clips to ±4.

  All of these stay finite through the clip, but the layout is meaningless. For symmetry with S6, V1 could require the resolved a and b, and γ, to be finite floats: a in [FLT_MIN, FLT_MAX], b ≤ some cap, γ ≤ 1e6. It could also bound `spread`, for example to [1e-6, 1e6].
- **R6. §6.1 drift figure.** The worst drift at N = 65,536 over a sweep of T is 6.3e-4 (at T = 1.025), not below 6e-4. Write "about 6e-4" or "below 1e-3".
- **R7. §5.5 parenthetical.** "6.3e-7 on s ∈ [0.25, 9]" is the b ≈ 4 figure; at b = 1.93 the figure is 2.2e-7. Say which.
- **R8. Plan "File ownership", PL.4 row.** Add `wp_build_info.cpp` (`layout_engines`), and "pipeline.py (D9 and the engine resolution)", to match §1.4.

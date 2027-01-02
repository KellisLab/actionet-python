# PL — Clean-Room Specification: UMAP, t-UMAP and LargeVis Layout Engine (`layoutUmap`)

**Status:** Revision 5, after the Linux check: a faster power $s^{b-1}$, from tables set up once per call (§5.5). Implemented on `feature/umap-layout-impl`.
**Date:** 2027-01-01 (revisions 1-3: 2026-12-31; revision 4: 2027-01-01).
**Parent plan:** [PL_umap_layout.md](PL_umap_layout.md) ("Design", "Provenance protocol", PL.3, PL.4).
**Model:** [PI_lanczos_spec.md](PI_lanczos_spec.md).
**Reviews:** provenance review (§18); technical review ([PL_umap_layout_spec_techreview.md](PL_umap_layout_spec_techreview.md)).
**Targets:** the files of §1.4.

**Conventions.** "Must" is a requirement. **Choice:** marks a decision the sources leave open, made here with a short reason. **Design over [UL]:** marks a place where this spec follows the binding "Design" section of the parent plan instead of umap-learn. Citation keys are defined in §1.2. Indices are 0-based. "float" is IEEE-754 binary32, "double" is binary64. Test IDs: U1-U18 (C++, §16.1), P1-P16 (Python, §16.2). "T0", "T2" and "T3" are the project's tolerance tiers, not tests.

## Revision history

| Revision | Commit | What changed |
|---|---|---|
| Draft | `63ee035` | First version, for review. |
| 1 | `55d6780` | Applies the provenance review (§18, findings 1-6), the technical review (S1-S11 and the nits, except N16 and N17; see "Review items not applied" below), the maintainer's decisions on Q1-Q9 (§2.5), and the PL.2 seam of commit `938bc3a`. |
| 2 | `75062b4` | Applies the technical review's "Revision 1 check" (R1-R7). The provenance review approved revision 1 (§18, "Revision 1 check"). |
| 3 | `ce7c686` | Applies the clean code review of the implementation against revision 2. That review found no correctness bug in the engine, but it showed that some spec items were unsound or incomplete. The numbers "finding 1"-"finding 12" below refer to its report. |
| 4 | `284f0ae` (follow-ups `6028eb3`, `94c9ac7`) | Applies the maintainer's three decisions from the PL.5 gate (2027-01-01): the batch attraction factor is fixed at 2, `approx_pow` has no effect, and batch SGD is removed. |
| 5 | (this file) | Applies the user's decision after the Linux check (2027-01-01, Finding 1): the power $s^{b-1}$ is computed from tables set up once per call, within one unit in the last place, instead of by the float `std::pow`. One code path; `approx_pow` still has no effect. |

Revision 5 in detail. The evidence is in the parent plan's Results ("Faster power, clean room") and in `plans/core_cleanup/linux_mkl/PL_LINUX_RESULTS.md`, Finding 1.
- **Decision** (user, 2027-01-01): a clean-room agent gives the engine a faster power, with a spec revision. On Linux (Xeon 8581C, glibc, portable GCC 13 build) one thread took 1.05-1.23x uwot's time, and uwot's approximate power saved it 28%; on macOS the float `std::pow` had been as fast as an approximation (revision 4).
- **The power** (§5.5). $Q = s^{e}$, $e = b_f - 1$, from two tables set up once per call: $2^{(E-127)e}$ for the exponent field $E$ of $s$, and per cell of the top 8 mantissa bits a cubic in the other 15 bits, $c_i^e$ times the binomial series of $(1 + r)^e$ to $r^3$, $|r| \le 2^{-9}$. Evaluated in double and rounded to float once. Zero, subnormal, infinite, NaN and negative $s$ keep the float `std::pow`.
- **Error bound** (`tests/umap_power_check.py` in libactionet). Against $s^e$ in long double, with and without fused multiply-add: at most $2^{-24} \times 1.0000$ relative ($5.96 \cdot 10^{-8}$) for fitted $b$ ($e \in [-0.21, 2.89]$), at most $2^{-24} \times 1.31$ ($7.8 \cdot 10^{-8}$) for given $b \in [10^{-3}, 16]$ ($e \in [-0.999, 15]$), and never more than 1 ulp from the correctly rounded float; the truncation of the series contributes at most $1.1 \cdot 10^{-12}$ and $2.0 \cdot 10^{-8}$. The float `std::pow` of glibc is within 1 ulp too; the two differ on 52 of 65,536 benchmark values.
- **Speed** (portable GCC 13 build, one pinned core, 25k cells, 2D, 100 epochs, the `layout_network` call, three interleaved repeats): 40.13 s before, 29.34 s after (0.73x; uwot with its approximate power 32.8 s in the Linux check). Alone, the power takes 1.95 ns per call against 5.6 ns for `std::pow` (chained: 14.1 against 20.2 ns). At 16 and 48 threads, 25k and 200k, 2D and 3D: 0.74-0.80x. The parent plan has the numbers and the rejected candidates.
- **Quality** (`small_full`, 25k, 200k; 2D and 3D; seeds 0-2; threads 1, 4, 16, 48): 18 of 18 rows within the PL.5 margin of uwot, smallest slack +0.0099 as before; every change from the engine before is within ±0.0003, except small_full 3D neighbourhood preservation (-0.0010, one seed, about the row's seed standard deviation). Batch output stays bitwise equal across thread counts.
- **One code path.** `approx_pow` still has no effect: the power is as accurate as the float `std::pow` and faster, so the keyword has nothing left to choose.
- **Cross-platform.** $Q$ no longer depends on the platform's `powf`. The tables come from `std::exp2` and `std::pow` in double, and the cubic may be contracted to fused multiply-adds (arm64); either changes $Q$ only for values within about $10^{-16}$ relative of a float rounding boundary (§5.5, §13).
- **Sections changed:** the status, the revision history, §1.3, §1.4 (the two new test files), §3.2 (the revision 4 note), §5.5 (rewritten), §13, §14 (the table's memory), §16.1 (U2 gains item 5).
- **Unchanged:** every other formula, constant, contract and test. `tumap` and `largevis` layouts are bitwise unchanged; `umap` layouts change, because a $Q$ that differs by one unit in the last place changes the trajectory.

Revision 4 in detail. The evidence is in `tests/benchmark_results/core_cleanup/PL_gate/`: `README.md`, `summary.md`, `variants/` and `addendum/README.md`.
- **Attraction factor fixed at 2** (§2.5 Q1, §7.2).
  - Removed: the private switch `ACTIONET_LAYOUT_ATTRACTION_SCALE`, the binding's `batch_attraction_scale` argument, and the record key `resolved_batch_attraction_scale`.
  - The field `UmapLayoutParams::batch_attraction_scale` stays, with its default 2, for the C++ tests (U3, U18) and for R later. Python always uses 2.
  - Evidence: $\eta = 2$ stays within 0.0023 of uwot in every gate quality row (`README.md`, "Quality"). $\eta = 1$ passes too, but leaves less slack: +0.0064 against +0.0094 at the tightest row (`variants/eta1`).
- **`approx_pow` has no effect** (§5.5).
  - Removed: the approximate power `exp2f((b_f - 1) * log2f(s))`, with its field, gradient code, binding argument and tests. The engine always computes `std::pow(s, b_f - 1)` in float, the former `approx_pow = false` branch.
  - `compute_layout` still accepts `approx_pow`, because `layout_network` passes it for both engines, and ignores it without a warning: its default is `True`, so a warning would fire on every call.
  - Evidence: no consistent speed difference (`summary.md`, "Interleaved timing (`timing_approx_pow`)"). The exact power was 2% faster at 1 thread. At 14 threads it was 4% faster at 25k 2D and 7% slower at 200k 2D (3D: 0.98 and 1.01). Quality was within 0.0005 of the default in every row (`variants/approx_pow_false`). §5.5 said that the flag then becomes a no-op.
  - With the default `approx_pow=True`, `umap` layouts therefore change slightly (the exact power replaces the approximation). With `approx_pow=False`, and for `tumap` and `largevis`, they are bitwise unchanged.
- **Batch SGD removed** (§9.2).
  - Batch mode always steps with Adam. The in-place mode stays plain SGD. Removed: `UmapOptimizer`, the field `optimizer`, the batch SGD pass and step, and the binding's `opt_method`.
  - In Python, `opt_method="sgd"` with `batch=True` raises `ValueError` before the layout runs, naming both ways out: the default `opt_method="adam"`, or `batch=False` for SGD in place. Other values still raise. With `batch=False`, `"adam"` and `"sgd"` both run SGD in place, without a warning. The record adds `resolved_opt_method`, the optimizer that ran (§15.4).
  - Evidence: at the default step, batch SGD fails all 18 gate rows (25k 2D label purity 0.557 against 0.994 for Adam; `variants/sgd_batch`). Its best tested step, 0.01, reaches 0.971 (`variants/sgd_batch_alpha0.01`). uwot's batch SGD fails the same way, with 0.556 and 0.972 (`addendum/README.md`). It is no faster than Adam: interleaved timing within noise in both engines (`addendum/timing_adam_vs_sgd`).
  - The batch-SGD step-size note of revision 1 (S8) becomes the reason for the removal (§5.1, §9.2).
- **Sections changed:**
  - the status, the revision history and §1.3;
  - §2.2-§2.5, §3.1, §3.2, §3.4 (V1) and §3.7;
  - §5.1, §5.3, §5.5 and §5.6; §6.6 and §6.7; §7.1 and §7.2 (the PL.5 result for $\eta$);
  - §8.1, §9, §13 and §14;
  - §15.2-§15.4;
  - §16: U2, U7, U10, U11, U13, U14, P9, P12 and P13 revised; P15 and P16 new. §16.3 records the gate's results, and none of its obligations applies any longer;
  - §17.
- **Unchanged:** every other formula, constant and source. The layouts are unchanged except for `umap` with `approx_pow=True` (see above); the progress header and the parameter record name the optimizer that ran. The implementation was checked bitwise against revision 3's on three graphs, for batch Adam and the in-place mode with `approx_pow=False`, in 2D and 3D, at 1 and 4 threads (parent plan, Results, PL.6).
- **Also** (§15.2, step 3): `check_arguments`' warning goes through `actionet._warnings.warn`, the package's convention, so it names the line that called into actionet. `stacklevel=3` named the caller of `layout_network`, which is `pipeline.py` for a call from `run_actionet`.
- **Also** (§15.2, step 3): `check_arguments` takes `opt_method` and `batch` (keyword defaults `"adam"` and `True`) and checks them with the helper `compute_layout` uses, so that the errors come before `layout_network` computes an SVD initialization once `layout.py` passes them. P15's test of that order is a strict `xfail` until then.
- **Also** (§15.4, §17): the default `key_added=None` of `layout_network`, which the feature branch took from `dev-core-cleanup` (`128de7b`, merged as `3d297e2`), is recorded. It writes `f"{method}_{n_components}d_{network_key}"`, and the parameter record follows the resolved key.

Revision 3 in detail:
- **U11** (finding 1): the "within 4 ulp" criterion is replaced. Without fused multiply-add, `y + α·g` is rounded twice, and under cancellation its ulp distance from a once-rounded reference is unbounded. U11 now uses the bound $|\text{out} - \text{ref}| \le 4\epsilon_{\text{mach}}(|y| + |\alpha g|)$, or an exact float replay with contraction off.
- **U16** (finding 2): the replay must use the engine's accumulation shape, or a shared squared-distance seam. Under GCC's default contraction, two algebraically equal float sums can differ.
- **§16.1** (findings 3-5):
  - new U17: the engine advances the schedule across epochs;
  - new U18: the clip is placed per term with its real bound of 4, $\eta$ comes after each term's clip, and the summed row gradient is not clipped;
  - U7 now spans several pass-B blocks ($nd \ge 4 \times 16384$).

  §7.1 states pass B's fixed block layout.
- **V4, §3.4** (finding 8): empty views are accepted, and the stride of a length-1 axis is ignored. This was the implementer's deviation, and it is now the spec. U10 and U13 cover it.
- **Seeds** (findings 6-7):
  - `operator.index(seed) % 2**64` replaces `int(seed) % 2**64` in §12.3, §15.2, §15.3, §17, P10 and P14. Floats and strings now raise `TypeError`; numpy integers and `bool` are accepted.
  - Seeds outside $[-2^{63}, 2^{64})$ raise `ValueError` in `compute_layout`, because the `uns` record cannot store them.
- **§3.5** (finding 9): the output keeps the same *values*, not necessarily the same bits. An isolated vertex's $-0.0$ can come out as $+0.0$.
- **Portability, §1.4** (finding 10): the engine uses no compiler extensions flagged by `-Wpedantic`, such as `__int128`. Overflow-safe checks are done in uint64. §8.2's `__atomic_load`/`__atomic_store` builtins are checked to compile without a `-Wpedantic` warning under g++ 16 and Apple clang.
- **Follow-ups** (finding 12), listed in §14 and not required by this spec: the balance of pass B's static schedule, and the per-task scratch of the $d \notin \{2, 3\}$ paths.
- Finding 11 concerns docstrings outside PL.4's files, and is left to the orchestrator.

Revision 2 in detail:
- **R1.**
  - The seed is reduced as `int(seed) % 2**64` in §12.3 (D9), §15.2 step 5.3 and §17. Under numpy 2, `seed % 2**64` raises `OverflowError` for numpy integer seeds.
  - P10 covers numpy integer seeds, and a new test P14 checks them in `layout_network`.
- **R2.** U14 and P12 are redesigned:
  - one fixed labelled dataset, a ring of 10 Gaussian clusters with a fuzzy 15-NN graph;
  - a seeded random initialization;
  - absolute floors: purity $\ge 0.9$, and neighbourhood preservation $\ge 0.2$ and $\ge 10\times$ the initialization's;
  - batch Adam, batch SGD and the in-place mode are all run;
  - P12 passes the random init explicitly and uses seeds 0-2 for the uwot margin.

  Before fixing the floors, this revision measured them with a Python replay of the spec (§16.1, U14).
- **R3.** U13(6) now reaches the divergence guard's throw path deterministically. It uses Adam with $\beta_1 = 0.99$, $\beta_2 = 0.01$, `eps = FLT_MIN`, and a vertex whose only edge is first due at mid-run, with `learning_rate` at its cap of $10^{6}$.
  - The cap was added after measuring the recipe as R3 states it: with §6.6's decaying step size and the gradient at mid-run, the coordinate grows only to about $7 \cdot 10^{37}$ and stays finite.
  - The batch SGD run at $\alpha = 10^{6}$ stays, as a "stays finite" check.
- **R4.** While the private switch exists, $\eta$ is recorded as `resolved_batch_attraction_scale` in batch mode (§15.2, §15.4, P9, P13, §16.3).
- **R5.** V1 bounds:
  - `spread` to $[10^{-3}, 10^{3}]$;
  - given `a` to $[10^{-30}, 10^{30}]$ and given `b` to $[10^{-3}, 16]$;
  - `repulsion_strength` to $0$ or $[10^{-30}, 10^{6}]$.

  The fitted or given values then cannot round to 0 or infinity in float (§3.2, §11.3, U10, §17).
- **R6.** §6.1: the drift at $N = 65{,}536$ is about $6 \cdot 10^{-4}$ (worst 6.3e-4), not below it.
- **R7.** §5.5: the accuracy figures on $[0.25, 9]$ are given per value of $b$.
- R8 concerns the parent plan, and the orchestrator applies it there.

Revision 1 in detail:
- **§1 Provenance.**
  - §1.1 adds `wp_layout_uwot.cpp` and its history, and the history of `wp_visualization.cpp` before `b842715`. It restates the disclosure of the draft's three searches as they actually ran. §1.3 adds this revision's reading.
  - §1.4 replaces the reading list with the files PL.3 and PL.4 read and edit. It adds two rules: searches exclude off-limits paths at the search stage, and C++ identifiers use this spec's symbols, not names quoted from [UL].
- **Symbols.**
  - The record field `eps` and its symbol $\varepsilon_q$ become `period` and $T_q$, and `epn` becomes `neg_period`.
  - The sample index $s$ becomes $\sigma$, and `n_neg` becomes `n_draws`.
  - The epoch objective $\Phi_e$ becomes $J_e$. The gradient buffer is `grad` only. Test IDs become U1-U16.
- **§2.5.** The open questions are now the maintainer's decisions:
  - Q1: factor 2, through a new field `batch_attraction_scale` and a private switch `ACTIONET_LAYOUT_ATTRACTION_SCALE`;
  - Q2: keep the spec's LargeVis rules;
  - Q3-Q9: accepted as written.
- **§3 Interfaces.**
  - New field `batch_attraction_scale`.
  - Float-safe ranges for `eps`, `learning_rate`, `alpha` and `negative_sample_rate` (S6).
  - `n_epochs <= 65,536` (N7).
  - V0 checks the backend (N15). V2 and V5 no longer repeat the `indptr` checks of `check_sparse_input` (N4). V4 uses overflow-safe arithmetic and the engine's own byte-range helper (N4, N5).
  - §3.5: the output write is not cancellable (S7), and a divergence guard runs before it.
  - §3.7: stderr flushing (N2) and the stdout/stderr note (N3).
- **§4.** CSC histogram memory (N6); `assembleGraph`'s contract (N18).
- **§5.**
  - The attraction takes its one power on $b - 1$ (provenance finding 5).
  - The batch clip bounds each term, not the summed step (S8).
  - The LargeVis rationale is corrected (N14).
- **§6.** `n_epochs` cap and float32 drift (N7). The [UL] quotations are moved out of the pseudocode (finding 3).
- **§7.**
  - Batch attraction factor $\eta = 2$ by default, with the §7.2 argument rewritten (S5).
  - A `batch_gradient` seam. $J_e$ leaves out self draws, and FD-E perturbs only the head argument (S9).
  - The batch SGD step-size note (S8).
- **§8.** Relaxed atomic accesses in the in-place mode (N8), and the balance comparison with batch mode (S5).
- **§11.** The Levenberg-Marquardt constants are marked Choice or cited (finding 6), and `fit_ab` gets a seam that reports iterations and exit reason (S10).
- **§13.** The final write is outside `parallel_for_safe` (S7); the backend check (N15).
- **§15.** Aligned with the PL.2 seam of `938bc3a` (S1-S3):
  - the real check order;
  - `check_arguments` validates `rng_type` itself;
  - the init arrives as found and is sliced in `compute_layout`;
  - `compute_layout` returns `(coords, resolved)`;
  - the record keeps the raw keys of both engines and adds `resolved_*`.

  Also: binding arguments have no defaults (finding 4); binding types and the seed modulo $2^{64}$ (N12); the engine resolution for D9 is a PL.4 change (N13); warnings versus `verbose` (N19).
- **§16.**
  - U1 (S10), U3 (S9), U7 (N10), U8 (S7), U10 (S6), U11 (N9) and U12 (S11d) are revised.
  - New: U14 quality regression, U15 resolved values, U16 in-place semantics (S11), P12 quality twin, P13 the attraction switch.
  - New §16.3, the PL.5 gate obligations: both factors, batch SGD, and a step-size observation (S5, S8).
- **§17.** Engine-specific ranges are prefixed "actionet:" (N11).

**Review items not applied:**
- **N16** (early validation in `run_actionet`): outside PL.4's files. `pipeline.py` is limited to D9 and the engine resolution it needs. It is a possible follow-up for the orchestrator.
- **N17** (an integer-based D9 jitter): the approved D9 and the PL.1 brief specify a numpy `default_rng` draw. numpy has kept `Generator.normal` unchanged since 1.17. A future change would show as a golden difference in PL.6 and can be handled then.
- **S4, last bullet** (who compares the spec with uwot): resolved by the provenance review of §18. No text change needed.

---

## 1. Provenance and firewall

### 1.1 Firewall declaration

- **Not opened, read, grepped or viewed through git history** by the spec author, in the draft or in this revision:
  - `src/libactionet/include/extern/uwot/` and `src/libactionet/include/extern/pcg/`;
  - `src/libactionet/src/visualization/{_UmapFactory.hpp, _uwot_rng.hpp, _uwot_parallel.hpp, uwot_actionet.cpp, find_ab.cpp, layout_network.cpp}`;
  - `src/libactionet/include/visualization/{uwot_actionet.hpp, UwotArgs.hpp, OptimizerArgs.hpp, find_ab.hpp, layout_network.hpp}`;
  - `src/libactionet/_EXCLUDE/`;
  - `src/actionet/bindings/wp_layout_uwot.cpp` and its history;
  - `src/actionet/bindings/wp_visualization.cpp`, including its history before `b842715`, when PL.2 moved the uwot binding out of it.

  **The spec author confirms that `wp_layout_uwot.cpp` was never opened.** No `git log -p`, `git show`, `git cat-file` or `git blame` was run.
- **No uwot or umappp material in any form** (repository, CRAN, documentation, blog posts) was fetched or read. No other GPL source was read.
- **Disclosure: the draft's three searches, as they actually ran** (corrected after provenance finding 2).

  The draft transcribed the alternations in commands 1 and 2 as a bare `|`. The commands actually run used `\|`, which is alternation in this environment's basic regular expressions (GNU grep, and ugrep with `-G`). The provenance reviewer re-ran the transcription, in which `|` is literal, and so found both filters to be no-ops (§18, finding 2). As actually run:
  1. `grep -rn "stderr_printf" include/ --include=*.hpp | grep -v "extern/uwot\|extern/pcg\|uwot_actionet\|UwotArgs\|OptimizerArgs\|find_ab\|layout_network" | head -5` (in `src/libactionet`).
     - The search returned the `.hpp` lines that contain `stderr_printf`. No scope file has one (the reviewer's re-run confirms this), so the filter had nothing to remove.
     - `head -5` displayed five lines of `include/libactionet_config.hpp`, `include/decomposition/halko_driver.hpp` and `include/decomposition/lanczos_driver.hpp`.
  2. `grep -rn "\.verbose\b\|pol\.seed\|policy\.seed\|\.seed\b" src include --include=*.cpp --include=*.hpp | grep -v "extern/\|uwot\|UwotArgs\|OptimizerArgs\|find_ab\|layout_network\|_UmapFactory\|_EXCLUDE" | head -30` (in `src/libactionet`).
     - The search matched lines in non-scope files and, according to the reviewer, three lines in two scope files (`src/visualization/_uwot_rng.hpp`, `src/visualization/uwot_actionet.cpp`).
     - The filter's alternation worked and removed those three lines before display. The displayed output held only lines of `src/tools/guide_calling.cpp`, `src/network/{build_network, label_propagation}.cpp`, `src/action/{action_decomp, action_post}.cpp`, `src/decomposition/{svd_lanczos, svd_halko}.cpp` and `include/decomposition/{lanczos_driver, halko_driver}.hpp`.
     - The scope files were therefore searched, and only the display was filtered. That is the practice §1.4 now forbids.
  3. `grep -rn "make_policy" src/actionet/bindings/*.cpp | head -5`. Its file list included `wp_visualization.cpp` and `wp_layout_uwot.cpp`. Neither has a `make_policy` line, so the output held only lines of `wp_action.cpp` and `wp_network.cpp`.

  **No line of a scope file was ever displayed to the spec author.** The reviewer judged that even the lines command 2 matched carry no algorithm, constant or wording (§18, finding 2).
- **This revision's searches** named only allowed files at the search stage. No directory containing a scope file was searched.
- Every formula and constant below is cited to a source in §1.2, or is marked **Choice:**.

### 1.2 Citation keys

- **[UMAP]** L. McInnes, J. Healy, J. Melville (2018), *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction*, arXiv:1802.03426.
  - §2.3 (Definition 10, fuzzy set cross entropy);
  - §3.2 (graph layout, forces, ε = 0.001);
  - §4.1 (Definition 11, Φ and Ψ, nonlinear least-squares fit of a, b; Eq. (1); Algorithm 5, SGD with edge and negative sampling and a linearly decaying learning rate).
- **[UL]** umap-learn, BSD-3-Clause, https://github.com/lmcinnes/umap, tag `release-0.5.7`:
  - [UL-lay] `umap/layouts.py`: `clip`, `rdist`, `_optimize_layout_euclidean_single_epoch`, `optimize_layout_euclidean`.
  - [UL-umap] `umap/umap_.py`: `find_ab_params`, `make_epochs_per_sample`, `simplicial_set_embedding`, `noisy_scale_coords`, `compute_membership_strengths`, `fuzzy_simplicial_set`, `UMAP._validate_parameters`, `UMAP.fit`.
- **[LV]** J. Tang, J. Liu, M. Zhang, Q. Mei (2016), *Visualizing Large-scale and High-dimensional Data*, WWW '16, arXiv:1602.00370.
  - §3.2 (Eq. (3) edge probability, Eq. (5) likelihood with γ, Eq. (6) negative sampling);
  - §4.3 (ρ_t = ρ(1 − t/T) with T the total number of samples, M = 5, γ = 7).
- **[LV-code]** LargeVis reference implementation, Apache-2.0, https://github.com/lferry007/LargeVis, `Linux/LargeVis.cpp`, `visualize_thread`.
- **[ADAM]** D. P. Kingma, J. Ba (2015), *Adam: A Method for Stochastic Optimization*, ICLR 2015, arXiv:1412.6980, §2, Algorithm 1.
- **[SM64]** G. L. Steele, D. Lea, C. H. Flood (2014), *Fast splittable pseudorandom number generators*, OOPSLA 2014; S. Vigna, `splitmix64.c` (public domain), https://prng.di.unimi.it/splitmix64.c.
- **[LEM]** D. Lemire (2019), *Fast Random Integer Generation in an Interval*, ACM TOMACS 29(1), arXiv:1805.10941.
- **[LM]** K. Levenberg (1944), *A method for the solution of certain non-linear problems in least squares*, Q. Appl. Math. 2:164-168; D. W. Marquardt (1963), *An algorithm for least-squares estimation of nonlinear parameters*, J. SIAM 11(2):431-441.

### 1.3 Sources consulted (exactly what was read)

The web tool returns a model-written summary of a page, with short excerpts. It does not return files verbatim. The spec author therefore saw summaries and short excerpts of the umap-learn and LargeVis files, not the full text.

**Web (draft):**
1. https://raw.githubusercontent.com/lmcinnes/umap/master/umap/layouts.py (first 100,000 characters, summary). Superseded by item 2 because `master` has restructured the optimizer.
2. https://raw.githubusercontent.com/lmcinnes/umap/release-0.5.7/umap/layouts.py (summary of the functions in [UL-lay]).
3. https://raw.githubusercontent.com/lmcinnes/umap/release-0.5.7/umap/umap_.py: three reads (from character 0, 60,000 and 100,000), summaries of the functions in [UL-umap].
4. https://raw.githubusercontent.com/lferry007/LargeVis/master/Linux/LargeVis.cpp (summary of `visualize_thread`, `init_alias_table`, `init_neg_table`, `sample_an_edge`, `run`).
5. https://ar5iv.labs.arxiv.org/html/1602.00370 (LargeVis paper, section and equation numbers).
6. https://arxiv.org/pdf/1802.03426 (fetched, not readable as text) and https://ar5iv.labs.arxiv.org/html/1802.03426 (UMAP paper, section numbers).
7. https://prng.di.unimi.it/splitmix64.c (constants and license).
8. https://arxiv.org/abs/1805.10941 (Lemire, title and venue).
9. https://ar5iv.labs.arxiv.org/html/1412.6980v9 and neighbours (Adam): no content was returned. Adam's Algorithm 1 is cited from the published paper. The provenance reviewer and the technical reviewer both checked §9.3 against it.
10. [LM]: not consulted online. The damped normal equations in §11 are Marquardt's textbook form, validated numerically (§11.4). The factor 10 of §11.4 is cited from [LM] without being re-read in this session.

**Reviews (revision 1):**
- §18 of this file (the provenance reviewer's findings, which cite uwot by file and line only; none of those locations was looked up);
- `plans/core_cleanup/PL_umap_layout_spec_techreview.md`.

**ACTIONet files (all outside the licensing scope):**
- Draft:
  - `AGENTS.md`; `context/AGENT_PLAYBOOK.md`; `context/PROJECT_CONTEXT.md`;
  - `context/DECISIONS.md`: "Graph weights are float32", "Network determinism", "Thread count follows the OpenMP runtime", "Portable build defaults" (by grep), "Parallel execution and the Python/C++ boundary" (all four subsections), and "Parameter records in `uns`";
  - `plans/core_cleanup/PL_umap_layout.md`, `plans/core_cleanup/PI_lanczos_spec.md`;
  - `src/actionet/visualization/layout.py` (as of the draft), `src/actionet/pipeline.py` (lines 280-380 and a grep), `src/actionet/tools/scale.py`;
  - `src/libactionet/include/core/{execution_policy.hpp, parallel.hpp, views.hpp, checks.hpp}`; `include/core/views_arma.hpp` (lines 135-170 and a grep); `include/kernels/sparse_kernels.hpp` (lines 30-60); `src/kernels/sparse_kernels.cpp` (lines 605-661); `src/network/network_measures.cpp`; `include/libactionet_config.hpp` (lines 50-75);
  - `src/actionet/bindings/wp_utils.h` (lines 80-200), `src/actionet/bindings/wp_network.cpp` (lines 60-80);
  - greps of the `CMakeLists.txt` files for compiler flags, and of `tests/test_parallel_safety.py` and `tests/test_const_inputs.py` for helper names;
  - `../PerturbseqPipeline/src/pertpipeline/stages/secondary_analysis.py` (lines 380-412, and a grep for `rng_type`, `grain_size` and `opt_method`).
- Revision 1:
  - `src/actionet/visualization/layout.py` and `_layout_actionet.py` at `938bc3a`;
  - `src/actionet/pipeline.py` (a grep for `layout_engine`, lines 318-345);
  - `src/actionet/bindings/wp_build_info.cpp` (lines 480-488), and greps of `src/actionet/bindings/_core.cpp` (`init_`) and the parent `CMakeLists.txt` (`WRAPPER_SOURCES`);
  - `src/libactionet/CMakeLists.txt` (a grep for the source globs);
  - `src/libactionet/src/kernels/sparse_kernels.cpp` (`check_indptr_ends`, `check_sparse_input`, `fill_other_format`, `other_format`);
  - `include/core/views_arma.hpp` (`counting_transpose_`, by grep);
  - `include/network/neighbor_graph.hpp` (a grep for the `assembleGraph` contract).

**Computations** (scratch scripts; Python 3.14.5, numpy 2.5.4, scipy 1.18.1):
- the RNG test vectors and χ² values (§10);
- the a/b reference grid and the validation of the LM algorithm (§11), and in revision 1 the iteration bound over a 0.01 grid of μ and the power-of-two scale invariance;
- the float32 schedule replay (§6.4);
- the D9 reference draws (§12);
- in revision 1, the accuracy and overflow thresholds of the $s^{b-1}$ power (§5.5);
- in revision 2:
  - U14's floors on the ring dataset, in every method and mode;
  - the float32 Adam replay that fixes U13(6)'s recipe;
  - the range of the fitted $a$ over `spread` $\in [10^{-3}, 10^{3}]$;
  - the numpy integer-seed behaviour of R1.

**Revision 5 reading and checks** (written by the clean-room implementer, from the user's decision after the Linux check). No source of §1.2 was consulted and no web page was opened: the power of §5.5 is derived here from the IEEE-754 representation of a float and the binomial series, and its bound is computed.
- the brief: the decision, the Linux check's black-box timings (uwot with and without its approximate power, the new engine, a `-march=native` build), and the constraints;
- `plans/core_cleanup/linux_mkl/PL_LINUX_RESULTS.md`, `tests/benchmark_results/core_cleanup/PL_linux/quality/summary.md` (uwot as black-box numbers only), `PL_linux/speed_probe.txt` and `PL_linux/scripts/speed_probe.py`;
- this spec and the parent plan, and the implementation on `feature/umap-layout-impl`; the full list is in the parent plan's Results ("Faster power, clean room");
- computations (scratch scripts, and `tests/umap_power_check.py` and `tests/bench_umap_power.cpp` in libactionet): the count of power calls of the 25k probe ($2.0 \cdot 10^{9}$), the engine's time with nine variants of the power (the float `std::pow` and a wrong no-op floor among them), Remez fits of $\log_2$ and $2^f$ for the rejected polynomial candidate, and the error bound of §5.5.

**Revision 4 reading and checks** (written by the clean-room implementer, from the maintainer's decisions; no formula, constant or source changes):
- the maintainer's brief with the three decisions and their evidence;
- the PL.5 gate results in `tests/benchmark_results/core_cleanup/PL_gate/`: `README.md`, `summary.md` (the sections "Interleaved timing (`timing_approx_pow`)", "Variants" and "Step sizes per epoch"), the folder list of `variants/`, and `addendum/README.md`. They report uwot only as black-box numbers;
- the implementation on `feature/umap-layout-impl` (its own files, §1.4), and the parent plan;
- `context/` of the python repository (the playbook, project context, docstring style, maintainer notes and parts of the decisions), `src/actionet/_warnings.py` and `tests/test_warning_locations.py`;
- a bitwise check in scratch of the implementation before and after the change (§16, parent plan Results).

No web page was consulted for revision 4.

**Revision 3 reading and checks:**
- the clean code review's report, `REVIEW.md`: its findings 1-12 and its "Anything in the spec that now looks wrong" section. It cites the clean-room implementation's files by line; none of them was opened for this revision.
- Two checks in scratch:
  - `-Wpedantic` compiles of a three-line `__atomic_load`/`__atomic_store` file and of an `__int128` file, with g++ 16 and Apple clang. The builtins gave no warning; GCC flagged `__int128`.
  - `write_h5ad` round trips of `uns` integers at the ends of $[-2^{63}, 2^{64})$ and just outside, with anndata.

**Revision 2 reading:**
- the "Revision 1 check" section of `plans/core_cleanup/PL_umap_layout_spec_techreview.md`;
- the technical reviewer's prototype `proto2.py` (its dataset, graph and metric recipe, reused for U14);
- a grep of `include/utils_internal/utils_decomp.hpp` for `fill_standard_normal`.

### 1.4 Rules for the implementer and the code reviewer

**Where.** Work only in the clean-room clone (`../actionet-python-umap-cleanroom`, parent plan "Working setup").

**Files the implementer creates or edits** (PL.3, PL.4):
- New `src/libactionet/include/visualization/umap_layout.hpp`.
- New `src/libactionet/src/visualization/{umap_layout.cpp, _umap_gradients.hpp, _umap_optimizers.hpp, _umap_rng.hpp, umap_curve_fit.hpp, umap_curve_fit.cpp}`. The library's `file(GLOB_RECURSE SOURCES_VISUALIZATION ... src/visualization/*.cpp)` picks the `.cpp` files up, so `src/libactionet/CMakeLists.txt` needs no change.
- New `src/libactionet/tests/test_umap_layout.cpp`, and its registration in `src/libactionet/tests/CMakeLists.txt`.
- Revision 5: new `src/libactionet/tests/umap_power_check.py` (the bound of §5.5) and `src/libactionet/tests/bench_umap_power.cpp` (a benchmark, registered in the same `CMakeLists.txt` without a test).
- `src/libactionet/include/libactionet.hpp`: one include line (`visualization/umap_layout.hpp`).
- Parent `CMakeLists.txt`: add `src/actionet/bindings/wp_layout_umap.cpp` to `WRAPPER_SOURCES`, unconditionally.
- `src/actionet/bindings/_core.cpp`: one init call for the new binding, and its declaration.
- `src/actionet/bindings/wp_build_info.cpp`: append `"actionet"` to `layout_engines`, unconditionally. Today only `"uwot"` is listed, under `#if !defined(LIBACTIONET_NO_UWOT)`.
- New `src/actionet/bindings/wp_layout_umap.cpp`.
- `src/actionet/visualization/_layout_actionet.py`.
- `src/actionet/pipeline.py`: D9 and the engine resolution it needs (§12.3, §15.1), nothing else.
- New `tests/test_layout_network.py`.

**Files the implementer may read:**
- this specification;
- the sources of §1.2;
- `src/actionet/visualization/layout.py`, `src/actionet/bindings/{wp_utils.h, wp_utils.cpp, wp_network.cpp}`;
- the libactionet core headers (`include/core/*.hpp`), `include/kernels/sparse_kernels.hpp`, `include/libactionet_config.hpp`, `src/network/network_measures.cpp` (the pattern), `include/network/neighbor_graph.hpp`;
- `src/actionet/tools/scale.py`;
- the test suites and their helpers, among them `src/libactionet/tests/test_common.hpp`, `tests/conftest.py`, `tests/test_parallel_safety.py`, `tests/test_const_inputs.py`, `tests/backed/test_run_actionet_persist.py`;
- any other file present in the clean-room clone. Its sparse patterns leave the scope files out.

**Off limits:**
- every path of §1.1, including `wp_layout_uwot.cpp`;
- all git history of the scope files, of `wp_layout_uwot.cpp`, and of `wp_visualization.cpp` before `b842715`;
- web copies of uwot and umappp;
- anything the clone's sparse patterns leave out.

**Rules:**
- **Searching.** Searches leave off-limits paths out **at the search stage**, with `--exclude-dir`, `--exclude`, or by naming only allowed paths. They never filter the output afterwards (provenance finding 2).
- **Identifiers.** C++ identifiers use this spec's symbols (§2.3, §4.4) or names of the implementer's own. Names inside quotations from [UL] are there to trace a citation and are not used as identifiers. The public parameter names of §3.2 are exempt (provenance finding 3).
- **Portability** (code review, finding 10).
  - The engine is standard C++17, with no compiler extensions that `-Wpedantic` flags, such as `__int128`. This matters for Stage 3's R package under pedantic CRAN checks.
  - Overflow-safe size and stride checks are done in uint64, with divisions or explicit overflow tests (§3.4 V4).
  - §8.2's `__atomic_load`/`__atomic_store` builtins are allowed: they compile without a `-Wpedantic` warning under g++ 16 and Apple clang (checked for revision 3). A `std::atomic<float>` buffer is an equivalent standard alternative.
- **Sources log.** Record every source consulted in the parent plan's "Results". If umap-learn source was used, Stage 3 credits it (BSD-3) in `THIRD_PARTY_NOTICES.md`.

---

## 2. Scope, method overview and terminology

### 2.1 Scope

The engine computes a low-dimensional embedding $Y \in \mathbb{R}^{n \times d}$ of a weighted directed graph $G$ ($n$ vertices) by stochastic optimization of the UMAP objective [UMAP §2.3, §4.1], or of the LargeVis objective [LV §3.2], from a caller-supplied initial embedding. It does not build the graph, symmetrize it, or compute an initialization (spectral or otherwise). Those belong to the caller.

### 2.2 Method overview

1. **Prepare edges** (§4): read the CSR rows of $G$ once, validate them, drop self loops and zero weights, prune weak edges (`w < w_max / N`), and store one 16-byte record per kept edge with its sampling period $T_q = w_{\max} / w_q$.
2. **Fit** $a, b$ (§11) if the method is `umap` and the caller did not give them.
3. **Run $N$ epochs** (§6). In epoch $e$, each edge that is due contributes one attractive term and a number of repulsive terms against uniformly drawn vertices. The draws are counter-based (§10).
   - **Batch mode** (`batch = true`, default; §7): all terms are evaluated at the coordinates of the start of the epoch and summed per head vertex, the attraction weighted by $\eta$ = `batch_attraction_scale` (default 2; always 2 from Python). One Adam step (§9.3) is then applied to all coordinates. The result is bitwise identical for every thread count.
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
| $T_q$ | sampling period of edge $q$ in epochs, $w_{\max}/w_q$ (record field `period`) |
| $N$ | resolved number of epochs (§6.1) |
| $e$ | epoch index, $0 \le e < N$. $t = e + 1$ is the epoch's *time* (§6.2) |
| $r$ | `negative_sample_rate` |
| $\gamma$ | `repulsion_strength` |
| $\eta$ | `batch_attraction_scale` (batch mode only; §7.2). Always 2 from Python |
| $n_{\text{draw}}$ | number of negatives drawn for a due edge in one epoch (§6.4) |
| $\sigma$ | index of a negative draw, $0 \le \sigma < n_{\text{draw}}$ |
| $Y$, $\hat{Y}$ | float32 working coordinates (row $y_i \in \mathbb{R}^d$); $\hat{Y}$ = $Y$ at the start of the current epoch |
| $\Delta$, $s$ | $\Delta = y_i - y_t$ for a head $i$ and partner $t$; $s = \lVert \Delta \rVert_2^2$ |
| `grad` | the batch-mode gradient accumulator, $n \times d$ float32 |
| $J_e$ | the epoch objective of batch mode (§7.2) |

### 2.4 Summary of differences from umap-learn

| Topic | [UL] | This spec |
|---|---|---|
| Epoch numbering | epochs `0 .. N-1`, epoch 0 samples nothing | $t = e + 1$; epoch $e$ behaves as [UL]'s epoch $e + 1$; $N$ productive epochs (§6.2) |
| Pruning | only if the epoch count exceeds 10, else with the default epochs | always `w < w_max / N` (**Design over [UL]**, §4.3) |
| a/b grid | `linspace(0, 3*spread, 300)`, includes 0 | 300 points in $(0, 3\,\text{spread}]$ (**Design over [UL]**, §11.1) |
| `min_dist` limit | `min_dist <= spread` | `min_dist <= 2 * spread`, only when fitting (§11.3) |
| Initial rescale | every init is rescaled to $[0, 10]$ per column | no rescaling (§12.2) |
| Random numbers | Tausworthe generator states | SplitMix64 finalizer on $(\text{seed}, e, q, \sigma)$ (**Design**, §10) |
| Update | in place, tail moved too | batch mode (default, **Design**), attraction factor 2; or in place (§8) |
| Optimizer | SGD | Adam in batch mode, SGD in place (**Design**, §9; batch SGD removed in revision 4) |
| LargeVis | not provided | [LV-code] gradient constants, clip 4, uniform negatives (§5.4) |

### 2.5 Maintainer decisions (user, 2026-12-31)

The draft's open questions, as decided.

- **Q1 — Batch attraction scale: factor 2.**
  - The default is `kBatchAttractionScale = 2`, held in the new field `UmapLayoutParams::batch_attraction_scale` (double, default 2.0; §3.2). It matches umap-learn's balance and the spec's own in-place mode (§7.2, §8.1).
  - PL.5 also measures factor 1, without a public parameter:
    - the binding takes the field as an argument;
    - `_layout_actionet.py` passes 2.0 unless the private environment switch `ACTIONET_LAYOUT_ATTRACTION_SCALE` is set. The switch is benchmark-only, validated finite and $> 0$ (§15.2), and removed once PL.5 fixes the value. While it exists, the value used is recorded as `resolved_batch_attraction_scale` in batch mode (§15.4; technical review R4).
  - **Revision 4 (maintainer, 2027-01-01):** PL.5 measured both factors and the default stays 2 (§7.2). The switch, the binding's argument and the record key are removed. Python always uses 2; the field stays in `UmapLayoutParams` for the C++ tests and for R.
- **Q2 — LargeVis: keep the spec.** Clip 4, uniform negatives, $\gamma$ = `repulsion_strength` (default 1) (§5.4, with the corrected rationale).
- **Q3 — Accepted.** `params.seed` is used and `ExecutionPolicy::seed` is ignored; verbose is `params.verbose && pol.verbose` (§3.2, §3.7).
- **Q4 — Accepted.** `min_dist <= 2 * spread` when fitting (§11.3).
- **Q5 — Accepted.** Strict a/b rule: both zero or both positive (§3.2).
- **Q6 — Accepted.** `negative_sample_rate <= 100` (§10.2).
- **Q7 — Accepted.** The binding reads the init in its own dtype and strides (`held_dense_any`; §15.3). The PL.2 seam passes it on unconverted.
- **Q8 — Accepted.** $N$ productive epochs (§6.2).
- **Q9 — Accepted.** Self loops dropped (§4.2). ACTIONet graphs have none (§4.5).

---

## 3. Public interfaces and contracts

### 3.1 Header `include/visualization/umap_layout.hpp`

The header includes `core/execution_policy.hpp`, `core/views.hpp` and Armadillo (for the arma overload). It declares, in `namespace actionet`:

```cpp
enum class UmapMethod : std::uint8_t { Umap = 0, Tumap = 1, LargeVis = 2 };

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
- **Choice:** `resolveUmapLayout` is an addition to the Design's surface. It validates `params` (§3.4 V1) and returns the values that `layoutUmap` will use. The binding returns them to Python for the parameter record (§15.4) without changing `layoutUmap`'s `void` signature. `layoutUmap` must use exactly the values `resolveUmapLayout` returns for the same `params` and `n` (tested by U15).
- The arma overload builds `view_of(G)` (a CSC view with uint64 indices, `core/views_arma.hpp`) and `view_of(init)`, allocates `arma::mat out(n, d)`, calls the view overload with a writable view of `out`, and returns `out`. It exists for the R glue in Stage 3.
- The header's documentation notes that the engine prints progress to **stderr** (parent plan, P6.9), although `ExecutionPolicy::verbose`'s comment speaks of stdout and other modules print there (N3).
- `layoutNetwork` (uwot) is not changed by PL.3.

### 3.2 `UmapLayoutParams` fields

Defaults match the public Python defaults of `layout_network` wherever the parameter exists there. `FLT_MIN` and `FLT_MAX` are the float limits ($\approx 1.18 \cdot 10^{-38}$ and $3.40 \cdot 10^{38}$).

| Field | Type | Default | Valid values | Python name |
|---|---|---|---|---|
| `method` | `UmapMethod` | `Umap` | `Umap`, `Tumap`, `LargeVis` | `method` |
| `n_components` | `int` | `2` | $\ge 1$ | `n_components` |
| `spread` | `double` | `1.0` | finite, $10^{-3} \le \cdot \le 10^{3}$ | `spread` |
| `min_dist` | `double` | `1.0` | finite, $\ge 0$; $\le 2\,\text{spread}$ when $a, b$ are fitted (§11.3) | `min_dist` |
| `a` | `double` | `0.0` | see the rule below | `a` |
| `b` | `double` | `0.0` | see the rule below | `b` |
| `n_epochs` | `int` | `0` | `0` (auto, §6.1) or $1 \le N \le 2^{16} = 65{,}536$ | `n_epochs` |
| `learning_rate` | `double` | `1.0` | finite, $0 < \cdot \le 10^{6}$ | `learning_rate` |
| `repulsion_strength` | `double` | `1.0` | $0$, or $10^{-30} \le \gamma \le 10^{6}$ | `repulsion_strength` |
| `negative_sample_rate` | `double` | `3.0` | finite, $10^{-6} \le r \le 100$ | `negative_sample_rate` |
| `batch` | `bool` | `true` | `true`: batch mode with Adam (§7, §9.3); `false`: in place with SGD (§8) | `batch` |
| `alpha` | `double` | `-1.0` | finite and $\ne 0$; negative means "use `learning_rate`"; if positive, $\le 10^{6}$ | `alpha` |
| `beta1` | `double` | `0.5` | finite, $[0, 1)$ | `beta1` |
| `beta2` | `double` | `0.9` | finite, $[0, 1)$ | `beta2` |
| `eps` | `double` | `1e-7` | finite, $\text{FLT\_MIN} \le \cdot \le 1$ | `eps` |
| `batch_attraction_scale` | `double` | `2.0` (`kBatchAttractionScale`) | finite, $0 < \eta \le 10^{6}$ | none (Python always uses 2) |
| `seed` | `std::uint64_t` | `0` | any | `seed` |
| `verbose` | `bool` | `true` | | `verbose` |

**Revision 4.** The fields `approx_pow` and `optimizer` (with the enum `UmapOptimizer`) are removed. The power is always exact (§5.5), batch mode steps with Adam and the in-place mode with SGD (§9). Python's `approx_pow` and `opt_method` are handled by `compute_layout` (§15.2). **Revision 5:** the power is computed from tables, within one unit in the last place, still by one code path and without a field (§5.5).

**Float-safe ranges (S6).** The engine rounds these values to float.
- `eps` $\ge$ `FLT_MIN` keeps $\epsilon_f > 0$, so Adam never computes $0/(0 + 0)$.
- The caps on `learning_rate`, `alpha` and `batch_attraction_scale` keep $\alpha_e$ and $\eta$ finite and far from overflow.
- `negative_sample_rate` $\ge 10^{-6}$ keeps the negative period $T_q / r \le 2^{16} \cdot 10^{6}$ finite.
- **No silent 0 or infinity in float** (technical review R5). The bounds on `spread`, the given `a` and `b`, and `repulsion_strength` make $a_f$, $b_f$, $\gamma_f$, $C_{\text{att}}$ and $C_{\text{rep}}$ (§5.1) normal, finite floats:
  - `spread` in $[10^{-3}, 10^{3}]$ keeps every fitted $a$ within $[1.9 \cdot 10^{-27}, 9.7 \cdot 10^{19}]$ over the fit domain $\mu \in [0, 2]$ (measured; §11.3). At `spread` $= 10^{-6}$ and $\mu = 2$ the fitted $a$ would be $2 \cdot 10^{43}$, infinite as a float.
  - Given `a` in $[10^{-30}, 10^{30}]$ and `b` in $[10^{-3}, 16]$ keep $2ab$ within $[2 \cdot 10^{-33}, 3.2 \cdot 10^{31}]$. The cap 16 is four times the largest fitted $b$ (3.89 at $\mu = 2$).
  - `repulsion_strength` 0, or in $[10^{-30}, 10^{6}]$, keeps $2\gamma b$ either 0 or within $[2 \cdot 10^{-33}, 3.2 \cdot 10^{7}]$.
  - Without these bounds, a value could round to 0, so that its force silently vanishes, or to infinity, so that every component clips to $\pm 4$ or the layout freezes. Both results would be finite but meaningless.
  - `resolveUmapLayout` also checks that the fitted $a$ lies in $[10^{-30}, 10^{30}]$ (`std::logic_error` otherwise, impossible under the bounds above).

**Rule for `a` and `b`.**
- Both exactly `0`: fit them from `spread` and `min_dist` (§11), for `method == Umap`.
- Both given: used as given if $10^{-30} \le a \le 10^{30}$ and $10^{-3} \le b \le 16$.
- Anything else (one zero and one not, a negative value, a non-finite value, a given value outside those ranges): `std::invalid_argument`.
- For `Tumap`, $a = b = 1$ whatever the fields hold. For `LargeVis`, $a$ and $b$ are unused. In both cases the fields are still validated by the rule above.
- **Choice:** the rule is stricter than [UL-umap] (`UMAP.fit` refits both when either is `None`). A half-given pair is then an error rather than being silently dropped (Q5, accepted).

**Choice:** `seed` is a field of `UmapLayoutParams`. `ExecutionPolicy::seed` is ignored by `layoutUmap` (Q3, accepted).

**Choice:** `repulsion_strength = 0` is allowed (no repulsion). `beta1`, `beta2`, `eps` and `batch_attraction_scale` are validated whatever the mode, so that a call's validity does not depend on another field.

### 3.3 `resolveUmapLayout(params, n_vertices)`

1. Validate `params` (§3.4 V1). Throw `std::invalid_argument` on any violation.
2. $N$ = `params.n_epochs` if it is $> 0$, else 500 if `n_vertices` $\le 10{,}000$, else 200 (§6.1).
3. $(a, b)$:
   - `Umap` with both zero: `fit_ab(spread, min_dist)` (§11);
   - `Umap` with both positive: as given;
   - `Tumap`: $(1, 1)$;
   - `LargeVis`: $(0, 0)$.
4. $\alpha_0$ = `alpha` if `alpha > 0`, else `learning_rate` (§9.1).

It is cheap (one fit of 300 points, well under 1 ms) and has no side effects.

### 3.4 Input validation

All violations throw `std::invalid_argument` (through `actionet::throw_if`, `core/checks.hpp`), with messages that start with `"layoutUmap: "` and name the argument. The checks run in this order. V0 to V4 run before any allocation proportional to $n$ or nnz.

**V0 — policy:** `pol.backend == Backend::Cpu`. A value cast from an integer may be another value (N15).

**V1 — parameters** (`resolveUmapLayout`):
- `method` holds one of its enumerators (a value cast from an integer may not).
- Each field is within its range in §3.2, including the rule for `a` and `b`.
- When fitting: `min_dist <= 2 * spread` (§11.3).

**V2 — graph shape:**
- `kernels::check_sparse_input(G, "layoutUmap")`. This covers the view's structure and dtypes, and also checks, serially, that `indptr[0] == 0`, `indptr[outer] == nnz` and that `indptr` is non-decreasing (`check_indptr_ends`, `sparse_kernels.cpp`).
- `G.rows == G.cols`; $n = $ `G.rows` $< 2^{32}$.
- `G.nnz` $< 2^{36}$ (the RNG counter field of §10.2).
- Index dtype int32, int64 or uint64, the same for `indptr` and `indices` (`with_indices`).
- Values float32, float64, or implicit ones (`values == nullptr`).

**V3 — init:**
- `validate(init, ...)`; `is_floating(init.dtype)`; `init.rows == n`; `init.cols >= d`. Any strides.

**V4 — out:**
- `out.dtype == F64`, `out.writable`, `out.rows == n`, `out.cols == d`.
- **Empty views** (revised in revision 3, code review finding 8). If $n \cdot d = 0$, `out` is accepted whatever its strides and data pointer, and the distinct-element and overlap checks are skipped: nothing is written.
- **Distinct elements.** The stride of a length-1 axis is ignored, because it addresses no second element. numpy can produce a valid $1 \times d$ or $n \times 1$ view whose length-1 axis carries an arbitrary stride. The view must satisfy:
  - if $n = 1$ and $d = 1$: nothing further;
  - if $n = 1$, $d > 1$: `cs != 0`;
  - if $n > 1$, $d = 1$: `rs != 0`;
  - if $n > 1$ and $d > 1$: `rs != 0`, `cs != 0`, and (`|rs| >= d * |cs|` or `|cs| >= n * |rs|`).

  This covers C order, F order, and their slices with any sign of step.
  - The comparisons are done exactly in uint64 without products that can overflow: $|rs| \ge d\,|cs|$ as `|rs| / d >= |cs|` (integer division, exact for this test), and likewise for the other side (N5).
  - No 128-bit or other compiler-extension arithmetic is used (§1.4).
- **No overlap:** the byte range of `out` (from its strides, ignoring the stride of a length-1 axis) must not intersect the byte ranges of `init`, `G.indptr` ($n + 1$ entries), `G.indices` and `G.values` (nnz entries each).
  - The engine needs its own byte-range helper. `overlaps` in `sparse_kernels.cpp` is file-local and takes an `arma::mat` (N4).
  - Extents are computed in uint64 with explicit overflow tests. A view whose extent does not fit in 64 bits cannot describe real memory and is rejected with `std::invalid_argument`. After V2 ($n < 2^{32}$) and the shape checks, the extent of any view over real memory fits.

**V5 — contents:**
- Every inner index lies in $[0, n)$.
- Every stored value is finite and $\ge 0$. This covers all stored entries, including explicit zeros and self loops.
- Every `init(i, c)` with $c < d$ is finite and $|\text{init}(i, c)| \le$ `FLT_MAX`. Columns $c \ge d$ are not read.

V5 runs inside the parallel passes (§4.2, §12.1). An error found there is captured by `parallel_for_safe` and rethrown after the region. If several rows are invalid, which message is reported may depend on the threads. The exception type does not.

For CSC input, V5 on the graph runs over the CSC arrays **before** the conversion of §4.1. `other_format`'s counting transpose also range-checks the indices before it scatters, so memory safety does not depend on this pre-pass. The pre-pass exists so that every graph error carries the `"layoutUmap: "` prefix and is found before the copy is allocated, and for the weight checks (N4).

### 3.5 Output contract

- On return, `out(i, c)` = `(double) Y[i][c]` for all $i < n$, $c < d$, where $Y$ is the float32 state after epoch $N - 1$. Every value is finite.
- **Divergence guard.** **Choice:** before the write, the engine checks that every $Y[i][c]$ is finite. If one is not, it throws `std::runtime_error` (`RuntimeError` in Python) naming `alpha`/`learning_rate` as the usual cause, and leaves `out` unmodified.
  - The clip (§5.1) and the ranges of §3.2 rule out NaN from $0/0$ or $\infty \cdot 0$.
  - The guard covers optimizer divergence under extreme but valid parameters, e.g. Adam with $\beta_1^2 \ge \beta_2$ and a tiny `eps`.
  - The guard may run in a `parallel_for_safe` region. It runs before the write.
- `out` is written only after the guard, by a **plain loop that has no cancellation check and cannot throw** (S7): serial, or `#pragma omp parallel for` without `parallel_for_safe`. If any exception is thrown, including `Cancelled`, `out` is left unmodified. The write is never partial.
- The run always performs $N$ epochs. There is no early stopping.
- **Isolated vertices.** A vertex with no kept out-edge (an isolated vertex, or one whose edges were all pruned) keeps the **value** `(double)(float) init(i, c)` in batch mode. In in-place mode the same holds unless it is the tail of a kept edge of another row.
  - The value is kept, not necessarily the bits (revised in revision 3, code review finding 9). Batch mode still applies the optimizer step $y + \alpha_e \cdot 0$ to such a vertex, and $-0.0 + 0.0 = +0.0$, so an init of $-0.0$ can come out as $+0.0$.
  - Tests compare these values with `==`.
  - In-place mode never touches an isolated vertex, so there its bits are kept.
- $n = 0$: returns at once, `out` is $0 \times d$. If no edge is kept ($m = 0$): no epoch is run and `out` = `(double)(float) init[:, :d]`, bit for bit.

### 3.6 Const-ness and aliasing

- `G` and `init` are read through const views and are never written ("Boundary views alias only into const consumers", `DECISIONS.md`). The engine makes no copy of `G` except the one-time CSC-to-CSR conversion (§4.1).
- `out` must not alias any input (V4).
- `params` and `pol` are taken by const reference and not retained after the call.

### 3.7 Verbose contract

- **Choice:** the engine prints if and only if `params.verbose && pol.verbose` (Q3, accepted). The binding sets both from Python's `verbose` (`make_policy(thread_no, verbose)`, `wp_utils.h`). Either switch silences the engine.
- All output goes to stderr through `stderr_printf`, from the calling thread only, and never inside a parallel region.
  - In R builds `stderr_printf` is `REprintf`, followed by `FLUSH` (`R_FlushConsole`).
  - Elsewhere `FLUSH` flushes stdout only (`libactionet_config.hpp`). stderr is unbuffered, so no flush is needed; `fflush(stderr)` may be used (N2).
- Content: one header line (method, $n$, $m$ kept of nnz stored, $d$, $a$, $b$, $N$, the mode with its optimizer, i.e. Adam in batch mode or SGD in place, and $\eta$ in batch mode), then at most 10 progress lines. Progress is printed after the epochs $e$ with $e + 1 = \lceil kN/10 \rceil$ for $k = 1, \dots, 10$ (duplicates printed once). The exact wording is not a contract.
- When not printing: **nothing** is written to stdout or stderr by the engine.

---

## 4. Edge preparation

### 4.1 CSR access

- CSR input is read in place through `with_indices`, with no copy.
- CSC input is converted once to CSR with `kernels::other_format(G, pol)`, after V5 has run over the CSC arrays (§3.4). It costs:
  - 8 (float32) or 12 (float64) bytes per stored entry with int32 indices. Add 4 with the int64 indices used at $2^{31}$ entries or more; subtract 4 with implicit ones;
  - $4(n + 1)$ or $8(n + 1)$ bytes for `indptr`;
  - transiently, the counting transpose's per-task column histograms: $n_{\text{tasks}} \cdot n$ counts with $n_{\text{tasks}} \le \min(\text{threads}, \text{nnz}/n)$, so at most $\min(\text{threads} \cdot n, \text{nnz})$ counts (N6).

  All of it is freed when §4.4 is done.
- Implicit ones (`values == nullptr`) give $w = 1$ for every entry.
- Weights are read as double. Widening float32 is exact.
- The result of §4.4 is identical for a CSR input and the CSC input of the same matrix when both are canonical. For canonical input, the conversion yields the canonical CSR arrays, so the same entries come in the same order.

**Choice:** duplicate entries (non-canonical input) are not merged by the engine: each stored entry is its own edge. The Python binding canonicalizes non-canonical input, summing duplicates (`held_sparse`; `DECISIONS.md`, "Non-canonical sparse input is canonicalized"). This matches [UL-umap] `simplicial_set_embedding` (`graph.sum_duplicates()`).

### 4.2 Candidates and $w_{\max}$ (pass 1, parallel over rows)

For each stored entry $p$ of row $i$, with tail $j$ and weight $w$:
- Validate V5 (index range, finite and non-negative weight).
- The entry is a **candidate** if and only if $w > 0$ and $j \ne i$.

Let $w_{\max}$ be the largest candidate weight, and 0 if there is none. A maximum does not depend on the order of evaluation, so any parallel reduction gives the same value.

- **Choice:** explicit zeros are dropped. [UL-umap] eliminates zeros (`eliminate_zeros`), and a zero weight would give an infinite period.
- **Choice:** self loops are dropped, and do not count toward $w_{\max}$ (Q9, accepted). [UL-umap] `compute_membership_strengths` gives a vertex's own neighbor weight 0.0, so UMAP graphs have none. ACTIONet's graphs have none either (§4.5). A self loop would also give an attractive term with $s = 0$, which is zero (§5.1).

### 4.3 Pruning (pass 2, parallel over rows)

If $w_{\max} = 0$, then $m = 0$ (§3.5). Otherwise, with $\theta = w_{\max} / N$ computed in double, a candidate is **kept** if and only if $w \ge \theta$ in double. Equivalently, it is pruned if $w < \theta$, as in [UL-umap] `simplicial_set_embedding`, which zeroes `graph.data < graph.data.max() / float(n_epochs_max)`.

**Design over [UL]:** [UL] prunes with the epoch count only when it exceeds 10, and with the default epochs otherwise. This spec always uses $N$. The pruned edges are exactly those with period $T > N$, which could never be sampled in $N$ epochs (§6.3).

Pass 2 stores the kept count of each row, `count[i]`.

### 4.4 Row offsets and edge records (pass 3, parallel over rows)

- `offsets[0] = 0` and `offsets[i + 1] = offsets[i] + count[i]`, in uint64; $m$ = `offsets[n]`. The prefix sum is exact integer arithmetic, so any method gives the same result.
  - **Test seam:** the offset helper must be callable on synthetic counts whose sum exceeds $2^{32}$ (§16, U9).
- Row $i$'s kept edges occupy positions $q \in [\text{offsets}[i], \text{offsets}[i + 1])$, **in the order of the stored entries**.
- Each kept edge has a 16-byte record. AoS or SoA is left to the implementer; 16 bytes per edge is a requirement.

| Field | Type | Initial value | Source |
|---|---|---|---|
| `tail` | `uint32` | $j$ | |
| `period` ($T_q$) | `float` | `(float)(w_max / w_q)`, the division in double | [UL-umap] `make_epochs_per_sample`, whose value for a positive weight is $w_{\max}/w$ |
| `next_s` | `float` | $T_q$ | [UL-lay] `optimize_layout_euclidean` starts the next-sample epochs at a copy of the periods |
| `next_n` | `float` | $T_q \oslash r_f$ (float division, $r_f$ = `(float) r`) | [UL-lay] starts the next-negative epochs at a copy of the negative periods, period$/r$ |

Here $\oslash$ denotes float division.

- Because $w_q \le w_{\max}$, $T_q \ge 1$. Because $w_q \ge w_{\max} / N$, $T_q \le N$ in exact arithmetic. Float rounding can exceed $N$ by one unit in the last place, in which case the edge is never sampled; this is harmless.
- **Choice:** the record field is named `period`, not after the Adam parameter `eps` or any [UL] name (provenance finding 3).
- Rows without kept edges are empty. Their vertices are still drawn as negatives (§6.5).
- **Memory:** $16m$ bytes of records plus $8(n + 1)$ bytes of offsets. `count` can live in the offsets array.

### 4.5 Symmetric and non-symmetric input

The engine does not symmetrize. Each stored entry $(i, j)$ is a directed edge: in batch mode it contributes an attractive term **to head $i$ only** (§7), and it draws negatives for head $i$ only.

A symmetric graph stores both directions, $(i, j)$ and $(j, i)$, with equal weights. Both directions then have identical $T$ and are due in the same epochs (Proposition B2, §7.2). Sources of such graphs:
- UMAP's fuzzy union ([UL-umap] `fuzzy_simplicial_set`: $A + A^T - A \circ A^T$);
- ACTIONet's own graphs. `assembleGraph` documents its output as a "Symmetric CSR graph (sorted, without diagonal)" (`include/network/neighbor_graph.hpp:60`), so B2 holds for every pipeline graph, and the self-loop rule of §4.2 does not affect them (N18).

For a non-symmetric graph, a vertex is attracted only by its own out-edges in batch mode.

---

## 5. Objective and gradients

### 5.1 Terms and the clip

For a head $i$ and a partner $t$ (a tail $j$ or a negative $k$):
- $\Delta_c = y_{i,c} - y_{t,c}$ in float, for $c = 0, \dots, d - 1$.
- $s = \sum_c \Delta_c^2$, accumulated in float in increasing $c$ [UL-lay] `rdist`.
- **Test seam** (revision 3, code review finding 2). $\Delta$ and $s$ are computed by one internal function, used by both modes and by test replays (U16). A replay that calls it evaluates the same expression shapes as the engine. The review's probe showed that this removes the mismatch under GCC's default contraction.
- If $s = 0$, the term contributes nothing (its coefficient is 0). [UL-lay] uses a zero coefficient when the squared distance is not positive, for both the attractive and the repulsive term.
- Otherwise, the term's contribution to the head's update direction is, per component,
  $$h_c = \operatorname{clip}(\kappa(s)\,\Delta_c),$$
  where $\kappa$ is the attractive coefficient $\kappa_{\text{att}}$ or the repulsive coefficient $\kappa_{\text{rep}}$ of §5.2 to §5.4.

The clip is per component and per term, **before** accumulation [UL-lay] `clip`, with bound $B = 4$ (**Design**):
$$\operatorname{clip}(x) = \begin{cases} 4 & x > 4 \\ -4 & x < -4 \\ 0 & x \text{ is NaN} \\ x & \text{otherwise.} \end{cases}$$

- **In batch mode the clip bounds each term, not the summed step (S8).** A row's clipped terms are summed (§7.1), so a coordinate's gradient can reach $4(\eta\, n_{\text{due}} + n_{\text{rep}})$, with $n_{\text{due}}$ the row's due edges and $n_{\text{rep}}$ its negative draws in the epoch. Batch mode steps with Adam, which normalizes the step (§9.3). A plain SGD step on this sum moves a vertex by up to $\alpha_e$ times that, where in-place SGD moves it by at most $4\alpha_e$ per term and sees its own moves. That is why batch SGD needed a much smaller step size, and failed the PL.5 gate at every step size tried; revision 4 removes it (§9.2). The sum is deliberately not clipped: that would break Proposition B1 (§7.2).
- **Choice:** NaN maps to 0. NaN can arise only from overflow at extreme $s$: $Q$ or $P$ of §5.2 infinite and divided by an infinite denominator, or an infinite coefficient times $\Delta_c = 0$. Two cases:
  - Large $s$, e.g. $s \gtrsim 7 \cdot 10^{12}$ for $b = 4$. The true attractive coefficient tends to 0 there.
  - Subnormal $s$ with $b < 0.14$, which fitted values never have ($b \ge 0.79$ for $\mu \le 2$, §11.5). The points then coincide to float precision.

  Zero keeps coordinates finite. Infinite coefficients with $\Delta_c \ne 0$ clip to $\pm 4$. `std::min`/`std::max` do not map NaN to 0, so they must not be used alone for this clip.
- [UL-lay] applies the clip to the repulsive term only when its coefficient is positive, and uses 0 otherwise. With $\gamma \ge 0$, $\kappa_{\text{rep}} \ge 0$, and $\operatorname{clip}(0) = 0$, so the rule above is the same.
- **Choice:** all term arithmetic is in float. Constants are rounded to float once per call:
  - $a_f$ = `(float) a`, $b_f$ = `(float) b`;
  - $C_{\text{att}}$ = `(float)(2ab)` and $C_{\text{rep}}$ = `(float)(2γb)`, with the products in double;
  - $\varepsilon_f$ = `(float) ε`.

### 5.2 Method `umap`

The low-dimensional similarity is $\Phi(s) = 1/(1 + a\,s^b)$, with $s = \lVert y_i - y_t \rVert^2$ [UMAP §4.1 Definition 11; [UL-umap] `find_ab_params` fits $1/(1 + a x^{2b})$ with $x$ the distance].

Following [UL-lay], which raises the squared distance to $b - 1$ in the attraction and to $b$ in both terms, take the one power on $b - 1$ (provenance finding 5):
$$Q = s^{b - 1} \ (\S 5.5), \qquad P = Q \cdot s \;(= s^b),$$
$$\kappa_{\text{att}}(s) = -\frac{C_{\text{att}}\, Q}{1 + a_f P}, \qquad \kappa_{\text{rep}}(s) = \frac{C_{\text{rep}}}{(\varepsilon_U + s)(1 + a_f P)}, \qquad \varepsilon_U = 0.001.$$

- Sources: [UL-lay] `_optimize_layout_euclidean_single_epoch` gives the attraction coefficient $-2ab\,s^{b-1}/(a s^b + 1)$ and the repulsion coefficient $2\gamma b/((0.001 + s)(a s^b + 1))$. ε = 0.001 also appears in [UMAP §3.2].
- $P = Q \cdot s$ is exact in real arithmetic, and differs from a separate power by a few units in the last place (§5.5).
- Float evaluation order: $Q$; $P = Q \cdot s$; $D = 1 + a_f \cdot P$; $\kappa_{\text{att}} = -((C_{\text{att}} \cdot Q) / D)$; $\kappa_{\text{rep}} = C_{\text{rep}} / ((\varepsilon_U + s) \cdot D)$. Each term computes its own $Q$, $P$ and $D$ from its own $s$. The repulsive term needs $P$, hence $Q$, too.

### 5.3 Method `tumap`

UMAP with $a = b = 1$ (**Design**). No power is computed:
$$\kappa_{\text{att}}(s) = -\frac{2}{1 + s}, \qquad \kappa_{\text{rep}}(s) = \frac{2\gamma_f}{(\varepsilon_U + s)(1 + s)}, \qquad \varepsilon_U = 0.001,$$
with $\gamma_f$ = `(float) γ`, so that $2\gamma_f$ is exact.

### 5.4 Method `largevis`

The kernel is $f(s) = 1/(1 + s)$ [LV §3.2 Eq. (3) with $f(x) = 1/(1 + x^2)$, the best kernel in LV §4.3.1]:
$$\kappa_{\text{att}}(s) = -\frac{2}{1 + s}, \qquad \kappa_{\text{rep}}(s) = \frac{2\gamma_f}{(1 + s)(\varepsilon_L + s)}, \qquad \varepsilon_L = 0.1.$$

- Source: [LV-code] `visualize_thread` uses $-2/(1 + f)$ for the edge and $2\gamma/((1 + f)(0.1 + f))$ for a negative sample, with $f$ the squared distance.
- **Design over [LV-code]:** the clip bound is 4 (the reference uses 5).
- **Choice:** negatives are uniform over all vertices, as for `umap` (§6.5); [LV-code] draws them in proportion to weighted degree$^{0.75}$ and skips a draw equal to the tail (Q2, kept by the maintainer). The reasons:
  - one sampling path for every method;
  - the Design's single bounded draw;
  - [UL]'s behavior.

  Cost is **not** a reason (corrected after N14). An alias table over the $n$ vertices would take about $8n$ bytes, and each draw one counter draw (high 32 bits for the bucket, low 32 bits for the coin). If PL.5 shows `largevis` lagging, degree$^{0.75}$ can be revisited on that basis.
- **Choice:** $\gamma$ is `repulsion_strength` (default 1), for every method. [LV] recommends $\gamma = 7$ (§4.3), which the caller can pass (Q2).
- [LV-code] moves the tail and the negatives too. In batch mode only the head moves (§7); in in-place mode the tail moves and negatives do not (§8), for every method.

### 5.5 The power $Q = s^{b-1}$ (`umap` only)

Let $e = b_f - 1$ in float, with $b_f$ rounded once (§5.1). $e$ is fixed for a call, so the work that depends on it is done once per call, in two tables (revision 5; **Choice**, derived here from the IEEE-754 representation of a float and the binomial series, with no cited source).

**Decomposition.** A float $s > 0$ with exponent field $E \in [1, 254]$ (a normal float) is
$$s = 2^{E - 127}\,\big(c_i + x \cdot 2^{-23}\big), \qquad c_i = 1 + \frac{i + 1/2}{256},$$
where $i$ is its top 8 mantissa bits (the cell, $0 \le i < 256$) and $x$ its low 15 mantissa bits minus $2^{14}$, an integer in $[-2^{14}, 2^{14})$. So, with $r = x\,2^{-23}/c_i$, $|r| \le 2^{-9}$:
$$s^e = 2^{(E-127)e} \cdot c_i^{\,e} \cdot (1 + r)^e, \qquad (1 + r)^e = 1 + e\,r + \tbinom{e}{2} r^2 + \tbinom{e}{3} r^3 + R_4, \quad |R_4| \lesssim \big|\tbinom{e}{4}\big|\, r^4.$$

**Tables** (in double, set up once per call; 10 KB, shared read-only by the threads):
- $S_E = 2^{(E-127)e}$ for $E = 1, \dots, 254$, as `std::exp2((E - 127) * e)`; the product $(E - 127)e$ is exact in double.
- For each cell $i$, the cubic $p_i(x) = c_i^e\,\big(1 + e\,r + \binom{e}{2} r^2 + \binom{e}{3} r^3\big)$ as a polynomial in $x$: with $q_i = 2^{-23}/c_i$ and $C_i = c_i^e$ (`std::pow(c_i, e)` in double), its coefficients are $\pi_{i,0} = C_i$, $\pi_{i,1} = C_i\,e\,q_i$, $\pi_{i,2} = C_i\binom{e}{2}q_i^2$, $\pi_{i,3} = C_i\binom{e}{3}q_i^3$, with $\binom{e}{2} = e(e-1)/2$ and $\binom{e}{3} = \binom{e}{2}(e-2)/3$.

**Evaluation** of one power, from the bits of $s$: $p = \pi_{i,0} + x\,(\pi_{i,1} + x\,(\pi_{i,2} + x\,\pi_{i,3}))$ in double, then $Q$ = `(float)`$(S_E \cdot p)$, rounded once. Overflow gives $+\infty$ and results below `FLT_MIN` round as floats do. Every normal $s$ takes this path; the others (exponent field 0 or 255, or the sign bit set: zero, subnormal, infinite, NaN, negative) take `std::pow(s, e)` with float arguments, as in revisions 1-4. In the engine $s > 0$, so this concerns infinite $s$ and subnormal $s$, which needs two points within about $10^{-19}$ of each other.

**Accuracy** (`tests/umap_power_check.py` in libactionet: every mantissa of $[1, 2)$ and random floats over the whole normal range, 17 exponents per range in its default run, against $s^e$ in long double; the engine's double arithmetic replayed without and with fused multiply-add):
- The truncation $R_4$ contributes at most $1.1 \cdot 10^{-12}$ relative for fitted $b$ ($e \in [-0.21, 2.89]$, §11.5) and $2.0 \cdot 10^{-8}$ for given $b \in [10^{-3}, 16]$ ($e \in [-0.999, 15]$, §3.2); the table entries and the double arithmetic add about $10^{-15}$.
- $Q$: at most $2^{-24} \times 1.0000$ ($5.96 \cdot 10^{-8}$) relative for fitted $b$, at most $2^{-24} \times 1.31$ ($7.8 \cdot 10^{-8}$) for given $b$, and never more than one unit in the last place from the correctly rounded float, with and without fused multiply-add. $P = Q s$ adds one rounding.
- Exact: $Q = 1$ at $s = 1$ and for $e = 0$; $4^{1.5} = 8$.
- The float `std::pow` of revisions 1-4 is within 1 ulp as well (glibc); the two differ on 52 of the 65,536 values of the benchmark (`tests/bench_umap_power.cpp`). U2(5) tests the bound.

**Platforms.** $Q$ no longer depends on the platform's `powf`. The tables come from `std::exp2` and `std::pow` in double, within one unit in the last place of double on glibc and Apple's libm, and the cubic may be contracted to fused multiply-adds (portable arm64 builds do; Apple clang emits three). Either moves the double value by about $10^{-16}$ relative, which changes $Q$ only when $S_E\,p$ lies that close to a float rounding boundary. Layouts still differ across platforms through contraction elsewhere (§13).

**Determinism.** $Q$ is a pure function of $s$ and the call's tables, by the same instructions for every normal $s$, so batch mode stays bitwise identical for every thread count (§7.4).

**Why** (revision 5; parent plan, Results, "Faster power, clean room"). On Linux the float `std::pow` (glibc) cost the engine about 11 ns per power: 40.1 s of a one-thread 25k layout, against 17.7 s for `tumap`, which computes the same terms without a power (2.0 billion powers). Measured in the engine: `exp2f((b_f - 1) * log2f(s))` 41.2 s; a double polynomial of $\log_2$ and $2^f$ (Remez, error $\le 3 \cdot 10^{-10}$) 49.0 s; these tables 29.3 s; no power at all 18.4 s. Cost in the engine follows the instructions and the latency a power adds to each term, and the tables remove most of both because $e$ is fixed for the call.

**`approx_pow` stays without effect.** There is one code path: the power is as accurate as the float `std::pow` and faster, so the keyword has nothing to choose.

**The float `std::pow` (revision 4).** With $b_f$ rounded once (§5.1), $b_f - 1$ in float, $Q$ was `std::pow(s, b_f - 1)` with float arguments. Its relative error for $P = Q s$ was at most $1.2 \cdot 10^{-7}$ (measured in float32 over $10^{-8} \le s \le 10^{8}$).

**The approximate power is removed (revision 4).**
- Revisions 1-3 also had `approx_pow = true`: $Q$ = `exp2f((b_f - 1) * log2f(s))`, the product in float, which applies the Design's `exp2f(b * log2f(d2))` form to the exponent $b - 1$.
  - The relative error of $P$ was at most $4.7 \cdot 10^{-6}$ for $b \le 4$, and $1.3 \cdot 10^{-6}$ at $b = 1.93$. On $s \in [0.25, 9]$ it was about $6.5 \cdot 10^{-7}$ at $b = 4$ and $2.2 \cdot 10^{-7}$ at $b = 1.93$ (technical review R7).
  - It grew with $|(b - 1)\log_2 s|$: about $\ln 2 \cdot |(b - 1)\log_2 s| \cdot 2^{-24}$ plus a few units in the last place.
- This section said: if PL.5 measures no speed difference against `std::pow`, the flag stays accepted and becomes a no-op in this engine (**Design**).
- PL.5 measured none (`PL_gate/summary.md`, "Interleaved timing (`timing_approx_pow`)"):
  - the exact power was 2% faster at 1 thread, on both datasets and in both dimensions;
  - at 14 threads it was 4% faster at 25k 2D and 7% slower at 200k 2D, with 3D ratios of 0.98 and 1.01;
  - quality was within 0.0005 of the default in every row (`PL_gate/variants/approx_pow_false`).
- So the engine has neither an `approx_pow` field nor the approximate path. Python's `approx_pow` is accepted and ignored without a warning (§15.2). That holds in revision 5 too.

### 5.6 Potentials (for the finite-difference tests)

Each term's coefficient is $\kappa(s) = -2\,\ell'(s)$ for a potential $\ell(s)$, so that
$$h = -\nabla_{y_i}\, \ell(\lVert y_i - y_t \rVert^2) = -2\,\ell'(s)\,\Delta = \kappa(s)\,\Delta$$
before clipping. The potentials are:

| Method | $\ell_{\text{att}}(s)$ | $\ell_{\text{rep}}(s)$ with regularizer $\varepsilon$ | closed form at $\varepsilon = 0$ |
|---|---|---|---|
| `umap` | $\log(1 + a s^b)$ $= -\log \Phi$ | $\gamma \int_s^\infty \dfrac{b\,d\tau}{(\varepsilon + \tau)(1 + a\tau^b)}$ | $-\gamma \log \dfrac{a s^b}{1 + a s^b}$ $= -\gamma\log(1 - \Phi)$ |
| `tumap` | $\log(1 + s)$ | $\dfrac{\gamma}{1 - \varepsilon} \log \dfrac{1 + s}{\varepsilon + s}$ | $-\gamma \log \dfrac{s}{1 + s}$ |
| `largevis` | $\log(1 + s)$ | $\dfrac{\gamma}{1 - \varepsilon} \log \dfrac{1 + s}{\varepsilon + s}$ | $-\gamma \log \dfrac{s}{1 + s}$ |

- **Check for `umap`.** $\ell_{\text{att}}' = ab\,s^{b-1}/(1 + as^b)$ gives $\kappa_{\text{att}}$. $\ell_{\text{rep}}' = -\gamma b/((\varepsilon + s)(1 + as^b))$ gives $\kappa_{\text{rep}}$. At $\varepsilon = 0$ the integral is $-\gamma \log(a s^b / (1 + a s^b))$ (substitute $u = \tau^b$).
- **Origin.** These are the per-pair terms of the UMAP cross entropy, $-w\log\Phi - (1 - w)\log(1 - \Phi)$ [UMAP §2.3 Definition 10, §4.1 Eq. (1)], and of the LargeVis log-likelihood [LV §3.2 Eqs. (5)-(6)]. The regularizer $\varepsilon$ replaces $s$ by $\varepsilon + s$ in the pole of the repulsive force only [UMAP §3.2].
- **Test seam.** The term functions take the constants ($a$, $b$, $\gamma$, $\varepsilon$, the clip bound) as arguments, so that tests can set $\varepsilon = 0$ and remove the clip (§16, U2 and U3). $\eta$ is not a term constant: it weights attractive terms at accumulation (§7.1).

---

## 6. Schedules

### 6.1 Number of epochs

$N$ = `n_epochs` if it is $> 0$. Otherwise $N = 500$ if $n \le 10{,}000$, and $N = 200$ if $n > 10{,}000$. [UL-umap] `simplicial_set_embedding` uses the number of graph rows with the same threshold and values.

**Choice:** $N \le 2^{16} = 65{,}536$ (V1; N7). The float32 next-sample accumulator drifts from the ideal sampling rate as $N$ grows. The technical review measured it for $T = 1.1$: $1.1 \cdot 10^{-4}$ at $N = 10^4$, $5.9 \cdot 10^{-4}$ at $2^{16}$, and $9.1 \cdot 10^{-3}$ at $2^{20}$, with negative totals drifting by 0.6%. With the cap, the drift stays at about $6 \cdot 10^{-4}$. The technical review's sweep over periods $T \in [1, 50]$ at $N = 65{,}536$ found at worst $6.3 \cdot 10^{-4}$ (at $T = 1.025$) for the sampling rate and $5.5 \cdot 10^{-4}$ for negative totals (R6). It costs nothing in practice: the defaults are 200 and 500, and the pipeline uses 100 and 50. The RNG field of §10.2 still has room for $2^{20}$ epochs.

### 6.2 Epoch time

Epoch $e \in \{0, \dots, N - 1\}$ has time $t_e = e + 1$, held as float (exact for $e < 2^{24}$).

**Choice** (Q8, accepted): [UL-lay] loops over epochs `0 .. N-1` and tests the next-sample epoch against the loop index. Since every period is $\ge 1$, its epoch 0 samples nothing, so it has $N - 1$ productive epochs. This spec's epoch $e$ processes exactly what [UL]'s epoch $e + 1$ would: the same due edges, the same negative counts and the same learning rate $\alpha_0(1 - e/N)$ (§6.6). The run thus has $N$ productive epochs, and its last epoch ($t = N$) uses $\alpha_0 / N$.

### 6.3 Which edges are due (the epoch-accumulator rule)

Edge $q$ is **due** in epoch $e$ if and only if `next_s[q] <= t_e` (float comparison), as in [UL-lay], which tests the next-sample epoch with `<=` against the epoch index.

Since $T_q \ge 1$, an edge is due at most once per epoch. Over $N$ epochs it is due $\lfloor N / T_q \rfloor$ times in exact arithmetic, once at each $t = \lceil k T_q \rceil$, $k = 1, 2, \dots$, i.e. $w_q / w_{\max}$ times per epoch on average [UMAP §4.1: edges sampled in proportion to their weight].

### 6.4 The schedule step

When edge $q$ is due at time $t$, all in float, in this order (with $r_f$ = `(float) r`):

```text
SCHEDULE_STEP(q, t):                           // the caller has checked next_s[q] <= t
    next_s[q]  <- next_s[q] + period[q]
    neg_period <- period[q] / r_f              // float division, as at initialization (§4.4)
    x          <- (t - next_n[q]) / neg_period
    n_draws    <- (x > 0) ? trunc(x) : 0
    next_n[q]  <- next_n[q] + float(n_draws) * neg_period
    return n_draws
```

**Sources, line by line** ([UL-lay] `_optimize_layout_euclidean_single_epoch`, quoted to trace the citation only; these names are not identifiers, §1.4):
- line 1 is `epoch_of_next_sample[i] += epochs_per_sample[i]`;
- lines 2-4 are `n_neg_samples = int((n - epoch_of_next_negative_sample[i]) / epochs_per_negative_sample[i])`. [UL]'s `int()` of an $x \in (-1, 0]$ is 0, so the clamp is equivalent;
- line 5 is `epoch_of_next_negative_sample[i] += n_neg_samples * epochs_per_negative_sample[i]`.

**Bound.** In exact arithmetic, $0 \le n_{\text{draw}} < r(1 + 1/T) + 1 \le 2r + 1 \le 201$ for $r \le 100$. The gap between two due times is below $T + 1$, and `next_n` trails $t$ by less than one negative period. The implementation must still check $n_{\text{draw}} \le 255$ (the field width of §10.2) and throw `std::logic_error` otherwise. This cannot happen for valid input.

**Totals.** If the last due time of edge $q$ is $t_{\text{last}}$, the edge receives $\max(0, \lfloor t_{\text{last}} / \text{neg\_period} \rfloor - 1)$ negatives in total, in exact arithmetic. The "$-1$" comes from [UL]'s initial next-negative value of one negative period. For $T = 1$ and integer $r$, that is $r$ per sample except $r - 1$ at the first.

**Float effects.** Measured with a float32 replay over 50,000 random edges, $N \le 800$, $r \in \{0.25, \dots, 100\}$, and confirmed by the technical review:
- the sample count is within 1 of $\lfloor N / T_q \rfloor$;
- each due epoch is within 1 of $\lceil k T_q \rceil$;
- the negative total is within 1 of $\lfloor t_{\text{last}} / \text{neg\_period} \rfloor - 1$, with $t_{\text{last}}$ the replay's own last due time.

Example (float arithmetic without fused multiply-add): with $T = 1$ and $r = 3$, float gives $(1 - 0.33333334)/0.33333334 = 1.9999999$. The first sample therefore gets 1 negative instead of 2, and every later one gets 3 (28 over 10 epochs; exact arithmetic gives 29).

A shifted last due epoch can change an edge's negative total by up to about $r/T$ against the exact-arithmetic prediction from $N$, which is why the tests use the replay's own $t_{\text{last}}$ (§16, U4).

**Test seam.** The step is one internal function, used by both modes and by the tests. Its float results may differ between builds (fused multiply-add on arm64, "Portable build defaults"), but never between thread counts of one build.

### 6.5 Negative samples

For a due edge $q$ in epoch $e$, the engine draws $n_{\text{draw}}$ negatives. Draw $\sigma \in \{0, \dots, n_{\text{draw}} - 1\}$ is
$$k_{e,q,\sigma} = \text{bounded}(\text{draw64}(\text{seed}, \text{ctr}(e, q, \sigma)),\; n) \qquad (\S 10).$$

- **Choice:** draws are uniform over all $n$ vertices, with no rejection of the head, the tail, or neighbours. This is [UL-lay]'s behavior: a random integer modulo the vertex count.
  - [UL-lay] skips a draw equal to the head (where $s = 0$). Here $k = i$ gives $s = 0$ and contributes nothing (§5.1), which is the same.
  - Every draw consumes its index $\sigma$, so the counters do not depend on coordinates.
- The repulsive term uses the head and $k$ (§5), with $\gamma$ already in $\kappa_{\text{rep}}$.

### 6.6 Learning rate

$$\alpha_e = \alpha_0 \left(1 - \frac{e}{N}\right), \qquad e = 0, \dots, N - 1,$$
computed in double and rounded to float once per epoch.

- Sources: [UL-lay] `optimize_layout_euclidean` sets the rate to $\alpha_0(1 - n/N)$ after epoch $n$, for use in epoch $n + 1$ (see §6.2); [UMAP §4.1 Algorithm 5]; [LV §4.3] $\rho_t = \rho(1 - t/T)$.
- $\alpha_0$ is defined in §9.1.
- The decayed rate is the step size: it multiplies Adam's step in batch mode (§9.3) and the SGD step of the in-place mode (§8.1). Adam's moment rates do not decay.

### 6.7 Driver

```text
layoutUmap(G, init, out, params, pol):
    validate V0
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
        allocate grad, Adam m1, m2 (batch mode), zero-filled
        for e in 0 .. N-1:
            cancellation_point()
            t = float(e + 1); alpha_e = float(R.alpha * (1 - e / N))
            if params.batch: BATCH_EPOCH(e, t, alpha_e)        // §7
            else:            INPLACE_EPOCH(e, t, alpha_e)      // §8
            if verbose and e is a progress epoch: print progress
    check every Y[i][c] is finite, else throw runtime_error    // divergence guard, §3.5
    // last point where an exception can occur
    out(i, c) = double(Y[i][c])                                 // plain loop: no cancellation, no throw (§3.5)
```

---

## 7. Batch mode

### 7.1 Per-epoch algorithm

```text
batch_gradient(E, Y, e, t, consts, pol) -> grad:   // pass A alone; a test seam (U3, U7, FD-E, FD-S)
    parallel_for_safe over rows i (Schedule::Dynamic, any row-block size), pol:
        g[0..d) = 0                                        // float, local to the row
        for q in offsets[i] .. offsets[i+1]-1:             // stored order
            if not (next_s[q] <= t): continue
            n_draws = SCHEDULE_STEP(q, t)
            g += eta * TERM(att, Y[i], Y[tail[q]])         // §5, clipped per component, then scaled by eta
            for sigma in 0 .. n_draws-1:
                k = bounded(draw64(seed, ctr(e, q, sigma)), n)
                g += TERM(rep, Y[i], Y[k])
        grad[i] = g

BATCH_EPOCH(e, t, alpha_e):
    grad = batch_gradient(E, Y, e, t, consts, pol)         // Y is not written here: Y is the snapshot Y_hat
    parallel_for_safe over coordinate blocks (Schedule::Static), pol:   // pass B: one Adam step (§9.3)
        for each coordinate x = (i, c): Y[x] <- ADAM_STEP(Y[x], grad[x], m1[x], m2[x], e, alpha_e)
```

- **Pass B's blocks** (made explicit in revision 3).
  - Pass B runs over the $nd$ coordinates in fixed blocks of $B_B$ consecutive floats. The implementation uses $B_B = 16384$, and the last block may be partial.
  - Block starts are multiples of $B_B$ whatever the thread count. Each coordinate therefore takes the same code path (any alignment peel, vector body or remainder) at every thread count, and pass B is bitwise thread-independent (§7.4).
  - U7 runs with $nd \ge 4 B_B$, so that several blocks are exercised.
- **Snapshot.** Every term of the epoch uses the start-of-epoch coordinates $\hat{Y}$. Pass A reads $Y$ and writes only `grad` and the records of row $i$'s own edges. Pass B writes $Y$. No copy of $Y$ is needed.
- **`batch_gradient` is a test seam** (S9). It advances the schedule exactly as `BATCH_EPOCH` does, because it is the first half of it.
- **Accumulation order** within a row is fixed: edges in stored order; for each due edge, its attractive term, then its negatives in the order of $\sigma$. Each addition is a float addition of a clipped term. The attractive term is multiplied by $\eta_f$ = `(float) batch_attraction_scale` after its clip. For $\eta = 2$, the only value Python uses, the product is exact.
- **Clip.** The clip bounds each term, not the summed step (§5.1, S8).
- **No data races.** The records of row $i$ are written only by the thread that processes row $i$.
- **Recommended** (not a contract): store $Y$, `grad` and the moments row-major (vertex $i$'s $d$ values contiguous), and specialize $d = 2$ and $d = 3$.

### 7.2 The objective of a batch step

Let $D_e$ be the set of edges due in epoch $e$. It depends only on the schedule, not on $Y$. For $q \in D_e$, let $i_q$ be its head, $j_q$ its tail, and $k_{q,\sigma}$ its negatives. Define the **frozen-tail epoch objective**
$$J_e(Y;\hat{Y}) = \sum_{q \in D_e} \Big[\, \eta\,\ell_{\text{att}}\big(\lVert y_{i_q} - \hat{y}_{j_q}\rVert^2\big) + \sum_{\sigma < n_{\text{draw}}(q, e),\; k_{q,\sigma} \ne i_q} \ell_{\text{rep}}\big(\lVert y_{i_q} - \hat{y}_{k_{q,\sigma}}\rVert^2\big) \Big],$$
with the potentials of §5.6 and $\varepsilon = \varepsilon_U$ or $\varepsilon_L$.

Draws with $k = i_q$ are left out of $J_e$, because $\ell_{\text{rep}}(0)$ is infinite at $\varepsilon = 0$. They contribute 0 in the engine ($s = 0$, §5.1). Ties of $\hat{y}_k = \hat{y}_i$ with $k \ne i$ likewise contribute 0 in the engine.

**Proposition B1.** Without clipping, `grad[i]` $= -\nabla_{y_i} J_e(Y; \hat{Y})\big|_{Y = \hat{Y}}$.

*Proof.* A term of $J_e$ depends on $y_i$ only if $i = i_q$, since tails and negatives are frozen at $\hat{Y}$. Its gradient is $2\ell'(s)(y_i - \hat{y}_t) = -\kappa(s)\Delta$ (§5.6), times $\eta$ for an attractive term. $\square$

So `grad` is the negative gradient of $J_e$, with each term's gradient clipped per component, and Adam applies its update rule to it (§9.3). (Revisions 1-3 also offered the batch SGD step $Y \leftarrow \hat{Y} + \alpha_e\,\text{grad}$, one gradient-descent step of size $\alpha_e$ on $J_e$. Revision 4 removes it; §9.2.)

**Proposition B2 (symmetric graphs).** Suppose every kept $(i, j)$ has a kept $(j, i)$ of equal weight. Then the attractive part of `grad` equals $\eta \cdot \big(-\nabla_Y L^{\text{att}}_e(Y)\big|_{Y = \hat{Y}}\big)$, where
$$L^{\text{att}}_e(Y) = \sum_{\{i, j\} \text{ due in } e} \ell_{\text{att}}\big(\lVert y_i - y_j \rVert^2\big)$$
counts **each undirected edge once**, with no frozen argument. This is the attractive part of UMAP's cross entropy [UMAP §2.3, §4.1 Eq. (1)], sampled with edge frequencies $w/w_{\max}$ (§6.3).

*Proof.* Both directions have the same period (the same float computation of $w_{\max}/w$), so they are due in the same epochs. $\nabla_{y_i}\ell_{\text{att}}(\lVert y_i - y_j\rVert^2)$ is the head term of $(i, j)$, and $\nabla_{y_j}$ of the same term is the head term of $(j, i)$. $\square$

**The attraction-to-repulsion balance, and why $\eta = 2$** (rewritten after S5; maintainer decision Q1).
- **The objective does not fix the balance.** Summing the cross entropy over ordered rather than unordered pairs scales both of its parts by 2. The negative-sampling estimate of its repulsive part [UMAP §4.1; LV §3.2 Eq. (6)] carries free weights, $r$ and $\gamma$, that no normalization pins down. Factor 1 is therefore not "the paper's gradient" in any sense that factor 2 is not.
- **The sources split.**
  - [UMAP §4.1] Algorithm 5 updates only $y_a$ for a sampled 1-simplex $(a, b)$. Applied to both stored orientations, that is $\eta = 1$.
  - [UL] calls its in-place optimizer with the tail moved as well, on a symmetric graph. Each due undirected edge then moves each endpoint twice, once as the head of one direction and once as the tail of the other, against the same number of negatives as here. That is $\eta = 2$. [UL] clips each move, which is why §7.1 applies the clip before multiplying by $\eta$.
- **Under Adam the choice is nearly a reparametrization.** $\eta = 2$ with $\gamma$ gives twice the gradient of $\eta = 1$ with $\gamma/2$, and Adam is invariant to the scale of the gradient up to $\epsilon$.
- **The effect is real but modest.** The technical review's toy check (4 Gaussian blobs, $n = 1200$, a fuzzy 15-NN graph, the defaults, batch Adam, $N = 500$) gave neighbour preservation 0.153 against 0.137, and cluster separation 6.3 against 7.3, for $\eta = 1$ and $\eta = 2$. In-place SGD gave 0.137, like $\eta = 2$. The choice is therefore empirical.
- **Decision:** $\eta = 2$. It is [UL]'s balance, under which the public defaults of $a$, $b$, $r$ and $\gamma$ are used, and it is the balance of this engine's own in-place mode (§8.1), so the two modes of one engine agree.
  - **PL.5 result** (revision 4). The gate also ran $\eta = 1$, through the private switch `ACTIONET_LAYOUT_ATTRACTION_SCALE`, on every dataset, dimension and seed (§16.3; `PL_gate/README.md`, "§16.3 obligations"; `PL_gate/variants/eta1`).
    - Both values pass all 18 quality rows.
    - $\eta = 2$ stays within 0.0023 of uwot in every row. Its smallest slack against the PL.5 margin is +0.0094, against +0.0064 for $\eta = 1$.
    - $\eta = 1$ moves the rows in both directions: 200k 2D label purity +0.0041, 25k 2D label purity -0.0034, 200k 3D neighbourhood preservation -0.0025.
    - Neither value is better on every row, so the default stays 2, for this section's reason (provenance review, finding 9).
  - **Fixed at 2** (maintainer, 2027-01-01). The switch and the binding's argument are removed, and Python always uses 2. The field `batch_attraction_scale` stays in `UmapLayoutParams`, with its default 2, for the C++ tests (U3 runs $\eta \in \{1, 2\}$) and for R later.
- The repulsion is the frozen-tail gradient in both cases: a negative receives no reaction. In [UL-lay], too, negative samples never move the sampled vertex.

### 7.3 Finite-difference checks (used by U3)

**FD-E (frozen tails).**
- **Setup:**
  - a small random graph (e.g. $n = 12$, 40 kept entries, random weights), $d \in \{2, 3\}$;
  - random $\hat{Y}$ with all pairwise $s \in [0.25, 9]$;
  - through the term seam, clip bound $+\infty$ and $\varepsilon = 0$;
  - $\eta \in \{1, 2\}$;
  - an epoch $e$, with a schedule state obtained by replaying $e$ epochs of SCHEDULE_STEP.
- **Engine side:** call `batch_gradient` for epoch $e$.
- **Reference side:** in double, with the same due set and draws and **$\hat{Y}$ held fixed**, perturb only the head argument $y$ of the terms and compute the central difference
  $$-\frac{J_e(\hat{Y} + h\,\mathbf{e}_{i,c};\hat{Y}) - J_e(\hat{Y} - h\,\mathbf{e}_{i,c};\hat{Y})}{2h}, \qquad h = 10^{-4}.$$
  Tails and negatives stay at $\hat{Y}$, and draws with $k = i$ are left out (§7.2).
- **Tolerance:** $10^{-4}\,|\text{value}| + 10^{-5} \cdot (\text{number of terms of row } i)$.

**FD-S (undirected objective).** A symmetric random graph, $\gamma = 0$, the same setup. The engine's `grad` must equal $\eta$ times the central difference of $-L^{\text{att}}_e$ (perturbing $y_i$ in every term that contains it), with the same tolerance, for $\eta = 1$ and $\eta = 2$.

For `tumap` and `largevis`, the regularized closed forms of §5.6 allow FD-E with the engine's real $\varepsilon$ as well.

### 7.4 Determinism and cancellation

**Determinism.** The output is bitwise identical for every `n_threads`, every row-block size and every OpenMP schedule, on one build and one machine:
- every row is computed by one thread, with a fixed order of operations;
- the random draws are keyed by $(\text{seed}, e, q, \sigma)$, never by a thread, chunk or global counter;
- the edge records of a row are owned by that row;
- pass B is elementwise.

The implementation must not let the arithmetic of a row or coordinate depend on its chunk, e.g. through vectorization across rows or coordinates whose remainder path rounds or fuses differently from the main path. Use the same code path for every element. This matters on arm64, where portable builds fuse multiply-adds ("Portable build defaults", `DECISIONS.md`).

**Cancellation.**
- `cancellation_point()` runs at the start of every epoch, outside the parallel regions.
- `parallel_for_safe` also polls the token inside passes A and B and stops them early.
- Either way, `Cancelled` is thrown no later than the end of the epoch in which the request is seen, and `out` is untouched (§3.5).
- A cancelled epoch may leave edge records or $Y$ half-updated, but they are discarded.
- The output write after the last epoch is not cancellable (§3.5, §13).

---

## 8. In-place mode (`batch = false`)

### 8.1 Update

```text
INPLACE_EPOCH(e, t, alpha_e):
    threads = pol.deterministic ? 1 : pol.resolved_threads()
    parallel_for_safe over rows i (or blocks of edges), with that thread count:
        for q in offsets[i] .. offsets[i+1]-1:
            if not (next_s[q] <= t): continue
            n_draws = SCHEDULE_STEP(q, t)
            j = tail[q]
            Delta = Y[i] - Y[j]; s = |Delta|^2; kappa = (s > 0) ? kappa_att(s) : 0
            for c: h = clip(kappa * Delta[c]); Y[i][c] += alpha_e * h; Y[j][c] -= alpha_e * h
            for sigma in 0 .. n_draws-1:
                k = bounded(draw64(seed, ctr(e, q, sigma)), n)
                Delta = Y[i] - Y[k]; s = |Delta|^2; kappa = (s > 0) ? kappa_rep(s) : 0
                for c: Y[i][c] += alpha_e * clip(kappa * Delta[c])
```

- **Source.** [UL-lay] `_optimize_layout_euclidean_single_epoch` with the tail moved too: for an edge, the head moves by $+\alpha h$ and the tail by $-\alpha h$; for a negative, only the head moves.
- **Evaluation.** $\Delta$ and $s$ of a term are computed from the current values before the term updates any component. The negatives of an edge see the head after its attractive update, as in [UL-lay].
- **Test seam** (revision 3). `INPLACE_EPOCH` is callable on its own, as `inplace_epoch`, on prepared edges and coordinates, like `batch_gradient` (§7.1). U16 and U17 call it, and read the edge records it leaves.
- **Shared parts.** The same schedule, draws and coefficients as batch mode. `batch_attraction_scale` and Adam's `beta1`, `beta2` and `eps` are ignored: this mode is plain SGD with step $\alpha_e$.
- **Balance** (S5). On a symmetric graph, each due undirected edge moves each endpoint twice by attraction (as head, and as tail of the reverse entry) against $r$ repulsions from its own entry. This is the balance of batch mode with $\eta = 2$, the default. With $\eta = 1$ the two modes differ by a factor 2 in attraction.
- **Choice:** in Python, `opt_method="adam"` (the default) and `opt_method="sgd"` with `batch=False` both run this mode without a warning, because Adam is the default and warning on it would be noise (§15.2). The engine has no optimizer field (revision 4). The documentation says so.

### 8.2 Thread-count dependence

- **Hogwild.** With more than one thread, rows (or edge blocks) run concurrently and read and write shared coordinates without synchronization. Updates can be lost, and the result depends on thread timing, even with a fixed seed (**Design**).
- **Choice** (N8): every coordinate read and write of this mode is a **relaxed atomic load or store** (`__atomic_load` / `__atomic_store` with `__ATOMIC_RELAXED`, GCC and Clang).
  - These compile to plain moves on x86-64 and arm64, so they cost nothing over plain accesses.
  - They remove the data race from the C++ memory model, and with it the undefined behaviour and the ThreadSanitizer suppression.
  - The update `y += αh` is a load followed by a store, not an atomic read-modify-write, so concurrent updates may be lost, as Hogwild intends. (The draft's remark that atomics would need a compare-and-swap loop applied only to atomic read-modify-write.)
- **One thread.** With `pol.deterministic == true`, or when the resolved thread count is 1, the mode runs on one thread and is deterministic, with results independent of `n_threads`.
- **Schedule state.** It stays race-free: each edge is processed by exactly one thread.

---

## 9. Optimizers

### 9.1 Step size

$\alpha_0$ = `alpha` if `alpha > 0`; `learning_rate` if `alpha < 0`; `alpha == 0` is invalid (V1).
- **Choice:** the same $\alpha_0$ is used in both modes: as Adam's step size in batch mode and as the SGD step of the in-place mode. `-1` is the documented sentinel; any negative value has the same meaning.
- $\alpha_e$ decays as in §6.6.

### 9.2 Batch SGD: removed (revision 4)

Revisions 1-3 also offered plain SGD in batch mode, $y \leftarrow y + \alpha_e\, g$ per coordinate in float, with $g$ = `grad`. They noted (S8) that the clip bounds each term and not this summed step (§5.1), so batch SGD needs a smaller $\alpha$ than in-place SGD. The PL.5 gate measured it (§16.3):
- **Default step.** At $\alpha = 1$ it fails all 18 quality rows. 25k 2D label purity is 0.557, against 0.994 for batch Adam (`PL_gate/variants/sgd_batch`).
- **Smaller steps.** The best tested step, $\alpha = 0.01$, passes 12 of 18 rows and reaches 0.971 (`PL_gate/variants/sgd_batch_alpha0.01`). $\alpha = 0.1$, $10^{-3}$ and $10^{-4}$ give 25k 2D label purities of 0.778, 0.805 and 0.571.
- **Why.** At $\alpha = 1$, epoch 1, in which most edges first fall due, moves coordinates by up to 2,060, 8,160 and 24,000 layout standard deviations (`small_full`, 25k, 200k). At $\alpha = 0.01$ it still moves them by 22-275, while the later steps are small. No single $\alpha$ suits both ends of the schedule (`PL_gate/summary.md`, "Step sizes per epoch").
- **uwot.** Its batch SGD fails the same way: 0.556 and 0.972 at the same two steps (`PL_gate/addendum/README.md`).
- **Speed.** Batch SGD is no faster than Adam, in either engine: interleaved timing within noise, because the optimizer pass is a small part of an epoch (`PL_gate/addendum/timing_adam_vs_sgd`).

So batch mode always steps with Adam (§9.3), and the engine has no optimizer selector. In Python, `opt_method="sgd"` with `batch=True` raises `ValueError`, with a message that names both ways out: the default `opt_method="adam"`, or `batch=False` for SGD in place (§15.2).

### 9.3 Adam (batch)

Let $g$ = `grad` $= -\nabla J_e$, and let $m_1, m_2$ be float arrays of size $n \times d$, initialized to 0 [ADAM §2, Algorithm 1]. In epoch $e$, with step count $\tau = e + 1$:
$$m_1 \leftarrow \beta_1 m_1 + (1 - \beta_1)\, g, \qquad m_2 \leftarrow \beta_2 m_2 + (1 - \beta_2)\, g^2,$$
$$\hat{m}_1 = m_1 \cdot c_1, \quad \hat{m}_2 = m_2 \cdot c_2, \qquad c_1 = \frac{1}{1 - \beta_1^{\tau}}, \quad c_2 = \frac{1}{1 - \beta_2^{\tau}},$$
$$y \leftarrow y + \alpha_e\, \frac{\hat{m}_1}{\sqrt{\hat{m}_2} + \epsilon}.$$

- This is Algorithm 1 applied to the loss gradient $-g$. Its update $\theta \leftarrow \theta - \alpha\,\hat{m}/(\sqrt{\hat{v}} + \epsilon)$ becomes $+$ because $m_1$ accumulates $g$; $m_2$ is sign-independent.
- $\beta_1^\tau$ and $\beta_2^\tau$ are running products in double, updated once per epoch.
- $c_1$, $c_2$, $\beta_1$, $1 - \beta_1$, $\beta_2$, $1 - \beta_2$ and $\epsilon$ are rounded to float once per epoch or call. Per-coordinate arithmetic is in float, with `sqrtf`. Because of the rounding, $(1 - \beta_2)_f \cdot c_{2,f}$ need not be exactly 1 (U11).
- $\beta_1 = 0$ or $\beta_2 = 0$ are valid ($c = 1$).
- The bias correction is part of the Design ("Adam uses bias correction"). The defaults $\beta_1 = 0.5$, $\beta_2 = 0.9$, $\epsilon = 10^{-7}$ are ACTIONet's public defaults, not Adam's ($0.9$, $0.999$, $10^{-8}$).
- A vertex with no due edge in an epoch has $g = 0$ but still moves by its momentum, as in Adam. A vertex that never has a due edge has $m_1 = m_2 = 0$ throughout and does not move ($0 / (0 + \epsilon) = 0$, with $\epsilon_f > 0$ by V1).
- **State:** $2nd$ floats ($8nd$ bytes), plus `grad` ($4nd$).

---

## 10. Random numbers

### 10.1 SplitMix64 finalizer [SM64]

With all arithmetic modulo $2^{64}$:
$$\text{mix64}(z):\quad z \leftarrow (z \oplus (z \gg 30)) \cdot \texttt{0xBF58476D1CE4E5B9};\quad z \leftarrow (z \oplus (z \gg 27)) \cdot \texttt{0x94D049BB133111EB};\quad \text{return } z \oplus (z \gg 31).$$
$$\Gamma = \texttt{0x9E3779B97F4A7C15}.$$
These are the constants and shifts of Vigna's `splitmix64.c`, whose `next()` is `x += Γ; return mix64(x)`.

### 10.2 Keyed, counter-based draws

$$K(\text{seed}) = \text{mix64}(\text{seed} + \Gamma),$$
$$\text{ctr}(e, q, \sigma) = e \cdot 2^{44} + q \cdot 2^{8} + \sigma, \qquad 0 \le e < 2^{20},\; 0 \le q < 2^{36},\; 0 \le \sigma < 2^{8},$$
$$\text{draw64}(\text{seed}, c) = \text{mix64}\big(K(\text{seed}) + (c + 1)\,\Gamma\big),$$
$$\text{bounded}(u, n) = \big((u \gg 32) \cdot n\big) \gg 32 \quad \text{(64-bit product)}, \qquad 1 \le n < 2^{32}.$$

- **Reference equivalences** (for cross-checking against Vigna's code): $K(\text{seed})$ is the first output of `splitmix64.c` with `x = seed`. $\text{draw64}(\text{seed}, c)$ is the $(c + 1)$-th output of `splitmix64.c` with `x = K(seed)`.
- **Collision-freedom.** For a fixed seed, distinct $(e, q, \sigma)$ within the ranges give distinct counters (disjoint bit fields). $c \mapsto K + (c + 1)\Gamma$ is a bijection modulo $2^{64}$ ($\Gamma$ is odd), and mix64 is a bijection. So **no two draws of one call share a 64-bit value**.
- **Limits enforced by V1 and V2:**
  - $N \le 2^{16}$ (§6.1; the field allows $2^{20}$);
  - nnz $< 2^{36}$, hence $m < 2^{36}$;
  - $n < 2^{32}$;
  - $r \le 100$, hence $n_{\text{draw}} \le 201 < 2^8$ (§6.4).
- **Choice:**
  - the key is the prepared-edge position $q$ in both modes (the Design allows "head vertex or edge");
  - the seed is pre-mixed by $K$, so that seeds 0, 1, 2 give unrelated streams;
  - the bounded draw uses the **high** 32 bits of the 64-bit output, and the low 32 bits are unused.
- **Bounded draw** [LEM]: multiply-shift without the rejection step (**Design**). Its bias is below $n/2^{32}$ relative per value (about $2.3 \cdot 10^{-4}$ at $n = 10^6$), which is negligible for negative sampling.
- **Portability.** Draws depend only on integers. They are identical on every platform and compiler, independent of thread count and chunking, and usable as they are in a future CUDA kernel (**Design**).

### 10.3 Test vectors

Computed by a script that was cross-checked against an iterative implementation of `splitmix64.c`: $\text{draw64}(\text{seed}, c)$ equals the $(c + 1)$-th `next()` from `x = K(seed)`, for $c < 50$ and seeds $0, 1, 12345, 2^{64} - 1$. The technical review reproduced every row.

Reference outputs of `splitmix64.c` with `x = 0`: `0xe220a8397b1dcdaf`, `0x6e789e6aa1b965f4`, `0x06c45d188009454f`. Also $\text{mix64}(0) = 0$ and $\text{mix64}(1) = \texttt{0x5692161d100b05e5}$.

| seed | $e$ | $q$ | $\sigma$ | ctr (hex) | $K(\text{seed})$ (hex) | draw64 (hex) | high 32 bits (hex) | $n$ | bounded |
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

- The row with $q = 3{,}000{,}000{,}000 > 2^{31}$ and the row with $q = 2^{36} - 1$ exercise the wide counter fields.
- The row with $e = 2^{20} - 1$ tests the counter function only; $N \le 2^{16}$ bounds the engine's epochs.

### 10.4 Uniformity property

Bounded draws of $10^6$ consecutive counters, tallied into $n$ bins, with the $\chi^2$ statistic $\sum_b (\text{count}_b - 10^6/n)^2 / (10^6/n)$:

| Stream | $n$ | $\chi^2$ (exact, this stream) | df | threshold ($p = 10^{-6}$) |
|---|---|---|---|---|
| A: seed 0, $e = 3$, $q = 0 \dots 999{,}999$, $\sigma = 0$ | 7 | 4.8001 | 6 | 38.26 |
| A | 10 | 5.7805 | 9 | 44.81 |
| A | 1000 | 900.7740 | 999 | 1226.05 |
| B: seed 1, $q = 0$, counters $e \cdot 2^{44} + \sigma$ for the first $10^6$ pairs $(e, \sigma)$ in lexicographic order ($\sigma = 0 \dots 255$ fastest) | 7 | 2.5660 | 6 | 38.26 |
| B | 10 | 5.6129 | 9 | 44.81 |
| B | 1000 | 944.4360 | 999 | 1226.05 |

- The streams are fixed, so a test may compare the statistic with these values (to $10^{-3}$) as well as with the threshold.
- Means of (high 32 bits)$/2^{32}$: A 0.499421, B 0.499855.
- Every bounded value lies in $[0, n)$, and $n = 1$ always gives 0.

---

## 11. The a/b curve fit

### 11.1 Target and grid

Target [UL-umap] `find_ab_params`; [UMAP §4.1 Definition 11]: with $x$ a distance,
$$\Psi(x) = \begin{cases} 1 & x < \text{min\_dist} \\ \exp\!\big(-(x - \text{min\_dist})/\text{spread}\big) & x \ge \text{min\_dist}, \end{cases} \qquad \text{model } \Phi(x; a, b) = \frac{1}{1 + a\,x^{2b}}.$$

Least squares over the grid, with no weights.

**Design over [UL]:** the grid is 300 points in $(0, 3\,\text{spread}]$, $x_i = 3\,\text{spread} \cdot i / 300$ for $i = 1, \dots, 300$. [UL] uses `np.linspace(0, spread * 3, 300)`, which includes $x = 0$: a point where the residual is 0 for every $b > 0$, but where $\partial\Phi/\partial b$ involves $\log 0$. The two grids give parameters within $1.3 \cdot 10^{-4}$ relative of each other on the reference grid (§11.5).

### 11.2 Scale-free form

**Choice:** fit in the scale-free variable $z = x/\text{spread}$. With $\mu = \text{min\_dist}/\text{spread}$, $z_i = 3i/300$, and $\psi_i = 1$ if $z_i < \mu$, else $\exp(-(z_i - \mu))$, fit $\hat{\Phi}(z; \hat{a}, b) = 1/(1 + \hat{a}\, z^{2b})$, then return
$$b, \qquad a = \hat{a} \cdot \text{spread}^{-2b} = \hat{a}\,\exp(-2b \log \text{spread}).$$

- This is exact in real arithmetic, since $a\,x^{2b} = a\,\text{spread}^{2b} z^{2b}$. Only the rounding of the grid differs.
- It makes the fit depend on $\mu$ alone, so one start value works for every `spread`. On the $x$ grid from $(1, 1)$, convergence depended on `spread`: at `spread = 20` the fit failed from $\mu = 2.5$ on (716 iterations at $\mu = 2.5$, no convergence within 1,000 above), and at other spreads from about $\mu = 2.9$ on.
- It gives a test invariant: $b(\text{spread}, \text{min\_dist}) = b(1, \mu)$ and $a(\text{spread}, \text{min\_dist}) \cdot \text{spread}^{2b} = a(1, \mu)$. For power-of-two spreads with `min_dist = μ·spread` exactly, $\mu$ is bit-identical and the invariance holds to $1.4 \cdot 10^{-15}$ (measured for $\mu \in \{0, 0.1, 0.5, 1, 1.5, 2\}$ and spreads 0.25, 0.5, 2, 4).
  - For other spreads, `min_dist / spread` can differ from $\mu$ in the last bit (e.g. $0.075 / 0.05 \ne 1.5$). The stopping rule then leaves the two fits up to about $10^{-8}$ apart; the technical review measured $9.1 \cdot 10^{-9}$.

### 11.3 Domain

**Choice** (Q4, accepted): fitting requires $\mu = \text{min\_dist}/\text{spread} \le 2$ (V1). Beyond it, pass $a$ and $b$.
- For $\mu \le 2$, the algorithm of §11.4 converges in at most 36 iterations (measured on a 0.01 grid of $\mu$ over $[0, 2]$), within $3 \cdot 10^{-8}$ relative of a tightly converged bounded reference solver.
- As $\mu \to 3$ the target becomes constant 1 on the grid, and the fit degenerates ($\hat{a} \to 0$, $b \to \infty$). At $\mu = 2.75$ it did not converge in 200 iterations. At $\mu = 2.5$, $b = 7.17$.
- [UL-umap] `UMAP._validate_parameters` is stricter: it raises when `min_dist > spread`. ACTIONet's defaults sit at $\mu = 1$.
- With `spread` in $[10^{-3}, 10^{3}]$ (V1, R5), every fitted $a$ over $\mu \in [0, 2]$ lies in $[1.9 \cdot 10^{-27}, 9.7 \cdot 10^{19}]$, a normal float (§3.2).

### 11.4 Levenberg-Marquardt iteration [LM]

All in double. With $L_i = \log z_i$:

```text
FIT_AB(spread, min_dist) -> (a, b, iterations, exit):
    mu = min_dist / spread
    for i = 1..300: z_i = 3.0 * i / 300.0; L_i = log(z_i); psi_i = (z_i < mu) ? 1 : exp(-(z_i - mu))
    SSE(a, b)   = sum_i (f_i - psi_i)^2,  f_i = 1 / (1 + a * u_i),  u_i = exp(2 * b * L_i)
    (a, b) = (1, 1); lambda = 1e-3; S = SSE(a, b)
    exit = max_iter
    for it = 1 .. 200:
        r_i = f_i - psi_i
        Ja_i = -u_i * f_i^2;  Jb_i = -2 * a * u_i * L_i * f_i^2      // d f_i / d a, d f_i / d b
        A00 = sum Ja^2; A01 = sum Ja*Jb; A11 = sum Jb^2; g0 = sum Ja*r; g1 = sum Jb*r
        accepted = false
        while lambda <= 1e16:
            D00 = A00 * (1 + lambda); D11 = A11 * (1 + lambda)      // (J'J + lambda diag(J'J)) delta = -J'r
            det = D00 * D11 - A01^2
            if det > 0 and finite(det):
                da = (-g0 * D11 + g1 * A01) / det
                db = (-g1 * D00 + g0 * A01) / det
                (a', b') = (a + da, b + db)
                if a' > 0 and b' > 0 and finite(a', b') and SSE(a', b') < S:
                    accepted = true; break
            lambda = 10 * lambda
        if not accepted: exit = no_decrease; break
        dS = S - SSE(a', b'); (a, b) = (a', b'); S = SSE(a, b)
        lambda = max(lambda / 10, 1e-12)
        if (|da| <= 1e-12 * |a| and |db| <= 1e-12 * |b|) or dS <= 1e-15 * S: exit = converged; break
    return (a * exp(-2 * b * log(spread)), b, it, exit)
```

**Constants.**
- **From [LM]:** the damped normal equations with Marquardt's diagonal scaling $(J^TJ + \lambda\,\operatorname{diag}(J^TJ))\,\delta = -J^Tr$, and the rule that a step is accepted only if it lowers the sum of squares. The factor 10 by which $\lambda$ is divided after an accepted step and multiplied after a rejected one is Marquardt's suggested value (cited from [LM], not re-read in this session).
- **Choice** (provenance finding 6), with the reason for each:
  - the start point $(1, 1)$: the default `p0` of `scipy.optimize.curve_fit`, which PL.1's reference uses;
  - $\lambda_0 = 10^{-3}$: a small initial damping, close to Gauss-Newton;
  - the floor $10^{-12}$ and the cap $10^{16}$ on $\lambda$: keep $\lambda$ in double's useful range; at the cap no step lowers the SSE at machine precision;
  - 200 iterations: five times the measured maximum for $\mu \le 2$;
  - the step tolerance $10^{-12}$ and the SSE tolerance $10^{-15}$: stop at the limit of double precision.

  The stopping rule `no_decrease` is forced by [LM]'s acceptance rule.

**Properties.**
- The iterate is always finite and positive, because every accepted step keeps $a, b > 0$. If the 200-iteration limit is reached, the current iterate is returned with `exit = max_iter`. This never happens for $\mu \le 2$.
- **Test seam** (S10): the fit function returns the iteration count and the exit reason (`converged`, `no_decrease` or `max_iter`) with $(a, b)$. `resolveUmapLayout` uses only $(a, b)$.
- **Accuracy.** A Python prototype of exactly this iteration agrees with a tightly converged reference (scipy `least_squares`, `ftol = xtol = gtol = 1e-15`):
  - to $\le 1.1 \cdot 10^{-8}$ relative on the grid of §11.5;
  - to $\le 2.7 \cdot 10^{-8}$ for every $\mu \in [0, 2]$ tested, at `spread` from 0.05 to 20.

  The technical review reproduced this line for line.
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
- Rows with equal $\mu$ share $b$, and $a \cdot \text{spread}^{2b}$. For example, (0.5, 0.5) and (1, 1) both have $b = 1.92929$; (1, 0.5) and (2, 1) both have $b = 1.33419$. This is the §11.2 invariant.
- The fitted $b$ rises from 0.790 ($\mu = 0$) through 1.929 ($\mu = 1$) to 3.891 ($\mu = 2$).

---

## 12. Initialization and D9

### 12.1 Engine

- $Y[i][c]$ = `(float) init(i, c)` for $c < d$, round to nearest, read straight from the view (float32 or float64, any strides) into the float buffer. Float32 input is copied bit for bit. Columns $c \ge d$ are ignored.
- V5 requires finite values within float32 range. **Choice:** a finite double that overflows float32 is rejected rather than turned into $\pm\infty$.
- This pass is parallel over rows and deterministic.

### 12.2 No rescaling

[UL-umap] `simplicial_set_embedding` rescales every initial embedding to $[0, 10]$ per column. After spectral or PCA initialization it also adds $N(0, 10^{-4})$ noise (`noisy_scale_coords`, `noise=0.0001`). For a user array with duplicate rows it adds noise of scale `0.001 * nndist`.

**Choice:** the engine does none of this. It uses `init` as given.
- ACTIONet's pipeline standardizes its initial coordinates with `scale` (column mean 0, sample standard deviation 1; `tools/scale.py`) before the layout.
- The scale of the initialization interacts with $a$, $b$ and `min_dist`, and the pipeline, not the engine, owns that choice.
- The Python wrapper's SVD initialization already standardizes (`layout.py`).

### 12.3 D9 (z-jitter), in the Python pipeline

**Why.** With a 3D initialization whose third column is constant, every $\Delta_z = 0$, so every term's z-component is 0 (§5.1: $h_c \propto \Delta_c$), and Adam and SGD never move z. The 3D layout would stay planar. A small seeded jitter breaks that symmetry.

**Engine resolution (a PL.4 change; N13).** `run_actionet` currently passes `layout_engine` to `layout_network` unresolved. PL.4 adds one call, `engine = resolve_layout_engine(layout_engine)` (from `visualization/layout.py`), before step 5. It passes the resolved name to both layout steps and uses it for D9.

**Rule** (`pipeline.py`, step 6 of `run_actionet`; **approved for the new engine only**):
- Applies when the resolved engine is `"actionet"` and `initial_coordinates.shape[1] < 3`, where `initial_coordinates` is the init matrix of step 5.
- Then, with the pipeline's `seed` and `n_obs` = `adata.n_obs`:
  ```python
  init_3d = scale(np.column_stack([adata.obsm[layout_2d_key], np.zeros(n_obs)]))   # z column is 0 after scale
  z = np.random.default_rng(operator.index(seed) % 2**64).normal(loc=0.0, scale=1e-4, size=n_obs)
  init_3d[:, 2] += z                                                                  # after scale: stays at 1e-4
  ```
- `scale` maps a zero-variance column to 0 (it divides by 1), so adding after `scale` keeps the jitter at standard deviation $10^{-4}$. The amplitude follows [UL-umap] `noisy_scale_coords` (`noise=0.0001`).
- **Choice:** `operator.index(seed) % 2**64` makes any integer seed valid for `default_rng`, and matches the seed the binding receives (§15.3).
  - A conversion to a Python int first is required (R1). Under numpy 2, `np.int64(-1) % 2**64`, `np.int64(5) % 2**64`, `np.uint64(7) % 2**64` and `np.int32(3) % 2**64` all raise `OverflowError`, because the Python int $2^{64}$ cannot be converted to the numpy type (checked with numpy 2.5.4).
  - `operator.index`, not `int()` (revised in revision 3, code review finding 6). It accepts Python and numpy integers and `bool`, whose index is 0 or 1. It raises `TypeError` for floats and strings, which `int()` would silently truncate or parse (`int(1.9)` is 1 and `int("1")` is 1).
  - By the pipeline's step 6, its step-5 2D layout has already taken the seed through `compute_layout`'s range check (§15.2, step 5.3), so the seed lies in $[-2^{63}, 2^{64})$.
- With `engine="uwot"` the z column stays 0, and uwot's output does not change.
- Reference draws, informative only. numpy does not promise that `Generator` streams stay the same across releases (NEP 19), so tests recompute the draws with the installed numpy rather than compare with this table (numpy 2.5.4):

| seed | first 5 values of `default_rng(operator.index(seed) % 2**64).normal(0, 1e-4, 5)` |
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
| `backend` | Checked by V0: must be `Cpu`. |

- **Parallel regions.**
  - The preparation passes 1 to 3, the init copy, passes A and B of every epoch, the in-place epoch and the divergence guard use `parallel_for_safe` (`core/parallel.hpp`).
  - No exception escapes an OpenMP region. The first exception in a body (for example V5's `std::invalid_argument`) stops the region's remaining iterations and is rethrown after the region ("Execution policy and parallel safety", `DECISIONS.md`).
  - **The one exception is the final output write.** It is a plain loop with no cancellation check and no throwing body, serial or `#pragma omp parallel for` without `parallel_for_safe`, and it runs after the last point where an exception can occur (§3.5, S7).
- **Cancellation.**
  - `cancellation_point()` at the start of each epoch, plus the polling inside `parallel_for_safe`.
  - The token's poll runs only on its owner thread, at most every 200 ms for the binding's token.
  - `Cancelled` surfaces as `KeyboardInterrupt` in Python through `interruptible()`.
  - Latency is bounded by one epoch plus the poll interval.
- **Determinism guarantees.**
  - Batch mode: `out` bitwise identical for every `n_threads` and schedule, on one build and machine (§7.4).
  - In-place mode: bitwise identical only on one thread.
  - The random stream (§10) is identical on every platform.
  - Coordinates across platforms or builds are T2 (fused multiply-add differs; until revision 4, libm's `powf` did too, and since revision 5 the power is the same to within about $10^{-16}$ relative before its rounding, §5.5). The cross-platform goldens are T2 (parent plan PL.6).
  - The prepared edges (§4) are identical for CSR and CSC input of the same canonical matrix; for float32 values and float64 values that are widened float32 values; and for int32, int64 and uint64 indices. So is `out`.

---

## 14. Memory and complexity

Let $m$ be the kept edges, nnz the stored entries, $n$ the vertices, $d$ the dimensions. All buffers are owned by the engine; the caller's graph, init and output are not counted.

| Buffer | Bytes | Lifetime |
|---|---|---|
| Edge records | $16m$ | whole call |
| Row offsets (uint64) | $8(n + 1)$ | whole call |
| CSC-to-CSR copy (CSC input only) | $8\,\text{nnz} + 4(n+1)$ (float32 values, int32 indices) up to $16\,\text{nnz} + 8(n+1)$ (float64, int64) | preparation only |
| Counting-transpose histograms (CSC input only) | $n_{\text{tasks}} \cdot n$ counts of 4 or 8 bytes, at most $\min(\text{threads}\cdot n, \text{nnz})$ counts (N6) | during the conversion |
| $Y$ | $4nd$ | epochs |
| `grad` (batch) | $4nd$ | epochs |
| Adam $m_1$, $m_2$ (batch) | $8nd$ | epochs |
| Power tables (`umap` only, §5.5; revision 5) | about 10 KB (256 + 1024 doubles), one per call, shared by the threads | whole call |

- **Per-vertex bytes** in the epoch phase: $16d + 8$ (batch), $4d + 8$ (in place).
- **Peak:**
  $$M_{\text{peak}} = 16m + 8(n+1) + \max\big(C_{\text{csc}},\; c_d\, n d\big), \qquad c_d \in \{16, 4\},$$
  with $C_{\text{csc}}$ the conversion copy plus its histograms (0 for CSR input).
- **Example** (illustrative sizes): $n = 200{,}000$, $m = 10^7$, $d = 3$, batch mode, CSR input: $160 + 1.6 + 9.6 \approx 171$ MB. The P0 baseline of the uwot path was 12.0 GB dRSS at 200k cells.
- **Time:**
  - Per epoch: $O(m)$ to test due edges, $O(n d)$ for pass B, and $O\big(\sum_{q \in D_e} (1 + n_{\text{draw}})\, d\big)$ for the terms.
  - Over the run: $O\big(N(m + nd) + (1 + r)\, d \sum_q \lfloor N/T_q \rfloor\big)$, with $\sum_q \lfloor N/T_q\rfloor \le N \sum_q w_q / w_{\max}$.
  - Preparation: $O(\text{nnz} + n)$, parallel.
  - Curve fit: $O(300 \times \text{iterations})$.
  - Power tables (`umap`): 254 calls of `exp2` and 256 of `pow` in double, a few microseconds.
- **No 32-bit edge limit:** offsets and positions are uint64, and counters hold $q < 2^{36}$.

**Follow-ups** (code review, finding 12). These are listed only. They are not required by this spec, and do not change any result.
- **Balance of pass B.** Its static schedule over fixed 16384-coordinate blocks gave about 50% balance at $n = 200{,}000$, $d = 2$, 14 threads (25 blocks). `Schedule::Dynamic(1)` or a smaller fixed block would balance better. Either keeps bitwise determinism, as long as block starts stay fixed multiples of the block size (§7.1).
- **Per-task scratch for $d \notin \{2, 3\}$.** These paths allocate their per-row scratch once per task per epoch. Allocating it once per thread, or once per call, would remove the repeated allocation.

---

## 15. Python surface (PL.4)

The PL.2 seam (commits `b842715` and `938bc3a`) already provides `resolve_layout_engine`, the dispatch in `layout_network`, the parameter record, and the signatures of `_layout_actionet.check_arguments` and `_layout_actionet.compute_layout`. PL.4 implements the two functions, the binding and D9. It does not change `layout.py`.

### 15.1 Engine selection

- **PL.2, done.** `layout_network(..., engine=None)` resolves the engine on every call through `resolve_layout_engine`: the argument, then `ACTIONET_LAYOUT_ENGINE`, then `"uwot"` (or `"actionet"` in a build without uwot).
  - Names are compared after `.strip().lower()`. An unknown name raises `ValueError`; a non-string raises `TypeError`.
  - `"uwot"` in a build without uwot raises `ValueError`.
- **PL.4, to do** (N13). `run_actionet(..., layout_engine=None)` resolves the engine once before step 5, and uses the result for both layout steps and for D9 (§12.3).

### 15.2 Check order and rules for `engine="actionet"`

The order below is what `layout_network` does at `938bc3a` (S3):
1. `engine = resolve_layout_engine(engine)`.
2. `layout_network` lower-cases `method` and checks it against the five names `umap`, `tumap`, `largevis`, `leopold` and `leopold2` (`ValueError`).
3. `_layout_actionet.check_arguments(method=..., pcg_rand=..., rng_type=..., grain_size=..., ai=..., aj=..., opt_method=..., batch=...)` runs next, before the network and `initial_coords` are looked at, and so before an SVD initialization is computed. `opt_method` and `batch` are new in revision 4, with the keyword defaults `"adam"` and `True`. In this order, it:
   1. raises `ValueError` for `method` `"leopold"` or `"leopold2"`, naming `engine="uwot"` as the engine that supports them;
   2. validates `rng_type` itself, because `layout_network` checks it only on the uwot path. It uses the uwot path's rules and messages:
      - if it is not `None` and not a string: `TypeError("`rng_type` must be a string when provided.")`;
      - otherwise its `.strip().lower()` value must be one of `"pcg"`, `"tausworthe"`, `"deterministic"`, else `ValueError(f"Invalid `rng_type` '{rng_type}'. Must be one of {sorted(valid_rng)}.")`. This rejects `""` and unknown names.
   3. checks `opt_method` with `batch`, by the rules of step 5.1 (revision 4);
   4. issues **one** `UserWarning` listing every uwot-only argument set to a non-default value. It goes through `actionet._warnings.warn`, so that it names the line that called into actionet (revision 4; revisions 1-3 used `stacklevel` for the caller of `layout_network`, which is `pipeline.py` for a call from `run_actionet`). The arguments:
      - `pcg_rand` is not `True`;
      - `rng_type` is not `None` (valid by then);
      - `grain_size != 1`;
      - `ai is not None`;
      - `aj is not None`.

      `ai` and `aj` are not coerced or length-checked.
   The Perturb-seq pipeline maps its default `""` to `None` before the call (`secondary_analysis.py:402`, `rng_type=args.umap_rng_type or None`), so its defaults neither raise nor warn.
4. `layout_network` resolves the network, computes or looks up `initial_coords`, and checks its shape (rows equal `n_obs`, at least `n_components` columns).
5. `layout_network` calls `_layout_actionet.compute_layout(G, np.asarray(initial_coords), method=..., n_components=..., spread=..., min_dist=..., n_epochs=..., learning_rate=..., repulsion_strength=..., negative_sample_rate=..., approx_pow=..., batch=..., a=..., b=..., opt_method=..., alpha=..., beta1=..., beta2=..., eps=..., seed=..., n_threads=..., verbose=...)`. The init is passed in whatever float dtype and strides `layout_network` resolved. `compute_layout`:
   1. checks `opt_method` (revision 4; §9.2) with the helper of step 3.3, before the layout is computed, and names the optimizer that runs:
      - a value that is not a string raises `TypeError`;
      - after `.strip().lower()`, a value other than `"adam"` and `"sgd"` raises `ValueError`;
      - `"sgd"` with `batch=True` raises `ValueError`, with a message that names both ways out: the default `opt_method="adam"`, or `batch=False` for SGD in place;
      - otherwise the optimizer that runs is `"adam"` in batch mode and `"sgd"` in place. With `batch=False`, `"adam"` and `"sgd"` both run SGD in place, without a warning (§8.1).

      Revisions 1-3 read the private switch `ACTIONET_LAYOUT_ATTRACTION_SCALE` in this step. It is removed, and the variable has no effect.
   2. slices `initial_coords[:, :n_components]`, a numpy view with no copy;
   3. converts the seed (N12, R1; revised in revision 3, code review findings 6-7):
      - `s = operator.index(seed)`. It raises `TypeError` for floats and strings, and accepts Python and numpy integers and `bool`.
      - If `s` lies outside $[-2^{63}, 2^{64})$ (the union of the int64 and uint64 ranges), it raises `ValueError` naming `seed`, before any computation. `layout_network`'s raw record stores `seed` as an integer, and an AnnData cannot write a Python int outside those ranges to HDF5. The probe showed the layout being computed and then failing at persist, or later at `write_h5ad`.
      - It passes `s % 2**64` to the binding;
   4. calls the binding (§15.3), passing every argument it takes. `approx_pow` is not passed: it is accepted and ignored, without a warning, because its default is `True` and a warning would fire on every call (§5.5);
   5. returns `(coords, resolved)`, with `resolved` = `{"resolved_n_epochs": int, "resolved_alpha": float, "resolved_opt_method": str}`, plus, except for `largevis`, `"resolved_a"` and `"resolved_b"` (floats). `resolved_opt_method` is the optimizer of step 5.1. `resolved` has no key for `approx_pow` or for $\eta$. `layout_network` adds every key of `resolved` to the record unchanged.
6. `layout_network` writes the record (§15.4) and the coordinates.

All other parameter errors come from the engine: its `std::invalid_argument` surfaces as `ValueError`.

**Documentation** (revision 4; it replaces revision 1's note S8 on the step size of batch SGD). `_layout_actionet.py`'s module documentation states the rules of this section:
- batch mode steps with Adam, and `opt_method="sgd"` needs `batch=False`;
- `approx_pow` has no effect;
- the attraction weight of batch mode is always 2.

The `approx_pow` and `opt_method` entries of the `layout_network` docstring should say the same for `engine="actionet"`. That docstring is outside PL.4's files; the orchestrator owns those lines.

### 15.3 Binding `wp_layout_umap.cpp` (always compiled)

**Signature.** `_core.layout_umap(G, initial_coords, method, n_components, spread, min_dist, a, b, n_epochs, learning_rate, repulsion_strength, negative_sample_rate, batch, alpha, beta1, beta2, eps, seed, thread_no, verbose)`. Revision 4 removes `approx_pow`, `opt_method` and `batch_attraction_scale`.
- **No keyword argument has a default value** (provenance finding 4). `compute_layout` always passes every argument, so the defaults live in one place on the C++ side, `UmapLayoutParams` (§3.2), and in `layout_network`'s public signature on the Python side.
- **Types** (N12):
  - `G`: scipy sparse;
  - `initial_coords`: ndarray;
  - `method`: `str`, one of `"umap"`, `"tumap"`, `"largevis"`, mapped to `UmapMethod` in the binding; any other value raises `ValueError`;
  - `n_components`, `n_epochs`, `thread_no`: `int`;
  - `spread`, `min_dist`, `a`, `b`, `learning_rate`, `repulsion_strength`, `negative_sample_rate`, `alpha`, `beta1`, `beta2`, `eps`: `float`;
  - `batch`, `verbose`: `bool`;
  - `seed`: `std::uint64_t` (an int in $[0, 2^{64})$; `compute_layout` passes `operator.index(seed) % 2**64` after its range check, so pybind11's `TypeError` for out-of-range values cannot occur, and numpy integer seeds work).
- **Returns** `(coords, resolved)`:
  - `coords`: a float64 C-order `(n, n_components)` array;
  - `resolved`: `{"n_epochs", "alpha", "a", "b"}` from `resolveUmapLayout`. `compute_layout` renames these keys to `resolved_*` and drops `a` and `b` for `largevis`.

**With the GIL held:**
1. `held_sparse(G, "G")`. It views f32/f64 and i32/i64 with no copy, and canonicalizes non-canonical input.
2. `held_dense_any(initial_coords, "initial_coords")`. It views float32 and float64 in their own dtype and strides; other dtypes are copied once, as float64.
3. Build `UmapLayoutParams`. `batch_attraction_scale` keeps its default, 2.
4. `resolveUmapLayout` (`ValueError` on invalid input).
5. Allocate the output array and a writable `DenseView` of it.

**Compute:** `interruptible(make_policy(thread_no, verbose), [&](const ExecutionPolicy& pol) { layoutUmap(graph, init, out, params, pol); })`, following the pattern of `wp_network.cpp:65-76`. `layoutUmap`'s `std::runtime_error` (§3.5) surfaces as `RuntimeError`, and `Cancelled` as `KeyboardInterrupt`.

**Choice** (Q7, accepted): `held_dense_any`, not `held_dense` as the parent plan's PL.4 says. `held_dense` materializes float32 or strided input into a float64 copy, while `held_dense_any` keeps the dtype and strides. float32 init is therefore read straight into the engine's float buffer (**Design**, "Memory"). Since `938bc3a`, `layout_network` passes the init to `compute_layout` unconverted, so this holds end to end (S1).

**Registration:** `init_layout_umap` (or a name of the implementer's own) is called from `_core.cpp`, unconditionally. `wp_build_info.cpp` appends `"actionet"` to `layout_engines`, unconditionally (§1.4).

### 15.4 Outputs and the parameter record

- **`obsm[key_added]`:** the returned float64 `(n_obs, n_components)` C-contiguous array, the same key and dtype as the uwot path. `key_added=None`, the default since `dev-core-cleanup` `128de7b` (merged into PL as `3d297e2`), resolves to `f"{method}_{n_components}d_{network_key}"`, the key of `run_actionet`; the record below uses the resolved key.
- **`uns[f"{key_added}_params"]`** is written by `layout_network` in the same `persist_updates` call as the coordinates (S2).
  - **Raw keys, the same for both engines**, with the caller's arguments as given:
    - `engine`, `network_key`;
    - `initial_coords`: `"svd"`, the `obsm` key, or `"array"`;
    - `method`, `n_components`, `spread`, `min_dist`, `n_epochs`, `learning_rate`, `repulsion_strength`, `negative_sample_rate`, `approx_pow`, `batch`, `a`, `b`, `opt_method`, `alpha`, `beta1`, `beta2`, `eps`, `seed`.

    For example, `n_epochs` is 0, `a = b = 0.0` and `alpha = -1.0` when the defaults are used.
    - `approx_pow` has no effect with the new engine (§5.5), so revision 4 makes it a uwot-only key (written in `layout.py` since PL.6's `703347d`).
  - **uwot only:** `pcg_rand`, `rng_type`, `grain_size`.
  - **actionet only:** the values the engine used, from `compute_layout`'s `resolved`:
    - `resolved_n_epochs` (int);
    - `resolved_alpha` (float, $\alpha_0$);
    - `resolved_opt_method` (str): the optimizer that ran, `"adam"` in batch mode and `"sgd"` in place (revision 4). The raw `opt_method` stays as given;
    - except for `largevis`, `resolved_a` and `resolved_b` (floats: fitted, given, or 1.0 for `tumap`).

    Revisions 1-3 also wrote `resolved_batch_attraction_scale` in batch mode, while the private switch existed (R4). Revision 4 removes both.

    **Choice:** the `resolved_a` and `resolved_b` keys are omitted for `largevis` because they do not apply. The raw `a` and `b` stay, as for every method.
- **Verbose** (N19). With `verbose=False`, nothing reaches stdout or stderr, **except** the §15.2 `UserWarning` when uwot-only arguments are set. With `verbose=True`, the wrapper's own lines (e.g. "Computing initial coordinates ...") keep going to stdout, and the engine's go to stderr.

---

## 16. Test obligations

### 16.1 C++ (`src/libactionet/tests/test_umap_layout.cpp`, registered with `test_common.hpp` as in `tests/CMakeLists.txt:58-60`)

| ID | Obligation | Sections |
|---|---|---|
| U1 | Curve fit: (1) matches every "ref" row of §11.5 at `rtol = 1e-3`, and umap-learn's value for (1, 0.1) at `rtol = 1e-3`; (2) through the fit seam, exits by `converged` or `no_decrease` within 50 iterations for every $\mu$ on a 0.05 grid over $[0, 2]$; (3) scale invariance of §11.2 to $10^{-12}$ for spreads 0.25, 0.5, 2, 4 with `min_dist = μ·spread` exact, and to $10^{-7}$ for arbitrary spreads (S10); (4) `min_dist > 2*spread` with $a = b = 0$ raises `invalid_argument`. | §11 |
| U2 | For each method, through the term seam (revision 4: the exact power only; revision 5: the power of §5.5): (1) the unclipped term $\kappa(s)\Delta$ matches the central difference (in double, $h = 10^{-4}$) of $-\ell(\lVert y_i - y_t\rVert^2)$ w.r.t. $y_i$, for $s \in \{0.01, 0.3, 1, 2.5, 10, 100\}$ and random directions, at `rtol = 1e-4`. umap is checked with $\varepsilon = 0$ against the closed form; tumap and largevis also with their real $\varepsilon$. (2) $\kappa_{\text{rep}}(s;\varepsilon)\cdot(\varepsilon + s)/s = \kappa_{\text{rep}}(s; 0)$ to float precision. (3) $s = 0$ gives 0. (4) The clip maps NaN to 0 and $\pm\infty$ to $\pm 4$. (5) (revision 5) The power $Q$ through the term constants, for $b \in \{0.79, 0.8, 0.895, 1, 1.334, 1.929, 2.5, 3.891\}$ (fitted) and $\{10^{-3}, 0.5, 6, 16\}$ (given), on 40,000 values of $s$ each (half log-uniform in $[10^{-6}, 10^{4}]$, half uniform over the bits of normal floats): within 1 ulp of `(float) std::pow((double) s, (double) e)` when that is a normal float, $+\infty$ when it overflows, within $2^{-149}$ below `FLT_MIN`; $Q(1) = 1$; $Q = 1$ for $b = 1$; `std::pow`'s value for zero, subnormal, infinite, NaN and negative $s$. Dropping the cubic term fails it (at $b = 16$). | §5 |
| U3 | FD-E and FD-S of §7.3 through the `batch_gradient` seam, for $\eta = 1$ and $\eta = 2$ (Propositions B1 and B2; S9). | §7.1-7.3 |
| U4 | For random $T \in [1, N]$, $N \in [1, 800]$ and $r \in \{0.25, 0.5, 1, 3, 5, 7.3, 100\}$, running the schedule step over $N$ epochs: (1) the sample count is within 1 of $\lfloor N/T\rfloor$; (2) each due epoch is within 1 of $\lceil kT\rceil$; (3) the negative total is within 1 of $\max(0, \lfloor t_{\text{last}}/\text{neg\_period}\rfloor - 1)$; (4) every $n_{\text{draw}} \le 2r + 2$. Example: $T = 1$, $r = 3$, $N = 10$ gives 10 samples and 28 negatives (1 at the first sample, then 3 each). | §6.3-6.4 |
| U5 | RNG: every row of §10.3; the `splitmix64.c` equivalences; the $\chi^2$ values of §10.4 (to $10^{-3}$) and their thresholds; bounded values in $[0, n)$. | §10 |
| U6 | Edge preparation equals a brute-force reference (serial, in double, straight from §4) on random graphs with empty rows, fully pruned rows, self loops, explicit zeros and implicit ones; float32 and float64 values; int32, int64 and uint64 indices; CSR and CSC. Errors, all `invalid_argument`: negative, NaN or infinite weights; a column index out of range (including negative); a bad `indptr`. | §4, §3.4 |
| U7 | Batch output bitwise equal (`memcmp`) at 1, 2, 4 and 8 threads, for each method (batch mode steps with Adam; revision 4); so is `batch_gradient`. Also equal for CSR and CSC input, and for float32 weights against float64 weights **that are widened float32 values** (N10). In-place mode with `deterministic = true` is bitwise equal across `n_threads`. The batch runs use $nd \ge 4 \times 16384$, e.g. $n = 25{,}000$ and $d = 3$, so that pass B spans several of its fixed blocks, the last one partial (§7.1; revised in revision 3, code review finding 5). | §7.1, §7.4, §8.2, §13 |
| U8 | Cancellation: (1) a pre-cancelled token throws `Cancelled` and leaves `out` unchanged; (2) a token requested from another thread during a long run throws within one epoch plus 100 ms; (3) a request timed to arrive during the last epoch or the output write leaves `out` either unchanged or complete, never partial (S7); (4) an exception thrown in the parallel body (an out-of-range index found in pass 1) surfaces after the region as `invalid_argument`. | §13, §3.5 |
| U9 | The offset helper on synthetic row counts summing above $2^{32}$ (e.g. three rows of $2^{31} + 5$) gives exact uint64 offsets. Counter packing with $q \ge 2^{32}$ matches §10.3. | §4.4, §10.2 |
| U10 | Each V0 to V4 violation throws `invalid_argument` before any work, and `out` is unchanged. This covers every parameter range, including the float-safe bounds (S6): `eps` below `FLT_MIN` or above 1; `learning_rate`, a positive `alpha` and `batch_attraction_scale` above $10^{6}$; `negative_sample_rate` below $10^{-6}$; `n_epochs` above 65,536; and the R5 bounds, i.e. `spread` outside $[10^{-3}, 10^{3}]$, a given `a` outside $[10^{-30}, 10^{30}]$ or `b` outside $[10^{-3}, 16]$, and `repulsion_strength` in $(0, 10^{-30})$ or above $10^{6}$. It also covers: a cast method or backend; a non-square G; init rows or columns; out dtype, shape, writability, element-distinctness and overlap with init, including strides whose products would overflow (N5), and an out whose extent does not fit in 64 bits. | §3.4 |
| U11 | Optimizer units: the Adam step against a reference computed in double from the same float inputs (revised in revision 3, code review finding 1; N9). Revision 4 removes the batch SGD step and its check.<br>**Bound.** Each float result must satisfy $\lvert\text{out} - \text{ref}\rvert \le 4\epsilon_{32} \cdot \Sigma$, with $\epsilon_{32} = 2^{-23}$ (`FLT_EPSILON`) and $\Sigma$ the sum of the absolute values of the expression's terms:<br>- the moments: $\lvert\beta_1 m_1\rvert + \lvert(1 - \beta_1) g\rvert$ and $\lvert\beta_2 m_2\rvert + \lvert(1 - \beta_2) g^2\rvert$;<br>- the Adam step: $\lvert y\rvert + \lvert\alpha_e \hat{m}_1/(\sqrt{\hat{m}_2} + \epsilon)\rvert$. At $\tau = 1$ that step is $\alpha_e\, g/(\lvert g\rvert + \epsilon)$.<br>**Why not ulp.** A criterion in ulp of the result is unsound. Without fused multiply-add, the step `y + α·u` is rounded twice. When $y \approx -\alpha u$ the result is small, and its ulp distance from a once-rounded reference is unbounded: 473 ulp in the review's replay, and CI's portable x86-64 leg has no FMA. The bound holds with and without contraction.<br>**Alternative.** An exact float replay is allowed only where both the engine's expression and the replay are compiled with contraction off.<br>Also: the $\beta = 0$ edge cases; `alpha < 0` uses `learning_rate`; `alpha == 0` raises. | §9 |
| U12 | Output captured at the file-descriptor level (`dup2` on fds 1 and 2), because `stderr_printf` is `fprintf(stderr, ...)` (S11d). With `verbose = false` (either switch) nothing is written. With both true, all output is on stderr and there are at most 11 lines. | §3.7 |
| U13 | Output contract: (1) isolated vertices keep the value `(double)(float) init`, compared with `==`, so that a $-0.0$ that comes out as $+0.0$ passes (§3.5); (2) $n = 0$, $n = 1$, $m = 0$, $d = 1$; (3) init with extra columns (ignored, and not validated); (4) strided and negative-stride init and out, an out with a length-1 axis whose stride is arbitrary (e.g. 0 or $10^{9}$), and an empty out ($nd = 0$) with any strides: all accepted (V4; revised in revision 3, code review finding 8); (5) all outputs finite; (6) **the divergence guard** (R3): batch Adam with `learning_rate` $= 10^{6}$ (the cap, `alpha = -1`), $\beta_1 = 0.99$, $\beta_2 = 0.01$, `eps` = `FLT_MIN`, `repulsion_strength = 0`, $N = 200$, $d = 2$. Four vertices: $x \leftrightarrow z$ with weight 1, and $v \leftrightarrow u$ with weight $2/N = 0.01$ (period $N/2$). Init $x = (0, 0)$, $z = (1, 0)$, $v = (0, 3)$, $u = (1, 3)$.<br>- $v$ and $u$ get a gradient only when their edge is due: first at $t = 100$ or 101, depending on how the period rounds, and at most once more, at $t = 200$.<br>- That gradient is a nonzero attraction ($\Delta = (\mp 1, 0)$, $s = 1$), since $\gamma = 0$ leaves no repulsion to cancel it.<br>- In a float32 replay of §9.3, a coordinate that receives one gradient of any size in $[10^{-3}, 8]$ at $t \approx 100$ becomes non-finite 20-24 epochs later, well before $t = 200$.<br>- `layoutUmap` must throw `std::runtime_error` and leave `out` unchanged.<br>- Note on R3: without the step-size cap (e.g. `learning_rate = 1`), the recipe as R3 words it does not diverge under §6.6's decaying step. A mid-run gradient grows the coordinate to only about $7 \cdot 10^{37}$. The reviewer's $\tau = 89$ case has the gradient at $\tau = 1$ and a constant step.<br>- Revisions 1-3 also ran batch SGD at $\alpha = 10^{6}$ on the same graph, as a "stays finite" check. It went with batch SGD in revision 4. | §3.5, §12.1 |
| U14 | **Quality regression** (S11a, redesigned after R2). This catches errors that U2 and U3 cannot, such as a step of $y - \alpha g$ or an update that is never applied.<br>**Dataset** (one fixed labelled dataset):<br>- A ring of 10 Gaussian clusters in 10-D. Cluster $c \in \{0, \dots, 9\}$ has centre $(8\cos(2\pi c/10),\, 8\sin(2\pi c/10),\, 0, \dots, 0)$ and 100 points, centre plus $N(0, I_{10})$ noise, label $c$; $n = 1000$.<br>- Points are drawn with `std::mt19937_64(3)` and `fill_standard_normal` (`utils_internal/utils_decomp.hpp`), cluster by cluster.<br>**Graph** (UMAP's fuzzy 15-NN graph, built in the test):<br>- exact 15 nearest neighbours by brute force, self excluded, ties by index;<br>- $\rho_i$ = distance to the nearest neighbour;<br>- $\sigma_i$ by bisection, so that $\sum_j \exp(-\max(d_{ij} - \rho_i, 0)/\sigma_i) = \log_2 15$ to $10^{-5}$;<br>- $w_{ij} = \exp(-\max(d_{ij} - \rho_i, 0)/\sigma_i)$;<br>- the fuzzy union $W + W^T - W \circ W^T$ ([UL-umap] `fuzzy_simplicial_set`), as canonical CSR with float32 weights.<br>**Initialization:** $n \times 2$ seeded $N(0, 1)$ from the same generator after the points, passed as `init`. A random init, because a PCA or SVD init already scores purity 0.974 and would let an engine that never moves a point pass.<br>**Runs:** every method with batch Adam (defaults); every method in place (SGD, one thread, defaults). Revision 4 removes the batch SGD runs.<br>**Metrics at $k = 15$:**<br>- *label purity*: the mean fraction of a vertex's 15 nearest embedding neighbours that share its label;<br>- *neighbourhood preservation*: the mean of $\lvert A_i \cap B_i\rvert / \min(15, \deg i)$, where $A_i$ is the vertex's 15 highest-weight graph neighbours (ties by index) and $B_i$ its 15 nearest embedding neighbours.<br>**Pass** (absolute floors): purity $\ge 0.9$; neighbourhood preservation $\ge 0.2$ **and** $\ge 10 \times$ the init's. A tighter frozen value may be added later, on top of the floors.<br>**Measured** (a Python replay of this spec's batch and in-place modes on the same recipe, with numpy data seeds 3-5 and layout seeds 0-1):<br>- every run: purity $\ge 0.969$ and neighbourhood preservation $\ge 0.35$;<br>- the random init: 0.099 and 0.014;<br>- a no-op run ($\alpha_0 = 0$) stays at the init's values;<br>- the technical review's sign-flipped step gave $\le 0.095$ and $\le 0.007$. | §7, §8, §9 |
| U15 | **Resolved values** (S11b). $a = b = 0$, `n_epochs = 0` and `alpha = -1` give output bitwise equal to passing the resolved $a$, $b$, $N$ and $\alpha_0$ of `resolveUmapLayout` explicitly. | §3.1, §3.3 |
| U16 | **In-place semantics** (S11c). A two-vertex graph ($(0, 1)$ and $(1, 0)$, weight 1), `batch = false`, one thread, $N = 1$: the result equals a replay built from the schedule, term, squared-distance and RNG seams. In that replay the head moves by $+\alpha_e h$ and the tail by $-\alpha_e h$ per edge, and each negative moves only its head.<br>**Replay shape** (revised in revision 3, code review finding 2). The replay computes $\Delta$ and $s$ through the engine's squared-distance seam (§5.1), or at least in the engine's accumulation shape ($s = 0$, then $s \mathrel{+}= \Delta_c^2$ for $c = 0, \dots, d - 1$). Under GCC's default contraction, two algebraically equal float sums, such as `d0*d0 + d1*d1` and that loop, can differ by an ulp, which the umap coefficient amplifies. | §5.1, §8.1 |
| U17 | **Schedule advance across engine epochs** (new in revision 3, code review finding 3). Mutants that restore the records after the step would otherwise pass every test.<br>**Setup:** a graph with varied periods (e.g. 40 kept edges with $T$ spread over $[1, N]$, including non-integer $T$), $N = 200$, default $r$, $\gamma = 0$. Run `batch_gradient` for epochs $e = 0, \dots, N - 1$, and separately `inplace_epoch` on a fresh preparation.<br>**Checks,** for each edge, after the $N$ epochs, against U4's independent replay of the schedule step with the same period, $N$ and $r$:<br>(1) `next_s` equals the replay's exactly. It is a chain of float additions, which contraction cannot change.<br>(2) The sample count it implies, `round(next_s / T) - 1`, equals the replay's and lies within $\lfloor N/T\rfloor \pm 1$.<br>(3) `next_n` is within one negative period of the replay's, and the negative totals are within 1. `next_n`'s update is contractible, so a different fusing decision may move it by one negative period. | §6.3, §6.4, §7.1, §8.1 |
| U18 | **Clip placement with the real bound of 4** (new in revision 3, code review finding 4). Mutants that apply $\eta$ before the clip, or clip the summed row gradient, would otherwise pass every test.<br>**Setup:** through `batch_gradient`, clip bound 4, $\eta = 2$, $\gamma = 0$, all weights equal (every edge due every epoch). Method `umap` with given $a = 9$, $b = 1$, so that $\kappa_{\text{att}}(s) = -18/(1 + 9s)$.<br>(a) One row with one edge and $\Delta = (1/3, 0)$, so that $\kappa\Delta_x \approx -3$ (to float precision): `grad` $\approx 2 \cdot (-3) = -6$, not $\operatorname{clip}(2 \cdot (-3)) = -4$ ($\eta$ after each term's clip, §7.1).<br>(b) One row with two edges whose tails sit at the same point, $\Delta = (1/3, 0)$ for both: `grad` $\approx -12$. The summed row gradient is not clipped (§5.1).<br>(c) One row with one edge and $\Delta = (1/6, 0)$, so that $\kappa\Delta_x = -18/(1 + 0.25)/6 = -2.4$, and another with $\Delta = (0.05, 0)$, where $\lvert\kappa\Delta_x\rvert = 0.9/1.0225 \approx 0.88$: both unclipped, times 2.<br>(d) A term with $\lvert\kappa\Delta_c\rvert > 4$, e.g. given $a = 36$, $b = 1$ and $\Delta = (1/6, 0)$, giving $\kappa\Delta_x = -6$: it contributes exactly $\eta \cdot (-4) = -8$. | §5.1, §7.1 |

### 16.2 Python (`tests/test_layout_network.py`, parametrized by engine where the behavior is shared)

| ID | Obligation | Sections |
|---|---|---|
| P1 | The three methods run with both engines and give finite float64 `(n, d)` output under `key_added`. | §15.4 |
| P2 | An invalid method raises `ValueError`; with `engine="actionet"`, `leopold` and `leopold2` do too. | §15.2 |
| P3 | With `engine="actionet"`: (1) each uwot-only argument at a non-default value produces the single warning and does not change the output; (2) the defaults, and the Perturb-seq call's arguments (`grain_size=1`, `rng_type=None`, `batch`, `opt_method`), do not warn; (3) `rng_type=""` and unknown names raise `ValueError`, a non-string `TypeError`, with the uwot path's messages (S3). | §15.2 |
| P4 | Batch output identical at `n_threads` 1 and 4 (`engine="actionet"`). | §7.4 |
| P5 | float32 weights, int64 indices, and strided, C-order or float32 init give the same output as float64 weights that are widened float32 values (N10), int32 indices and F-order float64 init holding the same values. | §13, §15.3 |
| P6 | Ctrl-C interrupts a long layout (`tests/test_parallel_safety.py`'s `_interrupt_latency`). | §13 |
| P7 | Inputs unchanged after the call (`tests/test_const_inputs.py`'s `_call_and_check`). | §3.6 |
| P8 | `verbose=False` with otherwise default arguments prints nothing (capture both streams, including C-level stderr) (N19). | §3.7, §15.4 |
| P9 | `uns[f"{key_added}_params"]` has the raw keys of §15.4, identical for both engines, and for the new engine the `resolved_*` keys, equal to `resolveUmapLayout`'s values (no `resolved_a`, `resolved_b` for `largevis`) (S2). `resolved_opt_method` is `"adam"` in batch mode and `"sgd"` in place (revision 4; `resolved_batch_attraction_scale` is gone). | §15.4 |
| P10 | D9: with `ACTIONET_LAYOUT_ENGINE=actionet` and a two-column `layout_init_key`, the z column of the 3D init equals `default_rng(operator.index(seed) % 2**64).normal(0, 1e-4, n_obs)`, recomputed in the test; with uwot it is 0. This is run with a Python int seed and with numpy integer seeds (`np.int64(5)`, `np.int64(-1)`), which must not raise (R1). | §12.3 |
| P11 | `tests/backed/test_run_actionet_persist.py` passes with `ACTIONET_LAYOUT_ENGINE=actionet`: backed and in-memory runs are equal at one thread. | §13 |
| P12 | **Quality twin of U14** (S11a, redesigned after R2).<br>**Dataset:** an `AnnData` with U14's recipe in numpy. `rng = np.random.default_rng(3)` draws the 10 clusters' points in order, then the $n \times 2$ $N(0, 1)$ init. The fuzzy 15-NN graph goes in `obsp`.<br>**Call:** `layout_network` with the random init passed **explicitly** as the `initial_coords` array. Its default SVD init would already score purity $\ge 0.95$.<br>**Check for `engine="actionet"`:** U14's floors, i.e. purity $\ge 0.9$, and neighbourhood preservation $\ge 0.2$ and $\ge 10\times$ the init's. Run batch Adam (default) and `batch=False`, one thread (revision 4: no batch SGD).<br>**Check against uwot** (under `requires_uwot`): both engines run the default configuration with seeds 0, 1, 2 and the same init. The new engine's mean must be at least uwot's mean minus $\max(0.01,\, 2 \cdot \text{sd}_{\text{uwot}})$, for purity and for neighbourhood preservation (the PL.5 margin). | §16.3 |
| P13 | *(Test removed on 2027-01-02, after the audit of PL: nothing reads the variable.)* **`ACTIONET_LAYOUT_ATTRACTION_SCALE` has no effect** (rewritten in revision 4; it tested the switch before). With the variable set to `1`, `0` or `abc`, batch and in-place layouts are bitwise equal to those without it, nothing raises, and no record key names the attraction. | §7.2, §15.2 |
| P14 | **Seeds** (R1; extended in revision 3, code review findings 6-7). With `engine="actionet"`:<br>- `layout_network(..., seed=s)` accepts `np.int64(5)`, `np.int64(-1)`, `np.uint64(7)`, `np.int32(3)` and `True`. Each gives output bitwise equal to the Python int `operator.index(s) % 2**64`, at one thread.<br>- `seed=1.9`, `np.float64(1.2)` and `"1"` raise `TypeError`.<br>- `seed=2**64 + 5` and `seed=-2**63 - 1` raise `ValueError` naming `seed`, before any layout is computed.<br>- `-2**63`, `2**63` and `2**64 - 1` are accepted, and their record round-trips through `write_h5ad`. This was checked for revision 3 with anndata: the whole range $[-2^{63}, 2^{64})$ round-trips, and $2^{64} + 5$ and $-2^{63} - 1$ fail with `TypeError`. | §15.2, §15.3 |
| P15 | **`opt_method`** (new in revision 4). With `engine="actionet"`:<br>(0) `check_arguments` accepts the call without `opt_method` and `batch`, and applies the checks of (1) and (2) below when they are given. With `initial_coords=None`, these errors come before the SVD initialization (strict `xfail` until `layout.py` passes both arguments to `check_arguments`).<br>(1) `opt_method="sgd"`, also `" SGD "`, with `batch=True` raises `ValueError` before the layout runs. The message names the default `opt_method="adam"` and `batch=False`. Nothing is written into the `AnnData`, with `inplace` true or false, and with an `obsm` init or the SVD init.<br>(2) Other values (`"adamw"`, `""`) raise `ValueError`, and `None` raises `TypeError`, with either `batch`, before the layout runs.<br>(3) With `batch=False`, `"adam"`, `"sgd"` and `" Adam "` give bitwise the same layout, without a warning. `resolved_opt_method` is `"sgd"`, and the raw `opt_method` is recorded as given.<br>(4) In batch mode `resolved_opt_method` is `"adam"`. | §9.2, §15.2, §15.4 |
| P16 | **`approx_pow`** (new in revision 4). For every method, in batch mode and in place, `approx_pow=True` and `approx_pow=False` give bitwise the same layout, without a warning, and no `resolved_*` key concerns the power. `compute_layout`'s `resolved` has exactly the keys of §15.2 step 5.5, with `approx_pow` true or false. | §5.5, §15.2 |

### 16.3 Obligations for the PL.5 gate (in addition to the parent plan's PL.5)

PL.5 met all of them (`tests/benchmark_results/core_cleanup/PL_gate/`), and revision 4 applies their outcome. None applies any longer.
- **Attraction factor** (S5, Q1). Run the new engine with $\eta = 2$ (default) and $\eta = 1$ (`ACTIONET_LAYOUT_ATTRACTION_SCALE=1`) on every dataset, dimension and seed, and report both against uwot. Keep the better value as the default, with the reason of §7.2. Then remove the switch, and with it the `resolved_batch_attraction_scale` key (R4).
  - **Result:** both pass every row, and $\eta = 2$ keeps more slack. 2 stays, and the switch and the key are removed (§7.2).
- **Batch SGD** (S8). Include `opt_method="sgd", batch=True` with the default step size, next to batch Adam and in-place SGD.
  - **Result:** it fails every row at the default step, and matches Adam at no step size tried. It is removed (§9.2).
- **Step-size observation** (S8). For batch Adam, batch SGD and in-place SGD, record per epoch the maximum and the 99th percentile of $|y_{\text{after}} - y_{\text{before}}|$ per coordinate, relative to the layout's per-axis standard deviation. Report them for the first, middle and last epochs. If batch SGD's steps exceed the layout's scale, document a recommended $\alpha$ for batch SGD in `_layout_actionet.py` and the docstring.
  - **Result** (`PL_gate/summary.md`, "Step sizes per epoch"): batch Adam's steps are at most 1.0 layout standard deviations (in epoch 0), in-place SGD's at most 17-22 (in epoch 1), and batch SGD's up to $2.4 \cdot 10^{4}$. The recommended $\alpha$ is moot, since batch SGD is removed.
- **`approx_pow`.** Time `approx_pow` true against false. If there is no speed difference, the flag becomes a no-op (§5.5).
  - **Result:** no consistent difference. The flag is a no-op, and the approximate path is removed (§5.5).
- **`largevis`.** Report it separately. If it lags uwot, record whether degree$^{0.75}$ negatives are worth revisiting (§5.4, Q2).
  - **Result:** it matches uwot (25k neighbourhood preservation 0.1486 against 0.1476 in 2D, 0.1739 against 0.1716 in 3D) and is 2.8 times faster, so the uniform negatives stay (`PL_gate/README.md`).

---

## 17. Parameter table (`layout_network`)

"Ignored, warns" means: accepted, no effect, one `UserWarning` when not at its default (§15.2). Entries marked "actionet:" apply to the new engine only (N11). The uwot column describes use, not uwot's own limits.

| Parameter | Default | Valid values | `engine="uwot"` | `engine="actionet"` |
|---|---|---|---|---|
| `engine` (PL.2) | `None` | `None`, `"uwot"`, `"actionet"` | selects | selects |
| `network_key` | `"actionet"` | key of `obsp` | used | used |
| `initial_coords` | `None` | `None`, `obsm` key, array $(n, \ge d)$ | used (copied to float64) | used (first $d$ columns, no copy) |
| `layer` | `None` | layer name | used (SVD init) | used (SVD init) |
| `method` | `"umap"` | `umap`, `tumap`, `largevis`, `leopold`, `leopold2`; actionet: not `leopold*` | used | `leopold*` raise `ValueError` |
| `n_components` | `2` | $\ge 1$ (2 or 3 in practice) | used | used |
| `spread` | `1.0` | $> 0$; actionet: $[10^{-3}, 10^{3}]$ | used | used |
| `min_dist` | `1.0` | $\ge 0$; actionet: $\le 2\,$`spread` when fitting | used | used |
| `n_epochs` | `0` | 0 (auto: 500 if $n \le 10^4$, else 200); actionet: $1 \dots 65{,}536$ | used | used |
| `learning_rate` | `1.0` | $> 0$; actionet: $\le 10^{6}$ | used | used |
| `repulsion_strength` | `1.0` | $\ge 0$; actionet: 0 or $[10^{-30}, 10^{6}]$ | used | used ($\gamma$) |
| `negative_sample_rate` | `3.0` | $> 0$; actionet: $[10^{-6}, 100]$ | used | used |
| `approx_pow` | `True` | bool | used | accepted, no effect, no warning (§5.5) |
| `pcg_rand` | `True` | bool | used | ignored, warns |
| `rng_type` | `None` | `None`, `"pcg"`, `"tausworthe"`, `"deterministic"` | used | validated, then ignored, warns when not `None` |
| `batch` | `True` | bool | used | used: Adam in batch mode, SGD in place |
| `grain_size` | `1` | int | used | ignored, warns |
| `a`, `b` | `0.0`, `0.0` | actionet: both 0 (fit), or given with $a \in [10^{-30}, 10^{30}]$, $b \in [10^{-3}, 16]$ | used | used (strict rule, §3.2) |
| `opt_method` | `"adam"` | `"adam"`, `"sgd"`; actionet: `"sgd"` only with `batch=False` | used | batch mode: Adam, and `"sgd"` raises `ValueError` (§9.2); in place: either value runs SGD (§8.1) |
| `alpha` | `-1.0` | $< 0$ (use `learning_rate`) or $> 0$; actionet: $\le 10^{6}$ | used | used (§9.1) |
| `beta1` | `0.5` | $[0, 1)$ | used | used |
| `beta2` | `0.9` | $[0, 1)$ | used | used |
| `eps` | `1e-7` | $> 0$; actionet: $[\text{FLT\_MIN}, 1]$ | used | used |
| `ai`, `aj` | `None` | arrays of length $n$ | used (leopold) | ignored, warns |
| `seed` | `0` | int; actionet: a Python or numpy integer (or `bool`) in $[-2^{63}, 2^{64})$, reduced as `operator.index(seed) % 2**64`. Floats and strings raise `TypeError`; out-of-range integers raise `ValueError` | used | used (§10) |
| `n_threads` | `0` | $\ge 0$ | used | used (§13) |
| `verbose` | `True` | bool | used | used (§3.7) |
| `key_added` | `None` | str or `None`: `f"{method}_{n_components}d_{network_key}"` (`dev-core-cleanup` `128de7b`) | used | used |
| `inplace` | `True` | bool | used | used |
| (no parameter) | | `ACTIONET_LAYOUT_ATTRACTION_SCALE` environment variable | — | removed in revision 4: no effect, $\eta$ is always 2 (§7.2) |

---

## 18. Reviewer sign-off

- **Reviewer:** provenance reviewer, fresh agent (the PL role allowed to read uwot).
- **Date:** 2026-12-31.
- **Verdict:** approved with changes. Findings 1 to 4 must be applied before PL.3 starts. Finding 5 is recommended, and finding 6 is bookkeeping. Findings 7 to 15 need no change.
- **What was compared.** This draft (commit `63ee035`) against every licensing-scope file and its glue: under `src/libactionet/`, `include/extern/uwot/` (all 10 headers), `include/extern/pcg/`, `src/visualization/{_UmapFactory.hpp, _uwot_rng.hpp, _uwot_parallel.hpp, uwot_actionet.cpp, find_ab.cpp, layout_network.cpp}`, `include/visualization/{uwot_actionet.hpp, UwotArgs.hpp, OptimizerArgs.hpp, find_ab.hpp, layout_network.hpp}` and `_EXCLUDE/extra/visualization_ext.{cc,h}`; and `src/actionet/bindings/wp_layout_uwot.cpp`. The public uwot and umappp repositories were not needed and not consulted. To check the attributions, the reviewer re-read umap-learn `release-0.5.7` (`layouts.py`, `umap_.py`) and LargeVis `Linux/LargeVis.cpp`. Every [UL-lay], [UL-umap] and [LV-code] quotation and constant in this spec matches its source. As §1.3 item 9 asks, §9.3 was checked against [ADAM] Algorithm 1 as published, and it transcribes it faithfully.
- **How to read these notes.** They give uwot locations only. Where this spec agrees with uwot, they say so. Where it differs, they say that it differs, not how. The implementer must not look the locations up.
- **Notes:**

  *Changes*

  1. **§1.1, §1.4: the firewall list predates PL.2.** PL.2 (`b842715`) moved the uwot binding into `src/actionet/bindings/wp_layout_uwot.cpp`. §1.1 names only `wp_visualization.cpp`, which no longer holds uwot code (its line 2), and §1.4 inherits the gap. Disclosed command 3 scanned `wp_layout_uwot.cpp` (its glob includes it). That file has no `make_policy` line, so nothing of it was displayed, and §1.3 does not list it as read. **Change:** add `src/actionet/bindings/wp_layout_uwot.cpp` and its history to the §1.1 list. Keep `wp_visualization.cpp` for its history before `b842715`. Have the spec author confirm in §1.1 that `wp_layout_uwot.cpp` was never opened.
     - **Resolution:** §1.1 adds `wp_layout_uwot.cpp` and its history, keeps `wp_visualization.cpp` with its history before `b842715`, and confirms that `wp_layout_uwot.cpp` was never opened. §1.4's off-limits list matches.
  2. **§1.1, disclosure: the filters did not work as described, but the outcome is acceptable.** In commands 1 and 2, `|` sits in a basic regular expression, where it is a literal character. This environment's `grep` runs ugrep with `-G`, and POSIX `grep` behaves the same. The reviewer re-ran all three on this tree:
     - Command 1: the `grep -v` stage removed nothing. The search itself returns 7 lines, from `include/decomposition/halko_driver.hpp`, `include/decomposition/lanczos_driver.hpp` and `include/libactionet_config.hpp`. No scope file has a matching `.hpp` line.
     - Command 2: the search stage matches nothing, so nothing was displayed. Had both stages been extended regular expressions, the filter would have removed the only scope hits (`src/visualization/_uwot_rng.hpp:88`, `src/visualization/uwot_actionet.cpp:231` and `:233`). Only with an extended search and a basic filter would those three lines have been shown, and they carry no algorithm, constant or wording.
     - Command 3: reproduces as disclosed.

     No line that could have reached the author carries anything this spec could use, so the disclosure is acceptable. **Change:** restate the disclosure as what the commands did: filters 1 and 2 were no-ops, command 2 displayed nothing, and command 1's output held no scope line. Add to §1.4: searches leave off-limits paths out at the search stage (`--exclude-dir`, `--exclude`, or naming only allowed paths), never by filtering the output afterwards.
     - **Resolution:** §1.1 restates the disclosure with the commands as actually run. The draft had transcribed `\|` as `|`; `\|` is alternation in this grep's basic syntax, so as run both filters worked. Command 1's filter had nothing to remove. Command 2's search matched the three scope lines named here, and its filter removed them before display. No scope line was displayed, which is the outcome accepted here. §1.4 adds the search-stage rule.
  3. **§4.4, §5.1, §6.4, §6.6, §7.2, §8.1: umap-learn names that are also uwot identifiers.** Several names quoted from [UL] are also identifiers in uwot and its glue: `epochs_per_sample`, `epoch_of_next_sample`, `epochs_per_negative_sample`, `epoch_of_next_negative_sample`, `n_neg_samples`, `grad_coeff`, `grad_d`, `initial_alpha` and `move_other`. They appear in `include/extern/uwot/sampler.h:39-71`, `update.h:62-99`, `gradient.h:61-65`, `optimize.h:50-98`, `src/visualization/_UmapFactory.hpp:56-97, 156-169` and `uwot_actionet.cpp:16-22, 143-166, 225`. The spec's own symbols (`eps`, `next_s`, `next_n`, `grad`, $\kappa$) are clean. But an implementer who copies names from the quotations would raise the 5-gram overlap with those files. **Change:** add to §1.4: "C++ identifiers use this spec's symbols (§2.3, §4.4) or names of the implementer's own. Names inside quotations from [UL] are there to trace a citation and are not used as identifiers. The public parameter names of §3.2 are exempt." Optionally, rename the record field `eps` (§4.4), which also clashes with the Adam parameter `eps` (§3.2), to a neutral name such as `period`.
     - **Resolution:**
       - §1.4 adds the identifier rule in these words.
       - The record field is now `period` ($T_q$), and `epn` is now `neg_period`.
       - The sample count is `n_draws`, and the draw index is $\sigma$.
       - §6.4's [UL] quotations are moved out of the pseudocode, into a citation list marked "not identifiers". §4.4, §5.1, §6.3, §6.6, §7.2 and §8.1 paraphrase [UL] instead of quoting its names.
  4. **§15.3: the binding's keyword list.** The public Python surface forces the argument order: `G, initial_coords, method, n_components, spread, min_dist`, then `learning_rate, repulsion_strength, negative_sample_rate, approx_pow`, then `opt_method, alpha, beta1, beta2, eps`. These runs appear in the same order in `src/actionet/bindings/wp_layout_uwot.cpp:41-53, 88-100`. §15.3's model `wp_network.cpp` gives `py::arg` default values (`wp_network.cpp:109-119`). An implementer following it would write the Python defaults and reproduce runs of about 50, 36 and 46 tokens of `wp_layout_uwot.cpp:89-99`. That file is glue that is removed with uwot in Stage 3, and the 50-token run would likely trip the scan as a false positive. **Change:** §15.3 states that the binding's keyword arguments have no default values. The wrapper (`_layout_actionet.py`) always passes every argument, so the defaults live in one place, `UmapLayoutParams` (§3.2).
     - **Resolution:** §15.3 now states that no keyword argument of `_core.layout_umap` has a default value, and that `compute_layout` always passes every argument.
  5. **§5.2: $s^{b-1}$ computed as $P/s$ (recommended).** This **Choice** departs from the cited [UL-lay], which computes $s^{b-1}$ and $s^b$ separately. It is the same identity as `include/extern/uwot/gradient.h:122-127` and `:184-188, 214-218`. It is elementary, and the spec's evaluation order and $s = 0$ rule are its own, so it does not block sign-off. It is still the only formula-level departure from a cited source that lands on a uwot choice. **Change:** for the attraction, take the one power on [UL-lay]'s own exponent: $Q = s^{b-1}$ (`std::pow(s, b_f - 1)`, or `exp2f((b_f - 1) * log2f(s))` with `approx_pow`), $P = Q \cdot s$, and $\kappa_{\text{att}} = -C_{\text{att}}\,Q / (1 + a_f P)$. The repulsion keeps $P = s^b$. Update the evaluation-order bullet of §5.2 and §5.5 to match; §5.1's NaN note still holds.
     - **Resolution:** applied as written.
       - §5.2 takes $Q = s^{b-1}$, sets $P = Q s$ and $\kappa_{\text{att}} = -C_{\text{att}} Q/(1 + a_f P)$, with a new evaluation order.
       - §5.5 defines $Q$ for both settings of `approx_pow`, with its measured accuracy (at most $4.7 \cdot 10^{-6}$ for $P$, $b \le 4$).
       - §5.1's NaN note is kept and made precise for the new formula.
  6. **§11.4: Levenberg-Marquardt constants without a source.** $\lambda_0 = 10^{-3}$, the factor 10, the floor $10^{-12}$, the cap $10^{16}$, the 200 iterations and the tolerances $10^{-12}$ and $10^{-15}$ are neither cited nor marked **Choice:**, against §1.1's rule. They do not match `src/visualization/find_ab.cpp:57-138`, so this is bookkeeping only. **Change:** mark them **Choice:**; where [LM] itself gives a value, cite it.
     - **Resolution:** §11.4 now lists its constants.
       - Cited to [LM]: the damped normal equations, the acceptance rule, and the factor 10, as Marquardt's suggested value (not re-read in this session).
       - Each other value (start point, $\lambda_0$, floor, cap, iteration limit, tolerances) is marked **Choice:** with its reason.

  *Noted, no change*

  7. **§5.1 to §5.4: gradient constants.** $\varepsilon_U = 0.001$, $\varepsilon_L = 0.1$, the clip bound 4, the products $2ab$ and $2\gamma b$, and the tumap and largevis coefficients agree with `include/extern/uwot/gradient.h:118-171, 234-242`. Both follow [UL-lay] and [LV-code]. The spec's rules for $s = 0$ and for NaN in the clip, its LargeVis clip bound and its `approx_pow` formula come from [UL-lay] and the Design, and they do not agree with `gradient.h:36-56, 89-115, 243-247`.
  8. **§4 and §6: edge preparation and schedule.** Pruning by $w_{\max}/N$ with the resolved $N$ agrees with `src/visualization/uwot_actionet.cpp:134-136`; the Design fixes it. $\varepsilon = w_{\max}/w$ agrees with `:151` and `:160`, and the 500/200 epoch default with `:211-213`; both come from [UL-umap]. The schedule step and the epoch numbering follow [UL-lay] and the spec's own choice (§6.2). They do not agree in form or order with `include/extern/uwot/sampler.h:35-72`, `update.h:52-79` or `epoch.h:36-55`.
  9. **§7 and §9: batch mode and optimizers.** The following agree with `include/extern/uwot/epoch.h:109-156`, `update.h:185-223`, `optimize.h:50-127` and `src/visualization/_UmapFactory.hpp:133-175`:
     - two passes per epoch: a gradient per head row at the start-of-epoch coordinates, then one optimizer pass over all $nd$ coordinates;
     - head-only gradients and frozen negatives;
     - one Adam step per epoch, with bias correction;
     - a linearly decayed step size for Adam too;
     - SGD only in in-place mode.

     Each is fixed by the Design ("Update modes", "Semantics") or by [UL-lay] and [ADAM]. The batch scaling is the spec's own derivation (B1, B2), and the alternative in Q1 rests on §7.2's argument from [UL]'s `move_other`. No non-forced detail of §7.2 matches uwot. If PL.5 changes `kBatchAttractionScale`, the reason it records must remain §7.2's argument. §9.3 is [ADAM] Algorithm 1 as published and does not match the variant at `optimize.h:84-126`.
  10. **§3.2 and §9: inherited public defaults.** $\beta_1 = 0.5$, $\beta_2 = 0.9$, $\epsilon = 10^{-7}$, the `alpha = -1` sentinel, the rule that $a = b = 0$ means fit, and tumap's $(1, 1)$ also appear in the glue: `include/visualization/OptimizerArgs.hpp:12-15`, `src/visualization/layout_network.cpp:16, 24-26`, `include/visualization/UwotArgs.hpp:163-166` and `src/actionet/bindings/wp_layout_uwot.cpp:51-52, 58, 65-67`. They come from the uwot path. But they are public parameters of `layout.py` that the Design keeps, and the numbers of a public interface are not expression. Where the spec departs (the strict $a, b$ rule, any negative `alpha`, `alpha == 0` invalid), it departs from the glue as well.
  11. **§10: random numbers.** Nothing matches `include/extern/uwot/tauprng.h:34-76`, `src/visualization/_uwot_rng.hpp:58-182` or `include/extern/pcg/`. The one shared idea is that a draw is tied to an edge and an epoch (`tauprng.h:71-76`). That is what the Design's "Random numbers" asks for, and the spec builds it from [SM64] and [LEM] only. The constants and test vectors are SplitMix64's.
  12. **§11: curve fit.**
      - The grid $x_i = 3\,\text{spread}\,i/300$ agrees with `src/visualization/find_ab.cpp:17-23`, but the Design fixes it ("300 points in `(0, 3*spread]`").
      - §11.1's reason for leaving out $x = 0$ states the same two facts as the comment at `find_ab.cpp:24`, in the spec's own words. Both facts follow from $\Phi(0) = \Psi(0) = 1$ and $\partial\Phi/\partial b \propto \log x$.
      - [LM] and calculus force the shared Levenberg-Marquardt elements: the $(1 + \lambda)$ diagonal scaling, Cramer's rule for the $2 \times 2$ system, the Jacobian, and stopping when no step decreases the SSE.
      - The start point, damping schedule, limits, target boundary, convergence test and scale-free form do not match `find_ab.cpp:26-138`.
      - The "UL grid" values of §11.5 agree with the table at `_EXCLUDE/extra/visualization_ext.cc:3-56` only because both are outputs of umap-learn's recipe.
  13. **§5.4 and §6.5: LargeVis.** Running LargeVis on the shared schedule with uniform negatives agrees with uwot (`include/extern/uwot/gradient.h:234-251`, used through `update.h:52-79`). The shared schedule follows from the Design: one engine, one parameter surface, one bounded draw. The uniform negatives are a **Choice** argued on the spec's own terms and left open as Q2. Answering Q2 in favour of [LV-code] would remove the agreement.
  14. **Structure.** The spec prescribes no factory, worker, sampler, updater or per-method gradient class, and no template dispatch; compare `src/visualization/_UmapFactory.hpp:32-193`, `include/extern/uwot/epoch.h:36-156`, `update.h:137-223` and `gradient.h:118-251`. Its seams are plain functions that take their constants as arguments (§5.6), one schedule function (§6.4), and the P3 seams. The file split comes from the parent plan's "File ownership", and the leading underscore is an ACTIONet convention (`_h5_utils.hpp`, `_hnsw_imp.hpp`). The enumerators `Adam` and `Sgd` share a spelling with `optimize.h:50, 70`, which is generic. Row-major coordinates (§7.1) are [UL]'s `(n, d)` layout too.
  15. **Wording.** No sentence or comment of uwot, umappp or the glue is reproduced, and §3.7 names no verbose message of the uwot path. The only idea-level echo is the one in finding 12.
- **Assessment.** With findings 1 to 4 applied, code written only from this spec should pass a token-shingle scan (5-grams, 50-token runs) against the scope files and their glue. Some overlap will remain: one-line formulas the math forces (such as the `0.001 + s` and `0.1 + s` denominators), the public parameter names, and C++ and license boilerplate. None of it should approach a 50-token run.

### Revision 1 check (commit `55d6780`)

- **Reviewer:** provenance reviewer, the same fresh agent as above.
- **Date:** 2026-12-31.
- **Verdict:** approved. This replaces the verdict above. From the provenance side, PL.3 may start.
- **What was checked.**
  - The whole diff of this file from `63ee035` to `55d6780`, against the same scope files and glue, under the same rules as the first pass.
  - The technical review (`PL_umap_layout_spec_techreview.md`), which §1.3 now lists as read by the spec author. Its §0 declares that no uwot, umappp or scope file was read, and it names scope files only in its provenance statements. So the revision carries no uwot content through that route either.
  - The disclosure commands of §1.1, re-run as restated.
- **Findings 1 to 6: resolved.**
  1. §1.1 and §1.4 list `wp_layout_uwot.cpp` and its history, and the history of `wp_visualization.cpp` before `b842715`. The author confirms the file was never opened.
  2. Resolved as restated. Both commands were re-run with `\|`.
     - Command 2 reproduces exactly: the three scope lines match at the search stage and are removed before display, and the displayed files are the nine listed.
     - Command 1: no candidate line lies in a scope file. Which five lines `head -5` shows depends on traversal order; this reviewer's run showed lines of two of the three files named. This is immaterial.
     - §1.4's search-stage rule is in place.
  3. §1.4's identifier rule is in place, and the record fields are `period`, `neg_period` and `n_draws`. The shared [UL] names now appear only in citations: §1.2, the Source column of §4.4, and §6.4's list marked "not identifiers".
  4. §15.3's binding has no keyword defaults, and `batch_attraction_scale` sits between `eps` and `seed`.
  5. §5.2 takes the one power on $b - 1$. The repulsive term also derives $P$ from $Q$, a neutral variant of the suggested change.
  6. §11.4's constants are cited to [LM] or marked **Choice:** with reasons.
- **New content, noted, no change:**
  16. **§2.5 Q1, §7.1, §7.2: the batch attraction factor.** The new default, $\eta = 2$ applied after each term's clip, agrees with `include/extern/uwot/update.h:117-125, 199-202`. The agreement is forced. §7.2 derives both the factor and its placement from [UL]: each in-place move is clipped, and on a symmetric graph the head of a due undirected edge receives two equal clipped moves. The maintainer chose it (Q1) on a clean-room technical review, and the spec's own in-place mode (§8.1) has the same balance. The field `batch_attraction_scale`, the switch `ACTIONET_LAYOUT_ATTRACTION_SCALE` and the `batch_gradient` seam have no counterpart in the scope files. Finding 9's conclusion stands: no non-forced detail of §7 matches uwot.
  17. **§5.4, Q2 kept.** The agreement of finding 13 remains, now as a maintainer decision. The revised rationale (one sampling path, the Design's single bounded draw, [UL]'s behavior) is the spec's own.
  18. **Other new engine content.** Nothing in the scope files corresponds to:
      - the relaxed atomic accesses (§8.2);
      - the float-safe ranges and epoch cap (§3.2, §6.1);
      - the divergence guard and the non-throwing output write (§3.5);
      - the fit's iteration and exit-reason seam (§11.4);
      - the PL.5 obligations (§16.3).

      The new identifiers (`period`, `neg_period`, `n_draws`, `batch_gradient`, `batch_attraction_scale`, `kBatchAttractionScale`, the exit names) occur in no scope file. The two exceptions are `converged` and `max_iter`, as ordinary words in unrelated code (`include/extern/uwot/perplexity.h:49-91`, `_EXCLUDE/extra/visualization_ext.cc:184-208`).
  19. **§15 Python surface.** The `rng_type` messages of §15.2 are quoted from `src/actionet/visualization/layout.py:171-179`, ACTIONet's own file outside the scope; "the uwot path" there means that file's uwot branch. `init_layout_umap` follows ACTIONet's `init_<module>` convention (`src/actionet/bindings/_core.cpp:14-25`).
- **Assessment:** unchanged. Code written only from revision 1 should pass the token-shingle scan of PL.5 against the scope files and their glue.

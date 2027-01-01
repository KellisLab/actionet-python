# PL.5 independence scan: the new layout engine against the uwot-derived code

**Verdict: independent with notes.** Nothing has to change. The notes record agreements that the spec
or the math forces, and one build observation outside the similarity question.

- Reviewer: independence reviewer (fresh agent), 2026-12-31. This is the one PL role that reads both
  code bases (parent plan, "Roles").
- Tree: `feature/umap-layout` at `13d5a7c`, libactionet at `30586c1`.
- Reading rule: this file describes the structure of the scope files, with `file:line` citations. It
  quotes no scope code and names no identifier that occurs only in the scope. Even so, **it is not for
  the clean-room implementer or the code reviewer.**

## Summary

| Measure | New code against the scope | Calibration |
|---|---|---|
| Shared runs of 50 or more normalized tokens | **0** | unrelated ACTIONet code: 0. Positive control (a known copy between two scope files): 5, the longest 99 |
| Longest shared normalized run | 48 (a list of `#include <...>` lines). Longest other run: 42 (pybind registration) | unrelated ACTIONet code: 48 |
| Longest shared raw run (identifiers kept) | 21 (pybind `py::arg` list of public parameter names) | positive control: 98 |
| Pooled 5-gram Jaccard, normalized / raw (all 11 new files) | **0.1776 / 0.0129** | - |
| Same, engine + header + binding (the test excluded; 11,414 tokens) | 0.1532 / 0.0121 | unrelated pool (14,948 tokens): 0.1609 / 0.0102 |
| Same, the 7 engine algorithm files alone | 0.1472 / 0.0081 | as above |
| Pooled 8-gram Jaccard, normalized / raw (engine + header + binding) | 0.0525 / 0.0020 | unrelated pool: 0.0697 / 0.0020 |
| Identifiers shared with the scope | 181, none specific to uwot | - |
| The nine names of spec §1.4 (provenance finding 3) and 87 further names taken from the scope files | **0 occurrences** | - |
| Comment lines or messages matching the scope | none of substance | - |

By every token measure, the new code is as close to the scope as unrelated ACTIONet code is, and closer
to ACTIONet's own code (house style: 0.2254 / 0.0156) than to the scope.

## Method

**Files.**
- New: the 11 files of the brief: `umap_layout.hpp`, `umap_layout.cpp`, `_umap_engine.hpp`,
  `_umap_gradients.hpp`, `_umap_optimizers.hpp`, `_umap_rng.hpp`, `umap_curve_fit.{hpp,cpp}`,
  `tests/test_umap_layout.cpp`, `wp_layout_umap.cpp` and `_layout_actionet.py`.
- Scope: 27 files.
  - `include/extern/uwot/*` (10).
  - `include/extern/pcg/*.hpp` (3; `LICENSE.txt` is not code).
  - `src/visualization/{_UmapFactory.hpp, _uwot_rng.hpp, _uwot_parallel.hpp, uwot_actionet.cpp,
    find_ab.cpp, layout_network.cpp}`.
  - `include/visualization/{uwot_actionet.hpp, UwotArgs.hpp, OptimizerArgs.hpp, find_ab.hpp,
    layout_network.hpp}`.
  - `_EXCLUDE/extra/visualization_ext.{cc,h}`, and the parent's `wp_layout_uwot.cpp`.
- That gives 297 file pairs.

**Tokens.**
- C++ is lexed by hand. Comments are stripped. A preprocessor directive is one token (`#include`).
  Adjacent string literals are merged. Python is lexed with `tokenize`, comments stripped, f-strings as
  one literal.
- Two variants:
  - *Normalized*: identifiers become `ID`, numbers `NUM`, string and character literals `STR`.
    Keywords (including the builtin types), operators and punctuation are kept.
  - *Raw*: everything is kept verbatim.

**Measures.**
- For each pair and for pooled sets: the set of 5-grams (also 8-grams), the Jaccard index
  $|A \cap B| / |A \cup B|$, the containment $|A \cap B| / |A|$, and the share of new-code tokens covered by
  a shared 5-gram.
- Runs: every left-maximal common token run of at least 50 normalized tokens, found by indexing the
  50-grams of the scope file and extending each match to the right. The same search ran at 20, 30 and 40
  normalized tokens and at 10, 15 and 20 raw tokens, so that the near misses could be judged too.

**Identifiers.**
- Every identifier token of the new files was intersected with those of the scope files.
- Each shared name was classified in this order:
  - standard library or third-party API (a curated list: C++ std, Armadillo, pybind11, OpenMP);
  - ACTIONet-wide (it occurs in ACTIONet code outside both sets: `include/`, `src/`, `tests/` of
    libactionet, `src/actionet/`, `tests/`);
  - common English (`/usr/share/dict/words`, or a single letter);
  - left for review. Every name in that last group was then judged by hand.

**Wording.**
- Every comment line, string literal and docstring line was normalized to lower-case words.
- They were compared with the scope by exact match, by shared word 5-, 6- and 8-grams, and by
  identical string literals.

**Forbidden names.** The new files were grepped as text, so comments and strings count, for 96 names:
- the nine names of spec §1.4 and provenance finding 3;
- 87 class, member, helper and constant names taken from the scope files.

The list is in the scratch directory, not here, so that this file names no scope-only identifier. The
other files the implementer changed in PL.4 (`tests/test_layout_network.py`, `pipeline.py`,
`wp_build_info.cpp`, `_core.cpp`) were grepped too.

**Scripts** (kept outside the repository; `/private/tmp/claude-501/s/893874695028/scratchpad/independence/`):
- `lexer.py`, `scan.py`, `idents.py`, `wording.py`, `pooled_variants.py` and `forbidden_names.txt`;
- their outputs `scan_results.json`, `idents.json`, `wording.json` and `pooled_variants.json`.

Run `python scan.py`, then the other three scripts, with the worktree's `.venv`.

**Not done.** The optional second comparison against upstream uwot's current headers (GitHub
`jlmelville/uwot`, `inst/include/uwot/`) was not run. No local copy exists (no R installation has uwot),
and fetching one is a download that needs the maintainer's approval. The in-tree copy (uwot 0.2.4,
modified; `vendor/vendored.toml:84-93`) is what the clean room left out, so it is the copy that matters
for PL.

**On PI's numbers.** PI reported a pooled 5-gram Jaccard of 0.0343 (`PI_lanczos_spec.md` §10.2) without
recording its normalization. So the figures here are calibrated against their own baselines (below), not
against PI's.

## Per-pair 5-gram Jaccard: the top 15 pairs (normalized)

Columns: normalized Jaccard, shared normalized 5-grams, containment (share of the new file's normalized
5-grams found in the scope file), raw Jaccard, shared raw 5-grams, longest normalized run, longest raw
run. Paths under `src/libactionet/` unless marked `py:` (`src/actionet/`).

| New file | Scope file | J norm | shared | contain. | J raw | shared raw | run norm | run raw |
|---|---|---|---|---|---|---|---|---|
| `py:bindings/wp_layout_umap.cpp` | `py:bindings/wp_layout_uwot.cpp` | 0.2068 | 122 | 0.395 | 0.0594 | 84 | 42 | 21 |
| `src/visualization/umap_curve_fit.cpp` | `src/visualization/find_ab.cpp` | 0.1933 | 151 | 0.328 | 0.0079 | 11 | 39 | 7 |
| `py:bindings/wp_layout_umap.cpp` | `src/visualization/uwot_actionet.cpp` | 0.1340 | 125 | 0.405 | 0.0028 | 6 | 16 | 7 |
| `src/visualization/umap_layout.cpp` | `src/visualization/uwot_actionet.cpp` | 0.1279 | 329 | 0.153 | 0.0072 | 45 | 24 | 13 |
| `py:bindings/wp_layout_umap.cpp` | `src/visualization/_uwot_parallel.hpp` | 0.1278 | 73 | 0.236 | 0.0009 | 1 | 17 | 5 |
| `include/visualization/umap_layout.hpp` | `include/visualization/layout_network.hpp` | 0.1250 | 28 | 0.174 | 0.0246 | 10 | 22 | 13 |
| `py:bindings/wp_layout_umap.cpp` | `src/visualization/_UmapFactory.hpp` | 0.1227 | 92 | 0.298 | 0.0072 | 12 | 13 | 9 |
| `src/visualization/umap_curve_fit.cpp` | `include/extern/uwot/perplexity.h` | 0.1194 | 90 | 0.196 | 0.0055 | 7 | 19 | 6 |
| `py:bindings/wp_layout_umap.cpp` | `_EXCLUDE/extra/visualization_ext.cc` | 0.1171 | 96 | 0.311 | 0.0062 | 14 | 21 | 8 |
| `py:bindings/wp_layout_umap.cpp` | `src/visualization/_uwot_rng.hpp` | 0.1165 | 65 | 0.210 | 0.0032 | 4 | 14 | 6 |
| `py:bindings/wp_layout_umap.cpp` | `include/visualization/UwotArgs.hpp` | 0.1118 | 77 | 0.249 | 0.0085 | 13 | 12 | 9 |
| `py:bindings/wp_layout_umap.cpp` | `src/visualization/layout_network.cpp` | 0.1117 | 46 | 0.149 | 0.0062 | 6 | 14 | 7 |
| `py:bindings/wp_layout_umap.cpp` | `include/extern/uwot/epoch.h` | 0.1093 | 59 | 0.191 | 0.0000 | 0 | 14 | 0 |
| `include/visualization/umap_layout.hpp` | `include/visualization/uwot_actionet.hpp` | 0.1047 | 18 | 0.112 | 0.0317 | 9 | 19 | 13 |
| `py:bindings/wp_layout_umap.cpp` | `include/extern/uwot/perplexity.h` | 0.0965 | 61 | 0.197 | 0.0008 | 1 | 16 | 5 |

- The binding dominates the list because it is small (801 tokens) and made of pybind idiom. It scores
  about as high against files it has no relation to (`_uwot_parallel.hpp`, `perplexity.h`, `epoch.h`) as
  against the uwot binding.
- Its raw overlap with `wp_layout_uwot.cpp` (84 raw 5-grams) is the pybind registration and the shared
  public parameter names (§15.3 of the spec fixes the same parameter surface).
- The engine itself reaches at most 0.1279 normalized and 0.0072 raw (`umap_layout.cpp` against
  `uwot_actionet.cpp`). An unrelated file reaches 0.1486 and 0.0088 against the same scope file (see
  "Baseline").
- Highest raw Jaccard pairs besides the binding:
  - `umap_layout.hpp` against `uwot_actionet.hpp` (0.0317) and `layout_network.hpp` (0.0246): the
    Armadillo overload's parameter list `(const arma::sp_mat& G, const arma::mat& ...`, an ACTIONet-wide
    signature pattern.
  - `_umap_rng.hpp` against `_uwot_rng.hpp` (0.0163): `std::uint64_t`, `static_cast` and `constexpr`
    declarations.

## Pooled figures

| Set of new files | Tokens | 5-gram norm: shared / J / contain. | 5-gram raw: shared / J / contain. | 8-gram J norm / raw |
|---|---|---|---|---|
| All 11 new files | 32,754 | 2,057 / **0.1776** / 0.323 | 523 / **0.0129** / 0.025 | 0.0608 / 0.0023 |
| Engine + header + binding (no test, no `.py`) | 11,414 | 1,389 / 0.1532 / 0.436 | 332 / 0.0121 / 0.042 | 0.0525 / 0.0020 |
| Engine algorithm files (7) | 10,344 | 1,321 / 0.1472 / 0.436 | 217 / 0.0081 / 0.031 | 0.0470 / 0.0010 |
| `test_umap_layout.cpp` | 20,756 | 1,510 / 0.1512 / 0.357 | 313 / 0.0095 / 0.023 | 0.0479 / 0.0016 |
| `wp_layout_umap.cpp` | 801 | 240 / 0.0327 / 0.777 | 116 / 0.0057 / 0.159 | 0.0135 / 0.0012 |
| `_layout_actionet.py` | 584 | 38 / 0.0050 / 0.113 | 0 / 0 / 0 | 0.0005 / 0 |

- Coverage: 90.6% of the engine's tokens (engine + header + binding) lie in some normalized 5-gram that
  also occurs in the scope; 19.5% in some raw 5-gram. The unrelated pool gives 96.6% and 25.2%.
- Normalized 5-grams are short, generic shapes (`ID ID = ID ;`, `for ( int ID = NUM ;`). A high normalized
  figure alone therefore says little, which is why the baseline matters.
- All 66 raw 8-grams that the non-test new files share with the scope were listed and checked. They are:
  - `#include` lists;
  - `static_cast<std::size_t>(...)` and `std::vector<float>` fragments;
  - the Armadillo signature;
  - two public-parameter defaults in `UmapLayoutParams` (`bool approx_pow = true; bool batch = true;`,
    `umap_layout.hpp:44-45`);
  - pybind registration.

## Shared runs of 50 tokens or more

**There are none**: 0 across all 297 pairs, normalized or raw. So no run needed a judgement at the 50-token
line. Every run of 30 to 49 normalized tokens was reviewed as well:

| Length | New code | Scope | Judgement |
|---|---|---|---|
| 30-48 | `tests/test_umap_layout.cpp:20-38`, `src/visualization/umap_layout.cpp:17-25` (system `#include` lists) | `include/extern/pcg/pcg_extras.hpp:38-49`, `pcg_random.hpp:78-88` | Boilerplate: runs of `#include <...>` lines, identical in normalized form whatever the headers |
| 42 | `py:bindings/wp_layout_umap.cpp:79-85` | `py:bindings/wp_layout_uwot.cpp:83-89` | Boilerplate: pybind registration (`void init_layout_umap(py::module_& m) { m.def("layout_umap", &layout_umap, "...", py::arg("G"), py::arg("initial_coords"), py::arg("method"), ...`). The argument names are the public parameters that spec §15.3 fixes |
| 39 | `src/visualization/umap_curve_fit.cpp:65-75` | `src/visualization/find_ab.cpp:82-91` | Math forced by the spec: the five sums of $J^TJ$ and $J^Tr$ for a two-parameter fit (`jaa += da_i * da_i; jab += da_i * db_i; jbb += db_i * db_i; ga += da_i * r; gb += db_i * r;`), spec §11.4's `A00, A01, A11, g0, g1`. The order of the sums differs from the scope file; only the normalized shape `ID += ID * ID ;` repeats |
| 36 | `src/visualization/umap_curve_fit.cpp:58-60` | `src/visualization/find_ab.cpp:71-74` | Math forced by the spec, plus loop boilerplate: the declaration of the five accumulators (`double jaa = 0.0, jab = 0.0, jbb = 0.0, ga = 0.0, gb = 0.0;`), then `for (int i = 0; i < kGridPoints; ++i) {` |

Runs of 20 to 29 normalized tokens: 52 distinct new-code spans outside `#include` lists. All are one of:
- pybind `py::arg` lists;
- parameter lists of the shape `ID :: ID & ID , int ID , double ID , ...`;
- `for (int i = 0; i < n; ++i) { x[i] = ...` loops;
- blocks of `float ID ;` struct fields;
- member-access argument lists (`ID . ID , ID . ID , ...`);
- rows of numeric test vectors (`{ NUM , NUM , ... }` against tables in `pcg_uint128.hpp`).

One of those blocks of float fields deserves a word: `AdamStepConstants` (`_umap_optimizers.hpp:17-25`)
against a run of float members at `include/extern/uwot/optimize.h:70-82`. Spec §9.3 prescribes exactly
these float constants: $\beta_1$, $1-\beta_1$, $\beta_2$, $1-\beta_2$, $c_1$, $c_2$ and $\epsilon$, each
rounded to float once. The scope holds a different set (a folded bias-correction form).

Raw runs of 10 tokens or more: 42 distinct new-code spans. The longest is 21 (the `py::arg` list above), then 13
(the Armadillo signature). The rest are `#include` pairs, `for (std::size_t i = 0; i <`,
`std::numeric_limits<float>::epsilon()`, `std::vector<std::pair<std::...` and the bisection step
`sigma = 0.5 * (lo + hi);` of the test's fuzzy-kNN fixture (`test_umap_layout.cpp:1633`). All are idioms.

## Identifiers

181 identifiers occur in both the new files and the scope files. After review, **none is specific to
uwot, umappp or the glue.**

**Public API and ACTIONet-wide (94).**
- Public parameters of `layout_network` and their symbols (29): `G`, `a`, `ai`, `aj`, `alpha`,
  `approx_pow`, `b`, `batch`, `beta1`, `beta2`, `coords`, `eps`, `gamma`, `grain_size`, `initial_coords`,
  `learning_rate`, `method`, `min_dist`, `n_components`, `n_epochs`, `negative_sample_rate`, `opt_method`,
  `pcg_rand`, `repulsion_strength`, `rng_type`, `seed`, `spread`, `thread_no`, `verbose`.
  - These are exempt by spec §1.4 (the public names of §3.2).
  - `gamma` is the spec's symbol $\gamma$ (§5).
- ACTIONet names (10): `FLUSH`, `actionet`, `memcmp`, `n_threads`, `num_threads`, `parallel`,
  `schedule`, `stderr_printf`, `threads`, `view`. `parallel`, `schedule` and `num_threads` are the words
  of `#pragma omp parallel for num_threads(...) schedule(static)` (`umap_layout.cpp:536`).
- Single letters (22): `D`, `N`, `T`, `V`, `W`, `c`, `d`, `e`, `g`, `i`, `j`, `k`, `m`, `n`, `p`, `r`, `s`,
  `u`, `v`, `w`, `x`, `y`.
- Common words that also occur elsewhere in ACTIONet (33): `delta`, `diff`, `dist`, `dk`, `edge`,
  `engine`, `grid`, `hi`, `high`, `it`, `key`, `kind`, `lo`, `name`, `narrow`, `opt`, `out`, `report`,
  `rho`, `rhs`, `rng`, `set`, `shift`, `sigma`, `ss`, `start`, `state`, `target`, `threshold`, `tol`,
  `value`, `width`, `zero`.
  - `delta` is the spec's $\Delta$ (§5.1).
  - `rho` and `sigma` in the test's fuzzy-kNN fixture are the UMAP paper's $\rho_i$, $\sigma_i$.
  - `sigma` in the engine is the draw index $\sigma$ (§6.5).
  - `dk` (`test_umap_layout.cpp:1797-1799`) is the test's $\Delta$ for negative $k$. It differs in
    meaning from the same two letters in the scope: a coincidence.

**Standard library and third-party API (78).** `algorithm`, `arg`, `arma`, `array`, `array_t`,
`atomic`, `begin`, `c_str`, `cmath`, `col`, `cols`, `count`, `cstddef`, `cstdint`, `cstdio`, `cstring`,
`data`, `def`, `emplace_back`, `empty`, `end`, `epsilon`, `exp`, `fill`, `find`, `first`, `function`,
`get`, `int32_t`, `invalid_argument`, `limits`, `log`, `log2`, `logic_error`, `mat`, `max`, `memcpy`,
`memory`, `memptr`, `min`, `module_`, `move`, `mt19937_64`, `n_cols`, `n_elem`, `n_rows`,
`numeric_limits`, `object`, `omp`, `pair`, `pow`, `py`, `pybind11`, `random`, `resize`, `row`, `rows`,
`runtime_error`, `second`, `size`, `size_t`, `sp_mat`, `sqrt`, `ssize_t`, `std`, `stdexcept`, `string`,
`t`, `uint32_t`, `uint64_t`, `uint8_t`, `uniform_int_distribution`, `unique_ptr`, `utility`, `values`,
`vector`, `what`, `zeros`. Also the include-path token `h` (`wp_utils.h`).

**Common English (4).**
- `Adam`: Kingma and Ba's method; the enumerator `UmapOptimizer::Adam` of spec §3.1.
- `epoch` and `grad`: the spec's terminology (§6.2, §7.1).
- `hex`: a test helper.

**Left for review (4), judged by hand.**

| Name | New code | Judgement |
|---|---|---|
| `Sgd` | `umap_layout.hpp:23` (`enum class UmapOptimizer { Adam = 0, Sgd = 1 }`), also in the binding and tests | Spec-prescribed enumerator (§3.1), the public `opt_method="sgd"` as a C++ name. The scope uses the same spelling for an optimizer class (`optimize.h:50`). Generic; already noted by the spec reviewer (provenance finding 14). Not flagged |
| `n_vertices` | `umap_layout.hpp:66`, `umap_layout.cpp:570-573` | The parameter of `resolveUmapLayout(params, n_vertices)`, prescribed by spec §3.3. Plain English. Not flagged |
| `w_max` | `_umap_engine.hpp:37`, `umap_layout.cpp:131-168` | The spec's symbol $w_{\max}$ (§4.2, from umap-learn). In the scope it occurs only in ACTIONet glue (`uwot_actionet.cpp:135`, `visualization_ext.cc:108`), not in uwot. Not flagged |
| `lhs` | `test_umap_layout.cpp:396-398` | Left-hand side, a generic C++ name. Shared only with `pcg_random.hpp:670`. Not flagged |

**Forbidden names.**
- The nine names of spec §1.4 occur 0 times in the 11 new files: not as identifiers, not in comments,
  not in strings.
- The 87 further names taken from the scope files occur 0 times.
- The four other PL.4 files are clean too.
- The text "uwot" occurs only in `_layout_actionet.py`, where it names the public engine `engine="uwot"`
  and its public parameters.

## Structure

| Aspect | Scope (cited, not quoted) | New engine | Judgement |
|---|---|---|---|
| Composition | A factory struct turns runtime options into template arguments through a chain of six overloads. It then builds a sampler, an update object, a worker, a progress object and a parallel-for object, and hands them to a generic epoch driver (`_UmapFactory.hpp:55-201`, `epoch.h:36-55`) | One function runs spec §6.7's driver directly (`umap_layout.cpp:602-677`). No factory and no worker, update, sampler, progress or parallel objects | Different |
| Per-method terms | One class per method, with attractive, repulsive and clip members, passed as a type parameter (`gradient.h:118-251`) | A plain `TermConstants` record, and free function templates on the enum value `UmapMethod M` with `if constexpr` (`_umap_gradients.hpp:35-123`) | Both compile the inner loop once per method, a generic performance idiom; ACTIONet's own kernels do the same (`sparse_kernels.cpp:102, 244, 618-619`). The mechanism differs |
| Dimension | Runtime dimension everywhere, with a scratch vector of d floats per window | `template <int D>` for d = 2, 3 and dynamic (`umap_layout.cpp:178-226, 240-305`), as spec §7.1 recommends | New only |
| Update modes | Per-mode update structs with per-term and per-epoch hooks (`update.h:137-223`); per-mode workers over edges or nodes (`epoch.h:59-156`) | Free functions: `batch_gradient` and `batch_rows`, then `sgd_pass` or `adam_pass`; `inplace_epoch` and `inplace_rows` (`umap_layout.cpp:178-368`) | The two modes, and batch mode's two passes per epoch, are fixed by the spec (§7.1, §8.1) and the Design. The code shape differs |
| Schedule state | A class holding four per-edge float arrays side by side, with three query and advance methods (`sampler.h:35-72`) | A 16-byte record per edge: tail, period, next sample time, next negative time (`_umap_engine.hpp:22-29`). One free `schedule_step` computes the negative period on the fly (lines 53-64) | The per-edge schedule quantities come from umap-learn (spec §6.4). Layout and interface differ |
| Edge arrays | Three 32-bit arrays, the batch grouping built from a transposed copy of the graph (`uwot_actionet.cpp:133-178`) | The CSR graph read in place (CSC converted once), 64-bit offsets, three parallel passes: checks and $w_{\max}$, counts, records (`umap_layout.cpp:110-174, 314-333`) | Grouping the edges by head row is forced by batch mode's per-row accumulation. The construction differs |
| Optimizers | A virtual optimizer base with SGD and Adam subclasses. Adam keeps its moments and uses a folded bias correction. The step size decays in float at each epoch's end (`optimize.h:34-127`) | Inline `sgd_step` and `adam_step`; Adam in the textbook form of Algorithm 1 with explicit $\hat m_1$, $\hat m_2$; an `AdamSchedule` keeping the running products in double; moments in separate arrays; $\alpha_e$ in double in the driver (`_umap_optimizers.hpp`, `umap_layout.cpp:649`) | Different. Spec §9.3 is Algorithm 1 as published |
| Epoch driver | A generic loop: a begin hook (reseeding the generators), a parallel-for over items, then an end hook that runs the optimizer pass, decays the rate and calls a callback; progress and abort checks (`epoch.h:36-55`, `update.h:169-222`) | A plain `for e` loop: `cancellation_point()`, $t$ and $\alpha_e$, the gradient pass, then the optimizer pass, or the in-place epoch; progress at tenths (`umap_layout.cpp:643-672`) | The gradient-then-step order is forced (spec §6.7, §7.1). No hooks, no callbacks |
| Random numbers | A 64-bit Mersenne Twister seeded from `seed` (`UwotArgs.hpp:125-128`). Every epoch it reseeds a stateful generator per window or per node (PCG32 or Tausworthe; `_uwot_rng.hpp:99-182`, `epoch.h:83-98, 145-149`). There is also a modular deterministic rule (`tauprng.h:71-76`) | Stateless and counter-based: $K = \text{mix64}(\text{seed} + \gamma)$, one SplitMix64 output per counter $e\,2^{44} + q\,2^8 + \sigma$, and Lemire's bounded draw on the high 32 bits (`_umap_rng.hpp`) | Different. The one shared idea (a draw tied to an edge and an epoch) is the Design's, built from SplitMix64 and Lemire only (spec finding 11) |
| Curve fit | umappp's routine: a half-point start heuristic, damping starting at 0 and doubled or halved, capped at 1024, 50 iterations, relative tolerance $10^{-6}$, unscaled variable, float (`find_ab.cpp:15-141`) | Levenberg-Marquardt from $(1, 1)$: $\lambda_0 = 10^{-3}$, times or divided by 10, floor $10^{-12}$, cap $10^{16}$, 200 iterations, step and SSE tolerances, scale-free variable $z = x/\text{spread}$, double, an exit reason (`umap_curve_fit.cpp:40-115`) | Shared: the 300-point grid without 0, which the Design fixes; and the $(1+\lambda)$ diagonal scaling, Cramer's rule and the five sums, which [LM] and calculus force. Everything else differs (spec finding 12 confirmed in code) |
| Terms | The attractive coefficient in the $d^{2b}/d^2$ form with a distance floor; an approximate power by bit manipulation; clip ±4, and ±5 for LargeVis, without NaN handling; a negative equal to the head is skipped (`gradient.h:36-56, 89-251`, `update.h:72-74`) | The $s^{b-1}$ form of umap-learn; $s = 0$ contributes nothing; `approx_pow` as `exp2((b-1) log2 s)`; clip ±4 for every method, NaN to 0; no skip (`_umap_gradients.hpp:69-164`) | Different. The shared constants ($\varepsilon$ = 0.001 and 0.1, $2ab$, $2\gamma b$) come from umap-learn and LargeVis (spec finding 7) |
| Batch attraction weight | The attractive term of a symmetric graph is added twice after its clip (`update.h:117-125, 199-202`) | `batch_attraction_scale`, default `kBatchAttractionScale = 2.0`, multiplies each attractive term after its clip (`umap_layout.hpp:25-29, 51`; `_umap_gradients.hpp:152`) | **Idea-level agreement**, decided by the spec: §7.2 derives $\eta = 2$ from umap-learn's tail move (maintainer decision Q1), and §7.1 puts the factor after the clip. The new code makes it a parameter, and its comment paraphrases §7.2, not the scope. If PL.5 changes the value, the reason must stay §7.2's (spec finding 9) |
| In-place mode | Parallel windows over the edge list, one generator per window, plain writes (`epoch.h:59-107`) | Rows over fixed tasks with relaxed atomic loads and stores, counter-based draws (`umap_layout.cpp:230-295`) | Different |
| Function order | Driver, workers, updates, then gradients, across headers | The spec's section order: reading (§4), batch (§7), in place (§8), validation (§3.4), coordinates (§12), progress (§3.7), then the public functions | Follows the spec, not the scope |

The architecture does not mirror uwot's. Every shared element is one the spec, the Design or the math
fixes, and the spec reviewer had already listed each of them (`PL_umap_layout_spec.md`, provenance
findings 7 to 14).

## Comments, messages and log lines

**Comments.**
- No comment line of the new code matches one of the scope, other than namespace-closing comments.
- The new comments cite spec sections and the published sources. None reproduces a scope comment.
  For example, the gradient header's comment (`_umap_gradients.hpp:4-18`) states the spec's formulas,
  not the scope's explanations.

**Shared prose 5-grams (7 distinct, all incidental).**
- `plans core cleanup pl umap layout md`: the plan's path. The scope side is the header of
  `wp_layout_uwot.cpp`, which the orchestrator wrote in PL.2.
- `a value in 0 n`: `_umap_rng.hpp:44` ("A value in [0, n) from the high 32 bits of u"). This is a generic
  description of a bounded draw; the scope's comments at `tauprng.h:58` and `_uwot_rng.hpp:90` use the
  same four words.
- `rng type must be one of`: `_layout_actionet.py:63-65`. The two `rng_type` messages are verbatim copies
  of ACTIONet's own `layout.py:173, 178`, which is MIT code outside the scope. Spec §15.2 (S3) requires
  them: "with the uwot path's messages". They share a generic phrase with the C++ glue
  (`UwotArgs.hpp:189`, `_UmapFactory.hpp:129`).

**Identical string literals (88), all public or generic.**
- The method names `umap`, `tumap`, `largevis`, `leopold`, `leopold2`.
- The optimizer names `adam`, `sgd`.
- The `rng_type` values `pcg`, `tausworthe`, `deterministic`.
- The public parameter names, as pybind argument names and dict keys.
- ACTIONet header names in `#include` lines.
- The empty string.
- Short format fragments: `", b = "`, `"): a = "`, `"N "`, `"seed "`.

**Log lines.**
- The new engine prints `layoutUmap: <method>, <n> vertices, <m> of <nnz> stored edges kept, ...`
  (`umap_layout.cpp:552-561`), and `layoutUmap: epoch %d of %d` (line 668).
- The scope's verbose lines (`uwot_actionet.cpp:43-86, 255`; `_UmapFactory.hpp:137-149`) share no
  sentence with them, only the fragments `a = ` and `, b = `.

**Error messages.**
- Every C++ message of the new code begins `layoutUmap: ` or `layout_umap: ` and names the argument,
  as spec §3.4 requires. None matches a scope message.
- The closest are the square-graph and init-column checks (`umap_layout.cpp:459, 468` against
  `uwot_actionet.cpp:198-207`). These checks are spec V2 and V3. Their wording differs, except the words
  "at least n_components".

## Baseline

**Unrelated file.** `src/libactionet/src/network/network_measures.cpp` (2,207 tokens) against the 27 scope
files:
- pooled 5-gram Jaccard 0.0734 normalized and 0.0047 raw, with containment 0.563 and 0.057 (higher
  than the engine's, being a smaller file);
- the highest pair: against `uwot_actionet.cpp`, 0.1486 normalized and 0.0088 raw;
- longest runs: 32 normalized and 11 raw;
- 0 runs of 50 or more.

**Unrelated pool.** Nine ACTIONet files, taken in sorted order until their size matched the engine's
(14,948 tokens against 11,414): `action/{aa, action_decomp, action_main, action_post, reduce_kernel,
simplex_regression, spa}.cpp` and `annotation/{marker_stats, specificity}.cpp`.
- Pooled 5-gram Jaccard 0.1609 normalized and 0.0102 raw. 8-gram 0.0697 and 0.0020.
- The highest pair: `reduce_kernel.cpp` against `uwot_actionet.cpp`, 0.2013.
- Longest normalized run 48 (`marker_stats.cpp:204-212` against `uwot_actionet.cpp`). 0 runs of 50 or
  more.

**House style.** The engine (engine + header + binding) against that same unrelated pool: 0.2254
normalized and 0.0156 raw. The new code resembles ACTIONet's own code more than the scope.

**Positive controls.** These show what derived code looks like under the same scan.
- `_EXCLUDE/extra/visualization_ext.cc` against `uwot_actionet.cpp` (they share a copied edge-vector
  loop): 0.2649 normalized and **0.1000 raw** Jaccard, longest runs 99 normalized and 98 raw, and five runs
  of 50 or more (`visualization_ext.cc:112-141` against `uwot_actionet.cpp:140-170`).
- `_uwot_rng.hpp` against `tauprng.h`, the header it wraps, gives only 0.0185 raw and a 17-token run.
  `_uwot_rng.hpp` is an MIT rewrite of uwot's `rng.h` (not in the tree) that keeps its public names, and
  the plan treats it as derived. So a file derived at the interface level can score low on tokens. Token
  similarity alone cannot clear such rewrites, which is why the identifier and structure checks above
  matter.

The new engine sits at the unrelated baseline on every token measure. It is an order of magnitude below
the positive control on raw Jaccard and run length.

## Notes (no change required)

1. **Idea-level agreements forced by the spec.**
   - $\eta = 2$ after the clip: §7.1, §7.2, Q1.
   - The 300-point grid without $x = 0$: the Design, §11.1.
   - The two passes of a batch epoch, head-only gradients with frozen negatives, the umap-learn
     constants, pruning by $w_{\max}/N$, periods $w_{\max}/w$, and the 500/200 epoch default: §4, §5,
     §6, §7.

   Each is recorded in the spec with its clean source. The implementation adds no non-forced agreement.
2. **Test reference values.** The umap-learn value for `spread = 1, min_dist = 0.1` in U1
   (`test_umap_layout.cpp:250`) equals, to ten digits, an entry of each of the two tables of
   precomputed $a$ and $b$ values in `_EXCLUDE/extra/visualization_ext.cc:6, 33`. Both are outputs of umap-learn's recipe; spec §11.5
   reproduced the value with scipy 1.18.1. These are numbers, not expression. The token scan normalizes
   numbers and would not show this.
3. **Build observation (licensing; outside the similarity question).** In the default build
   (`LIBACTIONET_WITH_UWOT=ON`), `wp_layout_umap.cpp` includes `libactionet.hpp`, which includes
   `visualization/layout_network.hpp` under `#ifndef LIBACTIONET_NO_UWOT` (`libactionet.hpp:43-45`). That
   header pulls in `UwotArgs.hpp`, `OptimizerArgs.hpp` and `find_ab.hpp`. The binding uses none of their
   symbols, and the clean room's OFF build never saw them.
   - Optional: include `visualization/umap_layout.hpp` instead, to keep the new binding's translation
     unit free of scope headers in the ON build.
   - Stage 3 removes the question anyway.

## Verdict

**Independent with notes.**
- There is no shared run of 50 tokens or more: the longest is 48 normalized tokens (an `#include` list)
  and 21 raw tokens (public parameter names).
- The pooled 5-gram Jaccard (0.1776 normalized, 0.0129 raw; 0.1532 and 0.0121 without the test) is at the
  level of unrelated ACTIONet code against the same files.
- No identifier specific to the scope occurs in the new code.
- The architecture differs throughout, and every structural agreement is one the spec, the Design or the
  math forces.
- No comment or message of the scope is reproduced.

Nothing has to change for independence. To keep the verdict:
- keep §7.2's argument as the recorded reason if PL.5 changes `kBatchAttractionScale`;
- re-run this scan after any later clean-room fix to the engine, using the scripts above.

# P6 - Network construction and downstream (centrality, diffusion, layout glue, pipeline)

**Repos:** both.
**Depends on:**
- P3: `ParallelGuard` (already piloted inside the existing `build_network.cpp` pragmas) and
  `parallel_for_safe` (piloted on the ACTION k-loop), views, kernels, marshalling, const-correctness;
- P1.4 (centrality), P1.9 (diagonal fill), P1.11 (pipeline persist).

**Unblocks:** P7 (imputation reuses the prepared-graph cache).
**Suggested topic branch:** `core-cleanup/p6-network`, in both repos.

## Goal

Make the graph phase of `run_actionet` robust (no process aborts, no data races, no dangling
references, no 32-bit overflows). Make it memory-lean: convert the graph at most once, free the HNSW
index early, avoid graph copies in the layout glue. Make it fast: blocked diffusion SpMM, parallel
local coreness, sort-free edge assembly, cached JSD entropies. Tidy the pipeline glue. Add a
neighbor-backend seam.

**Out of scope:** vendored uwot internals, except the glue in `uwot_actionet.cpp` and
`layout_network.cpp`. The only changes to vendored hnswlib are a 2-line race fix (P6.1) and the
optional portable level generator (P6.10). The runtime SIMD dispatch (P6.13) lives in libactionet code,
outside the vendored copy.

## Constraints

- `DECISIONS.md` "HNSW parameters auto-resolved in C++": libactionet owns HNSW parameter resolution.
  Keep `BuildNetworkParams` semantics.
- Graph edges are T1 objects (identical discrete decisions). HNSW parallel builds are nondeterministic
  today. P0 goldens for `build_network` use the harness's edge-overlap metric. Everything downstream of
  the graph uses the golden graph as a fixed input.

## File ownership

| Slice | Files |
|---|---|
| A (build) | `src/libactionet/src/network/build_network.cpp`, `src/libactionet/src/network/_hnsw_imp.hpp`, `src/libactionet/src/network/_hnsw_jensen_shannon.hpp`, `src/libactionet/include/extern/hnswlib/hnswalg.h` (2-line patch), new `src/libactionet/include/network/neighbor_backend.hpp`, new `src/libactionet/src/network/_hnsw_simd_space.hpp` (P6.13), `src/actionet/network/build.py`, `src/actionet/bindings/wp_network.cpp` (`build_network` entry only), `src/actionet/bindings/wp_build_info.cpp` (`hnswlib_simd_level` only) |
| B (diffusion) | `src/libactionet/src/network/network_diffusion.cpp`, `src/libactionet/include/network/network_diffusion.hpp`, `src/libactionet/src/utils_internal/utils_matrix.cpp`, `src/libactionet/src/tools/matrix_transform.cpp` and `src/libactionet/include/tools/matrix_transform.hpp` (view-based normalization and `normalizedGraph` only), `src/actionet/network/diffusion.py`, `src/actionet/bindings/wp_network.cpp` (diffusion entries only) |
| C (centrality) | `src/libactionet/src/network/network_measures.cpp`, `src/libactionet/include/network/network_measures.hpp`, `src/actionet/network/centrality.py`, `src/actionet/bindings/wp_network.cpp` (centrality entries only) |
| D (layout glue) | `src/libactionet/src/visualization/uwot_actionet.cpp`, `src/libactionet/include/visualization/UwotArgs.hpp`, `src/libactionet/src/visualization/layout_network.cpp`, `src/libactionet/src/visualization/color_map.cpp`, `src/actionet/bindings/wp_visualization.cpp`, `src/actionet/visualization/layout.py` |
| E (pipeline + storage dtype) | `src/actionet/pipeline.py`, `src/actionet/tools/anndata.py` (`resolve_network`), `src/actionet/bindings/wp_utils.cpp` (`csr_graph_to_scipy` default only), docs |

Slices A, B and C each edit only their own function regions in `wp_network.cpp`.

---

## P0 baseline evidence (`tests/benchmark_results/core_cleanup/BASELINE.md`)

Wall time in seconds at threads 1 / 4 / 14; dRSS is peak RSS above baseline.

| Step | 25k cells | 200k cells | dRSS at 200k |
|---|---|---|---|
| `build_network` k*nn (default) | 32.8 / 9.8 / 3.9 | 988 / 334 / 149 | 6-10 GB |
| `build_network` knn k=30 | 9.8 / 3.0 / 1.2 | 154 / 53 / 23 | 0.9 GB |
| `compute_network_diffusion` | 1.1 / 0.6 / 0.5 | 24 / 13 / 10 | 11.6 GB |
| `compute_network_centrality` | 0.23 at any thread count | 4.3 at any thread count | 6.0 GB |
| `layout_network` 2D | 15 / 5.2 / 2.8 | 261 / 101 / 41 | 12.0 GB |

- k*nn grows about 30x for 8x the cells, against about 15x for knn. Profile k*nn at 200k (HNSW
  query, JSD, mutual-edge assembly) before choosing between P6.5 and P6.6.
- The diffusion and centrality RSS supports P6.2/P6.3 (graph copies, `Gn_unscaled`) and P6.4.
- The layout RSS matches the P6.8 estimate.
- Acceptance for P6 should quote these cells.

## P6.1 Robustness bundle (T0, except the 3D z-init, which is T3 when it applies)

**Evidence:**
1. **The HNSW index lives through finalization (Verified).**
   - `build_network.cpp:573`: `auto idx_kstar = makeHnswIndex(...)` is declared at *function* scope.
   - The comment at `:682` ("idx_kstar goes out of scope here") is wrong. The `}` at `:681` closes the
     OpenMP region, so the index (vectors plus link lists, about 1-2 GB at 1M cells) stays allocated
     through the edge merge and `symmetrize_to_csr` (`:684-715`).
   - The kNN builder does the same: `:764` and the comment at `:829-831`.
2. **hnswlib RNG data race (Verified).** `hnswalg.h:1186`: `getRandomLevel(mult_)` uses the shared
   `level_generator_` and is called under a *per-element* lock (`lock_el`) from parallel `addPoint`. That
   is a data race and undefined behavior.
3. **uwot glue uses 32-bit counters (Verified).**
   - `uwot_actionet.cpp:133-167`: `unsigned int nV`, `unsigned int nE = H.n_nonzero`, `int i`, and
     `std::vector<unsigned int>` heads, tails and pointers.
   - At 2^31 edges or more, `int i` overflows. At 2^32 or more, `nE` wraps.
4. **`UwotArgs` reference members (Verified).**
   - `UwotArgs.hpp:48-49`: `float& alpha = learning_rate; float& gamma = repulsion_strength;`.
   - The implicit copy constructor copies the *references*, so a copy's `alpha`/`gamma` still point at
     the **source** object's fields.
   - `layoutNetwork(..., UwotArgs uwot_args)` takes it by value (`layout_network.hpp:54`). Any copy that
     outlives its source dangles.
5. **3D layout z-init (Verified).** `pipeline.py:269-272` uses `np.zeros(adata.n_obs)` when the init
   matrix has fewer than 3 columns, then `scale(...)`. The z column is constant, and scaling makes it 0
   or NaN.
6. **Silent empty result (Verified).** `utils_matrix.cpp:12-15` `spmat_mat_product_parallel` prints and
   returns an empty matrix on a dimension mismatch.
7. **(Reported)** `inplace=False` on backed input raises an obscure anndata error inside network steps.

**Change:**
1. Put each index in its own block, so it is destroyed before the edge merge. Fix both comments.
   Measure peak RSS before and after.
2. Vendored patch: add `std::mutex level_generator_lock_;` and lock it inside `getRandomLevel`.
   Record the patch in `src/libactionet/include/extern/hnswlib/VENDORED_PATCHES.md` (new), with the
   upstream version.
3. Throw if `H.n_nonzero > UINT32_MAX` or `n_rows > UINT32_MAX`; vendored uwot uses `uint32`. Use
   `size_t` for loop indices.
4. Replace the reference members with `float alpha() const { return learning_rate; }` and
   `float gamma() const { return repulsion_strength; }`. Update the `UmapFactory` call sites.
5. When there are fewer than 3 columns, z = `np.random.default_rng(seed).normal(0, 1e-4, n_obs)` before
   scaling. This changes output only in that case. It is **pending decision D9**
   (`X_decisions_docs_r_coordination.md`), so implement it only after approval. Otherwise document the
   flat z.
6. Throw `std::invalid_argument` on a dimension mismatch. P6.3 replaces the function anyway.
7. One helper, `_require_inplace_or_memory(adata, inplace, context)`, used by `build_network`,
   `layout_network`, `compute_network_diffusion`, `compute_archetype_centrality` and `run_actionet`.
   For backed input with `inplace=False` it raises early, with a clear message. P1.11 added this for
   `run_actionet` only.

**Tests (`tests/test_network_robustness.py`, new, plus C++ tests):**
- the index is freed before finalization (RSS probe on a synthetic 200k x 30 input; record it rather
  than assert it);
- C++: a copied `UwotArgs` outlives its source with the right `alpha()`;
- C++: the edge-count guard throws above `UINT32_MAX` (test the guard helper directly);
- a 3D layout from a 2-column init has non-constant z;
- backed `inplace=False` raises `ValueError` in every network entry point.

## P6.2 One graph conversion, shared by all consumers (T0)

**Evidence:**
- (Verified) `resolve_network` (`src/actionet/tools/anndata.py:41`) is called separately by centrality,
  diffusion, layout, annotation, clustering and imputation.
- Each binding then runs `scipy_to_arma_sparse` (P3.5 evidence: `tocsc()` plus 3-4 more copies).
- `run_actionet` converts the same graph 4 or more times: centrality, diffusion, 2D layout, 3D layout.

**Change:**
- After P3, every consumer gets `held_sparse` (no copy).
- Graph consumers in this phase take a `SparseView` directly, instead of converting to `arma::sp_mat`:
  - `compute_induced_core_number` and centrality (P6.4);
  - `PreparedGraph` construction in diffusion (P6.3);
  - `buildEdgeVectors` in layout (P6.8).
- **Symmetric graphs:** CSR of G equals CSC of G^T, which equals CSC of G.
  - `build_network` writes `uns[f"{network_key}_params"]["symmetric"] = True`. Check the key exists or
    add it.
  - Consumers trust the flag and reinterpret CSR as CSC with no transpose. Without the flag, fall back
    to the single P3 conversion.
- Add a prepared-graph cache for diffusion and imputation: a `_core.PreparedGraph` pybind class (P6.3),
  cached in a module-level `weakref.WeakKeyDictionary` keyed by the scipy matrix object, plus
  `(norm_method, alpha)`. P7's imputation reuses it.

**Tests:**
- `marshal_stats` shows zero graph conversions per consumer with the symmetric flag set;
- a second diffusion call hits the cache, with T0 results.

## P6.3 Blocked diffusion SpMM (T2)

**Evidence (Verified):**
- `network_diffusion.cpp:64-77`: `diffusionPowerIter_prepared` does `pg.Gn * X_out.col(i)` in parallel
  over **columns**. Each iteration reads Gn `d` times (`d` = number of archetype columns), and
  parallelism is capped at `d`.
- `utils_matrix.cpp:11-28` `spmat_mat_product_parallel` is the same pattern, used by Chebyshev.
- `:93-94`: `arma::sp_mat Gn_unscaled = G; normalizeGraph(Gn_unscaled, norm_method);` is a full graph
  copy per Chebyshev call.
- (P3.7 audit) `computeNetworkDiffusion(const arma::sp_mat& G, T& X0, ...)` only reads `X0`. Make it
  const.
- (P3 Results) The `compute_network_diffusion` binding returns through `arma_mat_to_numpy_c`
  (`wp_network.cpp:85`), a tiled transpose copy. It is a C-to-F candidate.

**Change:**
- `PreparedGraph` holds the `SparseView` of G (or an owned CSR if not symmetric) plus the normalization
  vector `dinv` and `zt`. It does **not** hold a normalized copy.
- One power iteration:
  - column-normalized (`norm_method` 0/1; check the codes in `matrix_transform.cpp`):
    `Y = G * (dinv ⊙ X)`, then the rank-1 term `X0s * (zt X)`, as one row-parallel P3 `spmm` that reads
    G once for all columns;
  - row-normalized: `Y = dinv ⊙ (G X)`.
- Chebyshev uses the same `PreparedGraph` products. Delete `Gn_unscaled` and
  `spmat_mat_product_parallel`.
- The diagonal fill (P1.9) is folded into the operator as an implicit identity term on isolated nodes,
  so nothing is inserted into G.
- `normalizedGraph(const arma::sp_mat&, ...)`, the const, non-mutating variant of `normalizeGraph`
  deferred from P3.7, lands here. It returns a new matrix, for callers that alias a graph and still need
  a normalized `sp_mat`. Diffusion itself uses the `dinv` scaling above and needs no normalized copy.
  `normalizeGraph` keeps its in-place contract.

**Expected:** 3-10x faster diffusion at d = 30-100 with 16 threads (bandwidth-bound), and a graph-sized
memory saving in Chebyshev.

**Tests:**
- `tests/test_diffusion_nonmutation.py` (the input graph is unchanged);
- `tests/test_normalize_graph_fused.py`;
- P0 diffusion golden at T2;
- approximate and exact paths both covered.

## P6.4 Parallel local coreness (T0)

**Evidence (Verified):**
- `network_measures.cpp:88-112`: for each label, a full mask is built (O(n)) and
  `compute_induced_core_number(G, mask)` walks **all** of G (O(nnz)). That is O(L·nnz) total, serial.
- (Reported) The binding takes no thread count.

**Change:**
- Build a label-sorted permutation once.
- For each label, build its induced subgraph by iterating only the rows of that label, giving O(nnz)
  total. Run Batagelj-Zaversnik on it.
- `parallel_for_safe` over labels with a dynamic schedule, largest labels first.
- Add `n_threads` to the binding and to `compute_archetype_centrality` (default 0 = all).
- Integer cores and the same z-scaling: T0.

**Test:** P0 centrality golden T0 at 1 and 8 threads; record the time on `scale_200k`.

## P6.5 JSD entropy precompute (T0 target; T1 gate)

**Evidence (Reported):** `_hnsw_jensen_shannon.hpp:85-95` recomputes each point's entropy term on every
distance call.

**Change:**
- Precompute the per-point entropy once in `ContiguousFloat32Reader`. Store it in a padded trailing
  float slot; `compute_hnsw_storage_dim` already pads.
- The distance function reads it instead of recomputing.
- Keep the floating-point operation order. If it can't be kept exactly, accept T1 (identical edges on
  the P0 synthetic) and record that.

**Test:** distances for 10k random pairs match the old function exactly, or within 1 ulp with a T1 note.

## P6.6 Sort-free edge assembly (T0)

**Evidence (Reported):**
- Edge assembly copies at `build_network.cpp:692-710` (merge into `all_edges`), `:368-438`
  (`symmetrize_to_csr`, which sorts all directed edges, O(E log E)), and `:479, 508`.
- (P3 Results) Since P3, Ctrl-C reaches `build_network` only in the HNSW build and query loops. The edge
  merge, sort and `symmetrize_to_csr` never check for cancellation; add a check to the new assembly.

**Change:**
- Build the CSR by counting sort on the source: histogram, prefix sum, scatter. Edges stay in the
  per-thread buffers; do not merge them into one vector first.
- Sort each row's small neighbor list (k ≤ about 100).
- Find mutual edges by merging the sorted rows.
- The output CSR must be identical: canonical, sorted indices, the same weight rule.

**Test:** the C++ old-vs-new assembly on random directed edge sets gives identical CSR (T0);
`tests/test_build_network_invariants.py` passes.

## P6.7 Store graph weights as float32 in `obsp` (T3, storage dtype only)

**Evidence (Reported):** the core graph weights are float32, and `csr_graph_to_scipy`
(`wp_utils.cpp:116-148, 301-314`) widens them to float64. That doubles `obsp` memory and h5ad size
(1M cells x 60 nnz is 480 MB instead of 240 MB).

**Change:**
- `csr_graph_to_scipy(value_dtype=float32)` is the default for `build_network`.
- Consumers accept f32 or f64 views (P3) and widen on load.
- The float64 values were exact widenings of float32, so **downstream results are bitwise identical**.
- Older files with float64 `obsp` still work.

**Docs:** a `DECISIONS.md` entry ("float32 graph weights"); R coordination note.

**Tests:** `obsp` dtype is float32; downstream goldens (centrality, diffusion, layout) are T0 when
computed from the same graph.

## P6.8 Layout glue without graph copies (T0)

**Evidence:**
- (Verified) `uwot_actionet.cpp:133-138`: `arma::sp_mat H = G;` (copy), `H.clean(w_max / n_epochs)`,
  `arma::sp_mat Ht = arma::trans(H).eval();` (a second copy and a transpose).
- (Reported) Measured layout RSS is 69-91 GB at 1.15M cells. Contributors: binding conversions (P3/P6.2)
  and these copies.
- (P3.7 audit) `Ht` is built even in non-batch mode, where it is unused. `getCoords`
  (`uwot_actionet.cpp:121-131`) makes three intermediate copies of the init coordinates (transposed
  slice, `fmat` conversion, `std::vector`).

**Change:**
- Iterate the symmetric CSR view directly with the threshold predicate applied inline.
- For a symmetric matrix, CSR row traversal with `(head=col, tail=row)` gives exactly the CSC
  column-major sequence that the current non-batch path produces, so the output is T0.
- The batch path's `positive_ptr` comes from the filtered CSR row counts (one counting pass).
- Non-symmetric input (user-supplied graphs without the flag) falls back to the current code.
- `wp_visualization.cpp`: build `initial_coordinates` with `held_dense` (a 3-column copy at most).
- Slice the init columns *before* `scale` in `pipeline.py` (Reported: it currently scales the full
  init matrix).

**Target:** layout peak RSS at 1.15M cells from 69-91 GB down to about 13 GB. Measure on `scale_200k`
and extrapolate; confirm on the atlas if available.

**Tests:**
- C++: old vs new `buildEdgeVectors` on random symmetric graphs are identical (heads, tails, pointers,
  epochs);
- P0 layout golden T0 with `layout_parallel=False`.

## P6.9 Pipeline glue, logging, docs (T0)

**Evidence (Verified / Reported):**
- `pipeline.py` uses `print` for step messages (for example `:266`).
- C++ progress goes to stdout regardless of `verbose`.
- (Reported) Duplicate parameter validation between the pipeline and the step functions.
- (Reported) Docstring drift: the centrality step is missing; the required `obsm` keys; the backed
  caveat; seed versus HNSW nondeterminism.
- (Reported) `build.py:49-54` makes a float32 copy of H that the index copies again.

**Change:**
- `logging.getLogger("actionet")` with a `verbose` argument on `run_actionet` and the step functions.
  Pass `verbose` through to the C++ calls that support it.
- Remove duplicate validations. Keep them in the step functions.
- Fix the docstrings. State plainly: "the HNSW network build is nondeterministic under parallel
  insertion even with a fixed seed; use `deterministic=True` (P6.10) for reproducible graphs."
- Optional: the reader accepts f64 H and converts each row on `load_row`, which removes the n x d
  float32 copy.

## P6.10 Optional `deterministic=True` for `build_network` (new option; default off)

**Change:**
- Serial insertion with a fixed level-generator seed, then a parallel search phase. Searching a fixed
  index is deterministic with the same `ef`.
- Thread it through `BuildNetworkParams` and `run_actionet(network_deterministic=False)`.
- Document the cost: serial `addPoint` at 1M points is slow; measure it.

**Docs:** a `DECISIONS.md` "network determinism note".

**Scope of the determinism (Verified):**
- `deterministic=True` gives identical graphs only for the same standard library and the same SIMD
  level.
- hnswlib's `level_generator_` is `std::default_random_engine` (`hnswalg.h:62`), which differs between
  libstdc++ and libc++. The distance kernels depend on the SIMD level (P2.11 evidence: T2 between
  `-march=native` and generic builds on identical inputs). After P6.13 that level is chosen by the
  runtime CPU.
- Swapping the generator for `std::mt19937_64` would remove the standard-library dependence. That is a
  second vendored patch: record it in `VENDORED_PATCHES.md` with P6.1's.
- Identical graphs across SIMD levels would need fixed-order distance kernels. That is out of scope.

**Test:** two runs with `deterministic=True` at different `n_threads` produce identical CSR.

## P6.11 Neighbor-backend seam (T0)

**Change:**
- Pull the HNSW build and query out of `build_network.cpp` into a
  `NeighborBackend { build(reader, policy); for_each_query(k, callback(row, neighbors, dists), policy); }`
  interface (`include/network/neighbor_backend.hpp`). The callback form avoids materializing n x k
  results.
- k*nn adaptive selection and kNN edge emission consume the callback. HNSW is the only implementation.
- This is a seam for later accelerated ANN; that is not in GPU v1 scope.

**Test:** `build_network` goldens unchanged (T1 edge-overlap metric, as today).

## P6.12 Oriented SVD in `compute_node_colors` (T3, colors only)

**Evidence:**
- (Verified) `src/libactionet/src/visualization/color_map.cpp:19` calls
  `arma::svd_econ(U, s, V, coordinates, "left", "std")` and uses `U.cols(0, 2)` with no sign
  convention. The SVD's signs are arbitrary.
- (Measured on Linux, 2026-12-03; `linux_mkl/P1_LINUX_RESULTS.md`) Golden-fed `colors_fixed` is T3
  against macOS, from a sign flip. It is T1 between the Linux builds. `tolerances.yaml` keeps `colors`
  at `report` for this reason.

**Change:**
- Compute both factors (`"both"`; V is only `n_cols x n_cols`) and apply `orient_SVD`
  (`utils_decomp.cpp:154`), the sign rule the Halko and IRLB paths already use.
- It's T3: colors change on every platform whose current sign differs from the rule. It is **pending
  decision D17** (`X_decisions_docs_r_coordination.md`), so implement it only after approval.
-   `computeNodeColors` is shared with `actionet-r`, so record the change in `DECISIONS.md` and in
  `src/libactionet/TODO.md` (R follow-ups).

**Tests:**
- C++: the orientation gives the same factors for `(U, s, V)` and `(-U, s, -V)`.
- Regenerate the `colors` goldens, then promote `colors` in `tolerances.yaml` from `report` to `T2`.

## P6.13 Runtime SIMD dispatch for the hnswlib distance kernels (T2 across CPUs; `build_network` stays `report`)

Moved here from P2.11 via P3 (decided 2026-12-07).

**Evidence:**
- (Verified) hnswlib picks its SSE / AVX / AVX-512 distance kernels at compile time (`hnswlib.h:12-17`),
  so portable `-O3` builds (the P2.11 default) get the generic kernels.
- (Measured on Linux, 2026-12-03; `linux_mkl/P1_LINUX_RESULTS.md`) `-march=native` makes
  `build_network` about 1.6x faster, from these kernels alone. With golden-fed inputs, `build_network`
  is T2 between the native and generic builds.
- (Verified) `wp_build_info.cpp:301` `hnswlib_simd_level()` reports the compile-time level.

**Change:**
- Add a libactionet-owned distance space for L2 and inner product (new
  `src/libactionet/src/network/_hnsw_simd_space.hpp`). The vendored hnswlib under `include/extern/` is
  not modified.
  - One kernel per level (generic, AVX, AVX-512), built with function multiversioning or `target`
    attributes, and selected once by a CPU check (`__builtin_cpu_supports`) when the space is built.
  - `makeHnswSpace` (`_hnsw_imp.hpp:34`) returns it in place of `hnswlib::L2Space` and
    `InnerProductSpace`. `JSDSpace` is unchanged unless the P6.5 profile shows a gain.
  - hnswlib's SIMD paths are x86-only; other targets keep the generic kernels.
- `build_info()["simd"]["hnswlib"]` reports the level selected at runtime, plus the compile-time
  ceiling. The harness fingerprint embeds `build_info()` (`tests/core_cleanup/harness.py:805`), so the
  golden manifest fingerprint changes with the selected level.

**Parity caveat:** the kNN graph then depends on the CPU at runtime, not only on the build flags. Keep
`build_network` at `report` in `tests/core_cleanup/tolerances.yaml`. P6.10's determinism then holds
only on CPUs that select the same level.

**Tests:**
- C++: each kernel available on the test machine matches the generic kernel within `rtol=1e-6` on 10k
  random pairs, at dimensions that hit the remainder paths (for example 15, 16, 17, 30, 64);
- `tests/test_build_info.py`: `simd.hnswlib` is one of the known levels; a fingerprint test shows the
  level is part of the manifest fingerprint;
- `tests/test_build_network_invariants.py` passes.

**Benchmark:** `build_network` k*nn and kNN on `scale_200k` at 14 threads (16 on the Linux server), in
a portable build with dispatch, against the generic and `--native` builds. Target: recover most of the
1.6x; record the ratio.

---

## Validation

```bash
pip install -e ".[dev]" -v
pytest tests -q -m "not benchmark"
pytest tests/test_build_network_invariants.py tests/test_build_network_params.py tests/test_diffusion_nonmutation.py \
       tests/test_normalize_graph_fused.py tests/test_layout_network_uwot_options.py tests/test_network_robustness.py \
       tests/test_build_info.py -q
pytest tests/core_cleanup -q -k "network or centrality or diffusion or layout"
(cd src/libactionet && cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build -j && ctest --test-dir build --output-on-failure)
python tests/benchmark_build_network.py
python tests/core_cleanup/perf_baseline.py --steps build_network,centrality,diffusion,layout --datasets scale_200k --threads 1,16
```

## Acceptance

- No process abort from a network region; the hnswlib race is gone (TSan run on a small input,
  optional).
- No 32-bit overflow path. `UwotArgs` copies are safe.
- Zero graph conversions per consumer with the symmetric flag.
- Diffusion and centrality speedups recorded. Layout and build peak RSS recorded against targets.
- Portable-build `build_network` speedup from runtime SIMD dispatch recorded against the generic and
  `--native` builds (P6.13).
- Goldens: T0, except diffusion (T2), the 3D z-init case (T3), the float32 `obsp` dtype (T3,
  storage only), and the color sign (T3, P6.12, if D17 is approved).

## Docs and `DECISIONS.md`

- New entries: float32 graph weights; network determinism note (P6.10, including the runtime-CPU
  dependence from P6.13); color orientation (P6.12, if D17 is approved).
- `README.md` build section: portable builds get the hnswlib SIMD kernels without `--native` (P6.13).
- `docs/`: `run_actionet` steps (including centrality), required keys, the backed caveat, logging and
  `verbose`.
- `src/libactionet/TODO.md`: R follow-ups (`UwotArgs` accessors, the float32 graph, centrality
  threads).

## Risks

- Reinterpreting CSR as CSC depends on the symmetric flag. A wrong flag gives wrong results, so set it
  only in `build_network`, and verify it (an O(nnz) check) under a debug flag in tests.
- The vendored hnswlib patch has to be re-applied on upgrade. That's why `VENDORED_PATCHES.md` exists.

# P6 - Network construction and downstream (centrality, diffusion, pipeline)

**Status (2026-12-28):** complete, checked on Linux and in R (2026-12-27), merged into `dev-core-cleanup`. Not in `dev` yet. The network code changed
again after that check: `USE_SSE` guard, `jsd` arithmetic, hnswlib 0.9.0. See "Open" at the end.

**Repos:** both.
**Depends on:** P3 (`ParallelGuard`, `parallel_for_safe`, views, sparse kernels, marshalling), P1.4, P1.9, P1.11.
**Unblocks:** P7.5 (imputation batches its features against one `PreparedGraph`).
**Topic branch:** `core-cleanup/p6-network`, in both repos.

**Reviewed 2026-12-26** against the P0-P5 results and the code at parent `fbc3e96`, libactionet `111f7db`. The review
changed most items; "What the review changed" lists how. Item numbers are unchanged, so references from other files
still resolve.

## Goal

1. Make `build_network` fast and memory-lean. After P5 it is the longest step of `run_actionet`.
2. Run centrality and diffusion on the caller's graph, with no copy of it.
3. Remove the remaining data races, and make every network call interruptible.
4. Store graph weights as float32, add an optional deterministic build, and tidy the pipeline's messages and docs.

**Out of scope**
- **Layout.** PL ([PL_umap_layout.md](PL_umap_layout.md)) replaces it. PL took over P6.1 items 3-5, the layout consumer of
  P6.2, P6.8, and since this review P6.12.
- **The k\*nn neighbor count and the `ef` rules** (`DECISIONS.md` "HNSW parameters auto-resolved in C++"). At 25k cells the
  adaptive rule keeps about 400 of 790 candidates, so the search is not obviously oversized.
- **SIMD dispatch for the l2 and ip metrics.** Its gain was never measured.

## Constraints

- `DECISIONS.md` "HNSW parameters auto-resolved in C++": libactionet owns HNSW parameter resolution.
- HNSW builds on several threads are nondeterministic, so graph parity is checked at one thread. Steps downstream of the
  graph are compared on the same graph.
- `actionet-r` calls `buildNetworkCore(float*, n, dim, params)`, `computeNetworkDiffusion`, `computeCoreness` and
  `computeArchetypeCentrality`. Those signatures stay.

## Baseline (2026-12-26, macOS, M4 Pro, 14 threads, parent `fbc3e96`)

200k cells, 355 archetype columns, k\*nn, `jsd`:

| Step | Wall s | Peak dRSS |
|---|---|---|
| `build_network` | 149 | 8.0 GB, during edge assembly |
| `compute_network_diffusion` (23 columns, approximate) | 3.3 (6.5 at 4 threads) | 5.4 GB |
| `compute_network_centrality` (local coreness) | 3.4, serial | 6.0 GB (P0) |

- The JSD distance function takes 86% of `build_network` (sampled during the index build). Edge assembly takes 5.2 s.
- The graph has 571 edges per cell (114M in total); at 25k cells it has 282. The mean degree grows with the square root of
  the number of cells, because k\*nn searches `5 * sqrt(n)` neighbors.
- **Benchmark outside the agent sandbox.** It caps OpenMP at 2 threads.

## What the review changed

| Item | Before | Now |
|---|---|---|
| P6.1 | One hnswlib race | Two: the level generator and the entry point |
| P6.2 | `symmetric` flag and a prepared-graph cache | Both dropped. The P3 kernels read CSR directly, and scipy matrices are not hashable, so the cache could not be keyed as planned |
| P6.3 | Normalizations 0 and 1 | Also `pagerank_sym`, imputation's default. `specificity.cpp` and `enrichment.cpp` move to the kernels too |
| P6.5 | T0 | T2 (approved, README item 3), and the main speed item |
| P6.6 | Time | Memory |
| P6.10 | Optional swap of the level generator | Dropped: it would change every graph without making platforms agree |
| P6.12 | Here | PL.6, still waiting for D17 |
| P6.13 | hnswlib's l2 and ip kernels | The JSD kernel. The 1.6x gain of `-march=native` was measured with `jsd`, which does not use hnswlib's kernels |
| New | - | Ctrl-C for diffusion, centrality and label propagation; `ExecutionPolicy` for `build_network` |

---

## P6.1 Robustness (T0)

**Evidence (Verified):**
- The HNSW index is declared at function scope in both builders, so it stays allocated during edge assembly. Two comments
  claim otherwise.
- `hnswalg.h`, `addPoint`:
  - `getRandomLevel` advances the shared `level_generator_` under a per-element lock only;
  - `enterpoint_node_` is read after `templock` was released, while another thread may write it under that lock.
- Backed `inplace=False` raises anndata's own clear error, but only after the computation (diffusion, centrality) or before
  it with a message about `copy(filename=...)` (`build_network`).

**Change:**
- Destroy the index before the edges are assembled.
- Vendored patch: a mutex around the level generator, and the entry point read while `templock` is held. Recorded in
  `src/libactionet/vendor/patches/hnswlib/` (until 2026-12-28 in `include/extern/hnswlib/VENDORED_PATCHES.md`).
- `require_copyable(adata, inplace, context)`: every network entry point with `inplace` raises `ValueError` at once.

**Tests:** ThreadSanitizer on a parallel insertion, before and after the patch; backed `inplace=False` for each entry point.

## P6.2 Graph consumers read the caller's arrays (T0)

Centrality and diffusion take a `SparseView` from `held_sparse`, which copies nothing for canonical CSR or CSC input.
`marshal_stats` must show no copy of the graph.

There is no `symmetric` flag. Same-format and cross-format products are both available in `kernels/sparse_kernels.hpp`, and
coreness reads rows. For CSC input it needs one index-only transpose; only `actionet-r` and callers who pass CSC pay that.

## P6.3 Diffusion without graph copies (T2)

**Evidence (Verified):**
- `prepareGraph_` and `diffusionChebyshev` copy the graph to normalize it.
- Each iteration reads the graph once per column, and at most as many threads as columns can work.
- `specificity.cpp:204` builds a transposed copy of the expression matrix just to multiply by it.

**Change:**
- `PreparedGraph` holds the view, two scaling vectors and the isolated nodes:
  `P X = left % (G (right % X))`, plus `X` on isolated nodes for normalizations 0 and 1.
- The iterates are stored by row (one cell after the other), the layout of numpy's C order. The scores are then read in
  place and the result is returned without a transpose.
- `kernels::spmm_rows`: `spmm` with row-major input and output.
- The Chebyshev residual is summed over fixed blocks, so the stopping point does not depend on the thread count.
- `computeNetworkDiffusion(const arma::sp_mat&, const T&, ...)` stays for R.
- `specificity.cpp` and `enrichment.cpp` use the kernels. `spmat_mat_product_parallel` is deleted.

**Tests:** old against new for the three normalizations, both methods, isolated nodes, CSR and CSC, float32 and float64;
identical bits at 1, 4 and 8 threads; the diffusion golden at T2; specificity T0.

## P6.4 Parallel local coreness (T0)

**Evidence (Verified):** `computeArchetypeCentrality` walks the whole graph once per label, on one thread.

**Change:**
- Group the cells by label once. The peeling runs on the graph itself and skips neighbors with another label, so no induced
  graph is built and each edge is visited a fixed number of times.
- Labels run in parallel, largest first. Degrees are counted in parallel over all cells.
- `n_threads` for `compute_archetype_centrality`; `compute_network_centrality` already had it, unused for this algorithm.

**Tests:** golden T0 at 1 and 8 threads; old against new on random graphs, including asymmetric ones and self-loops.

## P6.5 One logarithm per element in the JSD kernel (T2)

**Evidence (Verified):** each distance evaluates three logarithms per element (`p`, `q` and their mean). The first two depend
on one point only.

**Change:**
- With `B` the bits of `1.0f`, the approximate logarithm is `c * (bits(x) - B) + k`. Each point stores
  `A(p) = sum p * (bits(p) - B)` and its missing mass, and

  `JS = c/2 * (A(p) + A(q) - sum t * (bits(t) - B - 2^23))`, with `t = p + q`.

  The `k` terms cancel. Four operations per element remain, of about 26.
- The two values go into slots after the coordinates, followed by the padding the label alignment needs.
- `A` is computed by the routine that computes the cross term, so two identical cells still cancel exactly.

**Gate:** benchmark the kernel alone first. Below 1.5x, stop and report. On the graph: edge Jaccard at least 0.999 and weight
correlation at least 0.99999 at one thread.

## P6.6 Edge assembly without a global sort (T0 for a given set of edges)

**Evidence (Verified):** edges take 12 bytes each, are merged into one vector (a second copy at that moment), sorted globally,
and assembled by two serial passes.

**Change:**
- Each query stores its neighbors sorted by index, 8 bytes each, in blocks that are never reallocated.
- For each pair, the lower-numbered cell looks itself up in the other cell's row and writes the weight into both entries. A
  parallel pass then counts, and another writes the CSR.
- Union mode writes the missing reverse edges through atomic cursors and sorts each row.
- **Kept as is:** for l2 and ip, k\*nn turns distances into similarities with the largest distance of each query, and knn with
  the largest distance into each neighbor.

**Test:** old against new on random edges, for all metrics, both algorithms and both modes, at 1 and 8 threads.

## P6.7 float32 graph weights in `obsp` (T3, storage dtype only; approved)

- `csr_graph_to_scipy` hands the core's float32 and index buffers to scipy without a copy, and marks the matrix canonical, so
  scipy doesn't rescan it.
- The float64 values were exact widenings, so downstream results from the same graph are unchanged.
- Saves 457 MB at 200k cells, in memory and on disk, and about 5 GB at 1M cells if the degree keeps growing as it does now.
- The builder reads each row in the caller's dtype, so float64 input needs no float32 copy.

## P6.8 Moved to PL

Layout without graph copies is done by PL.3 and PL.4.

## P6.9 Pipeline messages and docs (T0)

- `verbose=True` on `run_actionet`, `run_action` and the network functions. Messages go through the `actionet` logger, which
  prints to stdout unless the application configured logging. The C++ messages follow `verbose`.
- `run_actionet` docstring: required inputs, and that a parallel network build depends on scheduling even with a fixed seed.
- The layout steps of `pipeline.py` stay with PL.

## P6.10 `deterministic=True` for `build_network` (new option, default off)

- Serial insertion, then parallel search and assembly. Also `network_deterministic` in `run_actionet`.
- The graph is then the same for every thread count, on one platform and SIMD level. Standard libraries differ in the level
  generator, and SIMD levels in rounding.

## P6.11 Neighbor-search seam (T0)

Both builders use one index and one query loop, which calls back once per cell with its neighbors in order of distance. An
accelerated search would replace that class. Not in GPU v1 scope.

## P6.12 Moved to PL.6

Oriented SVD in `compute_node_colors`, waiting for D17. PL.6 regenerates the `colors` goldens anyway.

**Evidence (kept):** `color_map.cpp:19` uses `svd_econ` with no sign convention. Golden-fed `colors_fixed` is T3 between Linux
and macOS from one sign flip. Compute both factors and apply `orient_svd`; record it as an R follow-up, since the core is
shared; then promote `colors` in `tolerances.yaml` from `report` to `T2`.

## P6.13 Runtime SIMD dispatch for the JSD kernel (T2 across CPUs)

- x86-64: baseline (SSE2), AVX2 with FMA, and AVX-512 versions, chosen once when the space is built. Other platforms have one
  version.
- `build_info()["simd"]["jsd"]` reports the level in use. `simd.hnswlib` still reports the compile-time level of l2 and ip.
- Graphs then depend on the CPU, as they already do between `--native` and portable builds. `build_network` stays at `report`
  across platforms in `tolerances.yaml`.

---

## Order

1. This file and its references. 2. P6.1. 3. P6.4. 4. P6.3. 5. P6.6 and P6.11. 6. P6.5 and P6.13. 7. P6.7. 8. P6.9, P6.10 and
docs. 9. Goldens, Linux check, R.

One commit per step, with the submodule bump in the matching parent commit.

## Validation

```bash
pip install -e ".[dev]" -v
pytest tests -q -m "not benchmark"
ACTIONET_BACKED_IO_ENGINE=native pytest tests/backed -q
pytest tests/core_cleanup -q -k "network or centrality or diffusion"
(cd src/libactionet && cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build -j && ctest --test-dir build --output-on-failure)
python tests/core_cleanup/perf_baseline.py --steps build_network,centrality,diffusion --datasets scale_25k,scale_200k --threads 1,4,14
```

## Acceptance (200k cells, macOS, 14 threads; time and memory targets are estimates)

- `build_network` k\*nn: 149 s to 90 s or less. Peak: 8.0 GB to 3 GB or less.
- Diffusion: no slower at any thread count; peak from 5.4 GB to 0.3 GB or less.
- Local coreness: 3.4 s to 0.5 s or less, bitwise unchanged.
- No graph copies in diffusion and centrality (`marshal_stats`).
- Linux: a portable build recovers most of the 1.6x of `--native`.
- ThreadSanitizer finds no race in the HNSW insertion.
- Suites and ctest pass. Goldens: `build_network` and the steps fed from it are recaptured once, after P6.7.

## Docs and `DECISIONS.md`

- New entries: float32 graph weights; network determinism and SIMD level; the JSD kernel.
- `README.md`: portable builds choose the JSD kernel at runtime, so `--native` matters less for `build_network`.
- `src/libactionet/TODO.md`: R follow-ups.

## Risks

- **The JSD change alters graphs slightly,** and layouts amplify that. It has its own commit, with the comparison recorded.
- **Vendored patch:** has to be re-applied when hnswlib is upgraded. `vendor/vendor.py update hnswlib` does it.

## Results (2026-12-26, macOS)

Branch `core-cleanup/p6-network` in both repos, from `fbc3e96` / `111f7db`. M4 Pro (14 cores), Accelerate, libomp.
Linux: "Linux check" below.

| Item | Tier | Evidence |
|---|---|---|
| P6.1 Index freed early, hnswlib patches, early errors | T0 | 87 reference outputs bitwise equal. ThreadSanitizer reports the generator race before the patch and nothing after |
| P6.4 Centrality | T0 | Bitwise equal on 25k cells and on asymmetric, CSC and self-loop graphs, at 1, 4 and 8 threads |
| P6.3 Diffusion | T2 (T1 measured) | Within 6e-15 for all normalizations, both methods, CSR and CSC. Specificity and label propagation are T0 |
| P6.6, P6.11 Assembly, one query loop | T0 | 18 graphs bitwise equal at one thread; old and new assembly equal on random edges at 1, 3 and 8 threads |
| P6.5, P6.13 JSD kernel | T2 | 25k cells, one thread: Jaccard 0.99998 (k\*nn) and 0.99992 (30-NN), weight correlation 1.0000 |
| P6.7 float32 | T3, dtype only | Values bitwise equal; every consumer gives the same bits for both dtypes |
| P6.9, P6.10 Messages, deterministic build | T0 | `tests/test_network_robustness.py` |

**Time and peak memory**, 200k cells, `perf_baseline.py`, one run each, old and new build in the same session:

| Step | Threads | Wall s | Peak dRSS MB |
|---|---|---|---|
| `build_network` k\*nn | 4 | 422 -> 158 | 6288 -> 2758 |
| | 14 | 145 -> 61 | 9678 -> 2765 |
| `build_network` 30-NN | 4 | 67.8 -> 22.4 | 928 -> 391 |
| | 14 | 23.1 -> 8.6 | 1001 -> 392 |
| `diffusion` | 1 / 4 / 14 | 17.4 / 5.8 / 3.4 -> 4.6 / 1.5 / 0.8 | 5700 -> 150-170 |
| `centrality` | 1 / 4 / 14 | 3.8 / 3.4 / 3.4 -> 0.7 / 0.3 / 0.3 | 2050 -> 3 |
| `run_actionet`, in memory | 14 | 281 -> 217 | not measured |

k\*nn on one thread takes 568 s (988 s in P0, on another day). All macOS acceptance targets are met. Most of what is left in
`run_actionet` is ACTION, the network and the layout, about a third each.

**Suites:** see `RESULTS.md`. Goldens: `build_network`, `centrality`, `diffusion`, `layout`, `colors` and `imputation` recaptured.
On the committed inputs, `layout` and `centrality` are T0 and the others are in their tiers; one edge of the k\*nn golden changed.

**R:** `actionet-r` `bfaf1e8`, built here against the old and the new core without warnings. testthat passes on both (94
expectations). ACTION, centrality, coreness, label propagation and the l2 and ip networks are identical, diffusion agrees within
1e-15, and jsd networks have Jaccard 0.9999 or more.

**Findings and deviations**

- **The kernel gate.** Alone and in cache, the kernel is 4.4x faster. With HNSW's access pattern (one query, random candidates out of
  200k), it is 1.5x faster on one thread and 2.2x on 14, because memory latency dominates. Requesting the whole candidate at the start of
  the function raises that to 1.7x and 2.9x, so the function does it. Values are unaffected.
- **Ties.** One stress case misses the 0.999 gate: a mutual 20-NN graph of 3,000 cells on 20 columns has Jaccard 0.953 with the old one.
  Many neighbors are tied at the cutoff there. Brute force agrees with the old graph to 0.950 and with the new one to 0.953, and the new
  graph's worst wrong choice misses the cutoff by 1.9e-6 (old: 2.1e-5).
- **Identical cells** now have distance exactly 0. The old kernel added the rounding error of each row's sum, up to about 3e-4.
- Union mode does not use a transpose, as first planned. Missing directions are written through atomic cursors, and their rows sorted.
- **ThreadSanitizer** cannot follow libomp. The network code ran under a small instrumented runtime instead (scratch code), with
  a deliberate race and the unpatched hnswlib as positive controls. No reports.
- `pipeline.py`: the messages of the layout steps use the logger, and those calls pass `verbose`. The rest of the steps is PL's.
  `run_actionet(verbose=False)` still prints "Optimization finished" on stderr, from the layout code that PL removes.
- `normalizedGraph` (deferred from P3.7) was not added: nothing needs a normalized copy that does not already own one.

### Linux check (2026-12-27)

[linux_mkl/P6_LINUX_CHECK.md](linux_mkl/P6_LINUX_CHECK.md), on the machine of the P5 check (Xeon 8581C, 24 cores / 48 threads). P6 at
`cc4000c` / `cceccb6`, pre-P6 at `fbc3e96` / `111f7db`. Raw results and scripts: `/data/actionet_p6_linux_check/results/`.

- **Builds:** GCC 13 with OpenBLAS, the same with `-march=native`, conda-forge GCC 15, and pre-P6 with and without
  `-march=native`. No warnings. Every P6 build uses the AVX-512 kernel.
- **Kernel:** SSE2, AVX2 and AVX-512 pass `test_jsd_distance` with GCC 13, GCC 15 and Clang 18. Largest rounding error at 355
  columns: 1.7e-6, 1.6e-6 and 2.6e-6, against 8.9e-6 for the old kernel.
- **Tests:** 1142 passed, 1 skipped on GCC 13 and conda-forge; native engine 9 xfailed (known layer gap), python engine 3 xfailed
  (D13). Goldens 19 passed, 2 soft xfails (color sign, basis of A and B). ctest 15/15 on all three compilers, also on 4 CPUs.
- **CI** at `cc4000c`: all 8 jobs pass.
- **Parity with pre-P6**, 25k cells, one thread, each step on the old build's inputs: T0, except diffusion and imputation (T1, within
  3e-14) and `build_network` (T2). k\*nn: Jaccard 0.99998; 30-NN: 0.99992; weight correlation above 0.99999999. Against the macOS
  goldens, `build_network` has the same edges.
- **R:** `actionet-r` `bfaf1e8` against both cores (R 4.6.1): no warnings, testthat 94/94 on both. ACTION, centrality, coreness, label
  propagation and the l2 and ip networks are identical, diffusion agrees within 1e-15, jsd networks have Jaccard 0.9999 or more.
- **ThreadSanitizer** (insertion): the data race is gone. Both versions report lock-order inversions, which macOS does not check. They
  are by design: a thread waits for `global` while it holds the lock of the cell it inserts, but no other thread can reach that
  cell before it is linked. The patches do not change the order.

200k cells, portable builds. Median of 3 for new `build_network` at 16 threads and for diffusion and centrality above 1 thread, otherwise
one run. The one-thread `build_network` runs of all builds ran side by side.

| Step | 1 thread | 4 | 16 | 48 | Peak dRSS |
|---|---|---|---|---|---|
| `build_network` k\*nn, s | 2916 -> 1144 | 595 -> 232 | 165 -> 63 | 81 -> 29 | 3.9-5.0 -> 2.4 GB |
| `build_network` 30-NN, s | 368 -> 137 | 84 -> 29 | 24 -> 8.0 | 11.9 -> 3.8 | 0.7-0.9 -> 0.4 GB |
| `diffusion`, s | 43 -> 17 | 14.5 -> 4.8 | 7.6 -> 1.5 | 6.0 -> 1.1 | 5.4 -> 0.14 GB |
| `centrality`, s | 15.6 -> 1.3 | 12.4 -> 0.9 | 11.1 -> 0.8 | 11.0 -> 0.8 | 1.9 GB -> 6 MB |

- **`-march=native` no longer matters for `jsd`.** k\*nn at 1 / 4 / 16 / 48 threads takes 1132 / 229 / 63 / 28 s with it and 1144 / 232 / 63 /
  29 s without. Before P6 it gave 1.4x on 200k cells and 1.6-1.8x on 25k. The portable P6 build is 1.9x faster than the
  old `-march=native` build.
- **AVX-512 is not measurably faster than AVX2 here.** k\*nn, 200k cells: 63.5 s (62.8-65.9) against 60.8 s (60.3-67.2) at 16 threads, 3
  alternating pairs; 1144 against 1171 s at 1; 28.7 against 27.3 s at 48. The order was left as it is. Graphs of the two versions have
  Jaccard 0.99998 on 25k cells.
- All acceptance targets are met.

**Finding outside P6:** in `-march=native` builds, `test_decomp_action_rank_exhaustion_is_clamped[8]` fails, before P6 too. With fused
multiply-adds, SPA's residual on that constructed input is rounding noise instead of exactly 0, so `k_max` is not lowered to
the rank. Default builds are not affected. Candidate fix: a relative threshold in `runSPA` (P5.1).

**Closed (2026-12-29):** two x86 changes made after this check pass on the Linux server, sanitizers, graph (T0) and time included
([linux_mkl/PRE_P8_LINUX_RESULTS.md](linux_mkl/PRE_P8_LINUX_RESULTS.md)):

- the bounds on hnswlib's `USE_SSE` prefetches (libactionet `2080449`, now vendor patch 3), which add a branch to the search loops. They pass
  AddressSanitizer with SSE, AVX2 and AVX-512, and cost no measurable time;
- the integer arithmetic of the `jsd` kernels and the CPU test for AVX-512 (same commit).

# P6 - Network construction and downstream (centrality, diffusion, pipeline)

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
  `include/extern/hnswlib/VENDORED_PATCHES.md`.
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
- **Vendored patch:** has to be re-applied when hnswlib is upgraded. That is why `VENDORED_PATCHES.md` exists.

## Results

To be filled in as the steps land.

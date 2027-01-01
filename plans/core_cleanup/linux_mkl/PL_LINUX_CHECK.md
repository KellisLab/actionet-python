# PL on Linux: the new layout engine beside uwot

**Status:** run on 2027-01-01. Results: [PL_LINUX_RESULTS.md](PL_LINUX_RESULTS.md), with a summary in
[RESULTS.md](../RESULTS.md) and in the Results of [PL_umap_layout.md](../PL_umap_layout.md).

PL Stage 1 was developed and gated on arm64 macOS with Apple clang and Accelerate. This check covers what could not be tested
there:

1. **Compilers and BLAS.** GCC 13 with OpenBLAS in a pip environment, Clang, conda-forge with one shared HDF5 library, and MKL.
   The new engine uses no BLAS, but its float32 kernels are compiled differently (FMA contraction, AVX-512).
2. **Many threads.** Batch output must be bitwise equal at 1, 4, 16 and 48 threads, for both engines.
3. **The atlas.** The new engine's memory at 1.48M cells. uwot took 69-91 GB at 1.15M cells (P6.8); the target for the new engine
   is at or below about 13 GB.
4. **Quality and speed at full size**, against uwot on the same inputs.

**Branch:** `dev-core-cleanup` in both repos, which has Stage 1 since 2027-01-01 (`feature/umap-layout` has the same code). Base
for comparisons: uwot on the same branch (`engine="uwot"`, the default). The machine of the P8 and P9 checks: a Xeon 8581C with 24 cores
and 48 threads.

Results and work files go to:

```bash
RESULTS=/data/actionet_pl_check/results; WORK=/data/actionet_pl_check/work; mkdir -p $RESULTS $WORK
```

## 1. Builds and suites

In each build:

```bash
pytest tests -q -m "not benchmark"
ACTIONET_LAYOUT_ENGINE=actionet pytest tests -q -m "not benchmark"
pytest tests/core_cleanup -q
(cd src/libactionet && cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build -j && ctest --test-dir build --output-on-failure)
```

and once, in a separate environment, the build without uwot:

```bash
CMAKE_ARGS="-DLIBACTIONET_WITH_UWOT=OFF" pip install --no-deps -e . -v
pytest tests -q -m "not benchmark"                  # the requires_uwot tests are skipped; the new engine is the default
(cd src/libactionet && cmake -B build-nouwot -DLIBACTIONET_BUILD_TESTS=ON -DLIBACTIONET_WITH_UWOT=OFF && cmake --build build-nouwot -j && ctest --test-dir build-nouwot --output-on-failure)
```

Expected: no failure, and no compiler warning in the new files (`src/libactionet/src/visualization/umap_*`, `_umap_*`,
`src/actionet/bindings/wp_layout_umap.cpp`). `test_umap_layout` includes the 1, 2, 4 and 8-thread bitwise checks.

The goldens of the new engine (`layout_actionet`, `colors_actionet`) were captured on macOS; on Linux they are `soft:T2`,
so a difference shows as an xfail, not a failure. Record their tiers:

```bash
python tests/core_cleanup/capture_goldens.py --dataset synthetic_small --steps layout_actionet,colors_actionet --out $WORK/g_linux
python tests/core_cleanup/capture_goldens.py --classify $WORK/g_linux tests/core_cleanup/goldens
```

With the Procrustes errors of the classification, the portable tier of these steps in `tolerances.yaml` is set after
this check.

## 2. Quality, speed, memory and determinism

With the gate's script and one input cache per dataset, built once and shared by both engines:

```bash
export ACTIONET_ATLAS_H5AD=/data/tau_project/tmp/adata_agg_ALL_fil.h5ad   # read only
python tests/benchmark_layout_quality.py --engines uwot,actionet \
    --datasets small_full,scale_subset_25k,scale_subset_200k --threads 1,4,16,48 --seeds 0,1,2 \
    --out $RESULTS/pl_linux --coords-dir $WORK/pl_coords --cache-dir $WORK/pl_cache
python tests/benchmark_layout_quality.py --engines uwot,actionet \
    --datasets atlas --threads 16,48 --seeds 0,1 \
    --out $RESULTS/pl_linux_atlas --coords-dir $WORK/pl_coords --cache-dir $WORK/pl_cache
```

Preparing the atlas cache runs the pipeline up to the network; check that `/data` has room for it first. A uwot atlas run at
16 threads takes tens of minutes and may need most of the memory; run it alone.

Look at:
- the PL.5 table of `summary.md`: every quality mean within `max(0.01, 2 x uwot's seed sd)` of uwot's, the wall-time ratio, and 2D dRSS;
- the determinism table: each engine bitwise equal across 1, 4, 16 and 48 threads;
- the atlas: the new engine's peak RSS, against the target of about 13 GB and uwot's figure.

## 3. Interleaved timing

The wall times of step 2 are recorded under whatever else the machine runs. The speed comparison uses the gate's interleaved
mode instead: seed 0, uwot and the new engine back to back in each repeat, after the 1-minute load average has fallen to
`--max-load`, with each pair repeated when other processes kept more than that many cores busy.

```bash
python tests/benchmark_layout_quality.py --timing --engines uwot,actionet \
    --datasets scale_subset_25k,scale_subset_200k --threads 1,16,48 --timing-reps 2 \
    --out $RESULTS/pl_linux --coords-dir $WORK/pl_coords --cache-dir $WORK/pl_cache
```

On a shared server, raise `--load-wait-max` (default 1200 s) rather than `--max-load`. Expected: the new engine no slower than uwot
in every cell (on macOS the ratio was 0.55-0.86).

The attraction factor is not measured again: at the gate, the default of 2 stayed within 0.0023 of uwot in every quality row,
and 1 left less slack (+0.0064 against +0.0094). PL.6 removes the switch.

## 3b. Epochs of the atlas

`run_actionet` runs 200 epochs in 2D with the new engine, because 100 left the 200k layout unconverged (label purity 0.960
against 0.998). The atlas has 7x more cells; check that 200 are enough there:

```bash
for e in 200 400; do
  python tests/benchmark_layout_quality.py --engines actionet --datasets atlas --threads 48 --seeds 0 --epochs $e \
      --out $RESULTS/pl_linux_atlas_e$e --coords-dir $WORK/pl_coords_e$e --cache-dir $WORK/pl_cache
done
```

If 400 is clearly better than 200 (label purity or trustworthiness by more than about 0.005), the default needs a rule
by size; send both summaries.

## 4. Across platforms

The random stream is the same on every platform, but floating-point results may differ across compilers and CPUs. Compare the
Linux coordinates of `small_full` (seed 0, one thread) with the macOS ones in
`coords_small_full.npz` of `tests/benchmark_results/core_cleanup/PL_reference/` (uwot) and of `.../PL_gate/` (the new engine,
keys `actionet_s<seed>_<2d|3d>_t1-4-14`, one array for all three thread counts since they are bitwise equal). Record the
Procrustes error and the metric differences; T2 is the expectation, not T0.

## 5. Send back

- `build_info()` of each build;
- the test summaries;
- the `summary.md` files of step 2, the timing table of step 3, and the two atlas summaries of step 3b;
- the classification of the new goldens (step 1);
- the comparison of step 4;
- any compiler warning in the new files.

# Checks still to run before P8 and PL

**Status:** run on 2026-12-29 at `cc3b34e` / `db6f3d7`; results in [PRE_P8_LINUX_RESULTS.md](PRE_P8_LINUX_RESULTS.md). Check 4
found that Lanczos was slow on small input with libgomp; fixed the same day. Check 7 passed on GitHub on 2026-12-29 and 2026-12-31. Check 10 ran on 2026-12-31 with P9. Written 2026-12-28. Tip: parent `7881320`, libactionet `2d7cf51`, `dev-core-cleanup` in both repos, plus the SPA rank
tolerance (2026-12-28, [P5_action.md](../P5_action.md), "Rank tolerance"). Run the checks on the commits that contain it; it does not affect the other checks.

P0-P7, D22, the vendored-code update and PI are implemented and merged into `dev-core-cleanup`. The last check on the Linux server
was D22 (`f3199e9` / `5b8d87c`). These changes came after it, and on Linux only CI has run them (GCC 15, OpenBLAS, 4 vCPUs, portable
flags):

| Change | Parent / libactionet | What CI cannot show |
|---|---|---|
| P6-7 audit | `59e4271` / `2080449` | The `USE_SSE` guard under a sanitizer, its cost, and the changed AVX-512 `jsd` kernel |
| Vendored code: Armadillo 15.8.1, hnswlib 0.9.0, aarand 1.1.0 | `78aecec` / `c4ca72a` | MKL |
| PI and its audit | `7881320` / `2d7cf51` | MKL, 48 threads with pthreads OpenBLAS, speed and memory on x86 |

## What, where, and what it blocks

| # | Check | Where | Blocks |
|---|---|---|---|
| 1 | Builds and suites, GCC 13 with OpenBLAS and with MKL | Linux server | P8, PL |
| 2 | `USE_SSE` guard in `hnswalg.h`: sanitizers with GCC, same graph, same speed | Linux server | P8, PL |
| 3 | AVX-512 `jsd` kernel | Linux server | P8, PL |
| 4 | Lanczos at 48 threads: no contention, same bits, time and memory | Linux server | P8 |
| 5 | Backed SVD baseline by thread count | Linux server | P8 (its "before" numbers) |
| 6 | `actionet-r` against the tip | Mac or Linux server | P8, PL |
| 7 | "OpenBLAS ACTION kernels" workflow | GitHub Actions, started by hand | P8, PL |
| 8 | SPA rank test in a `-march=native` build, to confirm the fix | Linux server | Nothing |
| 9 | MKL layer selection after an MKL-linked numpy | Linux server | Nothing; left over from P2 |
| 10 | Atlas subset profile (P0.4) | Linux server, with the atlas | P9 only |

What blocks what is a recommendation. PL depends less on this than P8 does: it needs a sound tip, but not checks 4 and 5.

**Already done, no need to repeat:**
- CI at `7881320` passes in all 9 jobs, on `core-cleanup/pi-audit` and on `dev-core-cleanup`: 1279 passed on the default engine, ctest 17/17, and 16/16
  without HDF5. The only golden xfails are the known ones: the color sign, and the CSC layout with the python engine.
- conda-forge GCC 15 is CI's toolchain, so the server does not need a `cf` build.
- The guard under AddressSanitizer on x86-64, through Rosetta (2026-12-28, Apple Clang, at the tip): clean with SSE and with AVX2.
  Without patch 3, the same test reports a heap-buffer-overflow during insertion.
- The Linux half of the library-LTO gate (P2): neutral.

## 1. Builds and suites

Same machine as before (Xeon 8581C, 24 cores / 48 threads). Builds at the tip: `openblas` (GCC 13), `mkl` (GCC 13, `mkl_rt`, Intel OpenMP) and
`native` (`./install_optimized.sh --native`, for checks 2 and 8). For comparison, `old` is D22 at `f3199e9` / `5b8d87c` with GCC 13 and OpenBLAS; reuse
that check's build if it is still in `/data/actionet_d22_check/`. Expect no compiler warnings.

In `openblas` and `mkl`:

```bash
python -c "import actionet as an; an.build_info(print_=True)"     # SHAs above, not dirty; one OpenMP runtime
pytest tests -q -m "not benchmark"
ACTIONET_BACKED_IO_ENGINE=native pytest tests/backed -q
pytest tests/core_cleanup -q -rxX
(cd src/libactionet && cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build -j && ctest --test-dir build --output-on-failure)
```

Expected: 1283 passed, 1 skipped; 9 xfails with the native engine; goldens 20 passed, 1 xfailed; ctest 17/17.

## 2. `USE_SSE` guard

Patch 3 (`vendor/patches/hnswlib/0003-prefetch-bounds.patch`) bounds the prefetches in three search loops. They are compiled only on x86, and
the patch adds a branch to each step of the hottest loop, so it needs a timing as well as a sanitizer.

```bash
cd src/libactionet
for f in "" "-mavx2 -mfma" "-march=native"; do
  for s in address thread; do
    g++ -std=c++17 -O1 -g -fsanitize=$s $f -Iinclude/extern tests/test_hnsw_insert.cpp -o /tmp/hnsw_$s -pthread \
      && /tmp/hnsw_$s > /tmp/hnsw_$s.log 2>&1; echo "[$f] $s exit $?"; grep -m3 "ERROR\|WARNING\|^ok" /tmp/hnsw_$s.log
  done
done
```

Expected: AddressSanitizer clean, all three times. ThreadSanitizer: no data race. It does report lock-order inversions, which are by
design (P6 Results, "Linux check"), so its exit code is not 0.

Graph and time, `old` against `openblas`:

```bash
python tests/core_cleanup/capture_goldens.py --dataset scale_25k --threads 1 --steps build_network --out $OUT/old --feed-from $FEED   # old
python tests/core_cleanup/capture_goldens.py --dataset scale_25k --threads 1 --steps build_network --out $OUT/new --feed-from $FEED   # openblas
python tests/core_cleanup/capture_goldens.py --classify $OUT/new $OUT/old -v
python tests/core_cleanup/perf_baseline.py --steps build_network --datasets scale_200k --threads 16,48 --trials 3 --prep-dir <the P6 check's cache>
```

`$FEED` is the P6 check's `scale_25k` capture. Expected: the graph is T0; k\*nn takes about 63 s at 16 threads and 29 s at 48, as in P6.
More than 5% slower than `old` in alternating runs means that the guard costs too much. Then pad the link lists instead of branching.

## 3. AVX-512 `jsd` kernel

`2080449` changed the integer arithmetic of every version and the CPU test for AVX-512, after the last run on such a CPU.

```bash
src/libactionet/build/tests/test_jsd_distance                          # must list sse2, avx2 and avx512, all PASS
python -c "import actionet as an; print(an.build_info()['simd'])"      # expect jsd: avx512
```

## 4. Lanczos at 48 threads

All of PI's timings are from an M4 Pro. A portable x86 build has only SSE2 for the 8-column blocks, so the speedup over IRLB is not known here.

```bash
for t in 1 8 16 48; do echo "threads $t"; OMP_NUM_THREADS=$t pytest tests/test_batch_correction_parity.py -q | tail -1; done
OMP_NUM_THREADS=48 pytest tests/test_lanczos_svd_parity.py tests/test_direct_reduction.py -q
python tests/core_cleanup/perf_baseline.py --steps reduce_kernel,batch_correction --datasets scale_25k,scale_200k --threads 4,16,48 --trials 3 \
  --prep-dir <a new cache>
```

Run the first line with `openblas` and `mkl`, and the last with `old` and `openblas`; `old` calls the variant `irlb`.

| Question | Target |
|---|---|
| Small corrections, 48 threads against 8, pthreads OpenBLAS | within about 3x (before D22: 5-9x, and about 200x before P7) |
| Plain correction / `reduce_kernel`, against `old` | not slower. D22 measured 14.7 / 11.4 s at 16 threads and 8.3 / 6.4 s at 48 (200k cells), 1.2 / 0.9 s at 48 (25k) |
| Peak memory of `reduce_kernel`, by the parent's poll | well below `old`, which holds a transposed copy (macOS, 200k: 0.3 against 6.2 GB) |

If Lanczos is slower than IRLB at some thread count, decide before P8: P8.9 and P8.15 build on the same block kernels.

## 5. Backed SVD baseline

P8.9's thread table is from the Mac. The last backed timings on Linux (P4) are from before oversampling 10, and backed Lanczos has never
been timed there. On a warm cache, two runs each:

```bash
cat > /tmp/backed_sweep.py <<'EOF'
import sys, time, anndata as ad, actionet as an
path, threads = sys.argv[1], [int(t) for t in sys.argv[2].split(",")]
for t in threads:
    for alg in ("lanczos", "halko"):
        a = ad.read_h5ad(path, backed="r")
        t0 = time.perf_counter()
        an.run_svd(a, n_components=30, algorithm=alg, seed=0, verbose=False, backed_n_threads=t)
        print(f"{t:>3} {alg:<8} {time.perf_counter() - t0:.2f} s", flush=True)
        a.file.close()
EOF
python /tmp/backed_sweep.py scale_subset_25k.h5ad 1,4,8,16,48
python /tmp/backed_sweep.py scale_subset_200k.h5ad 8,16,48
python tests/core_cleanup/perf_baseline.py --steps reduce_kernel_backed,run_actionet_backed --datasets scale_200k --threads 16,48
```

Keep the `openblas` build: it is P8's "before". Expect Lanczos to stop scaling at 8 threads.

## 6. `actionet-r`

Built last against the vendored-code tip (`c4ca72a`, macOS) and against D22 (Linux). No build against PI is recorded.

Point the `src/libactionet` submodule of a scratch clone of `actionet-r` (`bfaf1e8`) at the libactionet tip, then `R CMD INSTALL .` and run testthat. Expect no warnings
and 94 expectations passing. R still names the algorithm `"irlb"` and passes 0, which now runs Lanczos, so `reduceKernel` and `runSVD` change (T3).
`actionet-r` has no CI, so this build is the only check.

## 7. OpenBLAS ACTION workflow

It runs on pull requests only, last at `d417a8f` (P5 audit), before the Armadillo upgrade. It covers pthreads and OpenMP builds of OpenBLAS.

```bash
gh workflow run "OpenBLAS ACTION kernels" --ref dev-core-cleanup
```

## 8. SPA rank test, `-march=native`

```bash
pytest tests/test_parallel_safety.py tests/test_action_contract.py -q -k "rank"
```

Run it in the `native` build. Expect all to pass. The `[8]` case of `rank_exhaustion` failed there until the rank tolerance was added; an emulated FMA build on
the Mac confirms the rule.

## 9. MKL after an MKL-linked numpy

In an environment whose numpy links MKL (conda `defaults`), import numpy first, then actionet. `build_info()` should report the MKL layers as `not_applied`, and
the suite should pass.

## 10. Atlas subset profile

Commands: `tests/benchmark_results/core_cleanup/subset_profile_2026-11-30.md`, "Reproduce". It settles P9's priorities, which are provisional.

## Send back

`build_info()` of each build, test summaries, the classification, the timing tables, and the answers to checks 2 and 4. Record them in
`PRE_P8_LINUX_RESULTS.md` next to this file, with a summary in [RESULTS.md](../RESULTS.md), and close the pointers in the phase files.

# P6 on Linux: SIMD dispatch, parity, performance and R

P6 was developed on arm64 macOS. This check covers what could not be tested there:

1. **The AVX-512 version of the JSD kernel has never run.** SSE2 and AVX2 ran under Rosetta, as a kernel test only.
2. The new x86 code has not been compiled with GCC for x86.
3. Does a portable build recover the 1.6x that `-march=native` gave `build_network`?
4. Parity with pre-P6 on one machine, the golden tests, and `actionet-r`.

Use the machine of the P5 check (Xeon 8581C, 24 cores / 48 threads), so the numbers compare. Both repos need
`core-cleanup/p6-network` pushed, or a bundle:

```bash
git bundle create p6_parent.bundle fbc3e96..core-cleanup/p6-network
git -C src/libactionet bundle create "$PWD/p6_core.bundle" 111f7db..core-cleanup/p6-network
```

## 1. Builds

As in the P5 check: GCC 13 with OpenBLAS (`openblas`), the same with `./install_optimized.sh --native` (`native`),
conda-forge GCC 15 (`cf`), and pre-P6 at `fbc3e96` / `111f7db` with GCC 13 and OpenBLAS (`old`). Expect no compiler
warnings.

```bash
python -c "import actionet as an; print(an.build_info()['simd'])"   # expect jsd: avx512 in every P6 build
```

## 2. Tests, in each P6 build

```bash
pytest tests -q -m "not benchmark"
ACTIONET_BACKED_IO_ENGINE=native pytest tests/backed -q
pytest tests/core_cleanup -q
(cd src/libactionet && cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build -j && ctest --test-dir build --output-on-failure)
src/libactionet/build/tests/test_jsd_distance      # must list sse2, avx2 and avx512, all PASS
```

`build_network` goldens are report-only across platforms. Record the Jaccard index and weight correlation.

ThreadSanitizer, on the insertion only (no OpenMP involved):

```bash
cd src/libactionet && g++ -std=c++17 -O1 -g -fsanitize=thread -Iinclude/extern tests/test_hnsw_insert.cpp -o /tmp/tsan_insert && /tmp/tsan_insert
```

## 3. Parity with `old`, same machine

Capture `scale_25k` with both builds at 1 thread, each step fed from the old capture, and classify:

```bash
python tests/core_cleanup/capture_goldens.py --dataset scale_25k --threads 1 --out $OUT/old                       # old build
python tests/core_cleanup/capture_goldens.py --dataset scale_25k --threads 1 --out $OUT/new --feed-from $OUT/old  # openblas build
python tests/core_cleanup/capture_goldens.py --classify $OUT/new $OUT/old -v
```

Expected: `run_action`, `centrality`, `layout` and `batch_correction` T0; `diffusion` and `imputation` T1 (about 1e-15);
`build_network` T2, with Jaccard at least 0.999 and weight correlation at least 0.99999. On macOS: 0.99998 for k\*nn.

## 4. Performance

```bash
python tests/core_cleanup/perf_baseline.py --steps build_network,centrality,diffusion \
  --datasets scale_25k,scale_200k --threads 1,4,16,48 --trials 1 --prep-dir <the P5 check's cache>
```

Run it with `old`, `openblas` and `native`. Then answer:

| Question | Target |
|---|---|
| `openblas` against `old`, k\*nn, 200k cells, 16 threads | faster by more than the 1.6x that `--native` used to give |
| `openblas` against `native` | within about 10%: the portable build recovers the SIMD gain |
| Peak memory of `build_network`, 200k cells | at most 3 GB, at 48 threads too |
| `diffusion`, `centrality` | no slower than `old` at any thread count |

**Is AVX-512 worth it?** It is preferred over AVX2 without evidence. To compare, change `available_jsd_kernels()` in
`_hnsw_jensen_shannon.hpp` so that `avx512` is not added, rebuild, and time k\*nn at 1 and 16 threads. If AVX2 is faster,
make that the order and record it.

## 5. R

Rebuild `actionet-r` against the P6 core. Expect no warnings and testthat passing. Compare with the pre-P6 core: ACTION and
centrality identical, diffusion within 1e-14, networks T2 (`jsd`) or identical (`l2`, `ip`) at `thread_no = 1`.

## 6. Send back

`build_info()` of each build, test summaries, the classification table, the timing table, and the answers above. They go into
`P6_network_downstream.md`, "Results", and `RESULTS.md`.

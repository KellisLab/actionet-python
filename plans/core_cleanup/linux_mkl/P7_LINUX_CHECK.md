# P7 on Linux: threads on small input, history columns, parity and R

P7 was developed on arm64 macOS. This check covers what could not be tested there:

1. **Does P7.5 fix the thread contention?** In the P5 check, the small corrections took 65 s with 48 threads, against 0.3 s with 8.
2. **The new columns of `A` and `B` must match the macOS golden.** Before P7.2 they never did, so the items were soft. Now they are
   hard T2.
3. Parity and time against pre-P7 on one machine, and `actionet-r`.

Use the machine of the P5 and P6 checks (Xeon 8581C, 24 cores / 48 threads). Run it after the P6 check, whose build is `old`
here. Both repos need `core-cleanup/p7-batch-impute` pushed, or a bundle:

```bash
git bundle create p7_parent.bundle cc4000c..core-cleanup/p7-batch-impute
git -C src/libactionet bundle create "$PWD/p7_core.bundle" cceccb6..core-cleanup/p7-batch-impute
```

## 1. Builds

GCC 13 with OpenBLAS (`openblas`), GCC 13 with MKL (`mkl`), conda-forge GCC 15 (`cf`), and pre-P7 at `cc4000c` / `cceccb6` with GCC 13
and OpenBLAS (`old`). Expect no compiler warnings.

## 2. Tests, in each P7 build

```bash
pytest tests -q -m "not benchmark"
ACTIONET_BACKED_IO_ENGINE=native pytest tests/backed -q
pytest tests/core_cleanup -q -k "batch_correction or imputation" -rxX
(cd src/libactionet && cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build -j && ctest --test-dir build --output-on-failure)
```

If `vanilla/A` or `grouped/A` fails, record the tier and the largest difference. A flipped column means that the sign rule
(`orient_columns_` in `orthogonalization.cpp`) is close to a tie; a rotated one, that two singular values are.

## 3. Threads on small input

With `openblas` and `old`:

```bash
for t in 1 8 16 48; do
  echo "threads $t"; OMP_NUM_THREADS=$t pytest tests/test_batch_correction_parity.py -q | tail -1
done
OMP_NUM_THREADS=48 OPENBLAS_NUM_THREADS=1 pytest tests/test_batch_correction_parity.py -q | tail -1
```

| Question | Target |
|---|---|
| `openblas` at 48 threads | within about 3x of its time at 8 threads (`old`: about 200x) |
| `openblas` at 48 threads against one OpenBLAS thread | similar |

If it is still slow, sample it (`perf top`, or `py-spy dump --native`): time in `gomp_*_wait` means the OpenMP team, in `blas_thread_server` or
`sched_yield` the OpenBLAS pool. In the second case the small dense products of `RightFilteredOperator` and IRLB are next: ACTION's
inline kernels would take them out of BLAS.

## 4. Parity and time against `old`

```bash
python tests/core_cleanup/capture_goldens.py --dataset scale_25k --threads 1 --steps batch_correction,imputation --out $OUT/old --feed-from $FEED  # old build
python tests/core_cleanup/capture_goldens.py --dataset scale_25k --threads 1 --steps batch_correction,imputation --out $OUT/new --feed-from $FEED  # openblas build
python tests/core_cleanup/capture_goldens.py --classify $OUT/new $OUT/old -v
python tests/core_cleanup/perf_baseline.py --steps batch_correction,imputation --datasets scale_25k,scale_200k --threads 4,16,48 --trials 2 \
  --prep-dir <the P5 check's cache>
```

`$FEED` is a full `scale_25k` capture, for example the one of the P6 check. Expected: `imputation` T0; `batch_correction` T1 except the
new columns of `A` and `B` (T3); no step slower than `old`.

## 5. R

Rebuild `actionet-r` against the P7 core. Expect no warnings and testthat passing (94 expectations). Against the pre-P7 core, kernel
reductions are identical, and `orthogonalizeBatchEffect` agrees within 1e-12 in `S_r`, `sigma`, `U` and `B %*% t(A)`.

## 6. Send back

`build_info()` of each build, test summaries, the golden tiers of `A` and `B`, the two timing tables and the classification. They go
into `P7_batch_correction_imputation.md`, "Results", and `RESULTS.md`.

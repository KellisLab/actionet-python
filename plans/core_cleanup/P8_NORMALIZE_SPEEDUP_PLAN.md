# P8 follow-up: faster backed `normalize_anndata`

**Status (2026-12-31):** slices 1 to 3 are done; results in [RESULTS.md](RESULTS.md), "Faster backed normalization". Decided by the user:
slices 1 to 3 now, on the P8 branch. Slice 4 (gzip) is open and moved to P9.7. Sections 1 to 5 are the plan as it was approved.
**Follows:** Finding 1 of [linux_mkl/P8_LINUX_RESULTS.md](linux_mkl/P8_LINUX_RESULTS.md).
**Base:** `core-cleanup/p8-backed-ops`, parent `9cfa73a`, libactionet `f64f46b`.

**In short:**

- The slowdown of P8 is the exact `log1p` on one thread. Four builds isolate it.
- It is about 3 s of a 30 s call. Most of the rest is avoidable too: conversions of `indices`, page faults of new buffers, a read of
  `indices` for the row sums, and waiting for `fsync`.
- A prototype with bitwise identical output takes 7.5 s instead of 28-31 s (200k cells, CSR) and 9.3 s instead of 122 s (CSC).

Labels: **Verified** = measured or read in the code for this plan. **Estimated** = not measured. Machine: Xeon 8581C, 48 threads, ext4 on
NVMe. All timings ran alone on the machine, on a fresh copy of the file, warm cache unless noted, seconds.

---

## 1. Where the time goes

### Before and after P8 (Verified)

Medians of 3 alternating runs. X is uncompressed chunked CSR, float64, written as float32.

| Phase | 25k before | 25k after | 200k before | 200k after |
|---|---:|---:|---:|---:|
| Row sums (Python, h5py: reads `data` and `indices`) | 0.64 | 0.64 | 5.1 | 5.2 |
| Everything but X (`rewrite_h5ad_payload`) | 0.12 | 0.12 | 0.3 | 0.4 |
| Transform: HDF5 reads | 0.88 | 0.88 | 7.1 | 6.9 |
| **Transform: the value loop** | **0.38** | **0.71** | **3.0** | **6.0** |
| Transform: HDF5 writes | 0.44 | 0.42 | 3.4 | 3.3 |
| Transform: `fsync` | 0.38 | 0.38 | 3.3 | 3.4 |
| Transform: outside every timer (zeroed buffers, copies of `indices`) | 0.55 | 0.56 | 4.3 | 4.4 |
| Validation and reopening with `ad.read_h5ad` | 0.16 | 0.18 | 0.7 | 0.7 |
| Commit (`fsync` 0.002, `rename` 0.38, directory `fsync`) | 0.04 | 0.04 | 0.4 | 0.4 |
| **Total** | **3.6** | **3.9** | **27.4** | **30.5** |
| User / system CPU | 1.6 / 1.7 | 1.9 / 1.7 | 10.9 / 13.5 | 13.9 / 13.5 |

Totals of each run: 25k 3.63, 3.56, 3.67 -> 3.89, 3.94, 3.97; 200k 27.3, 27.4, 27.7 -> 30.2, 30.5, 31.3.

- X is never copied and then replaced: the call builds a temporary file without X, and the transform writes X into it.
- The system time is mostly page faults: 4.15 million at 200k. With reused buffers and no copies there are 0.03 million, and system time
  drops from 12-13 to 4 s.
- `indices` are converted four times to be copied unchanged: int32 to int64 in HDF5, to `uint64`, to `long long`, and back to int32.
- The commit takes 0.4 s in `rename`, which frees the old 6 GB file.

### The cause of the regression (Verified)

The logarithm was exchanged in both sources and nothing else. 25k, three alternating rounds:

| Build | Total | Value loop |
|---|---|---|
| Before P8, `log(x + 1)` | 3.70, 3.69, 3.56 | 0.42, 0.41, 0.35 |
| Before P8, `log1p` | 4.18, 3.99, 3.99 | 0.84, 0.76, 0.80 |
| After P8, `log1p` | 3.91, 4.04, 4.18 | 0.71, 0.82, 0.86 |
| After P8, `log(x + 1)` | 3.78, 3.67, 3.67 | 0.41, 0.39, 0.37 |

At 200k, after P8: total 28.9, 28.0, 28.7 with `log1p` and 24.2, 26.0, 23.3 with `log(x + 1)`; value loop 6.2-6.4 and 2.8-3.0 s. The
suspicion holds, and no measurable time is left for the HDF5 guard, the RAII readers or the rest of the P8 rework.

The stored float32 matrix has the same bits with both logarithms on both files. The slowdown bought nothing for these two outputs; float64
output does change in the last digits.

### Other inputs (Verified)

| Input | Now | Main cost |
|---|---|---|
| **CSC, 200k** | **122.6, 122.5** | Row sums: 92 s. For every chunk of 8,192 rows anndata loads the whole matrix. Peak memory 7.2 GB instead of 1.2 GB |
| CSC, 25k | 6.6, 6.4 | Row sums 2.6 s; 11.3 s with `backed_chunk_size=1000` |
| **gzip CSR, 25k** | **14.9, 15.5** | Compression on one thread: 8.2 s; reading, mostly decompression, 5.2 s |
| Dense, 4,000 x 31,728, float64 | 2.3, 2.3 (before P8 2.2, 2.2) | Zeroed buffers, value loop, conversion |
| CSR with a cold page cache, 200k | 46.1, 46.5 | Disk reads: 20.5 s in the row sums |
| `layer_added`, 25k | 5.2 | Copy of the unchanged X 1.5 s, validation and reopening 1.2 s (both P9) |

The CSC cost grows with the number of chunks times the size of the file. `create_lazy_transform` calls the same `row_sums`.

---

## 2. Options

All prototyped in a copy of the source, except where noted. "Gain" is at 200k CSR, 48 threads, each step on top of the ones above it.

| # | Option | Result, total | Tier | Risk | Size |
|---|---|---|---|---|---|
| | Now | 28.9, 28.0, 28.7 | | | |
| A | Value loop on the thread team | 22.2, 23.8, 22.2 | T0 | Low | Small |
| B | Reused buffers, not zeroed, huge pages | 20.4, 21.1, 21.3 | T0 | Low | Small |
| C | Copy `indices` at their stored width, with the check for negative values | 13.9, 14.5, 14.2 | T0 | Low | Small |
| D | Row sums that read each stored value once | 10.3, 10.0, 10.3 | T0 | Low | About 60 lines of Python |
| E | Convert to float32 on the team | 9.9, 9.9, 9.9 | T0 | Medium: must follow HDF5's rule beyond `FLT_MAX` | Small |
| F | Whole chunks past HDF5's chunk cache | 9.5, 9.1, 9.3 | T0 | Low | Small |
| G | Start the writeback early instead of stopping for `fsync` | **7.5, 7.6, 7.4** | T0 | Low; Linux only | Small. **Decision 1** |
| H | Compress gzip chunks on the team | 25k gzip: 12.1, 11.3 -> **3.6, 3.4** | T0 | Medium: zlib becomes a direct dependency | Medium. **Decision 3** |
| I | Read ahead on a second thread | No gain (25k: 1.0-1.1 with and without) | T0 | - | Left out |
| J | Go back to `log(x + 1)` | 24.2, 26.0, 23.3 | **T3** | Undoes an approved decision | Not recommended |
| K | Sum the rows inside the transform, one pass over the file | About 1 s less (Estimated) | T0 only for whole numbers, else T3 | High | Left out |

Every step has three runs in alternation with others of its series. A also skips zeroing, so part of B's gain is in A. A to D used buffers of
128 MB, E to G of 64 MB.

What the prototype of A-G gives elsewhere (Verified; the output bits were compared and are equal, except in the cold and the 1 and 8 thread
runs at 200k and the small file, which were only timed; 1 and 8 threads are one run each):

| Input | Now | A-G |
|---|---|---|
| CSR, 25k | 3.9-4.2 | 1.0-1.1 |
| CSR, 200k, 1 / 8 / 48 threads | - / - / 28.0-28.9 | 13.6 / 7.9 / 7.5 |
| CSR, 200k, cold cache | 46.1, 46.5 | 24.0, 23.7 |
| CSC, 200k | 122.6, 122.5 | 9.5, 9.2 |
| CSR, float32 file, 25k | 3.5, 3.4 | 0.8, 0.7 |
| CSR, contiguous, 25k | 3.0, 3.6 | 0.8, 0.9 |
| Dense, 4,000 x 31,728 (A, B, E, G) | 2.3, 2.4 | 0.9, 0.9 |
| Small file, 300,000 nonzeros (A-C) | 0.057 | 0.055 |
| Peak memory of the process, 200k CSR / CSC | 1.16 / 7.2 GB | 0.38 / 0.33 GB |

- **Why it stops at about 7.5 s.** The transform then takes 4.8 s for 4.2 GB of output, and this disk writes about 0.88 GB/s (`dd` with
  `fsync`). More work on the CPU side would not show here.
- **Threads.** 8 threads reach nearly the time of 48. With 48 the call uses 43 s of user CPU, mostly libgomp threads waiting between
  blocks; with 8 it uses 12 s. Buffers below 64 MB make this worse (28 s at 25k with 4 MB, 6 s with 64 MB).
- **Bits checked:** float32 and float64 output, pseudocount 0.5, log base 2, no log, `layer_added`, CSR and CSC, 1 to 48 threads; NaN,
  infinities, values around `FLT_MAX`, denormals; compressed chunks byte for byte. `tests/backed` passes on the prototype of
  A, B, C, E, F and G with the native engine (895 passed, 2 skipped, 9 xfailed). D has its own check: 84 cases, 0 differ.

---

## 3. Recommendation

Do A to G in three slices, H as a fourth if decision 3 says so. Expected at 200k, 48 threads: CSR 28-31 -> about 7.5 s, CSC 122 -> about
9.5 s, about 10 s and 12 s without G.

### Slice 1: row sums (parent repo, T0)

`MatrixSource.row_sums` in `src/actionet/io/matrix_source.py`: a fast path for a whole backed sparse matrix (no view, no `row_indices`, no
`col_indices`). Everything else keeps the present code.

- **CSR:** read `data` only, whole rows, into one reused buffer of about 16 MB, and sum with `np.add.reduceat` in scipy's result type
  (float32 stays float32, integers become int64). This is what `scipy.sparse.csr_matrix.sum(axis=1)` does.
- **CSC:** one pass over `data` and `indices` with `np.add.at` into one accumulator of that type. Row indices out of range are left out
  of the sum, as today: the transform then raises its own error.
- Not `BackedSparseMatrixOperator::rowStats`: it adds from left to right, scipy adds pairwise. On values that are not whole numbers a
  left-to-right sum differed from the present one in 2,005 of 3,000 rows (last digits), which would change the stored matrix.

Serves both engines, `create_lazy_transform` and the sums in `tools/aggregate.py`, whose results must stay bitwise the same too.

### Slice 2: the native transform (libactionet, T0)

`transform_compressed`, `transform_dense` and `transform_value` in `src/io/backed_h5ad/h5ad_matrix_io.cpp`.

- **Value loop** through `parallel_for_safe`, in blocks of 32,768 values, below 65,536 values on the calling thread. One thread or the
  whole team, never a part of it. No HDF5 call and no guard inside.
  - CSR: find the first row of a block with `upper_bound`, then go row by row.
  - CSC: check the whole batch first and throw after the region: a negative index wins over one out of bounds, with today's messages. The
    prototype threw from the loop, so which error came first depended on the threads.
- **Buffers:** `BlockBuffer` with `detail::reserve_buffer`, allocated once. A batch counts all its buffers (8 bytes per value, 4 for the
  float32 copy, 4 or 8 for CSC indices) within the smaller of 64 MB and `max_buffer_bytes`. Today the copy of `indices` takes about 200 MB
  of a 128 MB budget.
- **`indices`:** if the stored type is the output type (int32, the usual case), read, check for negatives and write without conversion.
  Other types keep the present path. The CSC transform reads int32 as int32.
- **float32 output:** convert on the team and write in the file's type. The conversion follows HDF5: a value beyond `FLT_MAX` becomes
  infinite, also one that a C cast would round down to `FLT_MAX`.
- **Chunks:** round a batch down to whole chunks. For unfiltered chunked datasets open source and output with a chunk cache of 0 bytes and
  create the output with `H5D_FILL_TIME_NEVER`. (HDF5 should otherwise use the cache for new chunks; the prototype did not test it without.)
  The fill time is a creation property of the dataset; no stored value depends on it. Filtered datasets keep the cache.
- Not reused: `decode_block`. It sums duplicates and rejects indices the transform accepts today, so it would change stored matrices. No
  `ReadAhead` (option I).
- Interrupts stay as they are: the transform has no cancellation point today, and the Python part can be interrupted.
- Put the helpers in a private header next to `block_decode.hpp`, so that P9 can use them for the transfer functions.

### Slice 3: writeback (libactionet, T0, decision 1)

Today every 512 MB of `data` the transform stops for an `fsync`. Instead, on Linux: after each write start the writeback with
`sync_file_range(SYNC_FILE_RANGE_WRITE)`; every 256 MB wait for the window before the last one and drop it from the page cache. So at most
two windows are dirty, as much as today. (The prototype used windows of 512 MB.) The copy of `indices` takes part, which it does not today.

- **Unchanged:** the final `fsync` in C++, the `fsync`, the check of the source and the atomic `rename` in `RewriteTransaction`, and the
  temporary file. Nothing is published before it is on disk.
- If the system is not Linux or does not support the call (`ENOSYS`, `EINVAL`, `ESPIPE`), the present `fsync` every 512 MB stays.
- **Write errors must stop the call** (added in review). Every other error of `sync_file_range` and every failed `fsync` is raised, and the
  temporary file is removed. The prototype ignores the return values, and so does the present code: `flush_and_fsync_file` returns `false`
  and no caller looks at it (Verified by reading). Linux reports a failed write once; after that, the `fsync` that `RewriteTransaction` does on
  a newly opened file can succeed, and a damaged file would replace the original (from the kernel's documented behavior, not tested).
  - Let `flush_and_fsync_file` tell "no descriptor or not supported" from "failed". Its callers in `transfer_compressed` and `transfer_dense`
    (subset, persist) have the same gap; the same small change closes it there.
  - Do this part even if decision 1 is no.

### Slice 4: gzip (libactionet, T0, decision 3)

For a pipeline of exactly one deflate filter, compress whole chunks with `compress2` on the team, with the level and the output bound of
HDF5's filter, and write them with `H5Dwrite_chunk` under one guard. An incompressible chunk is stored raw with the filter mask set, as
HDF5 does. All 6,144 compressed chunks of the 25k file were the same bytes. Other pipelines (shuffle, lzf, zstd) keep the present path.
Decompression on the team is left to P9.7: reading takes 3.0 of the 3.5 s left at 25k.

### Tests

| Test | Where |
|---|---|
| Row sums: bitwise the present result for float64, float32, integers, unsigned; CSR, CSC; empty rows, duplicates, tiny buffers | `tests/backed/test_infrastructure.py` |
| CSC row sums never load the matrix (peak memory, or a guard on `to_memory`) | `tests/backed/test_memory_regression.py` |
| Stored bytes against a serial reference: CSR, CSC, dense; float32, float64; pseudocount 1 and 0.5, base 2, no log; 1, 2 and all threads; a batch of one value, one chunk, all | `tests/backed/test_normalize_native.py` (new) |
| float32 conversion against HDF5's: NaN, infinities, around `FLT_MAX`, denormals | `src/libactionet/tests/test_h5ad_matrix_io.cpp` |
| Errors: negative, out of bounds, both in one batch, for every thread count; no file replaced, no temporary file left | both |
| A failing `fsync` or `sync_file_range` (injected) raises, the original file is untouched, no temporary file is left | C++ and `test_normalize_native.py` |
| `layer_added` keeps the hard link; chunked, contiguous, gzip and gzip with shuffle keep their layout | `test_normalize_native.py` |
| Slice 4: compressed chunks equal HDF5's, incompressible and last partial chunk | C++ |

Then the suites of `P8_IMPLEMENTATION_PLAN.md`, "After every slice", and the reference hashes.

### Benchmarks

`tests/benchmark_backed_normalize.py` (new, from `prof.py` of the prototype): time per phase, alternating old and new builds, 3 rounds. 25k
and 200k; CSR, CSC, gzip, dense; 1, 8 and 48 threads; warm, and cold once. Results in `RESULTS.md`.

### Acceptance

- Every stored array is bitwise what the present build writes. Same errors.
- 200k, 48 threads, warm: CSR at most 8.5 s with slice 3 and 11 s without; CSC at most 11 s. 25k CSR at most 1.3 s.
- One thread is faster than today (13.6 s in the prototype). A small file is not slower.
- Peak memory at 200k at most 0.45 GB, CSR and CSC.

### Documentation

`DECISIONS.md` in both repos: the persisted transform runs on the team (replaces "not done"), the writeback rule, the fill time. Close
Finding 1.

---

## 4. Decisions for the user

| # | Decision | Recommendation |
|---|---|---|
| 1 | Replace the `fsync` stops during the transform by early writeback (slice 3). Saves about 2 s at 200k. The final `fsync` still comes before the `rename`, and write errors are raised, which they are not today | Yes |
| 2 | Do this now on the P8 branch, or in P9, which is deferred to the end of the program | Now: slices 1 to 3 are small and undo a P8 regression |
| 3 | Compress gzip chunks on the team here (slice 4), or in P9.7. It makes zlib a direct build dependency; HDF5 already needs it | Here if gzip files are common in your work, else P9.7 |

Nothing here needs a T3 approval. Dropping the **final** `fsync` is not proposed: it costs under 1 s once the writeback starts early, and it
is what makes a replaced file safe after a power failure.

### Overlap with P9

| P9 item | Here | Stays in P9 |
|---|---|---|
| P9.6 native row and column statistics | `row_sums` of whole sparse matrices | Other sums, counts, views. They have the same CSC problem |
| P9.7 copies without decoding, parallel gzip | `indices` of the transform; slice 4 | `H5Ocopy`, parallel decompression, subset and copy |
| P9.8 `fsync` pacing, chunk cache, fill time, buffers | For the transform; helpers to share | `transfer_compressed`, `transfer_dense` |
| P9.1, P9.2, P9.5 validation, reopening, copying X | Nothing | 0.7 of the 7.5 s left at 200k; 2.7 of the 3.3 s left with `layer_added` at 25k |
| P9.10 split of `h5ad_matrix_io.cpp` | Nothing | Do it after this |

`transform_matrix` has one caller, `normalize_anndata`. Subset, persist and checkpoint use the transfer functions and do not change.

### Left out

- **The python engine's own path.** It gains slice 1 only. At 25k it takes 1.9-2.1 s, half of the native engine's time today, because it
  overwrites X in place without a temporary file and without `fsync`, so a crash damages the file. It computes in float32 and stores
  different bits. Its CSC path is P9.9.
- **A thread count argument.** The transform follows `OMP_NUM_THREADS`.
- **Reads and writes outside HDF5,** in parallel: the disk is the limit already.

---

## 5. Not verified

- macOS, MKL builds, LLVM and Intel OpenMP, builds with `-march=native` (where the compiler may fuse a multiplication and an addition
  differently in the new loop; the bitwise test must run there too), HDF5 newer than 1.10.10, one libhdf5 shared with h5py.
- Slice 3 with windows of 256 MB. Network storage, where `sync_file_range` and `fsync` behave differently, and files larger than 200k cells.
- Slices 2 to 4 at 200k for dense and gzip files, dense files with chunks, and `layer_added` at 200k.
- The slices as final code: the prototype has switches in the environment, does not have the error order of slice 2, and has the row sums in
  the benchmark script. Reading CSC indices as int32 was not prototyped (it reads int64).
- The split of system time by cause comes from page fault counts and the steps above, not from a kernel profile (`perf` is not permitted here).

- The loss of a write error in the present code: read in the source, not reproduced.

**Review (2026-12-31):** the tables of section 1 and the 200k steps match the raw data. A separate script (`verify/bits.py`) compared all 35
stored datasets of the 25k file between the present build and the prototype of A, B, C, E, F and G: equal, for float32 and float64 output.

**Raw data:** `/data/actionet_p8_check/scratch/normalize_plan/`. `prof.py` (one call, time per phase), `patch_proto.py` (the prototype,
applied to `src_proto`), `mkvariant.sh` (builds), `edges.py` and `rowsum_bits.py` (bit checks), `run200*.sh`; results in `out/`, tables with
`python table.py out/<file>.jsonl`: `phase25`, `phase200` (section 1), `isolate25`, `proto200`, `steps200`, `csc_cold200`, `fixtures*`,
`options25`, `threads25`. `PROTO` bits: 1 A, 2 B, 4 C, 8 E, 16 F, 32 G, 64 I, 128 H; `rs=data` is D.

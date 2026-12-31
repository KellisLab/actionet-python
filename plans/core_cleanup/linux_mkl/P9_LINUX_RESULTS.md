# P9 Linux check: results (2026-12-31)

Instructions: [P9_LINUX_CHECK.md](P9_LINUX_CHECK.md). P9 at `296f4c3` / `150e4ab`, base at `cebc305` / `eed8a96`, both built from clean clones. The read-ahead of Finding 1 and the
removal of three rules for HDF5 versions came after the check (libactionet `38b9d99` and the commit that adds this file), and their tests are listed in Finding 1.
Machine: Xeon 8581C, 24 cores / 48 threads, 203 GB; `/data` is ext4 on a Google Hyperdisk Balanced volume (1.3 GB/s for large direct reads and writes). Everything here is Verified on it.
Raw results, logs and scripts: `/data/actionet_p9_check/` (`results/`, `work/`).

**Outcome:** no defect in P9. Stored values are the same as before, also for a matrix with 5.4 billion nonzeros, and every operation is faster than in the base. Two things came up, both settled:

1. **Files that are not in the page cache were read at a tenth to a quarter of the speed of the disk** (Finding 1). Older than P9. Solved after the check: the native readers now ask the disk ahead on Linux, and a cold 50% subset of the atlas takes 97 instead of 438 s (53 s warm).
2. **Keeping an uncompressed matrix in memory makes the filter 3 times as fast here** (Finding 2). On the Mac it saved 0-13%. Not done: the user decided to keep reading such files from disk.

## Checks

| Check | GCC 13.3, OpenBLAS, pip | Clang 18.1, LLVM OpenMP, pip | conda-forge: GCC 16.2, one HDF5 2.3.1 |
|---|---|---|---|
| Compiler warnings (extension, C++ tests) | 0 | 0 | 0 |
| Python, default engine | 2740 passed, 6 skipped, 1 xfailed | the same | 2730 passed, 8 skipped, 1 xfailed |
| `tests/backed`, `tests/test_subset_anndata.py`, native / python engine | 1821 passed, 5 skipped, 0 xfailed on each | the same | 1820 passed, 6 skipped, 0 xfailed on each |
| 30 s HDF5 stress test | 4 passed | not run | 4 passed |
| C++ | 23/23; 17/17 without HDF5 | 23/23 | 22/23: `jsd_distance` (Finding 3) |

- The xfail is the color sign of the goldens (report only, as in P7 and P8). The backed suites have none.
- conda-forge skips the static plots (`lets_plot` is not installed) and the LZF test (one HDF5 library knows the filter).
- The two pip builds load two HDF5 libraries: 2.0.0 of h5py and 1.10.10 of the system.
- **`actionet-r`** `bfaf1e8` against the P9 core: 0 warnings, 94 of 94 expectations.

## Stored output

| Comparison, base against P9 | Result |
|---|---|
| Native transfers: 11 small files and `scale_subset_25k`; 1, 2, 8 and 48 threads; budgets of 64 kB, 4 MB and 128 MB | 0 differences in values and layout |
| Whole objects | No `values  differ` for `X`, `raw`, `obs`, `var` or `obsm`. Two normalized layers of layers differ (intended), and string indices are plain strings where the base wrote nullable ones. The layout of other elements differs as described in [RESULTS.md](../RESULTS.md) |
| P9 with GCC, Clang and conda-forge | The same differences from the base, so the same stored bits |
| Backed products, `reference_products.py`, 1 and 8 threads | 2,112 hashes, 0 differ |
| **Atlas, 99.9% of the rows:** `data`, `indices` and `indptr` of `X`, 5,438,385,258 nonzeros (more than 2^31) | 0 differences |

`reference_products.py` needs the same number of CPUs for both runs. Products of dense files go through OpenBLAS, whose last digits depend on its threads: the base differs from itself in 60 hashes
between 6 and 8 CPUs.

## A file system with clones

XFS with reflinks in a loop device. The `FICLONE` path works: `tests/backed` passes on it with all engines (1823 passed, 3 skipped), and nothing is skipped for "no clones".

| One `obs` column, 200k cells, 6.2 GB | Seconds (3 runs) |
|---|---|
| Clone | 0.25-0.27 |
| Complete file | 7.6-7.9 |

## Times at 200k cells (ext4)

`scale_subset_200k`, uncompressed CSR, warm cache, whole call. 48 threads: best of 2. 8 threads: one run.

| Operation | Base, 48 | P9, 48 | Base, 8 | P9, 8 | Peak memory, base -> P9 |
|---|---:|---:|---:|---:|---|
| Subset, 50% of the rows, to a new file | 6.4 | 3.0 | 7.3 | 3.2 | 0.40 -> 0.41 GB |
| The same in place | - | 3.6 | - | 3.6 | - -> 0.41 |
| 99.9% of the rows | 11.6 | 6.3 | 14.5 | 6.2 | 0.45 -> 0.43 |
| 50% of the rows, 1% twice | 9.1 | 3.5 | 9.6 | 3.5 | 0.40 -> 0.41 |
| 50% of the rows, shuffled | 17.6 | 4.0 | 18.9 | 4.1 | 0.45 -> 0.43 |
| 50% of the columns | 19.6 | 3.8 | 21.9 | 3.7 | 0.53 -> 0.39 |
| 50% of the rows, with an unsaved column | 37.6 | 3.5 | 41.6 | 3.6 | 0.46 -> 0.41 |
| 50% of the rows, with a large `obsp` | 8.2 | 4.3 | 8.6 | 4.5 | 1.40 -> 1.76 |
| Save one `obs` column | 12.8 | 6.1 | 22.1 | 6.2 | 0.44 -> 0.29 |
| The same with a large `obsp` | 18.7 | 7.3 | 19.3 | 8.2 | 2.07 -> 1.26 |
| `checkpoint_backed(compact=True)` | 43.1 | 6.2 | - | 7.7 | 0.49 -> 0.29 |
| `normalize_anndata` | 7.3 | 6.4 | - | - | 0.38 -> 0.36 |
| `normalize_anndata(layer_added=...)` | 31.6 | 22.1 | - | 22.9 | 8.8 -> 4.5 (the layer in memory) |
| `compute_filter_masks`, 6 passes | 36.6 | 10.9 | - | 10.4 | 0.39 -> 0.53 |
| `compute_filter_masks`, `scale_subset_25k` as CSC | 135.5 | 1.5 | - | - | 1.09 -> 0.49 |

- Subsets of the base wrote to a new file, P9's in place, which adds 0.3 s for the removal of the old file. The masks of the filter are the same.
- The checkpoint, normalization and filter rows come from a script of their own (`work/ops.py`, `work/extra.py`); the profiler of the base does not have these cases. One 8-thread run of the profiler took 48 s
  for `normalize_anndata(layer_added=...)`, two later runs 22.9 and 23.1 s.
- **Saves run at the speed of the disk.** `X` (6.2 GB) is copied raw in 5.5 s, 1.1 GB/s, with 0 bytes decoded.
- **Final `fsync`:** 0.6-0.7 s after 3 GB and 1.8-2.9 s after 6 GB; the base waited 2.4 and 4.8-7.0 s. The pacing leaves little to wait for.
- **8 threads are as fast as 48.** The disk is the limit.

## Atlas

`adata_agg_ALL_fil.h5ad`: 1,484,428 x 28,852, 5.44e9 nonzeros, 88 GB, of it 65 GB `X` (int64 values) and 22 GB `obsm` and `obsp`. 48 threads, one run each, warm cache unless noted. The file was only
read; its size and modification time are unchanged.

| Operation | Base | P9 | Of it `X` | Peak memory, base -> P9 |
|---|---:|---:|---:|---|
| Subset, 50% of the rows | 115 | 53 | 30 | 30 -> 36 GB |
| 99.9% of the rows | 246 | 108-110 | 59 | 44 -> 55 |
| 50% of the rows, 1% twice | - | 52 | 30 | - -> 36 |
| 50% of the rows, shuffled | - | 60 | 38 | - -> 36 |
| 50% of the columns | 307 | 71 | 33 | 44 -> 44 |
| 50% of the rows, with an unsaved column | - | 52 | 31 | - -> 36 |
| 50% of the rows, of a view, in place | - | 73 | 31 | - -> 36 |
| Save one `obs` column | 285 | 143 | 90 | 44 -> 23 |
| `checkpoint_backed(compact=True)` | - | 158 | 99 | - -> 23 |
| `normalize_anndata(layer_added=...)` | - | 413 | 105 | - -> 110 |
| `compute_filter_masks`, 5 passes | - | 98 | - | - -> 23 |
| **50% of the rows, cold cache** | - | **438** | 413 | - -> 36 |

- **The original claim of P9 holds at this scale:** almost half of a subset is work besides `X`, unlike at 200k cells. For 50% of the rows that is 23 s: 11 s select values in memory (one thread), 4 s write them and 6 s
  close the file.
- A save spends 26 s comparing `obsm` and `obsp` with the file, then copies them raw.
- **Memory:** a subset holds the old and the new `obsm` and `obsp` for a moment, up to 11 GB more than the base. A save needs half of what it did.
- `normalize_anndata(layer_added=...)` peaks at 110 GB: SciPy needs 64-bit indices for more than 2^31 nonzeros, and the layer is loaded into memory. 198 of its 413 s read that layer back (Finding 1).
- The rollout record (393 s for a 99.9% subset, 66 s of it `X`) cannot be explained exactly: it is from another atlas file and an unknown cache state. The base took 246 s here with a warm cache.

## Finding 1: cold files were read slowly (older than P9; solved)

HDF5 reads one chunk of 100-250 kB after the other, and each request waits for the one before. During the atlas subset the disk had 2 requests of 96 kB in flight, 0.8 ms each: about 125 MB/s of the 1.3 GB/s it
can deliver. A local SSD answers much faster, so the Mac did not show it. Files that were just written are cold too: the writers drop their output from the page cache.

**Now** the native readers ask the disk for the next batch or block before HDF5 reads it (user decision; `src/libactionet/context/DECISIONS.md`, "Readers tell the disk what they will read next"). Seconds, whole call, P9
without and with it; the atlas was run once per case:

| Cold cache | Without | With | Peak memory, without -> with | Note |
|---|---:|---:|---|---|
| Subset, 50% of the rows, 200k cells | 40.1, 41.2 | 7.1, 7.2 | 0.40 -> 0.40 GB | |
| The same, 8 threads | 41.0 | 7.2 | 0.40 -> 0.40 | |
| 50% of the rows, shuffled | 133.2 | 10.6, 10.8 | 0.41 -> 0.42 | |
| 50% of the columns | 25.3, 27.2 | 8.6, 8.8 | 0.39 -> 0.39 | |
| Copy of `X` | 26.9, 28.7 | 11.4, 13.5 | 0.28 -> 0.28 | |
| `compute_filter_masks`, 6 passes | 32.8, 33.1 | 17.2, 17.8 | 0.53 -> 0.53 | Only the first pass is cold |
| The same, 8 threads | 32.7 | 15.9 | 0.53 -> 0.53 | |
| `normalize_anndata(layer_added=...)`, warm input | 22.2, 22.8 | 15.6, 16.1 | 4.50 -> 4.52 | Of it, reading the new layer back: 12.5, 12.9 -> 6.1, 6.3 |
| Atlas: 50% of the rows | 438 | 97 | 36.2 -> 36.2 | |
| Atlas: 50% of the rows, shuffled | - | 114 | - -> 36.2 | |
| Atlas: `compute_filter_masks` | 357 | 167 | 22.9 -> 22.9 | Same masks; 98 with a warm file |
| Atlas: `normalize_anndata(layer_added=...)`, warm input | 413 | 352 | 110.4 -> 110.4 | Reading the layer back: 198 -> 120. The rest of that is work of h5py and SciPy on one thread |

- **Warm files:** no change. `compute_filter_masks` 10.7-11.3 and 10.8-11.5 s, 50% of the rows 3.3-3.4 and 3.3-3.5 s, 50% of the columns 3.5-3.6 s in both (3 runs each, alternating). The peak memory of the process is the same, warm or cold (peak RSS; the page cache, which the kernel frees on demand, is not in it).
  Atlas, 50% of the rows: 53.0 and 53.5 s without, 53.7 and 54.0 s with it; finding 366,000 chunks takes 0.4 s. (One earlier run took 70 s, right after a cold run and without a check that the file was cached
  completely. It did not repeat.)
- **Stored output and products:** 0 differences, values and layout, between P9 without and with it: 16,809 hashes with GCC, Clang and conda-forge, 17,992 with `scale_subset_25k` read cold, 1,404 for 1, 2, 8 and 48 threads
  and three budgets, and 2,112 products. Three transfers of the 200k file, cold with it and warm without: 0 of 0.9 billion values differ.
- **Tests** with the change:

  | | GCC | Clang | conda-forge |
  |---|---|---|---|
  | Compiler warnings | 0 | 0 | 0 |
  | Python, default engine | 2774 passed, 6 skipped, 1 xfailed | the same | 2764 passed, 8 skipped, 1 xfailed |
  | `tests/backed`, `tests/test_subset_anndata.py`, native / python engine | 1855 passed, 5 skipped on each | the same | 1854 passed, 6 skipped on each |
  | 30 s HDF5 stress test, both variants | 2 passed | 2 passed | 2 passed |
  | C++ | 24/24 (below); 17/17 without HDF5 | 24/24 | 23/24: `jsd_distance` (Finding 3) |

  `actionet-r`: 0 warnings, 94 of 94. Not repeated: the suites on XFS.

  After three rules for HDF5 versions were removed ([RESULTS.md](../RESULTS.md), "P9", "Linux check"), with one new Python test: GCC 2775 / 1856 / 1856 passed, conda-forge 2765 / 1855 / 1855, 0 failures; C++ as in the table. Clang: C++ only.
- **A test that depends on the load of the machine** (older than this change): `block_decode`, "a cancelled decode", failed once while four test runs shared the CPUs. With 30 runs at a time on 6 CPUs it fails in the
  build without the change (93 of 150) and with it (82 of 150); alone it passes. Only one thread looks for a cancellation, and under overload the others can finish first.

- **Found by the suites and fixed:** the first version crashed when it copied a matrix without stored values. `tests/backed/test_matrix_read_ahead.py` now covers empty matrices in every transfer.
- **Not covered:** the values of single genes that are read one by one, content that AnnData reads itself (`obsm`, `obsp` when a file is opened), macOS, and network file systems (not tested).

## Finding 2: a filter that keeps the matrix in memory (not done: user, 2026-12-31)

200k cells, uncompressed, 6 passes, seconds (2 runs); `resident="auto"` forced for the uncompressed file:

| | Streamed (P9) | In memory |
|---|---:|---:|
| 48 threads, warm | 10.8-11.1 | 3.6-3.8 |
| 8 threads, warm | 10.6-10.7 | 5.0-5.1 |
| 48 threads, cold | 32.0-35.6 | 24.7-28.9 |
| Peak memory | 0.53 GB | 6.5 GB |

A streamed pass takes 1.7 s because HDF5 reads on one thread; a pass in memory runs on the team. `compute_filter_masks` streams uncompressed files because this saved only 0-13% on the Mac. The budget of
`"auto"` (25% of the memory limit) would allow it here for 200k cells, but not for the atlas.

## Finding 3: `test_jsd_distance` with GCC 16 (older than P9)

The AVX-512 kernel misses its rounding bound at dimension 1000 (4.24e-6, 1 check). The base fails in the same way with this compiler; GCC 13 and Clang 18 pass. P8 saw the same with `-march=native`
([P8_LINUX_RESULTS.md](P8_LINUX_RESULTS.md), Finding 3).

## Acceptance

| Criterion of the spec | State on Linux |
|---|---|
| No rewrite loses an edit or a deletion | Met: the tests pass on ext4 and XFS |
| X transfer at 200k: 1.0 s for rows, 1.3 s for columns, 2.2 s shuffled | **Not comparable:** 3.0, 3.1 and 3.4 s. The targets are for the Mac's disk; writing 3.1 GB takes 2.4 s here |
| A subset with a pending column takes as long as one without | Met: 3.5 and 3.6 s; atlas 52 and 53 s |
| Work besides `X` in the 13 GB file: 0.9 s | Not run: the file is not on this server. Atlas: 23 s for 22 GB of such content |
| Save of one `obs` column: 2.0 s with a copy, 0.3 s with a clone; nothing decoded | Clone met: 0.26 s. Copy: 6.1 s, the speed of the disk. 0 bytes decoded in both |
| `compute_filter_masks`: at most half the time, the same masks | Met: 30% at 200k, 1% for CSC |
| Duplicates at most 1.1x, shuffled rows at most 2.3x of ordered ones | Met: 1.0x and 1.1x |
| No eager load in validation or reopening | Met: 0 calls of `ad.read_h5ad` in 60 profiled runs, atlas included |
| Backed tests pass on all engines | Met, in three builds |

## Not run

- Network file systems, Btrfs, and compressed files of this size.
- The base on the atlas for the cases marked "-". Its profiler cannot read the file (`obs/_index` is a nullable string there), so `work/atlas2.py` timed four operations.
- Repeated atlas runs, apart from the 99.9% subset.

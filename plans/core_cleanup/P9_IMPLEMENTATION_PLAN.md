# P9 implementation plan: backed subset, read and persist

**Status (2026-12-31):** approved by the user, with all six decisions as recommended. Slices A to F are done and merged into `dev-core-cleanup` in both repos (2026-12-31).
Results: [RESULTS.md](RESULTS.md), "P9". The Linux check with the atlas passes ([linux_mkl/P9_LINUX_RESULTS.md](linux_mkl/P9_LINUX_RESULTS.md)). The filter keeps reading uncompressed files from disk (user decision). Cold files were read slowly; on Linux the native readers
now ask the disk ahead (user decision). The user decided that the Python engine and layers in memory
round once, as the native engine does ("Where the work stops", 4).
What came after the Linux check was built and tested on macOS on 2026-12-31 ([RESULTS.md](RESULTS.md), "P9", "macOS after the Linux check").
An audit after completion found one more defect (saves stopped by a shuffle filter in `uns`) and smaller ones; they are fixed, and anndata 0.14 is supported (user decision; [RESULTS.md](RESULTS.md), "Audit after P9").
**Open:** nothing in this phase. The merge into `dev` needs approval.
**Deviations:** slice A is one commit, not three. The filter keeps a matrix in memory only if it is compressed. Normalization of CSC under the Python engine now keeps its orientation, so the
two orientation tests need no exception (D13).
**Spec:** [P9_backed_subset_read_persist.md](P9_backed_subset_read_persist.md), reviewed on 2026-12-31. This file gives the order of work, the commits,
the gates and the points where the work stops for the user. The spec holds the evidence and the details of each item.
**Base:** `dev-core-cleanup` at `cebc305`, libactionet `eed8a96`.

The review found that in-place rewrites silently lose edits of the user. That comes first (slice A). The native transfer, the persist and the filter follow, in the
order of measured cost.

## Rules

- Topic branch `core-cleanup/p9-backed-subset` in both repos. No push, and no merge into `dev-core-cleanup`, without the user's approval.
- C++ changes go into the submodule. A slice with C++ is one libactionet commit and one parent commit that bumps the pointer. Slice A has three parent commits.
- The safety boundaries of the spec hold in every commit: atomic publication, exact dtypes, order and duplicates of selectors, one HDF5 call at a time.
- A result outside its tier stops the slice.
- Tests and benchmarks write to a scratch folder. The files in `data/` are only read.

## Decisions (confirmed by the user, 2026-12-31)

| # | Decision | Chosen | Used in |
|---|---|---|---|
| 1 | A rewrite stores the object as it is in memory. Deleted keys disappear from the file, and the auto-persist setting is no longer stored in it | Yes. Side effect: content that another program adds to the open file is dropped at the next rewrite, where today it is merged | A |
| 2 | Persist through a clone of the file where the file system has clones (APFS, XFS with reflinks, Btrfs). Each persist leaves some unused space; a full copy removes it before it exceeds 10% of the file | Yes. It does not help on ext4 (the Linux server): there a persist still copies X once (twice as fast as today on the Mac; not measured on the server) | C |
| 3 | D4: vendor the LZF filter | No. None of the 6 real files at hand is compressed, and raw copies need no filter | E |
| 4 | Leave out: lazy opening of non-X content (P9.3, approved as T3 item 5), an output-compression option and parallel gzip (P9.7) | Yes. Lazy opening needs `xarray` and `dask`, and no rewrite loads non-X content after slice A. The other two have no user so far | - |
| 5 | Row sums of the filter in double, from left to right | Yes (T1). Exact for counts, so the same cells pass. Other values can differ in the last digit, which matters only at a threshold | D |
| 6 | Start without the atlas profile, and run it in the closing checks | Yes. No slice depends on it; it can still move priorities within E and F | closing |

## Step 0: setup

1. Create the topic branches and build the base. Environments: the present one (anndata 0.13.4), the oldest supported (0.12.10), and the newest 0.13.
2. Write `tests/backed/reference_rewrites.py` (`--write`, `--compare`, as `reference_products.py`). For every dataset of an output it stores dtype, shape,
   chunks, filters, attributes and the SHA-256 of the values. Run it on the base build.
   - Files: CSR, CSC and dense; float32, float64 and int64 values; 32 and 64-bit indices; gzip, contiguous, and chunks above 32 MB; empty rows; duplicate
     indices; `raw`; `scale_subset_25k`.
   - Selectors: ordered, reversed, shuffled, duplicates, empty, and the same for columns.
   - Operations: subset (new file, in place, from a view), compaction, normalization with and without `layer_added`, decompression.
3. Write the table "Rewrites lose edits" of the spec as tests, `tests/backed/test_rewrite_keeps_edits.py`, as strict xfails. Slices A and E remove the marks.
4. Extend `tests/core_cleanup/profile_backed_subset.py`: `compute_filter_masks`, a persist on a file with large `obsm` and `obsp`, and `packing_seconds` without the
   writes inside it. Record the "before" numbers.

## Slices

### A. Rewrites keep the user's edits (P9.0, P9.1, P9.2) - parent only

**A1. The paths that lose edits.**
- `run_rewrite` in `rewrite.py`: release the handle, write the matrices (callback), write the rest from memory, validate, commit, attach the new handle. If
  anything fails, the object keeps its content and gets its old handle back.
- `normalize_anndata`, `decompress_backed_storage` and the in-place subset use it. The `_flush_pending` calls go.
- `backed_adapter.py`: keep the object for rewrites with the same shape, `_init_as_actual` with the slots from memory for a new shape.

**A2. Persist and checkpoint.**
- Both use `run_rewrite`. Deletions reach the file; an unchanged array is copied and not written again; compression and shared datasets stay.
- The auto-persist setting moves out of `uns`. It is kept per object, and a view asks its parent. The key is dropped from files that have it.
- `_flush_pending`, `_DirtyTracker` and `append_to_anndata` go when nothing calls them; their tests move to `run_rewrite`.
- Stale results: `run_action(return_c_matrices=False)` and the batch correction (`tools/batch_correction.py:422`) delete old keys **before** they persist, so one rewrite is enough.

**A3. Validation from metadata.** `_h5ad_validate.py` at all five sites, with the deep mode.

Tests: the edits table for every rewrite, auto-persist on and off, all three engines and anndata versions; the object against a fresh read of the
file, slot by slot, after a round trip of the values; a write that fails halfway (object and file unchanged, no temporary file left); a counter
on `ad.read_h5ad` (0 calls in rewrites); corrupted files for the validator.

**Gate:** X, `raw` and file-backed layers equal the reference of step 0.2. The other content differs only as the spec says (edits, deletions, compression kept).

Exit: `DECISIONS.md` entry "A rewrite stores the object as it is in memory"; `docs/api/io.md` and `docs/api/action.md`. **Stop:** A repairs data loss, so ask whether to merge it on its own.

### B. Native transfer (P9.8, P9.11) - submodule

Start from the prototype (`p9_prototype/`, in the history of this branch), which has only float64 values, 32-bit indices, ordered columns and unfiltered chunks. Work:
- One loop for CSR and CSC in place of the present paths, for every dtype and selector. Duplicate and reordered columns use a list per column.
- Filtered sources keep a chunk cache, sized so that a batch decompresses each chunk once.
- Checks that the prototype lacks: index bounds, offsets, overflow, short reads. `cancellation_point()` per batch.
- `transfer_dense`: the same handles, chunk-aligned batches and pacer. No new design; dense files are rare.
- `WritebackPacer` in both. The final `fsync` stays.
- The timers, and the cost per read call in the choice between gathering and scanning (follow-up 4.10).

Tests: `test_h5ad_matrix_io` for all dtypes, and shuffled selectors with duplicates; 1, 2 and all threads; batch budgets from one row up; a row larger than the
budget; Ctrl-C; the build without HDF5; peak memory within the budget.

**Gate:** all of step 0.2 unchanged (T0), for every thread count and budget. Times: the acceptance list of the spec. gzip and contiguous files must not get slower.

### C. Copies without decoding, and cheap persist (P9.5, P9.7) - both repos

- `copy_matrix`: raw chunks if dtype, chunks and filters stay the same; otherwise the present copy. One guard per batch, paced, interruptible. Contiguous
  datasets are copied as ranges.
- Clone path (decision 2): `clonefile` through `ctypes`, `FICLONE` through `fcntl`. `clonefile` needs a target that does not exist, so `RewriteTransaction` gets a way to create its
  temporary file as a clone. Unused space = file size minus the storage of all datasets.
- Stats of a persist: path taken (clone or copy), bytes copied raw, bytes decoded, unused bytes.

Tests: every case of `test_checkpoint.py` and of slice A on both paths (a switch for tests forces the copy); a failing clone call takes the copy path; many persists in a row
stay under the limit; a killed process leaves the old file intact; file mode and owner stay.

**Gate:** both paths give the same content. Times: the spec's persist targets.

Exit: `DECISIONS.md` ("Native H5AD backed-I/O boundary": identity copies, clone path and its limit).

### D. Filter (P9.6) - both repos

- `filter_stats(row_mask, col_mask)` on the sparse operator, as a visitor of `for_each_block`: row sums, row counts, column counts. The result does not depend on
  threads or block size; sums of CSC blocks are added in column order.
- `_compute_filter_stats` uses it for sparse matrices in the file. Dense files, matrices in memory, files with duplicate indices and the `python` engine
  keep the present path, which is also the reference for the tests.
- The operator stays open over the iterations, with `resident="auto"`.

Tests: the same masks and counts as the present path for CSR, CSC, views, stored zeros, integer and float values, all thresholds, and 0 cells left; equal
results at 1 and all threads; reads per pass (1 for CSC).

**Gate:** the same masks on every fixture and on `scale_subset_50k`. The speed was only estimated. **Stop** if a filter at 50k takes more than half of today's 3.3 s.

### E. Edges and visible fallback (P9.4, P9.9) - parent only

- In-place filter of a view: one rewrite with the composed selectors, and the parent is refreshed.
- Dense fallback: sorted unique rows, then the requested order (D13). The two orientation tests expect CSR under `python`; the 3 `python_engine_gap` marks go.
- `X=None` in subset, persist and checkpoint.
- `auto`: one warning per file and reason when the Python engine is used, and `engine_used` in the stats. Forced `native` counts and logs what the Python writer still does (D16).
- Retry on `BackedFileLockError` around native inspection and transfer.
- `ACTIONET_SCRATCH_DIR` for files that are never published.
- Find out why normalization differs between the engines in the last digits (P0.1). Record the cause; a change of values goes to the user.

**Gate:** no xfail is left in the backed suites, on all three engines.

### F. Structure (P9.10) - submodule

Split `h5ad_matrix_io.cpp` into inspection, transfer, transform and commit. No change of behavior: step 0.2 unchanged, times within noise. Mark follow-ups 4.1, 4.4 and 4.10, and add the note on
the Python engine.

## After every slice

```bash
pip install -e ".[dev]" -v
pytest tests -q -m "not benchmark"
ACTIONET_BACKED_IO_ENGINE=native pytest tests/backed tests/test_subset_anndata.py -q
ACTIONET_BACKED_IO_ENGINE=python pytest tests/backed tests/test_subset_anndata.py -q
pytest tests/core_cleanup -q
(cd src/libactionet && cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build -j && ctest --test-dir build --output-on-failure)
python tests/backed/reference_rewrites.py --compare REFERENCE.json   # written in step 0 on the same machine
python tests/backed/reference_products.py --compare REFERENCE.json   # slices B to D and F
```

Plus the profiler cases that the slice changes, and a section in `RESULTS.md` with Verified and Reported labels.

## At the end

- **Linux server** (done on 2026-12-31: `linux_mkl/P9_LINUX_RESULTS.md`): suites with GCC and Clang, pip and conda environments, ext4 (no clones), and the profiler at 200k.
- **Atlas profile** (check 10; done on 2026-12-31, same file): `ACTIONET_ATLAS_H5AD=/data/tau_project/tmp/adata_agg_ALL_fil.h5ad`. The spec's acceptance is confirmed there, except the times
  that depend on the disk.
- Docs: both `DECISIONS.md` files, `docs/api/io.md`, `src/libactionet/docs/backed_io_chunking_api.md`, the follow-ups file, `X_decisions_docs_r_coordination.md`, `README.md`, the
  spec's status (done). Delete `p9_prototype/` (done).

## Where the work stops for the user

1. Before slice A: approval of this plan and decisions 1 to 6.
2. After slice A: whether to merge it on its own.
3. Any gate that fails; in slice D also the speed.
4. Slice E: if the difference between the engines means that stored values must change.
5. Before any push or merge.

## What to expect

macOS laptop, warm cache. Measured with prototypes, except where marked as an estimate.

| | Today | After P9 |
|---|---:|---:|
| Edits before a normalization | Lost | Kept (slice A) |
| X transfer at 200k: 50% of the rows, in order | 1.6 s | 0.8 s |
| The same, shuffled | 5.4 s | 1.8 s |
| 50% of the columns | 5.9 s | 1.0 s |
| Subset with one unsaved column, 200k | 5.0 s | about 1.1 s (estimate) |
| Persist one `obs` column, 200k: copy / clone | 3.1 s | 1.5 s / 0.13 s |
| Persist one `obs` column, 13 GB file: copy / clone | 10.2 s | about 3 s / 1 s (estimate) |
| Filter masks, 50k cells, CSR | 3.3 s | under 1.6 s (estimate) |

On ext4 only the "copy" numbers apply, at the speed of that disk.

## Not in this phase

- Decisions 3 and 4: LZF, lazy opening, the compression option, parallel gzip.
- Retiring the Python engine: non-X content still needs it.
- The 512 MB steps of `fsync` on macOS in the normalization of P8: a plain `fsync` costs about nothing there.
- PL, the GPU backend, and the merge into `dev`.

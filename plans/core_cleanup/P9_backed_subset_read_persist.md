# P9 - Backed subset, read and persist (the "subsetting is extremely slow" fix)

**Status (2026-12-31):** reviewed against the code after P8 ("Review", below); implemented and checked on macOS, results in [RESULTS.md](RESULTS.md), "P9". Checked on Linux
with the atlas ([linux_mkl/P9_LINUX_RESULTS.md](linux_mkl/P9_LINUX_RESULTS.md)), and once more on macOS for the changes made after that. Order of work, gates and decisions:
[P9_IMPLEMENTATION_PLAN.md](P9_IMPLEMENTATION_PLAN.md). P1.11 is done. The atlas run of P0.4
([linux_mkl/PRE_P8_LINUX_CHECK.md](linux_mkl/PRE_P8_LINUX_CHECK.md), check 10) was part of the closing checks of P9.

**Repos:** mostly the parent (Python I/O layer). The submodule gets the native H5AD transfer and
HDF5 tuning.
**Depends on:**
- P0.4: the subset profiling protocol (run locally; the atlas ran in the closing checks, 2026-12-31);
- P1.11: deferred persist in `run_actionet`.
- P2.8 (single libhdf5) helps P9.4, but is not required.

**Unblocks:** later retirement of the Python engine for non-X content (not in this program).
**Suggested topic branch:** `core-cleanup/p9-backed-subset`, in both repos.

## Review (2026-12-31)

Checked at `cebc305` (libactionet `eed8a96`). Measured on macOS (arm64, 14 CPUs, APFS, warm cache), mostly single runs. The file is
`scale_subset_200k.h5ad` unless another is named. The P0.4 cases give the same times as on 2026-11-30, so P8 changed nothing here.

**1. Rewrites lose edits of the user (new, P9.0).** Reproduced on small files, with default settings unless noted:

| Case | Result |
|---|---|
| `adata.obs["x"] = ...` or `adata.obsm["x"] = ...`, then `normalize_anndata` or `decompress_backed_storage` | The edit is gone, from the object and the file |
| The same with auto-persist off and one computed result pending, then `subset_anndata` or `normalize_anndata` | The same; changed values in existing columns are reset too |
| `del adata.obsm["x"]`, `del adata.obs["x"]` or `adata.uns.pop("x")`, then any persist or `checkpoint_backed` | The key comes back, in the object too |
| `set_auto_persist(adata, False)`, `checkpoint_backed`, then the file opened in a new session | The setting was stored in the file. Results of the new session are not written, without a message |
| A persist of one `obs` column of a gzip file | `obs`, `obsm` and `obsp` are stored uncompressed afterwards; `X` keeps gzip |
| A persist after `normalize_anndata(layer_added=...)` | `indices` are no longer shared with `X`: 1,048 -> 1,319 MB at 25k cells |
| In-place subset of a view | Two rewrites; the parent keeps the shape after the first (P9.9, confirmed) |
| `X=None` | Persist and subset raise `KeyError` (P9.9, confirmed) |

**2. Premises that do not hold:**

| Item | It says | Found |
|---|---|---|
| P9.5 | `H5Ocopy` makes persist cheap, and a persist "no longer pays for a full X copy" | `H5Ocopy` still copies all of X: 3.1 -> 1.5 s. Only a clone of the file (APFS, XFS, Btrfs) avoids it: 0.13 s. The Linux server has ext4, without clones |
| P9.5 | `omit_paths` is to be added | It exists (`checkpoint.py:183`); only normalization passes it |
| P9.5 | The dirty tracker has to record deletions | Not needed if the object in memory is what a rewrite stores (P9.0) |
| P9.8 | The minor-index map is hashed and slow | It is a vector of vectors, and not slower than a flat one on one thread. The time goes to per-value buffer checks and appends, and to `indices` converted to 64 bits. One thread needs about 3.6 s for 50% of the columns, the team 0.3 s |
| P9.8 | `indptr` is read twice | Fixed by P8 |
| P9.8 | `fsync` pacing is the cost of row subsets | On macOS a plain `fsync` of 6 GB costs about nothing; the prototype syncs in 0.01 s. `packing_seconds` also contains the writes and syncs called inside it |
| P9.11 | Read in file order, scatter into the output, with bounded memory | The output would then be written in random order. The real causes are the 64-bit path for `indices` and HDF5's chunk cache, which loads a whole chunk for each row |
| P9.3 | `read_lazy` is a candidate | It needs `xarray`, which actionet does not depend on |
| P9.2 | Needs `_init_as_actual` | Only if the shape changes. Otherwise reopening the file handle is enough, and the object keeps its arrays |
| P9.4, D4 | LZF inputs may be common | None of the 6 real files in `data/` is compressed |

**3. Prototype of the transfer (P9.8, P9.11)** (`p9_prototype/`, removed after slice B). One loop for every selector: batches of 64 MB, `indices` kept as int32, values packed on the team, no
chunk cache, whole chunks written. Seconds for the X transfer; every stored value equals today's:

| Selection | Today | Prototype |
|---|---:|---:|
| 50% of the rows, in order | 1.57 | 0.85 |
| The same with 1% duplicates | 3.05 | 0.82 |
| 50% of the rows, shuffled | 5.45 | 1.78 |
| 50% of the columns | 5.92 | 1.05 |
| 99.9% of the rows | 2.60 | 1.74 |

**4. Filtering was never profiled, and it costs more than the subset (P9.6).** `compute_filter_masks` at 50k cells needs 5 passes of 0.5 to 0.7 s; one pass
over the values takes 0.2 s. On a CSC file every chunk of rows loads the whole matrix, so the time grows with the square of the number
of cells: 0.6 s per pass at 6,790 cells, against 0.05 s in memory.

**5. Real non-X content** (`adata_agg_Scn4b_OX_fil_post_lazy.h5ad`, 13 GB with 3.7 GB of `obsm` and `obsp`): a persist of one `obs` column takes 10.2 s and 8.0 GB
of memory. A 50% row subset takes 3.7 s, 1.65 times its transfer: over the 1.5 of this phase, unlike in P0.4.

## What P8 did, and what is left (2026-12-31)

P8 rewrote the read and write path of backed **normalization** ([RESULTS.md](RESULTS.md), "Faster backed normalization"). Subset, copy and
persist still run the old code, except for the error reporting.

| Item | Done in P8 | Left |
|---|---|---|
| P9.6 row statistics | `MatrixSource.row_sums` of whole sparse matrices: one pass, CSC included | `col_sums`, nonzero counts, subsets of rows and columns, views. The general path loads **a backed CSC matrix once per chunk of rows** (the row sums took 91 of 122 s at 200k that way) |
| P9.6 handle | - | One cached dataset handle; contiguous reads in iterative filtering; one shared branch |
| P9.7 | - | All of it: copies without decoding, the compression option, parallel gzip (a prototype normalized the 25k gzip file in 3.5 s instead of 11-12 s and wrote the same bytes) |
| P9.8 `fsync` pacing | `WritebackPacer` in normalization: early writeback on Linux | Use it in `transfer_compressed` and `transfer_dense`. The planned variable `ACTIONET_H5AD_FSYNC_BYTES` is probably not needed then |
| P9.8 chunk cache, fill time | In normalization. A source dataset has to be closed and reopened, or HDF5 keeps its old cache | In the transfers |
| P9.8 pack loop | In normalization (`persist_blocks.hpp`): reused buffers, unconverted `indices`, value loop on the team. `indptr` is read once everywhere | The loop of the transfers |
| Failed writes | A failed `fsync` or writeback is raised by every native writer; it was ignored. Since the audit (2026-12-31) also a failed write when a dataset or the destination file is closed | The same check of the Python writers (`checkpoint.py`, `anndata_io.py`) |
| Layers | Compute functions and `normalize_anndata` use the layers that AnnData holds in memory (audit, 2026-12-31; `context/DECISIONS.md`, "Layers of a backed AnnData are read from memory") | P9.3: lazy layers must keep `MatrixSource.reads_file` right |
| P9.4 locks | `BackedFileLockError` (P8.5) | Its use around native inspect and transfer |
| P9.1, P9.2, P9.3, P9.5, P9.9, P9.10, P9.11 | - | All of it. P9.1 and P9.2: validation and reopening take 0.7 of the 7.1 s of a normalization at 200k. P9.5 also covers the copy of X with `layer_added` |

References to `h5ad_matrix_io.cpp`, `matrix_source.py`, `normalize.py`, `checkpoint.py` and `preprocessing/io.py` were updated in the review. Do P9.10
(the split of `h5ad_matrix_io.cpp`) last.

## Diagnosis (from the subset audit; corrected by P0.4 and the review)

The native X transfer is not the bottleneck: about 1 GB/s on the atlas, 65.66 s for a 99.9% selection.
The time goes to everything around it:

1. **Non-X elements are loaded eagerly, 2-5 times per subset.**
   - anndata's backed mode loads `obs`, `var`, `obsm`, `varm`, `obsp`, `varp`, `uns` and `layers` into
     memory on every `ad.read_h5ad(..., backed=...)`.
   - Subset calls it for validation (`subset.py:1110`) and again for the reopen (`subset.py:1196-1197`,
     going through `backed_adapter.py:107` / `subset.py:1272`).
2. **Every persist is a full-file rewrite.**
   - `anndata_io.append_to_anndata` (`anndata_io.py:620-678`) runs `rewrite_h5ad_payload(source, temp)`,
     copying **every** payload including X, then rewrites the touched elements, then validates with
     `ad.read_h5ad(temp, backed='r')`.
   - `_flush_pending` runs before subsets (`subset.py:733, 1147, 1243, 1319`; `normalize.py:386`;
     `preprocessing/io.py:153`), adding a full rewrite before each subset.
3. **The Python writer handles non-X content.**
4. **Filtering reads selected rows with fancy indexing**, which becomes per-row h5py reads
   (`matrix_source.py:347`, `self.matrix[rows, :]`).
5. **Silent fallback to the Python engine.** `native_h5ad.py:71-89`: in `auto` mode, any inspection
   error or unsupported layout returns `None` with no message.
6. **Single-threaded compression, no raw-chunk or object copies.** The transfers do not use the chunk cache and
   fill time settings that P8 added for normalization.

## P0.4 findings (local, 2026-11-30; atlas: 2026-12-31, linux_mkl/P9_LINUX_RESULTS.md)

Source: `tests/benchmark_results/core_cleanup/subset_profile_2026-11-30.md`. The inputs were
`scale_subset_200k.h5ad` (6.2 GB, X-only, uncompressed CSR), the same file with an atlas-ratio `obsp`
added, and `test_adata_post.h5ad`. The machine was a macOS arm64 laptop with NVMe and a warm cache.
Timings are provisional, because test suites ran at the same time.

- **The opening claim above is contradicted locally.** The native X transfer plus its fsync is about
  91% of subset wall time on the 200k file (77% transfer, 14% fsync). Validation, reopen and the
  Python non-X writer are together about 8%, or 26% with the atlas-ratio `obsp`. Subset wall time
  is already 1.05x to 1.43x the native transfer, inside this phase's 1.5x target.
- **Persist and pending flushes are the largest avoidable cost (item 2, confirmed).**
  - Persisting one `obs` column takes 3.10 s, 81% of which is copying X. That is more than a 99.9%
    subset (2.81 s).
  - A single pending column makes the next 50% subset 3.0x slower (1.77 s to 5.31 s), because
    `_flush_pending` rewrites the whole source first.
- **Unordered selectors are slow in the native path (new).** Shuffled rows make the native transfer
  3.7x slower (96.6k read spans instead of 5.2k), and 1% duplicate rows make it 2.1x slower. Column
  order has no effect. See P9.11.
- **Column subsets are CPU-bound in the pack loop** (at least 3.8 of 6.18 s for a 50% column subset),
  which supports the minor-index remap work in P9.8. Row subsets are bound by fsync and I/O.
- **Engine check:** two libhdf5 copies are loaded (h5py's bundled 2.0.0 and Homebrew 2.3.0 for
  `_core`). Native decode can't read LZF, which h5py can, so an LZF-compressed X falls back silently
  under `auto`; this is evidence for P9.4 and D4. `HDF5_USE_FILE_LOCKING=FALSE` has no effect.
- **The atlas gap isn't explained.** The rollout record has 393 s end to end against 65.66 s native
  (about 6x), while local runs predict about 1.4x. Candidates: fsync speed on `/data`, cold reads of
  non-X content, atlas `obsm`/`layers` sizes, and memory pressure from the in-memory `obsp`. Run the
  atlas commands in the profile report before finalizing P9's priorities.
- **P0.3 found Python-engine correctness gaps.** See P9.9 for the dense selector bug and for CSC inputs
  rewritten as CSR.

**Provisional priority (from P0.4; replaced by the order in [P9_IMPLEMENTATION_PLAN.md](P9_IMPLEMENTATION_PLAN.md)):**
1. C, cheap persist (P9.5), including no `_flush_pending` rewrite before a subset.
2. E, native: file-order reads for unordered selectors (P9.11), the pack loop (P9.8, for column
   subsets), and fsync pacing (P9.8).
3. A and B, validation, reopen and fallback visibility (P9.1, P9.2, P9.4). They are cheap and touch
   different files from C, so they can run in parallel; the local gain is at most 14%.
4. D, then F.

## Safety boundaries (must be preserved; `plans/NATIVE_HDF5_BACKED_IO_CLEANUP_FOLLOWUPS.md` section 6, and `DECISIONS.md` "Native H5AD backed-I/O boundary")

- **Atomic publication through `RewriteTransaction`.** The temp file must be on the same filesystem
  as the destination; a configurable scratch directory must never be used for published temp files.
- **Exact dtypes; ordered and duplicate selectors; no `hid_t` crossing into Python; no concurrent
  HDF5 calls** (P8.4 guard).
- `ACTIONET_BACKED_IO_ENGINE=auto|native|python` semantics. `native` raises
  `NativeCapabilityError` instead of falling back.

## File ownership

The letters are those of P0.4. The implementation plan regroups them.

| Slice | Files |
|---|---|
| A (validation + reopen) | new `src/actionet/io/_h5ad_validate.py`, `src/actionet/io/subset.py` (validation and reopen blocks only), `src/actionet/io/checkpoint.py` (`:319` block), `src/actionet/preprocessing/io.py` (`:197` block), `src/actionet/io/anndata_io.py` (`:671` block), `src/actionet/preprocessing/normalize.py` (`:459` block), `src/actionet/io/persist.py` (`_refresh_backed_handle`), `src/actionet/io/backed_adapter.py` |
| B (fallback visibility) | `src/actionet/io/native_h5ad.py`, `src/actionet/io/checkpoint.py` (`:218-238` block) |
| C (persist) | `src/actionet/io/anndata_io.py` (`append_to_anndata`), `src/actionet/io/persist.py` (`_flush_pending`, the dirty tracker), `src/actionet/io/checkpoint.py` (`rewrite_h5ad_payload`), `src/actionet/io/rewrite.py` (the `run_rewrite` helper) |
| D (filter read path) | `src/actionet/io/matrix_source.py`, `src/actionet/preprocessing/filter.py`, `src/actionet/io/subset.py` (backed branch dedupe) |
| E (native) | `src/libactionet/src/io/backed_h5ad/h5ad_matrix_io.cpp`, `src/libactionet/include/io/backed_h5ad/h5ad_matrix_io.hpp`, `src/libactionet/src/io/backed_h5ad/_h5_utils.hpp` (coordinate with P8 slice B), `src/actionet/bindings/wp_io.cpp` (native I/O entries only) |
| F (correctness edges) | `src/actionet/preprocessing/filter.py` (view in-place path), `src/actionet/io/subset.py` (dense fallback, `X=None`), `src/actionet/decomposition/kernel.py` / `svd.py` (`_maybe_decompress_backed_path` scratch dir only) |

**Order:** [P9_IMPLEMENTATION_PLAN.md](P9_IMPLEMENTATION_PLAN.md).

---

## P9.0 A rewrite stores the object as it is in memory (correctness; added in the review)

**Evidence (Verified):** table 1 of the review. Causes:
- Normalization, decompression and `_flush_pending` copy the non-X content of the **file** (plus the dirty keys), then `reopen` replaces the
  content of the object by it. `_include_all_inmemory_annotations` protects only `persist_updates` and `checkpoint_backed`.
- `append_to_anndata` adds and replaces keys, but never deletes one.
- `set_auto_persist` keeps its flag in `uns`, which is written like any other key.

**Change:**
1. **One contract for every in-place rewrite** (persist, checkpoint, compaction, normalization, decompression, subset): X and other matrices that live in the file
   come from the file. Everything else is written from the object in memory. A key that is not in the object is not in the new file.
   Exceptions: `raw` stays unless it was removed from the object, and unknown top-level objects are copied.
   - Arrays and sparse matrices (`obsm`, `varm`, `obsp`, `varp`, `layers`) are compared with the file byte by byte, in pieces, as
     `_layer_structure_matches_file` does (bytes, because NaN differs from itself). Unchanged ones keep their stored form: they are copied raw. The comparison is cheap: 0.37 s for
     the 3.7 GB of the 13 GB file (warm cache).
   - `obs`, `var` and `uns` are always written.
2. **The object is not reloaded** (P9.2).
3. **The auto-persist setting belongs to the object.** Keep it beside the object, not in `uns`; do not write it; ignore and drop the key in files that have it.
4. **An element that is written over a stored one keeps its compression** (`dataset_kwargs` of `anndata.io.write_elem`). New elements stay
   uncompressed.
5. **Datasets shared by hard links stay shared** in a copy: keep a map from the address of a source dataset to its path in the output.

This makes `_flush_pending` and the dirty tracker unnecessary.

**Tests:** for every rewrite, with auto-persist on and off, and for each edit (new column, changed value, new key, array changed in place, deleted column,
deleted `obsm` and `uns` key): the object keeps the edit, and equals a fresh read of the file.

## P9.1 Metadata-only validation (T0)

**Evidence (Verified):** five sites validate a freshly written temp file by opening it with
`ad.read_h5ad(path, backed="r")`, which loads every non-X element eagerly:
- `src/actionet/io/subset.py:1110`
- `src/actionet/io/checkpoint.py:321`
- `src/actionet/preprocessing/io.py:199`
- `src/actionet/io/anndata_io.py:671`
- `src/actionet/preprocessing/normalize.py:464`

**Change:** add `validate_h5ad_structure(path, *, deep=False)` in `src/actionet/io/_h5ad_validate.py`.
It opens with h5py and reads **only attributes, index lengths and dataset shapes**:
- root `encoding-type` / `encoding-version`;
- `obs` and `var` dataframe encoding, `_index` length, column-order attribute, and that every listed
  column exists with the right length;
- for X, `layers`, `obsm`, `varm`, `obsp` and `varp`: encoding, shape against `n_obs`/`n_vars`, and for
  sparse groups `_core.h5ad_validate_matrix` (indptr length and endpoints; a full monotonic check only
  when `deep=True`);
- `uns`: encoding attributes present, walked recursively without reading arrays.

`deep=True`, or the environment variable `ACTIONET_H5AD_DEEP_VALIDATE=1`, keeps the old
`ad.read_h5ad` check for debugging. Replace all five sites.

**Tests:**
- new `tests/backed/test_h5ad_validate.py`: valid files pass; files corrupted per check fail with a
  precise message (wrong `_index` length, missing column, bad indptr, shape mismatch);
- every existing backed test passes, and the full-read assertions in the tests still open outputs with
  `ad.read_h5ad` to catch anndata incompatibilities.

## P9.2 No full reopen after a rewrite (T0)

**Evidence (Verified):**
- `subset.py:1196-1197` (`adapter.reopen(mode=original_mode)`, which calls
  `ad.read_h5ad(self.filename, backed=...)` at `backed_adapter.py:107`), `subset.py:1272` and
  `persist.py:209-214` all reopen through anndata, eagerly loading every non-X element that is
  already in memory.

**Change** (both parts tried with anndata 0.13.4, with `raw` present):
- **Same shape** (persist, checkpoint, compaction, normalization, decompression): close the file handle, replace the file, open the handle
  (`BackedAnnDataAdapter.restore_file_handle`). The object keeps its slots and arrays. Load only what the operation wrote and the object does not
  have, such as the layer of `layer_added`. Slots that hold a handle into the file get a new one.
- **New shape** (subset): `_init_as_actual` with the slots that were just written, and `raw` as `init_from_reopened` passes it.
- Both go into `backed_adapter.py`. The supported range is anndata 0.12.10 to below 0.14 (`pyproject.toml`): test the oldest and the newest.

**Tests:**
- after an in-place subset or persist, every slot equals what a fresh `ad.read_h5ad` returns
  (key-by-key comparison);
- a timing assertion is recorded, not enforced.

## P9.3 Lazy non-X backed open (left out: user, 2026-12-31)

**Review (2026-12-31):** `anndata.experimental.read_lazy` raises `ImportError` without `xarray`, and lazy arrays need `dask`; actionet depends on neither. After
P9.1 and P9.2 no rewrite loads non-X content again. What is left is the `ad.read_h5ad(..., backed=...)` of the user, which actionet does not
control. Left out by decision 4 of the implementation plan; the text below is the design from before the review.

**Goal:** internal open paths, and optionally the public API, should not materialize `obsm`, `obsp`,
`layers` and so on when only X or `obs` is needed.

**Spike (required, about 1 day):** find a mechanism that works with anndata 0.13.4. Candidates:
- `anndata.experimental.read_lazy` / `read_elem_lazy`, giving dask- or xarray-backed slots;
- a custom lazy mapping that loads on first access;
- internal-only opens that read only `obs`/`var` plus the X handle, for code paths whose AnnData never
  reaches the user.

Write the findings into this file's Results section.

**Change (after the spike):**
- Internal paths use the lazy or minimal open wherever the object doesn't escape.
- Public: `actionet.io.read_backed(path, mode="r+", lazy=False)`, where `lazy=True` returns lazy slots.
  This is T3, because the slot types change, so it is opt-in. The decision record notes it.

**Docs:** a `DECISIONS.md` entry ("lazy non-X backed open").

## P9.4 Visible fallback and handle retry (T0)

**Evidence:**
- (Verified) `native_h5ad.py:71-89` returns `None` (Python engine) silently in `auto` mode on any
  inspection exception or unsupported layout.
- (Verified) The same pattern in `checkpoint.py:218-240` and `normalize.py:399-425`.
- (Reported) LZF and plugin filters registered by h5py are invisible to a separate native libhdf5, so
  those files always fall back.
- (Reported) A live AnnData handle can block the native open (locking).

**Change:**
- In `auto` mode, a fallback emits one `logger.warning` per (path, reason) with the reason. The
  per-call stats or profile record `engine_used` and `fallback_reason`.
- Around native inspect and transfer: flush and release the AnnData handle, retry on
  `BackedFileLockError` (P8.5), and reopen afterwards. Reuse the protocol in `operator.py`.
- Filters:
  - document that a single shared libhdf5 (P2.8) makes h5py-registered filters visible natively;
  - optionally vendor h5py's BSD-licensed LZF filter and register it in native code when it's absent.

  **Decision point (D4):** do not vendor LZF. None of the real files at hand is compressed, and raw copies (P9.7) need no filter.

**Tests:** `tests/backed/test_native_h5ad_control.py`: an unsupported layout in `auto` warns once and
records the reason; `native` still raises `NativeCapabilityError`.

## P9.5 Cheap persist (T0; replace-not-merge is a correctness fix)

**Evidence (Verified):**
- `anndata_io.py:620-678`: every persist copies the full file (`rewrite_h5ad_payload`, including X and
  every layer), then rewrites the touched elements, then validates eagerly.
- `obs` and `var` columns are **merged** into the file's frame (`:631-643`), so columns deleted in
  memory survive on disk.
- Mapping keys are only added or replaced, never deleted (`:645-655`).
- `_flush_pending` runs before subsets (sites listed in the diagnosis).

**Change:**
1. Pass `omit_paths` (it exists) for everything that is written from memory, so no element is copied and then replaced.
2. **Copy path** (every file system): copy X and other file-backed matrices raw (P9.7) and write the rest from memory, once. The cost is a copy of X at
   the speed of the disk.
3. **Clone path** (APFS, XFS with reflinks, Btrfs): clone the file to the temporary path (`clonefile`, `FICLONE`), change the clone, sync, replace. It is as atomic
   as a copy, and only what P9.0 does not find unchanged is written.
   - Each replaced element leaves unused space in the file (16 MB for `obs` at 200k). Take the copy path, which leaves none, once that would exceed 10% of the
     file.
   - If the clone call is not supported, take the copy path without a message.
4. **Replace semantics:** P9.0. This lets P5.8 and P7.4 remove stale keys on backed objects.
   - From P5.8: `run_action(return_c_matrices=False)` on a backed object leaves the `C_stacked` and `C_merged` of an
     earlier run in the file, because the writer cannot delete keys. Delete them once it can, and update the
     `run_action` notes and `docs/api/action.md`.
5. **No `_flush_pending` before subsets.** `_write_filtered_backed` already takes every slot from memory, so the calls can simply go.
6. Extract the shared `run_rewrite(adapter, payload_fn)` helper (follow-up 4.1) in
   `src/actionet/io/rewrite.py`, beside `RewriteTransaction`. Subset, persist, checkpoint, normalize and `preprocessing/io` all use
   it. It wraps `RewriteTransaction`, validation (P9.1), the reopen (P9.2) and the stats.

**Tests:**
- `tests/backed/test_persist_preserves_inmemory.py` and `tests/backed/test_checkpoint.py` pass;
- new: a deleted `obs` column or `obsm` key is gone after persist;
- persisting one `obsm` key copies X raw (assert through stats: zero decoded bytes for X); the clone path writes only the changed elements;
- subsets with pending annotations produce outputs with the annotations, and the source file is
  unchanged.

## P9.6 Filter read path (T0)

**Update (2026-12-31):** row sums of whole sparse matrices are done (P8). They must keep scipy's order of additions: a native
replacement that adds from left to right changes the normalized matrix.

**Evidence:**
- (Verified) `matrix_source.py:347` `iter_selected_row_chunks` does `self.matrix[rows, :]` with
  fancy row indices on backed data, which anndata and h5py turn into per-row reads (Reported).
- (Reported) A new `CSRDataset` is created on each `matrix` access.
- (Reported) No native single-pass stats for CSC or views.
- (Reported) Duplicated backed branches in `subset_anndata` and `apply_filter`.

**Change:**
- **One native pass per iteration.** A new function takes a mask of rows and one of columns, and returns row sums, row counts and column counts. It is a visitor
  of `BackedSparseMatrixOperator::for_each_block` (P8), so it runs on the team, reads ahead and works for CSR and CSC. Dense files keep the
  present path.
- **Resident mode** (P8.11): with `"auto"`, passes 2 and later read nothing if the matrix fits the budget. Implemented for compressed files only: for others it
  saves up to 13% and takes 11 times the memory.
- **Counts** include stored zeros, as `getnnz` does. Exception: `for_each_block` merges duplicate indices, so a file with duplicates (not canonical) would get
  other counts. Such files keep the present path; the operator reports them (`blocks_canonicalized`).
- **Sums** are added in double, from left to right. For count matrices that is exact, so the
  masks are the same. Other values can differ in the last digit, which matters only at a threshold (T1; decision 5 of the implementation plan).
- Views: parent plus composed masks.
- The in-memory path and the general methods of `MatrixSource` stay.
- `apply_filter` on a view resolves to the parent plus composed selectors (`backed_view_selection`),
  giving one rewrite (see P9.9).
- Deduplicate the backed branches of `subset_anndata` and `apply_filter` into one function.

**Tests:** `tests/test_subset_anndata.py` and the filter tests are T0. Add a timing note on
`synthetic_backed` and, if available, the atlas.

## P9.7 Identity copies without decoding; output compression (T0)

**Change (native, slice E):**
- **Identity selections** (all rows, all columns: repack, append of untouched elements, raw/X copy):
  `H5Dread_chunk` / `H5Dwrite_chunk` in the native `copy_matrix`; contiguous datasets as ranges of values. Compressed chunks are copied raw, with no inflate
  or deflate: 1.73 -> 0.01 s for a gzip matrix of 46 MB, 2.5 -> 1.0 s for the uncompressed X at 200k (both measured with `H5Ocopy`).
  Needs HDF5 1.10.5 (`H5Dget_chunk_info_by_coord`); P2.8's floor is 1.10.7.
  - Not one `H5Ocopy` call for a large matrix: it could not be interrupted or paced, and it would hold the HDF5 lock throughout (P8.4). Small elements
    use h5py's `copy`.
  - Only where the output would have the stored dtype and chunks today. `copy_matrix` narrows 64-bit `indices` to 32 bits and caps chunks at
    32 MB (one local file has chunks of 80 MB). Those datasets keep a converting copy.
- **Left out** (decision 4 of the implementation plan): an output-compression option (`compression=None|"gzip"|"lzf"`).
- **Later, left out for the same reason:** serial HDF5 chunk I/O with OpenMP inflate and deflate. Read raw
  chunks serially, decompress or compress in parallel with zlib, and write raw chunks serially, all
  under the P8.4 guard. A measured design for the compression half is slice 4 of
  [P8_NORMALIZE_SPEEDUP_PLAN.md](P8_NORMALIZE_SPEEDUP_PLAN.md).

**Tests:**
- `tests/backed/test_checkpoint.py` (compact): output equals input element by element, and stats show
  zero decoded bytes;
- `tests/backed/test_write_chunk_controls.py`;
- a new compression-option test.

## P9.8 Native pack loop and HDF5 tuning (T0)

**Update (2026-12-31):** normalization has these changes already ("What P8 did"). Use the same helpers (`persist_blocks.hpp`) in
`transfer_compressed` and `transfer_dense`.

**Evidence:**
- (Verified) `h5ad_matrix_io.cpp:1364, 1874`: an incremental `fsync` every 512 MiB. That is
  expensive on network filesystems.
- (Verified) Loop overheads: new zeroed buffers per span; `indices` read as 64-bit integers and narrowed by HDF5 on write, for every selector except ordered rows; one
  checked append per value for column subsets, on one thread.
- (Verified) No `H5Pset_chunk_cache` / `H5Pset_fill_time` in the transfers.

**Change:**
- `WritebackPacer` in both transfers; no environment variable. **Keep the final fsync before publication**, which the atomic-publish boundary requires.
- One loop for compressed matrices (the prototype of the review; it covers P9.11 too). For each batch of selected rows:
  1. read the sorted unique rows in merged spans into reused buffers, `indices` at their stored width;
  2. count the values each output row keeps, on the team, and add up the offsets;
  3. fill the output on the team: copies for whole rows, a map for column subsets (a list per column if columns repeat);
  4. write whole chunks, and carry the rest to the next batch.
- Unfiltered sources and outputs without the chunk cache (`reopen_for_chunk_reads`, `create_1d_dataset(written_in_chunks=true)`). Filtered ones keep a cache, and
  spans in one chunk stay merged, so that a batch decompresses a chunk once.
- `packing_seconds` without the writes and syncs. Update `profile_backed_subset.py`.
- Follow-up 4.10: a separate cost per read call in the choice between gathering and scanning, instead of `gap_merge_bytes`.
- Python `_copy_h5_dataset_chunked` (`checkpoint.py:44-62`): align copy strides to the dataset chunk
  shape.

**Benchmarks:** `tests/benchmark_native_h5ad_subsets.py` and `tests/benchmark_backed_write_chunks.py`.
Record MB/s for the X transfer and total subset wall time.

## P9.9 Correctness edges (bug fixes)

**Evidence:**
- (Verified) `filter.py:320-333`: an in-place filter on a backed **view** runs `materialize_backed`
  (rewrite 1), then `subset_backed_inplace` (rewrite 2), and leaves the parent object stale.
- (Verified by P0.3) The dense fallback (`subset.py:587-599`, `_write_dense_subsetted` at `:592`) passes
  unordered or duplicate row selectors straight to h5py fancy indexing, which requires increasing unique
  indices. Under `ACTIONET_BACKED_IO_ENGINE=python`,
  `tests/test_subset_anndata.py::...test_native_backed_subset_preserves_duplicates_and_large_integers[dense]`
  fails with "Indexing elements must be in increasing order".
- (Verified by P0.3) The Python engine rewrites CSC `X` as CSR:
  - normalization through `_normalize_backed_csc_via_csr_rewrite` (`normalize.py:893`), which fails
    `test_backed_preprocessing_csr_and_csc[csc-None-23]` and
    `test_normalize_layer_added_backed_csc_preserves_destination_orientation[None-26]` in the python leg;
  - `subset_anndata` (seen by the golden harness).

  This breaks the "sparse orientation preservation" boundary. **D13 (decided 2026-11-30):**
  - fix the dense selector bug through the `np.unique` gather and scatter below;
  - scope orientation preservation to the native engine. Record that in `DECISIONS.md` "Native H5AD
    backed-I/O boundary", and make the two orientation tests expect CSR output under
    `ACTIONET_BACKED_IO_ENGINE=python`, with a comment pointing to the decision.
- (Observed in P0.1) Backed normalization gives slightly different matrices under the python and
  native engines; the reduction moves by grid steps. The native engine matches the default bitwise.
  Find out which one is correct before retiring either.
- (Verified) An AnnData with `X=None` crashes subset and persist (`KeyError`).
- (Reported) Scratch files for non-published intermediates go to the source directory (for example,
  the decompression temp in `_maybe_decompress_backed_path`).

**Change:**
- View in-place: one rewrite with the composed selectors (P9.6). Afterwards, refresh the parent handle
  or mark it invalid, with a clear error on later use.
- Dense fallback: gather the sorted unique rows with `np.unique(rows, return_inverse=True)`, then
  scatter back to the requested order (duplicates included).
- `X=None`: skip the matrix transfer and handle the shapes from `obs`/`var`.
- Scratch: an `ACTIONET_SCRATCH_DIR` / `scratch_dir=` parameter **only** for non-published
  intermediates. `RewriteTransaction` temp files stay next to the destination.

**Tests (`tests/test_subset_anndata.py`, `tests/backed/test_rewrite_transaction.py`):**
- view in-place uses exactly one rewrite (count through stats);
- ordered and duplicate selectors on dense backed X;
- `X=None` subset and persist;
- the scratch directory is honored for decompression.

## P9.11 File-order reads for unordered and duplicate row selectors (T0; added after P0.4)

**Evidence (P0.4, local 200k file):**
- Any shuffled or duplicate row selector takes the batched cache path in `h5ad_matrix_io.cpp`, which
  batches by selector position, not file order.
- Shuffled 50% rows: native transfer 5.70 s against 1.54 s ordered (3.7x); read spans grow from 5,218
  to 96,582.
- 1% duplicate rows: 3.26 s against 1.54 s (2.1x).
- Column order makes no difference.

**Change (replaced in the review):** the loop of P9.8. Reading the whole selection in file order would need random writes or the whole output in memory. Larger
sorted batches do not help much either: with buffers of 1 GB today's code takes 5.2 instead of 5.4 s.
- Batches follow the order of the selector. Within a batch, rows are read in file order, once each.
- Duplicates in ascending order cost nothing extra: 0.82 s, against 0.85 s without them.
- Shuffled rows still need one read per row (98,000 instead of 17,000), but each one reads only its own bytes.
- The stored values, dtypes and chunks equal the current output for every selector. The ordered, duplicate and
  reorder semantics of the safety boundary don't change.

**Tests:** extend `tests/test_subset_anndata.py` with shuffled, reversed and duplicate selectors
(CSR, CSC, dense) compared bitwise against the current output.
`test_h5ad_matrix_io` gets one shuffled-with-duplicates case.

**Acceptance:** duplicates in ascending order cost at most 1.1x the ordered selector of the same size, shuffled rows at most 2.3x (the prototype has 2.1x), and
shuffled rows take less than half of today's time. The earlier target of 1.3x for shuffled rows needs the whole selection in memory.

## P9.10 Structure (T0)

- Split `h5ad_matrix_io.cpp` (follow-up 4.4) into inspect, transfer (CSR/CSC/dense), pack and commit
  units, after P8's reader consolidation.
- Add a note to the rollout plan (`plans/NATIVE_HDF5_BACKED_IO_CLEANUP_FOLLOWUPS.md`, section 5): the
  Python engine can't be retired while non-X content still depends on it.

---

## Validation

```bash
pip install -e ".[dev]" -v
pytest tests/backed -q
ACTIONET_BACKED_IO_ENGINE=native pytest tests/backed -q
ACTIONET_BACKED_IO_ENGINE=python pytest tests/backed -q
pytest tests/test_subset_anndata.py tests/test_subset_nullable_strings.py tests/test_backed_layers_none.py -q
pytest tests -q -m "not benchmark"
(cd src/libactionet && cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build -j && ./build/tests/test_h5ad_matrix_io)
python tests/core_cleanup/profile_backed_subset.py --dataset atlas      # P0.4 protocol; before and after
python tests/benchmark_native_h5ad_subsets.py
python tests/benchmark_backed_write_chunks.py
```

## Acceptance (revised in the review; confirmed at atlas scale)

**Linux, 2026-12-31:** met, except that the times of the X transfer and of a copying save are those of the review's disk. On the server they are limited by its disk (1.3 GB/s). At atlas scale almost half of a subset is
work besides X. State of each point: [linux_mkl/P9_LINUX_RESULTS.md](linux_mkl/P9_LINUX_RESULTS.md), "Acceptance".

The review replaced the targets that depended on a slow transfer or on premises that do not hold. Times: the machine and files of the review.

- **No rewrite loses an edit or a deletion**, and the object equals a fresh read of the file (P9.0).
- X transfer at 200k: 50% of the rows at most 1.0 s, 50% of the columns 1.3 s, shuffled rows 2.2 s (today 1.6, 5.9 and 5.5 s).
- A subset with one pending column takes as long as one without (today 3x).
- Non-X work in the 50% subset of the 13 GB file: at most 0.9 s (today 1.3 s), without a second load of non-X content.
- Persisting one `obs` column at 200k: at most 2.0 s with a copy and 0.3 s with a clone (today 3.1 s). Zero decoded bytes of X in both.
- `compute_filter_masks` at 50k: at most half of today's 3.3 s, with the same masks. One read of the file per pass for CSC. **Estimated, not prototyped.**
- Unordered and duplicate selectors meet P9.11's targets.
- Fallbacks are visible and recorded.
- No validation or reopen path loads non-X elements eagerly (instrument with a counter around
  `ad.read_h5ad`).
- Every backed test passes under all three engine settings. Every correctness edge has a test.

## Docs and `DECISIONS.md`

- "Native H5AD backed-I/O boundary": metadata-only validation; replace-not-merge persist semantics;
  visible fallback; identity copies; fsync pacing (the final fsync is kept).
- New entry: "A rewrite stores the object as it is in memory" (P9.0), with the clone path and its limit.
- `plans/NATIVE_HDF5_BACKED_IO_CLEANUP_FOLLOWUPS.md`: mark 4.1 and 4.4 as addressed. Add the
  Python-engine retirement note.
- `docs/api/io.md`: what a rewrite stores, deletions, the auto-persist setting, `scratch_dir`, the persist cost with and without clones.

## Risks

- **Replace semantics delete data on purpose** (P9.0). A bug that leaves a slot out of memory would delete it in the file. The equality test covers every slot, `raw` and
  unknown top-level objects included.
- **A file changed from outside** (another process, a second object on the same file) between open and rewrite: the fingerprint protects only the time of the
  rewrite, as today. Content that the object does not know is now dropped, where today it is merged. It cannot be told from a key that the user deleted,
  so `docs/api/io.md` has to say it.
- **Types after a persist.** The object keeps the arrays of the user, where today it gets what the file returns (a tuple in `uns` becomes an array,
  a string column can become categorical). The tests compare values after a round trip.
- **anndata private APIs** (P9.2, P9.3) can break on upgrade. Keep them behind one adapter with a
  version gate and a tested fallback.
- **Metadata-only validation** may miss an anndata-incompatible write. Tests still do full anndata
  reads of every output, and the deep mode stays available.
- **Raw-chunk passthrough** must preserve filter pipelines and chunk shapes exactly. Fall back to
  decode and re-encode when layouts differ.

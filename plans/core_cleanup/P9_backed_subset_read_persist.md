# P9 - Backed subset, read and persist (the "subsetting is extremely slow" fix)

**Status (2026-12-31):** not started; P8 did parts of it ("What P8 did", below). P1.11 is done. The atlas run of P0.4 is still missing, so the priorities below are provisional
([linux_mkl/PRE_P8_LINUX_CHECK.md](linux_mkl/PRE_P8_LINUX_CHECK.md), check 10). Deferred by the user until the end of the program (2026-12-29).

**Repos:** mostly the parent (Python I/O layer). The submodule gets the native H5AD transfer and
HDF5 tuning.
**Depends on:**
- P0.4: the subset profiling protocol must be run first, to confirm the time split below;
- P1.11: deferred persist in `run_actionet`.
- P2.8 (single libhdf5) helps P9.4, but is not required.

**Unblocks:** later retirement of the Python engine for non-X content (not in this program).
**Suggested topic branch:** `core-cleanup/p9-backed-subset`, in both repos.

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
| P9.8 pack loop | In normalization (`persist_blocks.hpp`): reused buffers, unconverted `indices`, value loop on the team | The pack loop of the transfers: spans, minor map, narrowing, `indptr` read twice |
| Failed writes | A failed `fsync` or writeback is raised by every native writer; it was ignored. Since the audit (2026-12-31) also a failed write when a dataset or the destination file is closed | The same check of the Python writers (`checkpoint.py`, `anndata_io.py`) |
| Layers | Compute functions and `normalize_anndata` use the layers that AnnData holds in memory (audit, 2026-12-31; `context/DECISIONS.md`, "Layers of a backed AnnData are read from memory") | P9.3: lazy layers must keep `MatrixSource.reads_file` right |
| P9.4 locks | `BackedFileLockError` (P8.5) | Its use around native inspect and transfer |
| P9.1, P9.2, P9.3, P9.5, P9.9, P9.10, P9.11 | - | All of it. P9.1 and P9.2: validation and reopening take 0.7 of the 7.1 s of a normalization at 200k. P9.5 also covers the copy of X with `layer_added` |

The `file:line` references below are from before P8; `h5ad_matrix_io.cpp`, `_h5_utils.hpp` and `matrix_source.py` have changed since. Do P9.10
(the split of `h5ad_matrix_io.cpp`) last.

## Diagnosis (from the subset audit; confirm with P0.4)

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
   - `_flush_pending` runs before subsets (`subset.py:733, 1147, 1243, 1319`; `normalize.py:382`;
     `preprocessing/io.py:151`), adding a full rewrite before each subset.
3. **The Python writer handles non-X content.**
4. **Filtering reads selected rows with fancy indexing**, which becomes per-row h5py reads
   (`matrix_source.py:196-203`, `self.matrix[rows, :]`).
5. **Silent fallback to the Python engine.** `native_h5ad.py:71-89`: in `auto` mode, any inspection
   error or unsupported layout returns `None` with no message.
6. **Single-threaded compression, no raw-chunk or object copies, no HDF5 tuning.** `rg` finds no
   `H5Ocopy`, `H5Dread_chunk`, `H5Dwrite_chunk`, `H5Pset_chunk_cache` or `fill_time` under
   `src/libactionet/src/io/backed_h5ad/`.

## P0.4 findings (local, 2026-11-30; atlas run still pending)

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

**Provisional priority (re-ranked from the local profile; confirm on the atlas):**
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

| Slice | Files |
|---|---|
| A (validation + reopen) | new `src/actionet/io/_h5ad_validate.py`, `src/actionet/io/subset.py` (validation and reopen blocks only), `src/actionet/io/checkpoint.py` (`:319` block), `src/actionet/preprocessing/io.py` (`:197` block), `src/actionet/io/anndata_io.py` (`:671` block), `src/actionet/preprocessing/normalize.py` (`:459` block), `src/actionet/io/persist.py` (`_refresh_backed_handle`), `src/actionet/io/backed_adapter.py` |
| B (fallback visibility) | `src/actionet/io/native_h5ad.py`, `src/actionet/io/checkpoint.py` (`:218-238` block) |
| C (persist) | `src/actionet/io/anndata_io.py` (`append_to_anndata`), `src/actionet/io/persist.py` (`_flush_pending`, the dirty tracker), `src/actionet/io/checkpoint.py` (`rewrite_h5ad_payload`), new `src/actionet/io/_rewrite.py` (the `run_rewrite` helper) |
| D (filter read path) | `src/actionet/io/matrix_source.py`, `src/actionet/preprocessing/filter.py`, `src/actionet/io/subset.py` (backed branch dedupe) |
| E (native) | `src/libactionet/src/io/backed_h5ad/h5ad_matrix_io.cpp`, `src/libactionet/include/io/backed_h5ad/h5ad_matrix_io.hpp`, `src/libactionet/src/io/backed_h5ad/_h5_utils.hpp` (coordinate with P8 slice B), `src/actionet/bindings/wp_io.cpp` (native I/O entries only) |
| F (correctness edges) | `src/actionet/preprocessing/filter.py` (view in-place path), `src/actionet/io/subset.py` (dense fallback, `X=None`), `src/actionet/decomposition/kernel.py` / `svd.py` (`_maybe_decompress_backed_path` scratch dir only) |

**Order** (revised after P0.4; see "Provisional priority" above):
1. P0.4 atlas run (the local profile is done).
2. C (persist), with A and B in parallel.
3. E (native: P9.11 selector order, then the P9.8 pack loop and fsync pacing).
4. D.
5. F (can run in parallel with C, D and E).

`subset.py` is shared by A, D and F; split it by function blocks and land in sequence.

---

## P9.1 Metadata-only validation (T0)

**Evidence (Verified):** five sites validate a freshly written temp file by opening it with
`ad.read_h5ad(path, backed="r")`, which loads every non-X element eagerly:
- `src/actionet/io/subset.py:1110`
- `src/actionet/io/checkpoint.py:319`
- `src/actionet/preprocessing/io.py:197`
- `src/actionet/io/anndata_io.py:671`
- `src/actionet/preprocessing/normalize.py:459`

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

## P9.2 No full reopen after an in-place subset (T0)

**Evidence (Verified):**
- `subset.py:1196-1197` (`adapter.reopen(mode=original_mode)`, which calls
  `ad.read_h5ad(self.filename, backed=...)` at `backed_adapter.py:107`), `subset.py:1272` and
  `persist.py:209-214` all reopen through anndata, eagerly loading every non-X element that is
  already in memory.

**Change:**
- Reinitialize the AnnData object from the in-memory, already-subset `obs`, `var`, `obsm`, `varm`,
  `obsp`, `varp`, `uns` and `layers`, plus a freshly opened backed X handle.
- This uses anndata internals (`_init_as_actual`, the file manager), pinned to anndata 0.13.4. Wrap it
  in one adapter function with a version check, and fall back to the current reopen on unknown
  versions.
- Apply it to the persist refresh path too.

**Tests:**
- after an in-place subset or persist, every slot equals what a fresh `ad.read_h5ad` returns
  (key-by-key comparison);
- a timing assertion is recorded, not enforced.

## P9.3 Lazy non-X backed open (T3, approved; spike first)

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
- (Reported) The same pattern in `checkpoint.py:218-238`.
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

  **Decision point:** recommend vendoring LZF only if P0.4 shows LZF inputs are common.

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
1. `rewrite_h5ad_payload(..., omit_paths=set_of_rewritten_paths)` skips copying elements that are
   about to be replaced.
2. Write **dirty keys only**. The dirty tracker (`persist.py`, `_dirty_tracker`) records additions,
   replacements **and deletions** per container.
3. Copy untouched elements with `H5Ocopy` (P9.7), not decode and re-encode.
4. **Replace semantics:**
   - `obs`/`var` are written from the in-memory frame, which is small;
   - deleted mapping keys are deleted on disk.

   This lets P5.8 and P7.4 remove stale keys on backed objects.
   - From P5.8: `run_action(return_c_matrices=False)` on a backed object leaves the `C_stacked` and `C_merged` of an
     earlier run in the file, because the writer cannot delete keys. Delete them once it can, and update the
     `run_action` notes and `docs/api/action.md`.
5. **No `_flush_pending` before subsets.** Pending in-memory annotations are written straight into the
   subset output (they're in memory and already subset by the same selectors), not flushed to the
   source first.
6. Extract the shared `run_rewrite(adapter, payload_fn)` helper (follow-up 4.1) in
   `src/actionet/io/_rewrite.py`. Subset, persist, checkpoint, normalize and `preprocessing/io` all use
   it. It wraps `RewriteTransaction`, validation (P9.1), the reopen (P9.2) and the stats.

**Tests:**
- `tests/backed/test_persist_preserves_inmemory.py` and `tests/backed/test_checkpoint.py` pass;
- new: a deleted `obs` column or `obsm` key is gone after persist;
- persisting one `obsm` key on a file with a large X copies X through `H5Ocopy` (assert through stats:
  zero decoded bytes for X);
- subsets with pending annotations produce outputs with the annotations, and the source file is
  unchanged.

## P9.6 Filter read path (T0)

**Update (2026-12-31):** row sums of whole sparse matrices are done (P8). They must keep scipy's order of additions: a native
replacement that adds from left to right changes the normalized matrix.

**Evidence:**
- (Verified) `matrix_source.py:196-203` `iter_selected_row_chunks` does `self.matrix[rows, :]` with
  fancy row indices on backed data, which anndata and h5py turn into per-row reads (Reported).
- (Reported) A new `CSRDataset` is created on each `matrix` access.
- (Reported) No native single-pass stats for CSC or views.
- (Reported) Duplicated backed branches in `subset_anndata` and `apply_filter`.

**Change:**
- In iterative filtering, the second and later iterations read **contiguous** row chunks and apply the
  current selection as an in-memory mask. This trades a little extra decode for sequential I/O.
- Cache one dataset handle in `MatrixSource`, invalidated when the file is reopened.
- Native single-pass row and column stats (nnz, sum, sum of squares) for CSR, CSC and views
  (parent + composed selectors), through `_core` native readers.
- `apply_filter` on a view resolves to the parent plus composed selectors (`backed_view_selection`),
  giving one rewrite (see P9.9).
- Deduplicate the backed branches of `subset_anndata` and `apply_filter` into one function.

**Tests:** `tests/test_subset_anndata.py` and the filter tests are T0. Add a timing note on
`synthetic_backed` and, if available, the atlas.

## P9.7 Identity copies without decoding; output compression (T0)

**Change (native, slice E):**
- **Identity selections** (all rows, all columns: repack, append of untouched elements, raw/X copy):
  use `H5Ocopy` for a whole object, or `H5Dread_chunk` / `H5Dwrite_chunk` passthrough when the chunk
  layout is preserved. Compressed chunks are copied raw with no inflate or deflate. Needs HDF5 1.10.3
  or later; P2.8's floor is 1.10.7.
- **Output-compression option** for written outputs: `compression=None|"gzip"|"lzf"` and
  `compression_opts`, applied to the subset, materialize and checkpoint writers. The default preserves
  the source layout, as today.
- **Later sub-phase (separate PR):** serial HDF5 chunk I/O with OpenMP inflate and deflate. Read raw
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
- (Verified) `h5ad_matrix_io.cpp:28-30, 1234-1239`: an incremental `fsync` every 512 MiB. That is
  expensive on network filesystems.
- (Reported) Pack-loop overheads: per-span zeroed buffers, no fast path for fully selected runs, hashed
  minor-index remap, scalar int64-to-int32 narrowing, `indptr` read twice.
- (Verified) No `H5Pset_chunk_cache` / `H5Pset_fill_time` in the transfers.

**Change:**
- fsync pacing becomes configurable (`ACTIONET_H5AD_FSYNC_BYTES`, default 4 GiB; `0` means final fsync
  only). **Keep the final fsync before publication**, which the atomic-publish boundary requires.
- Pack loop:
  - hoist the non-zeroed span buffers;
  - zero-copy fully selected contiguous runs (copy shifted spans directly);
  - flat `std::vector` minor map;
  - vectorized narrowing;
  - reuse `indptr` from `open_matrix`.
- `H5Pset_chunk_cache` on source dataset access plists, sized to the read pattern.
  `H5Pset_fill_time(H5D_FILL_TIME_NEVER)` on output datasets.
- Python `_copy_h5_dataset_chunked` (`checkpoint.py:44-62`): align copy strides to the dataset chunk
  shape.

**Benchmarks:** `tests/benchmark_native_h5ad_subsets.py` and `tests/benchmark_backed_write_chunks.py`.
Record MB/s for the X transfer and total subset wall time.

## P9.9 Correctness edges (bug fixes)

**Evidence:**
- (Verified) `filter.py:320-331`: an in-place filter on a backed **view** runs `materialize_backed`
  (rewrite 1), then `subset_backed_inplace` (rewrite 2), and leaves the parent object stale.
- (Verified by P0.3) The dense fallback (`subset.py:587-599`, `_write_dense_subsetted` at `:592`) passes
  unordered or duplicate row selectors straight to h5py fancy indexing, which requires increasing unique
  indices. Under `ACTIONET_BACKED_IO_ENGINE=python`,
  `tests/test_subset_anndata.py::...test_native_backed_subset_preserves_duplicates_and_large_integers[dense]`
  fails with "Indexing elements must be in increasing order".
- (Verified by P0.3) The Python engine rewrites CSC `X` as CSR:
  - normalization through `_normalize_backed_csc_via_csr_rewrite` (`normalize.py:855`), which fails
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
- (Reported) An AnnData with `X=None` crashes subset and persist.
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

**Change (slice E, submodule):**
- Sort and deduplicate the requested rows once (keeping the inverse map).
- Read source spans in file order using the ordered fast path.
- Scatter rows into the requested output order, duplicates included, using the existing per-row
  offsets. Memory stays bounded by the current batch budget.
- The output is byte-identical to the current output for every selector. The ordered, duplicate and
  reorder semantics of the safety boundary don't change.

**Tests:** extend `tests/test_subset_anndata.py` with shuffled, reversed and duplicate selectors
(CSR, CSC, dense) compared bitwise against the current output.
`test_h5ad_matrix_io` gets one shuffled-with-duplicates case.

**Acceptance:** shuffled and duplicate selectors cost at most 1.3x the ordered selector of the same
size on the P0.4 cases.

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

## Acceptance (atlas-scale targets; confirm the baselines in P0.4)

- Subset total wall time is at most 1.5x the native X-transfer time (non-X overhead at most 50%), down
  from the measured multiple in P0.4.
- Persisting one `obsm` key costs at disk bandwidth (`H5Ocopy`) with zero decoded X bytes.
- Persisting one `obs` column, or a subset after one pending column, no longer pays for a full X copy.
  The P0.4 baselines are 3.10 s, and a 3.0x subset slowdown.
- Unordered and duplicate selectors meet P9.11's 1.3x target.
- Fallbacks are visible and recorded.
- No validation or reopen path loads non-X elements eagerly (instrument with a counter around
  `ad.read_h5ad`).
- Every backed test passes under all three engine settings. Every correctness edge has a test.

## Docs and `DECISIONS.md`

- "Native H5AD backed-I/O boundary": metadata-only validation; replace-not-merge persist semantics;
  visible fallback; identity copies; fsync pacing (the final fsync is kept).
- New entry: "lazy non-X backed open" (P9.3).
- `plans/NATIVE_HDF5_BACKED_IO_CLEANUP_FOLLOWUPS.md`: mark 4.1 and 4.4 as addressed. Add the
  Python-engine retirement note.
- `docs/`: backed I/O user notes (the `compression` option, `scratch_dir`, `read_backed(lazy=...)`).

## Risks

- **anndata private APIs** (P9.2, P9.3) can break on upgrade. Keep them behind one adapter with a
  version gate and a tested fallback.
- **Metadata-only validation** may miss an anndata-incompatible write. Tests still do full anndata
  reads of every output, and the deep mode stays available.
- **Raw-chunk passthrough** must preserve filter pipelines and chunk shapes exactly. Fall back to
  decode and re-encode when layouts differ.

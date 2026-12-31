# I/O and backed persistence

Streaming (HDF5-backed) `AnnData` support plus the auto-persistence,
checkpoint, and subset helpers used across the pipeline.

## Read/compute versus write chunks

The Python front-end exposes chunk-size parameters **granularly**: functions
supporting backed mode take a **read/compute** control (`backed_chunk_size`),
a **write** control (`backed_write_chunk_size`), or both, depending on what
the function does. The two directions have independent shared defaults:

| Direction | Parameter | Default |
| --- | --- | --- |
| Read / compute streaming | `backed_chunk_size` | `8192` |
| HDF5 write / rewrite | `backed_write_chunk_size` | `16384` |

`backed_write_chunk_size` is a row-count ceiling in the native engine. Native
transfers may use fewer rows to stay within a 128 MiB buffer bound. They
inspect the physical HDF5 layout, merge nearby sparse ranges, and choose
between selected-range reads and a bounded sequential scan. Increasing the
row ceiling can still reduce overhead, but it no longer permits an unbounded
temporary matrix. Under `ACTIONET_BACKED_IO_ENGINE=python` the same knob
continues to act as the historical coupled read/write stride.

Write-only APIs expose their transfer size directly under the write name:

| Operation | Write control |
| --- | --- |
| `checkpoint_backed(...)` | `backed_write_chunk_size` |
| `decompress_backed_storage(...)` | `backed_write_chunk_size` |
| `subset_anndata(...)`, `apply_filter(...)` | `backed_write_chunk_size` |
| `filter_anndata(...)`, `normalize_anndata(...)` | `backed_write_chunk_size` |
| `materialize_backed(...)`, `subset_backed_inplace(...)` | `backed_write_chunk_size` |

Hybrid compute/write APIs expose an independent `backed_write_chunk_size`
alongside `backed_chunk_size`. Leaving `backed_write_chunk_size` as `None`
now falls back to the shared write default (`16384`); it no longer
implicitly inherits `backed_chunk_size`.

```python
an.run_svd(
    adata,
    backed_chunk_size=8192,
    backed_write_chunk_size=32768,
)

an.filter_anndata(
    adata,
    backed_chunk_size=8192,
    backed_write_chunk_size=32768,
)

an.checkpoint_backed(
    adata,
    compact=True,
    backed_write_chunk_size=32768,
)
```

For SVD and kernel reduction, the write control applies to automatic
decompression while `backed_chunk_size` continues to configure the C++
read/compute operator. For filtering it applies to the structural rewrite,
and for normalization it applies to the transform/write pass. The C++ backed
operators remain read/compute components and keep their independently tuned
`4096` default.

## What a backed file contains after a rewrite

Everything that writes a backed file (a result that is stored,
`checkpoint_backed`, `normalize_anndata`, `decompress_backed_storage`, subsets
and filters) stores the object **as it is in memory**:

- `X` and `raw.X` come from the file, where AnnData keeps them.
- `obs`, `var`, `obsm`, `varm`, `obsp`, `varp`, `layers` and `uns` come from the
  object. Your own edits are saved with the next rewrite, whatever starts it.
- What you deleted from the object is deleted from the file.
- Objects at the top level of the file that AnnData does not know are kept.

```python
adata = ad.read_h5ad("counts.h5ad", backed="r+")
adata.obs["sample"] = labels                      # changes the object only
del adata.obsm["X_old"]
an.normalize_anndata(adata)                       # saves both edits too
```

- The object keeps its content and its arrays. It is not loaded from the file
  again; values that the format stores in another type (a tuple in `uns`, for
  example, becomes an array) change type only in a new session.
- Arrays that did not change keep their compression, chunks and shared
  datasets. A changed one keeps the compression that it had; a new one is
  stored uncompressed.
- A matrix that AnnData can append to (`ad.io.sparse_dataset(...).append`, which
  needs `maxshape=(None,)`) can still be appended to after a rewrite or a subset.
- Content that cannot be stored or read back raises an error, and the file is
  unchanged: an arbitrary Python object in `uns`, a key with `/` in `obsm` and
  the like, or a data frame in `obsm` whose index is not `obs_names` (rename
  cells with `adata.obs_names = ...`, which changes both). Results that a
  function had computed stay in the object, so `checkpoint_backed` saves them
  once the problem is solved.
- Open a file for writing once. Content that something else added to the file is
  lost with the next rewrite, because the object does not know it. An object
  whose file was replaced through another object is refused from then on: its
  annotations and the new `X` do not belong together.
- `set_auto_persist(adata, False)` keeps results in memory until
  `checkpoint_backed` or another rewrite. The setting belongs to the object in
  this session and is not stored in the file.
- In place, a subset of a view (`an.subset_anndata(adata[mask])`) rewrites the
  file of its parent once. The parent becomes the same selection. Go on with one
  of the two: the next rewrite through it makes the other one outdated.

**What a save costs.** The file is never changed in place: a complete new file
replaces it.

- On a file system that can clone files (APFS on macOS; XFS with reflinks and
  Btrfs on Linux), the new file starts as a clone, and only what changed is
  written. Storing one `obs` column takes 0.2 s for a file of 6 GB.
- On other file systems (ext4, most network file systems), `X` is copied at the
  speed of the disk: 6 s for a file of 6 GB on a disk with 1.3 GB/s. With several results to store, use
  `set_auto_persist(adata, False)` and one `checkpoint_backed(adata)` at the end.
- What a clone replaces leaves unused space in the file. A full copy removes it
  before a tenth of the file is unused, and `checkpoint_backed(adata,
  compact=True)` removes it at once.

Before a new file replaces the old one, its structure is checked: attributes,
lengths, shapes and the offsets of sparse matrices. Set
`ACTIONET_H5AD_DEEP_VALIDATE=1` to load it with AnnData as well, for debugging.

## Native backed rewrite engine

Backed dense, CSR, and CSC matrices are inspected, validated, selected, and
transferred by `libactionet` using version-checked H5AD encodings. AnnData
continues to own the Python container and metadata codec; it is not used as
the bulk matrix reader. Native transfers preserve matrix orientation, exact
data values and dtypes, ordered or duplicated selectors, and compatible HDF5
chunks and filters. Repacking can explicitly request uncompressed output.

Subsetting, materialization, repacking, decompression, backed normalization,
and persistence publish through one same-directory rewrite transaction. A
completed temporary H5AD is validated and synced before atomic replacement.
For in-place work, ACTIONet also verifies the source inode, size, and
modification time immediately before commit. Failures before commit, including
failed writes to disk, raise an error and remain confined to the temporary
file.

On very large outputs, the final `fsync` can take longer than serialization:
it is the point where the operating system must make buffered writes durable.
Private rewrite profiling reports this separately as `transaction_commit`
with `temp_fsync_s`; apparent HDF5 file size is not a reliable progress
indicator for contiguous datasets.

During the compatibility rollout, the private environment variable
`ACTIONET_BACKED_IO_ENGINE` accepts:

- `auto` (default): use native transfer for supported file-backed matrices and
  fall back before writing when capability inspection rejects a matrix. The first
  time this happens for a matrix, a warning of the logger
  `actionet.io.native_h5ad` says why (an LZF-compressed matrix, for example,
  when h5py and ACTIONet use different HDF5 libraries);
- `native`: require native support for genuinely backed matrices;
- `python`: use the previous Python/SciPy transfer path.

The variable also decides how `compute_filter_masks` and `filter_anndata` read a
backed sparse matrix for their statistics.

An error after a native transfer begins aborts the transaction and is never
silently retried with the Python engine. A file that is locked because AnnData
has it open (some network file systems) is read again after that handle was
closed; the handle is opened again afterwards.

Files that are not published (the decompressed copy for a solve, the subset for
`subset_anndata(..., inplace=False)` without `output_file`) are written next to
the data, or in the directory of `ACTIONET_SCRATCH_DIR`. The temporary file of a
rewrite is always next to the file that it replaces.

The focused benchmark compares different chunk sizes on the same filesystem
and records wall time, peak RSS, and process I/O for repacking, decompression,
subsetting, normalization, and SVD auto-decompression:

```bash
python tests/benchmark_backed_write_chunks.py data/example.h5ad \
  --chunk-sizes 4096 32768 \
  --min-repack-speedup 2.0
```

The speedup gate is opt-in and is intentionally excluded from CI because
shared and HPC filesystem performance is hardware-dependent.

## Lazy transforms

`LazyTransform` describes a deferred normalization / log-transform pipeline
that can be composed once and applied streaming (row-block) to backed
matrices, avoiding materialization of intermediate matrices.

The transform is exact: every value is `log1p(row_scale * x) / ln(base)` in
double precision, and zeros stay exactly zero. Results on a backed file with
a lazy transform therefore equal those on the same data normalized with
`normalize_anndata(..., dtype_out="float64")`, to about `1e-12` relative
(float32 output, the default of backed normalization, rounds the stored
values to about `6e-8`).

::: actionet.io.lazy_transform
    options:
      members:
        - LazyTransform
        - create_lazy_transform

## Layers of a backed object

AnnData keeps only `X` of a backed object on disk. It loads the layers into
memory when it opens the file, and only updates of `X` reach the file by
themselves. The layer in `adata.layers` is therefore the current one, and every
function uses it, also if you edited it:

```python
adata = ad.read_h5ad("counts.h5ad", backed="r+")
adata.layers["counts"].data *= 2                  # changes the object, not the file
an.reduce_kernel(adata, layer="counts")           # uses the changed values
```

- The layer is solved in memory, so the `backed_*` options (chunk sizes,
  `backed_resident`, `backed_n_threads`) have no effect on it. The solve uses
  all OpenMP threads (`OMP_NUM_THREADS`).
- `"auto"` selects Halko for a layer of a backed object, as for its `X`. Pass
  `"lanczos"` for more exact singular values.
- `adata.uns["<key>_reduction_params"]["operator_mode"]` is `False` for a
  reduction of a layer.
- `normalize_anndata(adata, layer=...)` computes in memory, and then writes the
  file.
- `lazy_transform` works on `X` only.
- A layer that you replaced by an open handle into the same file, at the
  layer's own path (`anndata.io.sparse_dataset`), is streamed like `X`. A handle
  to anything else is loaded into memory.

If the layers do not fit in memory, keep the matrix that you compute on in `X`.

## Backed operators: views, shapes and open errors

Functions that stream a backed `X` (`run_svd`, `reduce_kernel`, the batch
corrections, feature specificity, `annotate_cells(method="vision")`, guide
calling) read it through a native operator opened on the file.

- **Views are rejected.** An operator reads the matrix of the file, so a view
  such as `adata[mask]` of a backed object raises `ValueError` instead of
  silently using every cell. Materialize the selection first:
  `an.subset_anndata(adata, obs_idx, var_idx, inplace=False, output_file=...)`
  writes a backed subset, and `adata[mask].to_memory()` loads it. Functions
  that only read a few columns (`annotate_cells(method="actionet")`,
  `impute_features`, the expression plots) accept views.
- **Shapes are checked.** If the matrix in the file does not have the shape of
  the AnnData object, the call raises `ValueError`.
- **Lock errors are retried, other open errors are not.** When another handle
  holds the file (a writer in another process, or a forced file lock), the
  native open raises `actionet.io.BackedFileLockError`, a `RuntimeError`
  subclass. The open is attempted up to three times, with a short backoff;
  if the file is still held, `BackedFileLockError` is raised with HDF5's
  reason. Every other failure (missing file or layer, not an HDF5 file,
  permissions, a file system without locks when locking is forced) is raised
  at once, with HDF5's reason in the message.

```python
try:
    an.reduce_kernel(adata)
except an.io.BackedFileLockError:
    ...  # another process is writing the file; try again later
```

Operators are created only by the library (`open_backed_operator_for`,
`_core.create_backed_operator`); the operator classes have no constructor.
A closed operator raises `ValueError` ("operator is closed") when used.

### Opening an operator yourself

::: actionet.io.operator.open_backed_operator_for
    options:
      heading_level: 4

### Interrupting a call

Ctrl-C stops solves, corrections, specificity, `annotate_cells`, guide calling
and column reads within about one block of the file. The native transfers
(subsetting, filtering, normalization, decompression, compaction) have no such
point: Ctrl-C takes effect when the transfer of the matrix ends. The original
file is kept, because the new one replaces it only at the end.

### Files with unsorted or duplicate indices

A backed sparse matrix may store the indices of a row unsorted, or an index more
than once. Such a row is sorted while it is read, and its duplicate values are
summed, as for in-memory input. With a lazy transform they are summed **before**
the transform: two entries `a` and `b` give `log1p(a + b)`. The file is not
changed.

### Threads

Native HDF5 calls are serialized for the whole process: native backed reads
started from several Python threads, each with its own operator, never run
inside HDF5 together. The computation between the reads still runs in parallel.

- When h5py and the extension share one libhdf5 (the recommended setup, see
  "HDF5: use a single libhdf5" in the README), the native code also takes
  h5py's lock around each of its HDF5 sections: one open, one chunk read, one
  close. h5py calls in other threads wait for one section at a time.
- With two libhdf5 copies, each copy is serialized on its own, and
  `HDF5RuntimeWarning` is emitted once.
- One native operator is used by one thread at a time. The public functions
  open their own operator per call, so this only matters for code that calls
  `_core` directly.

## Keeping the matrix in memory during a solve

A solve makes many passes over the matrix: 6 or 12 for `run_svd` and 7 or 13
for `reduce_kernel` with Halko, about 28 to 41 with Lanczos on real data, and as
many again for each correction ("Passes over the file, and the fused pass"
below). `run_svd`, `reduce_kernel`, `reduce_kernel_from_svd`,
`correct_batch_effect` and `correct_basal_expression` therefore keep a backed
**sparse** matrix in memory once the first pass has read it, when it fits a
memory budget. The other passes then read nothing. This is *resident mode*.

```python
an.reduce_kernel(adata)                                # "auto": kept if it fits the budget
an.reduce_kernel(adata, backed_resident=False)         # never kept: every pass reads the file
an.reduce_kernel(adata, backed_resident=True)          # always kept
an.reduce_kernel(adata, backed_resident_budget_mb=8192)  # "auto" with a budget of 8 GiB
```

- **Results do not change.** The kept blocks are the blocks a streamed pass
  decodes, and every pass runs the same products on them in the same order:
  results are bitwise equal with and without resident mode, for every chunk
  size and thread count. The option is not recorded in `adata.uns`.
- **Memory.** In memory a matrix takes 12 bytes per stored value (a float64
  value and an int32 index): 0.8 GB for 65 million values, 6.2 GB for 519
  million. A float32 matrix without a lazy transform takes 8 bytes per value.
  The memory is allocated during the first pass and freed when the call
  returns. Without resident mode a solve holds one block, a few hundred MB.
- **Budget.** With `"auto"` (the default) the matrix is kept if it fits
  `min(25% of the memory limit, 50% of the memory available now)`.
    - The memory limit is the physical memory of the machine or, if smaller,
      the memory limit of the cgroup the process runs in, or of one of its
      parents (the limit of a SLURM job or of a container), or the
      address-space limit of the process (`ulimit -v`).
    - The available memory is `MemAvailable` of `/proc/meminfo`, and under a
      limit what is left of it (file cache that is charged to the cgroup
      counts as available).
    - The budget is a rule of thumb, not a reservation. On a machine that is
      shared without such limits, set `backed_resident_budget_mb` or pass
      `backed_resident=False`.
    - On macOS and Windows there are no cgroups: the limit is the physical
      memory. On macOS the available memory is only known when `psutil` is
      installed; without it the budget is 25% of the physical memory.
    - `backed_resident_budget_mb` replaces this budget by a number of MiB. It
      is taken as given.
- **Turning it off.** `backed_resident=False` keeps memory use at the
  streaming level. A matrix that is larger than the budget is streamed anyway,
  and so is one whose memory cannot be allocated.
- **Dense matrices** are always read from the file. The option is accepted
  and has no effect on them ("Dense backed matrices are slow" below).
- With `verbose=True`, `run_svd` and `reduce_kernel` log one line that says
  whether the matrix is kept and how large it is (logger `actionet`).

Time and peak memory of `run_svd` with 30 components on one machine (Xeon
8581C, 48 threads, file in the page cache), without and with resident mode:

| Matrix | Solver | 8 threads | 48 threads | Peak memory of the process |
| --- | --- | --- | --- | --- |
| 25,000 cells, 65 million values | Halko | 4.4 s → 2.3 s | 3.1 s → 1.1 s | 0.4 GB → 1.1 GB |
| | Lanczos | 6.8 s → 1.5 s | 6.3 s → 0.9 s | 0.4 GB → 1.1 GB |
| 200,000 cells, 519 million values | Halko | 32.5 s → 17.7 s | 22.0 s → 7.6 s | 0.6 GB → 6.7 GB |
| | Lanczos | 50.1 s → 10.9 s | 47.3 s → 5.9 s | 0.6 GB → 6.7 GB |

The times without resident mode were measured before the fused pass (below):
with it and with reading ahead ("Reading ahead" below), streamed Halko on the
200,000-cell file takes 16.0 s at 8 threads and 10.8 to 12.0 s at 48.

`compute_filter_masks` and `filter_anndata` make one pass per iteration. They
keep a compressed matrix between them by the rule of `"auto"` (4 times as fast
for a gzip file) and stream an uncompressed one; they have no option for it.
Functions that make one pass over the matrix (column reads, feature
specificity, `annotate_cells`, guide calling) keep nothing. Code that opens an
operator itself chooses with
`open_backed_operator_for(..., resident=False | "auto" | True, resident_budget_bytes=None)`;
the default there is `False`.

## Reading ahead

A pass over a backed **sparse** file reads it block by block. While one block
is decoded and multiplied, a second thread already reads the next one. This
happens by itself, and results are bitwise the same.

- **What it saves.** Up to the time of the computation, which then runs next to
  the reads: `run_svd` with Halko on 200,000 cells, streamed, takes 16.0 s
  instead of 25.1 s with 8 threads and 12.0 s instead of 16.1 s with 48 (all
  hardware threads); `reduce_kernel` 27.0 s instead of 34.0 s and 19.0 s
  instead of 21.9 s. Lanczos spends nearly all of its time reading and gains
  11% with 8 threads and nothing with 48. With the matrix kept in memory, only
  the first pass reads ahead.
- **It needs a CPU.** If the solve would use every CPU of the process, it uses
  one less for its computation. With fewer than 6 CPUs or threads, or with the
  matrix kept in memory, it keeps them all and does not read ahead then.
- **Memory.** A pass holds one more block of the file: about 125 MB for the
  file above at the default chunk size.
- Blocks below 1 MiB, column reads and dense matrices are read as before.
- Code that opens an operator itself can turn it off with
  `open_backed_operator_for(..., prefetch=False)`. The public functions have no
  such option.

## The first read of a file

A file that was not used for a while, or was just written, is not in the memory
of the operating system, and the first pass over it runs at the speed of the
disk. HDF5 asks for one small piece after the other. A network disk needs about
a millisecond for each, so it delivers only a tenth to a quarter of what it can.

On Linux, functions that read a backed matrix therefore ask the disk for the
next part ahead of time, by themselves. Results are the same, and the process
needs no more memory; the operating system holds up to about 200 MB that were
not used yet. A matrix that is loaded whole after it was written
(`normalize_anndata(layer_added=...)`) is read ahead only if twice its size is
free.

On the same machine as above, with a network disk of 1.3 GB/s and a file that is
not in memory:

| | before | now | file in memory |
| --- | ---: | ---: | ---: |
| `subset_anndata`, half of 200,000 cells (6 GB) | 41 s | 7 s | 3 s |
| `subset_anndata`, half of 1.5 million cells (88 GB) | 438 s | 97 s | 53 s |
| `compute_filter_masks`, 200,000 cells | 33 s | 17 s | 11 s |

- Files that are in memory already are read as fast as before.
- Chunked files, the normal case, need HDF5 1.10.10, 1.12.3, 1.14 or later.
  `actionet.build_info()` shows the version.
- What AnnData reads itself, for example when it opens a file with large `obsm`
  and `obsp`, is not covered. Neither are macOS and the values of a few single
  genes.

## Reading single genes

Functions that need a few columns of a backed CSR matrix (for example the
expression of marker genes) read the column indices of the whole matrix, but
only the values they need. On 200,000 cells with 519 million values this takes
0.6 s for one gene and 1.3 to 1.5 s for 10 to 100 (file in the page cache).

- A CSC file is much faster for this: only the requested columns are read
  (2 ms for 10 genes of 25,000 cells, against 0.16 s for CSR).
- Request many genes in one call rather than one by one: every call scans the
  indices again.
- Genes that are found in few cells profit most, if the file is stored in HDF5
  chunks of at most 1 MiB. `write_h5ad` stores sparse matrices in such chunks.

## Dense backed matrices are slow

A backed matrix that is stored **dense** (`/X` or a layer is a plain HDF5
array) works everywhere a sparse one does, with correct results. But the
speedups of this page are for sparse files. For a dense file:

- every pass of a solve reads the whole matrix again, zeros included; it is
  never kept in memory, whatever `backed_resident` says;
- nothing is read ahead, and Halko makes 12 passes for `run_svd` and 14 for
  `reduce_kernel` (30 components, default iterations);
- a column read loads full rows.

As an example, one pass over 25,000 cells x 31,728 genes in float32 (3.2 GB)
takes about 8 s, against about 0.25 s for the same matrix stored sparse. A
solve with Lanczos takes minutes.

This is a known limitation, and there is no plan to change it: expression
matrices are mostly zeros and are normally stored sparse. If yours is dense:

- store it as CSR before you open it backed, if it has many zeros:
  `adata.X = scipy.sparse.csr_matrix(adata.X)`, then `write_h5ad`;
- or load it (`adata.to_memory()`) if it fits in memory. Dense in-memory
  matrices are fast.

## Passes over the file, and the fused pass

Every product of a solve with a backed sparse matrix is one pass over the file
(or over the matrix kept in memory). With 30 components and Halko's 5 power
iterations:

| Halko on | `run_svd` | `reduce_kernel` | a correction, with its design product |
| --- | --- | --- | --- |
| a CSR file with at least as many cells as genes | 6 | 7 | 7 |
| a CSR file with fewer cells than genes, or a CSC file | 12 | 13 | 13 |

- **The fused pass.** For a CSR file with at least as many cells as genes, the
  two products of a power iteration, `S P` and `S' (S P)`, are computed in one
  pass over the file instead of two, with the same bits. Halko then needs one
  pass per power iteration. This happens by itself; there is nothing to set.
    - The results equal those of the two-pass solve up to rounding: 1e-14 in
      the singular values on 200,000 cells. They are the same for every thread
      count, chunk size and with or without resident mode.
    - Streamed, `run_svd` takes 13.1 s instead of 21.2 s on 200,000 cells at
      48 threads and 22.7 s instead of 31.6 s at 8; `reduce_kernel` 21.5 s
      instead of 27.3 s and 31.0 s instead of 37.6 s. With the matrix kept in
      memory it makes no difference.
    - A CSR file with **fewer cells than genes** is not fused. There Halko's
      one-pass variant would start from another sketch and give another
      approximation, with a less accurate cell embedding. Its results are
      bit for bit those of the two-pass solve.
    - A **CSC file** is read in blocks of columns and cannot fuse; a dense
      matrix does not either. So the same matrix stored by row and by column
      gives Halko results that differ in their last digits when it has at
      least as many cells as genes, and identical ones otherwise. For the
      same reason backed CSR and in-memory results differ in their last
      digits.
    - Code that opens an operator itself can turn the fused pass off with
      `open_backed_operator_for(..., fuse_normal=False)`; results are then
      bitwise those of in-memory input. `fuse_normal=True` is the default and
      cannot force a file with fewer cells than genes, or a CSC file, to
      fuse. The public functions have no such option.
- `reduce_kernel` makes one pass for the gene means. Its second setup product,
  and the one of a correction, are computed along with the first product of
  the solve, as extra columns, for Halko and for Lanczos. This saves a pass and
  changes no result. A correction therefore finds out during its solve, not
  before it, that a reduction was computed from other data; the error is the
  same.
- Lanczos makes one pass per product it needs and cannot fuse. The number depends
  on the data: 28 for `run_svd` and 33 to 41 for `reduce_kernel` on the real
  files measured here, and about twice as many on small synthetic data.

## Persistence and auto-write

::: actionet.io.persist
    options:
      members:
        - get_auto_persist
        - set_auto_persist

## Checkpoint

::: actionet.io.checkpoint
    options:
      members:
        - checkpoint_backed
        - copy_h5_group

## Subset

::: actionet.io.subset
    options:
      members:
        - materialize_backed
        - subset_backed_inplace

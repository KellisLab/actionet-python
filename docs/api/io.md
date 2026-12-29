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
| `checkpoint_backed(..., compact=True)` | `backed_write_chunk_size` |
| `decompress_backed_storage(...)` | `backed_write_chunk_size` |
| `subset_anndata(...)`, `apply_filter(...)` | `backed_write_chunk_size` |
| `filter_anndata(...)`, `normalize_anndata(...)` | `backed_write_chunk_size` |
| `materialize_backed(...)`, `subset_backed_inplace(...)` | `backed_write_chunk_size` |

`checkpoint_backed(..., compact=False)` does not compact the file, but it
still performs a same-directory atomic rewrite whenever there are pending
annotation updates. The user-supplied `backed_write_chunk_size` governs the
row batch of that annotation-append rewrite on every checkpoint, and
additionally governs the repack when `compact=True`.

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
modification time immediately before commit. Failures before commit remain
confined to the temporary file.

On very large outputs, the final `fsync` can take longer than serialization:
it is the point where the operating system must make buffered writes durable.
Private rewrite profiling reports this separately as `transaction_commit`
with `temp_fsync_s`; apparent HDF5 file size is not a reliable progress
indicator for contiguous datasets.

During the compatibility rollout, the private environment variable
`ACTIONET_BACKED_IO_ENGINE` accepts:

- `auto` (default): use native transfer for supported file-backed matrices and
  fall back before writing when capability inspection rejects a matrix;
- `native`: require native support for genuinely backed matrices;
- `python`: use the previous Python/SciPy transfer path.

An error after a native transfer begins aborts the transaction and is never
silently retried with the Python engine.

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

## Backed operators: views, shapes and open errors

Functions that stream a backed matrix (`run_svd`, `reduce_kernel`, the batch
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
  permissions) is raised at once, with HDF5's reason in the message.

```python
try:
    an.reduce_kernel(adata)
except an.io.BackedFileLockError:
    ...  # another process is writing the file; try again later
```

Operators are created only by the library (`open_backed_operator_for`,
`_core.create_backed_operator`); the operator classes have no constructor.
A closed operator raises `ValueError` ("operator is closed") when used.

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

## Subset

::: actionet.io.subset
    options:
      members:
        - materialize_backed
        - subset_backed_inplace

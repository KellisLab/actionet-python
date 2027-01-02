# I/O and backed mode

Lazy transforms, saving results to a backed file, backed subsets, and backed matrices opened
directly, with the warning and the error of backed reads. The
[backed mode guide](../guides/backed_mode.md) explains how backed objects are read and written.

<!-- api-summary -->

::: actionet.LazyTransform

::: actionet.create_lazy_transform

::: actionet.get_auto_persist

::: actionet.set_auto_persist

::: actionet.checkpoint_backed

::: actionet.materialize_backed

::: actionet.subset_backed_inplace

::: actionet.io.open_backed_operator_for

::: actionet.io.HDF5RuntimeWarning

## <code class="doc-symbol doc-symbol-heading doc-symbol-class"></code> BackedFileLockError { #actionet.io.BackedFileLockError }

Error raised when another handle holds a backed file that actionet opens.

`actionet.io.BackedFileLockError`, a subclass of `RuntimeError`. It is raised when actionet
cannot open a backed file for reading because another handle holds it: a writer in another
process, or a lock that `HDF5_USE_FILE_LOCKING` enforces. Functions that stream a backed `X`
(the solves, specificity, guide calling) and functions that rewrite the file (saving results,
subsets, normalization) can raise it. The open is tried several times, with a
short wait in between, before the error is raised; the message carries HDF5's reason. Other
failures to open the file (a missing file or layer, a file that is not HDF5, permissions) raise
`RuntimeError` at once.

A writer that opens the file in SWMR mode or in the newest HDF5 format (h5py's
`libver="latest"`) marks it as open, and the mark stays if that writer crashed;
`h5clear -s <file>` removes it. See
[backed operators](../guides/backed_mode.md#backed-operators-views-shapes-and-open-errors).

```python
try:
    an.reduce_kernel(adata)
except an.io.BackedFileLockError:
    ...  # another process is writing the file; try again later
```

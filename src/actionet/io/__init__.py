"""Backed HDF5 I/O for AnnData.

This subpackage groups all code that manages HDF5-backed AnnData state:

- `compression` — compression policy dataclass + h5ad introspection.
- `matrix_source` — unified matrix access abstraction (dense/sparse/backed).
- `operator` — factory for C++ `BackedDenseMatrixOperator` /
  `BackedSparseMatrixOperator` bindings; `BackedFileLockError`.
- `lazy_transform` — deferred normalization/scaling wrapper for backed matrices.
- `persist` — in-memory + eager disk write of annotation results.
- `checkpoint` — explicit flush + optional file compaction.
- `subset` — atomic row/column subsetting and view materialization.
- `anndata_io` — HDF5 primitives for writing annotation results.
"""

from ._hdf5_runtime import HDF5RuntimeWarning
from .checkpoint import checkpoint_backed, copy_h5_group  # noqa: F401
from .compression import (  # noqa: F401 (internal, importable by name)
    CompressionPolicy,
    format_compression_summary,
    get_matrix_compression_policy,
    get_storage_metadata_from_adata,
    get_storage_metadata_from_matrix,
    is_compressed_storage,
    sparse_group_format,
    write_sparse_csr_group_attrs,
)
from .lazy_transform import LazyTransform, create_lazy_transform
from .matrix_source import MatrixChunk, MatrixSource  # noqa: F401
from .operator import BackedFileLockError, open_backed_operator_for
from .persist import (  # noqa: F401 (the internal names)
    apply_inmemory_updates,
    coerce_nullable_strings_for_write,
    get_auto_persist,
    is_backed_adata,
    is_writable_backed,
    persist_updates,
    set_auto_persist,
)
from .subset import materialize_backed, subset_backed_inplace

# The public names of actionet.io; the other imports above serve the rest of the package.
__all__ = [
    "BackedFileLockError",
    "HDF5RuntimeWarning",
    "LazyTransform",
    "checkpoint_backed",
    "create_lazy_transform",
    "get_auto_persist",
    "materialize_backed",
    "open_backed_operator_for",
    "set_auto_persist",
    "subset_backed_inplace",
]

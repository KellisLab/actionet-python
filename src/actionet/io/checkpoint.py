"""Write a backed AnnData object to its file on request, and copy HDF5 groups."""

from __future__ import annotations

import warnings

from anndata import AnnData

from .anndata_io import _validate_results, collect_annotation_results, copy_h5_attrs
from .chunking import (
    DEFAULT_BACKED_WRITE_CHUNK_SIZE,
    validate_chunk_size,
)
from .object_writer import copy_plain
from .persist import _ensure_backed_writable, _real_layer_keys, is_backed_adata
from .rewrite import run_rewrite


def copy_h5_group(
    src_group,
    dst_group,
    *,
    chunk_size: int | None = None,
    preserve_compression: bool,
) -> None:
    """Copy the attributes and the members of an HDF5 group into another group.

    ACTIONet's own rewrites use :func:`actionet.io.object_writer.write_object`; this
    function stays for callers of the public name.

    Parameters
    ----------
    src_group, dst_group : h5py.Group
        The group to copy, and the group that receives its attributes and members.
    chunk_size : int, optional
        Deprecated and not used. A copy without filters writes large datasets in pieces of 64 MiB.
    preserve_compression : bool
        ``True`` copies the members as they are stored, with their filters. ``False``
        writes them without filters (compression, shuffle), with the same chunks.
    """
    if chunk_size is not None:
        warnings.warn(
            "copy_h5_group: chunk_size is not used and will be removed.",
            DeprecationWarning,
            stacklevel=2,
        )
    copy_h5_attrs(src_group, dst_group)
    for name in src_group:
        if preserve_compression:
            src_group.copy(name, dst_group, name=name)
        else:
            copy_plain(src_group[name], dst_group, name)


def checkpoint_backed(
    adata: AnnData,
    *,
    compact: bool = False,
    backed_write_chunk_size: int = DEFAULT_BACKED_WRITE_CHUNK_SIZE,
    validate: bool = False,
    verbose: bool = False,
) -> None:
    """Write a backed AnnData object, as it is in memory, to its file.

    This is the recommended way to save a backed AnnData object after direct
    edits, or after results that :func:`set_auto_persist` kept in memory.
    Unlike ``adata.write_h5ad()``, it replaces the file atomically and leaves
    the object open on it.

    Everything except ``X`` and ``raw.X`` is written from the object. A key or
    a column that was deleted from it is deleted from the file.

    Parameters
    ----------
    adata : AnnData
        A backed AnnData object opened in ``r+`` mode.
    compact : bool, optional (default: False)
        If ``True``, write a file without unused space.  This requires a full
        file copy and is expensive for large files.
    backed_write_chunk_size : int, optional (default: 16384)
        Maximum rows per batch when matrices are copied. Atlas-scale files may
        benefit from starting with ``32768``; larger values use proportionally
        more temporary memory.
    validate : bool, optional (default: False)
        Check the shapes and values of the annotations before writing.
    verbose : bool, optional (default: False)
        Print progress messages.

    Raises
    ------
    ValueError
        If *adata* is not backed or is opened read-only.
    """
    backed_write_chunk_size = validate_chunk_size(
        backed_write_chunk_size,
        name="backed_write_chunk_size",
    )
    if not is_backed_adata(adata):
        raise ValueError(
            "checkpoint_backed requires a backed AnnData object. "
            "Open with ad.read_h5ad(path, backed='r+')."
        )

    _ensure_backed_writable(adata)

    if validate:
        keys = {f"{slot}_keys": list(getattr(adata, slot).keys()) for slot in ("obsm", "varm", "obsp", "varp", "uns")}
        results = collect_annotation_results(
            adata,
            obs_columns=list(adata.obs.columns),
            var_columns=list(adata.var.columns),
            layers_keys=_real_layer_keys(adata),
            verbose=verbose,
            **keys,
        )
        _validate_results(str(adata.filename), results, verbose)
    if verbose:
        print(f"[INFO] Checkpointing to {adata.filename}")
    run_rewrite(adata, chunk_size=backed_write_chunk_size, compact=compact)

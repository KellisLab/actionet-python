"""Data import and backed HDF5 decompression utilities for AnnData."""

import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from scipy.io import mmread
from scipy.sparse import csr_matrix

from ..io.chunking import (
    DEFAULT_BACKED_WRITE_CHUNK_SIZE,
    validate_chunk_size,
)
from ..io.backed_adapter import BackedAnnDataAdapter, attach_values
from ..io.object_writer import is_filtered
from ..io.rewrite import run_rewrite

from .filter import filter_anndata


def import_anndata_generic(
    input_path: str,
    mtx_file: str,
    gene_annotations: str,
    sample_annotations: str,
    gene_headers: list[str] | None = None,
    sample_headers: list[str] | None = None,
    sep: str = "\t",
    prefilter: bool = False,
    prefil_params: dict | None = None,
) -> AnnData:
    """Python implementation of import.se.generic from R, using AnnData."""
    gene_path = os.path.join(input_path, gene_annotations)
    gene_table = pd.read_csv(gene_path, sep=sep, header=None, dtype=str)
    if gene_headers is not None:
        gene_table.columns = gene_headers
    gene_table.index = gene_table.iloc[:, 0].astype(str)
    gene_table.index.name = None

    sample_path = os.path.join(input_path, sample_annotations)
    sample_annots = pd.read_csv(sample_path, sep=sep, header=None, dtype=str)
    if sample_headers is not None:
        sample_annots.columns = sample_headers
    sample_annots.index = sample_annots.iloc[:, 0].astype(str)
    sample_annots.index.name = None

    mtx_path = os.path.join(input_path, mtx_file)
    matrix = mmread(mtx_path, spmatrix=True)
    if sp.issparse(matrix):
        X = matrix.tocsc(copy=False).transpose(copy=False)
    else:
        X = csr_matrix(np.asarray(matrix).T)
    adata = AnnData(X=X, obs=sample_annots, var=gene_table)
    adata.obs_names_make_unique(join="_")
    adata.var_names_make_unique(join="_")

    if prefilter and prefil_params is not None:
        adata = filter_anndata(
            adata,
            layer_name=None,
            min_cells_per_feat=prefil_params.get("min_cells_per_feat", None),
            min_feats_per_cell=prefil_params.get("min_feats_per_cell", None),
            min_umis_per_cell=prefil_params.get("min_umis_per_cell", None),
            max_umis_per_cell=prefil_params.get("max_umis_per_cell", None),
            filter_adata=True,
            inplace=False,
        )

    return adata


# ---------------------------------------------------------------------------
# Backed decompression helpers + public utility
# ---------------------------------------------------------------------------


def decompress_backed_storage(
    adata: AnnData,
    *,
    layer: str | None = None,
    scope: str = "matrix",
    output_file: str | None = None,
    backed_write_chunk_size: int = DEFAULT_BACKED_WRITE_CHUNK_SIZE,
    chunk_size: int | None = None,
    verbose: bool = True,
) -> AnnData | None:
    """Decompress backed AnnData storage in-place or into a copy.

    The new file holds the object as it is in memory, so edits made since the
    last write are saved too.

    Parameters
    ----------
    adata : AnnData
        Backed AnnData object.
    layer : str or None, optional (default: None)
        Layer to target when ``scope='matrix'``. ``None`` targets ``.X``.
    scope : {'matrix', 'file'}, optional (default: 'matrix')
        - ``'matrix'``: decompress only ``.X`` or one layer.
        - ``'file'``: rewrite the entire ``.h5ad`` uncompressed.
    output_file : str or None, optional
        If provided, write decompressed output to this path and return a new
        backed AnnData opened in ``r+`` mode. If ``None``, mutate in-place.
    backed_write_chunk_size : int, optional (default: 16384)
        Row/element chunk size used while copying dataset payloads.
        Atlas-scale rewrites may benefit from starting with ``32768``;
        larger values use proportionally more temporary memory.
    chunk_size : int or None, optional
        Older name of ``backed_write_chunk_size``; it takes precedence if given.
    verbose : bool, optional (default: True)
        Print a brief status line when work is done.

    Returns
    -------
    AnnData or None
        ``None`` for in-place updates; backed AnnData for copy mode.
    """
    if scope not in {"matrix", "file"}:
        raise ValueError("scope must be either 'matrix' or 'file'")

    if not bool(getattr(adata, "isbacked", False) and getattr(adata, "filename", None)):
        raise ValueError("decompress_backed_storage requires a backed AnnData object")

    if layer is not None and layer not in adata.layers:
        raise KeyError(f"Layer '{layer}' not found in backed file")
    chunk_size = validate_chunk_size(
        backed_write_chunk_size if chunk_size is None else chunk_size,
        name="backed_write_chunk_size",
    )
    adapter = BackedAnnDataAdapter(adata)
    target = "X" if layer is None else f"layers/{layer}"
    label = target if scope == "matrix" else "full file"
    inplace = output_file is None or os.path.realpath(output_file) == adapter.filename
    if inplace and not adapter.writable:
        raise ValueError(
            "In-place decompression requires backed mode 'r+'. "
            "Re-open with `ad.read_h5ad(path, backed=\"r+\")` or pass `output_file`."
        )
    if inplace and scope == "matrix":
        stored = adapter.file_handle.get(target)
        if stored is not None and not is_filtered(stored):
            if verbose:
                print(f"[decompress_backed_storage] already uncompressed: {target}")
            return None

    values = run_rewrite(
        adata,
        None if inplace else output_file,
        plain=(lambda path: True) if scope == "file" else (lambda path: path == target),
        chunk_size=chunk_size,
        keep=None if inplace else "copy",
    )
    if verbose:
        suffix = "" if inplace else f" -> {os.path.realpath(output_file)}"
        print(f"[decompress_backed_storage] decompressed: {label}{suffix}")
    return None if inplace else attach_values(None, os.path.realpath(output_file), values)

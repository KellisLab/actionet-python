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
    """Read a Matrix Market count matrix and its gene and cell tables into an `AnnData`.

    The matrix is genes x cells, as 10x Genomics writes it. It is stored transposed, cells x genes,
    in `X` as a CSR matrix. The first column of the gene table gives `var_names`, that of the cell
    table `obs_names`; repeated names are made unique by appending `"_1"`, `"_2"`, ... The files
    may be compressed (`.gz`).

    Parameters
    ----------
    input_path : str
        Directory of the three files.
    mtx_file : str
        Matrix Market file of the matrix, genes x cells, relative to `input_path`.
    gene_annotations : str
        Table of the genes, one line per row of the matrix and no header line, relative to
        `input_path`.
    sample_annotations : str
        Table of the cells, one line per column of the matrix and no header line, relative to
        `input_path`.
    gene_headers : list of str or None
        Names of the columns of the gene table. `None` names them `0`, `1`, ...;
        `write_h5ad` does not accept such names.
    sample_headers : list of str or None
        Names of the columns of the cell table, as `gene_headers`.
    sep : str
        Column separator of the two tables.
    prefilter : bool
        Filter the cells and genes with [`filter_anndata`][actionet.filter_anndata] and the
        thresholds in `prefil_params`.
    prefil_params : dict or None
        Thresholds for `prefilter`, by name: any of `"min_cells_per_feat"`,
        `"min_feats_per_cell"`, `"min_umis_per_cell"` and `"max_umis_per_cell"`. Other keys are
        ignored. `None` filters nothing, also with `prefilter=True`.

    Returns
    -------
    AnnData
        Cells x genes, in memory. `obs` and `var` hold the columns of the tables, as strings.

    Raises
    ------
    ValueError
        If a table does not have one line per row or column of the matrix, or `gene_headers` or
        `sample_headers` does not have one name per column.

    Warns
    -----
    UserWarning
        If names repeat; they are made unique all the same.

    Examples
    --------
    >>> import actionet as an
    >>> adata = an.import_anndata_generic(
    ...     "sample1", "matrix.mtx.gz", "features.tsv.gz", "barcodes.tsv.gz",
    ...     gene_headers=["gene_id", "gene_name", "feature_type"], sample_headers=["barcode"],
    ... )
    """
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
# Backed decompression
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
    """Rewrite the file of a backed `AnnData` with a matrix, or all of it, uncompressed.

    The many passes of a solve read an uncompressed matrix faster. The new file holds the object
    as it is in memory ([what a rewrite stores][what-a-backed-file-contains-after-a-rewrite]).
    In place with `scope="matrix"`, nothing is written if the matrix is not compressed.

    Parameters
    ----------
    adata : AnnData
        Backed; opened with `"r+"` to decompress in place.
    layer : str or None
        Layer to decompress with `scope="matrix"`. `None` decompresses `X`.
    scope : str
        `"matrix"` decompresses `X` or `layer`; `"file"` writes every array of the file
        uncompressed.
    output_file : str or None
        File to write the result to; `adata` and its file are unchanged. `None`, or the file of
        `adata`, decompresses in place.
    backed_write_chunk_size : int
        Largest number of rows (columns of a CSC file) that a rewrite of a backed file copies
        at a time. `16384` by default.
    chunk_size : int or None
        Alias of `backed_write_chunk_size`; replaces it if given.
    verbose : bool
        Print a status line.

    Returns
    -------
    AnnData or None
        `None` in place; otherwise the backed object of `output_file`, opened with `"r+"`.

    Raises
    ------
    ValueError
        If `adata` is not backed, or is a view of a backed object; if `adata` was opened
        read-only and `output_file` is `None`; for an unknown `scope`.
    KeyError
        If `layer` is not in `adata.layers`.
    actionet.io.BackedFileLockError
        If another process holds the backed file.
    """
    if scope not in {"matrix", "file"}:
        raise ValueError("scope must be either 'matrix' or 'file'")

    if not bool(getattr(adata, "isbacked", False) and getattr(adata, "filename", None)):
        raise ValueError("decompress_backed_storage requires a backed AnnData object")

    if layer is not None and layer not in adata.layers:
        raise KeyError(f"Layer '{layer}' not found in backed file")
    # `chunk_size` is the former name of `backed_write_chunk_size`, kept for existing callers.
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
        # Any HDF5 filter (shuffle, checksum) counts as compression. Without one nothing is written,
        # so edits of the object since the last write stay unsaved.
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

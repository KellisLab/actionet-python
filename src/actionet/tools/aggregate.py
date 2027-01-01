"""Grouped sums, means and variances of matrices and `AnnData` objects, and matrix sums."""

from typing import Literal, Optional, Union

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from anndata.utils import make_index_unique

from .._warnings import warn
from .. import _core
from .._keys import missing_key
from ..io.backed_adapter import is_file_handle
from .anndata import label_array


def _check_group_vec_missing(group_vec: np.ndarray) -> None:
    """Check for missing values in group vector."""
    if pd.isna(group_vec).any():
        raise ValueError("NA values in group_vec.")


def _group_labels(frame: pd.DataFrame, by: list[str], where: str) -> np.ndarray:
    """The group of each row: its values in the columns *by* as strings, joined with "_"."""
    for column in by:
        n_missing = int(frame[column].isna().sum())
        if n_missing:
            raise ValueError(
                f"Column '{column}' of {where} has {n_missing} missing value(s). Fill them, or leave these "
                "rows out, before aggregating."
            )
    values = frame[by].astype(str)
    if len(by) == 1:
        return values[by[0]].to_numpy(dtype=object)
    # Groups are combinations of values: "a_b" with "c" is not "a" with "b_c", though both are "a_b_c".
    codes = values.groupby(by, sort=True).ngroup().to_numpy()
    first = np.unique(codes, return_index=True)[1]
    joined = values.iloc[first].agg("_".join, axis=1).to_numpy(dtype=object)
    if len(set(joined)) < len(joined):
        repeated = sorted({name for name in joined if list(joined).count(name) > 1})
        joined = make_index_unique(pd.Index(joined, dtype=object)).to_numpy(dtype=object)
        warn(
            f"Different combinations of {by} have the same joined label ({', '.join(repeated)}); "
            "a number was appended to the labels to keep the groups apart.",
            UserWarning,
        )
    return joined[codes]


def _matrix_in_memory(adata: AnnData, layer: Optional[str]):
    """`X` or a layer as an array: the grouped statistics of the C++ core take arrays only.

    A backed `X` (or a layer that is a handle into the file) is read once, whole, instead of
    once per statistic (dense) or not at all (anndata's sparse datasets are not arrays).
    """
    X = adata.layers[layer] if layer is not None else adata.X  # aggregate_anndata checked the key
    if is_file_handle(X):
        X = X[()] if isinstance(X, h5py.Dataset) else X.to_memory()
    return X


def _as_csr_sorted(X: sp.spmatrix) -> sp.csr_matrix:
    """Return sparse matrix in canonical CSR form with sorted indices."""
    if not sp.isspmatrix_csr(X):
        X = X.tocsr()
    if not X.has_sorted_indices:
        X.sort_indices()
    return X


def aggregate_matrix(
    X: Union[np.ndarray, sp.spmatrix],
    group_vec: Union[np.ndarray, list],
    axis: int = 1,
    method: Literal["sum", "mean", "var"] = "sum",
    return_sparse: bool = False,
    return_inverse: bool = False,
) -> Union[np.ndarray, sp.spmatrix, tuple]:
    """Compute the sum, mean or variance of each group of rows or columns of a matrix.

    Parameters
    ----------
    X : numpy.ndarray or scipy.sparse.spmatrix
        Matrix in memory, dense or sparse (any format, matrix or array).
    group_vec : array_like
        Group label of each column (`axis=1`) or row (`axis=0`). Must have no missing values.
    axis : int
        `1` aggregates columns (the result is rows x groups), `0` aggregates rows (groups x
        columns).
    method : str
        One of `"sum"`, `"mean"` or `"var"`.
        Statistic of each group. `"var"` is the sample variance (`ddof=1`), `0` for a group of
        one.
    return_sparse : bool
        Return a [`csr_matrix`][scipy.sparse.csr_matrix] if `X` is sparse. Ignored for a dense
        `X`.
    return_inverse : bool
        Also return the group labels and the group of each element of `group_vec` (see
        Returns).

    Returns
    -------
    numpy.ndarray or scipy.sparse.csr_matrix or tuple
        The aggregated matrix, float64, with the groups in the order of their sorted labels.
        With `return_inverse=True`, the tuple `(aggregated, inverse, labels)`: `labels` holds
        the sorted labels, and `inverse` the index in `labels` of each element of `group_vec`,
        as from [`numpy.unique`][numpy.unique].

    Raises
    ------
    ValueError
        If `axis` or `method` is not one of the choices; if the length of `group_vec` is not
        the number of columns (`axis=1`) or rows (`axis=0`) of `X`; if `group_vec` has missing
        values.

    See Also
    --------
    - [`aggregate_anndata`][actionet.aggregate_anndata]: Aggregate the cells or genes of an
      `AnnData`.
    """
    if axis not in (0, 1):
        raise ValueError("axis must be 0 (aggregate rows) or 1 (aggregate columns).")
    if method not in ("sum", "mean", "var"):
        raise ValueError("method must be 'sum', 'mean', or 'var'.")

    group_vec = label_array(group_vec)
    _check_group_vec_missing(group_vec)

    expected_len = X.shape[axis]
    if group_vec.shape[0] != expected_len:
        raise ValueError(
            f"Length of group_vec ({group_vec.shape[0]}) does not match the number of "
            f"{'columns' if axis == 1 else 'rows'} ({expected_len}) in X."
        )

    unique_labels, inverse = np.unique(group_vec, return_inverse=True)
    labels = (inverse.astype(np.int64) + 1).astype(np.float64)
    core_axis = 1 - axis  # the core takes the axis that is kept

    if sp.issparse(X):
        if return_sparse:
            if method == "sum":
                result = _as_csr_sorted(_core.compute_grouped_sums_sparse2(X, labels, core_axis))
                return (result, inverse, unique_labels) if return_inverse else result
            if method == "mean":
                result = _as_csr_sorted(_core.compute_grouped_means_sparse2(X, labels, core_axis))
                return (result, inverse, unique_labels) if return_inverse else result
            result = _as_csr_sorted(_core.compute_grouped_vars_sparse2(X, labels, core_axis))
            return (result, inverse, unique_labels) if return_inverse else result

        if method == "sum":
            result = _core.compute_grouped_sums_sparse(X, labels, core_axis)
            return (result, inverse, unique_labels) if return_inverse else result
        if method == "mean":
            result = _core.compute_grouped_means_sparse(X, labels, core_axis)
            return (result, inverse, unique_labels) if return_inverse else result
        result = _core.compute_grouped_vars_sparse(X, labels, core_axis)
        return (result, inverse, unique_labels) if return_inverse else result

    X = np.asarray(X, dtype=np.float64)
    if method == "sum":
        result = _core.compute_grouped_sums_dense(X, labels, core_axis)
        return (result, inverse, unique_labels) if return_inverse else result
    if method == "mean":
        result = _core.compute_grouped_means_dense(X, labels, core_axis)
        return (result, inverse, unique_labels) if return_inverse else result
    result = _core.compute_grouped_vars_dense(X, labels, core_axis)
    return (result, inverse, unique_labels) if return_inverse else result


def _count_nonzero_grouped(
    X: Union[np.ndarray, sp.spmatrix],
    group_labels: np.ndarray,
    axis: int,
    todense: bool,
    return_inverse: bool = False,
) -> Union[np.ndarray, sp.spmatrix, tuple]:
    """Count nonzero entries by group. Used by `aggregate_anndata`."""
    if sp.issparse(X):
        if todense:
            X_bool = X.toarray() != 0
            return aggregate_matrix(
                X_bool.astype(np.float64),
                group_labels,
                axis=axis,
                method="sum",
                return_sparse=False,
                return_inverse=return_inverse,
            )
        X_nz = X.copy()
        X_nz.data = np.ones_like(X_nz.data)
        return aggregate_matrix(
            X_nz,
            group_labels,
            axis=axis,
            method="sum",
            return_sparse=True,
            return_inverse=return_inverse,
        )

    X_bool = np.asarray(X) != 0
    return aggregate_matrix(
        X_bool.astype(np.float64),
        group_labels,
        axis=axis,
        method="sum",
        return_sparse=False,
        return_inverse=return_inverse,
    )


def aggregate_anndata(
    adata: AnnData,
    by: Union[str, list[str]],
    func: Union[str, list, None] = None,
    layer: Optional[str] = None,
    min_count: int = 0,
    axis: int = 0,
    todense: bool = False,
) -> AnnData:
    """Aggregate the cells or genes of an `AnnData` by the groups of `obs` or `var` columns.

    Computes statistics of each group (sums, means, variances, nonzero counts) and returns them
    as the layers of a new `AnnData`, with one row (`axis=0`) or column (`axis=1`) per group.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed. The matrix of a backed object is read into memory
        whole.
    by : str or list of str
        Column of `adata.obs` (`axis=0`) or `adata.var` (`axis=1`) that defines the groups.
        With several columns, each combination of their values is a group, labeled by the
        values joined with `"_"` (and a number, if two combinations give the same label). Values
        are compared as strings and must not be missing.
    func : str or list of str or None
        Statistics to compute, each stored in its own layer: `"sum"`, `"mean"`, `"var"` (the
        sample variance, `ddof=1`, `0` for a group of one) and `"count_nonzero"` (the number
        of nonzero entries; of a sparse matrix with `todense=False`, the stored entries).
        `None` computes all four.
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]).
    min_count : int
        Leave out the groups with fewer than `min_count` members, with a warning.
    axis : int
        `0` aggregates cells (rows), `1` aggregates genes (columns).
    todense : bool
        Store dense layers for a sparse matrix. If `False`, a sparse matrix gives sparse (CSR)
        layers and a dense one dense layers.

    Returns
    -------
    AnnData
        A new `AnnData` in memory, groups x genes (`axis=0`) or cells x groups (`axis=1`),
        with the groups in the order of their sorted labels and `X` set to `None`:

        - `layers[f]` for each `f` in `func`: the statistic, float64, sparse or dense (see
          `todense`).
        - `obs` (`axis=0`): indexed by the group labels, with the `by` columns and `n_obs`,
          the number of cells of each group. `var` is a copy of `adata.var`.
        - `var` (`axis=1`): the same for the groups of genes, with `n_var`. `obs` is a copy
          of `adata.obs`.

    Raises
    ------
    ValueError
        If `func` holds an unknown statistic, `axis` is not `0` or `1`, or a `by` column has
        missing values; if a column of `by` is
        missing, or `layer` is not in `adata.layers`.

    Warns
    -----
    UserWarning
        If groups are left out because of `min_count`, or labels of combinations repeat.

    See Also
    --------
    - [`aggregate_matrix`][actionet.aggregate_matrix]: Aggregate the rows or columns of a matrix.

    Examples
    --------
    >>> import actionet as an
    >>> pseudobulk = an.aggregate_anndata(adata, by="sample", func="sum")
    >>> pseudobulk.layers["sum"]  # samples x genes
    """
    if func is None:
        func = ["sum", "mean", "var", "count_nonzero"]
    elif isinstance(func, str):
        func = [func]
    elif not isinstance(func, list):
        raise TypeError(f"func must be a string, list of strings, or None, got {type(func)}")

    valid_funcs = ["sum", "mean", "var", "count_nonzero"]
    for f in func:
        if not isinstance(f, str):
            raise TypeError(f"All elements in func must be strings, got {type(f)}")
        if f not in valid_funcs:
            raise ValueError(
                f"Invalid aggregation function '{f}'. "
                f"Must be one of {valid_funcs}"
            )

    if isinstance(by, str):
        by = [by]
    elif not isinstance(by, list):
        raise TypeError(f"by must be a string or list of strings, got {type(by)}")

    if axis not in (0, 1):
        raise ValueError("axis must be 0 (obs) or 1 (var)")

    metadata_df = adata.obs if axis == 0 else adata.var
    for column in by:
        if column not in metadata_df.columns:
            raise missing_key("Column", column, "adata.obs" if axis == 0 else "adata.var", metadata_df.columns)
    if layer is not None and layer not in adata.layers:
        raise missing_key("Layer", layer, "adata.layers", adata.layers.keys())

    group_labels = _group_labels(metadata_df, by, "adata.obs" if axis == 0 else "adata.var")

    if min_count > 0:
        unique_labels, inverse = np.unique(group_labels, return_inverse=True)
        group_counts = np.bincount(inverse, minlength=len(unique_labels))
        keep_mask = group_counts >= min_count
        if not keep_mask.all():
            dropped = unique_labels[~keep_mask]
            dropped_list = ", ".join(map(str, dropped))
            warn(
                f"{len(dropped)} group(s) with fewer than {min_count} members are left out: {dropped_list}.",
                UserWarning,
            )
            keep_labels = unique_labels[keep_mask]
            axis_mask = np.isin(group_labels, keep_labels)
            if axis == 0:
                adata = adata[axis_mask, :]
            else:
                adata = adata[:, axis_mask]
            metadata_df = adata.obs if axis == 0 else adata.var
            group_labels = group_labels[axis_mask]

    # Read once the groups are known: of a backed object, a view reads only the rows kept.
    X = _matrix_in_memory(adata, layer)

    unique_labels, inverse = np.unique(group_labels, return_inverse=True)
    group_counts = np.bincount(inverse, minlength=len(unique_labels))

    layers_dict = {}
    for f in func:
        if f == "count_nonzero":
            X_agg = _count_nonzero_grouped(
                X,
                group_labels,
                axis=axis,
                todense=todense,
                return_inverse=False,
            )
        else:
            return_sparse = sp.issparse(X) and not todense
            X_agg = aggregate_matrix(
                X,
                group_labels,
                axis=axis,
                method=f,
                return_sparse=return_sparse,
                return_inverse=False,
            )
        layers_dict[f] = X_agg

    agg_metadata_df = metadata_df[by].copy()
    agg_metadata_df["_group_label"] = group_labels
    agg_metadata_df = (
        agg_metadata_df
        .drop_duplicates(subset="_group_label")
        .set_index("_group_label")
        .loc[list(unique_labels)]
        .reset_index(drop=True)
    )
    agg_metadata_df.index = list(unique_labels)

    count_col = "n_obs" if axis == 0 else "n_var"
    agg_metadata_df[count_col] = group_counts

    if axis == 0:
        adata_agg = AnnData(X=None, obs=agg_metadata_df, var=adata.var.copy())
    else:
        adata_agg = AnnData(X=None, obs=adata.obs.copy(), var=agg_metadata_df)

    adata_agg.layers.update(layers_dict)

    return adata_agg


def matrix_sums(
    adata: AnnData,
    axis: Optional[int] = None,
    layer: Optional[str] = None,
    nonzero: bool = False,
    backed_chunk_size: int = 8192,
) -> Union[np.ndarray, np.floating, np.integer]:
    """Compute the row, column or total sums, or nonzero counts, of `X` or a layer.

    Works on in-memory and backed objects alike; a backed `X` is read from its file in blocks
    (see Notes).

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    axis : int or None
        `1` gives one value per cell (row), `0` one per gene (column), and `None` the total of
        the matrix.
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]).
    nonzero : bool
        Count the nonzero entries instead of summing the values. Of a sparse matrix, the
        stored entries are counted, explicit zeros included.
    backed_chunk_size : int
        Largest number of rows in a block that is read at a time (see Notes).

    Returns
    -------
    numpy.ndarray or numpy.float64 or numpy.int64
        The sums as float64, or the counts as int64: an array of length `adata.n_obs`
        (`axis=1`) or `adata.n_vars` (`axis=0`), or a scalar (`axis=None`).

    Raises
    ------
    ValueError
        If `axis` is not `0`, `1` or `None`; if `layer` is not in `adata.layers`.

    Notes
    -----
    The sums of a backed sparse `X` with `axis=1` or `None` are one pass over its file, in
    small pieces. For the other results it is read in blocks of `backed_chunk_size` rows; a CSC
    matrix is then read whole for each block, and takes the memory of the whole matrix.
    """
    if axis not in (0, 1, None):
        raise ValueError("axis must be 0, 1, or None.")

    from ..io.matrix_source import MatrixSource
    source = MatrixSource(adata, layer=layer)

    if nonzero:
        if axis == 1:
            return source.nnz_row_counts(chunk_size=backed_chunk_size)
        if axis == 0:
            return source.nnz_col_counts(chunk_size=backed_chunk_size)
        return source.nnz_row_counts(chunk_size=backed_chunk_size).sum()

    if axis == 1:
        return source.row_sums(chunk_size=backed_chunk_size)
    if axis == 0:
        return source.col_sums(chunk_size=backed_chunk_size)
    return source.row_sums(chunk_size=backed_chunk_size).sum()

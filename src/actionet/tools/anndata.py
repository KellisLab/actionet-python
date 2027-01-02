"""Helpers that take matrices, networks and arguments from an `AnnData` for the C++ core."""


import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from .._keys import missing_key
from .._warnings import warn


def anndata_to_matrix(
    adata: AnnData,
    layer: str | None = None,
    transpose: bool = False,
) -> np.ndarray | sp.spmatrix:
    """Return `X` or a layer of an `AnnData`, cells x genes.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]).
    transpose : bool
        Deprecated. Return the matrix transposed, genes x cells; a sparse one as a CSR copy.
        Not for the `X` of a backed `adata` that is not a view.

    Returns
    -------
    numpy.ndarray or scipy.sparse.spmatrix
        The matrix of `adata`, not a copy. Of a backed `adata` that is not a view, `X` is
        returned as its handle into the file (`anndata.abc.CSRDataset`, `anndata.abc.CSCDataset`
        or `h5py.Dataset`), which is not loaded; of a view of one, `X` is read into memory. A
        layer that is a handle into a file is loaded into memory.

    Raises
    ------
    ValueError
        If `layer` is not in `adata.layers`; if `transpose=True` for the `X` of a backed `adata`
        that is not a view.

    Warns
    -----
    DeprecationWarning
        If `transpose=True`.
    """
    if layer is not None and layer not in adata.layers:
        raise missing_key("Layer", layer, "adata.layers", adata.layers.keys())
    from ..io.backed_adapter import is_file_handle

    X = adata.X if layer is None else adata.layers[layer]
    # The C++ core takes arrays only. A backed X is returned as its handle: the callers in
    # the package read a backed X through a backed operator and call this only otherwise.
    if layer is not None and is_file_handle(X):
        X = X[()] if isinstance(X, h5py.Dataset) else X.to_memory()

    # transpose is kept for old callers: the C++ core takes cells x genes as it is.
    if transpose:
        warn(
            "transpose=True is deprecated; the C++ core now accepts native "
            "cells × genes orientation and no transpose is needed.",
            DeprecationWarning,
        )
        if is_file_handle(X):
            raise ValueError(
                "transpose=True does not support the X of a backed AnnData, which is returned as "
                "its handle into the file. Read it into memory first, for example with "
                "adata.to_memory()."
            )
        X = X.T.tocsr() if sp.issparse(X) else X.T

    return X


def resolve_network(adata: AnnData, network_key: str):
    """Return ``adata.obsp[network_key]`` after validating presence.

    Raises a ``ValueError`` with a consistent message when the key is
    missing from ``adata.obsp``. Used by all functions that consume a
    precomputed cell-cell network.
    """
    if network_key not in adata.obsp:
        raise ValueError(
            f"Network '{network_key}' not found. Run build_network first."
        )
    return adata.obsp[network_key]


def require_copyable(adata: AnnData, inplace: bool, context: str, *, return_raw: bool = False) -> None:
    """Raise at once if the results cannot be stored in ``adata``, instead of after the computation.

    Nothing is stored with ``return_raw``. Otherwise a backed object cannot be copied
    (``inplace=False``), a view of one cannot hold results, and one that was opened read-only holds
    them only with auto-persist off.
    """
    from ..io.backed_adapter import BackedAnnDataAdapter
    from ..io.persist import get_auto_persist, is_backed_adata

    if return_raw or not is_backed_adata(adata):
        return
    if adata.is_view:
        raise ValueError(
            f"{context}: backed AnnData views are not supported, because a view cannot store results. "
            "Subset the file with subset_anndata(), make the view an object of its own with "
            "materialize_backed(), or load it into memory with adata.to_memory()."
        )
    if inplace and get_auto_persist(adata) and not BackedAnnDataAdapter(adata).writable:
        raise ValueError(
            f"{context}: the backed AnnData was opened read-only, so the results cannot be saved to its "
            "file. Re-open it with backed='r+', or keep the results in the object only with "
            "set_auto_persist(adata, False)."
        )
    if not inplace:
        raise ValueError(
            f"{context}(inplace=False) does not support backed AnnData: anndata cannot "
            "copy a backed object without a target filename. Use inplace=True, or load the "
            "data into memory first with adata.to_memory()."
        )


def norm_method_to_int(norm_method) -> int:
    """Translate the ``norm_method`` argument into the C++ integer code.

    Accepts ``"pagerank"`` (=> ``0``), ``"pagerank_sym"`` (=> ``2``), or an
    integer in ``{0, 1, 2}`` (excluding booleans and floats). Kept in one place
    so all diffusion call sites agree on the encoding.
    """
    if isinstance(norm_method, str):
        codes = {"pagerank": 0, "pagerank_sym": 2}
        if norm_method not in codes:
            raise ValueError(
                f"Invalid norm_method '{norm_method}'. Must be 'pagerank', 'pagerank_sym', or an integer in {{0, 1, 2}}."
            )
        return codes[norm_method]
    if isinstance(norm_method, (int, np.integer)) and not isinstance(norm_method, (bool, np.bool_)):
        code = int(norm_method)
        if code in (0, 1, 2):
            return code
    raise ValueError(
        f"Invalid norm_method {norm_method!r}. Must be 'pagerank', 'pagerank_sym', or an integer in {{0, 1, 2}}."
    )


def label_array(labels) -> np.ndarray:
    """``np.asarray`` of labels that keeps missing values: numpy turns NaN in a list of str into "nan"."""
    array = np.asarray(labels)
    if array.dtype.kind == "U" and not hasattr(labels, "dtype"):
        values = np.asarray(labels, dtype=object)
        if pd.isna(values).any():
            return values
    return array


def unlabeled_mask(labels) -> np.ndarray:
    """Which labels mean "no label": missing values and negative integers, as for the specificity."""
    series = pd.Series(labels)
    missing = series.isna().to_numpy()
    values = series.cat.categories if isinstance(series.dtype, pd.CategoricalDtype) else series
    if pd.api.types.is_integer_dtype(values.dtype):
        missing = missing | (series.astype(object).where(~missing, 0).to_numpy() < 0)
    return missing


def as_plain_labels(labels):
    """Coerce a pandas Categorical / Series to a plain ndarray of its values.

    A pandas ``Categorical`` (or any array-like exposing ``.categories``)
    carries a category order that can differ from lexicographic. Downstream
    code that re-builds a Categorical from the raw values needs the plain
    values so the rebuilt Categorical uses a deterministic (lexicographic)
    order. This helper is a no-op for objects that don't expose
    ``.categories``.
    """
    if hasattr(labels, "categories"):
        return np.asarray(labels)
    return labels

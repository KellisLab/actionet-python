"""Helpers that take matrices, networks and arguments from an `AnnData` for the C++ core."""

import warnings
from typing import Optional, Union

import h5py
import numpy as np
import scipy.sparse as sp
from anndata import AnnData


def anndata_to_matrix(
    adata: AnnData,
    layer: Optional[str] = None,
    transpose: bool = False,
) -> Union[np.ndarray, sp.spmatrix]:
    """Return `X` or a layer of an `AnnData`, cells x genes.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]).
    transpose : bool
        Deprecated. Return the matrix transposed, genes x cells; a sparse one as CSR.

    Returns
    -------
    numpy.ndarray or scipy.sparse.spmatrix
        The matrix of `adata`, not a copy. Of a backed `adata`, `X` is returned as its handle
        into the file (`anndata.abc.CSRDataset`, `anndata.abc.CSCDataset` or `h5py.Dataset`),
        which is not loaded; a layer that is a handle into a file is loaded into memory.

    Raises
    ------
    KeyError
        If `layer` is not in `adata.layers`.

    Warns
    -----
    DeprecationWarning
        If `transpose=True`.
    """
    X = adata.X if layer is None else adata.layers[layer]
    if layer is not None:
        from ..io.backed_adapter import is_file_handle

        # The C++ core takes arrays only. A backed X is returned as its handle: the callers in
        # the package read a backed X through a backed operator and call this only otherwise.
        if is_file_handle(X):
            X = X[()] if isinstance(X, h5py.Dataset) else X.to_memory()

    # transpose is kept for old callers: the C++ core takes cells x genes as it is.
    if transpose:
        warnings.warn(
            "transpose=True is deprecated; the C++ core now accepts native "
            "cells × genes orientation and no transpose is needed.",
            DeprecationWarning,
            stacklevel=2,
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


def require_copyable(adata: AnnData, inplace: bool, context: str) -> None:
    """Raise at once if ``inplace=False`` cannot work, instead of after the computation."""
    from ..io.persist import is_backed_adata

    if not inplace and is_backed_adata(adata):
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

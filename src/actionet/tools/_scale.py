"""Matrix scaling: `scale` centers and scales columns, `l1_norm_scale` normalizes L1 norms."""

from typing import Literal, Union

import numpy as np
import scipy.sparse as sp


def l1_norm_scale(
    X: Union[np.ndarray, sp.spmatrix],
    axis: Literal[0, 1] = 1,
) -> Union[np.ndarray, sp.spmatrix]:
    """Scale the rows or columns of a matrix to have L1 norm 1.

    Parameters
    ----------
    X : np.ndarray or sp.spmatrix
        Input matrix (dense or sparse).
    axis : int
        One of `0` or `1`.
        Axis to normalize (0=columns, 1=rows).

    Returns
    -------
    np.ndarray or sp.spmatrix
        L1-normalized matrix of the same type as input.
    """
    if sp.issparse(X):
        if axis == 1:
            X = X.tocsr(copy=True)
            norms = np.abs(X).sum(axis=1).A1
            norms[norms == 0] = 1
            X = X.multiply(1 / norms[:, None])
        else:
            X = X.tocsc(copy=True)
            norms = np.abs(X).sum(axis=0).A1
            norms[norms == 0] = 1
            X = X.multiply(1 / norms)
        return X
    X = np.asarray(X, dtype=np.float64)
    norms = np.abs(X).sum(axis=axis, keepdims=True)
    norms[norms == 0] = 1
    return X / norms


def scale(
    X,
    center: Union[bool, np.ndarray] = True,
    scale: Union[bool, np.ndarray] = True,
) -> np.ndarray:
    """Center and scale the columns of a matrix.

    Each column has its mean subtracted and is divided by its standard deviation, or by the
    values given in `center` and `scale`.

    Parameters
    ----------
    X : array_like
        Matrix to scale, or a vector, which is scaled as one column. A sparse matrix is made
        dense.
    center : bool or array_like
        `True` subtracts the mean of each column, an array subtracts its values (one per
        column), and `False` subtracts nothing.
    scale : bool or array_like
        `True` divides each column by its standard deviation (`ddof=1`), also with
        `center=False`; an array divides by its values (one per column), and `False` by
        nothing. A divisor of `0` is replaced by `1`: a constant column is not scaled.

    Returns
    -------
    numpy.ndarray
        The scaled matrix, float64, of the shape of `X`. A `NaN` in a column makes the whole
        column `NaN` when its mean or standard deviation is computed.

    Raises
    ------
    ValueError
        If `center` or `scale` is an array whose length is not the number of columns.
    """
    if sp.issparse(X):
        X = np.asarray(X.toarray(), dtype=np.float64)
    else:
        X = np.asarray(X, dtype=np.float64)

    squeezed = X.ndim == 1
    if squeezed:
        X = X[:, np.newaxis]
    elif X.ndim == 0:
        return X

    n_cols = X.shape[1]

    if isinstance(center, bool):
        center_vals = X.mean(axis=0) if center else np.zeros(n_cols)
    else:
        center_vals = np.asarray(center, dtype=np.float64).ravel()
        if center_vals.shape[0] != n_cols:
            raise ValueError("Length of center does not match number of columns")

    if isinstance(scale, bool):
        scale_vals = X.std(axis=0, ddof=1) if scale else np.ones(n_cols)
    else:
        scale_vals = np.asarray(scale, dtype=np.float64).ravel()
        if scale_vals.shape[0] != n_cols:
            raise ValueError("Length of scale does not match number of columns")

    scale_vals = np.where(scale_vals == 0, 1, scale_vals)

    result = (X - center_vals) / scale_vals
    return result.ravel() if squeezed else result

"""Advanced ACTIONet functions for lower-level control."""

import warnings
from typing import Optional, List, Union
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from .. import _core
from ..io.persist import persist_updates


def _check_k_range(k_min: int, k_max: int) -> None:
    if k_min < 2 or (k_max != -1 and k_max < k_min):
        raise ValueError(
            f"Expected 2 <= k_min <= k_max (or k_max=-1), got k_min={k_min}, k_max={k_max}."
        )


def _check_aa_settings(max_iter: int, tolerance: float) -> None:
    if max_iter < 1:
        raise ValueError(f"max_iter must be at least 1, got {max_iter}.")
    if np.isnan(tolerance):
        raise ValueError("tolerance must not be NaN.")


def _check_finite(**arrays) -> None:
    """Reject NaN and infinite values, which would spread through the results without an error."""
    for name, value in arrays.items():
        if sp.issparse(value):
            data = np.asarray(value.data)
            if data.dtype.kind == "f" and not np.isfinite(data).all():
                raise ValueError(f"{name} has NaN or infinite values.")
            continue
        arr = np.asarray(value)
        if arr.dtype.kind == "f":
            if not np.isfinite(arr).all():
                raise ValueError(f"{name} has NaN or infinite values.")
        elif arr.dtype.kind not in ("i", "u", "b"):
            try:
                coerced = np.asarray(arr, dtype=np.float64)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(coerced).all():
                raise ValueError(f"{name} has NaN or infinite values.")


def _warn_if_k_max_lowered(k_max: int, k_max_effective: int, S_r: np.ndarray, stacklevel: int = 3) -> None:
    """Report that an explicit *k_max* was more than *S_r* (cells x components) supports."""
    if k_max == -1 or k_max_effective >= k_max:
        return
    rank = f" and rank {k_max_effective}" if k_max_effective < min(S_r.shape) else ""
    warnings.warn(
        f"k_max={k_max} was lowered to {k_max_effective}, the most archetypes a reduction with "
        f"n_components={S_r.shape[1]}{rank} ({S_r.shape[0]} cells) can separate.",
        UserWarning,
        stacklevel=stacklevel,
    )


def run_archetypal_analysis(
    data: np.ndarray,
    W0: np.ndarray,
    max_iter: int = 100,
    tolerance: float = 1e-6,
) -> dict:
    """
    Run archetypal analysis on data matrix.

    Parameters
    ----------
    data
        Input data matrix (features x observations).
    W0
        Initial archetype matrix (features x k).
    max_iter
        Maximum iterations (at least 1).
    tolerance
        Stop when the residual norm changes by less than this fraction of the
        norm of ``data``. Values below machine epsilon (about 2.2e-16) turn
        early stopping off.

    Returns
    -------
    dict with keys:
        - C: Archetype compositions (observations x k)
        - H: Archetype weights (k x observations)
        - W: Archetypes in original space

    Raises
    ------
    ValueError
        If the input has NaN or infinite values, ``max_iter`` is below 1 or
        ``tolerance`` is NaN.
    """
    _check_aa_settings(max_iter, tolerance)
    _check_finite(data=data, W0=W0)
    return _core.run_aa(data, W0, max_iter, tolerance)


def decompose_action(
    S_r: np.ndarray,
    k_min: int = 2,
    k_max: int = 30,
    max_iter: int = 100,
    tolerance: float = 1e-16,
    n_threads: int = 0,
    verbose: bool = True,
) -> dict:
    """
    Run ACTION decomposition and return full trace of C and H matrices.

    This is a lower-level function that returns results for all k values
    without filtering or merging.

    Parameters
    ----------
    S_r
        Reduced kernel matrix (cells x components).
    k_min
        Minimum number of archetypes. Must be at least 2.
    k_max
        Maximum number of archetypes. Must be at least ``k_min``, or ``-1``
        for the largest possible value: the rank of the reduction, normally
        its number of components. Larger values are lowered to it, with a
        warning.
    max_iter
        Maximum iterations for each number of archetypes (at least 1).
    tolerance
        Stop when the residual norm changes by less than this fraction of the
        norm of ``S_r``. Values below machine epsilon (about 2.2e-16), like the
        default, turn early stopping off.
    n_threads
        Number of threads (0=auto).
    verbose
        Print progress messages.

    Returns
    -------
    dict with keys:
        - k_min, k_max: The k range actually computed, after clamping
        - selected_cols: For each k, the k cells (0-based) that start the
          decomposition
        - C: List of C matrices for k=k_min to k_max
        - H: List of H matrices for k=k_min to k_max
        - C_stacked: All C matrices column-stacked (n_cells x T)
        - H_stacked: All H matrices row-stacked (T x n_cells)

    Notes
    -----
    ``H_stacked`` is emitted here as ``T x n_cells`` for compatibility with
    the C++ core.  The higher-level :func:`~actionet.action.run_action` wrapper
    exposes the transposed ``n_cells x archetypes`` orientation in
    ``adata.obsm``.

    Raises
    ------
    ValueError
        If ``S_r`` has NaN or infinite values, or a parameter is out of range.
    """
    _check_k_range(k_min, k_max)
    _check_aa_settings(max_iter, tolerance)
    _check_finite(S_r=S_r)
    result = _core.decomp_action(S_r, k_min, k_max, max_iter, tolerance, n_threads, verbose)
    _warn_if_k_max_lowered(k_max, result["k_max"], S_r)
    return result


def collect_archetypes(
    C_stacked: np.ndarray,
    H_stacked: np.ndarray,
    specificity_threshold: float = -3.0,
    min_observations: int = 3,
    n_threads: int = 0,
    verbose: bool = True,
) -> dict:
    """
    Filter and aggregate multi-level archetypes.

    Parameters
    ----------
    C_stacked
        Pre-stacked C matrix from decomp_action (n_cells x T).
    H_stacked
        Pre-stacked H matrix from decomp_action (T x n_cells).
    specificity_threshold
        Archetypes whose specificity z-score is below this are dropped. A more
        negative value keeps more archetypes.
    min_observations
        Minimum observations per archetype.
    n_threads
        Number of threads (0=auto). It does not limit the correlations between
        archetypes, which use the threads of the BLAS library.
    verbose
        Print progress messages.

    Returns
    -------
    dict with keys:
        - selected_archs: Indices of selected archetypes
        - C_stacked: Filtered stacked C matrix
        - H_stacked: Filtered stacked H matrix

    Raises
    ------
    ValueError
        If the input has NaN or infinite values, or no archetype is left.
    """
    if np.isnan(specificity_threshold):
        raise ValueError("specificity_threshold must not be NaN.")
    if min_observations < 0:
        raise ValueError(f"min_observations must be non-negative, got {min_observations}.")
    _check_finite(C_stacked=C_stacked, H_stacked=H_stacked)
    return _core.collect_archetypes(
        C_stacked, H_stacked, specificity_threshold, min_observations, n_threads, verbose
    )


def merge_archetypes(
    S_r: np.ndarray,
    C_stacked: np.ndarray,
    H_stacked: np.ndarray,
    n_threads: int = 0,
    verbose: bool = True,
) -> dict:
    """
    Identify and merge redundant archetypes.

    Parameters
    ----------
    S_r
        Reduced kernel matrix (cells x components).
    C_stacked
        Stacked C matrix from collect_archetypes.
    H_stacked
        Stacked H matrix from collect_archetypes.
    n_threads
        Number of threads (0=auto).
    verbose
        Print progress messages.

    Returns
    -------
    dict with keys:
        - selected_archetypes: Indices of representative archetypes
        - C_merged: Merged C matrix
        - H_merged: Merged H matrix
        - assigned_archetypes: Cell assignments to merged archetypes

    Raises
    ------
    ValueError
        If the input has NaN or infinite values, or no archetypes.
    """
    _check_finite(S_r=S_r, C_stacked=C_stacked, H_stacked=H_stacked)
    return _core.merge_archetypes(S_r, C_stacked, H_stacked, n_threads, verbose)


def run_simplex_regression(
    A: np.ndarray,
    B: np.ndarray,
    compute_XtX: bool = False,
) -> np.ndarray:
    """
    Solve simplex-constrained regression: min ||AX - B|| s.t. simplex constraint.

    Parameters
    ----------
    A
        Input matrix A in AX - B.
    B
        Input matrix B in AX - B.
    compute_XtX
        If True, compute ``A.T @ A`` once and use it for every column of ``B``,
        which is faster when ``B`` has many columns. The solution is the same up
        to rounding, and only the solution is returned.

    Returns
    -------
    X
        Solution matrix (columns of A x columns of B).

    Notes
    -----
    A column of ``B`` with NaN or infinite values gives a meaningless column of
    ``X`` and does not affect the others.
    """
    return _core.run_simplex_regression(A, B, compute_XtX)


def run_spa(
    data: np.ndarray,
    k: int,
) -> dict:
    """
    Run successive projections algorithm (SPA) for separable NMF.

    Parameters
    ----------
    data
        Input data matrix.
    k
        Number of candidate vertices.

    Returns
    -------
    dict with keys:
        - selected_cols: Selected column indices (0-indexed)
        - norms: Column norms

    Raises
    ------
    ValueError
        If ``data`` has NaN or infinite values.
    """
    _check_finite(data=data)
    return _core.run_spa(data, k)


def _resolve_fixed_labels(
    fixed_labels: Union[np.ndarray, pd.Series, pd.Index, List],
    adata: Optional[AnnData],
) -> np.ndarray:
    """Normalize fixed_labels to a 0-indexed integer position array."""
    arr = np.asarray(fixed_labels)

    # Case 1: boolean mask
    if arr.dtype == bool:
        if adata is not None and len(arr) != adata.n_obs:
            raise ValueError(
                f"Boolean mask length ({len(arr)}) does not match "
                f"number of observations ({adata.n_obs})."
            )
        return np.where(arr)[0].astype(np.intp)

    # Case 2: pd.Index (obs index values) — resolve positionally
    if isinstance(fixed_labels, pd.Index):
        if adata is None:
            raise ValueError(
                "A pd.Index for `fixed_labels` requires `X` to be an AnnData "
                "so that obs names can be resolved to positions."
            )
        positions = adata.obs.index.get_indexer(fixed_labels)
        missing = positions == -1
        if missing.any():
            bad = np.asarray(fixed_labels)[missing][:5]
            raise KeyError(
                f"Some fixed_labels not found in adata.obs.index: {bad.tolist()}"
            )
        return positions.astype(np.intp)

    # Case 3: integer indices (0-indexed)
    return arr.astype(np.intp)


def run_label_propagation(
    X: Union[AnnData, sp.spmatrix],
    initial_labels: Union[str, np.ndarray, pd.Series, List],
    network_key: str = "actionet",
    lambda_param: float = 1.0,
    iterations: int = 3,
    sig_threshold: float = 3.0,
    fixed_labels: Optional[Union[np.ndarray, pd.Series, pd.Index, List]] = None,
    n_threads: int = 0,
    key_added: str = "propagated_labels",
    return_raw: bool = False,
    inplace: bool = True,
    verbose: bool = True,
) -> Optional[Union[AnnData, np.ndarray]]:
    """
    Run label propagation algorithm on network.

    Parameters
    ----------
    X
        Either an AnnData object (network looked up from ``X.obsp[network_key]``)
        or a raw sparse graph matrix to propagate over directly.  When a sparse
        matrix is passed, the result is always returned as a raw array regardless
        of ``return_raw``; ``inplace``, ``key_added``, and ``network_key`` are
        ignored.
    initial_labels
        Initial label assignments. Can be:

        - A string key into ``X.obs`` (only when ``X`` is AnnData).
        - A list, pd.Series, or np.ndarray of labels (strings or integers).

        Labels are internally factorized to numeric codes for the C++ backend
        and decoded back to the original label space on return.
    network_key
        Key in ``X.obsp`` containing network.  Ignored when ``X`` is a sparse
        matrix.
    lambda_param
        Propagation strength.
    iterations
        Number of iterations.
    sig_threshold
        Significance threshold.
    fixed_labels
        Cells whose labels should remain fixed during propagation. Accepts:

        - An integer array of 0-indexed cell positions.
        - A boolean mask of length ``n_obs`` (``True`` = fixed).
        - A ``pd.Index`` of observation names present in ``adata.obs.index``
          (only valid when ``X`` is AnnData).
    n_threads
        Number of threads (0 = auto).
    key_added
        Key to store propagated labels in ``X.obs``.
        Ignored when ``return_raw=True`` or when ``X`` is a sparse matrix.
    return_raw : bool, default ``False``
        If ``True``, return the propagated labels array directly instead of
        writing to the AnnData.  Always treated as ``True`` when ``X`` is a
        sparse matrix.  When ``True``, ``adata`` is never modified and
        ``inplace`` is ignored.
    inplace
        If True, modifies the AnnData object in place. If False, returns a new
        AnnData object with the results.  Ignored when ``return_raw=True`` or
        when ``X`` is a sparse matrix.
    verbose
        Print progress messages.

    Returns
    -------
    None
        When ``X`` is AnnData, ``inplace=True``, and ``return_raw=False``.
    AnnData
        A modified copy when ``inplace=False`` and ``return_raw=False``.
    np.ndarray
        Propagated labels array (in the original label space) when
        ``return_raw=True`` or when ``X`` is a sparse matrix.
    """
    is_anndata = isinstance(X, AnnData)

    if is_anndata:
        from ..tools.anndata import require_copyable, resolve_network
        require_copyable(X, inplace or return_raw, "run_label_propagation")
        G = resolve_network(X, network_key)
    else:
        G = X

    if isinstance(initial_labels, str):
        if not is_anndata:
            raise ValueError(
                "`initial_labels` must be an array when `X` is a sparse matrix, "
                "not a string key."
            )
        if initial_labels not in X.obs:
            raise ValueError(f"Labels column '{initial_labels}' not found in X.obs.")
        raw_labels = X.obs[initial_labels].values
    else:
        raw_labels = np.asarray(initial_labels)

    categories, numeric_codes = np.unique(raw_labels, return_inverse=True)
    numeric_codes = numeric_codes.astype(np.float64)

    if fixed_labels is not None:
        fixed_labels = _resolve_fixed_labels(fixed_labels, X if is_anndata else None)

    new_codes = _core.run_lpa(
        G, numeric_codes, lambda_param, iterations,
        sig_threshold, fixed_labels, n_threads, verbose
    )

    new_labels = categories[new_codes.astype(np.intp)]

    if not is_anndata or return_raw:
        return new_labels

    adata = X if inplace else X.copy()
    persist_updates(adata, obs={key_added: new_labels})
    if not inplace:
        return adata
    return None


def compute_archetype_centrality(
    adata: AnnData,
    assignments: np.ndarray,
    network_key: str = "actionet",
    key_added: str = "centrality",
    n_threads: int = 0,
) -> AnnData:
    """
    Compute centrality of vertices within archetype-induced subgraphs.

    Equivalent to :func:`~actionet.network.compute_network_centrality` with
    ``algorithm="local_coreness"`` and ``labels=assignments``. Cells with a
    missing assignment get centrality 0 (with a ``UserWarning``).

    Parameters
    ----------
    adata
        Annotated data matrix with network.
    assignments
        Archetype assignments for each cell.
    network_key
        Key in adata.obsp containing network.
    key_added
        Key to store centrality in adata.obs.
    n_threads
        Number of threads (0 = all available). Results do not depend on it.

    Returns
    -------
    The input ``adata``, updated in place (and persisted when backed) with:
        - adata.obs[key_added]: Centrality values
    """
    from ..network.centrality import compute_network_centrality

    compute_network_centrality(
        adata,
        algorithm="local_coreness",
        labels=assignments,
        network_key=network_key,
        key_added=key_added,
        n_threads=n_threads,
        inplace=True,
    )
    return adata

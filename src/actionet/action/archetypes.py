"""The steps of ACTION, and label propagation and centrality on the cell network."""

from typing import Optional, List, Union
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from .._warnings import warn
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


def _warn_if_k_max_lowered(k_max: int, k_max_effective: int, S_r: np.ndarray) -> None:
    """Report that an explicit *k_max* was more than *S_r* (cells x components) supports."""
    if k_max == -1 or k_max_effective >= k_max:
        return
    rank = f" and rank {k_max_effective}" if k_max_effective < min(S_r.shape) else ""
    warn(
        f"k_max={k_max} was lowered to {k_max_effective}, the most archetypes a reduction with "
        f"n_components={S_r.shape[1]}{rank} ({S_r.shape[0]} cells) can separate.",
        UserWarning,
    )


def run_archetypal_analysis(
    data: np.ndarray,
    W0: np.ndarray,
    max_iter: int = 100,
    tolerance: float = 1e-6,
) -> dict:
    """Run archetypal analysis of a matrix from initial archetypes.

    Archetypes are mixtures of the columns of `data`, and each column is approximated by a mixture
    of the archetypes. [`run_action`][actionet.run_action] runs this for each number of archetypes,
    from columns chosen by [`run_spa`][actionet.run_spa].

    Parameters
    ----------
    data : numpy.ndarray
        Data, features x observations; for a reduction, components x cells.
    W0 : numpy.ndarray
        Initial archetypes, features x k, such as columns of `data` chosen by
        [`run_spa`][actionet.run_spa].
    max_iter : int
        Largest number of iterations.
    tolerance : float
        Stop when the residual norm changes by less than this fraction of the norm of `data`.
        Below machine epsilon (about `2.2e-16`), the result is that of `max_iter` iterations.

    Returns
    -------
    dict
        - `"C"`: each archetype as a mixture of observations, observations x k; each column sums
          to 1.
        - `"H"`: the weights of each observation on the archetypes, k x observations; each column
          sums to 1.
        - `"W"`: the archetypes, `data @ C`, features x k.

    Raises
    ------
    ValueError
        If `data` or `W0` has NaN or infinite values.

    See Also
    --------
    - [`run_action`][actionet.run_action]: Find and merge archetypes over a range of k.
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
    """Run archetypal analysis of a reduction for each number of archetypes in a range.

    The first step of [`run_action`][actionet.run_action], before
    [`collect_archetypes`][actionet.collect_archetypes] and
    [`merge_archetypes`][actionet.merge_archetypes]. Each number of archetypes k starts from the
    first k cells that [`run_spa`][actionet.run_spa] selects. Unlike `run_action`, it does not
    scale the cells of `S_r`.

    Parameters
    ----------
    S_r : numpy.ndarray
        The reduction, cells x components, such as `adata.obsm["action"]`.
    k_min : int
        Smallest number of archetypes, at least 2.
    k_max : int
        Largest number of archetypes, or `-1` for the most that `S_r` supports: its number of
        components, fewer if its rank is lower. Larger values are lowered to that, with a warning.
    max_iter : int
        Largest number of iterations of archetypal analysis for each number of archetypes.
    tolerance : float
        Archetypal analysis stops when the residual norm changes by less than this fraction of the
        norm of `S_r`. Below machine epsilon (about `2.2e-16`), as by default, the result is that
        of `max_iter` iterations.
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
    verbose : bool
        Print progress messages.

    Returns
    -------
    dict
        - `"k_min"`, `"k_max"`: the range of k that was run.
        - `"selected_cols"`: for each k, the k cells (0-based) that its archetypes start from.
        - `"C"`: for each k, each archetype as a mixture of cells, cells x k.
        - `"H"`: for each k, the weights of each cell on the archetypes, k x cells.
        - `"C_stacked"`: the `C` of all k side by side, cells x archetypes.
        - `"H_stacked"`: the `H` of all k one above the other, archetypes x cells: the transpose
          of `adata.obsm["H_stacked"]` of `run_action`.

    Raises
    ------
    ValueError
        If `S_r` has NaN or infinite values; if `k_min` is below 2, above `k_max`, or above the
        most archetypes that `S_r` supports.

    Warns
    -----
    UserWarning
        If `k_max` is lowered.

    See Also
    --------
    - [`run_action`][actionet.run_action]: All steps in one call, on an `AnnData`.
    """
    _check_k_range(k_min, k_max)
    _check_aa_settings(max_iter, tolerance)
    _check_finite(S_r=S_r)
    # H_stacked stays archetypes x cells, the orientation of the C++ core; run_action transposes.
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
    """Prune the archetypes of an ACTION decomposition over a range of k.

    The second step of [`run_action`][actionet.run_action]. An archetype is dropped if its
    specificity is below `specificity_threshold`, if it is a mixture of fewer than
    `min_observations` cells, or if none of those cells has nearly the largest weight on it.

    Parameters
    ----------
    C_stacked : numpy.ndarray
        `C` of all archetypes, cells x archetypes, from
        [`decompose_action`][actionet.decompose_action].
    H_stacked : numpy.ndarray
        `H` of all archetypes, archetypes x cells, from `decompose_action`.
    specificity_threshold : float
        Archetypes whose specificity, a z-score across all archetypes, is below this are dropped.
        A lower value keeps more.
    min_observations : int
        Archetypes that are mixtures of fewer cells than this are dropped.
    n_threads : int
        Number of threads. `0` uses all OpenMP threads. The correlations between archetypes use
        the threads of the BLAS library instead.
    verbose : bool
        Print progress messages.

    Returns
    -------
    dict
        - `"selected_archs"`: the indices (0-based) of the archetypes kept, a list.
        - `"C_stacked"`, `"H_stacked"`: the inputs, restricted to those archetypes.

    Raises
    ------
    ValueError
        If the input has NaN or infinite values, or every archetype is dropped.

    See Also
    --------
    - [`run_action`][actionet.run_action]: All steps in one call, on an `AnnData`.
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
    """Merge redundant archetypes into a smaller set and assign each cell to one.

    The last step of [`run_action`][actionet.run_action]. Representatives are chosen among the
    archetypes, the weights of each cell on them are fitted again from `S_r`, and each cell is
    assigned to the representative with its largest weight.

    Parameters
    ----------
    S_r : numpy.ndarray
        The reduction that was decomposed, cells x components.
    C_stacked : numpy.ndarray
        `C` of the archetypes, cells x archetypes, from
        [`collect_archetypes`][actionet.collect_archetypes].
    H_stacked : numpy.ndarray
        `H` of the archetypes, archetypes x cells, from `collect_archetypes`.
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
    verbose : bool
        Print progress messages.

    Returns
    -------
    dict
        - `"selected_archetypes"`: the indices (0-based) of the representatives in `C_stacked`.
        - `"C_merged"`: their columns of `C_stacked`, cells x merged archetypes.
        - `"H_merged"`: the weights of each cell on them, merged archetypes x cells: the
          transpose of `adata.obsm["H_merged"]` of `run_action`.
        - `"assigned_archetypes"`: for each cell, the merged archetype with its largest weight,
          0-based.

    Raises
    ------
    ValueError
        If the input has NaN or infinite values, or no archetypes.

    See Also
    --------
    - [`run_action`][actionet.run_action]: All steps in one call, on an `AnnData`.
    """
    _check_finite(S_r=S_r, C_stacked=C_stacked, H_stacked=H_stacked)
    return _core.merge_archetypes(S_r, C_stacked, H_stacked, n_threads, verbose)


def run_simplex_regression(
    A: np.ndarray,
    B: np.ndarray,
    compute_XtX: bool = False,
) -> np.ndarray:
    """Solve `min ||A @ X - B||` with each column of `X` nonnegative and summing to 1.

    Each column of `B` is approximated by a mixture of the columns of `A`, independently of the
    others.

    Parameters
    ----------
    A : numpy.ndarray
        The points to mix, m x p.
    B : numpy.ndarray
        The points to approximate, m x n.
    compute_XtX : bool
        Compute `A.T @ A` once for all columns of `B`, which is faster when `B` has many columns.
        The solution is the same up to rounding.

    Returns
    -------
    numpy.ndarray
        `X`, p x n.

    Raises
    ------
    ValueError
        If `A` and `B` have different numbers of rows.

    Notes
    -----
    Unlike the other ACTION functions, it does not check for NaN or infinite values: such a column
    of `B` gives a meaningless column of `X` and does not affect the others.
    """
    return _core.run_simplex_regression(A, B, compute_XtX)


def run_spa(
    data: np.ndarray,
    k: int,
) -> dict:
    """Select columns of a matrix with the successive projections algorithm (SPA).

    Each step picks the column with the largest norm after the columns picked before are
    projected out. ACTION starts its archetypes from these columns.

    Parameters
    ----------
    data : numpy.ndarray
        The matrix, features x observations; for a reduction, components x cells.
    k : int
        Number of columns to select, at least 1.

    Returns
    -------
    dict
        - `"selected_cols"`: the selected columns, 0-based, in the order they were picked; fewer
          than `k` only if nothing is left to project.
        - `"norms"`: the squared norm of each selected column when it was picked, largest first.
          Values near 0 mark picks past the rank of `data`.

    Raises
    ------
    ValueError
        If `data` has NaN or infinite values, or `k` is below 1.

    See Also
    --------
    - [`run_action`][actionet.run_action]: Find and merge archetypes over a range of k.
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
            raise ValueError(
                f"Some fixed_labels not found in adata.obs.index: {bad.tolist()}"
            )
        return positions.astype(np.intp)

    # Case 3: integer indices (0-indexed)
    return arr.astype(np.intp)


def _unlabeled(labels) -> np.ndarray:
    """Which labels mean "no label": missing values and negative integers, as for the specificity."""
    series = pd.Series(labels)
    missing = series.isna().to_numpy()
    values = series.cat.categories if isinstance(series.dtype, pd.CategoricalDtype) else series
    if pd.api.types.is_integer_dtype(values.dtype):
        missing = missing | (series.astype(object).where(~missing, 0).to_numpy() < 0)
    return missing


def _propagate_labels(G, labels, *, lambda_param, iterations, sig_threshold, fixed_labels, n_threads, verbose):
    """Label propagation on the values of *labels*; cells that stay unlabeled keep their value."""
    unlabeled = _unlabeled(labels)
    if unlabeled.all():
        raise ValueError("No cell has a label: every value is missing or a negative integer.")
    values = np.asarray(labels)
    # The core propagates numeric codes, with -1 for no label.
    categories, known = np.unique(values[~unlabeled], return_inverse=True)
    codes = np.full(values.shape[0], -1.0)
    codes[~unlabeled] = known
    codes = _core.run_lpa(G, codes, lambda_param, iterations, sig_threshold, fixed_labels, n_threads, verbose)
    propagated = values.copy()
    labeled = codes >= 0
    propagated[labeled] = categories[codes[labeled].astype(np.intp)]
    return propagated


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
    """Propagate cell labels over the cell network.

    In each iteration, every cell takes the label that is most enriched among its neighbors, if
    that enrichment is significant (`sig_threshold`). Cells in `fixed_labels` keep their label.
    Cells without a label do not spread anything, but can receive a label.

    Parameters
    ----------
    X : AnnData or scipy.sparse.spmatrix
        Cells x genes with the network in `X.obsp[network_key]`, in memory or backed; or the
        network itself, cells x cells. For a network, the labels are returned, and `network_key`,
        `key_added`, `return_raw` and `inplace` are ignored.
    initial_labels : str or array_like
        Labels to start from: a column of `X.obs`, or one label per cell. Missing values and
        negative integers mark cells without a label.
    network_key : str
        Key of the cell network in `X.obsp`, from [`build_network`][actionet.build_network].
    lambda_param : float
        Weight of the link of each cell to itself; larger values change fewer labels.
    iterations : int
        Number of iterations.
    sig_threshold : float
        A cell takes a label only if its enrichment among the neighbors, as `-ln(p)`, is above
        this.
    fixed_labels : array_like or None
        Cells that keep their initial label: 0-based positions, a boolean mask over the cells, or
        a `pandas.Index` of names in `X.obs_names`. `None` fixes no cell.
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
    key_added : str
        Key of the results (see Returns).
    return_raw : bool
        Return the labels instead of writing them into `X`; `inplace` is then ignored.
    inplace : bool
        Write the results into `X`. If `False`, write them into a copy and return it; not
        available for a backed `X`.
    verbose : bool
        Print progress messages.

    Returns
    -------
    AnnData, numpy.ndarray or None
        With `return_raw=True`, or for a network `X`, the propagated labels, one per cell, with
        the values of `initial_labels`; a cell that receives no label keeps its value. Otherwise
        they are written to `X.obs[key_added]`, and a copy is returned if `inplace=False`,
        otherwise `None`. For a backed `X` the results are also saved to its file, unless [`set_auto_persist`][actionet.set_auto_persist] is off.

    Raises
    ------
    ValueError
        If `X.obsp` has no `network_key`, or `X.obs` no column `initial_labels`; if the number of
        labels is not the number of cells, or no cell has a label; if `X` is a view of a backed object, or a backed `X`
        was opened read-only; if `inplace=False` for a backed `X`.

    See Also
    --------
    - [`build_network`][actionet.build_network]: Build the cell network.
    """
    from ..tools.anndata import label_array, require_copyable, resolve_network

    is_anndata = isinstance(X, AnnData)

    if is_anndata:
        require_copyable(X, inplace, "run_label_propagation", return_raw=return_raw)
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
        raw_labels = label_array(initial_labels)

    if fixed_labels is not None:
        fixed_labels = _resolve_fixed_labels(fixed_labels, X if is_anndata else None)

    new_labels = _propagate_labels(
        G, raw_labels, lambda_param=lambda_param, iterations=iterations, sig_threshold=sig_threshold,
        fixed_labels=fixed_labels, n_threads=n_threads, verbose=verbose,
    )

    if not is_anndata or return_raw:
        return new_labels

    dtype = getattr(raw_labels, "dtype", None)
    if pd.api.types.is_extension_array_dtype(dtype) and pd.api.types.is_numeric_dtype(dtype):
        new_labels = pd.array(new_labels, dtype=dtype)  # nullable integers, which h5ad files can hold

    adata = X if inplace else X.copy()
    persist_updates(adata, obs={key_added: new_labels})
    if not inplace:
        return adata
    return None


def compute_archetype_centrality(
    adata: AnnData,
    assignments: Union[str, np.ndarray],
    network_key: str = "actionet",
    key_added: str = "centrality",
    n_threads: int = 0,
) -> AnnData:
    """Compute the centrality of each cell within its archetype in the cell network.

    The coreness of each cell in the subgraph of the cells with its assignment, divided by the
    standard deviation of the coreness in that subgraph:
    [`compute_network_centrality`][actionet.compute_network_centrality] with
    `algorithm="local_coreness"` and `labels=assignments`.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    assignments : str or array_like
        Archetype of each cell: a column of `adata.obs`, such as `"assigned_archetype"` from
        [`run_action`][actionet.run_action], or one label per cell.
    network_key : str
        Key of the cell network in `adata.obsp`, from [`build_network`][actionet.build_network].
    key_added : str
        Key of the results (see Returns).
    n_threads : int
        Number of threads. `0` uses all OpenMP threads. Results do not depend on it.

    Returns
    -------
    AnnData
        `adata` itself, with the centrality of each cell in `adata.obs[key_added]`. For a backed
        `adata` the results are also saved to its file, unless
        [`set_auto_persist`][actionet.set_auto_persist] is off.

    Raises
    ------
    ValueError
        If `adata.obsp` has no `network_key`, or `adata.obs` no column `assignments`; if
        `assignments` does not have one entry per cell; if `adata` is a view of a backed object,
        or a backed `adata` was opened read-only.

    Warns
    -----
    UserWarning
        If some cells have no assignment (NaN or `None`); their centrality is 0.

    See Also
    --------
    - [`compute_network_centrality`][actionet.compute_network_centrality]: Other centralities of the
      cells in the network.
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

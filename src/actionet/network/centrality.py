"""Network centrality measures (coreness, PageRank, and label-aware variants)."""

import warnings
from typing import Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from .. import _core
from ..io.persist import persist_updates


def _encode_labels(raw_labels, n_cells: int) -> Tuple[np.ndarray, np.ndarray, int]:
    """Encode labels as dense group codes ``0..n_groups-1``.

    Cells with a missing label get the sentinel code ``n_groups``. Returns
    ``(assignments, missing_mask, n_groups)``.
    """
    if len(raw_labels) != n_cells:
        raise ValueError(
            f"`labels` has {len(raw_labels)} entries but the network has {n_cells} nodes."
        )
    codes = np.asarray(pd.Categorical(raw_labels).codes)
    missing = codes < 0
    used_codes, dense_codes = np.unique(codes[~missing], return_inverse=True)
    n_groups = int(used_codes.size)
    assignments = np.full(n_cells, n_groups, dtype=np.int32)
    assignments[~missing] = dense_codes
    n_missing = int(missing.sum())
    if n_missing:
        warnings.warn(
            f"{n_missing} of {n_cells} cells have a missing label; they get centrality 0 "
            "and are excluded from every label group.",
            UserWarning,
            stacklevel=3,
        )
    return assignments, missing, n_groups


def compute_network_centrality(
    X: Union[AnnData, sp.spmatrix],
    algorithm: Literal["coreness", "pagerank", "local_coreness", "local_pagerank"] = "coreness",
    labels: Union[str, np.ndarray, None] = None,
    alpha: float = 0.9,
    max_iter: int = 5,
    tol: float = 1e-8,
    n_threads: int = 0,
    network_key: str = "actionet",
    key_added: Optional[str] = None,
    return_raw: bool = False,
    inplace: bool = True,
) -> Optional[Union[AnnData, np.ndarray]]:
    """Compute network centrality scores.

    Supports global measures (coreness, PageRank) and label-aware local
    variants (local coreness, local PageRank).

    For the local variants, ``labels`` (an ``obs`` key, or an array with one
    entry per node) defines the groups. ``local_coreness`` is the coreness of
    each node within the subgraph induced by its group, scaled by the group's
    standard deviation. Cells with a missing label (NaN/None) get centrality 0,
    belong to no group, and are excluded from every induced subgraph; a
    ``UserWarning`` reports how many there are.

    Parameters
    ----------
    X : AnnData or scipy.sparse.spmatrix
        Annotated data matrix containing a precomputed network in
        ``X.obsp[network_key]``, or a square sparse adjacency matrix directly.
        When a sparse matrix is passed, the raw centrality array is always
        returned and ``network_key``, ``key_added``, ``return_raw``, and
        ``inplace`` are ignored.
    algorithm : {"coreness", "pagerank", "local_coreness", "local_pagerank"}, default "coreness"
        Centrality measure to compute.
    labels : str, array-like, or None, default None
        Group labels required for ``"local_coreness"`` and ``"local_pagerank"``.
        Can be an ``X.obs`` column name (when ``X`` is AnnData) or a 1D array
        with one entry per node.
    alpha : float, default 0.9
        Damping factor for PageRank variants (clipped to ``[0.0, 0.99]``).
    max_iter : int, default 5
        Maximum diffusion iterations for PageRank variants.
    tol : float, default 1e-8
        Convergence tolerance for PageRank variants.
    n_threads : int, default 0
        Number of threads (0 = auto).
    network_key : str, default "actionet"
        Key in ``X.obsp`` containing the network (AnnData input only).
    key_added : str or None, default None
        Key in ``X.obs`` to store the centrality vector. Defaults to
        ``f"{algorithm}_{network_key}"``.
    return_raw : bool, default False
        If ``True``, return the 1D centrality array directly without modifying
        ``X`` (``inplace`` is ignored).
    inplace : bool, default True
        If ``True``, modify ``X`` in place and return ``None``. If ``False``,
        return a modified copy. ``False`` is not supported for backed AnnData
        unless ``return_raw=True``; use ``inplace=True`` or ``X.to_memory()``.

    Returns
    -------
    None
        When ``X`` is AnnData, ``inplace=True``, and ``return_raw=False``.
    AnnData
        Modified copy of ``X`` when ``inplace=False`` and ``return_raw=False``.
    np.ndarray
        1D array of centrality scores (length ``n_nodes``) when
        ``return_raw=True`` or when ``X`` is a sparse matrix.
    """
    valid_algorithms = {"coreness", "pagerank", "local_coreness", "local_pagerank"}
    if algorithm not in valid_algorithms:
        raise ValueError(
            f"Invalid algorithm '{algorithm}'. Must be one of {sorted(valid_algorithms)}."
        )

    is_anndata = isinstance(X, AnnData)

    if is_anndata:
        from ..tools.anndata import require_copyable, resolve_network
        require_copyable(X, inplace or return_raw, "compute_network_centrality")
        G = resolve_network(X, network_key)
    else:
        G = X

    if G.ndim != 2 or G.shape[0] != G.shape[1]:
        raise ValueError(f"Network graph must be square, got shape {G.shape}.")

    n_cells = G.shape[0]

    if algorithm in ("local_coreness", "local_pagerank"):
        if labels is None:
            raise ValueError(
                f"'labels' is required when algorithm='{algorithm}'."
            )

    assignments: Optional[np.ndarray] = None
    missing: Optional[np.ndarray] = None
    n_groups = 0
    if labels is not None:
        if isinstance(labels, str):
            if not is_anndata:
                raise ValueError(
                    "`labels` must be an array when `X` is a sparse matrix, not a string key."
                )
            if labels not in X.obs:
                raise ValueError(f"Labels column '{labels}' not found in adata.obs.")
            raw_labels = X.obs[labels].values
        else:
            raw_labels = np.asarray(labels)
        if algorithm in ("local_coreness", "local_pagerank"):
            assignments, missing, n_groups = _encode_labels(raw_labels, n_cells)

    if algorithm in ("pagerank", "local_pagerank"):
        alpha = float(np.clip(alpha, 0.0, 0.99))

    if algorithm == "coreness":
        centrality = np.asarray(_core.compute_coreness(G, thread_no=n_threads), dtype=np.int32)

    elif algorithm == "pagerank":
        uniform = np.full((n_cells, 1), 1.0 / n_cells)
        centrality = np.asarray(
            _core.compute_network_diffusion(
                G=G, X0=uniform, alpha=alpha, max_it=max_iter,
                thread_no=n_threads, approx=True, norm_method=0, tol=tol,
            )
        ).ravel()

    elif algorithm == "local_coreness":
        centrality = np.asarray(
            _core.compute_archetype_centrality(G, assignments, thread_no=n_threads)
        )
        centrality[missing] = 0.0

    elif algorithm == "local_pagerank":
        if n_groups == 0:
            centrality = np.zeros(n_cells, dtype=np.float64)
        else:
            design = np.zeros((n_cells, n_groups), dtype=np.float64)
            for code in range(n_groups):
                mask = assignments == code
                design[mask, code] = 1.0
            col_sums = design.sum(axis=0)
            col_sums[col_sums == 0] = 1.0
            design /= col_sums

            scores = np.asarray(
                _core.compute_network_diffusion(
                    G=G, X0=design, alpha=alpha, max_it=max_iter,
                    thread_no=n_threads, approx=True, norm_method=0, tol=tol,
                )
            )
            col_max = scores.max(axis=0)
            col_max[col_max == 0] = 1.0
            scores /= col_max
            centrality = scores.max(axis=1)
            centrality[missing] = 0.0

    centrality = centrality.ravel()

    if not is_anndata or return_raw:
        return centrality

    adata = X if inplace else X.copy()
    if key_added is None:
        key_added = f"{algorithm}_{network_key}"
    persist_updates(adata, obs={key_added: centrality})
    if not inplace:
        return adata
    return None

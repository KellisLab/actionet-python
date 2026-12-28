"""Network diffusion / smoothing over ACTIONet graphs."""

from typing import Literal, Optional, Union

import numpy as np
import scipy.sparse as sp
from anndata import AnnData

from .. import _core
from ..io.persist import persist_updates


def compute_network_diffusion(
    X: Union[AnnData, sp.spmatrix],
    scores: Union[str, np.ndarray],
    norm_method: Union[int, Literal["pagerank", "pagerank_sym"]] = "pagerank",
    alpha: float = 0.85,
    n_threads: int = 0,
    approx: bool = True,
    max_iter: int = 5,
    tol: float = 1e-8,
    network_key: str = "actionet",
    key_added: str = "diffused",
    return_raw: bool = False,
    inplace: bool = True,
) -> Optional[Union[AnnData, np.ndarray]]:
    """Compute network diffusion/smoothing over ACTIONet graph.

    Parameters
    ----------
    X : AnnData or scipy.sparse matrix
        Either an AnnData object (network looked up from ``X.obsp[network_key]``)
        or a raw sparse graph matrix.  When a sparse matrix is passed, the
        result is always returned as a raw array regardless of ``return_raw``;
        ``inplace``, ``key_added``, and ``network_key`` are ignored.
    scores : str or np.ndarray
        Score matrix to diffuse. When ``X`` is an AnnData, this may also be a
        string key into ``X.obsm``; a string is not accepted for a raw matrix
        input.
    norm_method : int or {"pagerank", "pagerank_sym"}, default ``"pagerank"``
        Graph normalization method: ``"pagerank"`` (``0``, column-stochastic),
        ``1`` (row-stochastic), or ``"pagerank_sym"`` (``2``, symmetric).
    alpha : float, default 0.85
        Diffusion parameter in [0, 1].
    n_threads : int, default 0
        Number of threads (0 = auto).
    approx : bool, default True
        If True, use the Chebyshev-accelerated iteration, which keeps the scale
        of the scores. If False, use the power iteration: each score column is
        first divided by the sum of its absolute values, and the result stays
        on that scale. Rescale before comparing the two.
    max_iter : int, default 5
        Maximum iterations.
    tol : float, default 1e-8
        Convergence tolerance for the diffusion iteration.
    network_key : str, default ``"actionet"``
        Key in ``X.obsp`` containing the graph.
    key_added : str, default ``"diffused"``
        Key to store diffused scores in ``X.obsm``. Ignored when
        ``return_raw=True`` or when ``X`` is a sparse matrix.
    return_raw : bool, default False
        If ``True``, return the diffused scores array directly instead of
        writing to the AnnData.
    inplace : bool, default True
        Modify in place or return a copy. ``inplace=False`` is not supported
        for backed AnnData unless ``return_raw=True``; use ``inplace=True`` or
        load into memory with ``adata.to_memory()``.

    Returns
    -------
    np.ndarray, AnnData, or None
        Diffused score array when ``X`` is a sparse matrix or ``return_raw=True``;
        a modified ``AnnData`` copy when ``inplace=False``; otherwise ``None``
        (with diffused scores written to ``X.obsm[key_added]``).
    """
    from ..tools.anndata import norm_method_to_int, require_copyable, resolve_network

    norm_method_code = norm_method_to_int(norm_method)

    is_anndata = isinstance(X, AnnData)

    if is_anndata:
        require_copyable(X, inplace or return_raw, "compute_network_diffusion")
        G = resolve_network(X, network_key)
    else:
        G = X

    if isinstance(scores, str):
        if not is_anndata:
            raise ValueError(
                "`scores` must be an array when `X` is a sparse matrix, not a string key."
            )
        if scores not in X.obsm:
            raise ValueError(f"Scores '{scores}' not found in adata.obsm.")
        X0 = X.obsm[scores]
    else:
        X0 = scores

    X0 = np.asarray(X0)
    if X0.ndim == 1:
        X0 = X0.reshape(-1, 1)

    X_diffused = _core.compute_network_diffusion(
        G=G,
        X0=X0,
        alpha=alpha,
        max_it=max_iter,
        thread_no=n_threads,
        approx=approx,
        norm_method=norm_method_code,
        tol=tol,
    )

    if not is_anndata or return_raw:
        return X_diffused

    adata = X if inplace else X.copy()
    persist_updates(adata, obsm={key_added: X_diffused})
    if not inplace:
        return adata
    return None

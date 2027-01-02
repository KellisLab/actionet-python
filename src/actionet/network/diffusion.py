"""Diffusion of scores over the cell network."""

from typing import Literal

import numpy as np
import scipy.sparse as sp
from anndata import AnnData

from .. import _core
from ..io.persist import persist_updates


def compute_network_diffusion(
    X: AnnData | sp.spmatrix,
    scores: str | np.ndarray | sp.spmatrix,
    norm_method: int | Literal["pagerank", "pagerank_sym"] = "pagerank",
    alpha: float = 0.85,
    n_threads: int = 0,
    approx: bool = True,
    max_iter: int = 5,
    tol: float = 1e-8,
    network_key: str = "actionet",
    key_added: str = "diffused",
    return_raw: bool = False,
    inplace: bool = True,
) -> AnnData | np.ndarray | None:
    """Diffuse scores of the cells over the cell network.

    Diffusion smooths the scores: each cell moves toward the scores of its neighbors. The result
    approximates the personalized PageRank `x = alpha * P @ x + (1 - alpha) * scores`, where `P`
    is the normalized network.

    Parameters
    ----------
    X : AnnData or scipy.sparse.spmatrix
        Cells x genes with the network in `X.obsp[network_key]`, in memory or backed; or the
        network itself, cells x cells, in which case the result is returned.
    scores : str or numpy.ndarray or scipy.sparse.spmatrix
        Scores to diffuse, cells x features or one per cell: a key of `X.obsm`, or an array. A
        sparse matrix is made dense.
    norm_method : str or int
        Normalization of the network: `"pagerank"` (`0`) by column sums, `1` by row sums, and
        `"pagerank_sym"` (`2`) by the square roots of both.
    alpha : float
        Damping factor of the diffusion, in [0, 1]. `0` returns the scores unchanged; larger
        values smooth more.
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
    approx : bool
        Use the Chebyshev-accelerated iteration, which keeps the scale of the scores. If
        `False`, use the power iteration: each feature is first divided by the sum of its
        absolute values, and the result stays on that scale.
    max_iter : int
        Largest number of diffusion steps (with `approx=True`, after the first). Diffusion stops
        earlier once a step changes the scores by less than `tol`.
    tol : float
        Tolerance of the early stop (see `max_iter`).
    network_key : str
        Key of the cell network in `X.obsp`, from [`build_network`][actionet.build_network].
    key_added : str
        Key of the results (see Returns).
    return_raw : bool
        Return the diffused scores instead of writing them into `X`; `inplace` is then ignored.
    inplace : bool
        Write the results into `X`. If `False`, write them into a copy and return it; not
        available for a backed `X`.

    Returns
    -------
    AnnData or numpy.ndarray or None
        The diffused scores, cells x features (cells x 1 for one score per cell), if `X` is a
        matrix or `return_raw=True`; a copy with the results if `inplace=False`; otherwise
        `None`. Results are written to:

        - `X.obsm[key_added]`: the diffused scores, cells x features.

        For a backed `X` the results are also saved to its file, unless
        [`set_auto_persist`][actionet.set_auto_persist] is off.

    Raises
    ------
    ValueError
        If `X.obsp` has no `network_key` or `X.obsm` no `scores`, or `scores` does not have one
        row per cell; for an unknown `norm_method` or an `alpha` outside [0, 1]; unless
        `return_raw=True`, if `X` is a view of a backed object, or a backed `X` was opened
        read-only, or if `inplace=False` for a backed `X`.

    See Also
    --------
    - [`smooth_kernel`][actionet.smooth_kernel]: Smooth the cell factors of a reduction over the
      network.
    - [`impute_features`][actionet.impute_features]: Impute expression by diffusion.
    - [`compute_network_centrality`][actionet.compute_network_centrality]: PageRank and other
      centralities of the cells.

    Notes
    -----
    The results do not depend on the number of threads.
    """
    from ..tools.anndata import norm_method_to_int, require_copyable, resolve_network

    norm_method_code = norm_method_to_int(norm_method)

    is_anndata = isinstance(X, AnnData)

    if is_anndata:
        require_copyable(X, inplace, "compute_network_diffusion", return_raw=return_raw)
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

    X0 = X0.toarray() if sp.issparse(X0) else np.asarray(X0)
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

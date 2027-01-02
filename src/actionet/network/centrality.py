"""Network centrality measures (coreness, PageRank, and label-aware variants)."""

from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from .. import _core
from .._warnings import warn
from ..io.persist import persist_updates


def _encode_labels(raw_labels, n_cells: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Encode labels as dense group codes ``0..n_groups-1``.

    Cells without a label (a missing value or a negative integer) get the sentinel code
    ``n_groups``. Returns ``(assignments, missing_mask, n_groups)``.
    """
    from ..tools.anndata import unlabeled_mask

    if len(raw_labels) != n_cells:
        raise ValueError(
            f"`labels` has {len(raw_labels)} entries but the network has {n_cells} nodes."
        )
    codes = np.asarray(pd.Categorical(raw_labels).codes)
    missing = unlabeled_mask(raw_labels)
    used_codes, dense_codes = np.unique(codes[~missing], return_inverse=True)
    n_groups = int(used_codes.size)
    assignments = np.full(n_cells, n_groups, dtype=np.int32)
    assignments[~missing] = dense_codes
    n_missing = int(missing.sum())
    if n_missing:
        warn(
            f"{n_missing} of {n_cells} cells have a missing label or a negative integer as label; "
            "they get centrality 0 and are excluded from every label group.",
            UserWarning,
        )
    return assignments, missing, n_groups


def compute_network_centrality(
    X: AnnData | sp.spmatrix,
    algorithm: Literal["coreness", "pagerank", "local_coreness", "local_pagerank"] = "coreness",
    labels: str | np.ndarray | None = None,
    alpha: float = 0.9,
    max_iter: int = 5,
    tol: float = 1e-8,
    n_threads: int = 0,
    network_key: str = "actionet",
    key_added: str | None = None,
    return_raw: bool = False,
    inplace: bool = True,
) -> AnnData | np.ndarray | None:
    """Score the centrality of each cell in the cell network.

    Parameters
    ----------
    X : AnnData or scipy.sparse.spmatrix
        Cells x genes with the network in `X.obsp[network_key]`, in memory or backed; or the
        network itself, cells x cells, in which case the scores are returned.
    algorithm : str
        Centrality: `"coreness"`, `"pagerank"`, `"local_coreness"` or `"local_pagerank"`.
        `"coreness"`: the k-core number of the cell, from the edges without their weights.
        `"pagerank"`: PageRank with the network normalized by column sums; the scores sum to 1.
        The local versions score the cells within each group of `labels` (see Notes).
    labels : str or numpy.ndarray or None
        Local algorithms only: groups of the cells, a column of `X.obs` or an array with one
        label per cell. Cells without a label (a missing value or a negative integer) get `0`.
    alpha : float
        PageRank only: damping factor, clipped to [0, 0.99]; the restart probability is
        `1 - alpha`.
    max_iter : int
        PageRank only: largest number of diffusion steps after the first; diffusion stops
        earlier once a step changes the scores by less than `tol`.
    tol : float
        PageRank only: tolerance of the early stop (see `max_iter`).
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
    network_key : str
        Key of the cell network in `X.obsp`, from [`build_network`][actionet.build_network].
    key_added : str or None
        Key of the results (see Returns). `None` uses `f"{algorithm}_{network_key}"`.
    return_raw : bool
        Return the scores instead of writing them into `X`; `inplace` is then ignored.
    inplace : bool
        Write the results into `X`. If `False`, write them into a copy and return it; not
        available for a backed `X`.

    Returns
    -------
    AnnData or numpy.ndarray or None
        The scores, one per cell (int32 for `"coreness"`, float64 otherwise), if `X` is a matrix
        or `return_raw=True`; a copy with the results if `inplace=False`; otherwise `None`.
        Results are written to:

        - `X.obs[key_added]`: the score of each cell.

        For a backed `X` the results are also saved to its file, unless
        [`set_auto_persist`][actionet.set_auto_persist] is off.

    Raises
    ------
    ValueError
        For an unknown `algorithm`, or a local algorithm without `labels`; if `X.obsp` has no
        `network_key` or `X.obs` no `labels`; unless `return_raw=True`, if `X` is a view of a
        backed object, or a backed `X` was opened read-only, or `inplace=False` for a backed `X`.

    Warns
    -----
    UserWarning
        If some cells have no label (local algorithms).

    See Also
    --------
    - [`build_network`][actionet.build_network]: Build the cell network.
    - [`compute_network_diffusion`][actionet.compute_network_diffusion]: Diffuse scores over the
      network.

    Notes
    -----
    `"local_coreness"` is the coreness of a cell in the network of its group alone, divided by
    the standard deviation of the coreness in that group. `"local_pagerank"` runs one PageRank
    per group, restarted from the cells of the group and divided by its largest score; a cell
    gets the score of its own group.
    """
    valid_algorithms = {"coreness", "pagerank", "local_coreness", "local_pagerank"}
    if algorithm not in valid_algorithms:
        raise ValueError(
            f"Invalid algorithm '{algorithm}'. Must be one of {sorted(valid_algorithms)}."
        )

    from ..tools.anndata import label_array, require_copyable, resolve_network

    is_anndata = isinstance(X, AnnData)

    if is_anndata:
        require_copyable(X, inplace, "compute_network_centrality", return_raw=return_raw)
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

    assignments: np.ndarray | None = None
    missing: np.ndarray | None = None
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
        elif isinstance(labels, pd.api.extensions.ExtensionArray):
            raw_labels = labels
        elif isinstance(labels, (pd.Series, pd.Index)):
            raw_labels = labels.array  # numpy would make nullable integers floats
        else:
            raw_labels = label_array(labels)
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
            # The score of the cell's own group. networkCentrality() of actionet-r takes the largest
            # score over all groups.
            centrality = np.zeros(n_cells, dtype=np.float64)
            labeled = np.flatnonzero(~missing)
            centrality[labeled] = scores[labeled, assignments[labeled]]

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

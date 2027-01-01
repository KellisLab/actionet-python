"""Clustering helpers and high-level clustering APIs."""

from contextlib import contextmanager
import random
from typing import Literal, Optional, Union

from anndata import AnnData
import numpy as np
import scipy.sparse as sp

from .._warnings import warn
from ..io.persist import persist_updates


def _normalize_objective(objective_function: str) -> str:
    if not isinstance(objective_function, str):
        raise TypeError("`objective_function` must be a string")
    _obj_lower = objective_function.strip().lower()
    if _obj_lower == "modularity":
        return "modularity"
    if _obj_lower == "cpm":
        return "CPM"
    raise ValueError("`objective_function` must be one of {'modularity', 'CPM'}")


def _undirected(adjacency, label: str):
    """The network, or for an asymmetric one the larger weight of each pair of cells, with a warning."""
    if not sp.issparse(adjacency):
        merged = np.maximum(adjacency, adjacency.T)
        change, largest = np.max(merged - adjacency, initial=0.0), np.max(np.abs(adjacency), initial=0.0)
    else:
        transposed = adjacency.T.tocsr()
        if (
            np.array_equal(transposed.indptr, adjacency.indptr)
            and np.array_equal(transposed.indices, adjacency.indices)
            and np.array_equal(transposed.data, adjacency.data)
        ):
            return adjacency
        merged = adjacency.maximum(transposed).tocsr()
        difference = (merged - adjacency).tocsr()
        change = np.max(difference.data, initial=0.0)
        largest = np.max(np.abs(adjacency.data), initial=0.0)
    if change <= 1e-6 * largest:  # rounding
        return adjacency
    warn(
        f"{label} is not symmetric. It is clustered as an undirected network, with the larger weight "
        "of each pair of cells.",
        UserWarning,
    )
    return merged


def _leiden_membership(
    adjacency,
    *,
    objective: str = "modularity",
    resolution_parameter: float = 1.0,
    initial_membership: Optional[np.ndarray] = None,
    n_iterations: int = 3,
    min_size: int = 3,
    beta: float = 0.01,
    random_state: Optional[int] = 0,
    label: str = "Network",
) -> tuple[np.ndarray, Optional[float]]:
    """Run Leiden on a square adjacency matrix.

    Returns cluster labels relabelled by decreasing size starting at 1, with
    clusters smaller than ``min_size`` assigned 0, and the partition modularity
    when ``objective == "modularity"`` (``None`` otherwise).
    """
    if resolution_parameter <= 0:
        raise ValueError("`resolution_parameter` must be > 0.")
    if n_iterations == 0:
        raise ValueError("`n_iterations` cannot be 0. Use positive values or -1.")
    if min_size < 1:
        raise ValueError("`min_size` must be >= 1")

    if sp.issparse(adjacency):
        adjacency = adjacency.tocsr(copy=False)
        if adjacency.indptr.dtype != adjacency.indices.dtype:
            target_dtype = np.result_type(adjacency.indptr, adjacency.indices)
            adjacency.indptr = adjacency.indptr.astype(target_dtype, copy=False)
            adjacency.indices = adjacency.indices.astype(target_dtype, copy=False)
        if not np.isfinite(adjacency.data).all():
            raise ValueError(f"{label} contains non-finite edge weights.")
    else:
        adjacency = np.asarray(adjacency)
        if not np.isfinite(adjacency).all():
            raise ValueError(f"{label} contains non-finite edge weights.")
    adjacency = _undirected(adjacency, label)

    import igraph  # takes long to import, and only this function needs it

    # Build the graph from COO edges rather than via Weighted_Adjacency, which
    # materialises a Python-level dense or slow COO roundtrip regardless of
    # sparse input.  The manual COO path is ~9x faster on realistic cell-cell
    # graphs (benchmark: 50 k cells, 30 neighbours each: 1.6 s → 0.18 s).
    n_obs = adjacency.shape[0]
    if sp.issparse(adjacency):
        coo = adjacency.tocoo(copy=False)
    else:
        coo = sp.coo_matrix(adjacency)

    # Keep only the upper triangle (including diagonal for self-loops) so that
    # each undirected edge is added exactly once.
    mask = coo.row <= coo.col
    src = coo.row[mask].tolist()
    dst = coo.col[mask].tolist()
    weights = coo.data[mask].tolist()

    # Pass zip() as a lazy iterator to avoid materialising an extra list of tuples.
    graph = igraph.Graph(n=n_obs, edges=zip(src, dst), directed=False)
    graph.es["weight"] = weights

    @contextmanager
    def _igraph_rng(seed):
        if seed is None:
            yield
            return
        try:
            igraph.set_random_number_generator(random.Random(int(seed)))
            yield
        finally:
            igraph.set_random_number_generator(random)

    with _igraph_rng(random_state):
        part = graph.community_leiden(
            objective_function=objective,
            weights="weight",
            resolution=resolution_parameter,
            beta=beta,
            initial_membership=initial_membership,
            n_iterations=n_iterations,
        )

    # --- Relabel clusters by size ---
    _raw_labels = np.asarray(part.membership, dtype=np.int64).reshape(-1)
    if _raw_labels.size == 0:
        clusters = _raw_labels.astype(np.int32, copy=False)
    else:
        if np.any(_raw_labels < 0):
            raise ValueError("Leiden membership contains negative labels.")
        _counts = np.bincount(_raw_labels)
        _kept = np.where(_counts >= min_size)[0]
        _remap = np.zeros(_counts.shape[0], dtype=np.int32)
        if _kept.size > 0:
            _order = np.argsort(-_counts[_kept], kind="stable")
            _remap[_kept[_order]] = np.arange(1, _kept.size + 1, dtype=np.int32)
        clusters = _remap[_raw_labels]

    modularity = float(part.modularity) if objective == "modularity" else None
    return clusters, modularity


def cluster_network(
    adata: AnnData,
    objective_function: Literal["modularity", "CPM", "cpm"] = "modularity",
    resolution_parameter: float = 1.0,
    initial_membership: Optional[Union[str, np.ndarray]] = None,
    n_iterations: int = 3,
    min_size: int = 3,
    network_key: str = "actionet",
    key_added: Optional[str] = None,
    beta: float = 0.01,
    random_state: Optional[int] = 0,
    return_raw: bool = False,
    inplace: bool = True,
) -> Optional[Union[AnnData, np.ndarray]]:
    """Cluster the cells on the cell network with the Leiden algorithm.

    Leiden (igraph) runs on the edge weights of `adata.obsp[network_key]`. Clusters are numbered
    `1, 2, ...` by decreasing size; the cells of clusters smaller than `min_size` get `0`.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    objective_function : str
        One of `"modularity"`, `"CPM"` or `"cpm"`.
        Quality that Leiden maximizes: the modularity, or the Constant Potts Model.
    resolution_parameter : float
        Resolution, above 0; larger values give more and smaller clusters. For `"CPM"`, it is
        about the smallest density of edge weight within a cluster; the `"jsd"` weights of
        [`build_network`][actionet.build_network] are at most 1, so values well below `1` are
        needed (`1` leaves every cell alone).
    initial_membership : str or numpy.ndarray or None
        Clusters to start from: a column of `adata.obs`, or an array with one label per cell.
        `None` starts from one cluster per cell.
    n_iterations : int
        Number of iterations of Leiden; a negative value iterates until an iteration changes no
        cluster.
    min_size : int
        Smallest size of a cluster; the cells of smaller clusters get the label `0`.
    network_key : str
        Key of the cell network in `adata.obsp`, from [`build_network`][actionet.build_network].
        It is read as undirected: of an asymmetric network, the larger weight of each pair of
        cells is used, with a warning.
    key_added : str or None
        Key of the results (see Returns). `None` uses `f"leiden_{network_key}"`.
    beta : float
        Randomness of the refinement step of Leiden.
    random_state : int or None
        Seed of the random numbers of igraph. `None` leaves its random number generator as it is.
    return_raw : bool
        Return the labels instead of writing them into `adata`; `inplace` is then ignored.
    inplace : bool
        Write the results into `adata`. If `False`, write them into a copy and return it; not
        available for a backed `adata`.

    Returns
    -------
    AnnData, numpy.ndarray or None
        The labels, an int32 array with one entry per cell, if `return_raw=True`; a copy with
        the results if `inplace=False`; otherwise `None`. Results are written to:

        - `adata.obs[key_added]`: the cluster of each cell, int32, `0` for small clusters.
        - `adata.uns[f"{key_added}_params"]`: the parameters of the run; with `"modularity"`,
          also the modularity of the clusters, `modularity`.

        For a backed `adata` the results are also saved to its file, unless
        [`set_auto_persist`][actionet.set_auto_persist] is off.

    Raises
    ------
    ValueError
        If `adata.obsp` has no `network_key` or `adata.obs` no `initial_membership`, or the
        initial labels have missing values; for an unknown `objective_function`; if `adata` is a
        view of a backed object, or a backed `adata` was opened read-only; if `inplace=False`
        for a backed `adata`.

    Warns
    -----
    UserWarning
        If the network is not symmetric.

    See Also
    --------
    - [`build_network`][actionet.build_network]: Build the cell network.
    - [`annotate_clusters`][actionet.annotate_clusters]: Annotate the clusters with known marker
      genes.

    Notes
    -----
    Runs with the same `random_state` and input give the same clusters.
    """
    from ..tools.anndata import require_copyable, resolve_network
    require_copyable(adata, inplace, "cluster_network", return_raw=return_raw)

    if resolution_parameter <= 0:
        raise ValueError("`resolution_parameter` must be > 0.")
    if n_iterations == 0:
        raise ValueError("`n_iterations` cannot be 0. Use positive values or -1.")
    if min_size < 1:
        raise ValueError("`min_size` must be >= 1")

    adjacency = resolve_network(adata, network_key)
    if adjacency.shape != (adata.n_obs, adata.n_obs):
        raise ValueError(
            f"Network '{network_key}' must be shape ({adata.n_obs}, {adata.n_obs}), "
            f"got {adjacency.shape}."
        )

    objective = _normalize_objective(objective_function)

    # --- Encode initial membership ---
    init_membership: Optional[np.ndarray] = None
    if initial_membership is not None:
        if isinstance(initial_membership, str):
            if initial_membership not in adata.obs:
                raise ValueError(
                    f"Initial membership key '{initial_membership}' not found in adata.obs."
                )
            _labels = np.asarray(adata.obs[initial_membership].values)
        else:
            _labels = np.asarray(initial_membership)

        _labels = _labels.reshape(-1)
        if _labels.shape[0] != adata.n_obs:
            raise ValueError(
                f"`initial_membership` length ({_labels.shape[0]}) does not match adata.n_obs ({adata.n_obs})."
            )

        if np.issubdtype(_labels.dtype, np.integer):
            _encoded = _labels.astype(np.int64, copy=False)
            if np.any(_encoded < 0):
                raise ValueError("`initial_membership` cannot contain negative labels.")
        else:
            from pandas import Categorical

            _cat = Categorical(_labels)
            _encoded = np.asarray(_cat.codes, dtype=np.int64)
            if np.any(_encoded < 0):
                raise ValueError(
                    "`initial_membership` contains missing values. Fill/drop missing values before clustering."
                )

        _, init_membership = np.unique(_encoded, return_inverse=True)
        init_membership = np.asarray(init_membership, dtype=np.int64)

    # Leiden through igraph directly, not scanpy.tl.leiden: only the network in obsp is needed.
    clusters, modularity = _leiden_membership(
        adjacency,
        objective=objective,
        resolution_parameter=resolution_parameter,
        initial_membership=init_membership,
        n_iterations=n_iterations,
        min_size=min_size,
        beta=beta,
        random_state=random_state,
        label=f"Network '{network_key}'",
    )

    if return_raw:
        return clusters

    if not inplace:
        adata = adata.copy()

    if key_added is None:
        key_added = f"leiden_{network_key}"

    params = {
        "algorithm": "leiden",
        "network_key": network_key,
        "objective_function": objective,
        "resolution_parameter": float(resolution_parameter),
        "beta": float(beta),
        "n_iterations": int(n_iterations),
        "min_size": int(min_size),
        "initial_membership": initial_membership if isinstance(initial_membership, str) else None,
        "random_state": None if random_state is None else int(random_state),
    }
    if modularity is not None:
        params["modularity"] = modularity

    persist_updates(
        adata,
        obs={key_added: clusters},
        uns={f"{key_added}_params": params},
    )

    if not inplace:
        return adata
    return None

"""Construction of the cell network from a cells x features matrix (HNSW search)."""

from typing import Literal, Optional

import numpy as np
import scipy.sparse as sp
from anndata import AnnData

from .. import _core
from ..io.persist import persist_updates


def _check_hnsw_param(name: str, value) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer or None, got {value!r}")
    if isinstance(value, (float, np.floating)):
        if not float(value).is_integer():
            raise ValueError(f"{name} must be a positive integer or None, got {value!r}")
        value = int(value)
    if not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer or None, got {value!r}")
    return int(value)


def _build_network_matrix(
    H: np.ndarray,
    *,
    algorithm: str = "k*nn",
    distance_metric: str = "jsd",
    density: float = 1.0,
    n_threads: int = 0,
    mutual_edges_only: bool = True,
    M: Optional[int] = None,
    ef_construction: Optional[int] = None,
    ef: Optional[int] = None,
    k: int = 10,
    deterministic: bool = False,
    verbose: bool = True,
    label: str = "input matrix",
):
    """Build the cell-cell graph for ``H`` (cells x features) and return it as float32 SciPy CSR."""
    M = _check_hnsw_param("M", M)
    ef_construction = _check_hnsw_param("ef_construction", ef_construction)
    ef = _check_hnsw_param("ef", ef)

    try:
        return _core.build_network(
            np.asarray(H), algorithm, distance_metric, density, n_threads,
            M, ef_construction, ef, mutual_edges_only, k, deterministic, verbose
        )
    except ValueError as exc:
        if "NaN or Inf" in str(exc):
            raise ValueError(
                f"{label} contains NaN or Inf values. "
                "Clean the input matrix before building a network."
            ) from exc
        raise


def build_network(
    adata: AnnData,
    algorithm: Literal["knn", "k*nn"] = "k*nn",
    distance_metric: Literal["jsd", "l2", "ip"] = "jsd",
    density: float = 1.0,
    n_threads: int = 0,
    mutual_edges_only: bool = True,
    M: Optional[int] = None,
    ef_construction: Optional[int] = None,
    ef: Optional[int] = None,
    k: int = 10,
    obsm_key: str = "H_stacked",
    key_added: str = "actionet",
    inplace: bool = True,
    deterministic: bool = False,
    verbose: bool = True,
) -> Optional[AnnData]:
    """Build the cell network from the archetype memberships of the cells.

    Each cell is joined to its nearest neighbors in `adata.obsm[obsm_key]`, found with an
    approximate search (HNSW). Edge weights are similarities, larger for closer cells.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    algorithm : str
        Neighbors of each cell. `"k*nn"` keeps a number that adapts to the distances of the
        nearest cells (adaptive k-nearest neighbors), among the
        `k_max = min(n_cells - 1, 5 * round(sqrt(n_cells)))` nearest; `"knn"` keeps the `k`
        nearest.
    distance_metric : str
        Distance between cells. `"jsd"`: the Jensen-Shannon distance, for memberships; each row
        is clipped to [0, 1] and scaled to sum to 1, and edge weights are `1 -` the distance.
        `"l2"`: the squared Euclidean distance. `"ip"`: `1 -` the inner product.
    density : float
        `"k*nn"` only: larger values keep more neighbors per cell, within the `k_max` nearest.
        Must be positive.
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
    mutual_edges_only : bool
        Keep only pairs of cells that are among each other's neighbors, weighted by the geometric
        mean of their two similarities. If `False`, keep every pair: one found from both cells
        gets the mean of the two similarities, one found from one cell half its similarity.
    M : int or None
        Number of links per cell in the search index; more find neighbors more accurately, at
        the cost of time and memory. `None` uses `16`. At least `2`.
    ef_construction : int or None
        Breadth of the search while the index is built. `None` uses `max(200, 4 * k)` for
        `"knn"` and `max(200, k_max)` for `"k*nn"`; with `"k*nn"`, smaller values are raised to
        `k_max`.
    ef : int or None
        Breadth of the search for the neighbors of a cell. `None` uses `max(200, 5 * k)` for
        `"knn"` and `max(200, k_max)` for `"k*nn"`; with `"k*nn"`, smaller values are raised to
        `k_max`.
    k : int
        `"knn"` only: number of neighbors of each cell.
    obsm_key : str
        Key of the cells x features matrix in `adata.obsm`; by default the archetype memberships
        from [`run_action`][actionet.run_action].
    key_added : str
        Key of the results (see Returns).
    inplace : bool
        Write the results into `adata`. If `False`, write them into a copy and return it; not
        available for a backed `adata`.
    deterministic : bool
        Give the same network for every number of threads and on every run (see Notes). Cells
        are then added to the search index on one thread, which is slower; the search for
        neighbors still runs on `n_threads`.
    verbose : bool
        Print progress messages.

    Returns
    -------
    AnnData or None
        A copy with the results if `inplace=False`, otherwise `None`. Results are written to:

        - `adata.obsp[key_added]`: the network, a symmetric cells x cells
          [`csr_matrix`][scipy.sparse.csr_matrix] of float32 weights, without self-loops.

        For a backed `adata` the results are also saved to its file, unless
        [`set_auto_persist`][actionet.set_auto_persist] is off.

    Raises
    ------
    ValueError
        If `adata.obsm` has no `obsm_key`, or it holds NaN or infinite values; if `adata` is a
        view of a backed object, or a backed `adata` was opened read-only; if `inplace=False`
        for a backed `adata`.
    RuntimeError
        For an unknown `algorithm` or `distance_metric`.

    See Also
    --------
    - [`run_action`][actionet.run_action]: Compute the archetype memberships that the network is
      built from.
    - [`cluster_network`][actionet.cluster_network]: Cluster the cells on the network.
    - [`layout_network`][actionet.layout_network]: Lay out the network in 2D or 3D.

    Notes
    -----
    With several threads, the search index depends on the order in which the threads add cells,
    so a few edges can differ between runs on the same input; `deterministic=True` avoids that.
    Networks can still differ slightly between machines: the `"jsd"` distance uses the widest
    SIMD instructions of the CPU (`build_info()["simd"]["jsd"]`), and the index draws random
    numbers from the C++ standard library.

    Examples
    --------
    >>> import actionet as an
    >>> an.reduce_kernel(adata)
    >>> an.run_action(adata)
    >>> an.build_network(adata)
    >>> adata.obsp["actionet"].shape  # cells x cells
    """
    from ..tools.anndata import require_copyable
    require_copyable(adata, inplace, "build_network")
    if obsm_key not in adata.obsm:
        raise ValueError(f"Archetype matrix '{obsm_key}' not found. Run run_action first.")

    H = adata.obsm[obsm_key]
    G = _build_network_matrix(
        H.toarray() if sp.issparse(H) else H,
        algorithm=algorithm,
        distance_metric=distance_metric,
        density=density,
        n_threads=n_threads,
        mutual_edges_only=mutual_edges_only,
        M=M,
        ef_construction=ef_construction,
        ef=ef,
        k=k,
        deterministic=deterministic,
        verbose=verbose,
        label=f"obsm['{obsm_key}']",
    )

    if not inplace:
        adata = adata.copy()
    persist_updates(adata, obsp={key_added: G})
    if not inplace:
        return adata
    return None

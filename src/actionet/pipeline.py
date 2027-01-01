"""Main ACTIONet pipeline functions."""

import operator
from typing import Optional, Literal
import numpy as np
from anndata import AnnData

from ._progress import report_progress
from .action import (
    run_action,
)
from .visualization import (
    compute_node_colors,
    layout_network,
)
from .visualization.layout import resolve_layout_engine
from .network import (
    build_network,
    compute_network_centrality,
    compute_network_diffusion,
)
from .tools import scale
from .tools.anndata import require_copyable
from .io.checkpoint import checkpoint_backed
from .io.persist import (
    get_auto_persist,
    is_backed_adata,
    is_writable_backed,
    set_auto_persist,
)


def run_actionet(
    adata: AnnData,
    k_min: int = 2,
    k_max: int = 30,
    reduction_key: str = "action",
    network_key: str = "actionet",
    min_observations: int = 2,
    max_iter: int = 50,
    specificity_threshold: float = -3.0,
    network_metric: Literal["jsd", "l2", "ip"] = "jsd",
    network_algorithm: Literal["k*nn", "knn"] = "k*nn",
    network_density: float = 1.0,
    network_M: Optional[int] = None,
    network_ef_construction: Optional[int] = None,
    network_ef: Optional[int] = None,
    network_k: int = 100,
    mutual_edges_only: bool = True,
    layout_method: Literal["umap", "tumap", "largevis"] = "umap",
    layout_epochs: int = 100,
    layout_spread: float = 1.0,
    layout_min_dist: float = 1.0,
    layout_init_key: str | None = None,
    layout_3d: bool = True,
    layout_parallel: bool = True,
    n_threads: int = 0,
    seed: int = 0,
    inplace: bool = True,
    network_deterministic: bool = False,
    verbose: bool = True,
    layout_engine: Optional[Literal["uwot", "actionet"]] = None,
) -> Optional[AnnData]:
    """
    Run the complete ACTIONet pipeline.

    This function executes the full ACTIONet workflow on a precomputed
    kernel reduction. It needs ``adata.obsm[reduction_key]`` from
    :func:`reduce_kernel`, and ``adata.obsm[layout_init_key]`` if that is given;
    the expression matrix is not read.

    1. ACTION archetypal analysis (:func:`run_action`)
    2. Network construction (:func:`build_network`)
    3. Network centrality: coreness within each archetype's cells
       (:func:`compute_network_centrality`)
    4. Smoothing of the archetype footprints by network diffusion
       (:func:`compute_network_diffusion`)
    5. 2D and, if ``layout_3d``, 3D layout (:func:`layout_network`)
    6. Node colors from the 3D layout (:func:`compute_node_colors`)

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix (cells x features).
    k_min : int, optional (default: 2)
        Minimum number of archetypes.
    k_max : int, optional (default: 30)
        Maximum number of archetypes. Values above the rank of the reduction,
        normally its number of components, are lowered to it, with a warning.
    reduction_key : str, optional (default: "action")
        Key for storing/retrieving reduced representation in adata.obsm.
    network_key : str, optional (default: "actionet")
        Key for storing network in adata.obsp.
    min_observations : int, optional (default: 2)
        Minimum observations per archetype.
    max_iter : int, optional (default: 50)
        Maximum iterations for ACTION algorithm.
    specificity_threshold : float, optional (default: -3.0)
        Archetypes whose specificity z-score is below this are dropped. A more
        negative value keeps more archetypes.
    network_metric : {"jsd", "l2", "ip"}, optional (default: "jsd")
        Distance metric for network construction:
        - "jsd": Jensen-Shannon divergence
        - "l2": L2 norm
        - "ip": Inner product
    network_algorithm : {"knn", "k*nn"}, optional (default: "k*nn")
        Algorithm for network construction:
        - "knn": k-nearest neighbors
        - "k*nn": k-star nearest neighbors (adaptive)
    network_density : float, optional (default: 1.0)
        Density factor for network construction.
    network_M : int or None, optional (default: None)
        HNSW graph connectivity for network construction. ``None`` resolves
        to 16.
    network_ef_construction : int or None, optional (default: None)
        HNSW construction search breadth. ``None`` resolves to
        ``max(200, 4 * network_k)`` for ``"knn"`` and ``max(200, kNN)`` for
        ``"k*nn"`` (``kNN = 5 * sqrt(n_obs)``). For ``"k*nn"``, explicit
        values are floored at ``kNN``. See :func:`build_network`.
    network_ef : int or None, optional (default: None)
        HNSW query search breadth. ``None`` resolves to
        ``max(200, 5 * network_k)`` for ``"knn"`` and ``max(200, kNN)`` for
        ``"k*nn"``. For ``"k*nn"``, explicit values are floored at ``kNN``.
    network_k : int, optional (default: 100)
        Number of nearest neighbors for ``network_algorithm="knn"``.
    mutual_edges_only : bool, optional (default: True)
        Keep only mutual nearest neighbors.
    layout_method : {"umap", "tumap", "largevis"}, optional (default: "umap")
        Layout algorithm (UMAP, t-UMAP, or LargeVis).
    layout_epochs : int, optional (default: 100)
        Number of optimization epochs for layout.
    layout_spread : float, optional (default: 1.0)
        Spread parameter for UMAP.
    layout_min_dist : float, optional (default: 1.0)
        Minimum distance parameter for UMAP.
    layout_init_key : str or None, optional (default: None)
        Alternate key in ``adata.obsm`` used as the initial coordinate matrix for UMAP
        optimization. Can be any embedding in ``adata.obsm`` with >=2 columns (e.g. "action"). `None` defaults to "archetype_footprint" (generated by this function).
    layout_3d : bool, optional (default: True)
        If True, compute both 2D and 3D layouts.
    layout_parallel : bool, optional (default: True)
        Use multiple threads for layout computation.
    layout_engine : {"uwot", "actionet"} or None, optional (default: None)
        Layout engine of both layouts (see :func:`layout_network`). `None` uses the default engine:
        ``ACTIONET_LAYOUT_ENGINE`` if set, else "uwot" when the build has it, else "actionet". With
        "actionet", a flat z column of the 3D initial coordinates gets a small seeded jitter, N(0, 1e-4).
    n_threads : int, optional (default: 0)
        Number of threads (0=auto). With more than one, repeated runs can give
        slightly different networks; see Notes.
    seed : int, optional (default: 0)
        Random seed of the layouts. No other step uses random numbers from it.
    inplace : bool, optional (default: True)
        If True, modifies adata in place. If False, returns modified copy.
        ``False`` is not supported for backed AnnData (see Notes).
    network_deterministic : bool, optional (default: False)
        Build the same network for every number of threads and on every run, at
        the cost of building its search index on one thread. See
        :func:`build_network`.
    verbose : bool, optional (default: True)
        Report progress. Messages go to the ``actionet.progress`` logger, which
        prints to stdout unless the application has configured logging. The C++
        core prints its own messages directly.

    Returns
    -------
    AnnData or None
        If inplace=False, returns modified AnnData object.
        If inplace=True, returns None and modifies adata in place.

    Updates AnnData
    ---------------
    adata.obsm["H_stacked"] : np.ndarray
        Stacked archetype footprints.
    adata.obsm["H_merged"] : np.ndarray
        Merged archetype footprints.
    adata.obsm["archetype_footprint"] : np.ndarray
        Diffused archetype footprints.
    adata.obs["assigned_archetype"] : pd.Series
        Dominant archetype per cell.
    adata.obs["node_centrality"] : pd.Series
        Network centrality scores.
    adata.obsp[network_key] : sparse matrix
        Cell-cell similarity network: symmetric CSR with float32 weights.
    adata.obsm[f"{layout_method}_2d_{network_key}"] : np.ndarray
        2D layout coordinates.
    adata.obsm[f"{layout_method}_3d_{network_key}"] : np.ndarray
        3D layout coordinates (if layout_3d=True).
    adata.obsm[f"colors_{network_key}"] : np.ndarray
        RGB colors for 3D layout (if layout_3d=True).
    adata.uns["action_params"] : dict
        Parameters and effective ``k_min`` / ``k_max`` of the ACTION run.

    Notes
    -----
    **Reproducibility:** With several threads, a few edges of the network depend
    on the timing of the threads, even with a fixed ``seed``, and so do the
    results computed from it. Use ``network_deterministic=True`` (or
    ``n_threads=1``) for reproducible networks on one machine.

    **Backed AnnData:** A writable backed object (``backed="r+"``) is written
    to its file once, after the last step, instead of after every step.
    Auto-persist (:func:`set_auto_persist`) is turned off for the run and
    restored afterwards, also when a step raises.

    - If auto-persist was already off, nothing is written; the results stay
      pending until :func:`checkpoint_backed` or the next structural operation.
    - If a step raises, the results of the completed steps are kept in memory
      but not written to the file. Call :func:`checkpoint_backed` to save them.

    ``inplace=False`` raises for backed AnnData, because anndata cannot copy a
    backed object without a target filename. Use ``inplace=True``, or load the
    data with ``adata.to_memory()`` first.

    Examples
    --------
    >>> import actionet as an
    >>> import anndata as ad
    >>> adata = ad.read_h5ad("data.h5ad")
    >>> an.reduce_kernel(adata, n_components=50)
    >>> adata = an.run_actionet(adata, k_max=50, inplace=False)
    >>> print(adata.obs['assigned_archetype'])

    See Also
    --------
    reduce_kernel : Compute kernel reduction
    run_action : Run ACTION decomposition
    build_network : Build cell-cell network
    """
    require_copyable(adata, inplace, "run_actionet")
    if layout_init_key is not None and layout_init_key not in adata.obsm:
        raise ValueError(
            f"Layout initial coordinates '{layout_init_key}' not found in adata.obsm."
        )
    if not inplace:
        adata = adata.copy()

    # Every step persists its results; for writable backed objects that is a
    # full-file rewrite each time, so writes are deferred to one checkpoint.
    defer_persist = is_backed_adata(adata) and is_writable_backed(adata)
    if defer_persist:
        auto_persist = get_auto_persist(adata)
        set_auto_persist(adata, False)

    try:
        # Step 1: ACTION archetypal analysis
        report_progress("Running ACTION decomposition...", verbose)
        run_action(
            adata,
            k_min=k_min,
            k_max=k_max,
            reduction_key=reduction_key,
            prenormalize=True,
            max_iter=max_iter,
            specificity_threshold=specificity_threshold,
            min_observations=min_observations,
            n_threads=n_threads,
            return_c_matrices=False,
            inplace=True,
            verbose=verbose,
        )

        # Step 2: Build ACTIONet
        report_progress("Building network...", verbose)
        build_network(
            adata,
            obsm_key="H_stacked",
            algorithm=network_algorithm,
            distance_metric=network_metric,
            density=network_density,
            M=network_M,
            ef_construction=network_ef_construction,
            ef=network_ef,
            k=network_k,
            mutual_edges_only=mutual_edges_only,
            key_added=network_key,
            n_threads=n_threads,
            inplace=True,
            deterministic=network_deterministic,
            verbose=verbose,
        )

        # Step 3: Compute network centrality (parity with R `runACTIONet`).
        # R uses `algorithm = "local_coreness"` keyed on `assigned_archetype`; we
        # mirror that here. Centrality is written to `adata.obs["node_centrality"]`
        # for downstream analysis and visualization.
        report_progress("Computing network centrality...", verbose)
        compute_network_centrality(
            adata,
            algorithm="local_coreness",
            labels="assigned_archetype",
            network_key=network_key,
            key_added="node_centrality",
            n_threads=n_threads,
            inplace=True,
        )

        # Step 4: Smooth archetype footprints via network diffusion
        report_progress("Computing archetype footprints via diffusion...", verbose)
        compute_network_diffusion(
            adata,
            scores="H_merged",
            network_key=network_key,
            norm_method="pagerank",
            key_added="archetype_footprint",
            n_threads=n_threads,
            inplace=True,
        )

        # Step 5: Compute 2D layout
        # One engine for both layouts and for the z-jitter of step 6.
        engine = resolve_layout_engine(layout_engine)
        report_progress(f"Computing 2D {layout_method.upper()} layout...", verbose)
        # Only the columns the layouts use are copied and scaled. `scale` works per column, and a
        # C-order copy keeps its sums in the same order as a copy of the whole matrix did.
        initial_coordinates = np.asarray(adata.obsm[layout_init_key or "archetype_footprint"])

        layout_2d_key = f"{layout_method}_2d_{network_key}"
        layout_network(
            adata,
            network_key=network_key,
            initial_coords=scale(np.ascontiguousarray(initial_coordinates[:, :2])),
            method=layout_method,
            n_components=2,
            min_dist=layout_min_dist,
            spread=layout_spread,
            n_epochs=layout_epochs,
            key_added=layout_2d_key,
            seed=seed,
            n_threads=n_threads if layout_parallel else 1,
            inplace=True,
            verbose=verbose,
            engine=engine,
        )

        # Step 6: Compute 3D layout (optional)
        if layout_3d:
            report_progress(f"Computing 3D {layout_method.upper()} layout...", verbose)

            # Warm-start: xy from converged 2D; z from the init matrix's 3rd column
            initial_coordinates_3d = np.column_stack([
                adata.obsm[layout_2d_key],
                initial_coordinates[:, 2] if initial_coordinates.shape[1] > 2 else np.zeros(adata.n_obs)
            ])
            initial_coordinates_3d = scale(initial_coordinates_3d)
            if engine == "actionet" and initial_coordinates.shape[1] < 3:
                # D9: a flat z column would stay flat (every z-difference is 0), so the new engine
                # gets a seeded N(0, 1e-4) jitter, added after `scale`. uwot's z stays 0.
                jitter = np.random.default_rng(operator.index(seed) % 2**64).normal(loc=0.0, scale=1e-4, size=adata.n_obs)
                initial_coordinates_3d[:, 2] += jitter

            layout_3d_key = f"{layout_method}_3d_{network_key}"
            layout_network(
                adata,
                network_key=network_key,
                initial_coords=initial_coordinates_3d,
                method=layout_method,
                n_components=3,
                min_dist=layout_min_dist,
                spread=layout_spread,
                n_epochs=layout_epochs // 2,
                key_added=layout_3d_key,
                seed=seed,
                n_threads=n_threads if layout_parallel else 1,
                inplace=True,
                verbose=verbose,
                engine=engine,
            )

            # Compute node colors from 3D coordinates
            report_progress("Computing node colors...", verbose)
            compute_node_colors(
                adata,
                embedding_key=layout_3d_key,
                key_added=f"colors_{network_key}",
                n_threads=n_threads,
                return_raw=False,
                verbose=verbose,
            )
    finally:
        if defer_persist:
            set_auto_persist(adata, auto_persist)

    if defer_persist and auto_persist:
        checkpoint_backed(adata)

    if not inplace:
        return adata
    return None

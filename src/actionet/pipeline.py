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



# run_actionet's layout methods; leopold and leopold2 need per-cell coefficients it does not pass.
_LAYOUT_METHODS = ("umap", "tumap", "largevis")
# Epochs of the 2D layout when `layout_epochs` is None. uwot keeps the earlier 100, so its
# layouts do not change while both engines exist. The new engine gets 200: in batch mode a cell
# moves once per epoch, and at 200k cells 100 epochs leave the 2D layout unconverged (label purity
# 0.96 against 0.998 at 200; 500 adds little). Evidence: plans/core_cleanup/PL_umap_layout.md,
# "PL.6 defaults", and tests/benchmark_results/core_cleanup/PL_gate/addendum/.
_DEFAULT_LAYOUT_EPOCHS = {"uwot": 100, "actionet": 200}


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
    layout_epochs: Optional[int] = None,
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
    """Run the ACTIONet workflow on a kernel reduction: archetypes, cell network and layouts.

    The steps run in this order, each with the settings below:

    1. [`run_action`][actionet.run_action]: the archetypes of the reduction, and the archetype of
       each cell.
    2. [`build_network`][actionet.build_network]: the cell network, from the weights of the cells
       on the archetypes of all k (`H_stacked`).
    3. [`compute_network_centrality`][actionet.compute_network_centrality]: the centrality of each
       cell among the cells of its archetype.
    4. [`compute_network_diffusion`][actionet.compute_network_diffusion]: the archetype
       footprints, the weights on the merged archetypes (`H_merged`) smoothed over the network.
    5. [`layout_network`][actionet.layout_network]: a 2D layout that starts from the footprints,
       then a 3D layout that starts from the 2D one.
    6. [`compute_node_colors`][actionet.compute_node_colors]: a color for each cell from the 3D
       layout.

    Only `adata.obsm[reduction_key]` (and `layout_init_key`) is read, not the expression matrix:
    run [`reduce_kernel`][actionet.reduce_kernel] first.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    k_min : int
        Smallest number of archetypes, at least 2.
    k_max : int
        Largest number of archetypes, or `-1` for the most that the reduction supports: its
        number of components, fewer if its rank is lower. Larger values are lowered to that, with
        a warning.
    reduction_key : str
        Key of the reduction in `adata.obsm`, cells x components, from
        [`reduce_kernel`][actionet.reduce_kernel] or a correction.
    network_key : str
        Key of the network in `adata.obsp`; it also names the layouts and colors (see Returns).
    min_observations : int
        Archetypes that are mixtures of fewer cells than this are dropped.
    max_iter : int
        Largest number of iterations of archetypal analysis for each number of archetypes.
    specificity_threshold : float
        Archetypes whose specificity, a z-score across all archetypes, is below this are dropped.
        A lower value keeps more.
    network_metric : str
        Distance between cells: `"jsd"` (Jensen-Shannon), `"l2"` (squared Euclidean) or `"ip"`
        (`1 -` the inner product); the `distance_metric` of
        [`build_network`][actionet.build_network].
    network_algorithm : str
        Neighbors of each cell: `"k*nn"` keeps a number that adapts to the distances of the
        nearest cells, `"knn"` the `network_k` nearest.
    network_density : float
        `"k*nn"` only: larger values keep more neighbors per cell. Must be positive.
    network_M : int or None
        Number of links per cell in the search index of the network. `None` uses `16`.
    network_ef_construction : int or None
        Breadth of the search while the index is built. `None` chooses it from the number of
        neighbors (see `ef_construction` of [`build_network`][actionet.build_network]).
    network_ef : int or None
        Breadth of the search for the neighbors of a cell. `None` chooses it from the number of
        neighbors (see `ef` of [`build_network`][actionet.build_network]).
    network_k : int
        `"knn"` only: number of neighbors of each cell.
    mutual_edges_only : bool
        Keep only pairs of cells that are among each other's neighbors. If `False`, keep every
        pair.
    layout_method : str
        Layout algorithm: `"umap"`, `"tumap"` or `"largevis"`. It also names the layouts.
    layout_epochs : int or None
        Epochs of the 2D layout; the 3D layout runs half as many, at least 1. `None` uses `200`
        with the `"actionet"` layout engine and `100` with `"uwot"`. `0` leaves the number of both
        layouts to [`layout_network`][actionet.layout_network]: `500` for up to 10,000 cells and
        `200` for more.
    layout_spread : float
        `"umap"` only: scale of the layout; with `layout_min_dist`, it sets how tightly cells
        are packed.
    layout_min_dist : float
        `"umap"` only: smallest distance between cells in the layout, relative to
        `layout_spread`.
    layout_init_key : str or None
        Key of the start of the layouts in `adata.obsm`, cells x 2 or more; its first columns
        are used, z-scored. `None` uses `"archetype_footprint"`, the footprints of step 4.
    layout_3d : bool
        Also compute the 3D layout and the colors.
    layout_parallel : bool
        Run the layouts on `n_threads` threads; if `False`, on one. The layouts are the same.
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
    seed : int
        Seed of the random numbers of the layouts; no other step uses it.
    inplace : bool
        Write the results into `adata`. If `False`, write them into a copy and return it; not
        available for a backed `adata`.
    network_deterministic : bool
        Build the same network for every number of threads and on every run (see Notes). Cells
        are then added to the search index on one thread, which is slower.
    verbose : bool
        Print progress messages. Those of `run_actionet` itself go to the `actionet.progress`
        logger at level INFO if the application has set up logging, and are printed otherwise;
        the steps print their own.
    layout_engine : str or None
        Engine of both layouts: `"uwot"` or `"actionet"` (see `engine` of
        [`layout_network`][actionet.layout_network]). `None` uses the default engine. With
        `"actionet"` and a start of 2 columns, the 3D layout starts from a third column of small
        seeded noise instead of zeros, which would keep it flat.

    Returns
    -------
    AnnData or None
        A copy with the results if `inplace=False`, otherwise `None`. Results are written to:

        - `adata.obsm["H_stacked"]`, `adata.obsm["H_merged"]`: the weights of each cell on the
          archetypes of all k and on the merged archetypes, cells x archetypes
          ([`run_action`][actionet.run_action]).
        - `adata.obs["assigned_archetype"]`: the merged archetype of each cell, 0-based
          (`run_action`).
        - `adata.uns["action_params"]`: the parameters of the ACTION run (`run_action`).
        - `adata.obsp[network_key]`: the cell network, a symmetric cells x cells
          [`csr_matrix`][scipy.sparse.csr_matrix] of float32 weights
          ([`build_network`][actionet.build_network]).
        - `adata.obs["node_centrality"]`: the centrality of each cell, `"local_coreness"` with
          the archetypes as groups
          ([`compute_network_centrality`][actionet.compute_network_centrality]).
        - `adata.obsm["archetype_footprint"]`: the footprints, cells x merged archetypes
          ([`compute_network_diffusion`][actionet.compute_network_diffusion]).
        - `adata.obsm[f"{layout_method}_2d_{network_key}"]`: the 2D layout, cells x 2
          ([`layout_network`][actionet.layout_network]).
        - `adata.obsm[f"{layout_method}_3d_{network_key}"]`: the 3D layout, cells x 3. Only with
          `layout_3d=True`.
        - `adata.obsm[f"colors_{network_key}"]`: the color of each cell, cells x 3 RGB values in
          [0, 1] ([`compute_node_colors`][actionet.compute_node_colors]). Only with
          `layout_3d=True`.

        `adata.obsm["C_stacked"]` and `adata.obsm["C_merged"]` are not stored, and those of an
        earlier `run_action` are removed. With the default keys, [`plot_umap`][actionet.plot_umap]
        plots the 2D layout in these colors. For a backed `adata` the results are also saved to
        its file, once after the last step, unless
        [`set_auto_persist`][actionet.set_auto_persist] is off (see Notes).

    Raises
    ------
    ValueError
        If `adata.obsm` has no `reduction_key` or `layout_init_key`, or `layout_init_key` has
        fewer than 2 columns; if `layout_method` or `layout_engine` is not one of its values; if
        `adata` is a view of a backed object, or a backed `adata` was opened read-only; if
        `inplace=False` for a backed `adata`.
    actionet.io.BackedFileLockError
        If another process holds the backed file.

    Warns
    -----
    UserWarning
        If `k_max` is lowered.

    See Also
    --------
    - [`reduce_kernel`][actionet.reduce_kernel]: Compute the reduction that the workflow starts
      from.
    - [`plot_umap`][actionet.plot_umap]: Plot the cells on the 2D layout.
    - [`compute_archetype_feature_specificity`][actionet.compute_archetype_feature_specificity]:
      Find the genes specific to each archetype.

    Notes
    -----
    With `network_deterministic=True` or `n_threads=1`, runs with the same `seed` give the same
    results on one machine, whatever the number of threads. Otherwise a few edges of the network
    depend on the order of the threads, and so does everything computed from it.

    For a backed `adata` opened with `backed="r+"`, the file is written once, after the last
    step, instead of after every step. If `set_auto_persist` is off, nothing is written; if a
    step raises, the results of the earlier steps stay in memory only. In both cases
    [`checkpoint_backed`][actionet.checkpoint_backed] saves them.

    Examples
    --------
    >>> import actionet as an
    >>> an.normalize_anndata(adata)
    >>> an.reduce_kernel(adata, n_components=30)
    >>> an.run_actionet(adata)
    >>> an.plot_umap(adata)  # the 2D layout, in the colors of the 3D layout
    """
    require_copyable(adata, inplace, "run_actionet")
    # The layout arguments are checked here, before step 1 writes anything.
    # One engine for both layouts and for the z-jitter of step 6.
    engine = resolve_layout_engine(layout_engine)
    layout_method = str(layout_method).lower()
    if layout_method not in _LAYOUT_METHODS:
        raise ValueError(
            f"Invalid `layout_method` '{layout_method}'. Must be one of {list(_LAYOUT_METHODS)}."
        )
    if layout_epochs is None:
        layout_epochs = _DEFAULT_LAYOUT_EPOCHS[engine]
    layout_epochs = operator.index(layout_epochs)
    if layout_epochs < 0:
        raise ValueError(f"`layout_epochs` must be non-negative; got {layout_epochs}.")
    # Half the epochs of the 2D layout, at least 1; `0` stays `0`, the automatic number.
    layout_epochs_3d = max(1, layout_epochs // 2) if layout_epochs > 0 else 0
    if layout_init_key is not None:
        if layout_init_key not in adata.obsm:
            raise ValueError(
                f"Layout initial coordinates '{layout_init_key}' not found in adata.obsm."
            )
        init_shape = np.shape(adata.obsm[layout_init_key])
        if len(init_shape) != 2 or init_shape[1] < 2:
            raise ValueError(
                f"`adata.obsm['{layout_init_key}']` must have at least 2 columns for the layouts; "
                f"got shape {init_shape}."
            )
    if not inplace:
        adata = adata.copy()

    # Every step persists its results; for writable backed objects that is a
    # full-file rewrite each time, so writes are deferred to one checkpoint.
    # The setting is restored in `finally`; if a step raises, the results of the
    # steps before it stay in memory, unsaved. A read-only backed object is not
    # deferred: its first step raises unless auto-persist is already off.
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

        # Step 3: Centrality of each cell within its archetype, as in R's
        # `runACTIONet` (`local_coreness` on `assigned_archetype`).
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

            # Warm-start: xy from converged 2D; z from the init matrix's 3rd column,
            # or zeros if it has two.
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
                n_epochs=layout_epochs_3d,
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

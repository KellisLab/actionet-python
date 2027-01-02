"""Network layout and node color visualization functions."""

import operator
from typing import Any, Literal

import numpy as np
from anndata import AnnData
from scipy import sparse as sp

from .. import _core
from ..decomposition import run_svd
from ..io.persist import persist_updates

# The layout is libactionet's `layoutUmap`, bound as `_core.layout_umap`, written clean-room from the
# spec plans/core_cleanup/PL_umap_layout_spec.md.
_METHODS = ("umap", "tumap", "largevis")


def _optimizer(opt_method: Any, batch: bool) -> str:
    """The optimizer that runs: "adam" in batch mode, "sgd" in place (spec §9, §15.2)."""
    if not isinstance(opt_method, str):
        raise TypeError(f"`opt_method` must be a string, got {type(opt_method).__name__} {opt_method!r}.")
    value = opt_method.strip().lower()
    if value not in ("adam", "sgd"):
        raise ValueError(f"`opt_method` must be 'adam' or 'sgd', got {opt_method!r}.")
    if not batch:
        return "sgd"
    if value == "sgd":
        # Batch SGD was removed after the PL.5 gate: at the default step it broke the layouts, and
        # it matched Adam at no step size tried.
        raise ValueError(
            "The layout has no SGD in batch mode (`opt_method='sgd'` with `batch=True`). Use the "
            "default `opt_method='adam'`, or `batch=False` for SGD in place."
        )
    return "adam"


def _engine_seed(seed: Any) -> int:
    """`seed` as the engine's unsigned 64-bit seed: an integer in [-2**63, 2**64), modulo 2**64.

    Python and numpy integers (`bool` too) are accepted. The range is what the parameter record can
    store.
    """
    try:
        value = operator.index(seed)
    except TypeError:
        raise TypeError(f"`seed` must be an integer, got {type(seed).__name__} {seed!r}.") from None
    if not -(2**63) <= value < 2**64:
        raise ValueError(
            f"`seed` must lie in [-2**63, 2**64), the integers the parameter record can store; got {value}."
        )
    return value % 2**64


def _dense_columns(coordinates: Any, n_columns: int) -> np.ndarray:
    """The first `n_columns` columns of 2D `coordinates`.

    Of a sparse matrix, only those columns are made dense.
    """
    if sp.issparse(coordinates):
        return coordinates.tocsr()[:, :n_columns].toarray()
    return np.asarray(coordinates)[:, :n_columns]


def layout_network(
    adata: AnnData,
    network_key: str = "actionet",
    initial_coords: str | np.ndarray | sp.spmatrix | None = None,
    layer: str | None = None,
    method: Literal["umap", "tumap", "largevis"] = "umap",
    n_components: int = 2,
    spread: float = 1.0,
    min_dist: float = 1.0,
    n_epochs: int = 0,
    learning_rate: float = 1.0,
    repulsion_strength: float = 1.0,
    negative_sample_rate: float = 3.0,
    batch: bool = True,
    a: float = 0.0,
    b: float = 0.0,
    opt_method: Literal["adam", "sgd"] = "adam",
    alpha: float = -1.0,
    beta1: float = 0.5,
    beta2: float = 0.9,
    eps: float = 1e-7,
    seed: int = 0,
    n_threads: int = 0,
    verbose: bool = True,
    key_added: str | None = None,
    inplace: bool = True,
) -> AnnData | None:
    """Compute a 2D or 3D layout of the cell network with UMAP or LargeVis.

    Cells that are close in the network `adata.obsp[network_key]` are placed close together. The
    layout starts from `initial_coords` and improves the objective of `method` for `n_epochs`
    epochs. [`run_actionet`][actionet.run_actionet] computes its 2D and 3D layouts with this
    function.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed, with the network in `adata.obsp`.
    network_key : str
        Key of the network in `adata.obsp`.
    initial_coords : str or array_like or None
        Start of the layout: a key of `adata.obsm`, or the coordinates, cells x `n_components`
        or more, dense or sparse; the first `n_components` columns are used. `None` uses the
        z-scored left singular vectors of `layer`.
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]). Used only for the singular
        vectors when `initial_coords` is `None`.
    method : str
        Objective: `"umap"`, `"tumap"` (UMAP with `a = b = 1`) or `"largevis"`.
    n_components : int
        Number of dimensions of the layout, usually 2 or 3.
    spread : float
        Scale of the layout; with `min_dist`, it sets how tightly cells are packed. Used only by
        `"umap"`, but checked for every `method`.
    min_dist : float
        Smallest distance between cells in the layout, relative to `spread`. Used only by
        `"umap"`, but checked for every `method`.
    n_epochs : int
        Number of epochs. `0` uses `500` for up to 10,000 cells and `200` for more.
    learning_rate : float
        Step size of the first epoch; it decreases linearly over the epochs.
    repulsion_strength : float
        Weight of the repulsion between cells that are not neighbors.
    negative_sample_rate : float
        Number of cells drawn as non-neighbors for each neighbor that moves a cell.
    batch : bool
        Move all cells at once in each epoch, from their positions at its start, with Adam; the
        layout is then the same for every number of threads. If `False`, cells move one neighbor
        at a time (stochastic gradient descent, as in the original UMAP), in parallel without
        locks: slower, and different between runs with more than one thread.
    a : float
        Shape of the similarity curve of the layout, with `b`; give both, or `a = b = 0` to fit
        both to `spread` and `min_dist`. Used only by `"umap"`, but checked for every `method`.
    b : float
        See `a`.
    opt_method : str
        Optimizer of batch mode; only `"adam"`. `batch=False` always uses stochastic gradient
        descent, and `"sgd"` is accepted only there.
    alpha : float
        Step size of the optimizer, in place of `learning_rate`. A negative value uses
        `learning_rate`.
    beta1 : float
        Adam: decay rate of the running mean of the gradients.
    beta2 : float
        Adam: decay rate of the running mean of the squared gradients.
    eps : float
        Adam: added to the denominator of each step, for stability.
    seed : int
        Seed of the random numbers of the layout, and of the singular vectors when
        `initial_coords` is `None`.
    n_threads : int
        Number of threads. `0` uses all OpenMP threads. The singular vectors of
        `initial_coords=None` are computed without this limit.
    verbose : bool
        Print progress messages.
    key_added : str or None
        Key of the layout in `adata.obsm`. `None` uses `f"{method}_{n_components}d_{network_key}"`,
        the key of [`run_actionet`][actionet.run_actionet] and the default `basis` of
        [`plot_umap`][actionet.plot_umap]: `"umap_2d_actionet"` with the defaults. Pass
        `"X_umap"` for the plots of scanpy.
    inplace : bool
        Write the results into `adata`. If `False`, write them into a copy and return it; not
        available for a backed `adata`.

    Returns
    -------
    AnnData or None
        A copy with the results if `inplace=False`, otherwise `None`. Results are written to:

        - `adata.obsm[key_added]`: the layout, cells x `n_components`.
        - `adata.uns[f"{key_added}_params"]`: the parameters of the run, and the values used
          where a parameter left them open (`resolved_n_epochs`, for example).

        For a backed `adata` the results are also saved to its file, unless
        [`set_auto_persist`][actionet.set_auto_persist] is off.

    Raises
    ------
    ValueError
        If `adata.obsp` has no `network_key`, `initial_coords` is missing from `adata.obsm` or
        has too few columns or values that are not finite, or `layer` is not in `adata.layers`
        when `initial_coords` is `None`; if `method` is not one of its values,
        `opt_method="sgd"` is given with `batch=True`, or a number is out of range (`min_dist`
        above `2 * spread`, for example); if `adata` is a view of a backed object, or a backed
        `adata` was opened read-only; if `inplace=False` for a backed `adata`.
    actionet.io.BackedFileLockError
        If another process holds the backed file.

    See Also
    --------
    - [`run_actionet`][actionet.run_actionet]: The workflow, with both layouts and the colors.
    - [`compute_node_colors`][actionet.compute_node_colors]: Color the cells by a 3D layout.
    - [`plot_umap`][actionet.plot_umap]: Plot the cells on a 2D layout.

    Notes
    -----
    With `batch=True`, the same `seed` gives the same layout on one machine for every number of
    threads. Other compilers and CPUs round differently, and a layout amplifies the
    differences.

    Examples
    --------
    >>> import actionet as an
    >>> an.layout_network(adata, n_components=3)  # adata.obsm["umap_3d_actionet"]
    """
    method = method.lower()
    if method not in _METHODS:
        raise ValueError(f"Invalid `method` '{method}'. Must be one of {sorted(_METHODS)}.")
    # Before the SVD initialization below, so that bad arguments cost nothing.
    optimizer = _optimizer(opt_method, batch)
    engine_seed = _engine_seed(seed)
    parameters = {
        "method": method,
        "n_components": n_components,
        "spread": spread,
        "min_dist": min_dist,
        "a": a,
        "b": b,
        "n_epochs": n_epochs,
        "learning_rate": learning_rate,
        "repulsion_strength": repulsion_strength,
        "negative_sample_rate": negative_sample_rate,
        "batch": batch,
        "alpha": alpha,
        "beta1": beta1,
        "beta2": beta2,
        "eps": eps,
    }
    _core.resolve_umap_layout(adata.n_obs, **parameters)

    from ..tools.anndata import require_copyable, resolve_network
    require_copyable(adata, inplace, "layout_network")
    G = resolve_network(adata, network_key)

    # Handle initial_coords
    initial_coords_source = (
        "svd" if initial_coords is None else initial_coords if isinstance(initial_coords, str) else "array"
    )
    if initial_coords is None:
        # Compute initial coordinates from SVD
        if verbose:
            if layer is not None:
                print(f"Computing initial coordinates from layer '{layer}' via SVD")
            else:
                print("Computing initial coordinates from adata.X via SVD")

        k = max(3, n_components)
        # The solver's seed is a C int; a seed outside its range is folded into it.
        svd_seed = operator.index(seed)
        if not -(2**31) <= svd_seed < 2**31:
            svd_seed %= 2**31
        svd_result = run_svd(
            adata,
            n_components=k,
            layer=layer,
            algorithm=None,
            max_iter=0,
            seed=svd_seed,
            verbose=verbose,
            return_operator_compatible=True,
        )

        # Get left singular vectors (cells × k) as initial coords
        initial_coords = svd_result["u"]  # cells x k in new orientation
        # Scale columns to have mean 0 and std 1
        initial_coords = (initial_coords - initial_coords.mean(axis=0)) / initial_coords.std(axis=0)
    elif isinstance(initial_coords, str):
        # initial_coords is a key in adata.obsm
        if initial_coords not in adata.obsm:
            raise ValueError(f"Initial coordinates '{initial_coords}' not found in adata.obsm.")
        initial_coords = adata.obsm[initial_coords]
    if not sp.issparse(initial_coords):
        initial_coords = np.asarray(initial_coords)

    # Validate initial_coords shape
    if initial_coords.ndim != 2:
        raise ValueError(f"initial_coords must have 2 dimensions, got {initial_coords.ndim}")
    if initial_coords.shape[0] != adata.n_obs:
        raise ValueError(
            f"Number of rows in initial_coords ({initial_coords.shape[0]}) "
            f"does not match number of cells in adata ({adata.n_obs})"
        )

    if initial_coords.shape[1] < n_components:
        raise ValueError(
            f"Number of columns in initial_coords ({initial_coords.shape[1]}) "
            f"must be >= n_components ({n_components})"
        )

    # The engine reads float32 or float64 with any strides, so the init is passed as a view of the
    # columns the layout uses, without a copy. It prints its progress to stderr, only if `verbose`.
    coords, used = _core.layout_umap(
        G=G,
        initial_coords=_dense_columns(initial_coords, n_components),
        **parameters,
        seed=engine_seed,
        thread_no=n_threads,
        verbose=verbose,
    )

    params = {
        "network_key": network_key,
        "initial_coords": initial_coords_source,
        "method": method,
        "n_components": int(n_components),
        "spread": float(spread),
        "min_dist": float(min_dist),
        "n_epochs": int(n_epochs),
        "learning_rate": float(learning_rate),
        "repulsion_strength": float(repulsion_strength),
        "negative_sample_rate": float(negative_sample_rate),
        "batch": bool(batch),
        "a": float(a),
        "b": float(b),
        "opt_method": str(opt_method),
        "alpha": float(alpha),
        "beta1": float(beta1),
        "beta2": float(beta2),
        "eps": float(eps),
        "seed": int(seed),
        # The values the engine used; largevis has no a and b.
        "resolved_n_epochs": int(used["n_epochs"]),
        "resolved_alpha": float(used["alpha"]),
        "resolved_opt_method": optimizer,
    }
    if method != "largevis":
        params["resolved_a"] = float(used["a"])
        params["resolved_b"] = float(used["b"])

    if key_added is None:
        key_added = f"{method}_{n_components}d_{network_key}"
    if not inplace:
        adata = adata.copy()
    persist_updates(adata, obsm={key_added: coords}, uns={f"{key_added}_params": params})
    if not inplace:
        return adata
    return None


def compute_node_colors(
    obj: AnnData | np.ndarray | sp.spmatrix,
    embedding_key: str = "umap_3d_actionet",
    key_added: str | None = "colors_actionet",
    n_threads: int = 1,
    return_raw: bool = False,
    verbose: bool = True,
) -> AnnData | np.ndarray:
    """Compute a color for every cell from its position in a 3D layout.

    Cells close in the layout get similar colors: the layout is mapped to the Lab color space, and
    from it to RGB. [`plot_umap`][actionet.plot_umap] colors the cells with them when it is given no
    `color` (see its `color_slot`).

    Parameters
    ----------
    obj : AnnData or array_like of float
        Cells x genes with the layout in `obsm`, in memory or backed; or the coordinates
        themselves, cells x 3 or more.
    embedding_key : str
        Key of the layout in `obj.obsm`, cells x 3 or more; only for an `AnnData`. The default is
        the 3D layout of [`run_actionet`][actionet.run_actionet], and of
        [`layout_network`][actionet.layout_network] with `n_components=3`.
    key_added : str or None
        Key of the colors in `obj.obsm`. The default is the key that `plot_umap` reads, and
        that `run_actionet` writes with its default `network_key`. `None` uses
        `f"colors_{embedding_key}"`.
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
    return_raw : bool
        Return the colors instead of writing them into `obj`.
    verbose : bool
        Print progress messages.

    Returns
    -------
    AnnData or numpy.ndarray
        For an `AnnData` without `return_raw`, `obj` itself, with the colors in
        `obj.obsm[key_added]`: cells x 3, RGB values in [0, 1]. Otherwise the colors. For a
        backed `obj` the results are also saved to its file, unless
        [`set_auto_persist`][actionet.set_auto_persist] is off.

    Raises
    ------
    ValueError
        If `embedding_key` is not in `obj.obsm`, or the layout has fewer than 3 columns; if `obj`
        is a view of a backed object, or a backed `obj` was opened read-only.
    actionet.io.BackedFileLockError
        If another process holds the backed file.

    See Also
    --------
    - [`layout_network`][actionet.layout_network]: Compute the layout.
    - [`plot_umap`][actionet.plot_umap]: Plot the cells with their colors.

    Examples
    --------
    >>> import actionet as an
    >>> an.layout_network(adata, n_components=3)  # adata.obsm["umap_3d_actionet"]
    >>> an.compute_node_colors(adata)
    >>> adata.obsm["colors_actionet"].shape  # cells x 3
    """
    is_anndata = False
    if isinstance(obj, AnnData):
        is_anndata = True

    if is_anndata:
        from ..tools.anndata import require_copyable

        # Before the colors are computed; with `return_raw`, nothing is stored.
        require_copyable(obj, True, "compute_node_colors", return_raw=return_raw)
        if embedding_key not in obj.obsm:
            raise ValueError(
                f"Embedding '{embedding_key}' not found in adata.obsm. "
                f"Available keys: {list(obj.obsm.keys())}"
            )
        coordinates = obj.obsm[embedding_key]
    else:
        coordinates = obj
    coordinates = coordinates.toarray() if sp.issparse(coordinates) else np.asarray(coordinates)

    if coordinates.shape[1] < 3:
        raise ValueError(
            f"Embedding must have at least 3 dimensions, got {coordinates.shape[1]}"
        )

    # The first three left singular vectors of the coordinates (not centered), z-scored, give
    # a = 75 * z1, b = 75 * z2 and the lightness L = z3 rescaled to [25, 95]; Lab is converted
    # to RGB and clipped to [0, 1]. Only the z-scores use the threads.
    colors = _core.compute_node_colors(coordinates, n_threads, verbose)

    if is_anndata and not return_raw:
        # Add to adata
        if key_added is None:
            key_added = f"colors_{embedding_key}"

        persist_updates(obj, obsm={key_added: colors})
        return obj

    return colors

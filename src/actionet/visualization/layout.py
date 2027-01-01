"""Network layout and node color visualization functions."""

import os
from typing import Literal, Optional, Union
import numpy as np
from anndata import AnnData
from scipy import sparse as sp

from .. import _core
from ..io.persist import persist_updates
from ..decomposition import run_svd

# Layout engines: "uwot" (the default while it exists; compiled in unless libactionet is built with
# LIBACTIONET_WITH_UWOT=OFF) and "actionet" (the independent engine of phase PL). The private switch
# ACTIONET_LAYOUT_ENGINE selects the engine when the argument is None; plans/core_cleanup/PL_umap_layout.md.
LAYOUT_ENGINES = ("uwot", "actionet")
_LAYOUT_ENGINE_ENV = "ACTIONET_LAYOUT_ENGINE"


def _uwot_available() -> bool:
    return hasattr(_core, "layout_network")


def resolve_layout_engine(engine: Optional[str] = None) -> str:
    """Return the layout engine to use: `engine`, else `ACTIONET_LAYOUT_ENGINE`, else the default.

    The default is `"uwot"` when the build has it, otherwise `"actionet"`. The environment value is
    read on every call.
    """
    source = "`engine`"
    if engine is None:
        raw = os.environ.get(_LAYOUT_ENGINE_ENV)
        if raw is None:
            return "uwot" if _uwot_available() else "actionet"
        engine, source = raw, _LAYOUT_ENGINE_ENV
    if not isinstance(engine, str):
        raise TypeError("`engine` must be a string or None.")
    value = engine.strip().lower()
    if value not in LAYOUT_ENGINES:
        raise ValueError(f"{source} must be one of {', '.join(LAYOUT_ENGINES)}; got {engine!r}.")
    if value == "uwot" and not _uwot_available():
        raise ValueError(
            "The layout engine 'uwot' is not in this build (libactionet was built with "
            "LIBACTIONET_WITH_UWOT=OFF). Use engine='actionet'."
        )
    return value


def layout_network(
    adata: AnnData,
    network_key: str = "actionet",
    initial_coords: Optional[Union[str, np.ndarray]] = None,
    layer: Optional[str] = None,
    method: Literal["umap", "tumap", "largevis", "leopold", "leopold2"] = "umap",
    n_components: int = 2,
    spread: float = 1.0,
    min_dist: float = 1.0,
    n_epochs: int = 0,
    learning_rate: float = 1.0,
    repulsion_strength: float = 1.0,
    negative_sample_rate: float = 3.0,
    approx_pow: bool = True,
    pcg_rand: bool = True,
    rng_type: Optional[str] = None,
    batch: bool = True,
    grain_size: int = 1,
    a: float = 0.0,
    b: float = 0.0,
    opt_method: Literal["adam", "sgd"] = "adam",
    alpha: float = -1.0,
    beta1: float = 0.5,
    beta2: float = 0.9,
    eps: float = 1e-7,
    ai: Optional[np.ndarray] = None,
    aj: Optional[np.ndarray] = None,
    seed: int = 0,
    n_threads: int = 0,
    verbose: bool = True,
    key_added: Optional[str] = None,
    inplace: bool = True,
    engine: Optional[Literal["uwot", "actionet"]] = None,
) -> Optional[AnnData]:
    """Compute a 2D or 3D layout of the cell network with UMAP.

    Cells that are close in the network `adata.obsp[network_key]` are placed close together. The
    layout starts from `initial_coords` and improves the UMAP objective for `n_epochs` epochs.
    [`run_actionet`][actionet.run_actionet] computes its 2D and 3D layouts with this function.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed, with the network in `adata.obsp`.
    network_key : str
        Key of the network in `adata.obsp`.
    initial_coords : str or array_like or None
        Start of the layout: a key of `adata.obsm`, or the coordinates, cells x `n_components`
        or more; the first `n_components` columns are used. `None` uses the z-scored left
        singular vectors of `layer`.
    layer : str or None
        Layer of the singular vectors when `initial_coords` is `None`. `None` uses `X`.
    method : str
        Objective: `"umap"`, `"tumap"` (UMAP with `a = b = 1`) or `"largevis"`; with
        `engine="uwot"` also `"leopold"` and `"leopold2"`, which take per-cell coefficients `ai`
        and `aj`.
    n_components : int
        Number of dimensions of the layout, usually 2 or 3.
    spread : float
        `"umap"` only: scale of the layout; with `min_dist`, it sets how tightly cells are
        packed.
    min_dist : float
        `"umap"` only: smallest distance between cells in the layout, relative to `spread`.
    n_epochs : int
        Number of epochs. `0` uses `500` for up to 10,000 cells and `200` for more.
    learning_rate : float
        Step size of the first epoch; it decreases linearly over the epochs.
    repulsion_strength : float
        Weight of the repulsion between cells that are not neighbors.
    negative_sample_rate : float
        Number of cells drawn as non-neighbors for each neighbor that moves a cell.
    approx_pow : bool
        With `engine="uwot"`, approximate the power in the gradient of `"umap"`, which is
        faster. `engine="actionet"` always computes it exactly, as fast, and ignores this.
    pcg_rand : bool
        `engine="uwot"` only: the PCG random number generator if `True`, else Tausworthe.
        `rng_type` takes precedence.
    rng_type : str or None
        `engine="uwot"` only: random number generator, `"pcg"`, `"tausworthe"` or
        `"deterministic"`. `None` uses `pcg_rand`.
    batch : bool
        Move all cells at once in each epoch, from their positions at its start; the layout is
        then the same for every number of threads. If `False`, cells move one neighbor at a
        time (stochastic gradient descent, as in the original UMAP), in parallel without
        locks: slower, and different between runs with more than one thread.
    grain_size : int
        `engine="uwot"` only: smallest amount of work given to a thread.
    a : float
        `"umap"` only: shape of the similarity curve of the layout, with `b`. `a = b = 0` fits
        both to `spread` and `min_dist`.
    b : float
        `"umap"` only: see `a`.
    opt_method : str
        Optimizer of the batch mode: `"adam"`, or with `engine="uwot"` also `"sgd"`, which
        needs a much smaller step size (about `0.01`). With `batch=False`, the layout uses
        stochastic gradient descent whatever this is.
    alpha : float
        Step size of the optimizer, in place of `learning_rate`. A negative value uses
        `learning_rate`.
    beta1 : float
        Adam: decay rate of the running mean of the gradients.
    beta2 : float
        Adam: decay rate of the running mean of the squared gradients.
    eps : float
        Adam: added to the denominator of each step, for stability.
    ai : array_like or None
        `"leopold"` and `"leopold2"` only (`engine="uwot"`): a coefficient per cell.
    aj : array_like or None
        `"leopold2"` only (`engine="uwot"`): a second coefficient per cell.
    seed : int
        Seed of the random numbers of the layout, and of the singular vectors when
        `initial_coords` is `None`.
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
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
    engine : str or None
        Implementation of the layout: `"uwot"`, or `"actionet"`, an independent one that is
        being tested. `None` uses `"uwot"`, or `"actionet"` in a build without uwot. `"actionet"`
        is faster and needs several times less memory; it ignores `pcg_rand`, `rng_type`,
        `grain_size`, `ai` and `aj`, with a warning.

    Returns
    -------
    AnnData or None
        A copy with the results if `inplace=False`, otherwise `None`. Results are written to:

        - `adata.obsm[key_added]`: the layout, cells x `n_components`.
        - `adata.uns[f"{key_added}_params"]`: the engine and the parameters of the run.

        For a backed `adata` the results are also saved to its file, unless
        [`set_auto_persist`][actionet.set_auto_persist] is off.

    Raises
    ------
    ValueError
        If `adata.obsp` has no `network_key`, or `initial_coords` is missing from `adata.obsm`
        or has too few columns; if `method`, `engine` or `rng_type` is not one of its values,
        or `engine="actionet"` is given `"leopold"`, `"leopold2"`, or `opt_method="sgd"` with
        `batch=True`; if `adata` is a view of a backed object, or a backed `adata` was opened
        read-only.
    actionet.io.BackedFileLockError
        If another process holds the backed file.

    Warns
    -----
    UserWarning
        With `engine="actionet"`, if `pcg_rand`, `rng_type`, `grain_size`, `ai` or `aj` is not
        at its default.

    See Also
    --------
    - [`run_actionet`][actionet.run_actionet]: The workflow, with both layouts and the colors.
    - [`compute_node_colors`][actionet.compute_node_colors]: Color the cells by a 3D layout.
    - [`plot_umap`][actionet.plot_umap]: Plot the cells on a 2D layout.

    Notes
    -----
    With `batch=True`, the same `seed` gives the same layout on one machine for every number of
    threads. Other compilers and CPUs round differently, and a layout amplifies the
    differences. The two engines give different layouts of the same quality.

    Examples
    --------
    >>> import actionet as an
    >>> an.layout_network(adata, n_components=3)  # adata.obsm["umap_3d_actionet"]
    """
    engine = resolve_layout_engine(engine)

    valid_methods = {"umap", "tumap", "largevis", "leopold", "leopold2"}
    method = method.lower()
    if method not in valid_methods:
        raise ValueError(
            f"Invalid `method` '{method}'. Must be one of {sorted(valid_methods)}."
        )

    if engine == "uwot":
        rng_value = ""
        if rng_type is not None:
            if not isinstance(rng_type, str):
                raise TypeError("`rng_type` must be a string when provided.")
            rng_value = rng_type.strip().lower()
            valid_rng = {"pcg", "tausworthe", "deterministic"}
            if rng_value not in valid_rng:
                raise ValueError(
                    f"Invalid `rng_type` '{rng_type}'. Must be one of {sorted(valid_rng)}."
                )

        def _coerce_optional_vector(values: Optional[np.ndarray], name: str) -> Optional[np.ndarray]:
            if values is None:
                return None
            arr = np.asarray(values, dtype=np.float64).reshape(-1)
            if arr.shape[0] != adata.n_obs:
                raise ValueError(
                    f"`{name}` must have length {adata.n_obs} (number of observations), "
                    f"got {arr.shape[0]}."
                )
            return np.ascontiguousarray(arr, dtype=np.float64)

        ai_arr = _coerce_optional_vector(ai, "ai")
        aj_arr = _coerce_optional_vector(aj, "aj")

        if method == "leopold" and ai_arr is None:
            raise ValueError("`ai` must be provided when `method='leopold'`.")
        if method == "leopold2" and (ai_arr is None or aj_arr is None):
            raise ValueError("`ai` and `aj` must be provided when `method='leopold2'`.")
    else:
        from . import _layout_actionet

        # Before the SVD initialization below, so that bad arguments cost nothing.
        _layout_actionet.check_arguments(
            method=method, pcg_rand=pcg_rand, rng_type=rng_type, grain_size=grain_size, ai=ai, aj=aj,
            opt_method=opt_method, batch=batch,
        )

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
        svd_result = run_svd(
            adata,
            n_components=k,
            layer=layer,
            algorithm=None,
            max_iter=0,
            seed=seed,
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
    else:
        # initial_coords is a numpy array
        initial_coords = np.asarray(initial_coords)

    # Validate initial_coords shape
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

    resolved = {}
    if engine == "uwot":
        # Ensure initial_coords is float64 and C-contiguous (binding accepts double)
        initial_coords = np.ascontiguousarray(initial_coords, dtype=np.float64)
        coords = _core.layout_network(
            G=G,
            initial_coords=initial_coords,
            method=method,
            n_components=n_components,
            spread=spread,
            min_dist=min_dist,
            n_epochs=n_epochs,
            seed=seed,
            thread_no=n_threads,
            verbose=verbose,
            learning_rate=learning_rate,
            repulsion_strength=repulsion_strength,
            negative_sample_rate=negative_sample_rate,
            approx_pow=approx_pow,
            pcg_rand=pcg_rand,
            rng_type=rng_value,
            batch=batch,
            grain_size=grain_size,
            a=a,
            b=b,
            opt_method=opt_method,
            alpha=alpha,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            ai=ai_arr,
            aj=aj_arr,
        )
    else:
        # The new engine reads float32 or float64 and any strides, so the init is passed as it is.
        coords, resolved = _layout_actionet.compute_layout(
            G,
            np.asarray(initial_coords),
            method=method,
            n_components=n_components,
            spread=spread,
            min_dist=min_dist,
            n_epochs=n_epochs,
            learning_rate=learning_rate,
            repulsion_strength=repulsion_strength,
            negative_sample_rate=negative_sample_rate,
            approx_pow=approx_pow,
            batch=batch,
            a=a,
            b=b,
            opt_method=opt_method,
            alpha=alpha,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            seed=seed,
            n_threads=n_threads,
            verbose=verbose,
        )

    params = {
        "engine": engine,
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
    }
    if engine == "uwot":
        params.update({"approx_pow": bool(approx_pow), "pcg_rand": bool(pcg_rand), "rng_type": rng_value,
                       "grain_size": int(grain_size)})
    # The new engine also reports the values it used: resolved_n_epochs, resolved_alpha and, except for
    # largevis, resolved_a and resolved_b.
    params.update(resolved)

    if key_added is None:
        key_added = f"{method}_{n_components}d_{network_key}"
    if not inplace:
        adata = adata.copy()
    persist_updates(adata, obsm={key_added: coords}, uns={f"{key_added}_params": params})
    if not inplace:
        return adata
    return None


def compute_node_colors(
    obj: Union[AnnData, np.ndarray, sp.spmatrix],
    embedding_key: str = "umap_3d_actionet",
    key_added: Optional[str] = "colors_actionet",
    n_threads: int = 1,
    return_raw: bool = False,
    verbose: bool = True,
) -> Optional[Union[AnnData, np.ndarray]]:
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
        Key of the colors in `obj.obsm`. The default is the key that `plot_umap` reads and
        `run_actionet` writes. `None` uses `f"colors_{embedding_key}"`.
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
        if embedding_key not in obj.obsm:
            raise ValueError(
                f"Embedding '{embedding_key}' not found in adata.obsm. "
                f"Available keys: {list(obj.obsm.keys())}"
            )
        coordinates = obj.obsm[embedding_key]
    else:
        if isinstance(obj, sp.spmatrix):
            coordinates = obj.toarray()
        else:
            coordinates = np.asarray(obj)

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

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
    """
    Compute 2D/3D layout of ACTIONet graph.

    Parameters
    ----------
    adata
        Annotated data matrix with network.
    network_key
        Key in adata.obsp containing network.
    initial_coords
        Initial coordinates. Can be a key in adata.obsm, a numpy array, or None.
        If None, computes initial coordinates via SVD on the specified layer.
    layer
        Layer to use for computing initial coordinates via SVD (if initial_coords is None).
        If None, uses adata.X.
    method
        Layout method: "umap", "tumap", "largevis", "leopold", or "leopold2".
    n_components
        Number of dimensions (2 or 3).
    spread
        UMAP spread parameter.
    min_dist
        UMAP min_dist parameter.
    n_epochs
        Number of optimization epochs (0=auto).
    learning_rate
        Base learning rate.
    repulsion_strength
        Repulsion strength (uwot gamma).
    negative_sample_rate
        Negative sample rate.
    approx_pow
        Use approximate power function in UMAP gradient.
    pcg_rand
        Legacy RNG toggle (kept for backward compatibility).
    rng_type
        RNG implementation ("pcg", "tausworthe", "deterministic"). If provided,
        it takes precedence over `pcg_rand`.
    batch
        Use batch updates.
    grain_size
        Parallel grain size.
    a, b
        UMAP shape parameters. Zero values auto-compute from spread/min_dist.
    opt_method
        Optimizer: "adam" or "sgd".
    alpha, beta1, beta2, eps
        Optimizer hyperparameters.
    ai, aj
        Per-vertex coefficient vectors required for "leopold" (`ai`) and
        "leopold2" (`ai` and `aj`).
    seed
        Random seed.
    n_threads
        Number of threads.
    verbose
        Whether to print progress messages.
    key_added
        Key to store layout in adata.obsm. `None` uses `f"{method}_{n_components}d_{network_key}"`,
        the key of [`run_actionet`][actionet.run_actionet] and the default `basis` of
        [`plot_umap`][actionet.plot_umap]: `"umap_2d_actionet"` with the defaults. Pass
        `"X_umap"` for the plots of scanpy.
    inplace
        If True, modifies the AnnData object in place. If False, returns a new AnnData object with the results.
    engine
        Layout engine: "uwot", or "actionet", an independent implementation in testing. `None` uses
        "uwot".

    Returns
    -------
    None or AnnData
        If inplace=True, returns None and modifies adata in place. If inplace=False, returns a new AnnData object with the results.

    Updates AnnData
    --------------
    adata.obsm[key_added] : np.ndarray
        Layout coordinates (cells × n_components).
    adata.uns[f"{key_added}_params"] : dict
        The engine and parameters of the run.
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

        _layout_actionet.check_arguments(
            method=method, pcg_rand=pcg_rand, rng_type=rng_type, grain_size=grain_size, ai=ai, aj=aj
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
        "approx_pow": bool(approx_pow),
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
        params.update({"pcg_rand": bool(pcg_rand), "rng_type": rng_value, "grain_size": int(grain_size)})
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

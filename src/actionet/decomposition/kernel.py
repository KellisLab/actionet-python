"""Reduced-kernel decomposition of expression matrices.

Wraps the C++ reduce_kernel primitive for both in-memory and backed
inputs, with optional lazy transforms and precomputed SVDs.
"""

import warnings
from typing import Literal, Optional, Union

import numpy as np
from anndata import AnnData

from .. import _core
from .._reduction_params import load_reduction_params, reduction_params_key
from ..io.lazy_transform import (
    LazyTransform,
    _validate_lazy_transform,
)
from ..io.chunking import (
    DEFAULT_BACKED_READ_CHUNK_SIZE,
    resolve_backed_write_chunk_size,
)
from ..io.matrix_source import MatrixSource
from ..io.persist import persist_updates
from ..tools.anndata import anndata_to_matrix, require_copyable
from .svd import (
    _SVD_BACKEND_CPU,
    _SVD_ID_TO_ALGORITHM,
    _check_backed_resident,
    _lazy_solver_params,
    _normalize_algorithm,
    _open_solver_operator,
    _select_svd_algorithm,
    _select_svd_algorithm_backed,
    _svd_diagnostics,
    _warn_if_not_converged,
)


def reduce_kernel(
    adata: AnnData,
    n_components: int = 30,
    layer: Optional[str] = None,
    key_added: str = "action",
    svd_algorithm: Optional[str] = "auto",
    max_iter: int = 0,
    seed: int = 0,
    verbose: bool = True,
    precomputed_svd: Optional[dict] = None,
    backed_chunk_size: int = DEFAULT_BACKED_READ_CHUNK_SIZE,
    allow_compressed: bool = False,
    inplace: bool = True,
    backed_target_chunk_mb: Optional[float] = None,
    backed_n_threads: int = 0,
    lazy_transform: Optional[LazyTransform] = None,
    backed_write_chunk_size: Optional[int] = None,
    backed_resident: Union[bool, str] = "auto",
    backed_resident_budget_mb: Optional[float] = None,
) -> Optional[AnnData]:
    """Compute low-rank kernel reduction and persist outputs to AnnData.

    The reduction is the truncated SVD of the expression matrix after the
    gene-mean direction and each cell's mean are removed, with the left
    singular vectors rounded to a fine grid and scaled by the singular values.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix (cells x features). Supports both in-memory and
        backed (HDF5-streamed) AnnData objects.
    n_components : int
        Number of SVD components to retain (at least 1).
    layer : str or None
        Layer to use (None uses ``.X``). A layer of a backed object is used as
        AnnData holds it in memory; the ``backed_*`` options then have no
        effect.
    key_added : str
        Base key under which to store results in ``adata.obsm``, ``adata.varm``,
        and ``adata.uns``.
    svd_algorithm : str or None
        SVD algorithm: ``"auto"``, ``"lanczos"``, or ``"halko"``.
        ``"auto"`` selects based on matrix properties and storage mode
        (sparse in-memory → Lanczos; dense in-memory and all backed inputs →
        Halko). Sparse inputs with ``nnz > 2^31 - 1`` are supported directly
        by Lanczos; per-axis row/column counts must fit in ``INT_MAX``.
        Lanczos is accurate to about 1e-6. Halko's weakest components can be a
        few percent off at its defaults (up to 4% at 30 components on real
        data); pass ``"lanczos"`` when that matters.
    max_iter : int
        Maximum iterations for iterative SVD solvers (0 = solver default).
    seed : int
        Random seed for reproducibility.
    verbose : bool
        Print progress messages.
    precomputed_svd : dict or None
        Pre-computed SVD of the uncentered matrix with keys ``"u"``, ``"d"``,
        ``"v"``. The kernel is then a low-rank update of that truncated SVD
        instead of a solve of the centered matrix, and its last component is
        unreliable: it misses the part of the matrix the SVD discarded. The
        output keeps the width of the supplied SVD; *n_components* is ignored.
    backed_chunk_size : int
        Row/element chunk size for backed **read/compute** streaming
        (default ``8192``).
    allow_compressed : bool
        If True, allow compressed backed storage (may be slower). If False
        (default), auto-decompresses to a temporary file.
    inplace : bool
        Modify adata in place or return a copy.
    backed_target_chunk_mb : float or None
        Target chunk size in MiB for backed I/O (None = auto).
    backed_n_threads : int
        Thread count for backed operator compute loops (0 = auto).
    lazy_transform : LazyTransform or None
        Pre-computed lazy transform for backed inputs on ``.X`` only.
    backed_write_chunk_size : int or None
        Row/element chunk size for write-heavy backed preparation, currently
        automatic decompression. ``None`` (default) uses the shared write
        default of ``16384``. A first tuning value for atlas-scale rewrites
        is ``32768``, with proportional temporary-memory growth.
    backed_resident : bool or "auto"
        Whether a backed **sparse** matrix is kept in memory after the first
        of the 7 or 13 (Halko) or 30 to 40 (Lanczos) passes of the reduction,
        so that the others read nothing. Results are bitwise the same either way.
        ``"auto"`` (default) keeps it if it fits the budget: decoded, a matrix
        takes 12 bytes per stored value, and the default budget is a quarter
        of the memory limit of the process and at most half of the memory
        available now. ``False`` never keeps it; ``True`` always does. The
        memory is freed when the reduction ends. Dense backed matrices and
        in-memory inputs ignore the option. See :func:`.svd.run_svd`.
    backed_resident_budget_mb : float or None
        Budget in MiB for ``backed_resident="auto"``, replacing the default.

    Returns
    -------
    None or AnnData
        None if ``inplace=True``; modified copy if ``inplace=False``.

    Notes
    -----
    ``adata.uns[f"{key_added}_reduction_params"]`` contains:

    - ``sigma``: singular values used to build the kernel.
    - ``n_components``: number of components requested.
    - ``n_components_resolved``: number of components returned (smaller when the
      request exceeds what the matrix or the precomputed SVD allows).
    - ``layer``: the layer reduced (None for ``.X``).
    - ``svd_algorithm``: integer id of the SVD algorithm actually used
      (``0`` = Lanczos, ``1`` = Halko). ``None`` when ``precomputed_svd`` was
      supplied and no in-house SVD was run.
    - ``svd_algorithm_name``: human-readable name for ``svd_algorithm``
      (``"none"`` when a precomputed SVD was used).
    - ``svd_backend_requested`` / ``svd_backend_resolved``: SVD backend
      slot for future GPU dispatch. Both are currently ``"cpu"``.
    - ``used_precomputed_svd``: True when the caller supplied
      ``precomputed_svd``.
    - ``operator_mode``: True when the kernel ran over a backed HDF5
      operator (streaming path) instead of an in-memory matrix. False for
      layers, which AnnData holds in memory.
    - ``max_iter``, ``seed``: the solver settings requested, and
      ``svd_converged``, ``svd_n_restarts``, ``svd_n_matvec``: its
      diagnostics (see :func:`.svd.run_svd`). All absent when
      ``precomputed_svd`` was supplied.
    - Lazy-transform provenance (``lazy_row_scale`` etc.) when
      ``lazy_transform`` is supplied.

    Warns
    -----
    RuntimeWarning
        If Lanczos does not converge within ``max_iter`` iterations.
    UserWarning
        If ``precomputed_svd`` is supplied.
    """
    backed_chunk_size, backed_write_chunk_size = resolve_backed_write_chunk_size(
        backed_chunk_size,
        backed_write_chunk_size,
    )

    if backed_n_threads < 0:
        raise ValueError("`backed_n_threads` must be >= 0")
    _check_backed_resident(backed_resident, backed_resident_budget_mb)

    require_copyable(adata, inplace, "reduce_kernel")

    source = MatrixSource(adata, layer=layer)

    _validate_lazy_transform(lazy_transform, layer=layer, source=source)

    used_precomputed_svd = precomputed_svd is not None
    if used_precomputed_svd:
        warnings.warn(
            "reduce_kernel: with `precomputed_svd` the kernel is a low-rank update of a truncated "
            "SVD, and its last component is unreliable. Omit `precomputed_svd` to solve for the kernel directly.",
            UserWarning,
            stacklevel=2,
        )
    use_operator = source.reads_file
    algorithm_name = _normalize_algorithm(svd_algorithm, context="svd_algorithm")

    if not inplace:
        adata = adata.copy()

    if use_operator:
        svd_algorithm_id = (
            None if used_precomputed_svd else _select_svd_algorithm_backed(algorithm_name, verbose)
        )
        with _open_solver_operator(
            adata,
            source,
            context="reduce_kernel",
            lazy_transform=lazy_transform,
            chunk_size=backed_chunk_size,
            write_chunk_size=backed_write_chunk_size,
            allow_compressed=allow_compressed,
            target_chunk_mb=backed_target_chunk_mb,
            n_threads=backed_n_threads,
            verbose=verbose,
            resident=backed_resident,
            resident_budget_mb=backed_resident_budget_mb,
        ) as op:
            if precomputed_svd is None:
                result = _core.reduce_kernel(
                    op, n_components, svd_algorithm_id, max_iter, seed, verbose
                )
            else:
                result = _core.reduce_kernel_from_svd(
                    op,
                    precomputed_svd["u"],
                    precomputed_svd["d"],
                    precomputed_svd["v"],
                    verbose,
                )
    else:
        S = anndata_to_matrix(adata, layer=layer)
        svd_algorithm_id = (
            None if used_precomputed_svd else _select_svd_algorithm(source, S, algorithm_name, verbose)
        )

        if precomputed_svd is None:
            result = _core.reduce_kernel(
                S, n_components, svd_algorithm_id, max_iter, seed, verbose
            )
        else:
            result = _core.reduce_kernel_from_svd(
                S,
                precomputed_svd["u"],
                precomputed_svd["d"],
                precomputed_svd["v"],
                verbose,
            )

    sigma = np.asarray(result["sigma"]).ravel()
    params = {
        "sigma": sigma,
        "n_components": n_components,
        "n_components_resolved": int(sigma.size),
        "layer": layer,
        # No in-house solver ran for a precomputed SVD: None / "none".
        "svd_algorithm": svd_algorithm_id,
        "svd_algorithm_name": (
            "none" if used_precomputed_svd else _SVD_ID_TO_ALGORITHM[svd_algorithm_id]
        ),
        "svd_backend_requested": _SVD_BACKEND_CPU,
        "svd_backend_resolved": _SVD_BACKEND_CPU,
        "used_precomputed_svd": used_precomputed_svd,
        "operator_mode": use_operator,
    }
    if not used_precomputed_svd:
        diagnostics = _svd_diagnostics(result)
        _warn_if_not_converged(diagnostics, context="reduce_kernel")
        params.update({"max_iter": int(max_iter), "seed": int(seed), **diagnostics})
    params.update(_lazy_solver_params(lazy_transform))
    persist_updates(
        adata,
        obsm={
            key_added: result["S_r"],
            f"{key_added}_B": result["B"],
        },
        varm={
            f"{key_added}_U": result["U"],
            f"{key_added}_A": result["A"],
        },
        uns={reduction_params_key(key_added): params},
    )

    if not inplace:
        return adata
    return None


def reduce_kernel_from_svd(
    adata: AnnData,
    svd_result: dict,
    layer: Optional[str] = None,
    key_added: str = "action",
    verbose: bool = True,
    backed_chunk_size: int = DEFAULT_BACKED_READ_CHUNK_SIZE,
    inplace: bool = True,
    lazy_transform: Optional[LazyTransform] = None,
    backed_target_chunk_mb: Optional[float] = None,
    backed_n_threads: int = 0,
    backed_write_chunk_size: Optional[int] = None,
    backed_resident: Union[bool, str] = "auto",
    backed_resident_budget_mb: Optional[float] = None,
) -> Optional[AnnData]:
    """Compute reduced kernel using a precomputed SVD result.

    The last component is unreliable; see ``precomputed_svd`` in
    :func:`reduce_kernel`.

    Thin wrapper around :func:`reduce_kernel` that infers ``n_components``
    from the SVD result and passes it as ``precomputed_svd``. Its
    ``backed_write_chunk_size`` has the same auto-decompression semantics as
    :func:`reduce_kernel`; ``None`` uses the shared write default of
    ``16384`` (see :func:`reduce_kernel`). ``backed_resident`` and
    ``backed_resident_budget_mb`` are those of :func:`reduce_kernel`.
    """
    return reduce_kernel(
        adata=adata,
        n_components=int(np.asarray(svd_result["d"]).size),
        layer=layer,
        key_added=key_added,
        svd_algorithm=None,
        max_iter=0,
        seed=0,
        verbose=verbose,
        precomputed_svd=svd_result,
        backed_chunk_size=backed_chunk_size,
        inplace=inplace,
        backed_target_chunk_mb=backed_target_chunk_mb,
        backed_n_threads=backed_n_threads,
        lazy_transform=lazy_transform,
        backed_write_chunk_size=backed_write_chunk_size,
        backed_resident=backed_resident,
        backed_resident_budget_mb=backed_resident_budget_mb,
    )


def smooth_kernel(
    adata: AnnData,
    network_key: str = "actionet",
    reduction_key: str = "action",
    alpha: float = 0.85,
    max_iter: int = 5,
    norm_method: Union[int, Literal["pagerank", "pagerank_sym"]] = "pagerank",
    n_threads: int = 0,
    key_added: str = "action_smoothed",
    return_raw: bool = False,
) -> Union[AnnData, dict]:
    """Smooth the reduced kernel over the network.

    Applies network diffusion to the reduced representation, which can
    improve downstream analysis by leveraging local structure.

    The centering of :func:`reduce_kernel` is undone first, so the smoothed
    components describe the uncentered matrix. Batch and basal corrections are
    kept: the smoothed reduction has none of the directions they removed.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix with network and reduction.
    network_key : str
        Key in adata.obsp containing network.
    reduction_key : str
        Key in adata.obsm containing reduction to smooth.
    alpha : float
        Diffusion parameter.
    max_iter : int
        Number of iterations.
    norm_method : str or int
        Normalization method.
    n_threads : int
        Number of threads.
    key_added : str
        Key to store smoothed reduction.
    return_raw : bool
        If True, return raw diffusion outputs instead of updating adata.

    Returns
    -------
    AnnData or dict
        Returns the updated ``adata`` with ``adata.obsm[key_added]`` populated
        (or returns raw dict if ``return_raw=True``).
    """
    from ..tools.anndata import norm_method_to_int, resolve_network

    norm_method_code = norm_method_to_int(norm_method)
    if not 0 <= alpha <= 1:
        raise ValueError(f"'alpha' must be in [0, 1], got {alpha}.")

    resolve_network(adata, network_key)

    if reduction_key not in adata.obsm:
        raise ValueError(f"Reduction '{reduction_key}' not found.")

    params = load_reduction_params(adata, reduction_key)

    G = adata.obsp[network_key]
    S_r = np.asarray(adata.obsm[reduction_key], dtype=float, order="C")
    sigma = np.asarray(params["sigma"], dtype=float).reshape(-1)

    U_left = np.asarray(adata.varm[f"{reduction_key}_U"], dtype=float, order="C")
    A = np.asarray(adata.varm[f"{reduction_key}_A"], dtype=float, order="C")
    B = np.asarray(adata.obsm[f"{reduction_key}_B"], dtype=float, order="C")

    if sigma.shape[0] != S_r.shape[1]:
        raise ValueError("Size of 'sigma' does not match number of components in reduction.")

    # The first two columns of A and B center the matrix (reduce_kernel); corrections append
    # theirs, which must stay.
    if A.shape[1] >= 2 and (A[:, 1] == 1.0).all():
        A, B = A[:, :2], B[:, :2]
    elif A.shape[1] > 0:
        warnings.warn(
            f"smooth_kernel: varm['{reduction_key}_A'] does not start with the centering columns of "
            "reduce_kernel. All its columns are reversed, including those of a correction.",
            UserWarning,
            stacklevel=2,
        )

    # A corrected reduction can have fewer nonzero singular values than components.
    nonzero = np.abs(sigma) > np.finfo(float).eps
    V_right = np.divide(S_r, sigma, out=np.zeros_like(S_r), where=nonzero)
    svd_out = _core.perturbed_svd(U_left, sigma, V_right, -A, B)

    V_smooth = _core.compute_network_diffusion(
        G, svd_out["v"], alpha, max_iter, n_threads, True, norm_method_code, 1e-8
    )
    H = V_smooth @ np.diag(svd_out["d"])

    if return_raw:
        return {
            "U": U_left,
            "SVD_out": svd_out,
            "V_smooth": V_smooth,
            "H": H,
        }

    persist_updates(adata, obsm={key_added: H})
    return adata

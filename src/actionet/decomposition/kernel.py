"""Reduced-kernel decomposition of expression matrices.

Wraps the C++ reduce_kernel primitive for both in-memory and backed
inputs, with optional lazy transforms and precomputed SVDs.
"""

import contextvars
from typing import Literal

import numpy as np
from anndata import AnnData

from .. import _core
from .._reduction_params import load_reduction_params, reduction_params_key
from .._warnings import warn
from ..io.chunking import (
    DEFAULT_BACKED_READ_CHUNK_SIZE,
    resolve_backed_write_chunk_size,
)
from ..io.lazy_transform import (
    LazyTransform,
    _validate_lazy_transform,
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

# The public function that the user called, for the messages of reduce_kernel:
# reduce_kernel_from_svd runs it.
_CALLER: contextvars.ContextVar[str] = contextvars.ContextVar(
    "actionet_reduce_kernel_caller", default="reduce_kernel"
)


def _check_svd_keys(svd_result, *, name: str) -> None:
    """Raise if the argument `name` lacks one of the arrays of `run_svd` that the kernel needs."""
    missing = [repr(key) for key in ("u", "d", "v") if key not in svd_result]
    if missing:
        raise ValueError(f"`{name}` lacks {', '.join(missing)}; pass the dict that run_svd returns.")


def _check_svd_result(svd_result, shape: tuple[int, int], *, name: str) -> None:
    """Raise unless the argument `name` is a truncated SVD of a cells x genes matrix of `shape`."""
    _check_svd_keys(svd_result, name=name)
    u, d, v = (np.shape(svd_result[key]) for key in ("u", "d", "v"))
    # The binding takes the singular values as a vector, a row or a column.
    n_components = int(np.prod(d)) if len(d) == 1 or (len(d) == 2 and 1 in d) else -1
    n_cells, n_genes = shape
    if u != (n_cells, n_components) or v != (n_genes, n_components):
        raise ValueError(
            f"`{name}` does not fit the matrix of {n_cells} cells x {n_genes} genes: 'u' must be "
            "cells x components, 'd' the singular values and 'v' genes x components; got "
            f"{u}, {d} and {v}. Pass the SVD of this matrix, from run_svd."
        )


def reduce_kernel(
    adata: AnnData,
    n_components: int = 30,
    layer: str | None = None,
    key_added: str = "action",
    svd_algorithm: str | None = "auto",
    max_iter: int = 0,
    seed: int = 0,
    verbose: bool = True,
    precomputed_svd: dict | None = None,
    backed_chunk_size: int = DEFAULT_BACKED_READ_CHUNK_SIZE,
    allow_compressed: bool = False,
    inplace: bool = True,
    backed_target_chunk_mb: float | None = None,
    backed_n_threads: int = 0,
    lazy_transform: LazyTransform | None = None,
    backed_write_chunk_size: int | None = None,
    backed_resident: bool | str = "auto",
    backed_resident_budget_mb: float | None = None,
) -> AnnData | None:
    """Compute the kernel reduction of a cells x genes matrix.

    The reduction is the truncated SVD of the matrix after the mean gene profile is projected out
    of every cell and each cell is centered. Its cell factors, scaled by the singular values, are
    the input of [`run_action`][actionet.run_action].

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    n_components : int
        Number of components. A matrix with few cells or genes gives fewer, at most
        `min(n_cells, n_genes) - 1`.
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]).
    key_added : str
        Key of the results (see Returns).
    svd_algorithm : str
        Solver: `"auto"`, `"lanczos"` or `"halko"`. `"auto"` uses Halko for dense data and for
        backed objects, Lanczos otherwise. Halko's weakest components can be a few percent off;
        pass `"lanczos"` when they matter.
    max_iter : int
        Lanczos: the most restarts (`1000` if `0`); Halko: the power iterations (`5` if `0`).
    seed : int
        Seed of the random start of the solver.
    verbose : bool
        Print progress messages.
    precomputed_svd : dict or None
        Truncated SVD of the matrix from [`run_svd`][actionet.run_svd] to build the reduction from,
        instead of solving; the reduction then has its width and an unreliable last component.
    backed_chunk_size : int
        Largest number of rows (columns of a CSC file) in a block read from a backed file.
        `8192` by default.
    allow_compressed : bool
        Read a compressed backed matrix as it is. If `False`, it is first decompressed to a
        temporary file, which the many passes of a solve read faster.
    inplace : bool
        Write the results into `adata`. If `False`, write them into a copy and return it; not
        available for a backed `adata`.
    backed_target_chunk_mb : float or None
        Target size in MiB of a block of a backed matrix in memory. `None` chooses it from
        `backed_chunk_size` and the matrix.
    backed_n_threads : int
        Number of threads for a matrix that is read from a backed file. `0` uses all OpenMP
        threads.
    lazy_transform : LazyTransform or None
        Normalization of a backed `X` as it is read, from
        [`create_lazy_transform`][actionet.create_lazy_transform]; not for layers or in-memory data.
    backed_write_chunk_size : int or None
        Largest number of rows (columns of a CSC file) copied at a time to decompress a compressed
        backed matrix (see `allow_compressed`). `None` uses `16384`.
    backed_resident : bool or str
        Keep a backed sparse matrix in memory between passes, which changes no result; `"auto"`
        does so within the budget ([resident mode][keeping-the-matrix-in-memory-during-a-solve]).
    backed_resident_budget_mb : float or None
        Memory budget in MiB for `backed_resident="auto"`. `None` uses the smaller of a quarter
        of the memory limit and half of the available memory.

    Returns
    -------
    AnnData or None
        A copy with the results if `inplace=False`, otherwise `None`. Results are written to:

        - `adata.obsm[key_added]`: the cell factors, cells x components.
        - `adata.varm[f"{key_added}_U"]`: the gene loadings, genes x components.
        - `adata.varm[f"{key_added}_A"]` (genes x 2) and `adata.obsm[f"{key_added}_B"]`
          (cells x 2): the centering; the reduction is that of `X + B @ A.T`.
        - `adata.uns[f"{key_added}_reduction_params"]`: the parameters of the run, among them
          `sigma` (the singular values); without `precomputed_svd`, also the diagnostics of the
          solver, such as `svd_converged`.

        For a backed `adata` the results are also saved to its file, unless
        [`set_auto_persist`][actionet.set_auto_persist] is off.

    Raises
    ------
    ValueError
        If `layer` is not in `adata.layers`, or `precomputed_svd` does not fit the matrix; for an
        unknown `svd_algorithm`; if `adata` is a view of a backed object, or a backed `adata` was
        opened read-only; if `inplace=False` for a backed `adata`.
    actionet.io.BackedFileLockError
        If another process holds the backed file.

    Warns
    -----
    RuntimeWarning
        If Lanczos does not converge within `max_iter` restarts.
    UserWarning
        If `precomputed_svd` is given, or the disk lacks space to decompress a compressed backed
        matrix (it is then read compressed).

    See Also
    --------
    - [`run_svd`][actionet.run_svd]: Truncated SVD of the matrix as it is.
    - [`smooth_kernel`][actionet.smooth_kernel]: Smooth the cell factors over the cell network.
    - [`run_action`][actionet.run_action]: Find archetypes in the reduction.

    Notes
    -----
    Runs with the same seed give the same results; for sparse input, whatever the number of
    threads. A backed file and the same matrix in memory agree up to rounding.

    Examples
    --------
    >>> import actionet as an
    >>> an.normalize_anndata(adata)
    >>> an.reduce_kernel(adata, n_components=30)
    >>> adata.obsm["action"].shape  # cells x 30
    """
    backed_chunk_size, backed_write_chunk_size = resolve_backed_write_chunk_size(
        backed_chunk_size,
        backed_write_chunk_size,
    )

    if backed_n_threads < 0:
        raise ValueError("`backed_n_threads` must be >= 0")
    _check_backed_resident(backed_resident, backed_resident_budget_mb)

    context = _CALLER.get()
    require_copyable(adata, inplace, context)

    source = MatrixSource(adata, layer=layer)

    _validate_lazy_transform(lazy_transform, layer=layer, source=source)

    used_precomputed_svd = precomputed_svd is not None
    if used_precomputed_svd:
        svd_name = "precomputed_svd" if context == "reduce_kernel" else "svd_result"
        _check_svd_result(precomputed_svd, adata.shape, name=svd_name)
        advice = (
            "Omit `precomputed_svd`" if context == "reduce_kernel"
            else "Call reduce_kernel without `precomputed_svd`"
        )
        warn(
            f"{context}: with `{svd_name}` the kernel is a low-rank update of a truncated SVD, and "
            f"its last component is unreliable. {advice} to solve for the kernel directly.",
            UserWarning,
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
            context=context,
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
        # The core computes at most min(shape) - 1 components with Lanczos, min(shape) - 2 with
        # Halko; a precomputed SVD keeps its width.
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
            # S_r: the core rounds the left singular vectors to multiples of
            # 0.01 / sqrt(n_cells) to suppress numerical noise, then scales them by sigma.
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
    layer: str | None = None,
    key_added: str = "action",
    verbose: bool = True,
    backed_chunk_size: int = DEFAULT_BACKED_READ_CHUNK_SIZE,
    inplace: bool = True,
    lazy_transform: LazyTransform | None = None,
    backed_target_chunk_mb: float | None = None,
    backed_n_threads: int = 0,
    backed_write_chunk_size: int | None = None,
    backed_resident: bool | str = "auto",
    backed_resident_budget_mb: float | None = None,
) -> AnnData | None:
    """Compute the kernel reduction of a cells x genes matrix from its truncated SVD.

    The same as [`reduce_kernel`][actionet.reduce_kernel] with `precomputed_svd=svd_result`: the
    reduction is built from the SVD instead of solved for. It has as many components as the SVD,
    and its last component is unreliable.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    svd_result : dict
        Truncated SVD of the matrix, as [`run_svd`][actionet.run_svd] returns it: `"u"` (cells x
        components), `"d"` and `"v"` (genes x components).
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]).
    key_added : str
        Key of the results (see Returns).
    verbose : bool
        Print progress messages.
    backed_chunk_size : int
        Largest number of rows (columns of a CSC file) in a block read from a backed file.
        `8192` by default.
    inplace : bool
        Write the results into `adata`. If `False`, write them into a copy and return it; not
        available for a backed `adata`.
    lazy_transform : LazyTransform or None
        Normalization of a backed `X` as it is read, from
        [`create_lazy_transform`][actionet.create_lazy_transform]; not for layers or in-memory data.
    backed_target_chunk_mb : float or None
        Target size in MiB of a block of a backed matrix in memory. `None` chooses it from
        `backed_chunk_size` and the matrix.
    backed_n_threads : int
        Number of threads for a matrix that is read from a backed file. `0` uses all OpenMP
        threads.
    backed_write_chunk_size : int or None
        Largest number of rows (columns of a CSC file) copied at a time to decompress a compressed
        backed matrix, which this function always does. `None` uses `16384`.
    backed_resident : bool or str
        Keep a backed sparse matrix in memory between passes, which changes no result; `"auto"`
        does so within the budget ([resident mode][keeping-the-matrix-in-memory-during-a-solve]).
    backed_resident_budget_mb : float or None
        Memory budget in MiB for `backed_resident="auto"`. `None` uses the smaller of a quarter
        of the memory limit and half of the available memory.

    Returns
    -------
    AnnData or None
        A copy with the results if `inplace=False`, otherwise `None`. The results are those of
        [`reduce_kernel`][actionet.reduce_kernel], without solver diagnostics.

    Raises
    ------
    ValueError
        If `svd_result` lacks `"u"`, `"d"` or `"v"`, or does not fit the matrix; if `layer` is not
        in `adata.layers`; if `adata` is a view of a backed object, or a backed `adata` was opened
        read-only; if `inplace=False` for a backed `adata`.
    actionet.io.BackedFileLockError
        If another process holds the backed file.

    Warns
    -----
    UserWarning
        Always, because the last component is unreliable. Also if the disk lacks space to
        decompress a compressed backed matrix (it is then read compressed).

    See Also
    --------
    - [`reduce_kernel`][actionet.reduce_kernel]: Solve for the kernel reduction directly.
    """
    _check_svd_keys(svd_result, name="svd_result")
    # No solver runs: svd_algorithm, max_iter and seed are placeholders. The messages of
    # reduce_kernel, the check of the shapes included, name this function and `svd_result`.
    caller = _CALLER.set("reduce_kernel_from_svd")
    try:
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
    finally:
        _CALLER.reset(caller)


def smooth_kernel(
    adata: AnnData,
    network_key: str = "actionet",
    reduction_key: str = "action",
    alpha: float = 0.85,
    max_iter: int = 5,
    norm_method: int | Literal["pagerank", "pagerank_sym"] = "pagerank",
    n_threads: int = 0,
    key_added: str = "action_smoothed",
    return_raw: bool = False,
) -> AnnData | dict:
    """Smooth the cell factors of a kernel reduction over the cell network.

    The centering of [`reduce_kernel`][actionet.reduce_kernel] is undone first; batch and basal
    corrections are kept. The cell factors of that matrix are then diffused over the network, a
    PageRank with restart probability `1 - alpha`, and scaled by the singular values.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    network_key : str
        Key of the cell network in `adata.obsp`, from [`build_network`][actionet.build_network].
    reduction_key : str
        Key of the reduction in `adata.obsm`, from [`reduce_kernel`][actionet.reduce_kernel] or a
        correction.
    alpha : float
        Damping factor of the diffusion, in [0, 1]. `0` returns the cell factors of the matrix
        without its centering, unsmoothed; larger values smooth more.
    max_iter : int
        Largest number of diffusion steps after the first; diffusion stops earlier once a step
        changes the factors by less than `1e-8`.
    norm_method : str or int
        Normalization of the network: `"pagerank"` (`0`) by column sums, `1` by row sums, and
        `"pagerank_sym"` (`2`) by the square roots of both.
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
    key_added : str
        Key of the result in `adata.obsm`.
    return_raw : bool
        Return the intermediate results instead of writing into `adata` (see Returns).

    Returns
    -------
    AnnData or dict
        `adata`, with the smoothed cell factors in `adata.obsm[key_added]`, cells x components.
        For a backed `adata` they are also saved to its file, unless
        [`set_auto_persist`][actionet.set_auto_persist] is off. With `return_raw=True`, `adata`
        is not changed, and a dict is returned with the smoothed factors `"H"`, the
        intermediates `"V_smooth"` and `"SVD_out"`, and the gene loadings `"U"`.

    Raises
    ------
    ValueError
        If `adata.obsp` has no `network_key`, `adata.obsm` no `reduction_key` or `adata.uns` no
        parameter record of it; for an unknown `norm_method` or an `alpha` outside [0, 1]; unless
        `return_raw=True`, if `adata` is a view of a backed object, or a backed `adata` was opened
        read-only.

    Warns
    -----
    UserWarning
        If `adata.varm[f"{reduction_key}_A"]` does not start with the centering of
        [`reduce_kernel`][actionet.reduce_kernel]; all its columns are then undone.

    See Also
    --------
    - [`reduce_kernel`][actionet.reduce_kernel]: Compute the reduction that is smoothed.
    - [`build_network`][actionet.build_network]: Build the cell network.
    - [`impute_features`][actionet.impute_features]: Impute expression, also from the smoothed
      reduction.
    """
    from ..tools.anndata import norm_method_to_int, resolve_network

    require_copyable(adata, True, "smooth_kernel", return_raw=return_raw)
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
        warn(
            f"smooth_kernel: varm['{reduction_key}_A'] does not start with the centering columns of "
            "reduce_kernel. All its columns are reversed, including those of a correction.",
            UserWarning,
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

"""Batch correction and normalization utilities."""

from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from .. import _core
from .._reduction_params import load_reduction_params, reduction_params_key
from ..decomposition.svd import (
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
from ..io.chunking import DEFAULT_BACKED_WRITE_CHUNK_SIZE, validate_chunk_size
from ..io.lazy_transform import LazyTransform, _validate_lazy_transform
from ..io.matrix_source import MatrixSource
from ..io.persist import persist_updates
from ._batch_design import (
    _CONFOUNDED_CELL_FRAC,
    _CONFOUNDED_ENTROPY_RATIO,
    _DEFAULT_MAX_BATCH_FRAC,
    _RANK_REL_TOL,
    _SHARE_FACTOR,
    _SHARE_THRESHOLD_CAP,
    _WithinGroupDesign,
    _batch_confounding,
    _batch_design,
    _coerce_depth,
    _dominated_groups,
    _dominance_thresholds,
    _factorize_labels,
    _group_means,
    _group_sums,
    _obs_labels,
    _strata_codes,
    _strata_keys,
    build_batch_design,
    estimate_batch_groups,
)
from .anndata import anndata_to_matrix, require_copyable


def _load_reduction_state(adata: AnnData, reduction_key: str) -> tuple[np.ndarray, ...]:
    """``S_r, U, A, B, sigma`` of a reduction, in the order of ``_core.orthogonalize``."""
    if reduction_key not in adata.obsm:
        raise ValueError(f"Reduction '{reduction_key}' not found. Run reduce_kernel first.")

    params = load_reduction_params(adata, reduction_key)
    old_S_r = np.asarray(adata.obsm[reduction_key], dtype=float, order="C")  # cells x k
    old_U = np.asarray(adata.varm[f"{reduction_key}_U"], dtype=float, order="C")
    old_A = np.asarray(adata.varm[f"{reduction_key}_A"], dtype=float, order="C")
    old_B = np.asarray(adata.obsm[f"{reduction_key}_B"], dtype=float, order="C")
    old_sigma = np.asarray(params["sigma"], dtype=float).reshape(-1)

    if old_S_r.shape[0] != adata.n_obs:
        raise ValueError("Reduction matrix has unexpected shape; expected cells x components.")
    if old_sigma.shape[0] != old_S_r.shape[1]:
        raise ValueError("Size of 'sigma' does not match number of components in reduction.")

    return old_S_r, old_U, old_A, old_B, old_sigma


def _matrix_name(layer: Optional[str]) -> str:
    return "adata.X" if layer is None else f"adata.layers['{layer}']"


def _solve_correction(
    adata: AnnData,
    source: MatrixSource,
    state: tuple[np.ndarray, ...],
    directions: Callable[[Any], np.ndarray],
    *,
    reduction_key: str,
    layer: Optional[str],
    context: str,
    lazy_transform: Optional[LazyTransform],
    backed_chunk_size: int,
    svd_algorithm: Optional[str],
    max_iter: int,
    seed: int,
    allow_compressed: bool,
    backed_n_threads: int,
    backed_resident: Any = "auto",
    backed_resident_budget_mb: Optional[float] = None,
) -> tuple[dict, dict[str, Any]]:
    """Remove ``directions(S)`` (genes x q) from the reduction *state* of the matrix ``S``.

    ``S`` is the matrix itself, or its operator if it is backed. Returns the ``_core`` result
    and the solver and transform provenance for ``uns``.
    """
    algorithm_name = _normalize_algorithm(svd_algorithm, context="svd_algorithm")

    def solve(S, algorithm_id: int) -> dict:
        Z = directions(S)
        try:
            return _core.orthogonalize(S, *state, Z, algorithm_id, max_iter, seed)
        except ValueError as exc:
            # Files from earlier versions and from R do not record the layer.
            computed_from = load_reduction_params(adata, reduction_key).get("layer", layer)
            if "does not match this matrix" not in str(exc) or computed_from == layer:
                raise
            raise ValueError(
                f"{exc} It was computed from {_matrix_name(computed_from)}; "
                f"this correction reads {_matrix_name(layer)}."
            ) from None

    reads_file = source.reads_file
    if reads_file:
        algorithm_id = _select_svd_algorithm_backed(algorithm_name, verbose=False)
        with _open_solver_operator(
            adata,
            source,
            context=context,
            lazy_transform=lazy_transform,
            chunk_size=backed_chunk_size,
            write_chunk_size=DEFAULT_BACKED_WRITE_CHUNK_SIZE,
            allow_compressed=allow_compressed,
            n_threads=backed_n_threads,
            resident=backed_resident,
            resident_budget_mb=backed_resident_budget_mb,
        ) as op:
            result = solve(op, algorithm_id)
    else:
        S = anndata_to_matrix(adata, layer=layer)  # cells x genes, native
        if not sp.issparse(S):
            S = np.asarray(S)
        algorithm_id = _select_svd_algorithm(source, S, algorithm_name, verbose=False)
        result = solve(S, algorithm_id)

    params: dict[str, Any] = {
        "layer": layer,
        "svd_algorithm": algorithm_id,
        "svd_algorithm_name": _SVD_ID_TO_ALGORITHM[algorithm_id],
        "svd_backend_requested": _SVD_BACKEND_CPU,
        "svd_backend_resolved": _SVD_BACKEND_CPU,
        "max_iter": int(max_iter),
        "seed": int(seed),
        "operator_mode": reads_file,
        **_svd_diagnostics(result),
    }
    params.update(_lazy_solver_params(lazy_transform))
    return result, params


def correct_batch_effect(
    adata: AnnData,
    batch_key: Optional[str] = None,
    design: Optional[np.ndarray] = None,
    reduction_key: str = "action",
    layer: Optional[str] = None,
    corrected_suffix: str = "corrected",
    inplace: bool = True,
    backed_chunk_size: int = 8192,
    lazy_transform: Optional[LazyTransform] = None,
    groups: Optional[Union[str, np.ndarray]] = None,
    strata_key: Optional[Union[str, Sequence[str]]] = None,
    depth: Optional[Union[str, np.ndarray]] = None,
    max_batch_frac: Optional[float] = 0.3,
    group_kwargs: Optional[dict] = None,
    decorrelate_from_reduction: bool = False,
    svd_algorithm: Optional[str] = "auto",
    max_iter: int = 0,
    seed: int = 0,
    allow_compressed: bool = False,
    backed_n_threads: int = 0,
    backed_resident: Union[bool, str] = "auto",
    backed_resident_budget_mb: Optional[float] = None,
) -> Optional[AnnData]:
    """Correct batch effects using orthogonalization.

    The gene-space directions spanned by ``S' D`` (``S`` the cells x genes
    matrix, ``D`` the design) are removed from the matrix the reduction
    describes, and its truncated SVD is computed again. Setting any of
    *groups*, *strata_key*, *depth* or *decorrelate_from_reduction* switches
    to within-group correction: the design is built by
    :func:`build_batch_design` from *batch_key*, so batches are only compared
    between cells of the same group (cluster x stratum).

    The cost is that of a full SVD, similar to :func:`reduce_kernel`.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix with a computed reduction.
    batch_key : str or None
        Column in ``adata.obs`` containing batch labels (categorical). Every
        cell needs a label. Mutually exclusive with *design*.
    design : ndarray or None
        Explicit design matrix ``(n_obs, n_covariates)``. Columns may be
        linearly dependent; redundant directions are dropped.
        Mutually exclusive with *batch_key*.
    reduction_key : str
        Key prefix for the existing reduction in ``adata.obsm``.
    layer : str or None
        Layer to use.  ``None`` uses ``adata.X``.  A layer of a backed object
        is used as AnnData holds it in memory; the ``backed_*`` options then
        have no effect.
    corrected_suffix : str
        Suffix appended to *reduction_key* for storing corrected results.
    inplace : bool
        If True, modifies *adata* in place and returns None.
        If False, returns a modified copy.
    backed_chunk_size : int
        Number of rows per chunk when streaming backed AnnData.
        Ignored for in-memory objects.
    lazy_transform : LazyTransform or None
        Pre-computed lazy transform for backed inputs on ``.X`` only.
        ``None`` means no transformation is applied.
    groups : str, ndarray, "auto", or None
        Cell groups for within-group correction: an ``adata.obs`` column, a
        per-cell label array, or ``"auto"`` to estimate them with
        :func:`estimate_batch_groups`. Warns when the groups follow batches.
        Requires *batch_key*.
    strata_key : str, list of str, or None
        Column(s) in ``adata.obs`` with covariates to protect (e.g. region, or
        disease status when batches are donors). Several columns are combined.
        See :func:`build_batch_design`. Requires *batch_key*.
    depth : str, ndarray, or None
        Experimental per-cell depth covariate added to the design.
        Requires *batch_key*.
    max_batch_frac : float or None
        Groups dominated by one batch beyond this fraction are merged into the
        nearest group. The threshold of a batch is never below 1.5 times its
        share of all cells (up to 0.95; see :func:`build_batch_design`). Only
        used for within-group correction.
    group_kwargs : dict or None
        Keyword arguments for :func:`estimate_batch_groups` when
        ``groups="auto"``.
    decorrelate_from_reduction : bool
        Make the design orthogonal to the reduction's cell-side centring
        terms, as in the original prototype. See :func:`build_batch_design`.
        Requires *batch_key*.
    svd_algorithm : str or None
        ``"auto"``, ``"lanczos"`` or ``"halko"``, resolved from the current
        storage as in :func:`reduce_kernel` (Lanczos for in-memory sparse data,
        Halko for dense and backed data).
    max_iter : int
        Maximum SVD iterations (0 = solver default).
    seed : int
        Random seed of the SVD.
    allow_compressed : bool
        If False (default), compressed backed storage is first decompressed to
        a temporary file, because the SVD reads the matrix many times.
    backed_n_threads : int
        Thread count for backed operator compute loops (0 = auto). Ignored for
        in-memory objects.
    backed_resident : bool or "auto"
        Whether a backed **sparse** matrix is kept in memory after the first
        pass of the correction, so that the other passes read nothing. Results
        are bitwise the same either way. ``"auto"`` (default) keeps it if it
        fits the budget: decoded, a matrix takes 12 bytes per stored value,
        and the default budget is a quarter of the memory limit of the process
        and at most half of the memory available now. ``False`` never keeps
        it; ``True`` always does. The memory is freed when the correction
        ends. Dense backed matrices and in-memory objects ignore the option.
        See :func:`actionet.run_svd`.
    backed_resident_budget_mb : float or None
        Budget in MiB for ``backed_resident="auto"``, replacing the default.

    Returns
    -------
    None or AnnData
        If ``inplace=True``, returns ``None`` and modifies *adata* in place.
        If ``inplace=False``, returns a new AnnData with corrected results.
        Within-group correction also stores the cluster labels after merging
        in ``adata.obs[f"{reduction_key}_{corrected_suffix}_groups"]``, and its
        settings as ``"grouped_design"`` in
        ``adata.uns[f"{reduction_key}_{corrected_suffix}_reduction_params"]``.
        Other corrections have no ``"grouped_design"`` and remove the labels of
        an earlier run, except from a backed file, where the column stays.

    Raises
    ------
    ValueError
        If batch, group or stratum labels are missing, or if the stored
        reduction was not computed from this matrix (for example another layer,
        or data changed since ``reduce_kernel``).

    Warns
    -----
    RuntimeWarning
        If Lanczos does not converge within ``max_iter`` iterations.
    """
    corrected_key = f"{reduction_key}_{corrected_suffix}"

    if (batch_key is None) == (design is None):
        raise ValueError("Provide exactly one of 'batch_key' or 'design'.")

    grouped = (
        groups is not None or strata_key is not None or depth is not None
        or decorrelate_from_reduction
    )
    if grouped and batch_key is None:
        raise ValueError(
            "'groups', 'strata_key', 'depth' and 'decorrelate_from_reduction' require 'batch_key'."
        )
    if group_kwargs is not None and not grouped:
        raise ValueError("'group_kwargs' only applies when groups='auto'.")
    backed_chunk_size = validate_chunk_size(backed_chunk_size, name="backed_chunk_size")
    if backed_n_threads < 0:
        raise ValueError("`backed_n_threads` must be >= 0")
    _check_backed_resident(backed_resident, backed_resident_budget_mb)
    _normalize_algorithm(svd_algorithm, context="svd_algorithm")

    require_copyable(adata, inplace, "correct_batch_effect")

    source = MatrixSource(adata, layer=layer)
    # Validate before expensive reduction-state loading, copying, or operator setup.
    _validate_lazy_transform(lazy_transform, layer=layer, source=source)

    state = _load_reduction_state(adata, reduction_key)

    # directions(S) is S' D, the gene-space directions of the design.
    design_info: Optional[dict[str, Any]] = None
    if grouped:
        within_groups, design_info = _batch_design(
            adata,
            batch_key,
            groups=groups,
            strata_key=strata_key,
            depth=depth,
            max_batch_frac=max_batch_frac,
            reduction_key=reduction_key,
            decorrelate_from_reduction=decorrelate_from_reduction,
            group_kwargs=group_kwargs,
            _persist_group_key=inplace,
        )
        directions = within_groups.gene_directions
    elif batch_key is not None:
        codes, batch_names = _obs_labels(adata, batch_key, "Batch key")
        n_batches = batch_names.shape[0]
        if n_batches < 2:
            raise ValueError("'batch_key' must have at least 2 categories for correction.")

        def directions(S) -> np.ndarray:
            return _core.design_product(S, codes[:, None], [n_batches])
    else:
        design = np.asarray(design, dtype=float)
        if design.ndim != 2:
            raise ValueError("'design' must be a 2D matrix (cells x covariates).")
        if design.shape[0] != adata.n_obs:
            raise ValueError("Design matrix does not match number of observations.")

        def directions(S) -> np.ndarray:
            return _core.design_product(S, dense=design)

    result, solver_params = _solve_correction(
        adata,
        source,
        state,
        directions,
        reduction_key=reduction_key,
        layer=layer,
        context="correct_batch_effect",
        lazy_transform=lazy_transform,
        backed_chunk_size=backed_chunk_size,
        svd_algorithm=svd_algorithm,
        max_iter=max_iter,
        seed=seed,
        allow_compressed=allow_compressed,
        backed_n_threads=backed_n_threads,
        backed_resident=backed_resident,
        backed_resident_budget_mb=backed_resident_budget_mb,
    )
    _warn_if_not_converged(solver_params, context="correct_batch_effect")

    if not inplace:
        adata = adata.copy()

    corrected_params = {
        "sigma": result["sigma"],
        "n_components_resolved": int(np.size(result["sigma"])),
        "batch_key": batch_key,
        "original_reduction": reduction_key,
        "correction_rank": int(result["A"].shape[1] - state[2].shape[1]),
        **solver_params,
    }

    obs_updates: dict[str, Any] = {}
    if design_info is not None:
        corrected_params["grouped_design"] = {
            "groups": design_info["groups_source"],
            "strata_key": design_info["strata_key"],
            "depth": depth if isinstance(depth, str) else ("array" if depth is not None else None),
            "max_batch_frac": None if max_batch_frac is None else float(max_batch_frac),
            "decorrelate_from_reduction": bool(decorrelate_from_reduction),
            "merged_groups": design_info["merged_groups"],
            "n_groups": design_info["n_groups"],
            "n_batches": design_info["n_batches"],
            "design_columns": within_groups.n_columns,
        }
        if design_info["batch_confounding"] is not None:
            corrected_params["grouped_design"]["batch_confounding"] = design_info["batch_confounding"]
        if "_deferred_group_key" in design_info:
            est_key, est_labels = design_info["_deferred_group_key"]
            obs_updates[est_key] = est_labels
        obs_updates[f"{corrected_key}_groups"] = pd.Categorical(design_info["groups"])

    persist_updates(
        adata,
        obs=obs_updates,
        obsm={
            corrected_key: result["S_r"],          # cells x k, direct
            f"{corrected_key}_B": result["B"],
        },
        varm={
            f"{corrected_key}_U": result["U"],
            f"{corrected_key}_A": result["A"],
        },
        uns={reduction_params_key(corrected_key): corrected_params},
    )
    if design_info is None and f"{corrected_key}_groups" in adata.obs:
        # Left by an earlier grouped run. On a backed file only the object in memory loses it.
        del adata.obs[f"{corrected_key}_groups"]
    if not inplace:
        return adata
    return None


def correct_basal_expression(
    adata: AnnData,
    basal_genes: Union[str, Sequence[str], np.ndarray],
    reduction_key: str = "action",
    layer: Optional[str] = None,
    corrected_key: str = "action_basal_corrected",
    inplace: bool = True,
    backed_chunk_size: int = 8192,
    lazy_transform: Optional[LazyTransform] = None,
    svd_algorithm: Optional[str] = "auto",
    max_iter: int = 0,
    seed: int = 0,
    allow_compressed: bool = False,
    backed_n_threads: int = 0,
    backed_resident: Union[bool, str] = "auto",
    backed_resident_budget_mb: Optional[float] = None,
) -> Optional[AnnData]:
    """Correct for basal expression levels by orthogonalizing their effects.

    Removes the basal gene direction from the matrix the reduction describes
    and computes its truncated SVD again, at a cost similar to
    :func:`reduce_kernel`.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix with a computed reduction.
    basal_genes : str, list or ndarray
        Name or names of the genes whose basal expression should be removed.
    reduction_key : str
        Key prefix for the existing reduction.
    layer : str or None
        Layer to use.  ``None`` uses ``adata.X``.  A layer of a backed object
        is used as AnnData holds it in memory; the ``backed_*`` options then
        have no effect.
    corrected_key : str
        Key for storing corrected results.
    inplace : bool
        If True, modifies *adata* in place and returns None.
        If False, returns a modified copy.
    backed_chunk_size : int
        Number of rows per chunk when streaming backed AnnData.
        Ignored for in-memory objects.
    lazy_transform : LazyTransform or None
        Pre-computed lazy transform for backed inputs on ``.X`` only.
        ``None`` means no transformation is applied.
    svd_algorithm : str or None
        ``"auto"``, ``"lanczos"`` or ``"halko"``, resolved from the current
        storage as in :func:`reduce_kernel` (Lanczos for in-memory sparse data,
        Halko for dense and backed data).
    max_iter : int
        Maximum SVD iterations (0 = solver default).
    seed : int
        Random seed of the SVD.
    allow_compressed : bool
        If False (default), compressed backed storage is first decompressed to
        a temporary file, because the SVD reads the matrix many times.
    backed_n_threads : int
        Thread count for backed operator compute loops (0 = auto). Ignored for
        in-memory objects.
    backed_resident : bool or "auto"
        Whether a backed **sparse** matrix is kept in memory after the first
        pass of the correction, so that the other passes read nothing. Results
        are bitwise the same either way. ``"auto"`` (default) keeps it if it
        fits the budget: decoded, a matrix takes 12 bytes per stored value,
        and the default budget is a quarter of the memory limit of the process
        and at most half of the memory available now. ``False`` never keeps
        it; ``True`` always does. The memory is freed when the correction
        ends. Dense backed matrices and in-memory objects ignore the option.
        See :func:`actionet.run_svd`.
    backed_resident_budget_mb : float or None
        Budget in MiB for ``backed_resident="auto"``, replacing the default.

    Returns
    -------
    None or AnnData
        If ``inplace=True``, returns ``None`` and modifies *adata* in place.
        If ``inplace=False``, returns a new AnnData with corrected results.
        ``adata.uns[f"{corrected_key}_reduction_params"]`` records the genes
        found (``basal_genes``) and how many were requested and matched.

    Raises
    ------
    ValueError
        If the stored reduction was not computed from this matrix (for example
        another layer, or data changed since ``reduce_kernel``).

    Warns
    -----
    RuntimeWarning
        If Lanczos does not converge within ``max_iter`` iterations.
    """
    backed_chunk_size = validate_chunk_size(backed_chunk_size, name="backed_chunk_size")
    if backed_n_threads < 0:
        raise ValueError("`backed_n_threads` must be >= 0")
    _check_backed_resident(backed_resident, backed_resident_budget_mb)
    _normalize_algorithm(svd_algorithm, context="svd_algorithm")

    require_copyable(adata, inplace, "correct_basal_expression")

    source = MatrixSource(adata, layer=layer)
    # Validate before expensive reduction-state loading, copying, or operator setup.
    _validate_lazy_transform(lazy_transform, layer=layer, source=source)

    state = _load_reduction_state(adata, reduction_key)

    from .._feature_lookup import resolve_feature_space, resolve_requested_features

    space = resolve_feature_space(adata, features_use=None, context="correct_basal_expression")
    resolved = resolve_requested_features(basal_genes, space, context="correct_basal_expression")
    if resolved.matched_indices.size == 0:
        raise ValueError("None of the specified basal genes found in adata.var_names")

    basal = np.zeros((adata.n_vars, 1), dtype=float)
    basal[resolved.matched_indices, 0] = 1.0

    result, solver_params = _solve_correction(
        adata,
        source,
        state,
        lambda S: basal,
        reduction_key=reduction_key,
        layer=layer,
        context="correct_basal_expression",
        lazy_transform=lazy_transform,
        backed_chunk_size=backed_chunk_size,
        svd_algorithm=svd_algorithm,
        max_iter=max_iter,
        seed=seed,
        allow_compressed=allow_compressed,
        backed_n_threads=backed_n_threads,
        backed_resident=backed_resident,
        backed_resident_budget_mb=backed_resident_budget_mb,
    )
    _warn_if_not_converged(solver_params, context="correct_basal_expression")

    if not inplace:
        adata = adata.copy()

    corrected_params = {
        "sigma": result["sigma"],
        "n_components_resolved": int(np.size(result["sigma"])),
        "basal_genes": resolved.matched_names,
        "n_basal_genes_requested": len(resolved.matched_names) + len(resolved.missing_names),
        "n_basal_genes_matched": len(resolved.matched_names),
        "original_reduction": reduction_key,
        "correction_rank": int(result["A"].shape[1] - state[2].shape[1]),
        **solver_params,
    }

    persist_updates(
        adata,
        obsm={
            corrected_key: result["S_r"],
            f"{corrected_key}_B": result["B"],
        },
        varm={
            f"{corrected_key}_U": result["U"],
            f"{corrected_key}_A": result["A"],
        },
        uns={reduction_params_key(corrected_key): corrected_params},
    )

    if not inplace:
        return adata
    return None


__all__ = [
    "_CONFOUNDED_CELL_FRAC",
    "_CONFOUNDED_ENTROPY_RATIO",
    "_DEFAULT_MAX_BATCH_FRAC",
    "_RANK_REL_TOL",
    "_SHARE_FACTOR",
    "_SHARE_THRESHOLD_CAP",
    "_WithinGroupDesign",
    "_batch_confounding",
    "_batch_design",
    "_coerce_depth",
    "_dominated_groups",
    "_dominance_thresholds",
    "_factorize_labels",
    "_group_means",
    "_group_sums",
    "_obs_labels",
    "_strata_codes",
    "_strata_keys",
    "build_batch_design",
    "correct_basal_expression",
    "correct_batch_effect",
    "estimate_batch_groups",
]

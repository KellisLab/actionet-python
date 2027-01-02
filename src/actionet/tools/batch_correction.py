"""Batch and basal-expression corrections of kernel reductions."""

from collections.abc import Callable, Sequence
from typing import Any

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
    _batch_confounding,
    _batch_design,
    _coerce_depth,
    _dominance_thresholds,
    _dominated_groups,
    _factorize_labels,
    _group_means,
    _group_sums,
    _obs_labels,
    _strata_codes,
    _strata_keys,
    _WithinGroupDesign,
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


def _matrix_name(layer: str | None) -> str:
    return "adata.X" if layer is None else f"adata.layers['{layer}']"


def _solve_correction(
    adata: AnnData,
    source: MatrixSource,
    state: tuple[np.ndarray, ...],
    directions: Callable[[Any], np.ndarray],
    *,
    reduction_key: str,
    layer: str | None,
    context: str,
    lazy_transform: LazyTransform | None,
    backed_chunk_size: int,
    svd_algorithm: str | None,
    max_iter: int,
    seed: int,
    allow_compressed: bool,
    backed_n_threads: int,
    backed_resident: Any = "auto",
    backed_resident_budget_mb: float | None = None,
    verbose: bool = True,
) -> tuple[dict, dict[str, Any]]:
    """Remove ``directions(S)`` (genes x q) from the reduction *state* of the matrix ``S``.

    ``S`` is the matrix itself, or its operator if it is backed. Returns the ``_core`` result
    and the solver and transform provenance for ``uns``.
    """
    algorithm_name = _normalize_algorithm(svd_algorithm, context="svd_algorithm")

    def solve(S, algorithm_id: int) -> dict:
        Z = directions(S)
        try:
            return _core.orthogonalize(S, *state, Z, algorithm_id, max_iter, seed, verbose)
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
            # The corrections take no `backed_write_chunk_size`: decompressing a compressed
            # matrix copies DEFAULT_BACKED_WRITE_CHUNK_SIZE (16384) rows at a time.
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
    batch_key: str | None = None,
    design: np.ndarray | None = None,
    reduction_key: str = "action",
    layer: str | None = None,
    corrected_suffix: str = "corrected",
    inplace: bool = True,
    backed_chunk_size: int = 8192,
    lazy_transform: LazyTransform | None = None,
    groups: str | np.ndarray | None = None,
    strata_key: str | Sequence[str] | None = None,
    depth: str | np.ndarray | None = None,
    max_batch_frac: float | None = 0.3,
    group_kwargs: dict | None = None,
    decorrelate_from_reduction: bool = False,
    svd_algorithm: str | None = "auto",
    max_iter: int = 0,
    seed: int = 0,
    allow_compressed: bool = False,
    backed_n_threads: int = 0,
    backed_resident: bool | str = "auto",
    backed_resident_budget_mb: float | None = None,
    verbose: bool = True,
) -> AnnData | None:
    """Remove batch effects from a kernel reduction.

    The gene-space directions `S' D` of a design `D` (cells x covariates) are removed from the
    matrix `S` behind the reduction, and its truncated SVD is computed again, at about the cost
    of [`reduce_kernel`][actionet.reduce_kernel]. With `batch_key` alone, `D` holds the batch of
    each cell, and each batch's mean deviation from the overall mean is removed. `groups`,
    `strata_key`, `depth` and `decorrelate_from_reduction` need `batch_key`; they compare
    batches only within groups of cells, with the design of
    [`build_batch_design`][actionet.build_batch_design]. The guide explains what each option
    keeps, and [how to choose][choosing-a-configuration].

    The correction must read the matrix the reduction was computed from: the same data,
    `layer` and `lazy_transform`. The same values stored as float32, or transformed lazily
    instead of eagerly, pass as well.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    batch_key : str or None
        Column of `adata.obs` with the batch of each cell. Every cell needs one, and there must
        be at least two batches. Give either `batch_key` or `design`.
    design : numpy.ndarray or None
        Design matrix, cells x covariates, for example from
        [`build_batch_design`][actionet.build_batch_design]. Its columns may be linearly
        dependent.
    reduction_key : str
        Key of the reduction to correct in `adata.obsm`, from
        [`reduce_kernel`][actionet.reduce_kernel] or an earlier correction.
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]).
    corrected_suffix : str
        The key of the results is `f"{reduction_key}_{corrected_suffix}"` (see Returns).
    inplace : bool
        Write the results into `adata`. If `False`, write them into a copy and return it; not
        available for a backed `adata`.
    backed_chunk_size : int
        Largest number of rows (columns of a CSC file) in a block read from a backed file.
        `8192` by default.
    lazy_transform : LazyTransform or None
        Normalization of a backed `X` as it is read, from
        [`create_lazy_transform`][actionet.create_lazy_transform]; not for layers or in-memory data.
        Pass the one the reduction was computed with.
    groups : str or array_like or None
        Groups of cells within which batches are compared: a column of `adata.obs`, one label
        per cell, or `"auto"` to estimate them with
        [`estimate_batch_groups`][actionet.estimate_batch_groups]. `None` makes all cells one
        group.
    strata_key : str or list of str or None
        Columns of `adata.obs` whose levels are kept: batches are compared only within each
        observed combination of their levels.
    depth : str or array_like or None
        Sequencing depth of each cell (a column of `adata.obs` or one value per cell), removed
        within groups as one more column of the design. Experimental.
    max_batch_frac : float or None
        Groups in which one batch has more than this fraction of the cells are merged into the
        nearest group (details in [`build_batch_design`][actionet.build_batch_design]). `None`
        merges none. Used only when batches are compared within groups.
    group_kwargs : dict or None
        Keyword arguments of [`estimate_batch_groups`][actionet.estimate_batch_groups], for
        `groups="auto"` only.
    decorrelate_from_reduction : bool
        Make the design orthogonal to the per-cell centering terms of the reduction,
        `adata.obsm[f"{reduction_key}_B"]`, which follow sequencing depth. Differences in depth
        between batches are then kept.
    svd_algorithm : str
        Solver: `"auto"`, `"lanczos"` or `"halko"`. `"auto"` uses Halko for dense data and for
        backed objects, Lanczos otherwise. Halko's weakest components can be a few percent off.
    max_iter : int
        Lanczos: the most restarts (`1000` if `0`); Halko: the power iterations (`5` if `0`).
    seed : int
        Seed of the random start of the solver.
    allow_compressed : bool
        Read a compressed backed matrix as it is. If `False`, it is first decompressed to a
        temporary file, which the many passes of a solve read faster.
    backed_n_threads : int
        Number of threads for a matrix that is read from a backed file. `0` uses all OpenMP
        threads.
    backed_resident : bool or str
        Keep a backed sparse matrix in memory between passes, which changes no result; `"auto"`
        does so within the budget ([resident mode][keeping-the-matrix-in-memory-during-a-solve]).
    backed_resident_budget_mb : float or None
        Memory budget in MiB for `backed_resident="auto"`. `None` uses the smaller of a quarter
        of the memory limit and half of the available memory.
    verbose : bool
        Print progress messages.

    Returns
    -------
    AnnData or None
        A copy with the results if `inplace=False`, otherwise `None`. With
        `key = f"{reduction_key}_{corrected_suffix}"`, results are written to:

        - `adata.obsm[key]`: the corrected cell factors, cells x components (as many as the
          reduction has).
        - `adata.varm[f"{key}_U"]`: the gene loadings, genes x components.
        - `adata.varm[f"{key}_A"]`, `adata.obsm[f"{key}_B"]`: those of the reduction with one
          column per removed direction appended; the corrected reduction is that of
          `X + B @ A.T`, and the appended columns of `A` are the removed gene-space directions.
        - `adata.uns[f"{key}_reduction_params"]`: the parameters of the run, among them `sigma`
          (the singular values), `correction_rank` (the number of directions removed) and the
          diagnostics of the solver. When batches are compared within groups, also
          `grouped_design`: the settings, `merged_groups` (each merged group and the group it
          joined) and, if `groups` gives more than one group, `batch_confounding`:
          `dominated_cell_frac` and `batch_entropy_ratio`, the values behind the warning of
          [`build_batch_design`][actionet.build_batch_design], and `effective_max_batch_frac`,
          the limit of each batch in the sorted order of their labels.
        - `adata.obs[f"{key}_groups"]`: when batches are compared within groups, the group of
          each cell after merging, without the strata (categorical). A later correction to the
          same key that does not compare batches within groups,
          [`correct_basal_expression`][actionet.correct_basal_expression] included, deletes it.
        - `adata.obs[group_kwargs["key_added"]]`: with `groups="auto"` and that key, the
          estimated groups before merging, as
          [`estimate_batch_groups`][actionet.estimate_batch_groups] returns them.

        For a backed `adata` the results are also saved to its file, unless
        [`set_auto_persist`][actionet.set_auto_persist] is off.

    Raises
    ------
    ValueError
        If `adata.obsm` has no `reduction_key`; if a column of labels is missing, a cell has no
        label or there are fewer than two batches; with `groups`, if every group is dominated by
        one batch; if the reduction was not computed from this matrix (another `layer`,
        `lazy_transform` or data); if `inplace=False` for a backed `adata`; if `adata` is a view
        of a backed object, or a backed `adata` was opened read-only; if `layer` is not in
        `adata.layers`.
    actionet.io.BackedFileLockError
        If another process holds the backed file.

    Warns
    -----
    RuntimeWarning
        If Lanczos does not converge within `max_iter` restarts.
    UserWarning
        If the groups follow the batches (see [`build_batch_design`][actionet.build_batch_design]),
        or the disk lacks space to decompress a compressed backed matrix (it is then read
        compressed).

    See Also
    --------
    - [`build_batch_design`][actionet.build_batch_design]: Build the design that compares batches
      within groups.
    - [`estimate_batch_groups`][actionet.estimate_batch_groups]: Estimate groups of cells for
      `groups="auto"`.
    - [`correct_basal_expression`][actionet.correct_basal_expression]: Remove the basal expression
      of a set of genes.

    Notes
    -----
    Corrections can be chained: pass the key of one as `reduction_key` of the next. With Lanczos,
    their order does not change the result, up to rounding.
    [`smooth_kernel`][actionet.smooth_kernel] and `impute_features(method="pca")` keep a
    correction.

    Examples
    --------
    >>> import actionet as an
    >>> an.reduce_kernel(adata, n_components=30)
    >>> an.correct_batch_effect(adata, batch_key="batch")
    >>> adata.obsm["action_corrected"].shape  # cells x 30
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
    design_info: dict[str, Any] | None = None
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
            _persist_group_key=False,  # written with the results, not if the solve fails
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
        verbose=verbose,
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
    elif f"{corrected_key}_groups" in adata.obs:  # left by an earlier grouped run
        del adata.obs[f"{corrected_key}_groups"]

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
    if not inplace:
        return adata
    return None


def correct_basal_expression(
    adata: AnnData,
    basal_genes: str | Sequence[str] | np.ndarray,
    reduction_key: str = "action",
    layer: str | None = None,
    corrected_key: str = "action_basal_corrected",
    inplace: bool = True,
    backed_chunk_size: int = 8192,
    lazy_transform: LazyTransform | None = None,
    svd_algorithm: str | None = "auto",
    max_iter: int = 0,
    seed: int = 0,
    allow_compressed: bool = False,
    backed_n_threads: int = 0,
    backed_resident: bool | str = "auto",
    backed_resident_budget_mb: float | None = None,
    verbose: bool = True,
) -> AnnData | None:
    """Remove the basal expression of a set of genes from a kernel reduction.

    One gene-space direction, that of the total expression of `basal_genes`, is removed from the
    matrix behind the reduction, and its truncated SVD is computed again, at about the cost of
    [`reduce_kernel`][actionet.reduce_kernel]. As for
    [`correct_batch_effect`][actionet.correct_batch_effect], the correction must read the matrix
    the reduction was computed from: the same data, `layer` and `lazy_transform`.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    basal_genes : str or list of str
        Name or names of the genes, in `adata.var_names`. Names not found are left out.
    reduction_key : str
        Key of the reduction to correct in `adata.obsm`, from
        [`reduce_kernel`][actionet.reduce_kernel] or an earlier correction.
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]).
    corrected_key : str
        Key of the results (see Returns).
    inplace : bool
        Write the results into `adata`. If `False`, write them into a copy and return it; not
        available for a backed `adata`.
    backed_chunk_size : int
        Largest number of rows (columns of a CSC file) in a block read from a backed file.
        `8192` by default.
    lazy_transform : LazyTransform or None
        Normalization of a backed `X` as it is read, from
        [`create_lazy_transform`][actionet.create_lazy_transform]; not for layers or in-memory data.
        Pass the one the reduction was computed with.
    svd_algorithm : str
        Solver: `"auto"`, `"lanczos"` or `"halko"`. `"auto"` uses Halko for dense data and for
        backed objects, Lanczos otherwise. Halko's weakest components can be a few percent off.
    max_iter : int
        Lanczos: the most restarts (`1000` if `0`); Halko: the power iterations (`5` if `0`).
    seed : int
        Seed of the random start of the solver.
    allow_compressed : bool
        Read a compressed backed matrix as it is. If `False`, it is first decompressed to a
        temporary file, which the many passes of a solve read faster.
    backed_n_threads : int
        Number of threads for a matrix that is read from a backed file. `0` uses all OpenMP
        threads.
    backed_resident : bool or str
        Keep a backed sparse matrix in memory between passes, which changes no result; `"auto"`
        does so within the budget ([resident mode][keeping-the-matrix-in-memory-during-a-solve]).
    backed_resident_budget_mb : float or None
        Memory budget in MiB for `backed_resident="auto"`. `None` uses the smaller of a quarter
        of the memory limit and half of the available memory.
    verbose : bool
        Print progress messages.

    Returns
    -------
    AnnData or None
        A copy with the results if `inplace=False`, otherwise `None`. Results are written to:

        - `adata.obsm[corrected_key]`: the corrected cell factors, cells x components (as many
          as the reduction has).
        - `adata.varm[f"{corrected_key}_U"]`: the gene loadings, genes x components.
        - `adata.varm[f"{corrected_key}_A"]`, `adata.obsm[f"{corrected_key}_B"]`: those of the
          reduction with the removed direction appended, as for
          [`correct_batch_effect`][actionet.correct_batch_effect].
        - `adata.uns[f"{corrected_key}_reduction_params"]`: the parameters of the run, among
          them `sigma` (the singular values), `correction_rank` (`1`, or `0` if the reduction
          already excludes the direction), `basal_genes` (the genes found),
          `n_basal_genes_requested`, `n_basal_genes_matched` and the diagnostics of the solver.

        If an earlier [`correct_batch_effect`][actionet.correct_batch_effect] wrote groups to
        `adata.obs[f"{corrected_key}_groups"]`, that column is deleted. For a backed `adata` the
        results are also saved to its file, unless
        [`set_auto_persist`][actionet.set_auto_persist] is off.

    Raises
    ------
    ValueError
        If none of `basal_genes` is in `adata.var_names`; if `adata.obsm` has no `reduction_key`; if
        the reduction was not computed from this matrix (another `layer`, `lazy_transform` or data);
        if `inplace=False` for a backed `adata`; if `adata` is a view of a backed object, or a
        backed `adata` was opened read-only; if `layer` is not in `adata.layers`.
    actionet.io.BackedFileLockError
        If another process holds the backed file.

    Warns
    -----
    RuntimeWarning
        If Lanczos does not converge within `max_iter` restarts.
    UserWarning
        If some of `basal_genes` are not in `adata.var_names`, or the disk lacks space to
        decompress a compressed backed matrix (it is then read compressed).

    See Also
    --------
    - [`correct_batch_effect`][actionet.correct_batch_effect]: Remove batch effects from a
      reduction.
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
        verbose=verbose,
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
    if f"{corrected_key}_groups" in adata.obs:  # left by a grouped correct_batch_effect
        del adata.obs[f"{corrected_key}_groups"]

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
    "_dominance_thresholds",
    "_dominated_groups",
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

"""ACTION archetypal analysis wrapper."""

from typing import Optional
import numpy as np
from anndata import AnnData

from .. import _core
from .._reduction_params import migrated_reduction_params
from ..io.persist import persist_updates
from ..tools.anndata import require_copyable
from .archetypes import _check_aa_settings, _check_k_range, _warn_if_k_max_lowered


def run_action(
    adata: AnnData,
    k_min: int = 2,
    k_max: int = 30,
    reduction_key: str = "action",
    prenormalize: bool = True,
    max_iter: int = 50,
    tolerance: float = 1e-100,
    specificity_threshold: float = -3.0,
    min_observations: int = 2,
    n_threads: int = 0,
    return_c_matrices: bool = True,
    inplace: bool = True,
    verbose: bool = True,
) -> Optional[AnnData]:
    """Find the archetypes of a kernel reduction and assign each cell to one.

    Archetypal analysis is run for every number of archetypes k from `k_min` to `k_max`. The
    archetypes of all k are pruned and stacked, and redundant ones are merged into a smaller set;
    each cell is assigned to the merged archetype with its largest weight.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    k_min : int
        Smallest number of archetypes, at least 2.
    k_max : int
        Largest number of archetypes, or `-1` for the most that the reduction supports: its
        number of components, fewer if its rank is lower. Larger values are lowered to that, with
        a warning; a reduction with more components allows more.
    reduction_key : str
        Key of the reduction in `adata.obsm`, cells x components, from
        [`reduce_kernel`][actionet.reduce_kernel] or a correction.
    prenormalize : bool
        Scale each cell of the reduction to an L1 norm of 1 first. Pass `False` only for a
        reduction whose cells are scaled already.
    max_iter : int
        Largest number of iterations of archetypal analysis for each number of archetypes.
    tolerance : float
        Archetypal analysis stops when the residual norm changes by less than this fraction of the
        norm of the reduction. Below machine epsilon (about `2.2e-16`), as by default, the result
        is that of `max_iter` iterations.
    specificity_threshold : float
        Archetypes whose specificity, a z-score across all archetypes, is below this are dropped.
        A lower value keeps more.
    min_observations : int
        Archetypes that are mixtures of fewer cells than this are dropped.
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
    return_c_matrices : bool
        Also store the `C` matrices (see Returns). If `False`, those of an earlier run are removed.
    inplace : bool
        Write the results into `adata`. If `False`, write them into a copy and return it; not
        available for a backed `adata`.
    verbose : bool
        Print progress messages.

    Returns
    -------
    AnnData or None
        A copy with the results if `inplace=False`, otherwise `None`. Results are written to:

        - `adata.obsm["H_stacked"]`: the weights of each cell on the archetypes of all k that are
          kept, cells x archetypes; each row sums to 1.
        - `adata.obsm["H_merged"]`: the same for the merged archetypes.
        - `adata.obsm["C_stacked"]`, `adata.obsm["C_merged"]`: each archetype as a mixture of
          cells, cells x archetypes; each column sums to 1. Only with `return_c_matrices=True`.
        - `adata.obs["assigned_archetype"]`: the merged archetype of each cell, 0-based.
        - `adata.uns["action_params"]`: the parameters of the run, among them `k_max_effective`
          (the `k_max` used) and the numbers of archetypes, `n_stacked` and `n_merged`.

        The keys do not depend on `reduction_key`. A reduction record that other versions, or the
        R package, left in `uns["action_params"]` is first moved to
        `uns["action_reduction_params"]`. For a backed `adata` the results are also saved to its
        file, unless [`set_auto_persist`][actionet.set_auto_persist] is off.

    Raises
    ------
    ValueError
        If `adata.obsm` has no `reduction_key`, or it has NaN or infinite values; if no number of
        archetypes from `k_min` to `k_max` can be run, or pruning drops every archetype; if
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
    - [`reduce_kernel`][actionet.reduce_kernel]: Compute the reduction.
    - [`run_actionet`][actionet.run_actionet]: Run ACTION, build the network and more in one call.
    - [`decompose_action`][actionet.decompose_action]: The first of the steps, to run them one by
      one.

    Notes
    -----
    ACTION has no random start: the same reduction gives the same results, whatever `n_threads`
    is.

    Examples
    --------
    >>> import actionet as an
    >>> an.reduce_kernel(adata, n_components=30)
    >>> an.run_action(adata, k_max=30)
    >>> adata.obs["assigned_archetype"].value_counts()
    """
    _check_k_range(k_min, k_max)
    _check_aa_settings(max_iter, tolerance)
    if min_observations < 0:
        raise ValueError(f"min_observations must be at least 0, got {min_observations}.")
    if not np.isfinite(specificity_threshold):
        raise ValueError(f"specificity_threshold must be finite, got {specificity_threshold}.")
    if reduction_key not in adata.obsm:
        raise ValueError(f"Reduction '{reduction_key}' not found. Run reduce_kernel first.")
    S_r = np.asarray(adata.obsm[reduction_key])  # cells x components
    if not np.isfinite(S_r).all():
        raise ValueError(f"Reduction '{reduction_key}' has NaN or infinite values.")

    require_copyable(adata, inplace, "run_action")
    if not inplace:
        adata = adata.copy()

    # Every argument is passed: the binding and the C++ core have other defaults (tol 1e-16 and
    # 1e-6, min_obs 3; see bindings/wp_action.cpp).
    result = _core.run_action(
        S_r, k_min, k_max, max_iter, tolerance,
        specificity_threshold, min_observations, n_threads, return_c_matrices, prenormalize, verbose
    )
    _warn_if_k_max_lowered(k_max, result["k_max"], S_r)

    params = {
        "k_min": int(k_min),
        "k_max": int(k_max),
        "k_max_effective": int(result["k_max"]),
        "max_iter": int(max_iter),
        "tolerance": float(tolerance),
        "specificity_threshold": float(specificity_threshold),
        "min_observations": int(min_observations),
        "prenormalize": bool(prenormalize),
        "reduction_key": reduction_key,
        "n_stacked": int(result["H_stacked"].shape[1]),
        "n_merged": int(result["H_merged"].shape[1]),
    }
    obsm_updates = {
        "H_stacked": result["H_stacked"],    # cells x archetypes, direct
        "H_merged": result["H_merged"],      # direct
    }
    if return_c_matrices:
        obsm_updates["C_stacked"] = result["C_stacked"]
        obsm_updates["C_merged"] = result["C_merged"]
    else:  # those of an earlier run do not belong to these results
        for key in ("C_stacked", "C_merged"):
            adata.obsm.pop(key, None)

    persist_updates(
        adata,
        obsm=obsm_updates,
        obs={"assigned_archetype": result["assigned_archetypes"]},
        # An old file can have the reduction's sigma in the slot written here.
        uns={**migrated_reduction_params(adata, "action"), "action_params": params},
    )
    if not inplace:
        return adata
    return None

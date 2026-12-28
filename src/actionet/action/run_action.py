"""ACTION archetypal analysis wrapper."""

from typing import Optional
import numpy as np
from anndata import AnnData

from .. import _core
from .._reduction_params import migrated_reduction_params
from ..io.persist import is_backed_adata, persist_updates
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
    """
    Run ACTION archetypal analysis decomposition.

    Parameters
    ----------
    adata
        Annotated data matrix with reduced representation.
    k_min
        Minimum number of archetypes.
    k_max
        Maximum number of archetypes, or ``-1`` for the largest possible value:
        the number of components of the reduction, or of cells if there are
        fewer. Larger values are lowered to it, with a warning.
    reduction_key
        Key in adata.obsm containing reduced representation.
    prenormalize
        If True (default), scale the rows (cells) of ``adata.obsm[reduction_key]``
        to an L1 norm of 1 before decomposition. Disable only if the caller has
        already pre-scaled the reduction.
    max_iter
        Maximum iterations of archetypal analysis for each number of archetypes
        (at least 1).
    tolerance
        Archetypal analysis stops when the residual norm changes by less than this
        fraction of the norm of the reduction. Values below machine epsilon (about
        2.2e-16), like the default, turn early stopping off: the result is that of
        ``max_iter`` iterations.
    specificity_threshold
        Archetypes whose specificity z-score is below this are dropped. A more
        negative value keeps more archetypes.
    min_observations
        Minimum observations per archetype.
    n_threads
        Number of threads (0=auto).
    return_c_matrices
        If True, store ``C_stacked`` and ``C_merged`` in ``adata.obsm``.
        If False, store only the ``H`` matrices and assignments, and remove the
        ``C`` matrices of an earlier run (see Notes for backed objects).
    inplace
        If True, modifies the AnnData object in place. If False, returns a new
        AnnData object with the results. ``False`` is not supported for backed
        AnnData; use ``inplace=True`` or ``adata.to_memory()`` first.
    verbose
        Print progress messages.

    Returns
    -------
    None or AnnData
        If inplace=True, returns None and modifies adata in place. If inplace=False, returns a new AnnData object with the results.

    Updates AnnData
    --------------
    adata.obsm["H_stacked"] : np.ndarray
        Stacked archetype matrix (cells × archetypes).
    adata.obsm["H_merged"] : np.ndarray
        Merged archetype matrix (cells × archetypes, after merging similar archetypes).
    adata.obsm["C_stacked"] : np.ndarray, optional
        Stacked cell-archetype coefficient matrix (cells × archetypes).
        Written only when ``return_c_matrices=True``.
    adata.obsm["C_merged"] : np.ndarray, optional
        Merged cell-archetype coefficient matrix (cells × archetypes).
        Written only when ``return_c_matrices=True``.
    adata.obs["assigned_archetype"] : pd.Series
        Column of ``H_merged`` with the largest value for each cell (0-based).
    adata.uns["action_params"] : dict
        ``k_min``, ``k_max`` and ``k_max_effective`` (the value used after
        lowering ``k_max``), ``max_iter``, ``tolerance``,
        ``specificity_threshold``, ``min_observations``, ``prenormalize``,
        ``reduction_key``, and the number of stacked and merged archetypes,
        ``n_stacked`` and ``n_merged``. The slot has this name for every
        ``reduction_key``. The parameters of a reduction, which earlier versions
        kept here, are in ``uns[f"{key}_reduction_params"]``; an old record is
        moved there.

    Notes
    -----
    The defaults differ from those of the lower-level functions:

    ==================== ============== ==================== ========
    Parameter            ``run_action`` ``decompose_action`` C++ core
    ==================== ============== ==================== ========
    ``max_iter``         50             100                  100
    ``tolerance``        1e-100         1e-16                1e-6
    ``min_observations`` 2              --                   3
    ==================== ============== ==================== ========

    ``collect_archetypes`` also defaults to ``min_observations=3``.

    For backed objects, ``return_c_matrices=False`` does not remove the ``C``
    matrices of an earlier run, because the backed writer cannot delete keys yet.
    They then no longer match ``H_stacked`` and ``H_merged``.

    Raises
    ------
    ValueError
        If the reduction is missing or has NaN or infinite values, if a
        parameter is out of range, or if pruning removes every archetype.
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
    elif not is_backed_adata(adata):
        # On backed objects the file keeps the keys, and the next refresh would
        # load them back.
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

"""Within-group batch design construction, label encoding, and confounding checks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
import scipy.linalg
from anndata import AnnData

from .. import _core
from .._warnings import warn
from ..io.persist import persist_updates
from .anndata import require_copyable

# Matches kRankRelTol in libactionet utils_decomp.hpp.
_RANK_REL_TOL = 1e-10

# Groups beyond either limit mostly separate batches instead of cutting across
# them, and within-group correction then removes little of the batch effect.
_CONFOUNDED_CELL_FRAC = 0.2
_CONFOUNDED_ENTROPY_RATIO = 0.7

# A batch dominates a group when its fraction there exceeds max_batch_frac and 1.5 times its share
# of all cells, capped so that a batch with most of the cells can still dominate.
_DEFAULT_MAX_BATCH_FRAC = 0.3
_SHARE_FACTOR = 1.5
_SHARE_THRESHOLD_CAP = 0.95


def _factorize_labels(values, name: str, n_obs: int) -> tuple[np.ndarray, np.ndarray]:
    """Encode labels as dense int64 codes over the categories actually present, in sorted order."""
    categorical = isinstance(getattr(values, "dtype", None), pd.CategoricalDtype)
    if categorical:
        values = pd.Categorical(values)
        if len(values) != n_obs:
            raise ValueError(f"{name} has length {len(values)}; expected {n_obs} (adata.n_obs).")
        # Keep the codes, but not the order of the categories, which can be any.
        present = values.remove_unused_categories()
        cat = pd.Categorical(np.asarray(present.categories))
        codes = np.append(cat.codes.astype(np.int64), -1)[present.codes]
    else:
        arr = np.asarray(values)
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr[:, 0]
        elif arr.ndim != 1:
            raise ValueError(f"{name} must be a 1D array of length {n_obs}, got shape {arr.shape}.")
        if arr.shape[0] != n_obs:
            raise ValueError(f"{name} has length {arr.shape[0]}; expected {n_obs} (adata.n_obs).")
        cat = pd.Categorical(arr)
        codes = np.asarray(cat.codes, dtype=np.int64)
    n_missing = int(np.count_nonzero(codes < 0))
    if n_missing:
        raise ValueError(
            f"{name} contains missing values ({n_missing} of {n_obs} cells). Label or remove these cells."
        )
    return codes, np.asarray(cat.categories)


def _obs_labels(adata: AnnData, key: str, param: str) -> tuple[np.ndarray, np.ndarray]:
    if key not in adata.obs:
        raise ValueError(f"{param} '{key}' not found in adata.obs")
    return _factorize_labels(adata.obs[key], f"adata.obs['{key}']", adata.n_obs)


def _strata_keys(strata_key: str | Sequence[str] | None) -> list[str] | None:
    if strata_key is None:
        return None
    keys = [strata_key] if isinstance(strata_key, str) else list(strata_key)
    if not keys or not all(isinstance(k, str) for k in keys):
        raise ValueError("'strata_key' must be an adata.obs column name or a non-empty list of them.")
    return keys


def _strata_codes(adata: AnnData, keys: list[str]) -> tuple[np.ndarray, int]:
    """One stratum per observed combination of levels across ``keys``."""
    codes = np.zeros(adata.n_obs, dtype=np.int64)
    for key in keys:
        k_codes, k_names = _obs_labels(adata, key, "Strata key")
        _, codes = np.unique(codes * k_names.shape[0] + k_codes, return_inverse=True)
        codes = codes.reshape(-1)
    return codes, int(codes.max()) + 1


def _coerce_depth(depth: str | np.ndarray | pd.Series, adata: AnnData) -> np.ndarray:
    """Validate and convert *depth* (obs column name or 1D/(n, 1) array-like) to finite float64."""
    n = adata.n_obs
    if isinstance(depth, str):
        if depth not in adata.obs:
            raise ValueError(f"Depth key '{depth}' not found in adata.obs")
        series = adata.obs[depth]
    elif isinstance(depth, pd.Series):
        series = depth
    elif isinstance(depth, (pd.Index, pd.api.extensions.ExtensionArray)):
        series = pd.Series(depth)
    else:
        arr = np.asarray(depth)
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr[:, 0]
        elif arr.ndim != 1:
            raise ValueError(f"'depth' must be a 1D array of length {n}, got shape {arr.shape}.")
        series = pd.Series(arr)

    if len(series) != n:
        raise ValueError(f"'depth' has length {len(series)}; expected {n} (adata.n_obs).")
    try:
        depth_values = series.to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'depth' must contain numeric values: {exc}") from exc
    if not np.isfinite(depth_values).all():
        raise ValueError("'depth' contains NaN or Inf values.")
    return depth_values


def _dominance_thresholds(max_batch_frac: float | None, batch_sizes: np.ndarray) -> np.ndarray:
    """Fraction of a group above which each batch dominates it.

    ``max_batch_frac`` (0.3 if None), but at least 1.5 times the share of the batch in all cells
    (up to 0.95), so that groups mixing the batches in proportion to their sizes are not dominated.
    """
    requested = _DEFAULT_MAX_BATCH_FRAC if max_batch_frac is None else max_batch_frac
    share = batch_sizes / batch_sizes.sum()
    return np.maximum(requested, np.minimum(_SHARE_THRESHOLD_CAP, _SHARE_FACTOR * share))


def _dominated_groups(counts: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Rows of a (groups x batches) cell-count table where a batch exceeds its threshold."""
    return (counts / counts.sum(axis=1, keepdims=True) > thresholds).any(axis=1)


def _batch_confounding(counts: np.ndarray, thresholds: np.ndarray) -> dict[str, float]:
    """Summarize a (groups x batches) cell-count table.

    ``dominated_cell_frac`` is the share of cells in groups where a batch
    exceeds its entry of ``thresholds``. ``batch_entropy_ratio`` is the size-weighted
    mean batch entropy within groups over the batch entropy of all cells: 1
    when every group mixes batches like the whole dataset, 0 when each group
    holds a single batch.
    """
    counts = counts.astype(float)
    sizes = counts.sum(axis=1)
    n = sizes.sum()

    def entropy(p: np.ndarray) -> np.ndarray:
        return -(p * np.log(np.where(p > 0, p, 1.0))).sum(axis=-1)

    within = entropy(counts / sizes[:, None])
    dominated = sizes[_dominated_groups(counts, thresholds)].sum()
    return {
        "dominated_cell_frac": float(dominated / n),
        "batch_entropy_ratio": float((within * sizes).sum() / n / entropy(counts.sum(axis=0) / n)),
    }


def _group_sums(codes: np.ndarray, n_groups: int, X: np.ndarray) -> np.ndarray:
    """Row sums of ``X`` (n x p) within each group code; returns (n_groups x p)."""
    return np.column_stack(
        [np.bincount(codes, weights=X[:, j], minlength=n_groups) for j in range(X.shape[1])]
    )


def _group_means(codes: np.ndarray, n_groups: int, X: np.ndarray) -> np.ndarray:
    """Row means of ``X`` (n x p) within each group code; returns (n_groups x p)."""
    sizes = np.bincount(codes, minlength=n_groups).astype(float)
    return _group_sums(codes, n_groups, X) / sizes[:, None]


@dataclass(frozen=True)
class _WithinGroupDesign:
    """Batch one-hots centred within groups, kept as labels.

    With one-hot matrices ``E`` of the batches and the groups, the design is
    ``D = E_batch - E_group @ batch_frac``, followed by the depth column. If ``basis`` is given,
    ``D`` is made orthogonal to it. Only :meth:`dense` forms the cells x batches matrix.
    """

    batch: np.ndarray  # batch code per cell
    group: np.ndarray  # group code per cell
    batch_frac: np.ndarray  # share of each batch in each group (groups x batches)
    depth: np.ndarray | None = None  # per cell, centred within groups
    basis: np.ndarray | None = None  # orthonormal columns (cells x r)

    @property
    def n_columns(self) -> int:
        return self.batch_frac.shape[1] + (self.depth is not None)

    def dense(self) -> np.ndarray:
        """``D`` (cells x columns)."""
        n, n_batches = self.batch.shape[0], self.batch_frac.shape[1]
        D = np.empty((n, self.n_columns), dtype=float)
        np.negative(self.batch_frac[self.group], out=D[:, :n_batches])
        D[np.arange(n), self.batch] += 1.0
        if self.depth is not None:
            D[:, n_batches] = self.depth
        if self.basis is not None:
            D -= self.basis @ (self.basis.T @ D)
        return D

    def gene_directions(self, S) -> np.ndarray:
        """``S' D`` (genes x columns) for a matrix or backed operator ``S``."""
        n_groups, n_batches = self.batch_frac.shape
        n_labels = n_batches + n_groups
        dense = [x for x in (self.depth, self.basis) if x is not None]
        product = _core.design_product(
            S, np.column_stack([self.batch, self.group]), [n_batches, n_groups],
            np.column_stack(dense) if dense else None,
        )
        Z = np.empty((product.shape[0], self.n_columns), order="F")
        Z[:, :n_batches] = product[:, :n_batches] - product[:, n_batches:n_labels] @ self.batch_frac
        if self.depth is not None:
            Z[:, n_batches] = product[:, n_labels]
        if self.basis is not None:
            coef = np.empty((self.basis.shape[1], self.n_columns))  # basis' D before the projection
            coef[:, :n_batches] = (
                _group_sums(self.batch, n_batches, self.basis).T
                - _group_sums(self.group, n_groups, self.basis).T @ self.batch_frac
            )
            if self.depth is not None:
                coef[:, n_batches] = self.basis.T @ self.depth
            Z -= product[:, -self.basis.shape[1]:] @ coef
        return Z


def estimate_batch_groups(
    adata: AnnData,
    reduction_key: str = "action",
    k: int = 30,
    resolution: float = 0.05,
    distance_metric: Literal["l2", "ip", "jsd"] = "l2",
    n_threads: int = 0,
    random_state: int | None = 0,
    key_added: str | None = None,
    verbose: bool = False,
) -> np.ndarray:
    """Estimate coarse groups of cells for a batch correction within groups.

    The kNN graph of `adata.obsm[reduction_key]` is clustered with Leiden at low resolution; the
    graph is not stored. [`correct_batch_effect`][actionet.correct_batch_effect] calls this
    function for `groups="auto"`. Clusters of an uncorrected reduction follow the batches when
    batch effects are strong ([choosing a configuration][choosing-a-configuration]).

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    reduction_key : str
        Key of the reduction in `adata.obsm`, usually the uncorrected one of
        [`reduce_kernel`][actionet.reduce_kernel].
    k : int
        Number of nearest neighbors of each cell.
    resolution : float
        Leiden resolution. Low values give a few broad groups, as intended: groups should
        separate cell classes, not batches.
    distance_metric : str
        Distance of the kNN search: `"l2"`, `"ip"` or `"jsd"`. `"jsd"` needs nonnegative values,
        which a reduction does not have.
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
    random_state : int or None
        Seed of Leiden. `None` does not seed it.
    key_added : str or None
        Column of `adata.obs` for the groups, if given.
    verbose : bool
        Print progress messages.

    Returns
    -------
    numpy.ndarray
        The group of each cell (int32). Groups are numbered from 1 by decreasing size; groups of
        fewer than 3 cells share the label `0`. With `key_added`, they are also written to
        `adata.obs[key_added]`; for a backed `adata` they are also saved to its file, unless
        [`set_auto_persist`][actionet.set_auto_persist] is off.

    Raises
    ------
    ValueError
        If `adata.obsm` has no `reduction_key`, or `distance_metric="jsd"` and the reduction has
        negative values; if `key_added` is given and `adata` is a view of a backed object, or a
        backed `adata` was opened read-only.

    See Also
    --------
    - [`correct_batch_effect`][actionet.correct_batch_effect]: Remove batch effects, within these
      groups with `groups="auto"`.

    Notes
    -----
    With several threads, a few edges of the kNN graph, and so the groups, can differ between
    runs; `n_threads=1` avoids that (see [`build_network`][actionet.build_network]).
    """
    from ..network.build import _build_network_matrix
    from ..network.cluster import _leiden_membership

    if key_added is not None:
        require_copyable(adata, True, "estimate_batch_groups")
    if reduction_key not in adata.obsm:
        raise ValueError(f"Reduction '{reduction_key}' not found. Run reduce_kernel first.")
    embedding = np.asarray(adata.obsm[reduction_key])
    if distance_metric == "jsd" and (embedding < 0).any():
        raise ValueError(
            f"distance_metric='jsd' compares distributions, but obsm['{reduction_key}'] has negative "
            "values. Use 'l2' or 'ip'."
        )

    graph = _build_network_matrix(
        embedding,
        algorithm="knn",
        distance_metric=distance_metric,
        n_threads=n_threads,
        mutual_edges_only=False,
        k=k,
        verbose=verbose,
        label=f"obsm['{reduction_key}']",
    )
    labels, _ = _leiden_membership(
        graph,
        resolution_parameter=resolution,
        random_state=random_state,
        label=f"kNN graph of obsm['{reduction_key}']",
    )
    del graph

    if key_added is not None:
        persist_updates(adata, obs={key_added: labels})
    return labels


def _batch_design(
    adata: AnnData,
    batch_key: str,
    groups: str | np.ndarray | None = None,
    strata_key: str | Sequence[str] | None = None,
    depth: str | np.ndarray | None = None,
    max_batch_frac: float | None = 0.3,
    reduction_key: str = "action",
    decorrelate_from_reduction: bool = False,
    group_kwargs: dict | None = None,
    *,
    _persist_group_key: bool = True,
) -> tuple[_WithinGroupDesign, dict[str, Any]]:
    """Build the within-group batch design and return it with its provenance."""
    n = adata.n_obs
    if reduction_key not in adata.obsm:
        raise ValueError(f"Reduction '{reduction_key}' not found. Run reduce_kernel first.")
    if group_kwargs is not None and not (isinstance(groups, str) and groups == "auto"):
        raise ValueError("'group_kwargs' only applies when groups='auto'.")
    strata_keys = _strata_keys(strata_key)

    b_codes, b_names = _obs_labels(adata, batch_key, "Batch key")
    n_batches = b_names.shape[0]
    if n_batches < 2:
        raise ValueError("'batch_key' must have at least 2 categories for correction.")

    if max_batch_frac is not None:
        max_batch_frac = float(max_batch_frac)
        if not 0.0 < max_batch_frac <= 1.0:
            raise ValueError("'max_batch_frac' must be in (0, 1], or None to disable merging.")
    thresholds = _dominance_thresholds(max_batch_frac, np.bincount(b_codes, minlength=n_batches))

    # --- Resolve cluster labels ---
    deferred_group_key: tuple[str, np.ndarray] | None = None
    if groups is None:
        groups_source = "none"
        c_codes = np.zeros(n, dtype=np.int64)
        c_names = np.asarray(["all"], dtype=object)
    elif isinstance(groups, str) and groups == "auto":
        groups_source = "auto"
        kwargs = {"reduction_key": reduction_key, **(group_kwargs or {})}
        est_key = kwargs.get("key_added")
        if not _persist_group_key and est_key is not None:
            kwargs["key_added"] = None
        estimated = estimate_batch_groups(adata, **kwargs)
        if not _persist_group_key and est_key is not None:
            deferred_group_key = (est_key, estimated)
        c_codes, c_names = _factorize_labels(estimated, "Estimated groups", n)
    elif isinstance(groups, str):
        groups_source = groups
        c_codes, c_names = _obs_labels(adata, groups, "Group key")
    else:
        groups_source = "array"
        c_codes, c_names = _factorize_labels(groups, "'groups'", n)
    c_names = c_names.astype(str).astype(object)
    n_clusters = c_names.shape[0]

    # --- Check that clusters cut across batches (before strata, which batches may nest in) ---
    confounding: dict[str, Any] | None = None
    if n_clusters > 1:
        counts = np.bincount(c_codes * n_batches + b_codes, minlength=n_clusters * n_batches)
        counts = counts.reshape(n_clusters, n_batches)
        confounding = _batch_confounding(counts, thresholds)
        confounding["effective_max_batch_frac"] = thresholds
        if (
            confounding["dominated_cell_frac"] > _CONFOUNDED_CELL_FRAC
            or confounding["batch_entropy_ratio"] < _CONFOUNDED_ENTROPY_RATIO
        ):
            auto = groups_source == "auto"
            message = (
                f"The cell groups{' estimated by groups=auto' if auto else ''} follow batches: "
                f"{confounding['dominated_cell_frac']:.0%} of cells are in groups dominated by one "
                "batch, and the within-group batch entropy is "
                f"{confounding['batch_entropy_ratio']:.2f} of the overall batch entropy. "
                "Within-group correction then removes little of the batch effect. "
            )
            if auto:
                message += (
                    "Clusters of an uncorrected reduction follow batches when batch effects "
                    "are strong. "
                )
            message += "Pass coarse cell-class labels as 'groups', or correct with 'batch_key' alone."
            warn(message, UserWarning)

    # --- Merge batch-dominated clusters into the nearest remaining centroid ---
    merged: dict[str, str] = {}
    if max_batch_frac is not None and n_clusters > 1:
        is_dominated = _dominated_groups(counts, thresholds)
        kept, dominated = np.flatnonzero(~is_dominated), np.flatnonzero(is_dominated)
        if kept.size == 0:
            raise ValueError(
                "Every group is dominated by one batch: in each group, a batch has more than "
                f"max_batch_frac={max_batch_frac:g} of the cells and more than {_SHARE_FACTOR:g} times "
                "its share of all cells. Lower the clustering resolution or raise 'max_batch_frac'."
            )
        if dominated.size > 0:
            X = np.asarray(adata.obsm[reduction_key], dtype=float)
            centroids = _group_means(c_codes, n_clusters, X)
            remap = np.arange(n_clusters)
            for c in dominated:
                dist = ((centroids[kept] - centroids[c]) ** 2).sum(axis=1)
                remap[c] = kept[np.argmin(dist)]
                merged[str(c_names[c])] = str(c_names[remap[c]])
            c_codes = remap[c_codes]

    # --- Groups = cluster x stratum ---
    if strata_keys is not None:
        s_codes, n_strata = _strata_codes(adata, strata_keys)
        g_codes = c_codes * n_strata + s_codes
    else:
        g_codes = c_codes
    _, g_codes = np.unique(g_codes, return_inverse=True)
    g_codes = g_codes.reshape(-1)
    n_groups = int(g_codes.max()) + 1
    g_sizes = np.bincount(g_codes, minlength=n_groups).astype(float)

    # --- Batch one-hots (and optional depth) centred within groups ---
    depth_values: np.ndarray | None = None
    if depth is not None:
        depth_values = _coerce_depth(depth, adata)

    gb_counts = np.bincount(g_codes * n_batches + b_codes, minlength=n_groups * n_batches)
    batch_frac = gb_counts.reshape(n_groups, n_batches) / g_sizes[:, None]
    if depth_values is not None:
        depth_mean = np.bincount(g_codes, weights=depth_values, minlength=n_groups) / g_sizes
        depth_values = depth_values - depth_mean[g_codes]

    # --- Keep the design orthogonal to the reduction's cell-side centring terms ---
    # For a fresh reduce_kernel reduction, B holds the per-cell projection on the gene-mean
    # direction and the mean expression, which both track depth. This is the constraint of the
    # original prototype design (context/DECISIONS.md, "Orthogonalization basis and within-group
    # designs").
    basis: np.ndarray | None = None
    if decorrelate_from_reduction:
        b_key = f"{reduction_key}_B"
        if b_key not in adata.obsm:
            raise ValueError(f"'{b_key}' not found. Run reduce_kernel first.")
        C = np.column_stack([np.ones(n), np.asarray(adata.obsm[b_key], dtype=float)])
        Q, R, _ = scipy.linalg.qr(C, mode="economic", pivoting=True)
        r_diag = np.abs(np.diag(R))
        rank = int(np.count_nonzero(r_diag > _RANK_REL_TOL * r_diag[0]))
        basis = Q[:, :rank]

    info: dict[str, Any] = {
        "groups": c_names[c_codes],
        "groups_source": groups_source,
        "strata_key": strata_keys if strata_keys is None or len(strata_keys) > 1 else strata_keys[0],
        "merged_groups": merged,
        "n_groups": n_groups,
        "n_batches": int(n_batches),
        "batch_confounding": confounding,
    }
    if deferred_group_key is not None:
        info["_deferred_group_key"] = deferred_group_key
    return _WithinGroupDesign(b_codes, g_codes, batch_frac, depth_values, basis), info


def build_batch_design(
    adata: AnnData,
    batch_key: str,
    groups: str | np.ndarray | None = None,
    strata_key: str | Sequence[str] | None = None,
    depth: str | np.ndarray | None = None,
    max_batch_frac: float | None = 0.3,
    reduction_key: str = "action",
    decorrelate_from_reduction: bool = False,
    group_kwargs: dict | None = None,
    key_added: str | None = None,
) -> np.ndarray:
    """Build a design matrix that compares batches only within groups of cells.

    Its columns are the batch indicators of the cells, centered within each group (cluster x
    stratum), so that differences in the composition of batches are not removed as batch
    effects; with `depth`, one more column holds the depth, centered the same way. Groups in
    which one batch dominates are first merged into the nearest group.
    [`correct_batch_effect`][actionet.correct_batch_effect] builds this design itself when given
    `groups`, `strata_key`, `depth` or `decorrelate_from_reduction`; build it here to inspect
    it or to pass it as `design`.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    batch_key : str
        Column of `adata.obs` with the batch of each cell. Every cell needs one, and there must
        be at least two batches.
    groups : str or array_like or None
        Groups of cells within which batches are compared: a column of `adata.obs`, one label
        per cell, or `"auto"` to estimate them with
        [`estimate_batch_groups`][actionet.estimate_batch_groups]. `None` makes all cells one
        group. Groups should separate cell classes and cut across the batches (see Warns).
    strata_key : str or list of str or None
        Columns of `adata.obs` whose levels are kept, for example region, or disease status when
        batches are donors. Each observed combination of their levels is a stratum, and batches
        are compared only within a stratum. Strata alone (`groups=None`) never merge groups or
        warn.
    depth : str or array_like or None
        Sequencing depth of each cell, for example log total counts: a column of `adata.obs` or
        one finite value per cell. Experimental.
    max_batch_frac : float or None
        Merge each group in which a batch has more than this fraction of the cells into the
        group with the nearest centroid in `adata.obsm[reduction_key]`, so that a cluster of one
        batch is not kept as biology. The limit of each batch is the larger of `max_batch_frac`
        and 1.5 times its share of all cells (at most `0.95`). In `(0, 1]`; `None` merges no
        group, and the warning then uses `0.3`.
    reduction_key : str
        Key of the reduction in `adata.obsm` that will be corrected, from
        [`reduce_kernel`][actionet.reduce_kernel].
    decorrelate_from_reduction : bool
        Make the design orthogonal to the per-cell centering terms of the reduction,
        `adata.obsm[f"{reduction_key}_B"]`, which follow sequencing depth. Differences in depth
        between batches are then kept, and a `depth` column has little effect.
    group_kwargs : dict or None
        Keyword arguments of [`estimate_batch_groups`][actionet.estimate_batch_groups], for
        `groups="auto"` only.
    key_added : str or None
        Column of `adata.obs` for the group of each cell after merging, without the strata
        (categorical), if given. For a backed `adata` it is also saved to its file, unless
        [`set_auto_persist`][actionet.set_auto_persist] is off.

    Returns
    -------
    numpy.ndarray
        The design, cells x batches, with one more column for `depth`. It is rank deficient by
        construction; [`correct_batch_effect`][actionet.correct_batch_effect] removes only its
        independent directions.

    Raises
    ------
    ValueError
        If `adata.obsm` has no `reduction_key`; if a column of labels is missing, a cell has no
        label or there are fewer than two batches; if every group is dominated by one batch; if
        `key_added` is given and `adata` is a view of a backed object, or a backed `adata` was
        opened read-only.

    Warns
    -----
    UserWarning
        If the groups follow the batches: more than 20% of the cells are in groups that one
        batch dominates (`dominated_cell_frac`), or the batch entropy within groups is below 0.7
        of that of all cells (`batch_entropy_ratio`). A correction within such groups removes
        little of the batch effect. The groups are checked before merging and without strata.

    See Also
    --------
    - [`correct_batch_effect`][actionet.correct_batch_effect]: Remove batch effects with this
      design.
    - [`estimate_batch_groups`][actionet.estimate_batch_groups]: Estimate groups of cells for
      `groups="auto"`.
    """
    if key_added is not None:
        require_copyable(adata, True, "build_batch_design")
    design, info = _batch_design(
        adata,
        batch_key,
        groups=groups,
        strata_key=strata_key,
        depth=depth,
        max_batch_frac=max_batch_frac,
        reduction_key=reduction_key,
        decorrelate_from_reduction=decorrelate_from_reduction,
        group_kwargs=group_kwargs,
    )
    if key_added is not None:
        persist_updates(adata, obs={key_added: pd.Categorical(info["groups"])})
    return design.dense()

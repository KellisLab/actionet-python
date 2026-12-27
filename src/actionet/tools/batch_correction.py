"""Batch correction and normalization utilities."""

import warnings
from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional, Sequence, Union
import numpy as np
import scipy.linalg
import scipy.sparse as sp
from anndata import AnnData
import pandas as pd

from .. import _core
from .._reduction_params import load_reduction_params, reduction_params_key
from .anndata import anndata_to_matrix, require_copyable
from ..decomposition.svd import (
    _SVD_BACKEND_CPU,
    _SVD_ID_TO_ALGORITHM,
    _lazy_solver_params,
    _normalize_algorithm,
    _open_solver_operator,
    _select_svd_algorithm_backed,
    _select_svd_algorithm_inmemory,
    _svd_diagnostics,
    _warn_if_not_converged,
)
from ..io.chunking import DEFAULT_BACKED_WRITE_CHUNK_SIZE
from ..io.persist import persist_updates
from ..io.matrix_source import MatrixSource
from ..io.lazy_transform import (
    LazyTransform,
    _validate_lazy_transform,
)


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
) -> tuple[dict, dict[str, Any]]:
    """Remove ``directions(S)`` (genes x q) from the reduction *state* of the matrix ``S``.

    ``S`` is the matrix itself, or its operator if it is backed. Returns the ``_core`` result
    and the solver and transform provenance for ``uns``.
    """
    if backed_n_threads < 0:
        raise ValueError("`backed_n_threads` must be >= 0")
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

    if source.is_backed:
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
        ) as op:
            result = solve(op, algorithm_id)
    else:
        S = anndata_to_matrix(adata, layer=layer)  # cells x genes, native
        if not sp.issparse(S):
            S = np.asarray(S)
        algorithm_id = _select_svd_algorithm_inmemory(S, algorithm_name, verbose=False)
        result = solve(S, algorithm_id)

    params: dict[str, Any] = {
        "layer": layer,
        "svd_algorithm": algorithm_id,
        "svd_algorithm_name": _SVD_ID_TO_ALGORITHM[algorithm_id],
        "svd_backend_requested": _SVD_BACKEND_CPU,
        "svd_backend_resolved": _SVD_BACKEND_CPU,
        "max_iter": int(max_iter),
        "seed": int(seed),
        "operator_mode": source.is_backed,
        **_svd_diagnostics(result),
    }
    params.update(_lazy_solver_params(lazy_transform))
    return result, params


# Matches kRankRelTol in libactionet utils_decomp.hpp.
_RANK_REL_TOL = 1e-10


def _factorize_labels(values, name: str, n_obs: int) -> tuple[np.ndarray, np.ndarray]:
    """Encode labels as dense int64 codes over the categories actually present, in sorted order."""
    categorical = isinstance(getattr(values, "dtype", None), pd.CategoricalDtype)
    values = pd.Categorical(values) if categorical else np.asarray(values).reshape(-1)
    if len(values) != n_obs:
        raise ValueError(f"{name} has length {len(values)}; expected {n_obs} (adata.n_obs).")
    if categorical:
        # Keep the codes, but not the order of the categories, which can be any.
        present = values.remove_unused_categories()
        cat = pd.Categorical(np.asarray(present.categories))
        codes = np.append(cat.codes.astype(np.int64), -1)[present.codes]
    else:
        cat = pd.Categorical(values)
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


def _strata_keys(strata_key: Optional[Union[str, Sequence[str]]]) -> Optional[list[str]]:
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


# Groups beyond either limit mostly separate batches instead of cutting across
# them, and within-group correction then removes little of the batch effect.
_CONFOUNDED_CELL_FRAC = 0.2
_CONFOUNDED_ENTROPY_RATIO = 0.7

# A batch dominates a group when its fraction there exceeds max_batch_frac and 1.5 times its share
# of all cells, capped so that a batch with most of the cells can still dominate.
_DEFAULT_MAX_BATCH_FRAC = 0.3
_SHARE_FACTOR = 1.5
_SHARE_THRESHOLD_CAP = 0.95


def _dominance_thresholds(max_batch_frac: Optional[float], batch_sizes: np.ndarray) -> np.ndarray:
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
    depth: Optional[np.ndarray] = None  # per cell, centred within groups
    basis: Optional[np.ndarray] = None  # orthonormal columns (cells x r)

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
    random_state: Optional[int] = 0,
    key_added: Optional[str] = None,
) -> np.ndarray:
    """Estimate coarse cell groups for within-group batch correction.

    Builds an unconstrained kNN graph on ``adata.obsm[reduction_key]`` and
    clusters it with Leiden at low resolution. The graph is discarded; nothing
    is written to ``adata.obsp``.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix with a computed reduction (in-memory or backed).
    reduction_key : str
        Key in ``adata.obsm`` with the cell embedding, usually the uncorrected
        ``reduce_kernel`` output.
    k : int
        Number of nearest neighbours per cell.
    resolution : float
        Leiden resolution. Low values give a few broad groups, which is the
        intended granularity: groups should separate cell classes, not batches.
    distance_metric : {"l2", "ip", "jsd"}
        Distance used for the kNN search. ``"jsd"`` needs nonnegative values, which reductions
        do not have.
    n_threads : int
        Number of threads for the kNN search (0 = auto).
    random_state : int or None
        Seed for Leiden.
    key_added : str or None
        If given, store the labels in ``adata.obs[key_added]``.

    Returns
    -------
    ndarray of int32
        Group label per cell. Groups are numbered by decreasing size from 1;
        groups smaller than 3 cells share label 0.
    """
    from ..network.build import _build_network_matrix
    from ..network.cluster import _leiden_membership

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
    groups: Optional[Union[str, np.ndarray]] = None,
    strata_key: Optional[Union[str, Sequence[str]]] = None,
    depth: Optional[Union[str, np.ndarray]] = None,
    max_batch_frac: Optional[float] = 0.3,
    reduction_key: str = "action",
    decorrelate_from_reduction: bool = False,
    group_kwargs: Optional[dict] = None,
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
    if groups is None:
        groups_source = "none"
        c_codes = np.zeros(n, dtype=np.int64)
        c_names = np.asarray(["all"], dtype=object)
    elif isinstance(groups, str) and groups == "auto":
        groups_source = "auto"
        kwargs = {"reduction_key": reduction_key, **(group_kwargs or {})}
        c_codes, c_names = _factorize_labels(
            estimate_batch_groups(adata, **kwargs), "Estimated groups", n
        )
    elif isinstance(groups, str):
        groups_source = groups
        c_codes, c_names = _obs_labels(adata, groups, "Group key")
    else:
        groups_source = "array"
        c_codes, c_names = _factorize_labels(groups, "'groups'", n)
    c_names = c_names.astype(str).astype(object)
    n_clusters = c_names.shape[0]

    # --- Check that clusters cut across batches (before strata, which batches may nest in) ---
    confounding: Optional[dict[str, Any]] = None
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
            warnings.warn(message, UserWarning, stacklevel=3)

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
    depth_values: Optional[np.ndarray] = None
    if depth is not None:
        if isinstance(depth, str):
            if depth not in adata.obs:
                raise ValueError(f"Depth key '{depth}' not found in adata.obs")
            depth_values = np.asarray(adata.obs[depth].to_numpy(), dtype=float).reshape(-1)
        else:
            depth_values = np.asarray(depth, dtype=float).reshape(-1)
        if depth_values.shape[0] != n:
            raise ValueError(f"'depth' has length {depth_values.shape[0]}; expected {n} (adata.n_obs).")
        if not np.isfinite(depth_values).all():
            raise ValueError("'depth' contains NaN or Inf values.")

    gb_counts = np.bincount(g_codes * n_batches + b_codes, minlength=n_groups * n_batches)
    batch_frac = gb_counts.reshape(n_groups, n_batches) / g_sizes[:, None]
    if depth_values is not None:
        depth_mean = np.bincount(g_codes, weights=depth_values, minlength=n_groups) / g_sizes
        depth_values = depth_values - depth_mean[g_codes]

    # --- Keep the design orthogonal to the reduction's cell-side centring terms ---
    basis: Optional[np.ndarray] = None
    if decorrelate_from_reduction:
        b_key = f"{reduction_key}_B"
        if b_key not in adata.obsm:
            raise ValueError(f"'{b_key}' not found. Run reduce_kernel first.")
        C = np.column_stack([np.ones(n), np.asarray(adata.obsm[b_key], dtype=float)])
        Q, R, _ = scipy.linalg.qr(C, mode="economic", pivoting=True)
        r_diag = np.abs(np.diag(R))
        rank = int(np.count_nonzero(r_diag > _RANK_REL_TOL * r_diag[0]))
        basis = Q[:, :rank]

    info = {
        "groups": c_names[c_codes],
        "groups_source": groups_source,
        "strata_key": strata_keys if strata_keys is None or len(strata_keys) > 1 else strata_keys[0],
        "merged_groups": merged,
        "n_groups": n_groups,
        "n_batches": int(n_batches),
        "batch_confounding": confounding,
    }
    return _WithinGroupDesign(b_codes, g_codes, batch_frac, depth_values, basis), info


def build_batch_design(
    adata: AnnData,
    batch_key: str,
    groups: Optional[Union[str, np.ndarray]] = None,
    strata_key: Optional[Union[str, Sequence[str]]] = None,
    depth: Optional[Union[str, np.ndarray]] = None,
    max_batch_frac: Optional[float] = 0.3,
    reduction_key: str = "action",
    decorrelate_from_reduction: bool = False,
    group_kwargs: Optional[dict] = None,
    key_added: Optional[str] = None,
) -> np.ndarray:
    """Build a design matrix that removes batch effects within cell groups.

    The returned matrix is meant for ``correct_batch_effect(design=...)``, or is
    built implicitly when ``correct_batch_effect`` receives ``groups``,
    ``strata_key`` or ``depth``. Columns are batch one-hot indicators centred
    within each group (cluster x stratum), so differences in group composition
    between batches are not treated as batch effects.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix with a computed ``reduce_kernel`` reduction.
    batch_key : str
        Column in ``adata.obs`` with batch labels (e.g. donor).
    groups : str, ndarray, "auto", or None
        Cell groups within which batches are compared. An ``adata.obs`` column,
        a per-cell label array, ``"auto"`` to estimate them with
        :func:`estimate_batch_groups` on ``obsm[reduction_key]``, or ``None``
        for a single group. Groups should separate cell classes and cut across
        batches. A ``UserWarning`` is raised when they follow batches instead
        (more than 20% of cells in batch-dominated groups, or within-group
        batch entropy below 0.7 of the overall entropy), which is common for
        ``"auto"`` when batch effects dominate the uncorrected reduction.
    strata_key : str, list of str, or None
        Column(s) in ``adata.obs`` with covariates to protect (e.g. brain
        region, or disease status when batches are donors). Groups become
        cluster x stratum, so batch effects are only estimated between cells of
        the same stratum. With several columns, each observed combination of
        their levels is one stratum. A variable that is constant within each
        batch has its effect removed by the correction unless it is a stratum.
        Strata alone (``groups=None``) never merge groups or warn.
    depth : str, ndarray, or None
        Optional per-cell depth covariate (e.g. log total counts), added as
        one extra column centred within groups. Experimental. It has little
        effect with ``decorrelate_from_reduction=True``, which projects most
        of it away.
    max_batch_frac : float or None
        Groups in which a single batch exceeds this fraction of cells are
        merged into the group with the nearest centroid in
        ``obsm[reduction_key]``. Otherwise their batch effect would be kept as
        if it were biology. Must be in ``(0, 1]``. Each batch has its own
        threshold, ``max(max_batch_frac, min(0.95, 1.5 * share))`` with its
        share of all cells, so that groups mixing the batches in proportion to
        their sizes are not counted as dominated. The thresholds are recorded
        as ``effective_max_batch_frac``. ``None`` disables merging; the
        batch-confounding warning then uses 0.3.
    reduction_key : str
        Key prefix of the ``reduce_kernel`` output that will be corrected.
    decorrelate_from_reduction : bool
        Make the design orthogonal over cells to the all-ones vector and to
        ``obsm[f"{reduction_key}_B"]`` (for a fresh reduction, the per-cell
        projection on the gene-mean direction and the mean expression).
        ``True`` reproduces the original prototype design. Because those terms
        track sequencing depth, the constraint also keeps most within-batch
        depth variation out of the correction.
    group_kwargs : dict or None
        Keyword arguments for :func:`estimate_batch_groups` when
        ``groups="auto"``.
    key_added : str or None
        If given, store the cluster labels after merging in
        ``adata.obs[key_added]``.

    Returns
    -------
    ndarray
        Design matrix ``(n_obs, n_batches [+ 1])``. It is rank deficient by
        construction; ``correct_batch_effect`` drops redundant directions.
    """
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
        Layer to use.  ``None`` uses ``adata.X``.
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
        ``"auto"``, ``"irlb"`` or ``"halko"``, resolved from the current
        storage as in :func:`reduce_kernel` (IRLB for in-memory sparse data,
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
        If IRLB does not converge within ``max_iter`` iterations.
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

    require_copyable(adata, inplace, "correct_batch_effect")
    if not inplace:
        adata = adata.copy()

    source = MatrixSource(adata, layer=layer)
    # Validate before expensive reduction-state loading or operator setup.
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
    )
    _warn_if_not_converged(solver_params, context="correct_batch_effect")

    corrected_params = {
        "sigma": result["sigma"],
        "n_components_resolved": int(np.size(result["sigma"])),
        "batch_key": batch_key,
        "original_reduction": reduction_key,
        "correction_rank": int(result["A"].shape[1] - state[2].shape[1]),
        **solver_params,
    }

    obs_updates = {}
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
        Layer to use.  ``None`` uses ``adata.X``.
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
        ``"auto"``, ``"irlb"`` or ``"halko"``, resolved from the current
        storage as in :func:`reduce_kernel` (IRLB for in-memory sparse data,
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
        If IRLB does not converge within ``max_iter`` iterations.
    """
    require_copyable(adata, inplace, "correct_basal_expression")
    if not inplace:
        adata = adata.copy()

    source = MatrixSource(adata, layer=layer)
    # Validate before expensive reduction-state loading or operator setup.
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
    )
    _warn_if_not_converged(solver_params, context="correct_basal_expression")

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

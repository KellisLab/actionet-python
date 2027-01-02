"""Marker detection and annotation functions."""

from typing import Literal

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.sparse import csc_matrix, csr_matrix, issparse
from scipy.stats import rankdata

from .. import _core
from .._warnings import warn
from ..io.lazy_transform import LazyTransform, _validate_lazy_transform
from ..io.matrix_source import MatrixSource, read_columns
from ..io.operator import open_backed_operator_for
from .specificity import (
    _cluster_names_for_specificity_labels,
    _specificity_groups,
    compute_archetype_feature_specificity,
    compute_feature_specificity,
)


def _graph_label_enrichment(G, enrichment_arr: np.ndarray, n_threads: int) -> np.ndarray:
    """Row-normalize ``G`` and return per-cell log p-values from positive marker stats.

    Encapsulates the identical three-line block used by both the enrichment
    and no-enrichment branches in ``annotate_cells`` to compute label log
    p-values from a graph and cell x celltype marker-stat matrix.
    """
    Gn = _core.normalize_graph(G, norm_method=1).T
    marker_stats_pos = np.maximum(enrichment_arr, 0)
    return _core.compute_graph_label_enrichment(Gn, marker_stats_pos, n_threads)


def _sparse_row_sum_sq(S) -> np.ndarray:
    """Compute sum of squared values per row without materializing S.power(2).

    Returns a float64 1-D array of length ``S.shape[0]``.

    For CSR: bincount over row indices derived from indptr, weighted by
    squared data values.  Handles empty rows and trailing-empty-row edge
    cases correctly.
    For CSC: bincount on row indices weighted by squared values.
    Other formats are converted to CSR first.
    """
    n_rows = S.shape[0]
    if isinstance(S, csr_matrix):
        data_sq = S.data.astype(np.float64, copy=False) ** 2
        if len(data_sq) == 0:
            return np.zeros(n_rows, dtype=np.float64)
        row_indices = np.repeat(np.arange(n_rows), np.diff(S.indptr))
        return np.bincount(row_indices, weights=data_sq, minlength=n_rows).astype(
            np.float64, copy=False
        )
    if isinstance(S, csc_matrix):
        data_sq = S.data.astype(np.float64, copy=False) ** 2
        if len(data_sq) == 0:
            return np.zeros(n_rows, dtype=np.float64)
        return np.bincount(S.indices, weights=data_sq, minlength=n_rows).astype(
            np.float64, copy=False
        )
    return _sparse_row_sum_sq(csr_matrix(S))


def _stored_group_names(labels, upper_sig, source: str) -> np.ndarray:
    """Names of the columns of a specificity result: the groups of *labels*, in sorted order.

    Raises if the result has another number of columns, and so belongs to other labels.
    """
    n_columns = np.asarray(upper_sig).shape[1]
    names = _cluster_names_for_specificity_labels(labels)
    if names.shape[0] == n_columns:
        return names
    # Specificity computed before integer labels were compacted has a column for each integer from
    # 0 to the largest label. Only that layout is read with those integers as names: any other
    # count of columns belongs to another clustering, whose columns would be given wrong names.
    if names.dtype.kind in "iu" and names.size > 0 and int(names.max()) + 1 == n_columns:
        return np.arange(n_columns)
    raise ValueError(
        f"{source} has {names.shape[0]} clusters, but the specificity results have {n_columns} "
        "columns. Pass the `specificity_key` of results computed for these labels."
    )


def _read_specificity(adata: AnnData, specificity_key: str) -> tuple[np.ndarray, np.ndarray]:
    """The upper and lower scores that `compute_feature_specificity(key_added=...)` stored."""
    keys = [f"{specificity_key}_{side}" for side in ("upper", "lower")]
    if any(key not in adata.varm for key in keys):
        raise ValueError(
            f"Pre-computed specificity not found. Expected '{keys[0]}' and '{keys[1]}' "
            f"in adata.varm. Available keys: {list(adata.varm.keys())}"
        )
    return np.asarray(adata.varm[keys[0]]), np.asarray(adata.varm[keys[1]])


def _warn_lazy_transform_unused(lazy_transform) -> None:
    if lazy_transform is not None:
        warn(
            "`lazy_transform` is ignored when `specificity_key` is provided "
            "(feature specificity is read from adata.varm, not computed).",
            UserWarning,
        )


def _groups_in_use(names, labels_use) -> np.ndarray:
    """Which of the groups *names* `labels_use` selects, a boolean mask."""
    wanted = [labels_use] if isinstance(labels_use, str) else labels_use
    return np.asarray(pd.Index(names).isin(wanted), dtype=bool)


def _best_names(names, scores: np.ndarray) -> np.ndarray:
    """The name of the best-scoring column of each row, `None` where every score is 0."""
    best = np.empty(scores.shape[0], dtype=object)
    scored = scores.any(axis=1)
    best[scored] = np.asarray(names, dtype=object)[np.argmax(scores[scored], axis=1)]
    return best


def find_markers(
    adata: AnnData,
    labels: str | np.ndarray | pd.Series,
    labels_use: list[str] | None = None,
    top_genes: int | None = 50,
    features_use: str | None = None,
    features_keep: str | list[str] | np.ndarray | pd.Series | None = None,
    layer: str | None = None,
    n_threads: int = 0,
    result: Literal["table", "ranks", "scores"] = "table",
    return_type: Literal["dataframe", "dict"] = "dataframe",
    backed_chunk_size: int = 8192,
    lazy_transform: LazyTransform | None = None,
    verbose: bool = True,
    specificity_key: str | None = None,
) -> pd.DataFrame | dict[str, np.ndarray]:
    """Rank the marker genes of each group of cells.

    The specificity of each gene for each group is computed from the expression matrix, as in
    [`compute_feature_specificity`][actionet.compute_feature_specificity], and the marker score
    of a gene is its upper score minus its lower score, `0` if negative. With `specificity_key`,
    stored scores are used instead. `adata` is not changed.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    labels : str or array_like
        Group of each cell: a column of `adata.obs`, or an array of length `n_obs`. Missing
        values and negative integers mark cells that belong to no group; these still count
        among all cells.
    labels_use : list or None
        Groups to return. `None` uses every group.
    top_genes : int or None
        Number of markers per group with `result="table"`. `None` lists every gene.
    features_use : str or None
        Column of `adata.var` with the gene names to return. `None` uses `adata.var_names`.
    features_keep : str or array_like or None
        Genes to keep: the name of a boolean column of `adata.var`, a boolean mask, or a list
        of names in `features_use`. Ranks are among the kept genes. `None` keeps every gene.
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]).
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
    result : str
        `"table"`: the best markers of each group; `"ranks"`: the rank of every gene in each
        group, `1` for the best, tied genes sharing the largest of their ranks; `"scores"`:
        the marker scores.
    return_type : str
        Type of the result: `"dataframe"` for a DataFrame, `"dict"` for a dict with an entry per
        group.
    backed_chunk_size : int
        Largest number of rows (columns of a CSC file) in a block read from a backed file.
        `8192` by default.
    lazy_transform : LazyTransform or None
        Normalization of a backed `X` as it is read, from
        [`create_lazy_transform`][actionet.create_lazy_transform]; not for layers or in-memory data.
    verbose : bool
        Print progress messages.
    specificity_key : str or None
        `key_added` of the results of
        [`compute_feature_specificity`][actionet.compute_feature_specificity] for `labels`, to use
        instead of computing them; `layer`, `backed_chunk_size` and `lazy_transform` are then not
        used, `lazy_transform` with a warning. `None` computes them.

    Returns
    -------
    pandas.DataFrame or dict
        With `result="table"`, a DataFrame with a column per group that lists its best
        markers, best first, or a dict of arrays of names. Otherwise a DataFrame of genes x
        groups, or a dict of Series indexed by gene name. The groups are in the sorted order
        of their labels.

    Raises
    ------
    ValueError
        If `labels` is not a column of `adata.obs` or `features_use` not a column of `adata.var`;
        for an unknown `result` or `return_type`; if the results of `specificity_key` are missing
        or belong to other labels; without `specificity_key`, if `adata` is a view of a backed
        object, or `layer` is not in `adata.layers`.
    actionet.io.BackedFileLockError
        If another process holds the backed file.

    Warns
    -----
    UserWarning
        If `lazy_transform` is given with `specificity_key`.

    See Also
    --------
    - [`compute_feature_specificity`][actionet.compute_feature_specificity]: Store the specificity
      scores in `adata`.
    - [`annotate_clusters`][actionet.annotate_clusters]: Assign cell types to the groups from known
      markers.

    Notes
    -----
    Matrices with negative values are scored as in
    [`compute_feature_specificity`][actionet.compute_feature_specificity] (see its Notes).

    Examples
    --------
    >>> import actionet as an
    >>> markers = an.find_markers(adata, labels="leiden", top_genes=10)
    >>> markers.columns  # the clusters; each column lists its 10 best markers
    """
    if result not in ("table", "ranks", "scores"):
        raise ValueError(f"Invalid result type: {result}. Must be 'table', 'ranks', or 'scores'.")
    if return_type not in ("dataframe", "dict"):
        raise ValueError(f"Invalid return_type: {return_type}. Must be 'dataframe' or 'dict'.")

    if isinstance(labels, str):
        if labels not in adata.obs:
            raise ValueError(f"Labels '{labels}' not found in adata.obs.")
        labels_arr = adata.obs[labels]
    else:
        labels_arr = labels  # a pandas object keeps its dtype: numpy makes nullable integers floats

    from .._feature_lookup import resolve_feature_space

    feature_labels = resolve_feature_space(adata, features_use).labels

    # Each group is scored against all cells, so the scores of a group do not depend on which
    # other groups are labeled: `labels_use` only selects columns.
    if specificity_key is not None:
        _warn_lazy_transform_unused(lazy_transform)
        upper_sig, lower_sig = _read_specificity(adata, specificity_key)
        source = f"Labels '{labels}'" if isinstance(labels, str) else "`labels`"
        cluster_names = _stored_group_names(labels_arr, upper_sig, source)
        if labels_use is not None:
            used = _groups_in_use(cluster_names, labels_use)
            upper_sig, lower_sig = upper_sig[:, used], lower_sig[:, used]
            cluster_names = cluster_names[used]
    else:
        codes, cluster_names = _specificity_groups(labels_arr)
        groups = codes.astype(np.int64) - 1  # 0-based; -1 for no label
        if labels_use is not None:
            # The cells of the other groups get no label, and those groups are not computed.
            used = _groups_in_use(cluster_names, labels_use)
            labeled = groups >= 0
            keep = np.zeros(groups.shape[0], dtype=bool)
            keep[labeled] = used[groups[labeled]]
            groups[~keep] = -1
            cluster_names = cluster_names[used]
        raw = compute_feature_specificity(
            adata,
            groups,
            layer=layer,
            n_threads=n_threads,
            backed_chunk_size=backed_chunk_size,
            return_raw=True,
            lazy_transform=lazy_transform,
            verbose=verbose,
        )
        upper_sig = raw["upper_significance"]
        lower_sig = raw["lower_significance"]

    # Compute feature specificity scores
    feat_spec = upper_sig - lower_sig
    feat_spec[feat_spec < 0] = 0

    # Handle features_keep parameter (whitelist filtering)
    if features_keep is not None:
        if isinstance(features_keep, str):
            if features_keep in adata.var.columns:
                keep_values = adata.var[features_keep].to_numpy()
                if keep_values.dtype == bool:
                    keep_mask = keep_values
                else:
                    keep_mask = np.isin(feature_labels, keep_values)
            else:
                keep_mask = np.isin(feature_labels, [features_keep])
        else:
            keep_values = np.asarray(features_keep)
            if keep_values.dtype == bool:
                if len(keep_values) != len(feature_labels):
                    raise ValueError("Length of features_keep mask must match number of features")
                keep_mask = keep_values
            else:
                keep_mask = np.isin(feature_labels, keep_values)

        feat_spec = feat_spec[keep_mask, :]
        feature_labels = feature_labels[keep_mask]

    # Generate output based on result type
    if result == "table":
        # Get top genes for each cluster
        out_dict = {}
        for i, cluster in enumerate(cluster_names):
            scores = feat_spec[:, i]
            # Sort in descending order
            sorted_indices = np.argsort(scores)[::-1]
            if top_genes is not None:
                sorted_indices = sorted_indices[:top_genes]
            out_dict[cluster] = feature_labels[sorted_indices]

        if return_type == "dataframe":
            # Create DataFrame with equal-length columns
            max_len = max(len(v) for v in out_dict.values()) if out_dict else 0
            df_dict = {}
            for key, genes in out_dict.items():
                padded = list(genes) + [None] * (max_len - len(genes))
                df_dict[key] = padded
            return pd.DataFrame(df_dict)
        else:
            return out_dict

    elif result == "ranks":
        # Compute ranks for each cluster (higher score = lower rank number)
        ranks = np.zeros_like(feat_spec)
        for i in range(feat_spec.shape[1]):
            # rankdata with method='max' for ties, negate to get descending ranks
            ranks[:, i] = rankdata(-feat_spec[:, i], method='max')

        if return_type == "dataframe":
            df = pd.DataFrame(ranks, index=feature_labels, columns=cluster_names)
            return df
        else:
            out_dict = {}
            for i, cluster in enumerate(cluster_names):
                out_dict[cluster] = pd.Series(ranks[:, i], index=feature_labels)
            return out_dict

    # result == "scores": the marker scores themselves
    if return_type == "dataframe":
        return pd.DataFrame(feat_spec, index=feature_labels, columns=cluster_names)
    out_dict = {}
    for i, cluster in enumerate(cluster_names):
        out_dict[cluster] = pd.Series(feat_spec[:, i], index=feature_labels)
    return out_dict


def annotate_cells(
    adata: AnnData,
    markers: dict[str, list[str]] | pd.DataFrame | np.ndarray,
    method: Literal["vision", "actionet"] = "vision",
    features_use: str | None = None,
    layer: str | None = None,
    network_key: str = "actionet",
    norm_method: Literal["pagerank", "pagerank_sym"] = "pagerank",
    alpha: float = 0.85,
    max_it: int = 5,
    approx: bool = True,
    ignore_baseline: bool = False,
    use_enrichment: bool = True,
    use_lpa: bool = False,
    return_log_pvals: bool = False,
    n_threads: int = 0,
    backed_chunk_size: int = 8192,
    lazy_transform: LazyTransform | None = None,
    verbose: bool = True,
) -> dict[str, np.ndarray]:
    """Assign each cell a cell type from marker genes.

    Each cell gets a score for each cell type from the expression of the cell type's markers,
    smoothed over the cell network. Each cell is then assigned the cell type whose scores are most
    enriched among its neighbors in the network, or, with `use_enrichment=False`, the cell type
    with its highest score. `adata` is not changed.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    markers : dict or pandas.DataFrame or numpy.ndarray
        Marker genes of each cell type: a dict of cell type to gene names, a DataFrame with a
        column of gene names per cell type (as from [`find_markers`][actionet.find_markers]), or
        an array, genes x cell types, whose nonzero entries mark the markers (cell types
        `"Label_0"`, `"Label_1"`, ...). Names not found in `features_use` are skipped.
        `"CD8A+"` means `"CD8A"`; negative markers such as `"CD8A-"` are left out, with a
        warning.
    method : str
        Score of a cell type. `"vision"`: the summed expression of its markers, standardized
        by the mean and variance of the cell's expression over all genes (as in VISION), then
        smoothed over the network. `"actionet"`: the expression of each marker diffused over
        the network and compared with the diffusion of a constant, summed over the markers.
    features_use : str or None
        Column of `adata.var` with the gene names that `markers` uses. `None` uses
        `adata.var_names`.
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]).
    network_key : str
        Key of the cell network in `adata.obsp`, from [`build_network`][actionet.build_network].
    norm_method : str or int
        Normalization of the network: `"pagerank"` (`0`) by column sums, `1` by row sums, and
        `"pagerank_sym"` (`2`) by the square roots of both.
    alpha : float
        Damping factor of the diffusion, in [0, 1]. `0` turns the smoothing off; larger values
        smooth more.
    max_it : int
        Largest number of diffusion steps.
    approx : bool
        Diffuse with the Chebyshev iteration. If `False`, use the power iteration, which
        rescales what it diffuses (see
        [`compute_network_diffusion`][actionet.compute_network_diffusion]).
    ignore_baseline : bool
        With `method="actionet"`, weight the markers of a cell type equally. If `False`, each
        marker is weighted by its total expression.
    use_enrichment : bool
        Assign the cell type most enriched among the neighbors of the cell. If `False`, assign
        the cell type with the highest score in the cell.
    use_lpa : bool
        Also correct the labels by label propagation over the network (see Returns).
    return_log_pvals : bool
        Also return the enrichment among the neighbors of each cell (see Returns).
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
    backed_chunk_size : int
        Largest number of rows (columns of a CSC file) in a block read from a backed file.
        `8192` by default.
    lazy_transform : LazyTransform or None
        Normalization of a backed `X` as it is read, from
        [`create_lazy_transform`][actionet.create_lazy_transform]; not for layers or in-memory data.
    verbose : bool
        Print progress messages. Used only with `use_lpa=True`.

    Returns
    -------
    dict
        - `"labels"`: the cell type of each cell, an array of names, `None` where every score is
          `0`.
        - `"confidence"`: the score of that cell type: its value in `"log_pvals"` with
          `use_enrichment=True`, and in `"enrichment"` otherwise.
        - `"enrichment"`: the scores, a DataFrame of cells x cell types indexed by
          `adata.obs_names`.
        - `"log_pvals"`: with `return_log_pvals=True`, the enrichment of each cell type among
          the neighbors of each cell, as `-log` p-values, a DataFrame like `"enrichment"`.
        - `"labels_corrected"`: with `use_lpa=True`, the labels after label propagation, as
          by [`run_label_propagation`][actionet.run_label_propagation] with its defaults.

    Raises
    ------
    ValueError
        If `adata.obsp` has no `network_key`, `features_use` is not a column of `adata.var`, or no
        marker is among the genes; for an unknown `method` or `norm_method`; with `method="vision"`,
        if `adata` is a view of a backed object; if `layer` is not in `adata.layers`.
    actionet.io.BackedFileLockError
        If another process holds the backed file.

    Warns
    -----
    UserWarning
        If a cell type has no marker among the genes, or negative markers are left out.

    See Also
    --------
    - [`annotate_clusters`][actionet.annotate_clusters]: Assign cell types to clusters.
    - [`find_markers`][actionet.find_markers]: Find the markers of known groups.
    """

    # Small products and sums are computed here rather than in the core: what crosses the binding
    # is copied, and copying the expression matrix costs more than these do.

    if method not in ("vision", "actionet"):
        raise ValueError(f"Unknown method: {method}. Must be 'vision' or 'actionet'.")
    if not 0 <= alpha <= 1:
        raise ValueError(f"'alpha' must be in [0, 1], got {alpha}.")

    # Get feature labels
    from .._feature_lookup import resolve_feature_space
    space = resolve_feature_space(adata, features_use, context="annotate_cells")
    feature_set = space.labels

    # Encode markers into binary/weighted matrix (sparse CSR, full gene-width)
    X_markers, celltype_names = _encode_markers(markers, feature_set)

    source = MatrixSource(adata, layer=layer)
    _validate_lazy_transform(lazy_transform, layer=layer, source=source)

    # Get network graph
    from ..tools.anndata import anndata_to_matrix, norm_method_to_int, resolve_network

    G = resolve_network(adata, network_key)

    if not issparse(G):
        G = csr_matrix(G)

    norm_method_code = norm_method_to_int(norm_method)

    # Ensure X_markers is sparse
    if not issparse(X_markers):
        X_markers = csr_matrix(X_markers)

    n_vars = source.n_vars

    # Compute marker statistics using graph-based imputation.
    # Each method+storage combination is a self-contained block.
    # Backed paths are read-only: only MatrixSource streaming and the
    # C++ backed operator (both read-only) are used — no AnnData mutation.
    if method == "vision":
        if source.reads_file:
            # ----------------------------------------------------------
            # Vision · backed
            # ----------------------------------------------------------
            # Use the C++ backed operator for stats = S @ X (inherits
            # lazy_transform) and the row statistics, in one call: S never
            # crosses the pybind boundary.
            with open_backed_operator_for(
                adata,
                layer=layer,
                context="annotate_cells",
                backed_chunk_size=backed_chunk_size,
                lazy_transform=lazy_transform,
                n_threads=n_threads,
            ) as op:
                if use_enrichment:
                    fused = _core.annotate_cells_vision_backed_fused(
                        op=op,
                        G=G,
                        X=X_markers,
                        norm_method=norm_method_code,
                        alpha=alpha,
                        max_it=max_it,
                        approx=approx,
                        enrichment_norm_method=1,
                        thread_no=n_threads,
                    )
                    marker_stats = fused["marker_stats"]
                    _fused_log_pvals = fused["log_pvals"]
                else:
                    marker_stats = _core.compute_feature_stats_vision_backed_operator(
                        op=op,
                        G=G,
                        X=X_markers,
                        norm_method=norm_method_code,
                        alpha=alpha,
                        max_it=max_it,
                        approx=approx,
                        thread_no=n_threads,
                    )
                    _fused_log_pvals = None
        else:
            # ----------------------------------------------------------
            # Vision · in-memory
            # ----------------------------------------------------------
            # Compute S @ X, mu, sigma_sq entirely in scipy/numpy so the
            # full expression matrix never crosses the pybind boundary.
            S = anndata_to_matrix(adata, layer=layer)  # reference — no copy

            if issparse(S):
                stats = S.dot(X_markers)
                if issparse(stats):
                    stats = stats.toarray()
                stats = np.asarray(stats, dtype=np.float64)

                row_sums = np.asarray(S.sum(axis=1), dtype=np.float64).ravel()
                row_sum_sq = _sparse_row_sum_sq(S)
            else:
                S_arr = np.asarray(S, dtype=np.float64)
                X_dense = X_markers.toarray() if issparse(X_markers) else np.asarray(X_markers)
                stats = S_arr @ X_dense
                stats = np.asarray(stats, dtype=np.float64)

                row_sums = S_arr.sum(axis=1)
                row_sum_sq = np.sum(S_arr * S_arr, axis=1)

            mu = row_sums / n_vars
            sigma_sq = (row_sum_sq - 2.0 * mu * row_sums
                        + n_vars * mu ** 2) / (n_vars - 1)

            if use_enrichment:
                fused = _core.annotate_cells_vision_fused(
                    G=G,
                    stats=stats,
                    mu=mu,
                    sigma_sq=sigma_sq,
                    X=X_markers,
                    norm_method=norm_method_code,
                    alpha=alpha,
                    max_it=max_it,
                    approx=approx,
                    enrichment_norm_method=1,
                    thread_no=n_threads,
                )
                marker_stats = fused["marker_stats"]
                _fused_log_pvals = fused["log_pvals"]
            else:
                marker_stats = _core.compute_feature_stats_vision_from_stats(
                    G=G,
                    stats=stats,
                    mu=mu,
                    sigma_sq=sigma_sq,
                    X=X_markers,
                    norm_method=norm_method_code,
                    alpha=alpha,
                    max_it=max_it,
                    approx=approx,
                    thread_no=n_threads,
                )
                _fused_log_pvals = None

    elif method == "actionet":
        # ----------------------------------------------------------
        # ACTIONet · both storage modes
        # ----------------------------------------------------------
        # Extract only the marker columns from S (typically 50-200
        # out of ~30k genes) to avoid copying the full matrix.
        required_idx = np.where(np.asarray(X_markers.getnnz(axis=1)).ravel() > 0)[0]

        if required_idx.size == 0:
            raise ValueError("Marker set does not overlap features in AnnData.")

        X_sub = X_markers[required_idx, :]

        S_sub = read_columns(
            source,
            required_idx,
            context="annotate_cells",
            chunk_size=backed_chunk_size,
            lazy_transform=lazy_transform,
            n_threads=n_threads,
            prefer_sparse=True,
        )

        if not issparse(S_sub):
            S_sub = csr_matrix(np.asarray(S_sub))

        if use_enrichment:
            fused = _core.annotate_cells_actionet_fused(
                G=G,
                S=S_sub,
                X=X_sub,
                norm_method=norm_method_code,
                alpha=alpha,
                max_it=max_it,
                approx=approx,
                enrichment_norm_method=1,
                thread_no=n_threads,
                ignore_baseline=ignore_baseline,
            )
            marker_stats = fused["marker_stats"]
            _fused_log_pvals = fused["log_pvals"]
        else:
            marker_stats = _core.compute_feature_stats(
                G=G,
                S=S_sub,
                X=X_sub,
                norm_method=norm_method_code,
                alpha=alpha,
                max_it=max_it,
                approx=approx,
                thread_no=n_threads,
                ignore_baseline=ignore_baseline,
            )
            _fused_log_pvals = None
    else:
        raise ValueError(f"Unknown method: {method}")

    # marker_stats is cells × celltypes
    enrichment_arr = np.nan_to_num(marker_stats, nan=0.0, posinf=0.0, neginf=0.0)

    # Compute labels and confidence
    if use_enrichment:
        if _fused_log_pvals is not None:
            log_pvals = _fused_log_pvals
        else:
            log_pvals = _graph_label_enrichment(G, enrichment_arr, n_threads)

        labels = _best_names(celltype_names, log_pvals)
        confidence = np.max(log_pvals, axis=1)
    else:
        labels = _best_names(celltype_names, enrichment_arr)
        confidence = np.max(enrichment_arr, axis=1)
        if return_log_pvals:
            log_pvals = _graph_label_enrichment(G, enrichment_arr, n_threads)

    enrichment = pd.DataFrame(
        enrichment_arr,
        index=adata.obs_names,
        columns=celltype_names,
    )

    result = {
        "labels": labels,
        "confidence": confidence,
        "enrichment": enrichment,
    }

    if return_log_pvals:
        result["log_pvals"] = pd.DataFrame(
            log_pvals,
            index=adata.obs_names,
            columns=celltype_names,
        )

    # Optional label propagation
    if use_lpa:
        from ..action.archetypes import _propagate_labels

        result["labels_corrected"] = labels if pd.isna(labels).all() else _propagate_labels(
            G, labels, lambda_param=1.0, iterations=3, sig_threshold=3.0, fixed_labels=None,
            n_threads=n_threads, verbose=verbose,
        )

    return result


def _annotate_from_markers(
    *,
    adata: AnnData,
    markers: dict[str, list[str]] | pd.DataFrame | np.ndarray,
    features_use: str | None,
    n_threads: int,
    spec_upper: np.ndarray,
    spec_lower: np.ndarray | None,
    row_names: np.ndarray,
    row_names_key: str,
    context: str,
) -> dict[str, np.ndarray]:
    """Shared marker-mode enrichment pipeline.

    Used by both :func:`annotate_clusters` and the marker branch of
    :func:`annotate_archetypes`.  Given an ``upper``/``lower`` specificity
    pair (``lower`` may be ``None``), a marker specification, and the row
    names for the group axis, computes ``pmax(upper - lower, 0)``, encodes
    the markers to a sparse feature x celltype matrix, calls
    ``_core.assess_enrichment``, and returns the standard annotation dict.
    """
    spec = spec_upper - spec_lower if spec_lower is not None else spec_upper
    spec = np.asarray(spec)
    spec[spec < 0] = 0
    if issparse(spec):
        spec = spec.toarray()

    from .._feature_lookup import resolve_feature_space

    space = resolve_feature_space(adata, features_use, context=context)
    marker_mat, celltype_names = _encode_markers(markers, space.labels)
    if not issparse(marker_mat):
        marker_mat = csr_matrix(marker_mat)

    log_pvals = _core.assess_enrichment(spec, marker_mat, n_threads)["logPvals"].T
    log_pvals = np.nan_to_num(log_pvals, nan=0.0, posinf=0.0, neginf=0.0)

    return {
        "labels": _best_names(celltype_names, log_pvals),
        "confidence": np.max(log_pvals, axis=1),
        "enrichment": log_pvals,
        row_names_key: row_names,
    }


def annotate_clusters(
    adata: AnnData,
    markers: dict[str, list[str]] | pd.DataFrame | np.ndarray,
    cluster_key: str = None,
    specificity_key: str | None = None,
    features_use: str | None = None,
    layer: str | None = None,
    n_threads: int = 0,
    backed_chunk_size: int = 8192,
    lazy_transform: LazyTransform | None = None,
    verbose: bool = True,
) -> dict[str, np.ndarray]:
    """Assign each cluster a cell type from marker genes.

    The marker score of a gene in a cluster is its upper minus its lower specificity score,
    `0` if negative (see [`compute_feature_specificity`][actionet.compute_feature_specificity]).
    Each cell type is scored in each cluster by the enrichment of its markers among the
    cluster's best-scoring genes, and each cluster is assigned the cell type with the highest
    score. `adata` is not changed.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    markers : dict or pandas.DataFrame or numpy.ndarray
        Marker genes of each cell type: a dict of cell type to gene names, a DataFrame with a
        column of gene names per cell type (as from [`find_markers`][actionet.find_markers]), or
        an array, genes x cell types, whose nonzero entries mark the markers (cell types
        `"Label_0"`, `"Label_1"`, ...). Names not found in `features_use` are skipped.
        `"CD8A+"` means `"CD8A"`; negative markers such as `"CD8A-"` are left out, with a
        warning.
    cluster_key : str
        Column of `adata.obs` with the cluster of each cell. Required, also with
        `specificity_key`: it names the clusters. Missing values and negative integers mark
        cells that belong to no cluster.
    specificity_key : str or None
        `key_added` of the results of
        [`compute_feature_specificity`][actionet.compute_feature_specificity] for
        `cluster_key`, to use instead of computing them. `None` computes them from the
        expression matrix.
    features_use : str or None
        Column of `adata.var` with the gene names that `markers` uses. `None` uses
        `adata.var_names`.
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]). Used only without
        `specificity_key`.
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
    backed_chunk_size : int
        Largest number of rows (columns of a CSC file) in a block read from a backed file.
        `8192` by default. Used only without `specificity_key`.
    lazy_transform : LazyTransform or None
        Normalization of a backed `X` as it is read, from
        [`create_lazy_transform`][actionet.create_lazy_transform]; not for layers or in-memory data.
        Used only without `specificity_key`, and ignored with a warning otherwise.
    verbose : bool
        Print progress messages. Used only without `specificity_key`.

    Returns
    -------
    dict
        - `"labels"`: the cell type of each cluster, an array of names, `None` where every score
          is `0`.
        - `"confidence"`: the score of that cell type.
        - `"enrichment"`: the scores, `-log` p-values, an array of clusters x cell types (in the
          order of `markers`).
        - `"cluster_names"`: the clusters in the order of the rows, their sorted labels;
          `dict(zip(cluster_names, labels))` maps each cluster to its cell type.

    Raises
    ------
    ValueError
        If `cluster_key` is not a column of `adata.obs`, the results of `specificity_key` are not in
        `adata.varm` or have a column count other than the number of clusters, `features_use` is not
        a column of `adata.var`, or no marker is among the genes; without `specificity_key`, if
        `adata` is a view of a backed object, or `layer` is not in `adata.layers`.
    actionet.io.BackedFileLockError
        If another process holds the backed file.

    Warns
    -----
    UserWarning
        If a cell type has no marker among the genes, negative markers are left out, or
        `lazy_transform` is given with `specificity_key`.

    See Also
    --------
    - [`annotate_cells`][actionet.annotate_cells]: Assign cell types to single cells.
    - [`annotate_archetypes`][actionet.annotate_archetypes]: Assign cell types to archetypes.
    - [`find_markers`][actionet.find_markers]: Find the markers of the clusters.

    Notes
    -----
    For integer cluster labels, results of `specificity_key` with a column for each integer from
    `0` to the largest label are accepted as well; `"cluster_names"` then holds those integers.
    """
    # Check if we have pre-computed specificity or need to compute it
    if specificity_key is not None:
        _warn_lazy_transform_unused(lazy_transform)
        upper_sig, lower_sig = _read_specificity(adata, specificity_key)

        # For pre-computed specificity, we need cluster labels to determine cluster names
        if cluster_key not in adata.obs.columns:
            raise ValueError(
                f"Cluster key '{cluster_key}' not found in adata.obs. "
                f"Needed to determine cluster names for pre-computed specificity."
            )
        cluster_labels = adata.obs[cluster_key]
    else:
        # Compute feature specificity de novo
        if cluster_key not in adata.obs.columns:
            raise ValueError(f"Cluster key '{cluster_key}' not found in adata.obs")

        cluster_labels = adata.obs[cluster_key]  # a Series keeps nullable integers

        source = MatrixSource(adata, layer=layer)
        _validate_lazy_transform(lazy_transform, layer=layer, source=source)

        # Compute feature specificity on the fly using return_raw to avoid expensive AnnData copy
        result = compute_feature_specificity(
            adata,
            cluster_labels,
            layer=layer,
            n_threads=n_threads,
            backed_chunk_size=backed_chunk_size,
            return_raw=True,
            lazy_transform=lazy_transform,
            verbose=verbose,
        )
        upper_sig = result["upper_significance"]
        lower_sig = result["lower_significance"]

    cluster_names = _stored_group_names(cluster_labels, upper_sig, f"Cluster key '{cluster_key}'")

    return _annotate_from_markers(
        adata=adata,
        markers=markers,
        features_use=features_use,
        n_threads=n_threads,
        spec_upper=upper_sig,
        spec_lower=lower_sig,
        row_names=cluster_names,
        row_names_key="cluster_names",
        context="annotate_clusters",
    )


def annotate_archetypes(
    adata: AnnData,
    markers: dict[str, list[str]] | pd.DataFrame | np.ndarray | None = None,
    labels: str | np.ndarray | None = None,
    scores: str | np.ndarray | None = None,
    archetype_slot: str | None = None,
    specificity_key: str | None = None,
    features_use: str | None = None,
    layer: str | None = None,
    n_threads: int = 0,
    backed_chunk_size: int = 8192,
    lazy_transform: LazyTransform | None = None,
    verbose: bool = True,
) -> dict[str, np.ndarray]:
    """Assign each archetype a cell type from marker genes, cell labels or cell scores.

    Exactly one of `markers`, `labels` and `scores` is given:

    - `markers`: each cell type is scored in each archetype as in
      [`annotate_clusters`][actionet.annotate_clusters], from the scores of
      [`compute_archetype_feature_specificity`][actionet.compute_archetype_feature_specificity]
      for `adata.obsm[archetype_slot]`.
    - `labels` or `scores`: each label, or column of scores, is scored against the membership
      of the cells in each archetype, `adata.obsm[archetype_slot]`: the z-score of
      Chatterjee's xi correlation, `0` if negative, with the sign of the Pearson correlation.

    Each archetype is assigned the cell type, label or score with the highest score. `adata`
    is not changed.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    markers : dict or pandas.DataFrame or numpy.ndarray or None
        Marker genes of each cell type: a dict of cell type to gene names, a DataFrame with a
        column of gene names per cell type (as from [`find_markers`][actionet.find_markers]), or
        an array, genes x cell types, whose nonzero entries mark the markers (cell types
        `"Label_0"`, `"Label_1"`, ...). Names not found in `features_use` are skipped.
        `"CD8A+"` means `"CD8A"`; negative markers such as `"CD8A-"` are left out, with a
        warning.
    labels : str or array_like or None
        Label of each cell: a column of `adata.obs`, or an array of length `n_obs`. Missing
        values and negative integers mark cells without a label; these still count among all
        cells.
    scores : str or numpy.ndarray or None
        Scores of the cells, cells x scores (or one score per cell): a key of `adata.obsm`, or
        the array. The columns are named `"S1"`, `"S2"`, ...
    archetype_slot : str or None
        Key of the membership of the cells in the archetypes in `adata.obsm`, cells x
        archetypes. `None` uses `"archetype_footprint"` of
        [`run_actionet`][actionet.run_actionet] with `markers`, and `"H_merged"` of
        [`run_action`][actionet.run_action] with `labels` or `scores`. Not used with
        `specificity_key`.
    specificity_key : str or None
        With `markers`, the `key_added` of the results of
        [`compute_archetype_feature_specificity`][actionet.compute_archetype_feature_specificity]
        to use instead of computing them (`"archetype"` is its default). `None` computes them
        from the expression matrix.
    features_use : str or None
        Column of `adata.var` with the gene names that `markers` uses. `None` uses
        `adata.var_names`.
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]). Used only with `markers`
        and without `specificity_key`.
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
    backed_chunk_size : int
        Largest number of rows (columns of a CSC file) in a block read from a backed file.
        `8192` by default. Used only with `markers` and without `specificity_key`.
    lazy_transform : LazyTransform or None
        Normalization of a backed `X` as it is read, from
        [`create_lazy_transform`][actionet.create_lazy_transform]; not for layers or in-memory data.
        Used only with `markers` and without `specificity_key`: ignored with a warning when
        `specificity_key` is given, and silently with `labels` or `scores`.
    verbose : bool
        Print progress messages. Used only with `markers` and without `specificity_key`.

    Returns
    -------
    dict
        - `"labels"`: the cell type, label or score column of each archetype, `None` where every
          score is `0`.
        - `"confidence"`: its score.
        - `"enrichment"`: the scores, an array of archetypes x cell types (in the order of
          `markers`), labels (sorted) or score columns.
        - `"archetype_names"`: `"A1"`, `"A2"`, ..., in the order of the rows.

    Raises
    ------
    ValueError
        If not exactly one of `markers`, `labels` and `scores` is given; if a key is missing:
        `labels` in `adata.obs`, `scores` or `archetype_slot` in `adata.obsm`, or the results of
        `specificity_key` in `adata.varm`; with `markers`, if no marker is among the genes, or,
        without `specificity_key`, `adata` is a view of a backed object or `layer` is not in
        `adata.layers`.
    actionet.io.BackedFileLockError
        If another process holds the backed file.

    Warns
    -----
    UserWarning
        If a cell type has no marker among the genes, negative markers are left out, or
        `lazy_transform` is given with `specificity_key`.

    See Also
    --------
    - [`annotate_clusters`][actionet.annotate_clusters]: Assign cell types to clusters.
    - [`compute_archetype_feature_specificity`][actionet.compute_archetype_feature_specificity]:
      Compute the specificity of the archetypes.
    """
    supplied = [x is not None for x in (markers, labels, scores)]
    if sum(supplied) != 1:
        raise ValueError(
            "Exactly one of `markers`, `labels`, or `scores` must be provided."
        )

    if markers is not None:
        # -------- Marker branch --------
        if specificity_key is not None:
            if lazy_transform is not None:
                warn(
                    "`lazy_transform` is ignored when `specificity_key` is provided.",
                    UserWarning,
                )
            upper_key = f"{specificity_key}_feat_specificity_upper"
            lower_key = f"{specificity_key}_feat_specificity_lower"
            if upper_key not in adata.varm:
                raise ValueError(
                    f"Pre-computed archetype specificity not found. Expected "
                    f"'{upper_key}' in adata.varm. Available: {list(adata.varm.keys())}"
                )
            upper_sig = np.asarray(adata.varm[upper_key])
            if lower_key in adata.varm:
                lower_sig = np.asarray(adata.varm[lower_key])
            else:
                lower_sig = None
        else:
            spec_result = compute_archetype_feature_specificity(
                adata,
                archetype_slot or "archetype_footprint",
                layer=layer,
                n_threads=n_threads,
                backed_chunk_size=backed_chunk_size,
                return_raw=True,
                lazy_transform=lazy_transform,
                verbose=verbose,
            )
            upper_sig = spec_result["upper_significance"]
            lower_sig = spec_result.get("lower_significance")

        n_archetypes = np.asarray(upper_sig).shape[1]
        archetype_names = np.array(
            [f"A{i + 1}" for i in range(n_archetypes)], dtype=object
        )

        # pmax(upper - lower, 0), then the Bennett bound of each marker set among the
        # best-scoring genes of each archetype (_core.assess_enrichment).
        return _annotate_from_markers(
            adata=adata,
            markers=markers,
            features_use=features_use,
            n_threads=n_threads,
            spec_upper=upper_sig,
            spec_lower=lower_sig,
            row_names=archetype_names,
            row_names_key="archetype_names",
            context="annotate_archetypes",
        )

    # -------- Labels / scores branches: continuous-H XICOR --------
    archetype_slot = archetype_slot or "H_merged"
    if archetype_slot not in adata.obsm:
        raise ValueError(
            f"Archetype slot '{archetype_slot}' not found in adata.obsm. "
            f"Available: {list(adata.obsm.keys())}"
        )
    X1 = np.asarray(adata.obsm[archetype_slot], dtype=np.float64)
    if X1.ndim != 2:
        raise ValueError(
            f"adata.obsm['{archetype_slot}'] must be 2-D (cells x archetypes); "
            f"got shape {X1.shape}"
        )
    n_archetypes = X1.shape[1]
    archetype_names = np.array(
        [f"A{i + 1}" for i in range(n_archetypes)], dtype=object
    )

    if labels is not None:
        if isinstance(labels, str):
            if labels not in adata.obs.columns:
                raise ValueError(f"Labels key '{labels}' not found in adata.obs.")
            label_vec = adata.obs[labels]
        else:
            label_vec = labels
        # The labels in sorted order; integers stay integers, also of a nullable column.
        codes, categories = _specificity_groups(label_vec)
        labeled = np.flatnonzero(codes)
        if labeled.size == 0:
            raise ValueError("No cell has a label: every value is missing or a negative integer.")
        # Cells without a label stay in the comparison and belong to no label.
        X2 = np.zeros((codes.shape[0], len(categories)), dtype=np.float64)
        X2[labeled, codes[labeled] - 1] = 1.0
        col_names = np.asarray(categories, dtype=object)
    else:
        if isinstance(scores, str):
            if scores not in adata.obsm:
                raise ValueError(f"Scores slot '{scores}' not found in adata.obsm.")
            X2 = np.asarray(adata.obsm[scores], dtype=np.float64)
            col_names = np.array(
                [f"S{i + 1}" for i in range(X2.shape[1])], dtype=object
            )
        else:
            X2 = np.asarray(scores, dtype=np.float64)
            if X2.ndim == 1:
                X2 = X2[:, None]
            col_names = np.array(
                [f"S{i + 1}" for i in range(X2.shape[1])], dtype=object
            )

    if X1.shape[0] != X2.shape[0]:
        raise ValueError(
            f"Row count mismatch: archetype matrix has {X1.shape[0]} rows, "
            f"annotation matrix has {X2.shape[0]}."
        )

    # Chatterjee's xi of each one-hot label or score column given each column of the
    # continuous membership H; "Z" is its z-score under independence. Seed 0: ties in H are
    # kept in cell order, not shuffled.
    xi_out = _core.xicor_matrix(X1, X2, True, 0, n_threads)
    z_pos = np.asarray(xi_out["Z"], dtype=np.float64)
    z_pos[z_pos < 0] = 0.0
    # Restore signed direction via classical Pearson correlation.
    corr = np.zeros_like(z_pos)
    # Vectorized column-wise Pearson correlation.
    X1c = X1 - X1.mean(axis=0, keepdims=True)
    X2c = X2 - X2.mean(axis=0, keepdims=True)
    X1_std = np.sqrt((X1c ** 2).sum(axis=0))
    X2_std = np.sqrt((X2c ** 2).sum(axis=0))
    denom = np.outer(X1_std, X2_std)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = (X1c.T @ X2c) / denom
    direction = np.sign(np.nan_to_num(corr, nan=0.0))
    archetype_enrichment = direction * z_pos
    archetype_enrichment = np.nan_to_num(
        archetype_enrichment, nan=0.0, posinf=0.0, neginf=0.0
    )

    confidence = np.max(archetype_enrichment, axis=1)
    annot_labels = _best_names(col_names, archetype_enrichment)

    return {
        "labels": annot_labels,
        "confidence": confidence,
        "enrichment": archetype_enrichment,
        "archetype_names": archetype_names,
    }


def _encode_markers(
    markers: dict[str, list[str]] | pd.DataFrame | np.ndarray,
    feature_set: np.ndarray,
) -> tuple[csr_matrix, list[str]]:
    """
    Encode marker genes into a sparse binary feature x celltype matrix.

    Uses first-match semantics: when *feature_set* contains duplicate labels,
    only the first occurrence of each label is marked (matching R behaviour).

    Parameters
    ----------
    markers : dict or DataFrame or ndarray
        Marker specification:
        - dict: keys are labels, values are lists of feature names
        - DataFrame: columns are labels, values are feature names
        - ndarray: numeric matrix (features x labels)
    feature_set : ndarray
        Array of feature names (length n_features).

    Returns
    -------
    tuple
        (X, label_names) where X is a sparse CSR binary matrix of shape
        (n_features, n_labels) and label_names is a list of label names.
    """
    n_features = len(feature_set)

    if isinstance(markers, np.ndarray):
        X = np.asarray(markers)
        if not np.isfinite(X).all():
            raise ValueError("'markers' contains non-numeric values")
        if X.ndim != 2:
            raise ValueError("'markers' must be a 2D array")
        if X.shape[0] != n_features:
            raise ValueError("Number of rows in 'markers' does not match number of features")
        X = csr_matrix((X != 0).astype(np.float32))
        label_names = [f"Label_{i}" for i in range(X.shape[1])]
    elif isinstance(markers, (pd.DataFrame, dict)):
        from .._feature_lookup import build_first_occurrence_lookup

        lookup = build_first_occurrence_lookup(feature_set)

        if isinstance(markers, pd.DataFrame):
            if markers.columns is None or markers.columns.isnull().any():
                raise ValueError("'markers' contains unnamed entries")
            if markers.columns.duplicated().any():
                raise ValueError("'markers' contains duplicated labels")
            label_names = markers.columns.tolist()
            marker_lists = [
                markers[col].dropna().astype(str).tolist() for col in label_names
            ]
        else:
            label_names = list(markers.keys())
            if any(name is None for name in label_names):
                raise ValueError("'markers' contains unnamed entries")
            if len(set(label_names)) != len(label_names):
                raise ValueError("'markers' contains duplicated labels")
            marker_lists = []
            for name in label_names:
                vals = markers[name]
                if isinstance(vals, (list, tuple, np.ndarray, pd.Series)):
                    values = [str(v) for v in vals if v is not None]
                else:
                    values = [str(vals)] if vals is not None else []
                marker_lists.append(values)

        rows: list = []
        cols: list = []
        negative: dict = {}  # in order of appearance
        for j, gene_list in enumerate(marker_lists):
            seen: set = set()
            for gene in gene_list:
                idx = lookup.get(gene)
                if idx is None and gene.endswith("+"):
                    idx = lookup.get(gene[:-1])
                elif idx is None and gene.endswith("-") and gene[:-1] in lookup:
                    negative[gene] = None
                if idx is not None and idx not in seen:
                    seen.add(idx)
                    rows.append(idx)
                    cols.append(j)
        if negative:
            warn(
                "Negative markers are not scored and were left out: " + ", ".join(negative),
                UserWarning,
            )

        n_labels = len(label_names)
        if rows:
            data = np.ones(len(rows), dtype=np.float32)
            X = csr_matrix(
                (data, (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))),
                shape=(n_features, n_labels),
            )
        else:
            X = csr_matrix((n_features, n_labels), dtype=np.float32)
    else:
        raise ValueError("'markers' must be one of: dict, DataFrame, or ndarray")

    if X.shape[1] == 0:
        raise ValueError("No markers provided")

    col_sums = np.asarray(X.sum(axis=0)).ravel()
    zero_cols = np.where(col_sums == 0)[0]
    if len(zero_cols) == X.shape[1]:
        raise ValueError("No markers in 'features_use'")
    if len(zero_cols) > 0:
        for idx in zero_cols:
            warn(
                f"Label '{label_names[idx]}' has no markers",
                UserWarning,
            )

    return X, label_names

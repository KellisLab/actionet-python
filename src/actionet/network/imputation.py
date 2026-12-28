"""Gene expression imputation utilities."""

from typing import Optional, Union, List, Literal
import numpy as np
import scipy.sparse as sp
from anndata import AnnData
import pandas as pd
from .. import _core
from .._progress import report_progress
from ..io.matrix_source import MatrixSource, read_columns
from ..io.lazy_transform import (
    LazyTransform,
    _validate_lazy_transform,
)
from ..decomposition import smooth_kernel

# Features diffused together. Diffusion holds about five dense arrays of this width.
_FEATURE_BATCH = 64


def _to_dense(X) -> np.ndarray:
    return np.asarray(X.toarray() if sp.issparse(X) else X, dtype=np.float64)


def _column_max(X) -> np.ndarray:
    top = X.max(axis=0)
    return np.asarray(top.toarray() if sp.issparse(top) else top, dtype=np.float64).ravel()


def _rescale(imputed: np.ndarray, original_max: np.ndarray) -> np.ndarray:
    """Give each imputed feature its original maximum and clip negative values, in place."""
    imputed_max = imputed.max(axis=0)
    imputed *= np.divide(original_max, imputed_max, out=np.ones_like(imputed_max), where=imputed_max > 0)
    return np.maximum(imputed, 0, out=imputed)


def impute_features(
    adata: AnnData,
    features: Union[str, List[str], np.ndarray],
    method: Literal["diffusion", "pca", "archetypes"] = "diffusion",
    features_use: Optional[str] = None,
    # --- network-diffusion params (method="diffusion" or "pca") ---
    network_key: str = "actionet",
    layer: Optional[str] = None,
    reduction_key: str = "action",
    alpha: float = 0.85,
    max_iter: int = 5,
    norm_method: Union[int, Literal["pagerank", "pagerank_sym"]] = "pagerank_sym",
    # --- archetype params (method="archetypes") ---
    archetype_profile_key: str = "archetype_feat_profile",
    archetype_matrix_key: str = "H_merged",
    # --- common ---
    n_threads: int = 0,
    backed_chunk_size: int = 8192,
    lazy_transform: Optional[LazyTransform] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Impute gene expression values for a set of features.

    Three imputation methods are available, selected via ``method``:

    - ``"diffusion"`` (default) — network diffusion over the ACTIONet
      cell-cell graph.  Smooths expression to reduce dropout noise.
    - ``"pca"`` — PCA-based smoothing via the ACTIONet kernel.  With a
      corrected reduction, the imputed values keep the correction.
    - ``"archetypes"`` — fast archetype interpolation: each cell's imputed
      expression is a weighted combination of per-archetype average profiles.
      Requires pre-computed profiles in ``adata.varm`` (see
      :func:`~actionet.annotation.compute_archetype_feature_specificity`).

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix with ACTIONet results.
    features : str, list of str or np.ndarray
        Name or names of the features to impute.
    method : {"diffusion", "pca", "archetypes"}, default ``"diffusion"``
        Imputation method.
    features_use : str, optional
        Column in ``adata.var`` to use for feature matching.  If ``None``,
        ``adata.var_names`` is used directly.
    network_key : str, default ``"actionet"``
        Key in ``adata.obsp`` containing the cell-cell network.
        Used by ``method="diffusion"`` and ``method="pca"``.
    layer : str, optional
        Layer of ``adata`` to use as the expression matrix.  If ``None``,
        ``adata.X`` is used.  Used by ``method="diffusion"`` and ``method="pca"``.
    reduction_key : str, default ``"action"``
        Key in ``adata.obsm`` containing the reduction.
        Used only by ``method="pca"``.
    alpha : float, default 0.85
        Diffusion parameter in [0, 1].  Higher values produce deeper smoothing.
        Used by ``method="diffusion"`` and ``method="pca"``.
    max_iter : int, default 5
        Number of diffusion iterations.
        Used by ``method="diffusion"`` and ``method="pca"``.
    norm_method : int or {"pagerank", "pagerank_sym"}, default ``"pagerank_sym"``
        Network normalization method.
        Used by ``method="diffusion"`` and ``method="pca"``.
    archetype_profile_key : str, default ``"archetype_feat_profile"``
        Key in ``adata.varm`` containing per-archetype average expression
        profiles (genes x archetypes).  Written by
        :func:`~actionet.annotation.compute_archetype_feature_specificity`
        with the default ``key_added="archetype"``.
        Used only by ``method="archetypes"``.
    archetype_matrix_key : str, default ``"H_merged"``
        Key in ``adata.obsm`` containing the cell-archetype membership matrix
        (cells x archetypes) used as imputation weights.
        Used only by ``method="archetypes"``.
    n_threads : int, default 0
        Number of threads for the C++ backend.  ``0`` lets the backend choose.
        Used by ``method="diffusion"`` and ``method="pca"``.
    backed_chunk_size : int, default 8192
        Number of rows per chunk when streaming a backed (HDF5-on-disk) AnnData.
        Ignored for in-memory objects.
        Used by ``method="diffusion"`` and ``method="pca"``.
    lazy_transform : LazyTransform, optional
        Pre-built lazy logcount transform for backed AnnData inputs.
        When provided, the backed operator applies per-row normalization and
        log scaling on-the-fly without requiring a persisted ``logcounts`` layer.
        Only valid when ``layer=None`` and the input is backed.
        Create with :func:`~actionet.lazy_transform.create_lazy_transform`.
        Used by ``method="diffusion"`` and ``method="pca"``.
    verbose : bool, default True
        Report the settings used through the ``actionet.progress`` logger.

    Returns
    -------
    imputed_expr : pd.DataFrame
        Imputed expression matrix (cells x features) with ``adata.obs_names``
        as the index and matched feature names as columns.  With
        ``method="diffusion"`` and ``method="pca"``, every feature keeps its
        original maximum.

    See Also
    --------
    actionet.annotation.compute_archetype_feature_specificity :
        Computes the per-archetype profiles required for ``method="archetypes"``.
    """
    if method not in ("diffusion", "pca", "archetypes"):
        raise ValueError(f"Invalid method '{method}'. Must be 'diffusion', 'pca' or 'archetypes'.")

    from .._feature_lookup import resolve_feature_space, resolve_requested_features
    space = resolve_feature_space(adata, features_use, context="impute_features")
    resolved = resolve_requested_features(features, space, context="impute_features")

    if len(resolved.matched_names) == 0:
        source_label = "adata.var_names" if features_use is None else f"adata.var['{features_use}']"
        raise ValueError(f"None of the specified features found in {source_label}")

    matched_features = resolved.matched_names
    feature_indices = resolved.matched_indices

    # ------------------------------------------------------------------
    # Archetype interpolation path — pure lookup + matmul, no expression
    # matrix access needed.
    # ------------------------------------------------------------------
    if method == "archetypes":
        if archetype_matrix_key not in adata.obsm:
            raise ValueError(
                f"Archetype matrix '{archetype_matrix_key}' not found in adata.obsm. "
                "Run run_action() first."
            )
        if archetype_profile_key not in adata.varm:
            raise ValueError(
                f"Archetype profiles '{archetype_profile_key}' not found in adata.varm. "
                "Run compute_archetype_feature_specificity(adata) first."
            )
        report_progress(
            f"impute_features: method=archetypes | "
            f"profile=varm['{archetype_profile_key}'] | "
            f"weights=obsm['{archetype_matrix_key}']",
            verbose,
        )
        feat_profiles = adata.varm[archetype_profile_key]  # genes x archetypes
        Z = feat_profiles[feature_indices, :]               # matched_features x archetypes
        H = adata.obsm[archetype_matrix_key]                # cells x archetypes
        imputed = H @ Z.T                                   # cells x matched_features
        np.maximum(imputed, 0, out=imputed)
        return pd.DataFrame(imputed, index=adata.obs_names, columns=matched_features, copy=False)

    # ------------------------------------------------------------------
    # Network-diffusion paths ("diffusion" and "pca")
    # ------------------------------------------------------------------
    from ..tools.anndata import norm_method_to_int, resolve_network
    norm_method_code = norm_method_to_int(norm_method)
    if not 0 <= alpha <= 1:
        raise ValueError(f"'alpha' must be in [0, 1], got {alpha}.")

    G = resolve_network(adata, network_key)

    report_progress(
        f"impute_features: method={method} | "
        f"alpha={alpha} | network=obsp['{network_key}']"
        + (f" | layer='{layer}'" if layer is not None else ""),
        verbose,
    )

    source = MatrixSource(adata, layer=layer)
    _validate_lazy_transform(lazy_transform, layer=layer, source=source)

    n_features = len(feature_indices)
    in_batches = n_features > _FEATURE_BATCH
    columns = read_columns(
        source,
        feature_indices,
        context="impute_features",
        chunk_size=backed_chunk_size,
        lazy_transform=lazy_transform,
        n_threads=n_threads,
        prefer_sparse=(in_batches or method == "pca") and source.is_sparse,
    )

    if method == "pca":
        original_max = _column_max(columns)
        del columns
        smooth_out = smooth_kernel(
            adata,
            network_key=network_key,
            reduction_key=reduction_key,
            alpha=alpha,
            max_iter=max_iter,
            norm_method=norm_method_code,
            n_threads=n_threads,
            return_raw=True,
        )
        W = smooth_out["SVD_out"]["u"][feature_indices, :]
        imputed = _rescale((W @ smooth_out["H"].T).T, original_max)
    else:
        if in_batches:
            imputed = np.empty((adata.n_obs, n_features))
            if sp.issparse(columns):
                columns = columns.tocsc()
        for start in range(0, n_features, _FEATURE_BATCH):
            batch = slice(start, start + _FEATURE_BATCH)
            X0 = _to_dense(columns[:, batch])  # cells x features
            block = _rescale(
                _core.compute_network_diffusion(G, X0, alpha, max_iter, n_threads, True, norm_method_code, 1e-8),
                X0.max(axis=0),
            )
            if in_batches:
                imputed[:, batch] = block
            else:
                imputed = block

    return pd.DataFrame(imputed, index=adata.obs_names, columns=matched_features, copy=False)

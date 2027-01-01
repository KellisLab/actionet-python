"""Imputation of feature expression from the cell network or the archetypes."""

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
    """Impute the expression of features from the cell network or the archetypes.

    Each cell gets an estimate of its expression from similar cells, which fills in dropouts.
    `method` chooses the estimate:

    - `"diffusion"`: the expression is diffused over the cell network, as by
      [`compute_network_diffusion`][actionet.compute_network_diffusion].
    - `"pca"`: the features are rebuilt from the reduction `reduction_key` after its cell
      factors are smoothed over the network, as by [`smooth_kernel`][actionet.smooth_kernel];
      a batch or basal correction of the reduction is kept.
    - `"archetypes"`: each cell gets the average of the archetype profiles, weighted by its
      memberships. It reads neither the network nor the expression matrix.

    With `"diffusion"` and `"pca"`, each imputed feature is scaled to the maximum of the feature
    in the matrix. Negative values are set to 0. Nothing is written into `adata`.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    features : str or list of str or numpy.ndarray
        Names of the features to impute.
    method : str
        One of `"diffusion"`, `"pca"` or `"archetypes"`.
        Imputation method (see above).
    features_use : str or None
        Column of `adata.var` with the names that `features` refers to. `None` uses
        `adata.var_names`.
    network_key : str
        Key of the cell network in `adata.obsp`, from [`build_network`][actionet.build_network].
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]). `"pca"` reads only the maximum
        of each feature from it.
    reduction_key : str
        `"pca"` only: key of the reduction in `adata.obsm`, from
        [`reduce_kernel`][actionet.reduce_kernel] or a correction.
    alpha : float
        Damping factor of the diffusion, in [0, 1]; larger values smooth more.
    max_iter : int
        Largest number of diffusion steps after the first; diffusion stops earlier once a step
        changes the values by less than `1e-8`.
    norm_method : str or int
        Normalization of the network: `"pagerank"` (`0`) by column sums, `1` by row sums, and
        `"pagerank_sym"` (`2`) by the square roots of both.
    archetype_profile_key : str
        `"archetypes"` only: key of the archetype profiles in `adata.varm`, genes x archetypes, as
        [`compute_archetype_feature_specificity`][actionet.compute_archetype_feature_specificity]
        writes them. Its archetypes must be those of `archetype_matrix_key`.
    archetype_matrix_key : str
        `"archetypes"` only: key of the memberships of the cells in the archetypes in
        `adata.obsm`, cells x archetypes, from [`run_action`][actionet.run_action].
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
    backed_chunk_size : int
        Largest number of rows (columns of a CSC file) in a block read from a backed file.
    lazy_transform : LazyTransform or None
        Normalization of a backed `X` as it is read, from
        [`create_lazy_transform`][actionet.create_lazy_transform]; not for layers or in-memory data.
        Ignored by `"archetypes"`.
    verbose : bool
        Print progress messages.

    Returns
    -------
    pandas.DataFrame
        The imputed expression, cells x features, with `adata.obs_names` as index and the
        features found as columns, in the order requested.

    Raises
    ------
    ValueError
        If none of `features` is found, or `adata.var` has no `features_use`; if a key that the
        method needs is missing; for an unknown `method` or `norm_method`, or an `alpha` outside
        [0, 1].
    KeyError
        If `layer` is not in `adata.layers`.
    actionet.io.BackedFileLockError
        If another process holds the backed file.

    Warns
    -----
    UserWarning
        If some of `features` are not found, or a name occurs more than once in
        `adata.var_names` (or `features_use`); the first occurrence is used.

    See Also
    --------
    - [`compute_network_diffusion`][actionet.compute_network_diffusion]: Diffuse any scores over the
      network.
    - [`smooth_kernel`][actionet.smooth_kernel]: Smooth the reduction, as `"pca"` does.
    - [`compute_archetype_feature_specificity`][actionet.compute_archetype_feature_specificity]:
      Compute the archetype profiles of `"archetypes"`.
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
    # matrix access needed. layer, lazy_transform and the backed options are
    # not read (and not validated) here.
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

"""Feature specificity of groups of cells and of archetypes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from .. import _core
from ..io.chunking import validate_chunk_size
from ..io.lazy_transform import (
    LazyTransform,
    _validate_lazy_transform,
)
from ..io.matrix_source import MatrixSource
from ..io.operator import open_backed_operator_for
from ..io.persist import persist_updates
from ..tools.anndata import anndata_to_matrix, label_array, require_copyable, unlabeled_mask


def _run_specificity_backed(
    source: MatrixSource,
    *,
    context: str,
    chunk_size: int,
    n_threads: int,
    lazy_transform: LazyTransform | None,
    verbose: bool,
    H: np.ndarray | None = None,
    labels_int: np.ndarray | None = None,
) -> dict:
    """Specificity over the file of ``source``: for a membership matrix ``H``, or for labels.

    ``context`` is the public function that errors name, such as the refusal of a backed view.
    """
    with open_backed_operator_for(
        source.adata,
        layer=source.layer,
        context=context,
        backed_chunk_size=chunk_size,
        lazy_transform=lazy_transform,
        n_threads=n_threads,
    ) as op:
        if source.is_sparse:
            if H is not None:
                return _core.archetype_feature_specificity_backed_operator(op, H, n_threads, verbose)
            return _core.compute_feature_specificity_backed_operator(op, labels_int, n_threads, verbose)
        if H is not None:
            result = _core.archetype_feature_specificity_backed_dense_operator(op, H, n_threads, verbose)
            return {key: result[key] for key in ("archetypes", "upper_significance", "lower_significance")}
        return _core.compute_feature_specificity_backed_dense_operator(op, labels_int, n_threads, verbose)


def _plain_values(values) -> np.ndarray:
    """``values`` (no missing ones) as numpy; a nullable integer dtype gives integers, not floats."""
    dtype = values.dtype
    if pd.api.types.is_extension_array_dtype(dtype) and pd.api.types.is_numeric_dtype(dtype):
        return values.to_numpy(dtype=dtype.numpy_dtype)
    return values.to_numpy()


def _specificity_groups(labels) -> tuple[np.ndarray, np.ndarray]:
    """The group of each cell, 1-based with ``0`` for no label, and the names of the groups.

    Missing values and negative integers are no label (``unlabeled_mask``). The groups are the
    other labels in sorted order, whatever the order of the categories of a categorical, and
    their names keep the labels' type: integers stay integers. A pandas object is read as it is,
    because numpy turns nullable integers with missing values into floats.
    """
    if isinstance(labels, (pd.Series, pd.Index)):
        series = pd.Series(labels.array)
    elif isinstance(labels, pd.api.extensions.ExtensionArray):
        series = pd.Series(labels)
    else:
        series = pd.Series(label_array(labels).reshape(-1))

    labeled = ~unlabeled_mask(series)
    if isinstance(series.dtype, pd.CategoricalDtype):
        values = _plain_values(series.cat.categories)[series.cat.codes.to_numpy()[labeled]]
    else:
        values = _plain_values(series[labeled])
    groups = pd.Categorical(values)
    codes = np.zeros(len(series), dtype=np.int32)
    codes[labeled] = groups.codes.astype(np.int32) + 1
    return codes, _plain_values(groups.categories)


def _encode_labels_for_specificity(labels_arr, n_obs: int) -> np.ndarray:
    """The 1-based int32 group of each cell for the core, ``0`` for no label (see above)."""
    codes, _ = _specificity_groups(labels_arr)
    if codes.shape[0] != n_obs:
        raise ValueError(
            f"labels length ({codes.shape[0]}) does not match number of observations ({n_obs})"
        )
    return codes


def _validate_archetype_membership(H: np.ndarray, n_obs: int) -> np.ndarray:
    """Validate and normalize an archetype membership matrix (cells x k)."""
    H = np.ascontiguousarray(H, dtype=np.float64)
    if H.ndim != 2:
        raise ValueError(f"Archetype matrix must be 2D (n_obs, k); got ndim={H.ndim}")
    if H.shape[0] != n_obs:
        raise ValueError(
            f"Archetype matrix row count ({H.shape[0]}) must equal n_obs ({n_obs})"
        )
    if H.shape[1] == 0:
        raise ValueError("Archetype matrix must contain at least one archetype column")
    return H


def _cluster_names_for_specificity_labels(labels_arr) -> np.ndarray:
    """Return cluster names in the same column order as specificity outputs."""
    return _specificity_groups(labels_arr)[1]


def compute_feature_specificity(
    adata: AnnData,
    labels: str | np.ndarray,
    layer: str | None = None,
    n_threads: int = 0,
    key_added: str = "specificity",
    inplace: bool = True,
    backed_chunk_size: int = 8192,
    return_raw: bool = False,
    lazy_transform: LazyTransform | None = None,
    verbose: bool = True,
) -> AnnData | dict | None:
    """Score how specifically each gene is expressed in each group of cells.

    Each gene gets two scores per group, `-log10` p-values from a Bernstein bound: the upper
    score for expression in the group above what the gene's expression in all cells predicts,
    the lower score for expression below it.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    labels : str or array_like
        Group of each cell: a column of `adata.obs`, or an array of length `n_obs`. Missing
        values and negative integers mark cells that belong to no group; these still count
        among all cells.
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]).
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
    key_added : str
        Key of the results (see Returns).
    inplace : bool
        Write the results into `adata`. If `False`, write them into a copy and return it; not
        available for a backed `adata`. Ignored with `return_raw=True`.
    backed_chunk_size : int
        Largest number of rows (columns of a CSC file) in a block read from a backed file.
        `8192` by default.
    return_raw : bool
        Return the results as a dict instead of writing them into `adata` (see Returns).
    lazy_transform : LazyTransform or None
        Normalization of a backed `X` as it is read, from
        [`create_lazy_transform`][actionet.create_lazy_transform]; not for layers or in-memory data.
    verbose : bool
        Print progress messages.

    Returns
    -------
    AnnData or dict or None
        A copy with the results if `inplace=False`, otherwise `None`. Results are written to:

        - `adata.varm[f"{key_added}_profile"]`: the mean expression of each gene in each
          group, genes x groups.
        - `adata.varm[f"{key_added}_upper"]`, `adata.varm[f"{key_added}_lower"]`: the upper
          and lower scores, genes x groups.

        The columns are the groups in the sorted order of their labels; the order of the
        categories of a categorical column is not used. For a backed `adata` the results are
        also saved to its file, unless [`set_auto_persist`][actionet.set_auto_persist] is off.
        With `return_raw=True`, `adata` is not changed, and a dict is returned with the same
        arrays as `"average_profile"`, `"upper_significance"` and `"lower_significance"`.

    Raises
    ------
    ValueError
        If `labels` is not a column of `adata.obs` or does not have a label per cell; if
        `adata` is a view of a backed object, or a backed `adata` was opened read-only (the
        latter not with `return_raw=True`); if `inplace=False` for a backed `adata` (not with
        `return_raw=True`); if `layer` is not in `adata.layers`.
    actionet.io.BackedFileLockError
        If another process holds the backed file.

    See Also
    --------
    - [`find_markers`][actionet.find_markers]: Rank the marker genes of each group.
    - [`compute_archetype_feature_specificity`][actionet.compute_archetype_feature_specificity]: The
      same scores for archetypes.
    - [`annotate_clusters`][actionet.annotate_clusters]: Assign cell types to the groups from these
      scores.

    Notes
    -----
    The scores are defined for values of at least 0. A dense matrix whose minimum is not 0 is
    scored as the matrix minus its minimum, and so is a sparse matrix with negative values,
    except that only its stored values are shifted: zeros that are not stored stay 0. The
    profiles are those of the shifted matrix, and a sparse and a dense copy of one matrix with
    negative values give different results.

    Examples
    --------
    >>> import actionet as an
    >>> an.compute_feature_specificity(adata, labels="leiden")
    >>> adata.varm["specificity_upper"].shape  # genes x clusters
    """
    require_copyable(adata, inplace, "compute_feature_specificity", return_raw=return_raw)

    backed_chunk_size = validate_chunk_size(backed_chunk_size, name="backed_chunk_size")
    source = MatrixSource(adata, layer=layer)
    _validate_lazy_transform(lazy_transform, layer=layer, source=source)

    if isinstance(labels, str):
        if labels not in adata.obs:
            raise ValueError(f"Labels '{labels}' not found in adata.obs.")
        labels = adata.obs[labels]

    labels_int = _encode_labels_for_specificity(labels, n_obs=source.n_obs)

    if source.reads_file:
        result = _run_specificity_backed(
            source,
            context="compute_feature_specificity",
            chunk_size=backed_chunk_size,
            n_threads=n_threads,
            lazy_transform=lazy_transform,
            verbose=verbose,
            labels_int=labels_int,
        )
    else:
        S = anndata_to_matrix(adata, layer=layer)  # cells x genes, native
        if sp.issparse(S):
            result = _core.compute_feature_specificity_sparse(S, labels_int, n_threads, verbose)
        else:
            result = _core.compute_feature_specificity_dense(S, labels_int, n_threads, verbose)

    if return_raw:
        return result

    if not inplace:
        adata = adata.copy()

    persist_updates(
        adata,
        varm={
            f"{key_added}_profile": result["average_profile"],
            f"{key_added}_upper": result["upper_significance"],
            f"{key_added}_lower": result["lower_significance"],
        },
    )
    if not inplace:
        return adata
    return None


def compute_archetype_feature_specificity(
    adata: AnnData,
    archetype_key: str | np.ndarray = "archetype_footprint",
    layer: str | None = None,
    n_threads: int = 0,
    key_added: str = "archetype",
    inplace: bool = True,
    backed_chunk_size: int = 8192,
    return_raw: bool = False,
    lazy_transform: LazyTransform | None = None,
    verbose: bool = True,
) -> AnnData | dict | None:
    """Score how specifically each gene is expressed in each archetype.

    The scores of [`compute_feature_specificity`][actionet.compute_feature_specificity], with
    each group replaced by an archetype and the membership of a cell in the group by its
    membership in the archetype.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    archetype_key : str or numpy.ndarray
        Membership of the cells in the archetypes, cells x archetypes: a key of `adata.obsm`
        or the matrix. The default is the smoothed membership written by
        [`run_actionet`][actionet.run_actionet].
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]).
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
    key_added : str
        Key of the results (see Returns).
    inplace : bool
        Write the results into `adata`. If `False`, write them into a copy and return it; not
        available for a backed `adata`. Ignored with `return_raw=True`.
    backed_chunk_size : int
        Largest number of rows (columns of a CSC file) in a block read from a backed file.
        `8192` by default.
    return_raw : bool
        Return the results as a dict instead of writing them into `adata` (see Returns).
    lazy_transform : LazyTransform or None
        Normalization of a backed `X` as it is read, from
        [`create_lazy_transform`][actionet.create_lazy_transform]; not for layers or in-memory data.
    verbose : bool
        Print progress messages.

    Returns
    -------
    AnnData or dict or None
        A copy with the results if `inplace=False`, otherwise `None`. Results are written to:

        - `adata.varm[f"{key_added}_feat_profile"]`: the mean expression of each gene,
          weighted by the membership in each archetype, genes x archetypes.
        - `adata.varm[f"{key_added}_feat_specificity_upper"]`,
          `adata.varm[f"{key_added}_feat_specificity_lower"]`: the upper and lower scores,
          genes x archetypes.

        For a backed `adata` the results are also saved to its file, unless
        [`set_auto_persist`][actionet.set_auto_persist] is off. With `return_raw=True`,
        `adata` is not changed, and a dict is returned with the same arrays as
        `"archetypes"`, `"upper_significance"` and `"lower_significance"`.

    Raises
    ------
    ValueError
        If `archetype_key` is not in `adata.obsm`, or the matrix does not have a row per cell; if
        `adata` is a view of a backed object, or a backed `adata` was opened read-only (the
        latter not with `return_raw=True`); if `inplace=False` for a backed `adata` (not with
        `return_raw=True`); if `layer` is not in `adata.layers`.
    actionet.io.BackedFileLockError
        If another process holds the backed file.

    See Also
    --------
    - [`compute_feature_specificity`][actionet.compute_feature_specificity]: The same scores for
      groups of cells.
    - [`annotate_archetypes`][actionet.annotate_archetypes]: Assign cell types to the archetypes
      from these scores.

    Notes
    -----
    Matrices with negative values are scored as in
    [`compute_feature_specificity`][actionet.compute_feature_specificity] (see its Notes).
    """
    require_copyable(adata, inplace, "compute_archetype_feature_specificity", return_raw=return_raw)

    backed_chunk_size = validate_chunk_size(backed_chunk_size, name="backed_chunk_size")
    source = MatrixSource(adata, layer=layer)
    _validate_lazy_transform(lazy_transform, layer=layer, source=source)

    if isinstance(archetype_key, str):
        if archetype_key not in adata.obsm:
            raise ValueError(f"Archetype matrix '{archetype_key}' not found in adata.obsm.")
        H = adata.obsm[archetype_key]
    else:
        H = np.asarray(archetype_key)

    H = _validate_archetype_membership(H, n_obs=source.n_obs)

    if source.reads_file:
        result = _run_specificity_backed(
            source,
            context="compute_archetype_feature_specificity",
            chunk_size=backed_chunk_size,
            n_threads=n_threads,
            lazy_transform=lazy_transform,
            verbose=verbose,
            H=H,
        )
    else:
        S = anndata_to_matrix(adata, layer=layer)  # cells x genes, native
        if sp.issparse(S):
            result = _core.archetype_feature_specificity_sparse(S, H, n_threads, verbose)
        else:
            result = _core.archetype_feature_specificity_dense(S, H, n_threads, verbose)

    if return_raw:
        return result

    if not inplace:
        adata = adata.copy()

    persist_updates(
        adata,
        varm={
            f"{key_added}_feat_profile": result["archetypes"],
            f"{key_added}_feat_specificity_upper": result["upper_significance"],
            f"{key_added}_feat_specificity_lower": result["lower_significance"],
        },
    )

    if not inplace:
        return adata
    return None


__all__ = [
    "compute_archetype_feature_specificity",
    "compute_feature_specificity",
]

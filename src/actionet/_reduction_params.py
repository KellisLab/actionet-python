"""The ``adata.uns`` record of a reduction's parameters.

``reduce_kernel`` and the corrections store ``sigma``, the layer and the solver
settings in ``uns[f"{key}_reduction_params"]``. Earlier versions, and
``actionet-r``, use ``uns[f"{key}_params"]``; for the default key that slot,
``uns["action_params"]``, now holds the parameters of ``run_action``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

from anndata import AnnData


def reduction_params_key(key: str) -> str:
    """Name of the ``uns`` slot with the parameters of reduction *key*."""
    return f"{key}_reduction_params"


def legacy_reduction_params(adata: AnnData, key: str) -> Optional[Mapping[str, Any]]:
    """The record of reduction *key* under its old name, or None.

    Only a mapping with ``sigma`` is a reduction record: the old name is also
    where ``run_action`` stores its own parameters.
    """
    params = adata.uns.get(f"{key}_params")
    if isinstance(params, Mapping) and "sigma" in params:
        return params
    return None


def migrated_reduction_params(adata: AnnData, key: str) -> dict[str, Mapping[str, Any]]:
    """``uns`` update that saves an old record of reduction *key* under its new name.

    Empty when there is no old record or the new slot is already set. A function
    that overwrites ``uns[f"{key}_params"]`` must persist this update together
    with its own record, or ``sigma`` is lost.
    """
    params = legacy_reduction_params(adata, key)
    params_key = reduction_params_key(key)
    if params is None or params_key in adata.uns:
        return {}
    return {params_key: params}


def load_reduction_params(adata: AnnData, key: str) -> Mapping[str, Any]:
    """Parameters of reduction *key*, falling back to the old slot name.

    Raises
    ------
    ValueError
        If neither slot holds a reduction record.
    """
    params_key = reduction_params_key(key)
    if params_key in adata.uns:
        return adata.uns[params_key]
    params = legacy_reduction_params(adata, key)
    if params is None:
        raise ValueError(f"Parameters '{params_key}' not found. Run reduce_kernel first.")
    return params

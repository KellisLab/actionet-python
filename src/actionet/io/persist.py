"""Store results on an AnnData object and, if it is backed, in its file.

Every function of the package stores its results through one call::

    persist_updates(adata, obsm={"key": array}, uns={"key": value})

It assigns them to the object. For a backed object it then writes the file again as the
object is now (:func:`actionet.io.rewrite.run_rewrite`): edits and deletions that the
user made in between are part of it.

With :func:`set_auto_persist` off, only the object changes. The file follows with
:func:`actionet.io.checkpoint.checkpoint_backed`, or with the next operation that rewrites
it (normalization, decompression, subsets).
"""

from __future__ import annotations

import weakref
from collections.abc import Mapping, MutableMapping
from typing import Any

from anndata import AnnData

from .anndata_io import _validate_results
from .backed_adapter import BackedAnnDataAdapter
from .object_writer import coerce_nullable_strings_for_write  # noqa: F401 (public here)
from .rewrite import run_rewrite

#: Ids of the objects for which auto-persist is off. The setting belongs to the object, not to its data.
_auto_persist_off: set[int] = set()


def is_backed_adata(adata: AnnData) -> bool:
    """Return True when AnnData is backed and has a filename."""
    return bool(getattr(adata, "isbacked", False) and getattr(adata, "filename", None))


def _real_layer_keys(adata: AnnData) -> list:
    """Return real layer keys, filtering out the anndata >= 0.13 None alias for X."""
    if is_backed_adata(adata):
        return BackedAnnDataAdapter(adata).real_layer_keys()
    return [k for k in adata.layers.keys() if k is not None]


def set_auto_persist(adata: AnnData, enabled: bool = True) -> None:
    """Turn on or off the saving of results to the file of a backed `adata`.

    When it is on (the default), every function that stores results in a backed `adata` also
    writes them to its file. When it is off, results are kept in the object only. The file gets
    them with [`checkpoint_backed`][actionet.checkpoint_backed], or with the next operation that
    rewrites it (such as [`normalize_anndata`][actionet.normalize_anndata], or a subset that does
    not keep every cell and gene in order), which saves the whole object. With several results
    to store, one save at the end takes less time
    ([what a rewrite stores][what-a-backed-file-contains-after-a-rewrite]).

    The setting belongs to the object, in this session: it is not stored in the file, and a copy
    or a newly opened object starts with it on. In-memory objects are not affected.

    Parameters
    ----------
    adata : AnnData
        The backed object itself: a view has the setting of its parent.
    enabled : bool
        Save results to the file as they are computed.

    Raises
    ------
    ValueError
        If `adata` is a view of a backed object.

    See Also
    --------
    - [`get_auto_persist`][actionet.get_auto_persist]: The current setting.
    - [`checkpoint_backed`][actionet.checkpoint_backed]: Save a backed object to its file.

    Examples
    --------
    >>> import actionet as an
    >>> an.set_auto_persist(adata, False)
    >>> an.reduce_kernel(adata, n_components=30)
    >>> an.run_action(adata)
    >>> an.checkpoint_backed(adata)  # one save for both results
    """
    if adata.is_view and is_backed_adata(adata):
        raise ValueError(
            "set_auto_persist needs the backed object itself: a view has the setting of its parent."
        )
    if enabled:
        _auto_persist_off.discard(id(adata))
    elif id(adata) not in _auto_persist_off:
        _auto_persist_off.add(id(adata))
        weakref.finalize(adata, _auto_persist_off.discard, id(adata))


def get_auto_persist(adata: AnnData) -> bool:
    """Return whether results stored in a backed `adata` are also saved to its file.

    Parameters
    ----------
    adata : AnnData
        The object. A view has the setting of its parent.

    Returns
    -------
    bool
        `False` if [`set_auto_persist`][actionet.set_auto_persist] turned saving off for this
        object, `True` otherwise.
    """
    if adata.is_view:
        adata = adata._adata_ref
    return id(adata) not in _auto_persist_off


def is_writable_backed(adata: AnnData) -> bool:
    """Return True when *adata* is backed and its file allows writes.

    Detects files opened in a mode containing ``"+"`` (e.g. ``"r+"``), which
    is the mode AnnData uses for writable backed access. Returns ``False``
    for in-memory AnnData or for files opened read-only.
    """
    if not bool(getattr(adata, "isbacked", False) and getattr(adata, "filename", None)):
        return False
    try:
        return BackedAnnDataAdapter(adata).writable
    except Exception:
        return False


def _ensure_backed_writable(adata: AnnData) -> None:
    """Raise if backed AnnData appears to be read-only."""
    if not is_backed_adata(adata):
        return

    if not BackedAnnDataAdapter(adata).writable:
        raise ValueError(
            "Backed AnnData was opened read-only (mode='r'). "
            "Re-open with backed='r+' to persist updates."
        )


def _as_mapping(values: Mapping[str, Any] | None) -> dict[str, Any]:
    return {} if values is None else dict(values)


def _assign_mapping(
    target: MutableMapping[str, Any],
    values: Mapping[str, Any],
    *,
    tolerate_errors: bool,
) -> None:
    for key, value in values.items():
        try:
            target[key] = value
        except Exception:
            if not tolerate_errors:
                raise


def apply_inmemory_updates(
    adata: AnnData,
    *,
    obs: Mapping[str, Any] | None = None,
    var: Mapping[str, Any] | None = None,
    obsm: Mapping[str, Any] | None = None,
    varm: Mapping[str, Any] | None = None,
    obsp: Mapping[str, Any] | None = None,
    varp: Mapping[str, Any] | None = None,
    layers: Mapping[str, Any] | None = None,
    uns: Mapping[str, Any] | None = None,
    tolerate_errors: bool | None = None,
) -> None:
    """Assign values to the in-memory AnnData object only (no disk write).

    This is the first half of the persist workflow.  Use
    :func:`persist_updates` instead when the caller also needs disk
    persistence for backed objects.

    Parameters
    ----------
    adata : AnnData
        Target object.
    obs, var : dict, optional
        Column name -> 1-D array-like mappings for ``adata.obs`` / ``adata.var``.
    obsm, varm, obsp, varp, layers, uns : dict, optional
        Key -> value mappings for the corresponding AnnData slots.
    tolerate_errors : bool or None
        If ``True``, silently skip assignments that raise.  ``None``
        (default) auto-enables tolerance for backed AnnData where some
        assignments may be unsupported.
    """
    if tolerate_errors is None:
        tolerate_errors = is_backed_adata(adata)

    obs = _as_mapping(obs)
    var = _as_mapping(var)
    obsm = _as_mapping(obsm)
    varm = _as_mapping(varm)
    obsp = _as_mapping(obsp)
    varp = _as_mapping(varp)
    layers = _as_mapping(layers)
    uns = _as_mapping(uns)

    for key, value in obs.items():
        try:
            adata.obs[key] = value
        except Exception:
            if not tolerate_errors:
                raise

    for key, value in var.items():
        try:
            adata.var[key] = value
        except Exception:
            if not tolerate_errors:
                raise

    _assign_mapping(adata.obsm, obsm, tolerate_errors=tolerate_errors)
    _assign_mapping(adata.varm, varm, tolerate_errors=tolerate_errors)
    _assign_mapping(adata.obsp, obsp, tolerate_errors=tolerate_errors)
    _assign_mapping(adata.varp, varp, tolerate_errors=tolerate_errors)
    _assign_mapping(adata.layers, layers, tolerate_errors=tolerate_errors)
    _assign_mapping(adata.uns, uns, tolerate_errors=tolerate_errors)


def persist_updates(
    adata: AnnData,
    *,
    obs: Mapping[str, Any] | None = None,
    var: Mapping[str, Any] | None = None,
    obsm: Mapping[str, Any] | None = None,
    varm: Mapping[str, Any] | None = None,
    obsp: Mapping[str, Any] | None = None,
    varp: Mapping[str, Any] | None = None,
    layers: Mapping[str, Any] | None = None,
    uns: Mapping[str, Any] | None = None,
    validate: bool = False,
    verbose: bool = False,
) -> None:
    """Apply updates in-memory and, for backed AnnData, write the file.

    This is the primary entry point used by all public API functions to
    store computed results.  For in-memory objects it is equivalent to
    :func:`apply_inmemory_updates`.  For backed objects it then writes the
    whole object to its file (unless :func:`set_auto_persist` is off).

    Parameters
    ----------
    adata : AnnData
        Target object.
    obs, var, obsm, varm, obsp, varp, layers, uns : dict, optional
        Mappings of keys to values for each AnnData slot.
    validate : bool
        Check the shapes and values of the updates before writing (backed only).
    verbose : bool
        Print progress messages during disk writes (backed only).
    """
    updates = {
        "obs": _as_mapping(obs),
        "var": _as_mapping(var),
        "obsm": _as_mapping(obsm),
        "varm": _as_mapping(varm),
        "obsp": _as_mapping(obsp),
        "varp": _as_mapping(varp),
        "layers": _as_mapping(layers),
        "uns": _as_mapping(uns),
    }
    # An update that the object refuses must raise: the file is written from the object.
    apply_inmemory_updates(adata, **updates, tolerate_errors=False)
    if not is_backed_adata(adata) or not get_auto_persist(adata):
        return

    _ensure_backed_writable(adata)
    if not any(updates.values()):
        return
    if validate:
        slots = {"obs": "obs_columns", "var": "var_columns"}
        _validate_results(
            str(adata.filename), {slots.get(slot, f"{slot}_keys"): values for slot, values in updates.items()}, verbose
        )
    if verbose:
        print(f"[INFO] Writing results to {adata.filename}")
    run_rewrite(adata)

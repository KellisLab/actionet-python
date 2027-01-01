"""The error for a key that an `AnnData` does not have."""

from collections.abc import Iterable


def missing_key(kind: str, key, where: str, available: Iterable) -> ValueError:
    """The `ValueError` for a missing layer or column: names it and lists the keys there are."""
    names = [str(name) for name in available if name is not None]  # anndata 0.13: X is layers[None]
    listed = ", ".join(repr(name) for name in names[:20]) + (", ..." if len(names) > 20 else "")
    return ValueError(f"{kind} '{key}' not found in {where}. Available: {listed or 'none'}.")

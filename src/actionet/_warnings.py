"""Warnings that point at the user's code."""

import contextlib
import os
import warnings

# Frames that are not the user's: this package, and the `with` blocks of its context managers.
_INTERNAL = (os.path.dirname(os.path.abspath(__file__)) + os.sep, contextlib.__file__)


def warn(message: str, category: type[Warning] = UserWarning) -> None:
    """`warnings.warn`, attributed to the line that called into actionet, however deep this is."""
    warnings.warn(message, category, skip_file_prefixes=_INTERNAL)

"""Suite-wide pytest hooks.

Shared fixtures for backed tests live in ``tests/backed/conftest.py``; this
file only holds hooks that apply to the whole suite.
"""

import signal

import pytest


def _has_uwot() -> bool:
    from actionet import _core

    return hasattr(_core, "layout_network")


def pytest_collection_modifyitems(config, items):
    """Skip `requires_uwot` tests in builds without the uwot layout (LIBACTIONET_WITH_UWOT=OFF)."""
    if _has_uwot():
        return
    skip = pytest.mark.skip(reason="the uwot layout is not in this build (LIBACTIONET_WITH_UWOT=OFF)")
    for item in items:
        if "requires_uwot" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def sigint_handler():
    """Python's own SIGINT handler, for tests that simulate Ctrl-C.

    A process started with SIGINT ignored, as by ``nohup ... &`` in a script, keeps
    ignoring it. ``_thread.interrupt_main`` then does nothing, and the call under
    test runs to its end, which can take hours.
    """
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, previous)

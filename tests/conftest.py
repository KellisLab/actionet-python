"""Suite-wide pytest hooks.

Shared fixtures for backed tests live in ``tests/backed/conftest.py``; this
file only holds hooks that apply to the whole suite.
"""

import signal

import pytest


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

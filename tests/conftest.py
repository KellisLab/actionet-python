"""Suite-wide pytest hooks.

Shared fixtures for backed tests live in ``tests/backed/conftest.py``; this
file only holds hooks that apply to the whole suite.
"""

import os
import signal

import pytest

_ENGINE_ENV = "ACTIONET_BACKED_IO_ENGINE"
_NATIVE_GAP_PLAN = "plans/core_cleanup/P9_backed_subset_read_persist.md"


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


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "native_gap(what): known native backed-I/O capability gap; the test is a "
        f"strict xfail (raises NativeCapabilityError) when {_ENGINE_ENV}=native "
        "and runs normally under every other engine",
    )
    config.addinivalue_line(
        "markers",
        "python_engine_gap(what): known Python backed-I/O engine limitation (D13 / P9.9); "
        f"the test is a strict xfail when {_ENGINE_ENV}=python and runs normally under "
        "default and native engines",
    )


def pytest_collection_modifyitems(config, items):
    engine = os.environ.get(_ENGINE_ENV, "").strip().lower()
    if engine == "native":
        from actionet.io.native_h5ad import NativeCapabilityError

        for item in items:
            marker = item.get_closest_marker("native_gap")
            if marker is None:
                continue
            what = marker.args[0] if marker.args else marker.kwargs.get("what", "")
            if not what:
                raise pytest.UsageError(
                    f"{item.nodeid}: native_gap marker needs a description of the gap"
                )
            item.add_marker(
                pytest.mark.xfail(
                    reason=f"native capability gap: {what}; see {_NATIVE_GAP_PLAN}",
                    raises=NativeCapabilityError,
                    strict=True,
                )
            )
    elif engine == "python":
        for item in items:
            marker = item.get_closest_marker("python_engine_gap")
            if marker is None:
                continue
            what = marker.args[0] if marker.args else marker.kwargs.get("what", "")
            if not what:
                raise pytest.UsageError(
                    f"{item.nodeid}: python_engine_gap marker needs a description of the gap"
                )
            raises = marker.kwargs.get("raises", (AssertionError, TypeError))
            item.add_marker(
                pytest.mark.xfail(
                    reason=f"Python backed-I/O engine limitation (D13 / P9.9): {what}; see {_NATIVE_GAP_PLAN}",
                    raises=raises,
                    strict=True,
                )
            )

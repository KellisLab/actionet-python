"""Runtime OpenMP thread limits must reach libactionet's thread-count helper."""

import pytest

threadpoolctl = pytest.importorskip("threadpoolctl")

from actionet import _core  # noqa: E402


def test_get_max_threads_honors_threadpool_limits():
    before = _core.get_max_threads()
    assert before >= 1

    with threadpoolctl.threadpool_limits(2, user_api="openmp"):
        assert _core.get_max_threads() == 2

    assert _core.get_max_threads() == before

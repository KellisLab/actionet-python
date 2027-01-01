"""Unit tests for lock-safe backed-operator opener.

Covers the handle release and restore around the native open, the retry rule
(only lock errors are retried, P8.5), and the view and shape guards of
``open_backed_operator_for`` (P8.3).
"""

from __future__ import annotations

import subprocess
import sys
import warnings

import pytest

try:
    import actionet.io.operator as backed_io

    _has_actionet = True
except Exception:
    _has_actionet = False


requires_actionet = pytest.mark.skipif(not _has_actionet, reason="actionet extension not built")


class _FakeFileManager:
    """Minimal stand-in for AnnData's h5py file-manager surface.

    Records ``close``/``open`` calls and mimics ``is_open`` / ``_filemode``
    so ``_release_backed_handle`` and ``_restore_backed_handle`` operate on
    it exactly as they would on the real anndata manager.
    """

    def __init__(
        self,
        *,
        filemode: str = "r+",
        raise_on_open: Exception | None = None,
        events: list[str] | None = None,
    ):
        self._filemode = filemode
        self.is_open = True
        self.calls: list[tuple[str, dict]] = []
        self._raise_on_open = raise_on_open
        self._events = events

    def close(self) -> None:
        self.calls.append(("close", {}))
        if self._events is not None:
            self._events.append("manager.close")
        self.is_open = False

    def open(self, *, filemode: str) -> None:
        self.calls.append(("open", {"filemode": filemode}))
        if self._events is not None:
            self._events.append("manager.open")
        if self._raise_on_open is not None:
            raise self._raise_on_open
        self._filemode = filemode
        self.is_open = True

    def flush(self) -> None:
        self.calls.append(("flush", {}))


class _FakeOperator:
    """Operator whose explicit close can be observed after a retained yield."""

    def __init__(self, *, events: list[str] | None = None):
        self.is_open = True
        self._events = events

    def close(self) -> None:
        if self._events is not None:
            self._events.append("operator.close")
        self.is_open = False


class _FakeBackedAdata:
    """Minimal stand-in for a backed AnnData with a fake file manager."""

    def __init__(self, manager: _FakeFileManager):
        self.file = manager
        self.isbacked = True
        # Never accessed inside `_open_backed_operator`; touching this
        # attribute inside a `with` block is a safety-envelope violation.
        self._backed_x_guard_tripped = False

    @property
    def X(self):  # noqa: N802 - AnnData API
        # Any read inside the `with` block trips this; used by
        # test_open_backed_operator_does_not_touch_adata_X.
        self._backed_x_guard_tripped = True
        raise RuntimeError("adata.X must not be accessed while backed handle is released")


@requires_actionet
def test_open_backed_operator_retry_then_success(tmp_path, monkeypatch):
    src = tmp_path / "retry_source.h5ad"
    src.write_bytes(b"dummy h5ad payload")

    calls: list[str] = []
    sentinel = _FakeOperator()

    def fake_create(**kwargs):
        calls.append(kwargs["file_path"])
        if len(calls) == 1:
            raise backed_io.BackedFileLockError(
                "createBackedOperator: failed to open h5ad file: simulated lock")
        return sentinel

    monkeypatch.setattr(backed_io, "_create_backed_operator", fake_create)

    with backed_io._open_backed_operator(
        adata=None,
        file_path=str(src),
        group_path="/X",
        context="unit_retry",
        chunk_size=32,
        retry_attempts=3,
        retry_backoff_seconds=0.0,
    ) as op:
        assert op is sentinel
        assert calls == [str(src), str(src)]


@requires_actionet
def test_open_backed_operator_retries_exhausted_raises(tmp_path, monkeypatch):
    """After every retry fails with a lock error, no shadow copy is created."""
    src = tmp_path / "exhausted_source.h5ad"
    src.write_bytes(b"dummy h5ad payload")

    attempts: list[str] = []

    def fake_create(**kwargs):
        attempts.append(str(kwargs["file_path"]))
        raise backed_io.BackedFileLockError(
            "createBackedOperator: failed to open h5ad file: simulated lock")

    monkeypatch.setattr(backed_io, "_create_backed_operator", fake_create)

    # The final error keeps the type, and is a RuntimeError as before.
    assert issubclass(backed_io.BackedFileLockError, RuntimeError)
    with pytest.raises(
        backed_io.BackedFileLockError,
        match=r"failed to open backed operator .* lock-open retries. Last error: .*simulated lock",
    ):
        with backed_io._open_backed_operator(
            adata=None,
            file_path=str(src),
            group_path="/X",
            context="unit_exhausted",
            chunk_size=32,
            retry_attempts=2,
            retry_backoff_seconds=0.0,
        ):
            pytest.fail("context body must not execute when open never succeeds")

    # Every attempt targeted the original path — no shadow-file was created.
    assert attempts == [str(src), str(src)]
    residual = list(src.parent.glob("actionet_lock_fallback_*.h5ad"))
    assert residual == [], f"no shadow copies expected, found {residual}"


@requires_actionet
def test_open_backed_operator_non_lock_error_fails_fast(tmp_path, monkeypatch):
    src = tmp_path / "hard_fail_source.h5ad"
    src.write_bytes(b"dummy h5ad payload")

    calls: list[str] = []

    def fake_create(**kwargs):
        calls.append(kwargs["file_path"])
        raise ValueError("invalid group path")

    monkeypatch.setattr(backed_io, "_create_backed_operator", fake_create)

    with pytest.raises(ValueError, match="invalid group path"):
        with backed_io._open_backed_operator(
            adata=None,
            file_path=str(src),
            group_path="/X",
            context="unit_hard_fail",
            chunk_size=32,
            retry_attempts=4,
            retry_backoff_seconds=0.0,
        ):
            pass

    # Fails fast on the first attempt; no retries.
    assert len(calls) == 1


@requires_actionet
def test_open_backed_operator_closes_and_restores_h5py_handle(tmp_path, monkeypatch):
    """h5py handle is closed before the C++ open and reopened with the saved mode."""
    src = tmp_path / "close_reopen_source.h5ad"
    src.write_bytes(b"dummy h5ad payload")

    events: list[str] = []
    manager = _FakeFileManager(filemode="r+", events=events)
    adata = _FakeBackedAdata(manager)

    sentinel = _FakeOperator(events=events)
    manager_state_at_create: list[bool] = []

    def fake_create(**kwargs):
        events.append("operator.create")
        # Snapshot manager.is_open at the moment of C++ open — it must be closed.
        manager_state_at_create.append(manager.is_open)
        return sentinel

    # _release_backed_handle -> _flush_backed_handle -> BackedAnnDataAdapter,
    # which touches the real anndata surface. Bypass that layer for this
    # unit test by patching the private flush helper directly.
    monkeypatch.setattr(backed_io, "_flush_backed_handle", lambda adata, *, context: None)
    monkeypatch.setattr(backed_io, "_create_backed_operator", fake_create)

    with backed_io._open_backed_operator(
        adata=adata,
        file_path=str(src),
        group_path="/X",
        context="unit_close_reopen",
        chunk_size=32,
        retry_attempts=2,
        retry_backoff_seconds=0.0,
    ) as op:
        assert op is sentinel
        assert manager.is_open is False, "h5py handle must be closed while op is active"

    # After exit, close then open must have been called exactly once each,
    # and the open must use the original filemode.
    op_calls = [name for name, _ in manager.calls]
    assert op_calls == ["close", "open"], f"unexpected manager calls: {manager.calls}"
    assert manager.calls[1] == ("open", {"filemode": "r+"})
    assert manager.is_open is True
    assert manager_state_at_create == [False]
    assert op is sentinel, "the caller intentionally retains the yielded wrapper"
    assert sentinel.is_open is False, "native handles must close despite that retained wrapper"
    assert events == [
        "manager.close",
        "operator.create",
        "operator.close",
        "manager.open",
    ]


@requires_actionet
def test_open_backed_operator_closes_native_handles_before_restore(tmp_path):
    """The real pybind operator is unusable after exit while AnnData is restored."""
    import anndata as ad
    import numpy as np

    from actionet import _core

    src = tmp_path / "native_close_source.h5ad"
    matrix = np.arange(12, dtype=np.float64).reshape(3, 4)
    ad.AnnData(matrix).write_h5ad(src)
    adata = ad.read_h5ad(src, backed="r+")

    try:
        with backed_io._open_backed_operator(
            adata=adata,
            file_path=str(src),
            group_path="/X",
            context="unit_native_close",
            chunk_size=2,
            retry_attempts=1,
            retry_backoff_seconds=0.0,
        ) as op:
            selected = _core.backed_take_columns(
                op,
                np.array([1], dtype=np.int64),
                prefer_sparse=False,
            )
            np.testing.assert_array_equal(selected[:, 0], matrix[:, 1])

        assert adata.file.is_open is True
        with pytest.raises(ValueError, match="operator is closed"):
            _core.backed_take_columns(
                op,
                np.array([1], dtype=np.int64),
                prefer_sparse=False,
            )
    finally:
        adata.file.close()


@requires_actionet
def test_open_backed_operator_restores_handle_on_exception(tmp_path, monkeypatch):
    """Even when the C++ open raises, the h5py handle is restored."""
    src = tmp_path / "raise_source.h5ad"
    src.write_bytes(b"dummy h5ad payload")

    manager = _FakeFileManager(filemode="r")
    adata = _FakeBackedAdata(manager)

    def fake_create(**kwargs):
        raise ValueError("simulated non-lock failure")

    monkeypatch.setattr(backed_io, "_flush_backed_handle", lambda adata, *, context: None)
    monkeypatch.setattr(backed_io, "_create_backed_operator", fake_create)

    with pytest.raises(ValueError, match="simulated non-lock failure"):
        with backed_io._open_backed_operator(
            adata=adata,
            file_path=str(src),
            group_path="/X",
            context="unit_raise",
            chunk_size=32,
            retry_attempts=1,
            retry_backoff_seconds=0.0,
        ):
            pytest.fail("body must not execute when C++ open raises")

    op_calls = [name for name, _ in manager.calls]
    assert op_calls == ["close", "open"]
    assert manager.calls[1] == ("open", {"filemode": "r"})
    assert manager.is_open is True


@requires_actionet
def test_open_backed_operator_reopen_failure_warns_not_raises(tmp_path, monkeypatch):
    """A restore-time failure surfaces as a UserWarning; caller result is not masked."""
    src = tmp_path / "reopen_fail_source.h5ad"
    src.write_bytes(b"dummy h5ad payload")

    manager = _FakeFileManager(
        filemode="r+",
        raise_on_open=OSError("simulated reopen failure"),
    )
    adata = _FakeBackedAdata(manager)

    sentinel = _FakeOperator()
    monkeypatch.setattr(backed_io, "_flush_backed_handle", lambda adata, *, context: None)
    monkeypatch.setattr(backed_io, "_create_backed_operator", lambda **kwargs: sentinel)

    yielded = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with backed_io._open_backed_operator(
            adata=adata,
            file_path=str(src),
            group_path="/X",
            context="unit_reopen_fail",
            chunk_size=32,
            retry_attempts=1,
            retry_backoff_seconds=0.0,
        ) as op:
            yielded = op

    assert yielded is sentinel, "caller must still receive the operator"
    matching = [w for w in caught if "failed to reopen backed AnnData handle" in str(w.message)]
    assert len(matching) == 1, f"expected one reopen-failure warning, got {[str(w.message) for w in caught]}"
    assert matching[0].category is UserWarning
    assert "unit_reopen_fail" in str(matching[0].message)
    assert "'r+'" in str(matching[0].message)


@requires_actionet
def test_open_backed_operator_skips_release_when_adata_none(tmp_path, monkeypatch):
    """No release/restore machinery runs when adata is None."""
    src = tmp_path / "no_adata.h5ad"
    src.write_bytes(b"dummy h5ad payload")

    sentinel = _FakeOperator()
    flush_calls: list = []

    def fake_flush(adata, *, context):
        flush_calls.append((adata, context))

    monkeypatch.setattr(backed_io, "_flush_backed_handle", fake_flush)
    monkeypatch.setattr(backed_io, "_create_backed_operator", lambda **kwargs: sentinel)

    with backed_io._open_backed_operator(
        adata=None,
        file_path=str(src),
        group_path="/X",
        context="unit_no_adata",
        chunk_size=32,
        retry_attempts=1,
        retry_backoff_seconds=0.0,
    ) as op:
        assert op is sentinel

    assert flush_calls == []


@requires_actionet
def test_open_backed_operator_does_not_touch_adata_X(tmp_path, monkeypatch):
    """Documenting invariant: no path inside the context should read adata.X.

    _FakeBackedAdata.X raises immediately. If any future edit makes
    _open_backed_operator poke adata.X (directly or via a lazy accessor) while
    the h5py handle is released, this test catches it.
    """
    src = tmp_path / "guard_source.h5ad"
    src.write_bytes(b"dummy h5ad payload")

    manager = _FakeFileManager(filemode="r")
    adata = _FakeBackedAdata(manager)

    monkeypatch.setattr(backed_io, "_flush_backed_handle", lambda adata, *, context: None)
    monkeypatch.setattr(backed_io, "_create_backed_operator", lambda **kwargs: _FakeOperator())

    with backed_io._open_backed_operator(
        adata=adata,
        file_path=str(src),
        group_path="/X",
        context="unit_no_backed_X",
        chunk_size=32,
        retry_attempts=1,
        retry_backoff_seconds=0.0,
    ):
        pass

    assert adata._backed_x_guard_tripped is False


# ---------------------------------------------------------------------------
# Retry rule (P8.5): only lock errors are retried.
# ---------------------------------------------------------------------------


def _count_creates(monkeypatch):
    """Count the native open attempts, without changing them."""
    attempts: list[str] = []
    real_create = backed_io._create_backed_operator

    def counting_create(**kwargs):
        attempts.append(kwargs["group_path"])
        return real_create(**kwargs)

    monkeypatch.setattr(backed_io, "_create_backed_operator", counting_create)
    return attempts


def _write_small_h5ad(path, shape=(6, 4)):
    import anndata as ad
    import numpy as np

    ad.AnnData(np.arange(shape[0] * shape[1], dtype=np.float64).reshape(shape)).write_h5ad(path)
    return str(path)


@requires_actionet
def test_lock_error_type_and_export():
    import actionet
    from actionet import _core

    assert backed_io.BackedFileLockError is _core.BackedFileLockError
    assert actionet.io.BackedFileLockError is _core.BackedFileLockError
    assert "BackedFileLockError" in actionet.io.__all__
    assert issubclass(_core.BackedFileLockError, RuntimeError)


@requires_actionet
@pytest.mark.parametrize(
    "message",
    [
        # The message every open failure had before P8.5; it must not be retried any more.
        "createBackedOperator: failed to open h5ad file: /data/missing.h5ad",
        "createBackedOperator: path not found: /layers/counts",
        "BackedSparseMatrixOperator requires a sparse H5AD matrix",
        "file locking disabled",
        # The text decides nothing: HDF5 quotes the path, and errno 110 is not 11.
        "unable to lock file, errno = 110, error message = 'Connection timed out'",
        "createBackedOperator: failed to open h5ad file: /data/meagain/x.h5ad",
    ],
)
def test_generic_open_messages_are_not_retried(tmp_path, monkeypatch, message):
    calls: list[str] = []

    def fake_create(**kwargs):
        calls.append(kwargs["file_path"])
        raise RuntimeError(message)

    monkeypatch.setattr(backed_io, "_create_backed_operator", fake_create)
    with pytest.raises(RuntimeError) as excinfo:
        with backed_io._open_backed_operator(
            adata=None, file_path=str(tmp_path / "x.h5ad"), group_path="/X", context="unit_generic",
            chunk_size=8, retry_attempts=4, retry_backoff_seconds=0.0,
        ):
            pytest.fail("the open must fail")
    assert str(excinfo.value) == message, "the original error is raised unchanged"
    assert not isinstance(excinfo.value, backed_io.BackedFileLockError)
    assert len(calls) == 1


@requires_actionet
@pytest.mark.parametrize("name", ["unable to lock.h5ad", "Errno = 11.h5ad", "already open for write.h5ad"])
def test_path_that_reads_like_a_lock_error(tmp_path, name, capfd):
    """HDF5 quotes the path in its messages; a missing file is no lock error, whatever its name."""
    from actionet import _core

    with pytest.raises(RuntimeError, match="No such file") as excinfo:
        _core.create_backed_operator(file_path=str(tmp_path / name))
    assert not isinstance(excinfo.value, _core.BackedFileLockError)
    assert "HDF5-DIAG" not in capfd.readouterr().err, "the exception carries the reason"


@requires_actionet
@pytest.mark.parametrize("fixed", [False, True])
def test_encoding_attribute_must_hold_one_string(tmp_path, fixed):
    """An array of strings used to be read into room for one."""
    import h5py
    import numpy as np
    from actionet import _core

    path = _write_small_h5ad(tmp_path / "attr.h5ad")
    dtype = "S16" if fixed else h5py.string_dtype()
    with h5py.File(path, "r+") as f:
        f["X"].attrs["encoding-type"] = np.array(["array"], dtype=dtype)
    assert _core.h5ad_inspect_matrix(path, "/X")["encoding_type"] == "array"
    with h5py.File(path, "r+") as f:
        f["X"].attrs["encoding-type"] = np.array(["array"] * 200, dtype=dtype)
    with pytest.raises(RuntimeError, match="must hold one string"):
        _core.h5ad_inspect_matrix(path, "/X")


@requires_actionet
def test_missing_layer_fails_at_once(tmp_path, monkeypatch, capfd):
    import anndata as ad

    path = _write_small_h5ad(tmp_path / "layer.h5ad")
    attempts = _count_creates(monkeypatch)
    adata = ad.read_h5ad(path, backed="r")
    try:
        with pytest.raises(RuntimeError, match="path not found: /layers/missing") as excinfo:
            # A long backoff: a retry would make this test take seconds.
            with backed_io.open_backed_operator_for(
                adata, layer="missing", context="unit_missing_layer", backed_chunk_size=8,
                retry_attempts=3, retry_backoff_seconds=5.0,
            ):
                pytest.fail("the open must fail")
        assert not isinstance(excinfo.value, backed_io.BackedFileLockError)
        assert attempts == ["/layers/missing"], "exactly one open attempt"
        assert adata.file.is_open, "the AnnData handle is restored"
    finally:
        adata.file.close()
    capfd.readouterr()  # HDF5 prints its error stack for the failed lookup


@requires_actionet
@pytest.mark.parametrize(
    ("kind", "reason"),
    [("missing", "No such file or directory"), ("not_hdf5", "file signature not found")],
)
def test_unreadable_file_fails_at_once_with_the_hdf5_reason(tmp_path, monkeypatch, capfd, kind, reason):
    path = tmp_path / f"{kind}.h5ad"
    if kind == "not_hdf5":
        path.write_bytes(b"not an HDF5 file " * 64)
    attempts = _count_creates(monkeypatch)

    with pytest.raises(RuntimeError) as excinfo:
        with backed_io._open_backed_operator(
            adata=None, file_path=str(path), group_path="/X", context="unit_unreadable",
            chunk_size=8, retry_attempts=3, retry_backoff_seconds=5.0,
        ):
            pytest.fail("the open must fail")

    message = str(excinfo.value)
    assert not isinstance(excinfo.value, backed_io.BackedFileLockError)
    assert message.startswith(f"createBackedOperator: failed to open h5ad file: {path}")
    assert reason in message, "the message carries HDF5's reason"
    assert attempts == ["/X"], "exactly one open attempt"
    capfd.readouterr()  # HDF5 prints its error stack for the unlocked attempt


_HOLD_WRITER = """
import sys, h5py
f = h5py.File(sys.argv[1], "r+", libver="latest")
print("ready", flush=True)
sys.stdin.read()
f.close()
"""


class _WriterProcess:
    """Another process that holds ``path`` open for writing, with a version 3 superblock.

    HDF5 marks such a file as open for write, so every read-only open fails
    until the writer closes it, whatever the locking settings are, and whether
    or not h5py and ``_core`` share one libhdf5.
    """

    def __init__(self, path):
        self._proc = subprocess.Popen(
            [sys.executable, "-c", _HOLD_WRITER, str(path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        assert self._proc.stdout.readline().strip() == "ready"

    def release(self):
        if self._proc.poll() is None:
            self._proc.communicate(input="", timeout=60)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


def _write_latest_h5ad(path, shape=(6, 4)):
    """A minimal H5AD file with a version 3 superblock (``libver="latest"``)."""
    import h5py
    import numpy as np
    from anndata.io import write_elem

    with h5py.File(path, "w", libver="latest") as f:
        write_elem(f, "X", np.arange(shape[0] * shape[1], dtype=np.float64).reshape(shape))
    return str(path)


@requires_actionet
def test_file_held_by_a_writer_raises_lock_error_then_opens(tmp_path, capfd):
    """A real lock conflict: the native open reports it with its own type."""
    import numpy as np
    from actionet import _core

    path = _write_latest_h5ad(tmp_path / "held.h5ad")
    with _WriterProcess(path) as writer:
        with pytest.raises(_core.BackedFileLockError, match="already open for write") as excinfo:
            _core.create_backed_operator(file_path=path, group_path="/X")
        assert str(excinfo.value).startswith(f"createBackedOperator: failed to open h5ad file: {path}")
        # The matrix readers open files the same way.
        with pytest.raises(_core.BackedFileLockError, match="already open for write"):
            _core.h5ad_inspect_matrix(path, "/X")
        writer.release()

    op = _core.create_backed_operator(file_path=path, group_path="/X")
    try:
        np.testing.assert_array_equal(
            _core.backed_take_columns(op, np.array([0], dtype=np.int64))[:, 0], np.arange(0.0, 24.0, 4.0))
    finally:
        _core.close_backed_operator(op)
    capfd.readouterr()


@requires_actionet
def test_file_held_by_a_writer_is_retried_until_released(tmp_path, monkeypatch, capfd):
    path = _write_latest_h5ad(tmp_path / "retried.h5ad")
    attempts = _count_creates(monkeypatch)

    with _WriterProcess(path) as writer:
        # Still held after every attempt: the lock error reaches the caller.
        with pytest.raises(backed_io.BackedFileLockError, match=r"after 2 lock-open retries.*already open for write"):
            with backed_io._open_backed_operator(
                adata=None, file_path=path, group_path="/X", context="unit_held",
                chunk_size=8, retry_attempts=2, retry_backoff_seconds=0.0,
            ):
                pytest.fail("the open must fail while the writer holds the file")
        assert len(attempts) == 2

        # Released after the first failed attempt: the retry succeeds.
        del attempts[:]
        counting_create = backed_io._create_backed_operator

        def create_then_release(**kwargs):
            try:
                return counting_create(**kwargs)
            except backed_io.BackedFileLockError:
                writer.release()
                raise

        monkeypatch.setattr(backed_io, "_create_backed_operator", create_then_release)
        with backed_io._open_backed_operator(
            adata=None, file_path=path, group_path="/X", context="unit_released",
            chunk_size=8, retry_attempts=3, retry_backoff_seconds=0.01,
        ) as op:
            assert tuple(op.shape) == (6, 4)
        assert len(attempts) == 2
    capfd.readouterr()


_OPEN_UNDER_FORCED_LOCKING = """
import sys, warnings
warnings.simplefilter("ignore")
from actionet import _core
try:
    _core.create_backed_operator(file_path=sys.argv[1], group_path="/X")
except _core.BackedFileLockError as exc:
    print("LOCK", exc)
except Exception as exc:
    print("OTHER", type(exc).__name__, exc)
else:
    print("OPENED")
"""


@requires_actionet
@pytest.mark.parametrize("locking", ["TRUE", "unset"])
def test_os_lock_reaches_the_caller_only_when_locking_is_forced(tmp_path, locking):
    """An exclusive OS lock held by another handle.

    The retry without locking reads past it. ``HDF5_USE_FILE_LOCKING=TRUE``
    overrides that retry, so both attempts fail with EAGAIN: a lock error.
    """
    fcntl = pytest.importorskip("fcntl")
    import os

    path = _write_small_h5ad(tmp_path / "flock.h5ad")
    env = dict(os.environ)
    env.pop("HDF5_USE_FILE_LOCKING", None)
    if locking != "unset":
        env["HDF5_USE_FILE_LOCKING"] = locking

    with open(path, "r+b") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX)
        try:
            out = subprocess.run(
                [sys.executable, "-c", _OPEN_UNDER_FORCED_LOCKING, path],
                env=env, capture_output=True, text=True, timeout=300,
            ).stdout.strip()
        finally:
            fcntl.flock(holder, fcntl.LOCK_UN)

    if locking == "TRUE":
        assert out.startswith("LOCK "), out
        assert "unable to lock file" in out and "errno = " in out
    else:
        assert out == "OPENED", out


# ---------------------------------------------------------------------------
# Views and shapes (P8.3).
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pipeline_file(tmp_path_factory):
    """Backed file with everything the public callers below need."""
    import numpy as np
    import scipy.sparse as sp

    import actionet as an

    from .conftest import make_test_adata

    adata = make_test_adata(n_cells=96, n_genes=72, sparse_fmt="csr", seed=1)
    graph = sp.random(96, 96, density=0.1, random_state=np.random.default_rng(0), format="csr")
    adata.obsp["actionet"] = sp.csr_matrix(graph + graph.T)
    an.normalize_anndata(adata, target_sum=1e4)
    an.reduce_kernel(adata, n_components=8, seed=1, inplace=True, verbose=False)
    path = tmp_path_factory.mktemp("views") / "pipeline.h5ad"
    adata.write_h5ad(path)
    return str(path)


_OPERATOR_CALLERS = [
    "run_svd", "reduce_kernel", "correct_batch_effect", "correct_basal_expression",
    "compute_feature_specificity", "compute_feature_specificity[return_raw]",
    "annotate_cells[vision]", "guide_call_gmm",
]


def _view_callers(**options):
    import actionet as an

    markers = {f"CT_{c}": [f"G{i}" for i in range(c * 6, c * 6 + 6)] for c in range(3)}
    return {
        "run_svd": lambda v: an.run_svd(v, n_components=5, verbose=False, **options),
        "reduce_kernel": lambda v: an.reduce_kernel(v, n_components=5, inplace=True, verbose=False, **options),
        "correct_batch_effect": lambda v: an.correct_batch_effect(v, batch_key="batch", inplace=True, **options),
        "correct_basal_expression": lambda v: an.correct_basal_expression(v, ["G0", "G1"], inplace=True, **options),
        "compute_feature_specificity": lambda v: an.compute_feature_specificity(
            v, labels="CellLabel", inplace=True, **options),
        "compute_feature_specificity[return_raw]": lambda v: an.compute_feature_specificity(
            v, labels="CellLabel", return_raw=True, **options),
        "annotate_cells[vision]": lambda v: an.annotate_cells(v, markers, method="vision", **options),
        "guide_call_gmm": lambda v: an.guide_call_gmm(v, result_mode="simple", n_threads=1, **options),
    }


@requires_actionet
@pytest.mark.parametrize("caller", _OPERATOR_CALLERS)
@pytest.mark.parametrize("selection", ["rows", "columns"])
def test_backed_view_is_rejected_by_every_operator_caller(pipeline_file, monkeypatch, caller, selection):
    """An operator reads the file, so a view would silently get the whole matrix."""
    import anndata as ad

    attempts = _count_creates(monkeypatch)
    backed = ad.read_h5ad(pipeline_file, backed="r+")
    try:
        view = backed[:40] if selection == "rows" else backed[:, :30]
        assert view.is_view

        X = ad.AnnData.X

        def loaded(self):
            assert not self.is_view, "the matrix of the view was loaded before it was rejected"
            return X.fget(self)

        with monkeypatch.context() as patch:
            patch.setattr(ad.AnnData, "X", property(loaded))
            with pytest.raises(ValueError, match="backed AnnData views are not supported") as excinfo:
                _view_callers()[caller](view)
        assert "subset_anndata" in str(excinfo.value) and "to_memory()" in str(excinfo.value)
        assert attempts == [], "no operator is opened for a view"
        assert backed.file.is_open
    finally:
        backed.file.close()


@requires_actionet
@pytest.mark.parametrize("caller", _OPERATOR_CALLERS)
@pytest.mark.parametrize("chunk_size, error", [(0, ValueError), (-1, ValueError), (2.7, TypeError), (True, TypeError)])
def test_chunk_size_is_validated_by_every_operator_caller(pipeline_file, caller, chunk_size, error):
    import anndata as ad

    backed = ad.read_h5ad(pipeline_file, backed="r+")
    try:
        with pytest.raises(error, match="backed_chunk_size"):
            _view_callers(backed_chunk_size=chunk_size)[caller](backed)
    finally:
        backed.file.close()


@requires_actionet
@pytest.mark.parametrize("rows", [59, 61])
def test_specificity_checks_the_rows_of_the_membership(tmp_path, rows):
    """The scan of a backed matrix walks the rows of H next to those of the matrix."""
    import numpy as np
    from actionet import _core

    path = _write_small_h5ad(tmp_path / "dense.h5ad", shape=(60, 5))
    H = np.asfortranarray(np.ones((rows, 2)))
    with pytest.raises(ValueError, match="H has"):
        op = _core.create_backed_operator(file_path=path)
        _core.archetype_feature_specificity_backed_dense_operator(op, H, 1)

    import anndata as ad
    import scipy.sparse as sp

    sparse_path = str(tmp_path / "sparse.h5ad")
    ad.AnnData(sp.random(60, 5, 0.5, format="csr", random_state=0)).write_h5ad(sparse_path)
    op = _core.create_backed_operator(file_path=sparse_path)
    with pytest.raises(ValueError, match="H has"):
        _core.archetype_feature_specificity_backed_operator(op, H, 1)


@requires_actionet
def test_views_read_through_read_columns_resolve_their_parent(pipeline_file):
    """``read_columns`` passes the parent and its own selectors, so views keep working there."""
    import anndata as ad
    import numpy as np

    from actionet.io.matrix_source import MatrixSource, read_columns

    backed = ad.read_h5ad(pipeline_file, backed="r")
    try:
        full = backed.X[:, :].toarray()
        rows, cols = np.array([5, 50, 7]), np.array([3, 0, 20])
        view = backed[10:70, 2:40]
        got = read_columns(MatrixSource(view), cols, context="unit_view_columns", row_indices=rows)
        np.testing.assert_array_equal(np.asarray(got), full[10:70, 2:40][np.ix_(rows, cols)])
    finally:
        backed.file.close()


@requires_actionet
def test_shape_mismatch_raises_and_closes_the_operator(tmp_path, monkeypatch):
    import anndata as ad
    import numpy as np
    from actionet import _core

    path = _write_small_h5ad(tmp_path / "object.h5ad", shape=(6, 4))
    other = _write_small_h5ad(tmp_path / "other.h5ad", shape=(5, 4))

    created = []
    real_create = backed_io._create_backed_operator

    def recording_create(**kwargs):
        created.append(real_create(**kwargs))
        return created[-1]

    monkeypatch.setattr(backed_io, "_create_backed_operator", recording_create)

    adata = ad.read_h5ad(path, backed="r")
    try:
        with pytest.raises(
            ValueError,
            match=r"unit_shape: the matrix at '/X' of '.*other\.h5ad' has shape \(5, 4\), "
                  r"but the AnnData object has shape \(6, 4\)",
        ):
            with backed_io.open_backed_operator_for(
                adata, layer=None, context="unit_shape", backed_chunk_size=8, file_path=other,
            ):
                pytest.fail("a mismatched operator must not be yielded")

        assert len(created) == 1
        assert tuple(created[0].shape) == (5, 4)
        with pytest.raises(ValueError, match="operator is closed"):
            _core._debug.backed_row_stats(created[0])
        assert adata.file.is_open, "the AnnData handle is restored"

        # The same file opens normally.
        with backed_io.open_backed_operator_for(
            adata, layer=None, context="unit_shape", backed_chunk_size=8,
        ) as op:
            assert tuple(op.shape) == (6, 4)
            np.testing.assert_array_equal(_core._debug.backed_row_stats(op)[0], adata.X[:, :].sum(axis=1))
    finally:
        adata.file.close()


@requires_actionet
def test_shape_mismatch_of_a_decompressed_copy_raises_in_run_svd(pipeline_file, tmp_path, monkeypatch):
    """The check also covers the temporary copy a solve streams from."""
    import anndata as ad

    import actionet as an
    import actionet.decomposition.svd as svd_module

    wrong_copy = _write_small_h5ad(tmp_path / "wrong_copy.h5ad", shape=(90, 72))
    monkeypatch.setattr(svd_module, "_maybe_decompress_backed_path", lambda *args, **kwargs: wrong_copy)

    backed = ad.read_h5ad(pipeline_file, backed="r")
    try:
        with pytest.raises(ValueError, match=r"has shape \(90, 72\), but the AnnData object has shape \(96, 72\)"):
            an.run_svd(backed, n_components=5, verbose=False)
    finally:
        backed.file.close()

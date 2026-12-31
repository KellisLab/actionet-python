#!/usr/bin/env python3
"""Time and memory of the operations that rewrite a backed AnnData file, stage by stage.

    python tests/core_cleanup/profile_backed_subset.py --input FILE.h5ad --matrix smoke
    python tests/core_cleanup/profile_backed_subset.py --dataset atlas --matrix full --no-augment \\
        --scratch /data/tmp/profile --out results/atlas --label atlas_full

Cases (``--matrix full``; ``smoke`` is a part of them, ``--cases`` selects by name): subsets of rows and
columns in several orders, of a view, and with an unsaved ``obs`` column; one new ``obs`` column persisted by
a clone and by a complete copy of the file, also with a large ``obsp``; ``checkpoint_backed(compact=True)``;
``normalize_anndata(layer_added=...)``; ``compute_filter_masks``.

Each case runs in a new process on a private copy of the input under ``--scratch``: a clone where the file
system has clones, otherwise a full copy. The input is only read. Without clones and above 20 GB, the subsets
read the input itself and write to a new file, and the cases that need a file of their own are skipped;
``--copy-method full`` runs them. A case runs only if there is enough free space for its copy and its output.
Its input is read into the page cache first if it fits in half of the free memory.

All rewrites go through ``actionet.io.rewrite.run_rewrite``, and the stages come from its profile events.
Functions without an event are timed by a wrapper (see ``Stages.install``). No interval counts twice: the
stages and "other", what is left of the wall time, add up to the wall time. ``read_h5ad`` calls inside the
operation are counted; a rewrite makes none.

Peak RSS is the high-water mark of the process after the operation, so it includes the opening of the file.
"Load" is the load average of the last minute before the case: above the number of CPUs, the times of the
parallel steps say little.

A run writes ``<label>.json`` (everything, with all events) and ``<label>.md`` (two tables) to ``--out``.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import datetime
import functools
import json
import os
import platform
import resource
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import traceback
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

# The parent process imports neither numpy nor anndata: on Linux a child inherits the peak RSS of its parent.
import psutil

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "tests" / "benchmark_results" / "core_cleanup"
DEFAULT_SCRATCH = REPO_ROOT / "data" / "_p0_scratch" / "subset_profile"
ATLAS_PATH = os.environ.get("ACTIONET_ATLAS_H5AD", "/data/tau_project/tmp/adata_agg_ALL_pass132_post.h5ad")

PROBE_COLUMN = "_p0_profile_probe"
OBSP_KEY, LAYER_KEY, NORMALIZED_KEY = "_p0_synthetic_graph", "_p0_layer_copy", "_p0_normalized"
SELECTOR_SEED = 20261130
#: Stored bytes of ``obsp`` relative to ``X`` on the atlas (9.1 and 67.5 GB), for the augmented input.
OBSP_TO_X = 9.1 / 67.5
#: An input with at least this much ``obsm`` and ``obsp`` relative to ``X`` is not augmented.
LARGE_ANNOTATION = 0.05
#: Largest input, in bytes, that ``--copy-method auto`` copies where it cannot clone.
MAX_FULL_COPY = 20e9
#: Cells and genes depend on each other here, so that the filter needs several passes.
FILTER = {"min_cells_per_feat": 0.01, "min_feats_per_cell": 2000, "min_umis_per_cell": 2000}


@dataclass(frozen=True)
class Case:
    name: str
    operation: str  # subset, persist, checkpoint, normalize or filter
    rows: float | None = None
    cols: float | None = None
    order: str = "ordered"  # ordered, shuffled, or duplicates (1% of the selection)
    view: bool = False  # the selection is a view, which becomes the content of the file
    pending: bool = False  # one obs column is not in the file yet (auto-persist off)
    copy: bool = False  # no clone: write a complete new file
    augmented: bool = False  # the input with a synthetic obsp
    new_file: bool = False  # write to another file, and leave the input as it is
    cold: bool = False  # the input is not in the page cache
    smoke: bool = False


CASES = (
    Case("obs50_ordered", "subset", rows=0.5, smoke=True),
    Case("obs999_ordered", "subset", rows=0.999),
    Case("obs50_shuffled", "subset", rows=0.5, order="shuffled", smoke=True),
    Case("obs50_duplicates", "subset", rows=0.5, order="duplicates"),
    Case("var50_ordered", "subset", cols=0.5, smoke=True),
    Case("obs50_view", "subset", rows=0.5, view=True),
    Case("obs50_output_file", "subset", rows=0.5, new_file=True),
    Case("obs50_pending_flush", "subset", rows=0.5, pending=True, smoke=True),
    Case("obs50_augmented", "subset", rows=0.5, augmented=True),
    Case("persist_obs_column", "persist", smoke=True),
    Case("persist_obs_column_copy", "persist", copy=True, smoke=True),
    Case("persist_obs_column_augmented", "persist", augmented=True, smoke=True),
    Case("persist_obs_column_augmented_copy", "persist", augmented=True, copy=True),
    Case("checkpoint_compact", "checkpoint"),
    Case("normalize_layer", "normalize", smoke=True),
    Case("filter_masks", "filter", smoke=True),
    Case("obs50_cold", "subset", rows=0.5, cold=True),
)
#: Names of earlier versions that existing commands use.
ALIASES = {"obs50_inplace": "obs50_ordered"}

#: Stages in the order of the report. "before" is the time before the rewrite (row sums of a normalization),
#: "values" selects values in memory or compares them with the file, "computed" and "matrices" are the matrices that
#: the operation computes and the stored ones other than X, "codec" is AnnData's writer, "copies" HDF5's object copy.
X_PARTS = ("X read", "X pack", "X write", "X fsync", "X rest")
STAGES = ("before", "values", *X_PARTS, "matrices", "computed", "codec", "copies", "close", "validate",
          "commit fsync", "commit replace", "attach", "filter", "other")


# --------------------------------------------------------------------------- child: stages


class Stages:
    """Seconds per stage of one operation, from the profile events of the rewrite and a few wrappers."""

    def __init__(self):
        self.seconds: dict[str, float] = defaultdict(float)
        self.matrices: list[dict] = []
        self.events: list[dict] = []
        self.rewrites: list[dict] = []
        self.calls: dict[str, int] = defaultdict(int)
        self.started = 0.0

    def install(self) -> None:
        """Wrap ``run_rewrite``, to get its events, and the functions that report none."""
        import anndata as ad

        from actionet.io import _h5ad_validate, backed_adapter, native_h5ad, object_writer, rewrite
        from actionet.preprocessing import filter as filter_module

        _wrap(rewrite.run_rewrite, self._rewrite)
        _wrap(object_writer.object_elements, self._elements)
        _wrap(_h5ad_validate.validate_h5ad_structure, functools.partial(self._timed, "validate"))
        _wrap(backed_adapter.reattach, functools.partial(self._timed, "attach"))
        _wrap(backed_adapter.attach_values, functools.partial(self._timed, "attach"))
        _wrap(native_h5ad.native_transform_matrix, self._transform)
        _wrap(filter_module._iterate_filter, self._filter)
        _wrap(ad.read_h5ad, functools.partial(self._timed, "read_h5ad"))

    def _timed(self, stage: str, function):
        def call(*args, **kwargs):
            self.calls[stage] += 1
            begin = perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                if stage in STAGES:  # the time of read_h5ad belongs to the stage that calls it
                    self.seconds[stage] += perf_counter() - begin

        return call

    def _rewrite(self, function):
        def call(*args, fill=None, profile_callback=None, **kwargs):
            begin = perf_counter()
            if not self.rewrites:
                self.seconds["before"] = begin - self.started - sum(self.seconds.values())
            self.rewrites.append({"method": None})
            fill = {path: self._fill(path, write) for path, write in (fill or {}).items()}
            result = function(*args, fill=fill, profile_callback=self._event, **kwargs)
            self.rewrites[-1]["seconds"] = perf_counter() - begin
            return result

        return call

    def _elements(self, function):
        """The generator selects values, or compares them with the file, when it is asked for the next one."""

        def call(*args, **kwargs):
            following = self._timed("values", functools.partial(next, function(*args, **kwargs), None))
            while (element := following()) is not None:
                yield element

        return call

    def _fill(self, path: str, write):
        """A matrix that the operation computes: only the native engine says what its time went to."""

        def call(destination):
            known, begin = len(self.events), perf_counter()
            write(destination)
            total, stats = perf_counter() - begin, dict(*self.events[known : known + 1])
            self._matrix(path, "native" if stats else "Python", total, stats, stage="computed")

        return call

    def _transform(self, function):
        def call(*args, **kwargs):
            stats = function(*args, **kwargs)
            self.events.append({"event": "native_transform", **stats})
            return stats

        return call

    def _filter(self, function):
        """``stats`` gives the statistics of one pass."""
        return lambda stats, *args, **kwargs: function(self._timed("filter", stats), *args, **kwargs)

    def _matrix(self, path: str, engine: str, total: float, stats: dict, stage: str = "matrices") -> None:
        names = ("source_read", "packing", "destination_write", "flush", "destination_fsync")
        read, pack, write, flush, fsync = (stats.get(f"{name}_seconds", 0.0) for name in names)
        # The native timer of the packing can include the writes made inside it (libactionet before P9.8), so
        # packing gets at most what the other timers leave. In that case it includes the untimed rest too.
        left = total - read - write - flush - fsync
        pack = min(pack, max(left, 0.0))
        parts = dict(zip(X_PARTS, (read, pack, write, flush + fsync, left - pack)))
        self.matrices.append({"path": path, "engine": engine, "total": total, "parts": parts})
        for part, seconds in (parts if path == "X" and stage == "matrices" else {stage: total}).items():
            self.seconds[part] += seconds

    def _event(self, event: dict) -> None:
        name, path = event["event"], event.get("component")
        event.pop("spans", None)
        if name.endswith("_chunk"):
            return
        self.events.append(event)
        if name == "native_matrix_component":
            self._matrix(path, "native", event["total_s"], event)
        elif name == "component_flush" and event["kind"] == "matrix":
            parts = next(e for e in reversed(self.events) if e["event"] in ("sparse_component", "dense_component"))
            self._matrix(path, "Python", event["total_s"], {
                "source_read_seconds": parts["source_read_s"],
                "packing_seconds": parts["selection_s"] + parts["conversion_s"],
                "destination_write_seconds": parts["destination_write_s"], "flush_seconds": event["hdf5_flush_s"]})
        elif name == "component" and event["kind"] == "h5copy" and path == "X":
            self._matrix(path, "HDF5 copy", event["total_s"], {})
        elif name == "component":
            self.seconds["copies" if event["kind"] == "h5copy" else "codec"] += event["total_s"]
        elif name == "close":
            self.seconds["close"] += event["close_s"]
        elif name == "transaction_commit":
            fsync = event["temp_fsync_s"] + event["parent_fsync_s"]
            self.seconds["commit fsync"] += fsync
            self.seconds["commit replace"] += event["total_s"] - fsync
            self.rewrites[-1]["method"] = event["method"]

    def table(self, wall: float) -> dict[str, float]:
        """Seconds of every stage; they add up to ``wall``."""
        self.seconds["other"] = wall - sum(self.seconds.values())
        return {stage: self.seconds[stage] for stage in STAGES}


def _wrap(original, wrapper) -> None:
    """Put ``wrapper(original)`` everywhere in actionet and anndata where ``original`` was imported."""
    wrapped = functools.wraps(original)(wrapper(original))
    for name, module in list(sys.modules.items()):
        if name.partition(".")[0] in ("actionet", "anndata"):
            for key, value in list(vars(module).items()):
                if value is original:
                    setattr(module, key, wrapped)


# --------------------------------------------------------------------------- child: cases


def _peak_rss() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def _io_counters() -> dict[str, int]:
    """Bytes that this process read and wrote, and those that went to the disk (Linux only)."""
    try:
        return {key: int(value) for key, value in (line.split(":") for line in open("/proc/self/io"))}
    except OSError:
        return {}


def _selector(size: int, share: float | None, order: str, seed: int):
    import numpy as np

    if share is None:
        return None
    rng = np.random.default_rng(seed)
    selected = np.sort(rng.choice(size, size=max(1, round(size * share)), replace=False)).astype(np.int64)
    if order == "shuffled":
        return rng.permutation(selected)
    if order == "duplicates":
        return np.sort(np.concatenate([selected, rng.choice(selected, size=max(1, selected.size // 100))]))
    return selected


def child_case(spec: dict) -> dict:
    """Run one case and return its record."""
    import anndata as ad
    import h5py
    import numpy as np

    import actionet as an
    from actionet.io import persist_updates, rewrite
    from actionet.io._hdf5_runtime import check_hdf5_runtime

    case = Case(**spec["case"])
    begin = perf_counter()
    adata = ad.read_h5ad(spec["path"], backed=spec["mode"])
    open_s = perf_counter() - begin
    rows = _selector(adata.n_obs, case.rows, case.order, SELECTOR_SEED)
    cols = _selector(adata.n_vars, case.cols, case.order, SELECTOR_SEED + 1)
    expected = [adata.n_obs if rows is None else rows.size, adata.n_vars if cols is None else cols.size]
    column = {PROBE_COLUMN: np.arange(adata.n_obs, dtype=np.int64)}
    if case.pending:
        an.set_auto_persist(adata, False)
        persist_updates(adata, obs=column)
    if case.copy:
        rewrite._MAX_STALE_FRACTION = -1.0
    target = adata
    if case.view:
        target, rows, cols = adata[rows, slice(None) if cols is None else cols], None, None

    output = spec["output"] if case.new_file else None
    operation = {
        "subset": functools.partial(an.subset_anndata, target, rows, cols, inplace=output is None, output_file=output),
        "persist": functools.partial(persist_updates, adata, obs=column),
        "checkpoint": functools.partial(an.checkpoint_backed, adata, compact=True),
        "normalize": functools.partial(an.normalize_anndata, adata, layer_added=NORMALIZED_KEY),
        "filter": functools.partial(an.compute_filter_masks, adata, **FILTER),
    }[case.operation]
    check_hdf5_runtime()  # done once per process

    stages = Stages()
    stages.install()
    rss, peak_before, io_before = psutil.Process().memory_info().rss, _peak_rss(), _io_counters()
    stages.started = perf_counter()
    result = operation()
    wall = perf_counter() - stages.started
    peak, io = _peak_rss(), {key: value - io_before.get(key, 0) for key, value in _io_counters().items()}

    table, problems = stages.table(wall), []
    if min(table.values()) < -1e-3:
        problems.append("a time is counted twice: " + min(table, key=table.get) + f" = {min(table.values()):.3f} s")
    if stages.calls["read_h5ad"]:
        problems.append(f"{stages.calls['read_h5ad']} calls of ad.read_h5ad inside the operation")
    if case.operation == "filter":
        shape, bytes_after = [int(mask.sum()) for mask in result], None
    else:
        target = result if case.new_file else target
        shape, path = [target.n_obs, target.n_vars], os.fspath(target.filename)
        target.file.close()
        bytes_after = os.path.getsize(path)
        stored = {"persist": f"obs/{PROBE_COLUMN}", "normalize": f"layers/{NORMALIZED_KEY}"}.get(case.operation, "obs")
        with h5py.File(path, "r") as handle:
            if shape != expected or (f"obs/{PROBE_COLUMN}" if case.pending else stored) not in handle:
                problems.append(f"the result is wrong: shape {shape}, expected {expected}, with {stored}")
    x = [matrix for matrix in stages.matrices if matrix["path"] == "X"]
    return {
        "status": "ok", "problems": problems, "wall_s": wall, "stages_s": table,
        "x_transfer_s": sum(matrix["total"] for matrix in x), "x_engine": x[0]["engine"] if x else None,
        "open_s": open_s, "peak_rss": peak, "rss_before": rss, "peak_rss_before": peak_before,
        "calls": stages.calls, "shape": shape, "io": io, "bytes_before": spec["bytes"], "bytes_after": bytes_after,
        "rewrites": stages.rewrites, "matrices": stages.matrices, "events": stages.events,
    }


# --------------------------------------------------------------------------- child: input


def _stored_bytes(node) -> int:
    return sum(map(_stored_bytes, node.values())) if hasattr(node, "keys") else node.id.get_storage_size()


def child_describe(spec: dict) -> dict:
    """What the input holds, and the versions and libraries in use."""
    from importlib.metadata import version

    import h5py

    import actionet

    with h5py.File(spec["path"], "r") as handle:
        x = handle["X"]
        sparse = hasattr(x, "keys")
        data = x["data"] if sparse else x
        encoding = f"{x.attrs.get('encoding-type')}, {data.dtype}, chunks {data.chunks}, compression {data.compression}"
        shape = [int(size) for size in (x.attrs["shape"] if sparse else x.shape)]
        content = {"shape": shape, "X": encoding, "bytes": {name: _stored_bytes(handle[name]) for name in handle}}
    build = actionet.build_info(print_=False)
    packages = ("anndata", "h5py", "numpy", "scipy", "pandas")
    return {
        "content": content,
        "versions": {"python": platform.python_version(), **{name: version(name) for name in packages}},
        "hdf5": {"h5py": h5py.version.hdf5_version, **build["hdf5"]},
        "build": {key: build[key] for key in ("git", "compiler", "openmp")},
    }


def child_augment(spec: dict) -> dict:
    """Add an ``obsp`` as large as that of the atlas, relative to ``X``, and optionally a copy of ``X`` as layer."""
    import h5py
    import numpy as np

    def container(handle, name):
        group = handle.require_group(name)
        group.attrs.update({"encoding-type": "dict", "encoding-version": "0.1.0"})
        return group

    n_obs = spec["shape"][0]
    with h5py.File(spec["path"], "r+") as handle:
        per_row = max(1, min(n_obs - 1, round(OBSP_TO_X * _stored_bytes(handle["X"]) / (12 * n_obs))))
        count = n_obs * per_row
        index_type = np.int32 if count <= np.iinfo(np.int32).max else np.int64
        graph = container(handle, "obsp").create_group(OBSP_KEY)
        graph.attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0", "shape": [n_obs, n_obs]})
        data = graph.create_dataset("data", shape=(count,), dtype=np.float64, chunks=True)
        indices = graph.create_dataset("indices", shape=(count,), dtype=index_type, chunks=True)
        graph["indptr"] = (np.arange(n_obs + 1) * per_row).astype(index_type)
        rng = np.random.default_rng(SELECTOR_SEED + 7)
        offsets = rng.choice(np.arange(1, n_obs), size=per_row, replace=False)
        step = max(1, (1 << 23) // per_row)
        for start in range(0, n_obs, step):
            rows = np.arange(start, min(n_obs, start + step))
            part = slice(start * per_row, (rows[-1] + 1) * per_row)
            indices[part] = np.sort((rows[:, None] + offsets) % n_obs, axis=1).ravel()
            data[part] = rng.random(rows.size * per_row)
        if spec["layer"]:
            handle.copy("X", container(handle, "layers"), name=LAYER_KEY)
    return {"status": "ok"}


CHILD_TASKS = {"case": child_case, "describe": child_describe, "augment": child_augment}


def child_main(spec_path: str, result_path: str) -> int:
    spec = json.loads(Path(spec_path).read_text())
    try:
        result = {"status": "ok", **CHILD_TASKS[spec["task"]](spec)}
    except Exception as error:
        problem = f"{type(error).__name__}: {error}"
        result = {"status": "error", "problems": [problem], "traceback": traceback.format_exc()}
    _write_json(Path(result_path), result)
    return 0


# --------------------------------------------------------------------------- parent: files and processes


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v)))


def _clone(source: Path, target: Path) -> bool:
    """Clone a file (APFS, or reflinks on Btrfs and XFS); ``False`` if that is not possible here."""
    if sys.platform == "darwin":
        # `cp -c` would make a full copy where it cannot clone.
        return ctypes.CDLL(None).clonefile(os.fsencode(source), os.fsencode(target), 0) == 0
    command = ["cp", "--reflink=always", str(source), str(target)]
    if subprocess.run(command, capture_output=True).returncode == 0:
        return True
    target.unlink(missing_ok=True)
    return False


def _git(path: Path) -> str:
    command = ["git", "-C", str(path), "describe", "--always", "--dirty", "--exclude=*"]
    return subprocess.run(command, capture_output=True, text=True).stdout.strip() or "unknown"


class Runner:
    def __init__(self, args: argparse.Namespace, scratch: Path):
        self.args, self.scratch, self.results = args, scratch, Path(args.out) / args.label
        self.input = Path(args.input).expanduser().resolve(strict=True)
        self.size = self.input.stat().st_size
        self.method, self.augmented, self.not_augmented = args.copy_method, None, "--no-augment"
        if self.method in ("auto", "clone"):
            if _clone(self.input, scratch / "probe.h5ad"):
                self.method = "clone"
                (scratch / "probe.h5ad").unlink()
            elif self.method == "clone":
                raise SystemExit(f"{self.input} cannot be cloned to {scratch}")
            else:
                self.method = "full" if self.size <= MAX_FULL_COPY else "none"

    def child(self, spec: dict, directory: Path, prefix: tuple[str, ...] = ()) -> dict:
        """Run a task in a new process and return its result, with what it printed."""
        spec_path, result_path, log_path = (directory / name for name in ("spec.json", "result.json", "log.txt"))
        _write_json(spec_path, spec)
        env = {**os.environ, "ACTIONET_BACKED_IO_ENGINE": self.args.engine, "ACTIONET_SCRATCH_DIR": str(directory)}
        command = [*prefix, sys.executable, __file__, "--_child", str(spec_path), str(result_path)]
        with open(log_path, "w") as log:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                process.wait(self.args.case_timeout)
            except BaseException as error:  # Ctrl-C too: the child has a session of its own
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                if not isinstance(error, subprocess.TimeoutExpired):
                    raise
                return {"status": "error", "problems": [f"stopped after {self.args.case_timeout:g} s"]}
        log_lines = log_path.read_text(errors="replace").splitlines()[-30:]
        if not result_path.exists():
            return {"status": "error", "problems": [f"exit code {process.returncode}"], "log": log_lines}
        return {**json.loads(result_path.read_text()), "log": log_lines}

    def private_copy(self, source: Path, target: Path) -> None:
        if self.method != "clone":
            shutil.copyfile(source, target)
        elif not _clone(source, target):
            raise OSError(f"{source} could not be cloned")
        os.chmod(target, 0o600)
        with open(target, "rb+") as handle:
            os.fsync(handle.fileno())  # the case must not wait for the writes of the copy

    def augment(self, content: dict) -> None:
        """Make the input of the augmented cases, or note why there is none."""
        own = sum(content["bytes"].get(name, 0) for name in ("obsm", "obsp"))
        if self.args.no_augment:
            return
        if own >= LARGE_ANNOTATION * content["bytes"]["X"] and not self.args.augment_layer:
            self.not_augmented = f"the input has {own / 1e6:.0f} MB of obsm and obsp of its own"
        elif self.method == "none":
            self.not_augmented = "needs a copy of the input (--copy-method full)"
        else:
            path = self.scratch / "augmented.h5ad"
            self.private_copy(self.input, path)
            result = self.child({"task": "augment", "path": str(path), "shape": content["shape"],
                                 "layer": self.args.augment_layer}, self.scratch)
            if result["status"] == "ok":
                self.augmented = path
            else:
                self.not_augmented = f"the augmentation failed: {result['problems'][0]}"

    def prepare(self, case: Case, directory: Path) -> tuple[Case, dict] | str:
        """The case and the specification for its process, or why it cannot run."""
        source = self.augmented if case.augmented else self.input
        if source is None:
            return self.not_augmented
        if self.method == "none" and case.operation == "subset" and not case.view:
            case = replace(case, new_file=True)
        writes = case.operation != "filter" and not case.new_file
        if writes and self.method == "none":
            return "needs a copy of the input (--copy-method full)"
        if case.cold and not (hasattr(os, "posix_fadvise") or self.method == "clone"):
            return "a file cannot be dropped from the page cache here"
        size = source.stat().st_size
        copied = self.method == "clone" or writes
        # The output is at most as large as the input; a new layer shares the indices of X.
        need = size * ((self.method == "full" and copied) + {"filter": 0, "normalize": 2}.get(case.operation, 1))
        free = shutil.disk_usage(self.scratch).free
        if need * 1.02 > free:
            return f"needs {need / 1e9:.1f} GB of free space in {self.scratch}, which has {free / 1e9:.1f} GB"
        path = directory / "input.h5ad" if copied else source
        if copied:
            self.private_copy(source, path)
        with open(path, "rb", buffering=0) as handle:
            if case.cold and hasattr(os, "posix_fadvise"):  # a new clone is not in the page cache anyway
                os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            elif not case.cold and size < 0.5 * psutil.virtual_memory().available:
                buffer = bytearray(1 << 26)
                while handle.readinto(buffer):
                    pass
        return case, {"task": "case", "case": asdict(case), "path": str(path), "bytes": size,
                      "mode": "r+" if writes else "r", "output": str(directory / "output.h5ad")}

    def run(self, case: Case, repeat: int = 0, prefix: tuple[str, ...] = ()) -> dict:
        record = {"case": asdict(case), "repeat": repeat, "loadavg": os.getloadavg()}
        with tempfile.TemporaryDirectory(prefix=f"{case.name}-", dir=self.scratch) as name:
            prepared = self.prepare(case, Path(name))
            if isinstance(prepared, str):
                return {**record, "status": "skipped", "problems": [prepared]}
            case, spec = prepared
            with self.iostat(f"{case.name}_{repeat}") if self.args.with_iostat else contextlib.nullcontext():
                return {**record, "case": asdict(case), **self.child(spec, Path(name), prefix)}

    @contextlib.contextmanager
    def iostat(self, name: str):
        command = ["iostat", "-d", "-w", "1"] if sys.platform == "darwin" else ["iostat", "-x", "1"]
        with open(f"{self.results}.{name}.iostat.txt", "w") as log, subprocess.Popen(command, stdout=log) as process:
            try:
                yield
            finally:
                process.terminate()

    def trace(self, case: Case) -> list[str]:
        """Run a case once more under each requested tool. Its times are not used."""
        notes = []
        for tool, wanted, options, end in (
            ("strace", self.args.strace, ["-f", "-c", "-e", "trace=pread64,pwrite64,fsync,fdatasync", "-o"], []),
            ("py-spy", self.args.with_pyspy, ["record", "--native", "-f", "speedscope", "-o"], ["--"]),
        ):
            output = f"{self.results}.{case.name}.{tool}.txt"
            if wanted and shutil.which(tool) is None:
                notes.append(f"{tool} is not installed.")
            elif wanted:
                status = self.run(case, prefix=(tool, *options, output, *end))["status"]
                notes.append(f"{tool} of `{case.name}`: {status}, `{output}`")
        return notes


# --------------------------------------------------------------------------- report


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(row) + " |" for row in [header, ["---"] + ["---:"] * (len(header) - 1), *rows]] + [""]


def render(run: dict) -> str:
    """The Markdown report: one table of cases, one of stages. Repeats are shown by the one with the median time."""
    groups, cases, stages, notes = defaultdict(list), [], [], []
    for record in run["cases"]:
        name = record["case"]["name"]
        groups[name] += [record] if record["status"] == "ok" else []
        notes += [f"`{name}`, {record['status']}: {problem}" for problem in record.get("problems", ())]
    shown = [stage for stage in STAGES
             if any(abs(record["stages_s"][stage]) >= 0.0005 for records in groups.values() for record in records)]
    for name, records in groups.items():
        if not records:
            continue
        walls = sorted(record["wall_s"] for record in records)
        wall = statistics.median_low(walls)
        record = next(record for record in records if record["wall_s"] == wall)
        spread = f" ({walls[0]:.2f}-{walls[-1]:.2f})" if len(walls) > 1 else ""
        x = record["x_transfer_s"]
        engine = "" if record["x_engine"] == "native" else f" ({record['x_engine']})"
        method = ", ".join(rewrite["method"] for rewrite in record["rewrites"]) or f"{record['calls']['filter']} passes"
        cases.append([
            f"`{name}`", " × ".join(f"{size:,}" for size in record["shape"]), f"{wall:.2f}{spread}",
            f"{record['peak_rss'] / 1e6:,.0f}", f"{record['rss_before'] / 1e6:,.0f}",
            f"{x:.2f}{engine}" if x else "-", f"{wall / x:.2f}" if x else "-",
            method + (" to a new file" if record["case"]["new_file"] else ""), str(record["calls"].get("read_h5ad", 0)),
            f"{record['loadavg'][0]:.0f}",
        ])
        seconds = [record["stages_s"][stage] for stage in shown]
        stages.append([f"`{name}`", *(f"{s:.3f}" if abs(s) >= 0.0005 else "-" for s in seconds), f"{wall:.3f}"])
    machine, hdf5, content, args = run["machine"], run["hdf5"], run["content"], run["args"]
    sizes = ", ".join(f"{name} {size / 1e6:,.0f}" for name, size in content["bytes"].items() if size >= 5e5)
    compiled = " and ".join(f"{name} {state['sha']}" for name, state in run["build"]["git"].items())
    notes += run["notes"]
    return "\n".join([
        f"# Backed rewrites: {run['label']}", "",
        "Written by `tests/core_cleanup/profile_backed_subset.py`, which explains the columns. "
        f"All events are in `{run['label']}.json`.", "",
        f"- Input: `{run['input']}`, {' × '.join(f'{size:,}' for size in content['shape'])}. X: {content['X']}. "
        f"Stored MB: {sizes}.",
        f"- Run: {run['started']}, {run['wall_s'] / 60:.1f} min; matrix `{args['matrix']}`, engine `{args['engine']}`, "
        f"copies of the input: {run['copy_method']}. `{run['command']}`",
        f"- Machine: {machine['platform']}, {machine['cpus']} CPUs, {machine['ram'] / 1e9:.0f} GB. Load average "
        f"{machine['loadavg_start'][0]:.1f} at the start, {machine['loadavg_end'][0]:.1f} at the end.",
        "- Versions: " + ", ".join(f"{name} {version}" for name, version in run["versions"].items()) + ".",
        f"- Commits: {', '.join(f'{name} {commit}' for name, commit in run['git'].items())}; built from {compiled}.",
        f"- HDF5: {hdf5['h5py']} in h5py, {hdf5['runtime_version']} in actionet. Loaded: "
        + ", ".join(f"`{path}`" for path in hdf5["loaded_libraries"]) + ".",
        "", "## Cases", "",
        *_table(["Case", "Cells × genes after", "Wall, s", "Peak RSS, MB", "RSS before, MB", "X transfer, s",
                 "Wall / X", "Method", "`read_h5ad` calls", "Load"], cases),
        "## Stages, seconds", "",
        *_table(["Case", *shown, "Wall"], stages),
        *(["## Skipped cases and problems", "", *(f"- {note}" for note in notes), ""] if notes else []),
    ])


# --------------------------------------------------------------------------- command line


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", help="H5AD file to profile; it is only read")
    source.add_argument("--dataset", choices=["atlas"], help="the file of the environment variable ACTIONET_ATLAS_H5AD")
    parser.add_argument("--matrix", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--cases", help="names of cases, separated by commas, instead of all of --matrix")
    parser.add_argument("--engine", choices=["auto", "native", "python"],
                        default=os.environ.get("ACTIONET_BACKED_IO_ENGINE") or "native",
                        help="default: ACTIONET_BACKED_IO_ENGINE, or native")
    parser.add_argument("--label", help="name of the result files (default: <input>_<matrix>_<engine>)")
    parser.add_argument("--out", help="directory of the results (default: "
                                      "tests/benchmark_results/core_cleanup/subset_profile_<date>)")
    parser.add_argument("--scratch", default=str(DEFAULT_SCRATCH),
                        help="directory for copies and outputs; clones need the file system of the input")
    parser.add_argument("--copy-method", choices=["auto", "clone", "full", "none"], default="auto")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--case-timeout", type=float, default=7200.0, help="seconds")
    parser.add_argument("--no-augment", action="store_true", help="no cases with a synthetic obsp")
    parser.add_argument("--augment-layer", action="store_true",
                        help="augment with a copy of X as layer too, and also if the input has a large obsm or obsp")
    parser.add_argument("--cold-cache", action="store_true", help="add the case whose input is not in the page cache")
    parser.add_argument("--with-iostat", action="store_true", help="keep the output of iostat during each case")
    parser.add_argument("--strace", action="store_true", help="count system calls in an additional run of one case")
    parser.add_argument("--with-pyspy", action="store_true", help="sample the stacks in an additional run of one case")
    parser.add_argument("--render-only", action="store_true", help="write the reports of the JSON files in --out again")
    args = parser.parse_args(argv)
    args.input = ATLAS_PATH if args.dataset == "atlas" else args.input
    if not args.input and not args.render_only:
        parser.error("--input or --dataset is required")
    if args.input and not args.render_only and not Path(args.input).expanduser().is_file():
        parser.error(f"no such file: {args.input}")
    today = datetime.date.today().isoformat()
    args.out = str(Path(args.out or RESULTS_ROOT / f"subset_profile_{today}").expanduser().resolve())
    args.label = args.label or f"{Path(args.input or '').stem}_{args.matrix}_{args.engine}"
    names = [ALIASES.get(name.strip(), name.strip()) for name in (args.cases or "").split(",") if name.strip()]
    if unknown := set(names) - {case.name for case in CASES}:
        parser.error(f"unknown cases {', '.join(sorted(unknown))}; there are {', '.join(case.name for case in CASES)}")
    args.selected = [case for case in CASES
                     if (case.name in names if names else (case.smoke or args.matrix == "full") and not case.cold)
                     or case.cold and args.cold_cache]
    return args


def profile(args: argparse.Namespace) -> Path:
    started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    begin, load = perf_counter(), os.getloadavg()
    for directory in (args.out, args.scratch):
        Path(directory).expanduser().mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{args.label}-", dir=Path(args.scratch).expanduser()) as scratch:
        runner = Runner(args, Path(scratch).resolve())
        before = runner.input.stat()
        described = runner.child({"task": "describe", "path": str(runner.input)}, runner.scratch)
        if described["status"] != "ok":
            raise SystemExit("\n".join([*described["problems"], described.get("traceback", "")]))
        if any(case.augmented for case in args.selected):
            runner.augment(described["content"])
        records = []
        for case in args.selected:
            for repeat in range(args.repeats):
                record = runner.run(case, repeat)
                records.append(record)
                time = f"{record['wall_s']:.2f} s" if record["status"] == "ok" else record["status"]
                print(f"{case.name}: {time} {'; '.join(record.get('problems', ()))}", flush=True)
                if record["status"] == "skipped":
                    break
        notes = runner.trace(args.selected[0]) if args.selected else []
        after = runner.input.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            notes.append("The input changed during the run.")
    run = {
        "label": args.label, "started": started, "wall_s": perf_counter() - begin, "command": " ".join(sys.argv),
        "args": {key: value for key, value in vars(args).items() if key != "selected"}, "copy_method": runner.method,
        "input": str(runner.input), **{key: described[key] for key in ("content", "versions", "hdf5", "build")},
        "machine": {"platform": platform.platform(), "machine": platform.machine(), "cpus": os.cpu_count(),
                    "ram": psutil.virtual_memory().total, "loadavg_start": load, "loadavg_end": os.getloadavg()},
        "git": {"actionet-python": _git(REPO_ROOT), "libactionet": _git(REPO_ROOT / "src" / "libactionet")},
        "notes": notes, "cases": records,
    }
    path = Path(args.out) / f"{args.label}.json"
    _write_json(path, run)
    return path


def main(argv: list[str]) -> int:
    if argv[:1] == ["--_child"]:
        return child_main(*argv[1:])
    args = parse_args(argv)
    for path in sorted(Path(args.out).glob("*.json")) if args.render_only else [profile(args)]:
        path.with_suffix(".md").write_text(render(json.loads(path.read_text())))
        print(path.with_suffix(".md"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

#!/usr/bin/env python3
"""Stage-by-stage profile of backed AnnData subsetting (core-cleanup P0.4).

Evidence for ``plans/core_cleanup/P9_backed_subset_read_persist.md``. The
profile splits the wall time of a backed subset into

- the native X transfer (``_core.h5ad_subset_matrix``);
- non-X eager loads: the initial ``ad.read_h5ad(..., backed=...)``, the
  validation ``ad.read_h5ad(dest, backed="r")`` and the handle reopen;
- the Python writer for non-X content (obs, var, uns and the in-memory
  obsm/obsp/layers values);
- ``_flush_pending`` (deferred annotations flushed before the subset);
- fsync (native incremental and final fsyncs, plus the transaction commit);

and it times one ``persist_updates`` call that adds a single ``obs`` column.

Design
------
No library code is changed. Each measured case runs in a fresh child
interpreter, so RSS starts clean and ``HDF5_*`` variables are set before
libhdf5 loads. The child monkeypatches module attributes of ``anndata`` and
``actionet.io`` to time each stage, and wraps ``_atomic_filtered_rewrite`` so
that its private ``profile_callback`` receives every write event. Peak RSS
comes from ``getrusage`` plus a 10 ms psutil sampler, which also gives a peak
per stage.

The input is never opened for writing. Cases that mutate a file run on a
per-case copy in ``--scratch``: an APFS clone (macOS) or a reflink (Linux)
when the filesystem supports it, otherwise a full copy when
``--copy-method full`` allows it. Read-only cases fall back to the original
file opened with ``backed="r"``, and its fingerprint is checked before and
after the run.

Usage
-----
    .venv/bin/python tests/core_cleanup/profile_backed_subset.py \\
        --input data/actionet_benchmark/scale_subset_200k.h5ad --matrix smoke

    # Atlas on the Linux server: read-only pass, then the mutating cells with full copies
    python tests/core_cleanup/profile_backed_subset.py --dataset atlas --matrix full \\
        --no-augment --scratch /data/tau_project/tmp/_p0_subset_profile \\
        --cold-cache --with-iostat --strace --with-pyspy --label atlas_full
    python tests/core_cleanup/profile_backed_subset.py --dataset atlas --matrix full \\
        --no-augment --scratch /data/tau_project/tmp/_p0_subset_profile \\
        --cases obs50_inplace,obs50_pending_flush,persist_obs_column \\
        --copy-method full --label atlas_mutating

Raw artifacts go to ``--out`` (default
``tests/benchmark_results/core_cleanup/subset_profile_<date>/<label>/``). The
markdown report (default ``.../subset_profile_<date>.md``) is re-rendered from
every run found under ``--out``; ``--render-only`` re-renders without running.
"""

from __future__ import annotations

import argparse
import bisect
import contextlib
import dataclasses
import datetime as _dt
import functools
import importlib.util
import json
import os
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "tests" / "benchmark_results" / "core_cleanup"
DEFAULT_SCRATCH = REPO_ROOT / "data" / "_p0_scratch" / "subset_profile"
ATLAS_PATH = os.environ.get(
    "ACTIONET_ATLAS_H5AD", "/data/tau_project/tmp/adata_agg_ALL_pass132_post.h5ad"
)
# obsp/actionet (9.1 GB) relative to /X (67.5 GB) on the atlas, from
# plans/NATIVE_HDF5_BACKED_IO_ROLLOUT.md.
ATLAS_OBSP_TO_X_RATIO = 9.1 / 67.5
PROBE_COLUMN = "_p0_profile_probe"
SYNTHETIC_OBSP_KEY = "_p0_synthetic_graph"
SYNTHETIC_LAYER_KEY = "_p0_layer_copy"
SELECTOR_SEED = 20261130
SMOKE_CASE_IDS = frozenset(
    {
        "obs05_ordered",
        "obs50_ordered",
        "obs50_shuffled",
        "var10_ordered",
        "obs50_augmented",
        "obs50_nolock",
        "obs50_pending_flush",
        "persist_obs_column",
        "persist_obs_column_augmented",
        "obs05_cold",
    }
)
MIB = 1024 * 1024
LZF_FILTER_ID = 32000
SCRIPT_PATH = Path(__file__).resolve()


# ---------------------------------------------------------------------------
# Case matrix
# ---------------------------------------------------------------------------


@dataclass
class Case:
    case_id: str
    kind: str = "subset"  # subset | persist
    obs_frac: float | None = None
    var_frac: float | None = None
    order: str = "ordered"  # ordered | shuffled | duplicates
    content: str = "as_is"  # as_is | stripped | augmented
    api: str = "inplace"  # inplace | output_file
    engine: str = "native"
    env: dict = field(default_factory=dict)
    cache: str = "warm"  # warm | cold
    pending: bool = False
    purpose: str = ""

    @property
    def needs_writable(self) -> bool:
        return self.api == "inplace" or self.kind == "persist" or self.pending


def build_matrix(matrix: str, *, engine: str, api: str) -> list[Case]:
    other_api = "output_file" if api == "inplace" else "inplace"

    def sub(case_id, obs=None, var=None, **kw):
        kw.setdefault("engine", engine)
        kw.setdefault("api", api)
        return Case(case_id, "subset", obs, var, **kw)

    def persist(case_id, **kw):
        kw.setdefault("engine", engine)
        return Case(case_id, "persist", api="inplace", **kw)

    nolock = {"HDF5_USE_FILE_LOCKING": "FALSE"}
    if matrix in {"smoke", "full"}:
        full = [
            sub("obs05_ordered", 0.05, purpose="selective obs read"),
            sub("obs50_ordered", 0.5, purpose="half of obs"),
            sub("obs999_ordered", 0.999, purpose="near-identity obs"),
            sub("var10_ordered", None, 0.10, purpose="column selection"),
            sub("var50_ordered", None, 0.5, purpose="column selection"),
            sub("joint50x50_ordered", 0.5, 0.5, purpose="joint obs+var"),
            sub("obs50_shuffled", 0.5, order="shuffled", purpose="selector order"),
            sub("obs50_duplicates", 0.5, order="duplicates", purpose="duplicate selector"),
            sub("var50_shuffled", None, 0.5, order="shuffled", purpose="selector order"),
            sub("var50_duplicates", None, 0.5, order="duplicates",
                purpose="duplicate selector"),
            sub("obs50_stripped", 0.5, content="stripped", purpose="no obsp/layers"),
            sub("obs999_stripped", 0.999, content="stripped", purpose="no obsp/layers"),
            sub("obs05_augmented", 0.05, content="augmented",
                purpose="atlas-like obsp/X ratio"),
            sub("obs50_augmented", 0.5, content="augmented",
                purpose="atlas-like obsp/X ratio"),
            sub("obs999_augmented", 0.999, content="augmented",
                purpose="atlas-like obsp/X ratio"),
            sub("var50_augmented", None, 0.5, content="augmented",
                purpose="atlas-like obsp/X ratio"),
            sub("obs50_nolock", 0.5, env=nolock, purpose="file-locking A/B"),
            sub("obs50_python_engine", 0.5, engine="python",
                purpose="rollback engine contrast"),
            sub(f"obs50_{other_api}", 0.5, api=other_api, purpose="public API variant"),
            sub("obs50_pending_flush", 0.5, pending=True,
                purpose="_flush_pending of one deferred obs column"),
            persist("persist_obs_column", purpose="persist_updates of one obs column"),
            persist("persist_obs_column_augmented", content="augmented",
                    purpose="persist with atlas-like obsp"),
            sub("obs05_cold", 0.05, cache="cold", purpose="cold page cache"),
            sub("obs50_cold", 0.5, cache="cold", purpose="cold page cache"),
        ]
        if matrix == "full":
            return full
        return [case for case in full if case.case_id in SMOKE_CASE_IDS]
    raise ValueError(f"unknown matrix {matrix!r}")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _jsonable(value):
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - numpy is always present here
        np = None
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if np is not None:
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            if value.size <= 64:
                return value.tolist()
            return f"<ndarray shape={value.shape} dtype={value.dtype}>"
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    return repr(value)


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=1))


def _fingerprint(path: Path) -> dict:
    stat = path.stat()
    return {"inode": stat.st_ino, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _summarize_native_spans(spans) -> dict:
    spans = list(spans or [])
    if not spans:
        return {"count": 0}
    reads = [float(s.get("source_read_seconds", 0.0)) for s in spans]
    return {
        "count": len(spans),
        "source_bytes": sum(int(s.get("source_bytes", 0)) for s in spans),
        "selected_major_entries": sum(int(s.get("selected_major_entries", 0)) for s in spans),
        "source_read_seconds": sum(reads),
        "packing_seconds": sum(float(s.get("packing_seconds", 0.0)) for s in spans),
        "max_span_read_seconds": max(reads),
    }


_NATIVE_STAT_KEYS = (
    "selected_source_bytes",
    "source_bytes_read",
    "gap_bytes_read",
    "destination_bytes_written",
    "hdf5_read_calls",
    "hdf5_write_calls",
    "span_count",
    "peak_buffer_bytes",
    "planning_seconds",
    "source_read_seconds",
    "packing_seconds",
    "destination_write_seconds",
    "flush_seconds",
    "destination_fsync_seconds",
)


def _native_stats_summary(stats) -> dict:
    stats = dict(stats or {})
    out = {key: stats.get(key) for key in _NATIVE_STAT_KEYS}
    destination = stats.get("destination") or {}
    out["destination_shape"] = destination.get("shape")
    out["destination_nnz"] = destination.get("nnz")
    return _jsonable(out)


# ---------------------------------------------------------------------------
# Child: instrumentation
# ---------------------------------------------------------------------------


class Recorder:
    """Nested timing spans plus ``profile_callback`` events."""

    def __init__(self, *, keep_native_spans: bool = False):
        self.spans: list[dict] = []
        self.events: list[dict] = []
        self._stack: list[dict] = []
        self.keep_native_spans = keep_native_spans

    @contextlib.contextmanager
    def span(self, name: str, **meta):
        record = {
            "name": name,
            "meta": meta,
            "parents": [s["name"] for s in self._stack],
            "t0": perf_counter(),
        }
        self._stack.append(record)
        try:
            yield record
        except BaseException as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record["t1"] = perf_counter()
            record["seconds"] = record["t1"] - record["t0"]
            self._stack.pop()
            self.spans.append(record)

    def event(self, payload: dict) -> None:
        event = dict(payload)
        spans = event.pop("spans", None)
        if spans is not None:
            event["spans_summary"] = _summarize_native_spans(spans)
            if self.keep_native_spans:
                event["spans"] = spans
        event["_t"] = perf_counter()
        event["_parents"] = [s["name"] for s in self._stack]
        self.events.append(_jsonable(event))


class RssSampler(threading.Thread):
    def __init__(self, interval: float = 0.01):
        super().__init__(daemon=True)
        import psutil

        self._process = psutil.Process()
        self._interval = interval
        self._halt = threading.Event()
        self.times: list[float] = []
        self.values: list[int] = []

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                rss = self._process.memory_info().rss
            except Exception:
                rss = None
            if rss is not None:
                self.times.append(perf_counter())
                self.values.append(int(rss))
            self._halt.wait(self._interval)

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=2.0)

    def current(self) -> int | None:
        try:
            return int(self._process.memory_info().rss)
        except Exception:
            return None

    def peak(self, t0: float, t1: float) -> int | None:
        if not self.values:
            return None
        lo = bisect.bisect_left(self.times, t0)
        hi = bisect.bisect_right(self.times, t1)
        window = self.values[lo:hi]
        if window:
            return max(window)
        return self.values[min(lo, len(self.values) - 1)]


_READ_CATEGORIES = {
    "_write_filtered_backed": "validation",
    "reopen": "reopen",
    "append_to_anndata": "persist_validation",
    "_refresh_backed_handle": "refresh",
    "subset_anndata": "output_open",
    "apply_filter": "output_open",
    "materialize_backed": "materialize_open",
    "_repack_h5ad": "repack_validation",
    "_child_case": "initial",
}


def _install_instrumentation(rec: Recorder) -> None:
    import anndata
    import anndata.io as anndata_codec

    import actionet.io.anndata_io as anndata_io_mod
    import actionet.io.backed_adapter as adapter_mod
    import actionet.io.checkpoint as checkpoint_mod
    import actionet.io.persist as persist_mod
    import actionet.io.rewrite as rewrite_mod
    import actionet.io.subset as subset_mod
    import actionet.preprocessing.filter as filter_mod

    def wrap(owners, attr, span_name, *, meta=None, post=None):
        original = getattr(owners[0], attr)

        @functools.wraps(original)
        def wrapper(*args, **kwargs):
            details = meta(*args, **kwargs) if meta is not None else {}
            with rec.span(span_name, **details) as span:
                value = original(*args, **kwargs)
                if post is not None:
                    post(span, value, args, kwargs)
                return value

        for owner in owners:
            if getattr(owner, attr, None) is original:
                setattr(owner, attr, wrapper)

    original_read = anndata.read_h5ad

    @functools.wraps(original_read)
    def read_h5ad(*args, **kwargs):
        caller = sys._getframe(1).f_code.co_name
        filename = args[0] if args else kwargs.get("filename")
        backed = kwargs.get("backed", args[1] if len(args) > 1 else None)
        with rec.span(
            "read_h5ad",
            category=_READ_CATEGORIES.get(caller, f"other:{caller}"),
            caller=caller,
            backed=backed,
            file=os.path.basename(os.fspath(filename)),
        ):
            return original_read(*args, **kwargs)

    anndata.read_h5ad = read_h5ad

    original_afr = subset_mod._atomic_filtered_rewrite

    @functools.wraps(original_afr)
    def atomic_filtered_rewrite(*args, **kwargs):
        if kwargs.get("profile_callback") is None:
            kwargs["profile_callback"] = rec.event
        with rec.span("atomic_filtered_rewrite", refresh_source=kwargs.get("refresh_source")):
            return original_afr(*args, **kwargs)

    subset_mod._atomic_filtered_rewrite = atomic_filtered_rewrite
    filter_mod._atomic_filtered_rewrite = atomic_filtered_rewrite

    def flush_meta(adata, *args, **kwargs):
        try:
            pending = (not persist_mod.get_auto_persist(adata)) and bool(
                persist_mod._dirty_tracker.get_dirty(adata)
            )
        except Exception:
            pending = None
        return {"pending_work": pending}

    def plan_meta(source, rows, columns):
        component = sys._getframe(2).f_locals.get("h5_key")
        return {
            "component": component,
            "backed_source": source is not None,
            "rows": len(rows),
            "columns": len(columns),
        }

    def plan_post(span, value, args, kwargs):
        if value is not None:
            route = "native"
        elif args[0] is None:
            route = "python writer (value is in memory, not backed)"
        elif os.environ.get("ACTIONET_BACKED_IO_ENGINE", "auto").strip().lower() == "python":
            route = "python writer (ACTIONET_BACKED_IO_ENGINE=python)"
        else:
            route = "python writer (native preflight declined: auto fallback)"
        span["meta"]["route"] = route

    def commit_post(span, value, args, kwargs):
        span["meta"].update(dataclasses.asdict(value))

    def native_copy_post(span, value, args, kwargs):
        span["meta"]["stats"] = _native_stats_summary(value)

    def elem_meta(store, key, *args, **kwargs):
        return {
            "key": key,
            "parent": getattr(store, "name", None),
            "caller": sys._getframe(2).f_code.co_name,
        }

    wrap([subset_mod], "_flush_pending", "flush_pending", meta=flush_meta)
    wrap([subset_mod, filter_mod], "_write_filtered_backed", "write_filtered_backed")
    wrap([subset_mod], "_ensure_backed_open", "ensure_backed_open")
    wrap([subset_mod], "plan_native_subset", "native_preflight", meta=plan_meta, post=plan_post)
    wrap(
        [subset_mod],
        "execute_native_subset",
        "native_transfer",
        meta=lambda plan, dest, h5_path, **kw: {"component": h5_path},
    )
    wrap([adapter_mod.BackedAnnDataAdapter], "reopen", "adapter_reopen")
    wrap([rewrite_mod.RewriteTransaction], "commit", "transaction_commit", post=commit_post)
    wrap(
        [persist_mod, filter_mod, checkpoint_mod, subset_mod],
        "_refresh_backed_handle",
        "refresh_backed_handle",
    )
    wrap([persist_mod], "_include_all_inmemory_annotations", "include_inmemory_annotations")
    wrap([anndata_io_mod], "append_to_anndata", "append_to_anndata")
    wrap([anndata_io_mod], "collect_annotation_results", "collect_annotation_results")
    wrap([checkpoint_mod], "rewrite_h5ad_payload", "rewrite_h5ad_payload")
    wrap(
        [checkpoint_mod],
        "native_copy_matrix",
        "native_copy_matrix",
        meta=lambda *a, **k: {"component": a[1] if len(a) > 1 else k.get("source_h5_path")},
        post=native_copy_post,
    )
    wrap([anndata_codec], "write_elem", "write_elem", meta=elem_meta)
    wrap(
        [anndata_codec],
        "read_elem",
        "read_elem",
        meta=lambda elem, *a, **k: {"elem": getattr(elem, "name", None)},
    )
    wrap([os], "fsync", "os_fsync", meta=lambda *a, **k: {"caller": sys._getframe(2).f_code.co_name})


def _io_snapshot() -> dict:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    snapshot = {"ru_inblock": usage.ru_inblock, "ru_oublock": usage.ru_oublock}
    try:
        with open("/proc/self/io", encoding="ascii") as handle:
            for line in handle:
                key, _, value = line.partition(":")
                snapshot[key.strip()] = int(value)
    except OSError:
        pass
    return snapshot


def _io_delta(before: dict, after: dict) -> dict:
    return {key: after[key] - before.get(key, 0) for key in after}


def _ru_maxrss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def _slot_inventory(adata) -> dict:
    import numpy as np
    import scipy.sparse as sp

    def describe(value):
        nbytes = None
        if isinstance(value, np.ndarray):
            nbytes = int(value.nbytes)
        elif sp.issparse(value):
            nbytes = int(value.data.nbytes + value.indices.nbytes + value.indptr.nbytes)
        elif hasattr(value, "memory_usage"):
            try:
                nbytes = int(value.memory_usage(deep=False).sum())
            except Exception:
                nbytes = None
        type_name = type(value).__name__
        return {
            "type": type_name,
            "backed": "Dataset" in type_name or hasattr(value, "group"),
            "in_memory_bytes": nbytes,
        }

    inventory = {"X": describe(adata.X), "obs": describe(adata.obs), "var": describe(adata.var)}
    for slot in ("obsm", "varm", "obsp", "varp", "layers"):
        mapping = getattr(adata, slot)
        inventory[slot] = {
            str(key): describe(mapping[key]) for key in mapping if key is not None
        }
    inventory["uns_keys"] = len(adata.uns)
    inventory["raw"] = adata.raw is not None
    return inventory


def _make_selector(np, size: int, fraction, order: str, seed: int):
    if fraction is None:
        return None
    count = min(size, max(1, round(size * float(fraction))))
    rng = np.random.default_rng(seed)
    base = np.sort(rng.choice(size, size=count, replace=False)).astype(np.int64)
    if order == "ordered":
        return base
    if order == "shuffled":
        return rng.permutation(base).astype(np.int64)
    if order == "duplicates":
        extra = rng.choice(base, size=max(1, count // 100), replace=True)
        return np.sort(np.concatenate([base, extra])).astype(np.int64)
    raise ValueError(f"unknown selector order {order!r}")


_STAGE_PEAK_SPANS = {
    "read_h5ad",
    "adapter_reopen",
    "native_transfer",
    "write_filtered_backed",
    "flush_pending",
    "public_call",
    "append_to_anndata",
    "refresh_backed_handle",
    "transaction_commit",
    "rewrite_h5ad_payload",
}


def _child_case(spec: dict) -> dict:
    import warnings

    started = perf_counter()
    import anndata as ad
    import numpy as np

    import actionet
    from actionet import _core
    from actionet.io import persist_updates, set_auto_persist
    from actionet.io.native_h5ad import NativeCapabilityError, backed_io_engine

    timings = {"import_s": perf_counter() - started}
    rec = Recorder(keep_native_spans=bool(spec.get("keep_native_spans")))
    _install_instrumentation(rec)
    sampler = RssSampler()
    sampler.start()
    origin = perf_counter()
    out: dict = {
        "status": "ok",
        "engine_resolved": backed_io_engine(),
        "env": {
            key: os.environ.get(key)
            for key in ("ACTIONET_BACKED_IO_ENGINE", "HDF5_USE_FILE_LOCKING", "OMP_NUM_THREADS")
        },
        "pid": os.getpid(),
    }
    rss_after_import = sampler.current()

    source = spec["source_path"]
    io_start = _io_snapshot()
    t0 = perf_counter()
    adata = ad.read_h5ad(source, backed=spec["open_mode"])
    timings["initial_open_s"] = perf_counter() - t0
    io_open = _io_snapshot()
    rss_after_open = sampler.current()
    out["slots"] = _slot_inventory(adata)

    n_obs, n_vars = int(adata.n_obs), int(adata.n_vars)
    obs_sel = _make_selector(np, n_obs, spec.get("obs_frac"), spec["order"], SELECTOR_SEED)
    var_sel = _make_selector(np, n_vars, spec.get("var_frac"), spec["order"], SELECTOR_SEED + 1)
    if spec["kind"] == "persist":
        expected = (n_obs, n_vars)
    else:
        expected = (
            n_obs if obs_sel is None else int(obs_sel.size),
            n_vars if var_sel is None else int(var_sel.size),
        )
    out["selection"] = {
        "source_shape": [n_obs, n_vars],
        "obs_selected": None if obs_sel is None else int(obs_sel.size),
        "var_selected": None if var_sel is None else int(var_sel.size),
        "obs_unique": None if obs_sel is None else int(np.unique(obs_sel).size),
        "var_unique": None if var_sel is None else int(np.unique(var_sel).size),
    }

    if spec.get("pending"):
        t0 = perf_counter()
        with rec.span("pending_mark"):
            set_auto_persist(adata, False)
            persist_updates(adata, obs={PROBE_COLUMN: np.arange(n_obs, dtype=np.int64)})
        timings["pending_mark_s"] = perf_counter() - t0

    chunk_kwargs = {}
    if spec.get("chunk_size"):
        chunk_kwargs["backed_write_chunk_size"] = int(spec["chunk_size"])

    returned = None
    io_call_start = _io_snapshot()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = perf_counter()
        try:
            with rec.span("public_call", kind=spec["kind"], api=spec["api"]):
                if spec["kind"] == "persist":
                    persist_updates(
                        adata, obs={PROBE_COLUMN: np.arange(n_obs, dtype=np.int64)}
                    )
                elif spec["api"] == "inplace":
                    actionet.subset_anndata(adata, obs_sel, var_sel, inplace=True, **chunk_kwargs)
                else:
                    returned = actionet.subset_anndata(
                        adata,
                        obs_sel,
                        var_sel,
                        inplace=False,
                        output_file=spec["output_path"],
                        **chunk_kwargs,
                    )
        except NativeCapabilityError as exc:
            out.update(status="native_capability_error", error=f"{type(exc).__name__}: {exc}")
            out["traceback"] = traceback.format_exc()
        except (ValueError, TypeError, IndexError, NotImplementedError) as exc:
            out.update(status="unsupported", error=f"{type(exc).__name__}: {exc}")
            out["traceback"] = traceback.format_exc()
        except Exception as exc:
            out.update(status="error", error=f"{type(exc).__name__}: {exc}")
            out["traceback"] = traceback.format_exc()
        timings["public_call_s"] = perf_counter() - t0
    io_call_end = _io_snapshot()

    messages: list[str] = []
    for warning in caught:
        text = f"{warning.category.__name__}: {warning.message}"
        if text not in messages:
            messages.append(text)
    out["warnings"] = messages[:20]

    target = returned if returned is not None else adata
    output_path = spec["output_path"] if spec["api"] == "output_file" and spec["kind"] == "subset" else source
    if out["status"] == "ok":
        out["shape_after"] = [int(target.n_obs), int(target.n_vars)]
        out["expected_shape"] = list(expected)
        out["shape_ok"] = tuple(out["shape_after"]) == tuple(expected)
        if spec["kind"] == "persist":
            out["probe_column_present"] = PROBE_COLUMN in target.obs.columns
    for handle_owner in (returned, adata):
        if handle_owner is None:
            continue
        try:
            handle_owner.file.close()
        except Exception:
            pass
    if out["status"] == "ok":
        out["output_bytes"] = os.path.getsize(output_path)
        try:
            info = dict(_core.h5ad_inspect_matrix(output_path, "/X"))
            out["output_x"] = {"shape": list(info["shape"]), "nnz": int(info["nnz"])}
        except Exception as exc:
            out["output_x"] = {"error": str(exc)}

    sampler.stop()
    stage_peaks: dict[str, int] = {}
    for span in rec.spans:
        if span["name"] not in _STAGE_PEAK_SPANS:
            continue
        key = span["name"]
        if key == "read_h5ad":
            key = f"read_h5ad:{span['meta'].get('category')}"
        peak = sampler.peak(span["t0"], span["t1"])
        if peak is not None:
            stage_peaks[key] = max(stage_peaks.get(key, 0), peak)
    out["rss"] = {
        "ru_maxrss_bytes": _ru_maxrss_bytes(),
        "sampled_peak_bytes": max(sampler.values) if sampler.values else None,
        "after_import_bytes": rss_after_import,
        "after_open_bytes": rss_after_open,
        "stage_peaks_bytes": stage_peaks,
        "samples": len(sampler.values),
    }
    out["io"] = {
        "initial_open": _io_delta(io_start, io_open),
        "public_call": _io_delta(io_call_start, io_call_end),
    }
    out["timings"] = timings
    for span in rec.spans:
        span["t0"] -= origin
        span["t1"] -= origin
    for event in rec.events:
        event["_t"] -= origin
    out["spans"] = sorted(rec.spans, key=lambda s: s["t0"])
    out["events"] = rec.events
    return out


# ---------------------------------------------------------------------------
# Child: environment inventory and content preparation
# ---------------------------------------------------------------------------


def _loaded_images() -> list[str]:
    if sys.platform == "darwin":
        import ctypes

        libc = ctypes.CDLL(None)
        libc._dyld_image_count.restype = ctypes.c_uint32
        libc._dyld_get_image_name.restype = ctypes.c_char_p
        libc._dyld_get_image_name.argtypes = [ctypes.c_uint32]
        return [
            libc._dyld_get_image_name(i).decode()
            for i in range(libc._dyld_image_count())
            if libc._dyld_get_image_name(i)
        ]
    if sys.platform.startswith("linux"):
        paths = set()
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                parts = line.split()
                if len(parts) >= 6 and parts[5].startswith("/"):
                    paths.add(parts[5])
        return sorted(paths)
    return []


def _hdf5_version_of(path: str) -> str | None:
    import ctypes

    try:
        library = ctypes.CDLL(path)
        major, minor, release = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
        if library.H5get_libversion(
            ctypes.byref(major), ctypes.byref(minor), ctypes.byref(release)
        ) < 0:
            return None
        return f"{major.value}.{minor.value}.{release.value}"
    except Exception as exc:
        return f"unavailable ({exc})"


def _linkage_lines(target: str) -> list[str]:
    if sys.platform == "darwin":
        command = ["otool", "-L", target]
    elif sys.platform.startswith("linux"):
        command = ["ldd", target]
    else:
        return []
    try:
        output = subprocess.run(command, capture_output=True, text=True, timeout=30).stdout
    except Exception as exc:
        return [f"{command[0]} failed: {exc}"]
    return [line.strip() for line in output.splitlines()[1:] if "hdf5" in line.lower()]


def _linked_realpaths(lines: list[str]) -> set[str]:
    paths = set()
    for line in lines:
        token = line.split("=>", 1)[1].strip() if "=>" in line else line
        token = token.split(" (", 1)[0].strip()
        if token.startswith("/"):
            paths.add(os.path.realpath(token))
    return paths


def _hdf5_inventory(core_path: str) -> dict:
    import h5py

    h5py_dir = Path(h5py.__file__).resolve().parent
    bundled = sorted(
        {
            str(p)
            for directory in (h5py_dir / ".dylibs", h5py_dir.parent / "h5py.libs")
            if directory.is_dir()
            for p in directory.glob("*hdf5*")
        }
    )
    static = {core_path: _linkage_lines(core_path)}
    for path in bundled:
        static[path] = _linkage_lines(path)
    for extension in sorted(h5py_dir.glob("_objects*.so"))[:1]:
        static[str(extension)] = _linkage_lines(str(extension))

    loaded = []
    seen = set()
    core_targets = _linked_realpaths(static[core_path])
    for image in _loaded_images():
        base = os.path.basename(image)
        if not base.startswith("libhdf5") or base.startswith(("libhdf5_hl", "libhdf5_cpp")):
            continue
        real = os.path.realpath(image)
        if real in seen:
            continue
        seen.add(real)
        if real.startswith(str(h5py_dir)) or "h5py.libs" in real:
            owner = "h5py (bundled)"
        elif real in core_targets:
            owner = "actionet._core"
        else:
            owner = "other"
        loaded.append({"path": image, "realpath": real, "owner": owner, "version": _hdf5_version_of(image)})
    return {
        "h5py_hdf5_version": h5py.version.hdf5_version,
        "h5py_bundled_libs": bundled,
        "static_linkage": static,
        "loaded_libhdf5": loaded,
        "distinct_loaded_libhdf5": len(loaded),
    }


def _native_filter_probe(scratch_dir: str) -> dict:
    import h5py
    import numpy as np

    from actionet import _core
    from actionet.io.native_h5ad import native_layout_capability

    path = os.path.join(scratch_dir, "native_filter_probe.h5ad")
    variants = {"none": {}, "gzip": {"compression": "gzip"}, "lzf": {"compression": "lzf"}}
    results: dict = {}
    try:
        with h5py.File(path, "w") as handle:
            for name, kwargs in variants.items():
                group = handle.create_group(name)
                group.attrs["encoding-type"] = "csr_matrix"
                group.attrs["encoding-version"] = "0.1.0"
                group.attrs["shape"] = np.array([4, 3], dtype=np.int64)
                group.create_dataset("data", data=np.arange(1, 7, dtype=np.float32), chunks=(3,), **kwargs)
                group.create_dataset(
                    "indices", data=np.array([0, 2, 1, 0, 1, 2], dtype=np.int32), chunks=(3,), **kwargs
                )
                group.create_dataset("indptr", data=np.array([0, 2, 3, 5, 6], dtype=np.int64))
        for name in variants:
            entry: dict = {}
            try:
                info = dict(_core.h5ad_inspect_matrix(path, f"/{name}"))
                entry["filters"] = sorted(
                    {
                        (str(f.get("name")), int(f.get("id")), bool(f.get("decode_available")),
                         bool(f.get("encode_available")))
                        for dataset in info.get("datasets", [])
                        for f in dataset.get("filters", [])
                    }
                )
                capable, reason = native_layout_capability(info, preserve_layout=True)
                entry["native_capable_preserve_layout"] = capable
                entry["reason"] = reason
            except Exception as exc:
                entry["inspect_error"] = f"{type(exc).__name__}: {exc}"
            destination = f"{path}.{name}.out"
            try:
                with h5py.File(destination, "w"):
                    pass
                _core.h5ad_subset_matrix(
                    path,
                    f"/{name}",
                    destination,
                    f"/{name}",
                    np.array([0, 2], dtype=np.int64),
                    None,
                    max_buffer_bytes=MIB,
                    gap_merge_bytes=1024,
                    max_rows_per_batch=16,
                    preserve_layout=False,
                    collect_span_stats=False,
                )
                entry["native_decode_transfer"] = "ok"
            except Exception as exc:
                entry["native_decode_transfer"] = f"failed: {type(exc).__name__}: {exc}"
            finally:
                if os.path.exists(destination):
                    os.unlink(destination)
            results[name] = entry
    finally:
        if os.path.exists(path):
            os.unlink(path)
    return results


def _storage_bytes(obj) -> int:
    import h5py

    if isinstance(obj, h5py.Dataset):
        return int(obj.id.get_storage_size())
    total = 0

    def visit(_name, item):
        nonlocal total
        if isinstance(item, h5py.Dataset):
            total += int(item.id.get_storage_size())

    obj.visititems(visit)
    return total


def _axis_length(group) -> int:
    index_name = group.attrs.get("_index", "_index")
    if isinstance(index_name, bytes):
        index_name = index_name.decode()
    return int(group[index_name].shape[0])


def _input_inventory(path: str) -> dict:
    import h5py

    from actionet import _core
    from actionet.io.checkpoint import _collect_h5ad_matrix_paths
    from actionet.io.native_h5ad import native_layout_capability

    inventory: dict = {"path": path, "file_bytes": os.path.getsize(path)}
    with h5py.File(path, "r") as handle:
        inventory["root_attrs"] = {k: _jsonable(v) for k, v in handle.attrs.items()}
        inventory["storage_bytes"] = {key: _storage_bytes(handle[key]) for key in handle}
        inventory["n_obs"] = _axis_length(handle["obs"])
        inventory["n_vars"] = _axis_length(handle["var"])
        inventory["obs_columns"] = len(handle["obs"].attrs.get("column-order", []))
        inventory["var_columns"] = len(handle["var"].attrs.get("column-order", []))
        inventory["groups"] = {
            key: sorted(handle[key].keys())
            for key in ("obsm", "varm", "obsp", "varp", "layers", "uns", "raw")
            if key in handle and isinstance(handle[key], h5py.Group)
        }
        matrix_paths = _collect_h5ad_matrix_paths(handle)

    matrices: dict = {}
    for matrix_path in matrix_paths:
        try:
            info = dict(_core.h5ad_inspect_matrix(path, matrix_path))
        except Exception as exc:
            matrices[matrix_path] = {"inspect_error": f"{type(exc).__name__}: {exc}"}
            continue
        capable, reason = native_layout_capability(info, preserve_layout=True)
        matrices[matrix_path] = {
            "encoding": info.get("encoding"),
            "shape": list(info.get("shape", [])),
            "nnz": info.get("nnz"),
            "chunked": info.get("chunked"),
            "filtered": info.get("filtered"),
            "logical_bytes": info.get("logical_bytes"),
            "stored_bytes": info.get("stored_bytes"),
            "datasets": [
                {
                    "name": d.get("name"),
                    "dtype": d.get("dtype"),
                    "shape": list(d.get("shape", [])),
                    "layout": d.get("layout"),
                    "chunks": list(d.get("chunks", []) or []),
                    "filters": [
                        f"{f.get('name') or f.get('id')} (decode={f.get('decode_available')})"
                        for f in d.get("filters", [])
                    ],
                }
                for d in info.get("datasets", [])
            ],
            "native_capable": capable,
            "native_reason": reason,
        }
    inventory["matrices"] = matrices
    return inventory


def _child_inventory(spec: dict) -> dict:
    from importlib import metadata

    import h5py
    import psutil

    from actionet import _core

    versions = {"python": sys.version.split()[0]}
    for package in ("numpy", "scipy", "anndata", "h5py", "psutil", "pandas", "actionet"):
        try:
            versions[package] = metadata.version(package)
        except Exception:
            versions[package] = None
    memory = psutil.virtual_memory()
    return {
        "status": "ok",
        "inventory": {
            "versions": versions,
            "platform": {
                "system": platform.system(),
                "release": platform.release(),
                "machine": platform.machine(),
                "platform": platform.platform(),
                "cpu_count": os.cpu_count(),
                "ram_total_bytes": memory.total,
                "ram_available_bytes": memory.available,
            },
            "core_path": _core.__file__,
            "hdf5": _hdf5_inventory(_core.__file__),
            "h5py_filters": {
                "lzf_32000": bool(h5py.h5z.filter_avail(LZF_FILTER_ID)),
                "gzip_1": bool(h5py.h5z.filter_avail(1)),
                "shuffle_2": bool(h5py.h5z.filter_avail(2)),
            },
            "native_filter_probe": _native_filter_probe(spec["scratch_dir"]),
            "input": _input_inventory(spec["input_path"]),
        },
    }


def _child_prepare(spec: dict) -> dict:
    import h5py
    import numpy as np

    started = perf_counter()
    path = spec["path"]
    variant = spec["variant"]
    details: dict = {"variant": variant}
    with h5py.File(path, "r+") as handle:
        if variant == "stripped":
            removed = {}
            for group_name in ("obsp", "varp", "layers"):
                if group_name not in handle:
                    continue
                for key in list(handle[group_name].keys()):
                    removed[f"{group_name}/{key}"] = _storage_bytes(handle[group_name][key])
                    del handle[group_name][key]
            details["removed_bytes"] = removed
        elif variant == "augmented":
            n_obs = _axis_length(handle["obs"])
            x_bytes = _storage_bytes(handle["X"])
            ratio = float(spec["obsp_ratio"])
            per_row = max(1, min(n_obs - 1, round(ratio * x_bytes / (12.0 * n_obs))))
            nnz = n_obs * per_row
            index_dtype = np.int32 if max(n_obs, nnz) <= np.iinfo(np.int32).max else np.int64
            if "obsp" not in handle:
                group = handle.create_group("obsp")
                group.attrs["encoding-type"] = "dict"
                group.attrs["encoding-version"] = "0.1.0"
            obsp = handle["obsp"]
            if SYNTHETIC_OBSP_KEY in obsp:
                del obsp[SYNTHETIC_OBSP_KEY]
            graph = obsp.create_group(SYNTHETIC_OBSP_KEY)
            graph.attrs["encoding-type"] = "csr_matrix"
            graph.attrs["encoding-version"] = "0.1.0"
            graph.attrs["shape"] = np.array([n_obs, n_obs], dtype=np.int64)
            data = graph.create_dataset("data", shape=(nnz,), dtype=np.float64, chunks=True)
            indices = graph.create_dataset("indices", shape=(nnz,), dtype=index_dtype, chunks=True)
            rng = np.random.default_rng(SELECTOR_SEED + 7)
            offsets = np.sort(rng.choice(np.arange(1, n_obs), size=per_row, replace=False))
            rows_per_block = max(1, (8 * MIB) // per_row)
            for start in range(0, n_obs, rows_per_block):
                stop = min(n_obs, start + rows_per_block)
                rows = np.arange(start, stop, dtype=np.int64)
                columns = np.sort((rows[:, None] + offsets[None, :]) % n_obs, axis=1)
                lo, hi = start * per_row, stop * per_row
                indices[lo:hi] = columns.ravel().astype(index_dtype)
                data[lo:hi] = rng.random(hi - lo)
            graph.create_dataset(
                "indptr", data=(np.arange(n_obs + 1, dtype=np.int64) * per_row).astype(index_dtype)
            )
            details.update(
                obsp_key=f"obsp/{SYNTHETIC_OBSP_KEY}",
                obsp_ratio=ratio,
                nnz_per_row=per_row,
                obsp_nnz=nnz,
                obsp_stored_bytes=_storage_bytes(graph),
                x_stored_bytes=x_bytes,
            )
            if spec.get("add_layer"):
                if "layers" not in handle:
                    layers = handle.create_group("layers")
                    layers.attrs["encoding-type"] = "dict"
                    layers.attrs["encoding-version"] = "0.1.0"
                layers = handle["layers"]
                if SYNTHETIC_LAYER_KEY in layers:
                    del layers[SYNTHETIC_LAYER_KEY]
                handle.copy("X", layers, name=SYNTHETIC_LAYER_KEY)
                details["layer_key"] = f"layers/{SYNTHETIC_LAYER_KEY}"
                details["layer_stored_bytes"] = _storage_bytes(layers[SYNTHETIC_LAYER_KEY])
        else:
            raise ValueError(f"unknown content variant {variant!r}")
    details["seconds"] = perf_counter() - started
    return {"status": "ok", "prepare": details}


def _child_main(spec_path: str, result_path: str) -> int:
    spec = json.loads(Path(spec_path).read_text())
    try:
        if spec["kind"] == "inventory":
            result = _child_inventory(spec)
        elif spec["kind"] == "prepare":
            result = _child_prepare(spec)
        else:
            result = _child_case(spec)
    except BaseException as exc:
        result = {
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    _write_json(Path(result_path), result)
    return 0


# ---------------------------------------------------------------------------
# Parent: stage accounting (also used by the report renderer)
# ---------------------------------------------------------------------------


def _outside(span: dict, *names: str) -> bool:
    return not any(name in span["parents"] for name in names)


def compute_buckets(record: dict) -> dict:
    """Split one subset's public-call wall time into non-overlapping buckets."""
    spans = record.get("spans") or []
    events = record.get("events") or []
    timings = record.get("timings") or {}
    e2e = float(timings.get("public_call_s") or 0.0)

    def total(name, predicate=lambda s: True):
        return sum(s["seconds"] for s in spans if s["name"] == name and predicate(s))

    native = [e for e in events if e.get("event") == "native_matrix_component"]

    def native_sum(predicate, key):
        return sum(float(e.get(key) or 0.0) for e in native if predicate(e))

    def is_x(event):
        return event.get("component") == "X"

    def not_x(event):
        return not is_x(event)

    native_x = native_sum(is_x, "total_s")
    native_x_fsync = native_sum(is_x, "destination_fsync_seconds")
    native_other = native_sum(not_x, "total_s")
    native_other_fsync = native_sum(not_x, "destination_fsync_seconds")
    python_writer = (
        sum(float(e.get("total_s") or 0.0) for e in events if e.get("event") == "component")
        + sum(
            float(e.get("total_s") or 0.0)
            for e in events
            if e.get("event") == "component_flush" and e.get("kind") == "matrix"
        )
        + sum(float(e.get("close_s") or 0.0) for e in events if e.get("event") == "close")
    )
    validation = total(
        "read_h5ad",
        lambda s: s["meta"].get("category") == "validation" and _outside(s, "flush_pending"),
    )
    reopen = total(
        "adapter_reopen", lambda s: _outside(s, "flush_pending", "adapter_reopen")
    )
    output_open = total("read_h5ad", lambda s: s["meta"].get("category") == "output_open")
    flush = total("flush_pending", lambda s: _outside(s, "flush_pending"))
    commits = [
        s for s in spans if s["name"] == "transaction_commit" and _outside(s, "flush_pending")
    ]
    commit_fsync = sum(
        float(s["meta"].get("temp_fsync_seconds") or 0.0)
        + float(s["meta"].get("parent_fsync_seconds") or 0.0)
        for s in commits
    )
    commit_rest = sum(s["seconds"] for s in commits) - commit_fsync
    preflight = total("native_preflight", lambda s: _outside(s, "flush_pending"))

    buckets = {
        "native_x_transfer_s": native_x - native_x_fsync,
        "native_other_transfer_s": native_other - native_other_fsync,
        "eager_validation_s": validation,
        "eager_reopen_s": reopen + output_open,
        "python_non_x_writer_s": python_writer,
        "flush_pending_s": flush,
        "fsync_s": commit_fsync + native_x_fsync + native_other_fsync,
        "native_preflight_s": preflight,
        "commit_other_s": commit_rest,
    }
    buckets["other_s"] = e2e - sum(buckets.values())
    initial = float(timings.get("initial_open_s") or 0.0)
    buckets.update(
        public_call_s=e2e,
        initial_open_s=initial,
        eager_total_s=initial + validation + reopen + output_open,
        native_x_with_fsync_s=native_x,
        e2e_over_native_x=(e2e / native_x) if native_x > 0 else None,
    )
    return buckets


def persist_breakdown(record: dict, root: str) -> dict:
    """Break down a persist-style rewrite nested under span ``root``."""
    spans = record.get("spans") or []
    roots = [s for s in spans if s["name"] == root and _outside(s, root)]
    if not roots:
        return {}
    root_total = sum(s["seconds"] for s in roots)
    inside = [s for s in spans if root in s["parents"]]

    def total(name, predicate=lambda s: True):
        return sum(s["seconds"] for s in inside if s["name"] == name and predicate(s))

    copies = [s for s in inside if s["name"] == "native_copy_matrix"]
    copy_seconds = sum(s["seconds"] for s in copies)
    copy_fsync = sum(
        float((s["meta"].get("stats") or {}).get("destination_fsync_seconds") or 0.0)
        for s in copies
    )
    codec = [
        s
        for s in inside
        if s["name"] in {"write_elem", "read_elem"}
        and "append_to_anndata" in s["parents"]
        and _outside(s, "write_elem", "read_elem")
    ]
    commits = [s for s in inside if s["name"] == "transaction_commit"]
    commit_fsync = sum(
        float(s["meta"].get("temp_fsync_seconds") or 0.0)
        + float(s["meta"].get("parent_fsync_seconds") or 0.0)
        for s in commits
    )
    breakdown = {
        "rewrite_python_copy_s": total("rewrite_h5ad_payload") - copy_seconds,
        "rewrite_native_copy_s": copy_seconds - copy_fsync,
        "annotation_codec_s": sum(s["seconds"] for s in codec),
        "validation_s": total(
            "read_h5ad", lambda s: s["meta"].get("category") == "persist_validation"
        ),
        "fsync_s": commit_fsync + copy_fsync,
        "commit_other_s": sum(s["seconds"] for s in commits) - commit_fsync,
        "refresh_reopen_s": total("refresh_backed_handle"),
        "collect_include_s": total("include_inmemory_annotations")
        + total("collect_annotation_results"),
    }
    breakdown["other_s"] = root_total - sum(breakdown.values())
    breakdown["total_s"] = root_total
    breakdown["append_to_anndata_s"] = total("append_to_anndata")
    breakdown["native_copy_by_component"] = {
        str(s["meta"].get("component")): s["seconds"] for s in copies
    }
    breakdown["codec_by_key"] = {}
    for s in codec:
        parts = (s["meta"].get("parent"), s["meta"].get("key") or s["meta"].get("elem"))
        path = "/".join(str(p).strip("/") for p in parts if p and str(p).strip("/"))
        label = f"{s['name']} /{path}"
        breakdown["codec_by_key"][label] = breakdown["codec_by_key"].get(label, 0.0) + s["seconds"]
    return breakdown


def summarize_case(record: dict) -> dict:
    """Drop raw spans/events and keep what the report needs."""
    summary = {
        key: record.get(key)
        for key in (
            "case",
            "repeat",
            "status",
            "reason",
            "error",
            "input_prep",
            "cache_prep",
            "timings",
            "rss",
            "io",
            "slots",
            "selection",
            "shape_after",
            "expected_shape",
            "shape_ok",
            "probe_column_present",
            "output_bytes",
            "output_x",
            "warnings",
            "parent",
            "load",
            "engine_resolved",
            "env",
        )
        if key in record
    }
    if record.get("traceback"):
        summary["traceback_tail"] = record["traceback"].strip().splitlines()[-6:]
    if record.get("status") != "ok":
        return summary
    spans = record.get("spans") or []
    events = record.get("events") or []
    if record["case"]["kind"] == "subset":
        summary["buckets"] = compute_buckets(record)
    if record["case"]["kind"] == "persist":
        summary["persist"] = persist_breakdown(record, "public_call")
    if record["case"].get("pending"):
        summary["flush_breakdown"] = persist_breakdown(record, "flush_pending")
    native_x = [
        e for e in events if e.get("event") == "native_matrix_component" and e.get("component") == "X"
    ]
    if native_x:
        event = native_x[-1]
        summary["native_x"] = {
            key: event.get(key) for key in ("total_s", "spans_summary") + _NATIVE_STAT_KEYS
        }
        source = event.get("source") or {}
        destination = event.get("destination") or {}
        summary["native_x"].update(
            source_stored_bytes=source.get("stored_bytes"),
            output_shape=destination.get("shape"),
            output_nnz=destination.get("nnz"),
        )
    forced_python = record["case"].get("engine") == "python"
    summary["routes"] = []
    for s in spans:
        if s["name"] != "native_preflight" or not _outside(s, "flush_pending"):
            continue
        route = s["meta"].get("route", "error" if s.get("error") else None)
        if forced_python and route and "auto fallback" in route:
            route = "python writer (ACTIONET_BACKED_IO_ENGINE=python)"
        summary["routes"].append(
            {
                "component": s["meta"].get("component"),
                "route": route,
                "error": s.get("error"),
                "seconds": s["seconds"],
            }
        )
    summary["python_writer_components"] = [
        {"component": e.get("component"), "kind": e.get("kind"), "total_s": e.get("total_s")}
        for e in events
        if e.get("event") == "component"
        or (e.get("event") == "component_flush" and e.get("kind") == "matrix")
    ]
    summary["read_h5ad_calls"] = [
        {
            "category": s["meta"].get("category"),
            "seconds": s["seconds"],
            "under": [p for p in s["parents"] if p in {"flush_pending", "public_call", "adapter_reopen"}],
        }
        for s in spans
        if s["name"] == "read_h5ad"
    ]
    summary["fsync_calls"] = {
        "count": sum(1 for s in spans if s["name"] == "os_fsync"),
        "seconds": sum(s["seconds"] for s in spans if s["name"] == "os_fsync"),
    }
    return summary


def event_schema(records: list[dict]) -> dict:
    schema: dict[str, set] = {}
    for record in records:
        for event in record.get("events") or []:
            keys = schema.setdefault(str(event.get("event")), set())
            keys.update(k for k in event if not k.startswith("_"))
    return {name: sorted(keys) for name, keys in sorted(schema.items())}


# ---------------------------------------------------------------------------
# Parent: orchestration
# ---------------------------------------------------------------------------


def _git_state(path: Path) -> dict:
    def run(*args):
        try:
            return subprocess.run(
                ["git", "-C", str(path), *args], capture_output=True, text=True, timeout=30
            ).stdout.strip()
        except Exception:
            return ""

    porcelain = run("status", "--porcelain")
    return {
        "sha": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty_entries": len([line for line in porcelain.splitlines() if line.strip()]),
    }


def _clone_file(source: Path, destination: Path) -> tuple[bool, str]:
    if sys.platform == "darwin":
        command, how = ["cp", "-c", str(source), str(destination)], "APFS clonefile (cp -c)"
    elif sys.platform.startswith("linux"):
        command = ["cp", "--reflink=always", str(source), str(destination)]
        how = "reflink (cp --reflink=always)"
    else:
        return False, "no copy-on-write clone support on this platform"
    proc = subprocess.run(command, capture_output=True, text=True)
    if proc.returncode != 0:
        destination.unlink(missing_ok=True)
        return False, proc.stderr.strip() or f"{command[0]} exited {proc.returncode}"
    return True, how


def _copy_file(source: Path, destination: Path, method: str) -> dict:
    started = perf_counter()
    if method == "clone":
        ok, how = _clone_file(source, destination)
        if not ok:
            raise RuntimeError(f"clone of {source} failed: {how}")
    else:
        shutil.copyfile(source, destination)
        how = "full copy (shutil.copyfile)"
    return {"method": how, "seconds": perf_counter() - started, "path": str(destination)}


def _sudo_noninteractive() -> bool:
    if shutil.which("sudo") is None:
        return False
    try:
        return subprocess.run(["sudo", "-n", "true"], capture_output=True, timeout=10).returncode == 0
    except Exception:
        return False


def _cold_cache_capability() -> tuple[bool, str]:
    root = hasattr(os, "geteuid") and os.geteuid() == 0
    if sys.platform == "darwin":
        if root:
            return True, "`purge` as root"
        if _sudo_noninteractive():
            return True, "`sudo -n purge`"
        return False, "macOS `purge` needs root and `sudo -n` is unavailable; cold-cache cases skipped"
    if sys.platform.startswith("linux"):
        if root:
            return True, "`sync; echo 3 > /proc/sys/vm/drop_caches` as root"
        if _sudo_noninteractive():
            return True, "`sudo -n` write to /proc/sys/vm/drop_caches"
        return False, "dropping the Linux page cache needs root and `sudo -n` is unavailable; cold-cache cases skipped"
    return False, "cold cache is not supported on this platform"


def _drop_caches() -> tuple[bool, str]:
    root = os.geteuid() == 0
    if sys.platform == "darwin":
        command = ["purge"] if root else ["sudo", "-n", "purge"]
    else:
        subprocess.run(["sync"], check=False)
        shell = "sync; echo 3 > /proc/sys/vm/drop_caches"
        command = ["sh", "-c", shell] if root else ["sudo", "-n", "sh", "-c", shell]
    proc = subprocess.run(command, capture_output=True, text=True)
    return proc.returncode == 0, (proc.stderr.strip() or "ok")


def _prewarm(path: Path) -> float:
    started = perf_counter()
    buffer = bytearray(64 * MIB)
    with open(path, "rb", buffering=0) as handle:
        while handle.readinto(buffer):
            pass
    return perf_counter() - started


def _system_load() -> dict:
    load = {}
    try:
        load["loadavg"] = list(os.getloadavg())
    except OSError:
        load["loadavg"] = None
    try:
        import psutil

        load["cpu_percent_since_last"] = psutil.cpu_percent(interval=None)
        load["ram_available_bytes"] = psutil.virtual_memory().available
    except Exception:
        pass
    return load


def _detect_tools(args) -> dict:
    linux = sys.platform.startswith("linux")
    root = os.geteuid() == 0
    pyspy = shutil.which("py-spy") or (
        str(Path(sys.executable).parent / "py-spy")
        if (Path(sys.executable).parent / "py-spy").exists()
        else None
    )
    memray = importlib.util.find_spec("memray") is not None
    tools = {
        "py-spy": {
            "requested": args.with_pyspy,
            "available": bool(pyspy) and (linux or root),
            "path": pyspy,
            "note": (
                "not installed in this environment"
                if not pyspy
                else ("macOS py-spy needs root" if not (linux or root) else "")
            ),
        },
        "memray": {
            "requested": args.with_memray,
            "available": memray,
            "note": "" if memray else "not installed in this environment",
        },
        "strace": {
            "requested": args.strace,
            "available": linux and shutil.which("strace") is not None,
            "note": "" if linux else "Linux only",
        },
        "perf": {
            "requested": args.with_perf,
            "available": linux and shutil.which("perf") is not None,
            "note": "" if linux else "Linux only",
        },
        "iostat": {
            "requested": args.with_iostat,
            "available": shutil.which("iostat") is not None,
            "note": "",
        },
    }
    for tool in tools.values():
        if tool["requested"] and not tool["available"] and not tool["note"]:
            tool["note"] = "not found on PATH"
    return tools


def _watch_process_tree(proc: subprocess.Popen, timeout: float) -> tuple[int, bool]:
    try:
        import psutil

        root = psutil.Process(proc.pid)
    except Exception:
        root = None
    peak = 0
    timed_out = False
    deadline = time.monotonic() + timeout
    while proc.poll() is None:
        if time.monotonic() > deadline:
            proc.kill()
            timed_out = True
            break
        if root is not None:
            try:
                total = root.memory_info().rss + sum(
                    child.memory_info().rss for child in root.children(recursive=True)
                )
                peak = max(peak, int(total))
            except Exception:
                pass
        time.sleep(0.05)
    proc.wait()
    return peak, timed_out


def _run_child(
    spec: dict,
    work_dir: Path,
    *,
    env: dict | None = None,
    timeout: float = 7200.0,
    wrapper=None,
    iostat_log: Path | None = None,
) -> tuple[dict, dict]:
    tag = spec.get("tag", spec["kind"])
    work_dir.mkdir(parents=True, exist_ok=True)
    spec_path = work_dir / f"spec_{tag}.json"
    result_path = work_dir / f"result_{tag}.json"
    log_path = work_dir / f"child_{tag}.log"
    result_path.unlink(missing_ok=True)
    _write_json(spec_path, spec)
    command = [sys.executable, str(SCRIPT_PATH), "--_child", str(spec_path), str(result_path)]
    if wrapper is not None:
        command = wrapper(command)
    iostat = None
    if iostat_log is not None:
        iostat_cmd = ["iostat", "-x", "1"] if sys.platform.startswith("linux") else ["iostat", "-d", "-w", "1"]
        iostat = subprocess.Popen(iostat_cmd, stdout=open(iostat_log, "w"), stderr=subprocess.STDOUT)
    started = perf_counter()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            command, env=env or os.environ.copy(), stdout=log, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT)
        )
        peak, timed_out = _watch_process_tree(proc, timeout)
    wall = perf_counter() - started
    if iostat is not None:
        iostat.terminate()
        iostat.wait(timeout=10)
    if result_path.exists():
        result = json.loads(result_path.read_text())
    else:
        result = {
            "status": "error",
            "error": f"child exited with code {proc.returncode} without writing a result"
            + (" (timed out)" if timed_out else ""),
        }
    log_lines = log_path.read_text(errors="replace").splitlines()
    meta = {
        "command": command,
        "returncode": proc.returncode,
        "timed_out": timed_out,
        "wall_s": wall,
        "tree_peak_rss_bytes": peak,
        "log_tail": log_lines[-25:],
        "log_path": str(log_path),
    }
    return result, meta


def _child_env(case: Case) -> dict:
    env = os.environ.copy()
    env["ACTIONET_BACKED_IO_ENGINE"] = case.engine
    env["PYTHONUNBUFFERED"] = "1"
    env.update({key: str(value) for key, value in case.env.items()})
    return env


@dataclass
class RunContext:
    args: argparse.Namespace
    input_path: Path
    label: str
    run_dir: Path
    scratch_dir: Path
    copy_method: str
    copy_note: str
    bases: dict
    base_notes: dict
    cold_permitted: bool
    cold_note: str
    tools: dict


def _skip_reason(ctx: RunContext, case: Case) -> str | None:
    if case.content not in ctx.bases:
        return ctx.base_notes.get(case.content, f"content variant {case.content!r} unavailable")
    if case.needs_writable and ctx.copy_method == "none":
        return (
            "needs a writable copy of the input, but no copy-on-write clone is available "
            "and full copies are disabled (pass --copy-method full)"
        )
    if case.cache == "cold" and not ctx.cold_permitted:
        return ctx.cold_note
    return None


def _prepare_case_input(ctx: RunContext, case: Case, case_dir: Path) -> tuple[Path, str, dict]:
    base = Path(ctx.bases[case.content])
    if ctx.copy_method == "clone" or case.needs_writable:
        destination = case_dir / "input.h5ad"
        return destination, "r+", _copy_file(base, destination, ctx.copy_method)
    return base, "r", {"method": "read-only source (no copy)", "seconds": 0.0, "path": str(base)}


def _prepare_cache(ctx: RunContext, case: Case, source: Path) -> dict:
    if case.cache == "cold":
        ok, note = _drop_caches()
        return {"mode": "cold" if ok else "cold (drop failed)", "note": note}
    policy = ctx.args.prewarm
    size = source.stat().st_size
    try:
        import psutil

        available = psutil.virtual_memory().available
    except Exception:
        available = 0
    if policy == "never" or (policy == "auto" and size > 0.5 * available):
        return {
            "mode": "warm (not pre-read)",
            "note": f"file {size / 1e9:.1f} GB vs {available / 1e9:.1f} GB available RAM",
        }
    return {"mode": "warm (pre-read)", "seconds": _prewarm(source), "bytes": size}


def _print_case_line(summary: dict) -> None:
    case = summary["case"]
    status = summary.get("status")
    head = f"[{case['case_id']} r{summary.get('repeat', 0)}] {status}"
    if status == "skipped":
        print(f"{head}: {summary.get('reason')}", flush=True)
        return
    if status != "ok":
        print(f"{head}: {summary.get('error')}", flush=True)
        return
    timings = summary.get("timings", {})
    rss = (summary.get("rss") or {}).get("ru_maxrss_bytes") or 0
    parts = [f"E2E={timings.get('public_call_s', 0):.2f}s", f"open={timings.get('initial_open_s', 0):.2f}s"]
    buckets = summary.get("buckets")
    if buckets:
        parts += [
            f"nativeX={buckets['native_x_transfer_s']:.2f}s",
            f"valid={buckets['eager_validation_s']:.2f}s",
            f"reopen={buckets['eager_reopen_s']:.2f}s",
            f"pyw={buckets['python_non_x_writer_s']:.2f}s",
            f"flush={buckets['flush_pending_s']:.2f}s",
            f"fsync={buckets['fsync_s']:.2f}s",
            f"other={buckets['other_s']:.2f}s",
        ]
    persist = summary.get("persist")
    if persist:
        parts += [f"{k}={v:.2f}s" for k, v in persist.items() if isinstance(v, float) and k != "total_s"]
    parts.append(f"maxrss={rss / 1e6:.0f}MB")
    print(f"{head}: " + " ".join(parts), flush=True)


def _run_case(ctx: RunContext, case: Case, repeat: int) -> dict:
    record: dict = {"case": asdict(case), "repeat": repeat}
    reason = _skip_reason(ctx, case)
    if reason:
        record.update(status="skipped", reason=reason)
        return record
    tag = f"{case.case_id}_r{repeat}"
    case_dir = ctx.scratch_dir / tag
    case_dir.mkdir(parents=True, exist_ok=True)
    try:
        source, mode, prep = _prepare_case_input(ctx, case, case_dir)
        record["input_prep"] = prep
        record["cache_prep"] = _prepare_cache(ctx, case, source)
        spec = {
            "kind": case.kind,
            "tag": tag,
            "obs_frac": case.obs_frac,
            "var_frac": case.var_frac,
            "order": case.order,
            "api": case.api,
            "pending": case.pending,
            "source_path": str(source),
            "open_mode": mode,
            "output_path": str(case_dir / "output.h5ad"),
            "chunk_size": ctx.args.chunk_size,
            "keep_native_spans": ctx.args.keep_spans,
        }
        load_before = _system_load()
        iostat_log = (
            ctx.run_dir / "cases" / f"{tag}.iostat.txt"
            if ctx.args.with_iostat and ctx.tools["iostat"]["available"]
            else None
        )
        result, meta = _run_child(
            spec,
            case_dir,
            env=_child_env(case),
            timeout=ctx.args.case_timeout,
            iostat_log=iostat_log,
        )
        record.update(result)
        record["parent"] = meta
        record["load"] = {"before": load_before, "after": _system_load()}
        shutil.copyfile(meta["log_path"], ctx.run_dir / "cases" / f"{tag}.log")
    except Exception as exc:
        record.update(status="error", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    finally:
        if not ctx.args.keep_outputs:
            shutil.rmtree(case_dir, ignore_errors=True)
    return record


def _sampling_wrappers(ctx: RunContext, artifact_prefix: Path) -> list[tuple[str, object, list[str]]]:
    wrappers = []
    tools = ctx.tools
    prefix = str(artifact_prefix)
    if tools["py-spy"]["requested"] and tools["py-spy"]["available"]:
        out = prefix + ".pyspy.speedscope.json"
        wrappers.append(
            (
                "py-spy",
                lambda cmd, out=out: [tools["py-spy"]["path"], "record", "--native", "-r", "200",
                                      "-f", "speedscope", "-o", out, "--", *cmd],
                [out],
            )
        )
    if tools["memray"]["requested"] and tools["memray"]["available"]:
        out = prefix + ".memray.bin"
        wrappers.append(
            (
                "memray",
                lambda cmd, out=out: [sys.executable, "-m", "memray", "run", "--native", "-f", "-o", out, *cmd[1:]],
                [out],
            )
        )
    if tools["strace"]["requested"] and tools["strace"]["available"]:
        out = prefix + ".strace.txt"
        wrappers.append(
            (
                "strace",
                lambda cmd, out=out: ["strace", "-f", "-c", "-e", "trace=pread64,pwrite64,fsync,fdatasync",
                                      "-o", out, *cmd],
                [out],
            )
        )
    if tools["perf"]["requested"] and tools["perf"]["available"]:
        out = prefix + ".perf.data"
        wrappers.append(
            (
                "perf",
                lambda cmd, out=out: ["perf", "record", "-F", "99", "-g", "--call-graph", "dwarf,16384",
                                      "-o", out, "--", *cmd],
                [out],
            )
        )
    return wrappers


def _run_sampling_passes(ctx: RunContext, cases: list[Case]) -> list[dict]:
    requested = [name for name, tool in ctx.tools.items() if tool["requested"] and name != "iostat"]
    if not requested:
        return []
    if ctx.args.sample_cases:
        wanted = [c.strip() for c in ctx.args.sample_cases.split(",") if c.strip()]
    else:
        ids = [c.case_id for c in cases]
        wanted = [next((c for c in ("obs999_ordered", "obs50_ordered", "obs05_ordered") if c in ids), ids[0])]
    by_id = {c.case_id: c for c in cases}
    samples = []
    for case_id in wanted:
        case = by_id.get(case_id)
        if case is None or _skip_reason(ctx, case):
            samples.append({"case_id": case_id, "status": "skipped", "reason": "case unavailable"})
            continue
        prefix = ctx.run_dir / "samples" / case_id
        prefix.parent.mkdir(parents=True, exist_ok=True)
        for name, wrapper, artifacts in _sampling_wrappers(ctx, prefix):
            tag = f"{case_id}_{name}"
            case_dir = ctx.scratch_dir / tag
            case_dir.mkdir(parents=True, exist_ok=True)
            entry = {"case_id": case_id, "tool": name, "artifacts": artifacts}
            try:
                source, mode, _prep = _prepare_case_input(ctx, case, case_dir)
                _prepare_cache(ctx, case, source)
                spec = {
                    "kind": case.kind, "tag": tag, "obs_frac": case.obs_frac, "var_frac": case.var_frac,
                    "order": case.order, "api": case.api, "pending": case.pending,
                    "source_path": str(source), "open_mode": mode,
                    "output_path": str(case_dir / "output.h5ad"), "chunk_size": ctx.args.chunk_size,
                    "keep_native_spans": False,
                }
                result, meta = _run_child(
                    spec, case_dir, env=_child_env(case), timeout=ctx.args.case_timeout, wrapper=wrapper
                )
                entry.update(
                    status=result.get("status"),
                    public_call_s=(result.get("timings") or {}).get("public_call_s"),
                    returncode=meta["returncode"],
                    log_tail=meta["log_tail"][-8:],
                )
                if name == "memray" and Path(artifacts[0]).exists():
                    stats = subprocess.run(
                        [sys.executable, "-m", "memray", "stats", artifacts[0]], capture_output=True, text=True
                    )
                    stats_path = prefix.with_suffix(".memray_stats.txt")
                    stats_path.write_text(stats.stdout + stats.stderr)
                    entry["artifacts"].append(str(stats_path))
                if name == "perf" and Path(artifacts[0]).exists():
                    report = subprocess.run(
                        ["perf", "report", "--stdio", "--no-children", "--percent-limit", "1", "-i", artifacts[0]],
                        capture_output=True,
                        text=True,
                    )
                    report_path = prefix.with_suffix(".perf_report.txt")
                    report_path.write_text(report.stdout + report.stderr)
                    entry["artifacts"].append(str(report_path))
            except Exception as exc:
                entry.update(status="error", error=f"{type(exc).__name__}: {exc}")
            finally:
                if not ctx.args.keep_outputs:
                    shutil.rmtree(case_dir, ignore_errors=True)
            samples.append(entry)
    return samples


def _resolve_copy_method(args, input_path: Path, scratch_dir: Path) -> tuple[str, str]:
    if args.copy_method == "none":
        return "none", "copies disabled (--copy-method none)"
    clone_error = ""
    if args.copy_method in {"auto", "clone"}:
        probe = scratch_dir / ".clone_probe.h5ad"
        ok, how = _clone_file(input_path, probe)
        probe.unlink(missing_ok=True)
        if ok:
            return "clone", f"copy-on-write clone per case: {how}"
        clone_error = how
        if args.copy_method == "clone":
            raise SystemExit(f"copy-on-write clone into {scratch_dir} failed: {how}")
    size_gb = input_path.stat().st_size / 1e9
    if args.copy_method == "full" or size_gb <= args.max_full_copy_gb:
        return "full", f"full byte copy per writable case ({size_gb:.1f} GB each); clone unavailable: {clone_error}"
    return (
        "none",
        f"no copy-on-write clone ({clone_error}) and the input is {size_gb:.1f} GB "
        f"> --max-full-copy-gb {args.max_full_copy_gb}; writable cases skipped",
    )


def _prepare_bases(ctx: RunContext, inventory: dict, contents: set[str]) -> list[dict]:
    records = []
    groups = (inventory.get("input") or {}).get("groups") or {}
    has_strip_targets = any(groups.get(name) for name in ("obsp", "varp", "layers"))
    for content in sorted(contents - {"as_is"}):
        if content == "stripped" and not has_strip_targets:
            ctx.base_notes[content] = "input has no obsp/varp/layers entries, so a stripped copy equals as_is"
            continue
        if content == "augmented" and ctx.args.no_augment:
            ctx.base_notes[content] = "augmented content disabled (--no-augment)"
            continue
        if ctx.copy_method == "none":
            ctx.base_notes[content] = (
                "content variants need a scratch copy; no clone available and full copies are disabled"
            )
            continue
        destination = ctx.scratch_dir / f"base_{content}.h5ad"
        copy = _copy_file(ctx.input_path, destination, ctx.copy_method)
        spec = {
            "kind": "prepare",
            "tag": f"prepare_{content}",
            "variant": content,
            "path": str(destination),
            "obsp_ratio": ctx.args.augment_obsp_ratio,
            "add_layer": ctx.args.augment_layer,
        }
        result, meta = _run_child(spec, ctx.scratch_dir / "prepare", timeout=ctx.args.case_timeout)
        record = {"content": content, "copy": copy, "status": result.get("status")}
        if result.get("status") == "ok":
            ctx.bases[content] = str(destination)
            record["details"] = result["prepare"]
        else:
            ctx.base_notes[content] = f"preparation failed: {result.get('error')}"
            record["error"] = result.get("error")
            record["log_tail"] = meta["log_tail"]
        records.append(record)
    return records


def run_profile(args) -> Path:
    input_path = Path(args.input).expanduser().resolve(strict=True)
    date = _dt.date.today().isoformat()
    out_dir = Path(args.out).resolve() if args.out else RESULTS_ROOT / f"subset_profile_{date}"
    label = args.label or f"{input_path.stem}_{args.matrix}_{args.engine}"
    run_dir = out_dir / label
    if run_dir.exists():
        shutil.rmtree(run_dir)
    (run_dir / "cases").mkdir(parents=True)
    scratch_dir = Path(args.scratch).expanduser().resolve() / label
    if scratch_dir.exists():
        shutil.rmtree(scratch_dir)
    scratch_dir.mkdir(parents=True)

    started_at = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    run_started = perf_counter()
    fingerprint_before = _fingerprint(input_path)
    print(f"[profile] input={input_path} label={label} scratch={scratch_dir}", flush=True)

    inventory_result, _ = _run_child(
        {"kind": "inventory", "tag": "inventory", "input_path": str(input_path), "scratch_dir": str(scratch_dir)},
        scratch_dir / "inventory",
        timeout=args.case_timeout,
    )
    if inventory_result.get("status") != "ok":
        raise SystemExit(f"inventory child failed: {inventory_result.get('error')}\n{inventory_result.get('traceback')}")
    inventory = inventory_result["inventory"]

    copy_method, copy_note = _resolve_copy_method(args, input_path, scratch_dir)
    api = args.api if args.api != "auto" else ("inplace" if copy_method == "clone" else "output_file")
    cases = build_matrix(args.matrix, engine=args.engine, api=api)
    if args.cases:
        wanted = {c.strip() for c in args.cases.split(",") if c.strip()}
        cases = [c for c in cases if c.case_id in wanted]
    if args.cold_cache:
        cold_permitted, cold_note = _cold_cache_capability()
    else:
        cold_permitted, cold_note = False, "cold cache not requested (pass --cold-cache)"
    ctx = RunContext(
        args=args,
        input_path=input_path,
        label=label,
        run_dir=run_dir,
        scratch_dir=scratch_dir,
        copy_method=copy_method,
        copy_note=copy_note,
        bases={"as_is": str(input_path)},
        base_notes={},
        cold_permitted=cold_permitted,
        cold_note=cold_note,
        tools=_detect_tools(args),
    )
    print(f"[profile] copy method: {copy_note}; api={api}; cold cache: {cold_note}", flush=True)
    base_records = _prepare_bases(ctx, inventory, {c.content for c in cases})
    for record in base_records:
        print(f"[profile] prepared {record['content']}: {record.get('status')} {record.get('details') or record.get('error')}", flush=True)

    summaries = []
    raw_events = {}
    schema_records = []
    try:
        for case in cases:
            for repeat in range(args.repeats):
                record = _run_case(ctx, case, repeat)
                tag = f"{case.case_id}_r{repeat}"
                if record.get("spans") is not None:
                    _write_json(run_dir / "cases" / f"{tag}.json", record)
                    raw_events[tag] = record.get("events", [])
                    schema_records.append({"events": record.get("events", [])})
                summary = summarize_case(record)
                summaries.append(summary)
                _print_case_line(summary)
        samples = _run_sampling_passes(ctx, cases)
    finally:
        fingerprint_after = _fingerprint(input_path)
        if not args.keep_outputs:
            shutil.rmtree(scratch_dir, ignore_errors=True)

    run = {
        "label": label,
        "started_at": started_at,
        "wall_s": perf_counter() - run_started,
        "command": [sys.executable, *sys.argv],
        "args": vars(args),
        "matrix": args.matrix,
        "engine": args.engine,
        "api": api,
        "copy_method": copy_method,
        "copy_note": copy_note,
        "cold_cache": {"permitted": cold_permitted, "note": cold_note},
        "prewarm": args.prewarm,
        "tools": ctx.tools,
        "git": {"parent": _git_state(REPO_ROOT), "libactionet": _git_state(REPO_ROOT / "src" / "libactionet")},
        "input": {"path": str(input_path), "fingerprint_before": fingerprint_before,
                  "fingerprint_after": fingerprint_after,
                  "fingerprint_unchanged": fingerprint_before == fingerprint_after},
        "inventory": inventory,
        "bases": base_records,
        "base_notes": ctx.base_notes,
        "cases": summaries,
        "samples": samples,
        "event_schema": event_schema(schema_records),
    }
    _write_json(run_dir / "run.json", run)
    _write_json(run_dir / "events.json", raw_events)
    if not run["input"]["fingerprint_unchanged"]:
        print("[profile] WARNING: input fingerprint changed during the run", flush=True)
    return out_dir


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------

_BUCKETS = (
    ("native_x_transfer_s", "Native X transfer (excl. fsync)"),
    ("native_other_transfer_s", "Native transfer of other backed matrices"),
    ("eager_validation_s", "Non-X eager load: validation `read_h5ad(dest, backed='r')`"),
    ("eager_reopen_s", "Non-X eager load: reopen / output open"),
    ("python_non_x_writer_s", "Python writer for non-X content"),
    ("flush_pending_s", "`_flush_pending`"),
    ("fsync_s", "fsync (native + commit)"),
    ("native_preflight_s", "Native preflight (inspect)"),
    ("commit_other_s", "Commit: fingerprint, close, rename"),
    ("other_s", "Other / unattributed"),
)


def _s(value, digits: int = 2) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _mb(value) -> str:
    return "—" if value is None else f"{float(value) / 1e6:,.0f}"


def _gb(value) -> str:
    return "—" if value is None else f"{float(value) / 1e9:,.2f}"


def _pct(part, whole) -> str:
    if not whole:
        return "—"
    return f"{100.0 * float(part) / float(whole):.1f}%"


def _selection_label(case: dict) -> str:
    parts = []
    if case.get("obs_frac") is not None:
        parts.append(f"obs {100 * case['obs_frac']:g}%")
    if case.get("var_frac") is not None:
        parts.append(f"var {100 * case['var_frac']:g}%")
    if case["kind"] == "persist":
        return "persist 1 obs col"
    return " × ".join(parts) or "all"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def _ok_subsets(run: dict, content: str | None = None) -> list[dict]:
    """Successful subset cases without a deliberate perturbation (engine, cache, env, pending, API)."""
    return [
        c
        for c in run["cases"]
        if c.get("status") == "ok"
        and c["case"]["kind"] == "subset"
        and c.get("buckets")
        and c["case"]["engine"] == "native"
        and c["case"]["cache"] == "warm"
        and not c["case"]["env"]
        and not c["case"]["pending"]
        and c["case"]["api"] == run["api"]
        and (content is None or c["case"]["content"] == content)
    ]


def _share_rows(cases: list[dict]) -> list[list[str]]:
    total = sum(c["buckets"]["public_call_s"] for c in cases)
    rows = []
    for key, label in _BUCKETS:
        seconds = sum(c["buckets"][key] for c in cases)
        shares = [c["buckets"][key] / c["buckets"]["public_call_s"] for c in cases if c["buckets"]["public_call_s"]]
        median = f"{100 * statistics.median(shares):.1f}%" if shares else "—"
        rows.append([label, _s(seconds), _pct(seconds, total), median])
    rows.append(["**Subset wall time (public call)**", f"**{_s(total)}**", "100%", ""])
    return rows


def _representatives(cases: list[dict]) -> list[dict]:
    """One record per case id: the repeat with the median subset wall time, plus every repeat's wall time."""
    groups: dict[str, list[dict]] = {}
    for c in cases:
        groups.setdefault(c["case"]["case_id"], []).append(c)
    reps = []
    for members in groups.values():
        ok = [
            m
            for m in members
            if m.get("status") == "ok" and (m.get("timings") or {}).get("public_call_s") is not None
        ]
        if not ok:
            reps.append(members[0])
            continue
        ok.sort(key=lambda m: m["timings"]["public_call_s"])
        rep = dict(ok[(len(ok) - 1) // 2])
        rep["repeat_walls"] = [m["timings"]["public_call_s"] for m in ok]
        reps.append(rep)
    return reps


def _wall_text(case: dict, seconds) -> str:
    walls = case.get("repeat_walls") or []
    if len(walls) > 1:
        return f"{_s(seconds)} ({_s(min(walls))}–{_s(max(walls))})"
    return _s(seconds)


def _top_items(values: dict, threshold: float = 0.01) -> str:
    shown = [f"{k} {_s(v)}" for k, v in values.items() if v >= threshold]
    hidden = len(values) - len(shown)
    if hidden:
        shown.append(f"{hidden} more under {threshold:g} s")
    return "; ".join(shown) or "—"


def _baseline_for(
    case: dict, cases: list[dict], default_api: str, match_repeat: bool = True
) -> dict | None:
    """Find the reference case that differs from *case* in exactly one field."""
    fields = ("kind", "obs_frac", "var_frac", "order", "content", "api", "engine", "cache", "pending", "env")
    reference = {
        "order": "ordered",
        "content": "as_is",
        "env": {},
        "pending": False,
        "engine": "native",
        "cache": "warm",
        "api": default_api,
    }
    for other in cases:
        if other is case or other.get("status") != "ok":
            continue
        if match_repeat and other.get("repeat") != case.get("repeat"):
            continue
        diff = [f for f in fields if other["case"].get(f) != case["case"].get(f)]
        if len(diff) == 1 and diff[0] in reference and other["case"][diff[0]] == reference[diff[0]]:
            return {"baseline": other, "field": diff[0]}
    return None


def _n(value) -> str:
    return "—" if value is None else f"{int(value):,}"


def _render_run(run: dict) -> list[str]:
    reps = _representatives(run["cases"])
    repeats = max((len(c.get("repeat_walls") or []) for c in reps), default=1)
    inv = run["inventory"]
    hdf5 = inv["hdf5"]
    inp = inv["input"]
    x_info = inp["matrices"].get("/X", {})
    lines = [f"## Run `{run['label']}`", ""]
    lines += [
        f"- Started {run['started_at']}, total wall {run['wall_s'] / 60:.1f} min. Command: `{' '.join(run['command'])}`",
        f"- Matrix `{run['matrix']}`, engine `{run['engine']}` (`ACTIONET_BACKED_IO_ENGINE`), public API "
        f"`actionet.subset_anndata` with default `{run['api']}` mode (in place delegates to `subset_backed_inplace`).",
        f"- Inputs: {run['copy_note']}. Cache: warm = {run['prewarm']} pre-read of the case input; cold: {run['cold_cache']['note']}.",
        f"- Source fingerprint unchanged: **{run['input']['fingerprint_unchanged']}**.",
        "",
    ]

    lines += ["### Environment", ""]
    git = run["git"]
    versions = inv["versions"]
    plat = inv["platform"]
    loaded = hdf5["loaded_libhdf5"]
    rows = [
        ["actionet-python", f"`{git['parent']['sha'][:12]}` on `{git['parent']['branch']}` ({git['parent']['dirty_entries']} uncommitted entries)"],
        ["libactionet", f"`{git['libactionet']['sha'][:12]}` on `{git['libactionet']['branch']}` ({git['libactionet']['dirty_entries']} uncommitted entries)"],
        ["Platform", f"{plat['platform']} ({plat['machine']}), {plat['cpu_count']} CPUs, {_gb(plat['ram_total_bytes'])} GB RAM ({_gb(plat['ram_available_bytes'])} GB available at start)"],
        ["Python / packages", ", ".join(f"{k} {v}" for k, v in versions.items())],
        ["libhdf5 copies loaded", f"**{hdf5['distinct_loaded_libhdf5']}**: " + "; ".join(f"{l['owner']} {l['version']} (`{l['realpath']}`)" for l in loaded)],
        ["h5py LZF (32000)", str(inv["h5py_filters"]["lzf_32000"])],
        ["Native LZF decode", inv["native_filter_probe"].get("lzf", {}).get("native_decode_transfer", "—")],
        ["Input file", f"`{inp['path']}`, {_gb(inp['file_bytes'])} GB, shape {inp['n_obs']:,} × {inp['n_vars']:,}"],
        ["X", f"{x_info.get('encoding')}, nnz {_n(x_info.get('nnz'))}, stored {_gb(x_info.get('stored_bytes'))} GB, chunked={x_info.get('chunked')}, filtered={x_info.get('filtered')}"],
    ]
    for dataset in x_info.get("datasets", []):
        rows.append([f"X/{dataset['name']}", f"{dataset['dtype']}, layout {dataset['layout']}, chunks {dataset['chunks']}, filters {dataset['filters'] or 'none'}"])
    storage = ", ".join(f"{k} {_mb(v)} MB" for k, v in sorted(inp["storage_bytes"].items(), key=lambda kv: -kv[1]))
    rows.append(["Stored bytes per top-level group", storage])
    for path, info in sorted(inp["matrices"].items()):
        if path == "/X":
            continue
        rows.append([path, f"{info.get('encoding')} {info.get('shape')}, nnz {info.get('nnz')}, stored {_mb(info.get('stored_bytes'))} MB, native capable={info.get('native_capable')}"])
    rows.append(["obsm / varm / layers keys", "; ".join(f"{g}: {len(inp['groups'].get(g, []))}" for g in ("obsm", "varm", "obsp", "layers", "uns"))])
    for base in run.get("bases", []):
        rows.append([f"Prepared `{base['content']}` copy", json.dumps(base.get("details") or base.get("error"))])
    lines += _table(["Item", "Value"], rows) + [""]

    lines += ["### Engine check", ""]
    native_errors = [c for c in run["cases"] if c.get("status") == "native_capability_error"]
    if native_errors:
        lines.append(f"- **{len(native_errors)} case(s) raised `NativeCapabilityError` under the native engine** (auto mode would have fallen back silently):")
        lines += [f"  - `{c['case']['case_id']}`: {c.get('error')}" for c in native_errors]
    else:
        ran_native = [c for c in run["cases"] if c.get("status") == "ok" and c["case"]["engine"] == "native"]
        lines.append(f"- No `NativeCapabilityError` in {len(ran_native)} successful native-engine case(s), so auto mode would not fall back on this file.")
    preflight = [
        f"`{p}` {'native' if i.get('native_capable') else 'FALLBACK: ' + str(i.get('native_reason') or i.get('inspect_error'))}"
        for p, i in sorted(inp["matrices"].items())
    ]
    lines.append("- Static native preflight of every matrix in the file: " + "; ".join(preflight) + ".")
    routes: dict[str, set] = {}
    for c in run["cases"]:
        for route in c.get("routes") or []:
            routes.setdefault(str(route["component"]), set()).add(str(route["route"]))
    if routes:
        lines.append("- Observed write routes during subsets: " + "; ".join(f"`{k}` → {', '.join(sorted(v))}" for k, v in sorted(routes.items())) + ".")
    lines.append(f"- libhdf5 copies in one process: **{hdf5['distinct_loaded_libhdf5']}**. Static linkage:")
    for target, link_lines in hdf5["static_linkage"].items():
        lines.append(f"  - `{target}`: {'; '.join(link_lines) or 'no libhdf5 reference'}")
    probe = inv["native_filter_probe"]
    lines.append(
        f"- Filters: h5py `filter_avail(32000)` (LZF) = {inv['h5py_filters']['lzf_32000']}; native probe "
        + "; ".join(f"{name}: inspect filters {entry.get('filters')}, capable={entry.get('native_capable_preserve_layout')}, decode transfer {entry.get('native_decode_transfer')}" for name, entry in probe.items())
        + "."
    )
    lock_rows = []
    for c in reps:
        if c.get("status") != "ok" or "HDF5_USE_FILE_LOCKING" not in (c["case"].get("env") or {}):
            continue
        pair = _baseline_for(c, reps, run["api"], match_repeat=False)
        if pair:
            base = pair["baseline"]
            lock_rows.append([
                f"`{c['case']['case_id']}` vs `{base['case']['case_id']}`",
                f"{_s(c['timings']['public_call_s'])} vs {_s(base['timings']['public_call_s'])}",
                f"{_s(c['timings']['initial_open_s'], 3)} vs {_s(base['timings']['initial_open_s'], 3)}",
            ])
    if lock_rows:
        lines.append("- `HDF5_USE_FILE_LOCKING=FALSE` A/B (subset wall s; initial open s). Native opens already disable locking via `H5Pset_file_locking(fapl, 0, 1)`, so the variable only affects h5py/AnnData:")
        lines += ["  " + line for line in _table(["Pair", "Subset wall s", "Initial open s"], lock_rows)]
    lines.append("")

    subsets = _ok_subsets(run)
    if subsets:
        lines += ["### Stage shares of subset wall time", ""]
        lines.append(
            "Shares are of the public `subset_anndata` call, summed over successful reference subset cases (third "
            "column) and as the median of per-case shares (fourth column). Reference cases use the native engine, a "
            "warm cache, the default environment, no deferred annotations and the run's default API; the perturbed "
            "variants appear in the per-case table and the controlled comparisons. The initial "
            "`read_h5ad(..., backed=...)` happens before the call and is reported separately below."
        )
        lines.append("")
        groups = [("All reference subset cases", subsets)]
        for content in ("as_is", "stripped", "augmented"):
            selected = _ok_subsets(run, content)
            if selected and len(selected) != len(subsets):
                groups.append((f"Content `{content}`", selected))
        for title, selected in groups:
            lines += [f"**{title}** ({len(selected)} cases)", ""]
            lines += _table(["Bucket", "Seconds", "Share (sum)", "Median share"], _share_rows(selected)) + [""]
        initial = sum(c["buckets"]["initial_open_s"] for c in subsets)
        e2e = sum(c["buckets"]["public_call_s"] for c in subsets)
        eager = sum(c["buckets"]["eager_total_s"] for c in subsets)
        native_x = sum(c["buckets"]["native_x_with_fsync_s"] for c in subsets)
        lines.append(
            f"Including the initial open: open + subset = {_s(initial + e2e)} s, of which non-X eager loads "
            f"(initial open + validation + reopen) are {_s(eager)} s ({_pct(eager, initial + e2e)}) and the native X "
            f"transfer including its fsync is {_s(native_x)} s ({_pct(native_x, initial + e2e)})."
        )
        lines.append("")

    lines += ["### Per-case results", ""]
    if repeats > 1:
        lines.append(
            f"Each case ran up to {repeats} times in fresh interpreters. Rows show the repeat with the median "
            "subset wall time; the parenthesis gives the min–max over repeats. Stage-share sums above include every repeat."
        )
        lines.append("")
    header = [
        "Case", "Status", "Selection", "Content", "API", "Subset s", "Initial open s", "Validation s",
        "Reopen s", "Eager total s", "Native X s (excl. fsync)", "Py non-X writer s", "`_flush_pending` s",
        "fsync s", "Other s", "Subset / native X (incl. fsync)", "Peak RSS MB", "RSS at validation / reopen MB",
    ]
    rows = []
    for c in reps:
        case = c["case"]
        status = c.get("status")
        if status != "ok":
            rows.append([f"`{case['case_id']}`", status, _selection_label(case), case["content"], case["api"]] + ["—"] * 13)
            continue
        timings = c.get("timings", {})
        peaks = (c.get("rss") or {}).get("stage_peaks_bytes") or {}
        peak_text = f"{_mb(peaks.get('read_h5ad:validation'))} / {_mb(peaks.get('adapter_reopen') or peaks.get('read_h5ad:output_open') or peaks.get('read_h5ad:refresh'))}"
        b = c.get("buckets")
        if b:
            rows.append([
                f"`{case['case_id']}`", status, _selection_label(case), case["content"], case["api"],
                _wall_text(c, b["public_call_s"]), _s(b["initial_open_s"]), _s(b["eager_validation_s"]), _s(b["eager_reopen_s"]),
                _s(b["eager_total_s"]), _s(b["native_x_transfer_s"]), _s(b["python_non_x_writer_s"]),
                _s(b["flush_pending_s"]), _s(b["fsync_s"]), _s(b["other_s"]),
                _s(b["e2e_over_native_x"]) + "x" if b["e2e_over_native_x"] else "—",
                _mb((c.get("rss") or {}).get("ru_maxrss_bytes")), peak_text,
            ])
        else:
            p = c.get("persist") or {}
            rows.append([
                f"`{case['case_id']}`", status, _selection_label(case), case["content"], case["api"],
                _wall_text(c, timings.get("public_call_s")), _s(timings.get("initial_open_s")), _s(p.get("validation_s")),
                _s(p.get("refresh_reopen_s")),
                _s((timings.get("initial_open_s") or 0) + (p.get("validation_s") or 0) + (p.get("refresh_reopen_s") or 0)),
                _s(p.get("rewrite_native_copy_s")), _s((p.get("rewrite_python_copy_s") or 0) + (p.get("annotation_codec_s") or 0)),
                "—", _s(p.get("fsync_s")), _s(p.get("other_s")), "—",
                _mb((c.get("rss") or {}).get("ru_maxrss_bytes")),
                f"{_mb(peaks.get('read_h5ad:persist_validation'))} / {_mb(peaks.get('refresh_backed_handle'))}",
            ])
    lines += _table(header, rows) + [""]
    lines.append(
        "Persist rows reuse the columns: \"Native X s (excl. fsync)\" is the native copy of every backed matrix during "
        "the full-file rewrite, \"Py non-X writer s\" is the Python payload copy plus the AnnData codec for the "
        "rewritten elements, and \"Validation s\" / \"Reopen s\" are the persist validation read and the handle refresh."
    )
    lines.append("")

    native_rows = []
    for c in reps:
        nx = c.get("native_x")
        if not nx:
            continue
        read = nx.get("source_bytes_read") or 0
        selected = nx.get("selected_source_bytes") or 0
        shape = nx.get("output_shape") or [None, None]
        pack_floor = max(
            0.0,
            float(nx.get("packing_seconds") or 0.0)
            - float(nx.get("destination_write_seconds") or 0.0)
            - float(nx.get("destination_fsync_seconds") or 0.0),
        )
        native_rows.append([
            f"`{c['case']['case_id']}`", f"{_n(shape[0])} × {_n(shape[1])}", _n(nx.get("output_nnz")),
            _s(nx.get("total_s")), _s(nx.get("planning_seconds")), _s(nx.get("source_read_seconds")),
            _s(nx.get("packing_seconds")), _s(pack_floor), _s(nx.get("destination_write_seconds")),
            _s(nx.get("flush_seconds")),
            _s(nx.get("destination_fsync_seconds")), _gb(read), _s(read / selected, 3) if selected else "—",
            _s(read / 1e6 / nx["total_s"], 0) if nx.get("total_s") else "—", _mb(nx.get("peak_buffer_bytes")),
            str(nx.get("span_count")),
        ])
    if native_rows:
        lines += ["### Native X transfer internals (`native_matrix_component` events)", ""]
        lines.append(
            "The native \"packing\" timer wraps the pack loop, which flushes full output buffers itself, so it "
            "includes most destination writes and every incremental 512 MiB fsync. \"Pack CPU s (≥)\" is packing "
            "minus all write and fsync time: a lower bound on pure packing, because the indptr write and the final "
            "fsync sit outside the loop. \"MB/s read\" is source bytes read over the whole transfer."
        )
        lines.append("")
        lines += _table(
            ["Case", "Output shape", "Output nnz", "Total s", "Planning s", "Source read s", "Packing s",
             "Pack CPU s (≥)", "Write s", "Flush s", "fsync s", "Read GB", "Read amplification", "MB/s read",
             "Peak buffer MB", "Spans"],
            native_rows,
        ) + [""]

    persist_rows = []
    for c in reps:
        for title, breakdown in (("persist_updates", c.get("persist")), ("_flush_pending", c.get("flush_breakdown"))):
            if not breakdown:
                continue
            persist_rows.append([
                f"`{c['case']['case_id']}`", title, _s(breakdown.get("total_s")), _s(breakdown.get("collect_include_s")),
                _s(breakdown.get("rewrite_python_copy_s")), _s(breakdown.get("rewrite_native_copy_s")),
                _s(breakdown.get("annotation_codec_s")), _s(breakdown.get("validation_s")), _s(breakdown.get("fsync_s")),
                _s(breakdown.get("refresh_reopen_s")), _s(breakdown.get("other_s")),
                _top_items(breakdown.get("native_copy_by_component") or {}),
                _top_items(breakdown.get("codec_by_key") or {}),
            ])
    if persist_rows:
        lines += ["### Persist and deferred-flush cost", ""]
        lines.append(
            "`persist_updates` with auto-persist on, and the `_flush_pending` that a subset triggers after "
            "`set_auto_persist(adata, False)` plus one deferred `obs` column. Both run "
            "`anndata_io.append_to_anndata`: a full-file payload copy, the element rewrite, validation, commit, "
            "then a handle refresh."
        )
        lines.append("")
        lines += _table(
            ["Case", "Operation", "Total s", "Collect s", "Python payload copy s", "Native matrix copy s",
             "AnnData codec s", "Validation s", "fsync s", "Refresh s", "Other s", "Native copies incl. fsync (s)", "Codec elements (s)"],
            persist_rows,
        ) + [""]

    ab_rows = []
    for c in reps:
        if c.get("status") != "ok":
            continue
        pair = _baseline_for(c, reps, run["api"], match_repeat=False)
        if not pair:
            continue
        base = pair["baseline"]
        ratios = []
        for member in run["cases"]:
            if member["case"]["case_id"] != c["case"]["case_id"] or member.get("status") != "ok":
                continue
            matched = _baseline_for(member, run["cases"], run["api"])
            if matched and matched["baseline"]["timings"]["public_call_s"]:
                ratios.append(member["timings"]["public_call_s"] / matched["baseline"]["timings"]["public_call_s"])
        ratio_text = "—"
        if ratios:
            ratio_text = f"{statistics.median(ratios):.2f}x"
            if len(ratios) > 1:
                ratio_text += f" ({min(ratios):.2f}–{max(ratios):.2f}, n={len(ratios)})"
        ab_rows.append([
            f"`{c['case']['case_id']}`", f"`{base['case']['case_id']}`", pair["field"],
            f"{c['case'].get(pair['field'])!r} vs {base['case'].get(pair['field'])!r}",
            _s(c["timings"]["public_call_s"]), _s(base["timings"]["public_call_s"]), ratio_text,
        ])
    if ab_rows:
        lines += ["### Controlled comparisons (one field changed)", ""]
        lines.append("Ratio is case over baseline subset wall time, median over repeats paired by repeat index.")
        lines.append("")
        lines += _table(["Case", "Baseline", "Field", "Values", "Subset s", "Baseline s", "Ratio"], ab_rows) + [""]

    slot_case = next((c for c in run["cases"] if c.get("slots")), None)
    if slot_case:
        slots = slot_case["slots"]
        rows = []
        for slot in ("X", "obs", "var"):
            info = slots.get(slot) or {}
            rows.append([slot, info.get("type"), str(info.get("backed")), _mb(info.get("in_memory_bytes"))])
        for slot in ("obsm", "varm", "obsp", "varp", "layers"):
            for key, info in (slots.get(slot) or {}).items():
                rows.append([f"{slot}/{key}", info.get("type"), str(info.get("backed")), _mb(info.get("in_memory_bytes"))])
        lines += [f"### Slot types after `read_h5ad(backed=...)` (case `{slot_case['case']['case_id']}`)", ""]
        lines += _table(["Slot", "Type", "Backed", "In-memory MB"], rows) + [""]

    io_rows = []
    has_proc_io = any(
        ((c.get("io") or {}).get("public_call") or {}).get("read_bytes") is not None for c in reps
    )
    has_block_counts = any(
        ((c.get("io") or {}).get("public_call") or {}).get(key)
        for c in reps
        for key in ("ru_inblock", "ru_oublock")
    )
    if not has_proc_io and not has_block_counts:
        counts = [
            (c["case"]["case_id"], (c.get("fsync_calls") or {}).get("count"))
            for c in reps
            if c.get("fsync_calls")
        ]
        lines += ["### I/O counters during the public call", ""]
        lines.append(
            "No `/proc/self/io` on this platform and every `getrusage` block counter was 0, so byte counters are "
            "unavailable; use `--strace` or `--with-iostat` on Linux. Python-level `os.fsync` calls per case "
            "(native fsyncs excluded): "
            + "; ".join(f"`{case_id}` {count}" for case_id, count in counts)
            + "."
        )
        lines.append("")
        reps_for_io = []
    else:
        reps_for_io = reps
    for c in reps_for_io:
        io = (c.get("io") or {}).get("public_call") or {}
        if not io:
            continue
        io_rows.append([
            f"`{c['case']['case_id']}`", _gb(io.get("read_bytes")), _gb(io.get("rchar")), _gb(io.get("write_bytes")),
            _gb(io.get("wchar")), str(io.get("ru_inblock")), str(io.get("ru_oublock")),
            str((c.get("fsync_calls") or {}).get("count")), _s((c.get("fsync_calls") or {}).get("seconds")),
        ])
    if io_rows:
        lines += ["### I/O counters during the public call", ""]
        lines.append("`read_bytes`/`rchar`/`write_bytes`/`wchar` come from `/proc/self/io` (Linux only); `ru_inblock`/`ru_oublock` from `getrusage`; Python `os.fsync` calls exclude the native fsyncs.")
        lines.append("")
        lines += _table(["Case", "read_bytes GB", "rchar GB", "write_bytes GB", "wchar GB", "ru_inblock", "ru_oublock", "os.fsync calls", "os.fsync s"], io_rows) + [""]

    skipped = [c for c in reps if c.get("status") not in {"ok"}]
    if skipped or run.get("base_notes"):
        lines += ["### Skipped, unsupported or failed cells", ""]
        for c in skipped:
            detail = c.get("reason") or c.get("error")
            lines.append(f"- `{c['case']['case_id']}` ({c.get('status')}): {detail}")
        for content, note in (run.get("base_notes") or {}).items():
            lines.append(f"- Content `{content}`: {note}")
        lines.append("")

    warn_lines = []
    seen_warnings = set()
    for c in run["cases"]:
        for message in c.get("warnings") or []:
            key = (c["case"]["case_id"], message[:200])
            if key not in seen_warnings:
                seen_warnings.add(key)
                warn_lines.append(f"- `{key[0]}`: {key[1]}")
    if warn_lines:
        lines += ["### Warnings raised during the public call", ""] + warn_lines[:40] + [""]

    tool_lines = [
        f"- {name}: requested={tool['requested']}, available={tool['available']}" + (f" ({tool['note']})" if tool.get("note") else "")
        for name, tool in run["tools"].items()
    ]
    lines += ["### Sampling tools", ""] + tool_lines
    for sample in run.get("samples") or []:
        lines.append(f"- Sample `{sample.get('case_id')}` with {sample.get('tool')}: {sample.get('status')}, subset {_s(sample.get('public_call_s'))} s, artifacts {sample.get('artifacts')}")
    lines.append("")

    lines += ["### `profile_callback` event schema observed", ""]
    for name, keys in run.get("event_schema", {}).items():
        lines.append(f"- `{name}`: {', '.join(f'`{k}`' for k in keys)}")
    lines.append("")
    return lines


def render_report(out_dir: Path, report_path: Path) -> Path:
    runs = []
    for run_file in sorted(out_dir.glob("*/run.json")):
        try:
            run = json.loads(run_file.read_text())
        except Exception as exc:
            print(f"[report] skipping {run_file}: {exc}", flush=True)
            continue
        refreshed = []
        for summary in run["cases"]:
            raw = run_file.parent / "cases" / f"{summary['case']['case_id']}_r{summary.get('repeat', 0)}.json"
            if raw.exists():
                summary = {**summary, **summarize_case(json.loads(raw.read_text()))}
            refreshed.append(summary)
        run["cases"] = refreshed
        runs.append(run)
    runs.sort(key=lambda r: r.get("started_at", ""))
    title_date = out_dir.name.replace("subset_profile_", "")
    lines = [
        f"# Backed subset profile (core-cleanup P0.4), {title_date}",
        "",
        "Generated by `tests/core_cleanup/profile_backed_subset.py`; raw per-case spans and `profile_callback` "
        f"events are in `{os.path.relpath(out_dir, REPO_ROOT) if out_dir.is_relative_to(REPO_ROOT) else out_dir}/<run>/` "
        "(`run.json`, `events.json`, `cases/*.json`).",
        "",
        "> **Timings are provisional.** Other agents ran test suites on the same machine while these runs "
        "executed, so absolute seconds carry noise. Shares and ratios within a case are more robust than "
        "cross-case comparisons of a few hundred milliseconds.",
        "",
    ]
    notes = out_dir / "notes.md"
    if notes.exists():
        lines += [notes.read_text().strip(), ""]
    lines += ["## Runs", ""]
    rows = []
    for run in runs:
        ok = sum(1 for c in run["cases"] if c.get("status") == "ok")
        rows.append([
            f"`{run['label']}`", f"`{os.path.basename(run['input']['path'])}`", run["matrix"], run["engine"],
            run["api"], run["copy_method"], f"{ok}/{len(run['cases'])}", f"{run['wall_s'] / 60:.1f} min",
        ])
    lines += _table(["Run", "Input", "Matrix", "Engine", "Default API", "Copies", "Cases ok", "Wall"], rows) + [""]
    for run in runs:
        lines += _render_run(run)
    lines += [
        "## Reproduce",
        "",
        "```bash",
        "# Local (macOS, APFS clones in data/_p0_scratch)",
        ".venv/bin/python tests/core_cleanup/profile_backed_subset.py \\",
        "    --input data/actionet_benchmark/scale_subset_200k.h5ad --matrix smoke",
        "# Largest local file (13.1 GB, real obsm/obsp); about 2x the 200k full run",
        ".venv/bin/python tests/core_cleanup/profile_backed_subset.py \\",
        "    --input data/adata_agg_Scn4b_OX_fil_post_lazy.h5ad --matrix full --no-augment --label full_scn4b_post",
        "# Atlas (Linux), pass 1: read-only source, output_file API, no copies",
        "python tests/core_cleanup/profile_backed_subset.py --dataset atlas --matrix full --no-augment \\",
        "    --scratch /data/tau_project/tmp/_p0_subset_profile --out tests/benchmark_results/core_cleanup/subset_profile_atlas \\",
        "    --cold-cache --with-iostat --strace --with-pyspy --label atlas_full",
        "# Atlas pass 2: in-place, deferred-flush and persist cells; one 88 GB copy at a time (needs ~180 GB free)",
        "python tests/core_cleanup/profile_backed_subset.py --dataset atlas --matrix full --no-augment \\",
        "    --cases obs50_inplace,obs50_pending_flush,persist_obs_column --copy-method full \\",
        "    --scratch /data/tau_project/tmp/_p0_subset_profile --out tests/benchmark_results/core_cleanup/subset_profile_atlas \\",
        "    --with-iostat --label atlas_mutating",
        "# Re-render this report from the raw runs",
        f".venv/bin/python tests/core_cleanup/profile_backed_subset.py --render-only --out {os.path.relpath(out_dir, REPO_ROOT) if out_dir.is_relative_to(REPO_ROOT) else out_dir}",
        "```",
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines))
    return report_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", help="H5AD file to profile (never opened for writing)")
    source.add_argument("--dataset", choices=["atlas"], help=f"named input; atlas = {ATLAS_PATH} (override with ACTIONET_ATLAS_H5AD)")
    parser.add_argument("--engine", choices=["auto", "native", "python"], default="native")
    parser.add_argument("--matrix", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--cases", help="comma-separated case ids to run from the matrix")
    parser.add_argument("--scratch", default=str(DEFAULT_SCRATCH), help="scratch root for per-case copies and outputs")
    parser.add_argument("--out", help="raw artifact root (default tests/benchmark_results/core_cleanup/subset_profile_<date>)")
    parser.add_argument("--report", help="markdown report path (default <out>.md)")
    parser.add_argument("--label", help="run label (default <stem>_<matrix>_<engine>)")
    parser.add_argument("--notes", help="markdown file copied to <out>/notes.md and embedded in the report")
    parser.add_argument("--api", choices=["auto", "inplace", "output_file"], default="auto",
                        help="default public-API mode; auto = inplace when per-case clones are cheap")
    parser.add_argument("--copy-method", choices=["auto", "clone", "full", "none"], default="auto")
    parser.add_argument("--max-full-copy-gb", type=float, default=20.0,
                        help="auto mode allows full copies up to this input size")
    parser.add_argument("--prewarm", choices=["auto", "always", "never"], default="auto",
                        help="pre-read the case input before warm cases (auto: if it fits in half the free RAM)")
    parser.add_argument("--cold-cache", action="store_true", help="run cold-cache cases (needs root or sudo -n)")
    parser.add_argument("--with-pyspy", action="store_true")
    parser.add_argument("--with-memray", action="store_true")
    parser.add_argument("--strace", action="store_true", help="Linux: strace -f -c on the sample case")
    parser.add_argument("--with-perf", action="store_true", help="Linux: perf record on the sample case")
    parser.add_argument("--with-iostat", action="store_true", help="log iostat during every measured case")
    parser.add_argument("--sample-cases", help="case ids for the sampling passes (default: largest obs case)")
    parser.add_argument("--augment-obsp-ratio", type=float, default=ATLAS_OBSP_TO_X_RATIO,
                        help="stored bytes of the synthetic obsp relative to X for the augmented variant")
    parser.add_argument("--augment-layer", action="store_true", help="augmented variant also gets a layer copy of X")
    parser.add_argument("--no-augment", action="store_true", help="skip the augmented content variant")
    parser.add_argument("--chunk-size", type=int, help="backed_write_chunk_size (default: library default)")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--case-timeout", type=float, default=7200.0)
    parser.add_argument("--keep-outputs", action="store_true", help="keep scratch copies and outputs")
    parser.add_argument("--keep-spans", action="store_true", help="keep per-span native stats in events")
    parser.add_argument("--render-only", action="store_true", help="only re-render the report from --out")
    args = parser.parse_args(argv)
    if args.dataset == "atlas":
        args.input = ATLAS_PATH
    if not args.render_only and not args.input:
        parser.error("--input or --dataset is required unless --render-only")
    return args


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--_child"]:
        return _child_main(argv[1], argv[2])
    args = _parse_args(argv)
    date = _dt.date.today().isoformat()
    out_dir = Path(args.out).resolve() if args.out else RESULTS_ROOT / f"subset_profile_{date}"
    if not args.render_only:
        if args.input and not Path(args.input).exists():
            raise SystemExit(f"input not found: {args.input}")
        out_dir = run_profile(args)
    if args.notes:
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.notes, out_dir / "notes.md")
    report = Path(args.report) if args.report else out_dir.parent / f"{out_dir.name}.md"
    render_report(out_dir, report)
    print(f"[profile] report: {report}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Per-step wall time and RSS baseline for the core-cleanup program (plans/core_cleanup P0.2).

Every (dataset, step, variant, threads, trial) runs in its own child process, so
peak RSS is attributable to that call; the variants of chained steps
(``reduce_kernel_backed``, ``run_actionet``, ``run_actionet_backed``) share one
child per step. Inputs come from a per-dataset prerequisite cache
(normalized matrix plus the reduce -> ACTION -> network -> diffusion -> layout
state), built once in a child process and reused across runs and phases.

Examples
--------
Default matrix (scale_25k, scale_200k x threads 1, 4, all x all steps)::

    python tests/core_cleanup/perf_baseline.py

Smoke runs::

    python tests/core_cleanup/perf_baseline.py --datasets synthetic_small --threads 1
    python tests/core_cleanup/perf_baseline.py --datasets scale_25k --threads 4 \\
        --steps reduce_kernel,run_action,build_network

Re-render the markdown summary of a results directory::

    python tests/core_cleanup/perf_baseline.py summarize tests/benchmark_results/core_cleanup/<run>/

Threads: a numeric value N passes ``n_threads=N`` (``backed_n_threads`` for backed
reductions) and sets ``OMP_NUM_THREADS``/``OPENBLAS_NUM_THREADS``/``MKL_NUM_THREADS``/
``VECLIB_MAXIMUM_THREADS=N`` in the child; ``all`` passes ``0`` (library auto) and
clears those variables.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
TESTS_DIR = HERE.parent
sys.path.insert(0, str(HERE))

import harness  # noqa: E402

RESULTS_ROOT = TESTS_DIR / "benchmark_results" / "core_cleanup"
FORMAT_VERSION = 1
PREP_VERSION = 1
DEFAULT_DATASETS = ("scale_25k", "scale_200k")
DEFAULT_THREADS = ("1", "4", "all")
THREAD_ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
CHAINED_STEPS = ("reduce_kernel_backed", "run_actionet", "run_actionet_backed")

STEP_VARIANTS: Dict[str, Tuple[str, ...]] = {
    "reduce_kernel": ("normalize", "lanczos", "halko"),
    "reduce_kernel_backed": ("normalize", "reduce_auto"),
    "run_action": ("default",),
    "build_network": ("kstar", "knn30"),
    "centrality": ("local_coreness",),
    "diffusion": ("pagerank",),
    "layout": ("2d", "3d"),
    "colors": ("layout3d",),
    "layout_actionet": ("2d", "3d"),
    "colors_actionet": ("layout3d",),
    "batch_correction": ("vanilla", "grouped"),
    "imputation": ("specificity", "diffusion", "pca", "archetypes"),
    "subset_backed": ("obs5", "obs50", "var50"),
    "run_actionet": ("normalize", "reduce_kernel", "run_actionet"),
    "run_actionet_backed": ("normalize", "reduce_kernel", "run_actionet"),
}
assert set(STEP_VARIANTS) == set(harness.STEPS)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def thread_arg(label: str) -> int:
    return 0 if str(label).lower() == "all" else int(label)


# ---------------------------------------------------------------------------
# Prerequisite cache
# ---------------------------------------------------------------------------


def default_prep_root() -> Path:
    return harness.scratch_dir() / "perf_cache"


def source_identity(dataset: str) -> Dict[str, Any]:
    spec = harness.get_dataset(dataset)
    if spec.source == "synthetic":
        return {"synthetic": dict(harness.SYNTHETIC_PARAMS)}
    st = spec.path.stat()
    return {"path": str(spec.path), "size": st.st_size, "mtime": int(st.st_mtime)}


def _h5ad_safe(obj):
    """Drop ``None`` values (not writable to .h5ad) from nested uns dicts."""
    if isinstance(obj, dict):
        return {k: _h5ad_safe(v) for k, v in obj.items() if v is not None}
    return obj


def _prepare_main(dataset: str, out_dir: str, threads: int) -> None:
    import anndata as ad
    import numpy as np

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("prep.json", "state.h5ad", "normalized.h5ad", "counts.h5ad"):
        (out / name).unlink(missing_ok=True)
    spec = harness.get_dataset(dataset)
    timings: Dict[str, float] = {}

    def timed(name: str, fn: Callable[[], Any]) -> Any:
        t0 = time.perf_counter()
        res = fn()
        timings[name] = round(time.perf_counter() - t0, 3)
        print(f"[prep] {dataset}: {name} {timings[name]:.1f}s", flush=True)
        return res

    if spec.source == "synthetic":
        a = timed("generate", harness.make_synthetic_adata)
        timed("write_counts", lambda: a.write_h5ad(out / "counts.h5ad"))
    else:
        a = timed("read_counts", lambda: ad.read_h5ad(spec.path))
    nnz = int(a.X.nnz) if hasattr(a.X, "nnz") else int(np.count_nonzero(a.X))
    genes = harness.impute_gene_list(a)
    timed("normalize", lambda: harness.op_normalize(a))
    timed("write_normalized", lambda: a.write_h5ad(out / "normalized.h5ad"))
    timed("reduce_kernel", lambda: harness.op_reduce(a, "auto", threads))
    timed("run_action", lambda: harness.op_run_action(a, threads))
    timed("build_network", lambda: harness.op_build_network(a, threads, "kstar"))
    timed("diffusion", lambda: harness.op_diffusion(a, threads))
    engine = prep_layout_engine()
    timed("layout_2d", lambda: harness.op_layout(a, threads, 2, engine=engine))
    timed("layout_3d", lambda: harness.op_layout(a, threads, 3, engine=engine))
    state = harness._light_copy(a)
    state.uns = _h5ad_safe(dict(state.uns))
    state.uns["perf_impute_genes"] = np.asarray(genes, dtype=str)
    timed("write_state", lambda: state.write_h5ad(out / "state.h5ad"))
    info = {
        "prep_version": PREP_VERSION,
        "dataset": dataset,
        "layout_engine": engine,
        "source": source_identity(dataset),
        "n_obs": int(a.n_obs),
        "n_vars": int(a.n_vars),
        "nnz": nnz,
        "threads": threads,
        "timings_s": timings,
        "created_utc": utc_now(),
        "git": {"actionet-python": harness._git_info(harness.REPO_ROOT),
                "libactionet": harness._git_info(harness.CORE_REPO)},
    }
    (out / "prep.json").write_text(json.dumps(info, indent=2, default=harness._json_default) + "\n")


def prep_layout_engine() -> str:
    """Engine of the prerequisite layouts: uwot's, as the `layout` goldens, unless the build lacks it."""
    from actionet import _core

    return "uwot" if hasattr(_core, "layout_network") else "actionet"


def ensure_prep(dataset: str, prep_root: Path, threads_label: str, refresh: bool, logs: Path,
                timeout_s: float, rss_limit_gb: float) -> Dict[str, Any]:
    d = prep_root / dataset
    info_path = d / "prep.json"
    if info_path.exists() and not refresh:
        info = json.loads(info_path.read_text())
        if (info.get("prep_version") == PREP_VERSION and info.get("source") == source_identity(dataset)
                and info.get("layout_engine", "uwot") == prep_layout_engine()):
            print(f"[perf] {dataset}: reusing prerequisite cache {d}", flush=True)
            return info
        print(f"[perf] {dataset}: prerequisite cache is stale; rebuilding", flush=True)
    print(f"[perf] {dataset}: building prerequisite cache in {d} (threads={threads_label})", flush=True)
    cmd = [sys.executable, str(Path(__file__).resolve()), "_prepare", dataset, str(d), str(thread_arg(threads_label))]
    status = run_monitored(cmd, child_env(threads_label), logs / f"prep__{dataset}.log", timeout_s, rss_limit_gb)
    if status["status"] != "ok" or not info_path.exists():
        raise RuntimeError(f"prerequisite build for {dataset} failed ({status}); see {logs / f'prep__{dataset}.log'}")
    return json.loads(info_path.read_text())


# ---------------------------------------------------------------------------
# Child: variant implementations
# ---------------------------------------------------------------------------


class Ctx:
    """Lazily loaded inputs shared by the variants of one child process."""

    def __init__(self, dataset: str, prep_dir: Path, workdir: Path, threads: int):
        self.dataset = dataset
        self.spec = harness.get_dataset(dataset)
        self.prep_dir = prep_dir
        self.workdir = workdir
        self.threads = threads
        self.chain: Dict[str, Any] = {}
        self._cache: Dict[str, Any] = {}
        self._backed: List[Any] = []

    def counts_path(self) -> Path:
        return self.prep_dir / "counts.h5ad" if self.spec.source == "synthetic" else self.spec.path

    def prep_info(self) -> Dict[str, Any]:
        if "prep_info" not in self._cache:
            self._cache["prep_info"] = json.loads((self.prep_dir / "prep.json").read_text())
        return self._cache["prep_info"]

    def counts_mem(self):
        import anndata as ad

        return ad.read_h5ad(self.counts_path())

    def normalized(self):
        import anndata as ad

        if "normalized" not in self._cache:
            self._cache["normalized"] = ad.read_h5ad(self.prep_dir / "normalized.h5ad")
        return self._cache["normalized"]

    def state(self, need_x: bool = False):
        import anndata as ad
        import h5py
        from anndata.io import read_elem

        if "state" not in self._cache:
            self._cache["state"] = ad.read_h5ad(self.prep_dir / "state.h5ad")
        st = self._cache["state"]
        if need_x and st.X is None:
            if "normalized" in self._cache:
                st.X = self._cache["normalized"].X
            else:
                with h5py.File(self.prep_dir / "normalized.h5ad", "r") as f:
                    st.X = read_elem(f["X"])
        return st

    def impute_genes(self) -> List[str]:
        return [str(g) for g in self.state().uns["perf_impute_genes"]]

    def backed_clone(self, name: str):
        import anndata as ad

        path = self.workdir / name
        path.unlink(missing_ok=True)
        harness.clone_file(self.counts_path(), path)
        a = ad.read_h5ad(path, backed="r+")
        self._backed.append(a)
        return a

    def close(self) -> None:
        for a in self._backed:
            harness.close_backed(a)
        self._backed.clear()
        self._cache.clear()
        self.chain.clear()


VariantFn = Callable[[Ctx], Callable[[], Any]]
VARIANTS: Dict[Tuple[str, str], VariantFn] = {}


def variant(step: str, name: str):
    def deco(fn: VariantFn) -> VariantFn:
        VARIANTS[(step, name)] = fn
        return fn
    return deco


# Each variant does its (unmeasured) setup and returns the callable that is timed.

@variant("reduce_kernel", "normalize")
def _v_rk_normalize(ctx: Ctx):
    a = ctx.counts_mem()
    return lambda: harness.op_normalize(a)


@variant("reduce_kernel", "lanczos")
def _v_rk_lanczos(ctx: Ctx):
    a = ctx.normalized()
    return lambda: harness.op_reduce(a, "auto", ctx.threads)


@variant("reduce_kernel", "halko")
def _v_rk_halko(ctx: Ctx):
    a = ctx.normalized()
    return lambda: harness.op_reduce(a, "halko", ctx.threads)


def _backed_chain(ctx: Ctx, upto: str):
    """Backed handle for a chained step, running skipped predecessors unmeasured."""
    a = ctx.chain.get("backed")
    if a is None:
        a = ctx.backed_clone("chain_backed.h5ad")
        ctx.chain["backed"] = a
        ctx.chain["backed_done"] = []
    done = ctx.chain["backed_done"]
    for stage in ("normalize", "reduce_kernel"):
        if stage == upto:
            break
        if stage not in done:
            (harness.op_normalize(a) if stage == "normalize" else harness.op_reduce(a, "auto", ctx.threads, backed=True))
            done.append(stage)
    return a


def _mem_chain(ctx: Ctx, upto: str):
    a = ctx.chain.get("mem")
    if a is None:
        a = ctx.counts_mem()
        ctx.chain["mem"] = a
        ctx.chain["mem_done"] = []
    done = ctx.chain["mem_done"]
    for stage in ("normalize", "reduce_kernel"):
        if stage == upto:
            break
        if stage not in done:
            (harness.op_normalize(a) if stage == "normalize" else harness.op_reduce(a, "auto", ctx.threads))
            done.append(stage)
    return a


@variant("reduce_kernel_backed", "normalize")
def _v_rkb_normalize(ctx: Ctx):
    a = _backed_chain(ctx, "normalize")
    return lambda: (harness.op_normalize(a), ctx.chain["backed_done"].append("normalize"))


@variant("reduce_kernel_backed", "reduce_auto")
def _v_rkb_reduce(ctx: Ctx):
    a = _backed_chain(ctx, "reduce_kernel")
    return lambda: harness.op_reduce(a, "auto", ctx.threads, backed=True)


@variant("run_action", "default")
def _v_action(ctx: Ctx):
    a = ctx.state()
    return lambda: harness.op_run_action(a, ctx.threads)


@variant("build_network", "kstar")
def _v_net_kstar(ctx: Ctx):
    a = ctx.state()
    return lambda: harness.op_build_network(a, ctx.threads, "kstar")


@variant("build_network", "knn30")
def _v_net_knn(ctx: Ctx):
    a = ctx.state()
    return lambda: harness.op_build_network(a, ctx.threads, "knn")


@variant("centrality", "local_coreness")
def _v_centrality(ctx: Ctx):
    a = ctx.state()
    return lambda: harness.op_centrality(a, ctx.threads)


@variant("diffusion", "pagerank")
def _v_diffusion(ctx: Ctx):
    a = ctx.state()
    return lambda: harness.op_diffusion(a, ctx.threads)


@variant("layout", "2d")
def _v_layout2(ctx: Ctx):
    a = ctx.state()
    return lambda: harness.op_layout(a, ctx.threads, 2)


@variant("layout", "3d")
def _v_layout3(ctx: Ctx):
    a = ctx.state()
    return lambda: harness.op_layout(a, ctx.threads, 3)


@variant("colors", "layout3d")
def _v_colors(ctx: Ctx):
    a = ctx.state()
    return lambda: harness.op_colors(a, ctx.threads)


@variant("layout_actionet", "2d")
def _v_layout_actionet2(ctx: Ctx):
    a = ctx.state()
    return lambda: harness.op_layout(a, ctx.threads, 2, engine="actionet", epochs_2d=harness.LAYOUT_EPOCHS_ACTIONET)


@variant("layout_actionet", "3d")
def _v_layout_actionet3(ctx: Ctx):
    a = ctx.state()
    return lambda: harness.op_layout(a, ctx.threads, 3, engine="actionet", epochs_2d=harness.LAYOUT_EPOCHS_ACTIONET)


@variant("colors_actionet", "layout3d")
def _v_colors_actionet(ctx: Ctx):
    a = ctx.state()
    return lambda: harness.op_colors(a, ctx.threads)


@variant("batch_correction", "vanilla")
def _v_batch_vanilla(ctx: Ctx):
    a = ctx.state(need_x=True)
    return lambda: harness.op_batch_correction(a, ctx.spec, "vanilla")


@variant("batch_correction", "grouped")
def _v_batch_grouped(ctx: Ctx):
    a = ctx.state(need_x=True)
    return lambda: harness.op_batch_correction(a, ctx.spec, "grouped")


@variant("imputation", "specificity")
def _v_specificity(ctx: Ctx):
    a = ctx.state(need_x=True)
    return lambda: (harness.op_specificity(a, ctx.threads), ctx.chain.__setitem__("specificity", True))


def _imputation(method: str) -> VariantFn:
    def fn(ctx: Ctx):
        a = ctx.state(need_x=True)
        if method == "archetypes" and not ctx.chain.get("specificity"):
            harness.op_specificity(a, ctx.threads)
            ctx.chain["specificity"] = True
        genes = ctx.impute_genes()
        return lambda: harness.op_impute(a, genes, method, ctx.threads)
    return fn


for _m in ("diffusion", "pca", "archetypes"):
    variant("imputation", _m)(_imputation(_m))


def _subset(sel: str) -> VariantFn:
    def fn(ctx: Ctx):
        info = ctx.prep_info()
        oi, vi = harness.subset_selections(info["n_obs"], info["n_vars"])[sel]
        a = ctx.backed_clone(f"subset_{sel}.h5ad")
        return lambda: harness.op_subset_backed(a, oi, vi)
    return fn


for _s in ("obs5", "obs50", "var50"):
    variant("subset_backed", _s)(_subset(_s))


@variant("run_actionet", "normalize")
def _v_e2e_normalize(ctx: Ctx):
    a = _mem_chain(ctx, "normalize")
    return lambda: (harness.op_normalize(a), ctx.chain["mem_done"].append("normalize"))


@variant("run_actionet", "reduce_kernel")
def _v_e2e_reduce(ctx: Ctx):
    a = _mem_chain(ctx, "reduce_kernel")
    return lambda: (harness.op_reduce(a, "auto", ctx.threads), ctx.chain["mem_done"].append("reduce_kernel"))


@variant("run_actionet", "run_actionet")
def _v_e2e_pipeline(ctx: Ctx):
    a = _mem_chain(ctx, "run_actionet")
    return lambda: harness.op_run_actionet(a, ctx.threads)


@variant("run_actionet_backed", "normalize")
def _v_e2eb_normalize(ctx: Ctx):
    a = _backed_chain(ctx, "normalize")
    return lambda: (harness.op_normalize(a), ctx.chain["backed_done"].append("normalize"))


@variant("run_actionet_backed", "reduce_kernel")
def _v_e2eb_reduce(ctx: Ctx):
    a = _backed_chain(ctx, "reduce_kernel")
    return lambda: (harness.op_reduce(a, "auto", ctx.threads, backed=True),
                    ctx.chain["backed_done"].append("reduce_kernel"))


@variant("run_actionet_backed", "run_actionet")
def _v_e2eb_pipeline(ctx: Ctx):
    a = _backed_chain(ctx, "run_actionet")
    return lambda: harness.op_run_actionet(a, ctx.threads)


assert {(s, v) for s, vs in STEP_VARIANTS.items() for v in vs} == set(VARIANTS)


def _write_json_atomic(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=harness._json_default) + "\n")
    os.replace(tmp, path)


def _child_main(cfg_json: str) -> None:
    import warnings

    import psutil

    sys.path.insert(0, str(TESTS_DIR))
    from benchmark_support import StageProfiler

    warnings.filterwarnings("ignore")
    cfg = json.loads(cfg_json)
    result_file = Path(cfg["result_file"])
    workdir = Path(cfg["workdir"])
    workdir.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process()
    rows: List[Dict[str, Any]] = []
    import actionet  # noqa: F401  (import cost is not attributed to the first variant)

    ctx = Ctx(cfg["dataset"], Path(cfg["prep_dir"]), workdir, int(cfg["n_threads"]))
    rss_import = proc.memory_info().rss / 1e6
    try:
        for name in cfg["variants"]:
            row: Dict[str, Any] = {"variant": name, "rss_import_mb": round(rss_import, 1)}
            try:
                t0 = time.perf_counter()
                run = VARIANTS[(cfg["step"], name)](ctx)
                row["setup_s"] = round(time.perf_counter() - t0, 3)
                with StageProfiler(name) as prof:
                    run()
                row.update(status="ok", wall_s=prof.elapsed, peak_rss_mb=prof.peak_rss_mb,
                           peak_rss_abs_mb=prof.peak_rss_abs_mb, rss_before_mb=prof._rss0)
            except Exception as exc:
                row.update(status="error", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
                print(row["traceback"], file=sys.stderr, flush=True)
            rows.append(row)
            _write_json_atomic(result_file, rows)
            print(f"[child] {cfg['dataset']}/{cfg['step']}/{name}: {row.get('status')} "
                  f"{row.get('wall_s', float('nan')):.3f}s dRSS={row.get('peak_rss_mb', float('nan')):.1f}MB", flush=True)
    finally:
        ctx.close()
        shutil.rmtree(workdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Parent: dispatch and monitoring
# ---------------------------------------------------------------------------


def child_env(threads_label: str) -> Dict[str, str]:
    env = dict(os.environ)
    for k in THREAD_ENV_VARS:
        env.pop(k, None)
    if str(threads_label).lower() != "all":
        for k in THREAD_ENV_VARS:
            env[k] = str(int(threads_label))
    env.setdefault("ACTIONET_BENCHMARK_DATA_DIR", str(harness.benchmark_data_dir()))
    env["ACTIONET_HARNESS_QUIET"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _tree_rss(ps) -> float:
    import psutil

    total = 0
    procs = [ps]
    try:
        procs += ps.children(recursive=True)
    except (psutil.Error, OSError, SystemError):
        pass
    for p in procs:
        try:
            total += p.memory_info().rss
        except (psutil.Error, OSError):
            pass
    return total


def run_monitored(cmd: Sequence[str], env: Mapping[str, str], log_path: Path, timeout_s: float,
                  rss_limit_gb: float, poll_s: float = 0.1) -> Dict[str, Any]:
    """Run ``cmd`` with output to ``log_path``; kill on timeout or RSS limit."""
    import psutil

    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    peak = 0.0
    status, reason = "ok", None
    with open(log_path, "w") as log:
        proc = subprocess.Popen(list(cmd), stdout=log, stderr=subprocess.STDOUT, env=dict(env), cwd=str(harness.REPO_ROOT))
        try:
            ps = psutil.Process(proc.pid)
        except psutil.Error:
            ps = None
        try:
            while proc.poll() is None:
                if ps is not None:
                    peak = max(peak, _tree_rss(ps))
                    if peak > rss_limit_gb * 1e9:
                        status, reason = "oom", f"RSS {peak / 1e9:.1f} GB > limit {rss_limit_gb} GB"
                        proc.kill()
                        break
                if time.perf_counter() - t0 > timeout_s:
                    status, reason = "timeout", f"wall time > {timeout_s:.0f}s"
                    proc.kill()
                    break
                time.sleep(poll_s)
        except KeyboardInterrupt:
            proc.kill()
            proc.wait()
            raise
        proc.wait()
    if status == "ok" and proc.returncode != 0:
        status, reason = "crashed", f"exit code {proc.returncode}"
    return {"status": status, "reason": reason, "returncode": proc.returncode,
            "child_wall_s": round(time.perf_counter() - t0, 3), "child_peak_rss_mb": round(peak / 1e6, 1)}


def _log_tail(path: Path, n: int = 15) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def run_case(dataset: str, step: str, variants: Sequence[str], threads_label: str, trial: int,
             prep_dir: Path, out_dir: Path, work_root: Path, timeout_s: float,
             rss_limit_gb: float) -> List[Dict[str, Any]]:
    tag = f"{dataset}__{step}__t{threads_label}__trial{trial}"
    if len(variants) == 1 and len(STEP_VARIANTS[step]) > 1:
        tag += f"__{variants[0]}"
    result_file = work_root / f"{tag}.json"
    result_file.unlink(missing_ok=True)
    cfg = {
        "dataset": dataset, "step": step, "variants": list(variants), "n_threads": thread_arg(threads_label),
        "prep_dir": str(prep_dir), "workdir": str(work_root / tag), "result_file": str(result_file),
    }
    cmd = [sys.executable, str(Path(__file__).resolve()), "_child", json.dumps(cfg)]
    log_path = out_dir / "logs" / f"{tag}.log"
    mon = run_monitored(cmd, child_env(threads_label), log_path, timeout_s, rss_limit_gb)
    child_rows = json.loads(result_file.read_text()) if result_file.exists() else []
    result_file.unlink(missing_ok=True)
    shutil.rmtree(work_root / tag, ignore_errors=True)
    by_name = {r["variant"]: r for r in child_rows}
    rows = []
    for v in variants:
        row = {"dataset": dataset, "step": step, "variant": v, "threads": str(threads_label),
               "n_threads_arg": thread_arg(threads_label), "trial": trial, "log": str(log_path.relative_to(out_dir))}
        if v in by_name:
            row.update(by_name[v])
        else:
            row.update(status=mon["status"] if mon["status"] != "ok" else "missing",
                       error=mon["reason"] or "variant produced no result", log_tail=_log_tail(log_path))
        row.update({k: mon[k] for k in ("child_wall_s", "child_peak_rss_mb")})
        row["child_status"] = mon["status"]
        rows.append(row)
    if step in ("run_actionet", "run_actionet_backed") and len(variants) == len(STEP_VARIANTS[step]) \
            and all(r.get("status") == "ok" for r in rows):
        total = dict(rows[0])
        total.update(
            variant="total",
            wall_s=sum(r["wall_s"] for r in rows),
            peak_rss_abs_mb=max(r["peak_rss_abs_mb"] for r in rows),
            peak_rss_mb=max(r["peak_rss_abs_mb"] for r in rows) - rows[0]["rss_before_mb"],
            setup_s=rows[0].get("setup_s"),
        )
        rows.append(total)
    for r in rows:
        status = r.get("status")
        wall = f"{r['wall_s']:.3f}s" if status == "ok" else r.get("error", "")
        print(f"[perf] {dataset} {step}/{r['variant']} t={threads_label} trial={trial}: {status} {wall}"
              + (f" dRSS={r['peak_rss_mb']:.0f}MB" if status == "ok" else ""), flush=True)
    return rows


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _fmt_stat(values: List[float], digits: int) -> str:
    if not values:
        return "–"
    med = statistics.median(values)
    s = f"{med:.{digits}f}"
    if len(values) > 1:
        s += f" ({min(values):.{digits}f}–{max(values):.{digits}f})"
    return s


def render_summary(results: Mapping[str, Any]) -> str:
    rows = results.get("rows", [])
    env = results.get("environment", {})
    git = env.get("git", {})
    cfg = results.get("config", {})
    lines = [
        "# core_cleanup per-step perf baseline",
        "",
        f"- created: {results.get('created_utc')} ({results.get('status', 'complete')})",
        f"- actionet-python: `{(git.get('actionet-python') or {}).get('sha')}` "
        f"(dirty={(git.get('actionet-python') or {}).get('dirty')}); libactionet: "
        f"`{(git.get('libactionet') or {}).get('sha')}` (dirty={(git.get('libactionet') or {}).get('dirty')})",
        f"- machine: {env.get('platform')} ({env.get('machine')}), cpu_count={env.get('cpu_count')}, "
        f"RAM={results.get('ram_gb')} GB; BLAS: {env.get('fingerprint', {}).get('numpy_blas')}; "
        f"OpenMP: {', '.join(Path(p).name for p in env.get('openmp_runtime') or []) or '?'}",
        f"- threads: {', '.join(cfg.get('threads', []))} (`all` = n_threads=0, resolved by the library to "
        f"{env.get('cpu_count')}); trials: {cfg.get('trials')}; one child per "
        f"{'step' if cfg.get('group_variants') else 'variant'} (chained steps: one child per step)",
        "- wall = seconds in the measured call only; dRSS = peak RSS above the RSS at the start of the call (MB, "
        "sampled every 50 ms); inputs are loaded before measurement.",
    ]
    if cfg.get("note"):
        lines.append(f"- note: {cfg['note']}")
    prep = results.get("prep", {})
    threads = list(cfg.get("threads", []))
    for dataset in cfg.get("datasets", []):
        drows = [r for r in rows if r["dataset"] == dataset]
        lines += ["", f"## {dataset}", ""]
        info = prep.get(dataset)
        if info:
            pt = info.get("threads")
            lines.append(f"{info.get('n_obs')} cells x {info.get('n_vars')} genes, nnz={info.get('nnz')}; "
                         f"prerequisite cache built at threads={'all' if pt == 0 else pt} on {info.get('created_utc')}.")
            lines.append("")
        if not drows:
            lines.append(results.get("skipped", {}).get(dataset, "no results"))
            continue
        header = "| step | variant | " + " | ".join(f"t={t} wall s | t={t} dRSS MB" for t in threads) + " |"
        lines += [header, "|---|---|" + "---|---|" * len(threads)]
        order = [(s, v) for s in harness.STEPS for v in STEP_VARIANTS[s] + (("total",) if s in ("run_actionet", "run_actionet_backed") else ())]
        for step, var in order:
            cells = []
            seen = False
            for t in threads:
                rs = [r for r in drows if r["step"] == step and r["variant"] == var and r["threads"] == t]
                ok = [r for r in rs if r.get("status") == "ok"]
                seen |= bool(rs)
                if rs and not ok:
                    cells += [rs[0].get("status", "?"), "–"]
                else:
                    cells += [_fmt_stat([r["wall_s"] for r in ok], 3), _fmt_stat([r["peak_rss_mb"] for r in ok], 0)]
            if seen:
                lines.append(f"| {step} | {var} | " + " | ".join(cells) + " |")
        failures = [r for r in drows if r.get("status") != "ok"]
        if failures:
            lines += ["", "Failures:"]
            for r in failures:
                lines.append(f"- {r['step']}/{r['variant']} t={r['threads']} trial={r['trial']}: "
                             f"{r.get('status')}: {str(r.get('error', '')).splitlines()[0][:200] if r.get('error') else ''} "
                             f"(log: `{r.get('log')}`)")
    return "\n".join(lines) + "\n"


def summarize(results_dir: Path) -> Path:
    results = json.loads((results_dir / "results.json").read_text())
    out = results_dir / "summary.md"
    out.write_text(render_summary(results))
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _short_sha() -> str:
    sha = (harness._git_info(harness.REPO_ROOT) or {}).get("sha") or "nogit"
    return sha[:8]


def _ram_gb() -> Optional[float]:
    try:
        import psutil

        return round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        return None


def parse_list(value: str, allowed: Sequence[str], what: str, aliases: Mapping[str, Sequence[str]] = {}) -> List[str]:
    out: List[str] = []
    for tok in (t.strip() for t in value.split(",")):
        if not tok:
            continue
        if tok == "all" and what == "step":
            out += list(allowed)
        elif tok in aliases:
            out += list(aliases[tok])
        elif tok in allowed:
            out.append(tok)
        else:
            raise SystemExit(f"unknown {what} {tok!r}; choose from {', '.join(allowed)}")
    return list(dict.fromkeys(out))


def main_run(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", default=",".join(DEFAULT_DATASETS),
                   help=f"comma-separated datasets (default {','.join(DEFAULT_DATASETS)}); 'synthetic' = synthetic_small")
    p.add_argument("--steps", default="all", help="comma-separated steps (default: all)")
    p.add_argument("--threads", default=",".join(DEFAULT_THREADS), help="comma-separated thread counts or 'all'")
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--out", type=Path, default=None,
                   help="results directory (default tests/benchmark_results/core_cleanup/<UTC ts>_<short sha>/)")
    p.add_argument("--prep-dir", type=Path, default=None, help="prerequisite cache root (default data/_p0_scratch/perf_cache)")
    p.add_argument("--prep-threads", default="all", help="threads used to build the prerequisite cache")
    p.add_argument("--refresh-prep", action="store_true", help="rebuild the prerequisite cache")
    p.add_argument("--group-variants", action="store_true",
                   help="run all variants of a step in one child (faster; later variants then see memory retained "
                        "by earlier ones). Chained steps (%s) are always grouped." % ", ".join(CHAINED_STEPS))
    p.add_argument("--timeout-min", type=float, default=240.0, help="per-child wall-time limit (minutes)")
    p.add_argument("--rss-limit-gb", type=float, default=None, help="per-child RSS kill limit (default 90%% of RAM)")
    p.add_argument("--note", default="", help="free-text note recorded in results.json and summary.md")
    args = p.parse_args(argv)

    datasets = parse_list(args.datasets, list(harness.DATASETS), "dataset", {"synthetic": ["synthetic_small"]})
    steps = parse_list(args.steps, list(harness.STEPS), "step")
    threads = [t.strip().lower() for t in args.threads.split(",") if t.strip()]
    for t in threads:
        if t != "all" and not t.isdigit():
            raise SystemExit(f"invalid thread count {t!r}")
    ram = _ram_gb()
    rss_limit = args.rss_limit_gb if args.rss_limit_gb is not None else (0.9 * ram if ram else 1e9)
    timeout_s = args.timeout_min * 60.0
    out_dir = args.out or RESULTS_ROOT / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{_short_sha()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    prep_root = args.prep_dir or default_prep_root()
    work_root = harness.scratch_dir() / "perf_work" / out_dir.name
    work_root.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "created_utc": utc_now(),
        "status": "running",
        "argv": sys.argv,
        "config": {"datasets": datasets, "steps": steps, "threads": threads, "trials": args.trials,
                   "group_variants": args.group_variants, "timeout_s": timeout_s, "rss_limit_gb": rss_limit,
                   "prep_root": str(prep_root), "note": args.note},
        "environment": harness.environment_info(0),
        "ram_gb": ram,
        "prep": {},
        "skipped": {},
        "rows": [],
    }
    results_path = out_dir / "results.json"

    def save(status: str = "running") -> None:
        results["status"] = status
        _write_json_atomic(results_path, results)
        (out_dir / "summary.md").write_text(render_summary(results))

    save()
    print(f"[perf] results -> {out_dir}", flush=True)
    status = "complete"
    try:
        for dataset in datasets:
            ok, why = harness.dataset_available(dataset)
            if not ok:
                print(f"[perf] SKIP {dataset}: {why}", flush=True)
                results["skipped"][dataset] = f"skipped: {why}"
                save()
                continue
            try:
                results["prep"][dataset] = ensure_prep(dataset, prep_root, args.prep_threads, args.refresh_prep,
                                                       out_dir / "logs", timeout_s, rss_limit)
            except RuntimeError as exc:
                print(f"[perf] {exc}", flush=True)
                results["skipped"][dataset] = f"prerequisite build failed: {exc}"
                status = "partial"
                save()
                continue
            save()
            for t in threads:
                for step in steps:
                    if args.group_variants or step in CHAINED_STEPS:
                        groups = [list(STEP_VARIANTS[step])]
                    else:
                        groups = [[v] for v in STEP_VARIANTS[step]]
                    for trial in range(args.trials):
                        for vs in groups:
                            results["rows"] += run_case(dataset, step, vs, t, trial, prep_root / dataset, out_dir,
                                                        work_root, timeout_s, rss_limit)
                            save()
        if any(r.get("status") != "ok" for r in results["rows"]):
            status = "partial"
    except KeyboardInterrupt:
        status = "interrupted"
        print("[perf] interrupted; partial results saved", flush=True)
    finally:
        save(status)
        shutil.rmtree(work_root, ignore_errors=True)
    print(f"[perf] {status}: {results_path} and {out_dir / 'summary.md'}", flush=True)
    return 0 if status == "complete" else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["_child"]:
        _child_main(argv[1])
        return 0
    if argv[:1] == ["_prepare"]:
        _prepare_main(argv[1], argv[2], int(argv[3]))
        return 0
    if argv[:1] == ["summarize"]:
        if len(argv) != 2:
            raise SystemExit("usage: perf_baseline.py summarize RESULTS_DIR")
        print(summarize(Path(argv[1])))
        return 0
    return main_run(argv)


if __name__ == "__main__":
    sys.exit(main())

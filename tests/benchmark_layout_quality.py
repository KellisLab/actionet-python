#!/usr/bin/env python
"""Layout-quality benchmark of the UMAP engines of ``layout_network`` (plans/core_cleanup, PL.1 and PL.5).

Each run is one (dataset, engine, threads, seed): the ``run_actionet`` layout recipe, 2D from
``scale(archetype_footprint)`` and then 3D from ``scale([2D, footprint[:, 2]])`` with half the
epochs (as ``op_layout`` in ``tests/core_cleanup/harness.py``). Every run is a fresh child process,
so its wall time and peak RSS belong to it alone. Quality is measured afterwards on a fixed sample
of cells, with numpy and scipy only.

Inputs of the layout (reduction, ACTION, network, diffused footprint, labels) are computed once
per dataset, following ``run_actionet`` steps 1, 2 and 4, and cached under ``--cache-dir``
(default ``data/pl_reference_cache/<dataset>/``). Later runs reuse the cache; point ``--cache-dir``
at the same directory to compare engines on identical inputs (``prep.json`` records their SHA-256).

Metrics, at k = ``--k`` (15), on ``--sample`` cells drawn once with ``default_rng(0)``:

- ``neighborhood_preservation``: for each sampled cell, the fraction of its (up to) k
  highest-weight graph neighbors that are among its k nearest embedding neighbors. Embedding
  neighbors are searched over all cells (``cKDTree``). Cells without graph neighbors are left out.
- ``label_purity``: the fraction of the k nearest embedding neighbors (over all cells) with the
  cell's label (``label_key`` of the dataset manifest). Cells without a label are left out.
- ``trustworthiness`` (Venna and Kaski, 2001) of the embedding against the kernel reduction
  ``obsm["action"]`` (Euclidean). It is computed on the sample as its own point set: both the
  embedding neighbors and the ranks in the reduction are taken within the sample. Ranks count
  the sampled cells strictly closer than the neighbor, so ties are not broken by index.
- ``procrustes_error``: relative error after the best similarity transform (the harness's
  ``_procrustes_error``) against the seed-0 run of the same dataset, engine, threads and
  dimension. Reported only.

Engines: ``uwot`` is the current engine; ``actionet`` is the independent engine of PL. On builds
whose ``layout_network`` has no ``engine`` parameter, ``uwot`` runs without it and ``actionet``
is skipped. On later builds the engine is passed explicitly; an engine that raises
``NotImplementedError`` (the PL.2 stub) or is missing from ``build_info()["layout_engines"]`` is
skipped.

Examples
--------
Reference capture (uwot)::

    python tests/benchmark_layout_quality.py --datasets small_full,scale_subset_25k,scale_subset_200k \\
        --threads 1,4,14 --seeds 0,1,2

Both engines on the same inputs (PL.5)::

    python tests/benchmark_layout_quality.py --engines uwot,actionet --out <results dir> \\
        --coords-dir data/pl_gate --cache-dir data/pl_reference_cache

The a/b reference grid only::

    python tests/benchmark_layout_quality.py --ab-grid

Rebuild the summary of a results directory without running anything::

    python tests/benchmark_layout_quality.py --summarize-only --out <results dir>
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
CORE_REPO = REPO_ROOT / "src" / "libactionet"
sys.path.insert(0, str(HERE))

from benchmark_support import DATASET_MANIFEST, StageProfiler, dataset_path  # noqa: E402

FORMAT_VERSION = 1
PREP_VERSION = 1
METRICS_VERSION = 1

DEFAULT_OUT = REPO_ROOT / "tests" / "benchmark_results" / "core_cleanup" / "PL_reference"
DEFAULT_CACHE = REPO_ROOT / "data" / "pl_reference_cache"
DEFAULT_COORDS = REPO_ROOT / "data" / "pl_reference"

ENGINES = ("uwot", "actionet")
BENCH_DATASETS = ("small_full", "scale_subset_25k", "scale_subset_200k")
ATLAS_ENV = "ACTIONET_ATLAS_H5AD"
ATLAS_LABEL_ENV = "ACTIONET_ATLAS_LABEL_KEY"
THREAD_ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

NETWORK_KEY = "actionet"
REDUCTION_KEY = "action"
FOOTPRINT_KEY = "archetype_footprint"
N_COMPONENTS = 30
SAMPLE_SEED = 0
LAYOUT_EPOCHS = 100  # run_actionet's layout_epochs; the 3D pass uses half
LAYOUT_KWARGS = {"method": "umap", "min_dist": 1.0, "spread": 1.0}  # run_actionet defaults
QUALITY_METRICS = ("neighborhood_preservation", "label_purity", "trustworthiness")

# a/b grid (umap-learn's find_ab_params target curve)
AB_SPREADS = (0.5, 1.0, 2.0)
AB_MIN_DISTS = (0.001, 0.01, 0.1, 0.5, 1.0)
AB_PIPELINE_PAIRS = ({"spread": 1.0, "min_dist": 1.0, "used_by": "run_actionet and layout_network defaults"},)
AB_N_POINTS = 300


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False, default=_json_default) + "\n")
    os.replace(tmp, path)


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def git_info(path: Path) -> Dict[str, Any]:
    def run(*args):
        try:
            p = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, timeout=30)
            return p.stdout.strip() if p.returncode == 0 else None
        except Exception:
            return None

    status = run("status", "--porcelain", "--untracked-files=no")
    return {"sha": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(status) if status is not None else None}


def machine_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {"platform": platform.platform(), "machine": platform.machine(),
                            "cpu_count": os.cpu_count(), "python": platform.python_version()}
    if sys.platform == "darwin":
        for key in ("machdep.cpu.brand_string", "hw.perflevel0.physicalcpu", "hw.perflevel1.physicalcpu", "hw.memsize"):
            try:
                info[key] = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=10).stdout.strip()
            except Exception:
                pass
    elif sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    return info


def build_info_summary() -> Dict[str, Any]:
    try:
        import actionet as an

        bi = an.build_info()
    except Exception as exc:  # pragma: no cover - best effort
        return {"error": f"{type(exc).__name__}: {exc}"}
    out: Dict[str, Any] = {"version": bi.get("version"), "git": bi.get("git")}
    comp = bi.get("compiler") or {}
    out["compiler"] = {k: comp.get(k) for k in ("id", "version", "build_type", "cxx_flags", "march")}
    blas = bi.get("blas") or {}
    out["blas"] = blas.get("vendor")
    omp = bi.get("openmp") or {}
    out["openmp"] = {k: omp.get(k) for k in ("runtime", "version", "max_threads", "resolved_library")}
    out["simd"] = (bi.get("simd") or {}).get("jsd")
    py = bi.get("python") or {}
    out["python"] = {k: py.get(k) for k in ("version", "numpy", "scipy", "anndata", "h5py")}
    if "layout_engines" in bi:
        out["layout_engines"] = bi["layout_engines"]
    return out


def environment() -> Dict[str, Any]:
    return {
        "captured_utc": utc_now(),
        "git": {"actionet-python": git_info(REPO_ROOT), "libactionet": git_info(CORE_REPO)},
        "machine": machine_info(),
        "build_info": build_info_summary(),
    }


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


def dataset_config(name: str) -> Dict[str, Any]:
    if name == "atlas":
        env = os.environ.get(ATLAS_ENV, "").strip()
        if not env:
            raise KeyError(f"atlas needs {ATLAS_ENV}")
        return {"path": Path(env), "label_key": os.environ.get(ATLAS_LABEL_ENV, "").strip() or None}
    cfg = DATASET_MANIFEST[name]
    return {"path": dataset_path(name), "label_key": cfg["label_key"]}


def source_identity(path: Path) -> Dict[str, Any]:
    st = path.stat()
    return {"path": str(path), "resolved": str(path.resolve()), "size": st.st_size, "mtime": int(st.st_mtime)}


def available_datasets() -> List[str]:
    names = list(BENCH_DATASETS)
    if os.environ.get(ATLAS_ENV, "").strip():
        names.append("atlas")
    return names


# ---------------------------------------------------------------------------
# Prerequisite cache (child process)
# ---------------------------------------------------------------------------


CACHE_FILES = ("reduction.npy", "footprint.npy", "graph.npz", "labels.npy")


def _prepare_main(dataset: str, cache_dir: str, threads: int) -> None:
    """run_actionet steps 1, 2 and 4 (centrality does not feed the layout) on the normalized dataset."""
    import anndata as ad
    import pandas as pd
    import scipy.sparse as sp

    import actionet as an

    out = Path(cache_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in CACHE_FILES + ("prep.json",):
        (out / name).unlink(missing_ok=True)
    cfg = dataset_config(dataset)
    timings: Dict[str, float] = {}

    def timed(name, fn):
        t0 = time.perf_counter()
        res = fn()
        timings[name] = round(time.perf_counter() - t0, 3)
        print(f"[prep] {dataset}: {name} {timings[name]:.1f}s", flush=True)
        return res

    a = timed("read", lambda: ad.read_h5ad(cfg["path"]))
    n_obs, n_vars = int(a.n_obs), int(a.n_vars)
    nnz = int(a.X.nnz) if sp.issparse(a.X) else int(np.prod(a.X.shape))
    label_key = cfg["label_key"]
    if label_key is None:
        label_key = next((k for k in ("CellType", "CellLabel") if k in a.obs), None)
    if label_key is None or label_key not in a.obs:
        raise KeyError(f"{dataset}: label column {label_key!r} not in obs ({list(a.obs.columns)})")
    labels = pd.Categorical(a.obs[label_key])

    # Harness recipe for the reduction (tests/core_cleanup/harness.py op_normalize, op_reduce).
    timed("normalize", lambda: an.normalize_anndata(a))
    timed("reduce_kernel", lambda: an.reduce_kernel(a, n_components=N_COMPONENTS, svd_algorithm="auto", seed=0,
                                                     verbose=False))
    # Drop the expression matrix: the later steps read obsm/obsp only.
    b = ad.AnnData(obs=pd.DataFrame(index=a.obs_names.copy()), obsm={REDUCTION_KEY: np.asarray(a.obsm[REDUCTION_KEY])})
    del a

    # run_actionet (src/actionet/pipeline.py) step 1, with its arguments.
    timed("run_action", lambda: an.run_action(
        b, k_min=2, k_max=30, reduction_key=REDUCTION_KEY, prenormalize=True, max_iter=50,
        specificity_threshold=-3.0, min_observations=2, n_threads=threads, return_c_matrices=False,
        inplace=True, verbose=False))
    # Step 2, with run_actionet's defaults except deterministic=True, so a rebuilt cache has the same graph.
    timed("build_network", lambda: an.build_network(
        b, obsm_key="H_stacked", algorithm="k*nn", distance_metric="jsd", density=1.0, M=None,
        ef_construction=None, ef=None, k=100, mutual_edges_only=True, key_added=NETWORK_KEY,
        n_threads=threads, inplace=True, deterministic=True, verbose=False))
    # Step 4.
    timed("diffusion", lambda: an.compute_network_diffusion(
        b, scores="H_merged", network_key=NETWORK_KEY, norm_method="pagerank", key_added=FOOTPRINT_KEY,
        n_threads=threads, inplace=True))

    G = sp.csr_matrix(b.obsp[NETWORK_KEY])
    S = np.asarray(b.obsm[REDUCTION_KEY])
    F = np.asarray(b.obsm[FOOTPRINT_KEY])
    np.save(out / "reduction.npy", S)
    np.save(out / "footprint.npy", F)
    sp.save_npz(out / "graph.npz", G, compressed=False)
    np.save(out / "labels.npy", np.asarray(labels.codes, dtype=np.int32))
    deg = np.diff(G.indptr)
    info = {
        "prep_version": PREP_VERSION,
        "dataset": dataset,
        "source": source_identity(cfg["path"]),
        "n_obs": n_obs,
        "n_vars": n_vars,
        "nnz": nnz,
        "label_key": label_key,
        "label_categories": [str(c) for c in labels.categories],
        "n_unlabeled": int((labels.codes < 0).sum()),
        "reduction_shape": list(S.shape),
        "footprint_shape": list(F.shape),
        "graph": {"nnz": int(G.nnz), "dtype": str(G.dtype), "index_dtype": str(G.indices.dtype),
                  "degree_min": int(deg.min()), "degree_median": float(np.median(deg)),
                  "degree_max": int(deg.max()), "n_isolated": int((deg == 0).sum())},
        "sha256": {
            "reduction": sha256_array(S),
            "footprint": sha256_array(F),
            "graph_indptr": sha256_array(G.indptr),
            "graph_indices": sha256_array(G.indices),
            "graph_data": sha256_array(G.data),
            "labels": sha256_array(np.asarray(labels.codes, dtype=np.int32)),
        },
        "recipe": {
            "normalize": "normalize_anndata defaults",
            "reduce_kernel": {"n_components": N_COMPONENTS, "svd_algorithm": "auto", "seed": 0},
            "run_action": "run_actionet step 1 arguments (k_min=2, k_max=30, return_c_matrices=False)",
            "build_network": "run_actionet step 2 defaults (k*nn, jsd, density 1) with deterministic=True",
            "diffusion": "run_actionet step 4 (H_merged, pagerank)",
            "batch_correction": "none (as the harness and perf_baseline)",
        },
        "threads": threads,
        "timings_s": timings,
        "created_utc": utc_now(),
        "git": {"actionet-python": git_info(REPO_ROOT), "libactionet": git_info(CORE_REPO)},
    }
    write_json(out / "prep.json", info)


def child_env(threads: int) -> Dict[str, str]:
    env = dict(os.environ)
    for k in THREAD_ENV_VARS:
        env[k] = str(int(threads))
    env.pop("ACTIONET_LAYOUT_ENGINE", None)  # the engine is chosen by the argument
    env["PYTHONUNBUFFERED"] = "1"
    return env


def ensure_cache(dataset: str, cache_root: Path, threads: int, refresh: bool, log_dir: Path,
                 timeout_s: float) -> Dict[str, Any]:
    d = cache_root / dataset
    info_path = d / "prep.json"
    cfg = dataset_config(dataset)
    if info_path.exists() and not refresh and all((d / f).exists() for f in CACHE_FILES):
        info = json.loads(info_path.read_text())
        if info.get("prep_version") == PREP_VERSION and info.get("source", {}).get("size") == cfg["path"].stat().st_size:
            print(f"[layout-quality] {dataset}: reusing input cache {d}", flush=True)
            return info
        print(f"[layout-quality] {dataset}: input cache is stale; rebuilding", flush=True)
    print(f"[layout-quality] {dataset}: building input cache in {d} (threads={threads})", flush=True)
    log_path = log_dir / f"prep__{dataset}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(Path(__file__).resolve()), "_prepare", dataset, str(d), str(threads)]
    with open(log_path, "w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=child_env(threads),
                              cwd=str(REPO_ROOT), timeout=timeout_s)
    if proc.returncode != 0 or not info_path.exists():
        raise RuntimeError(f"input cache for {dataset} failed (exit {proc.returncode}); see {log_path}")
    return json.loads(info_path.read_text())


# ---------------------------------------------------------------------------
# One layout run (child process)
# ---------------------------------------------------------------------------


def engine_probe() -> Dict[str, Any]:
    """What the installed build offers: the ``engine`` parameter and ``build_info()["layout_engines"]``."""
    import actionet as an

    params = inspect.signature(an.layout_network).parameters
    info: Dict[str, Any] = {"has_engine_param": "engine" in params}
    try:
        engines = an.build_info().get("layout_engines")
    except Exception:
        engines = None
    info["layout_engines"] = engines
    return info


def engine_skip_reason(engine: str, probe: Mapping[str, Any]) -> Optional[str]:
    if not probe["has_engine_param"]:
        if engine == "uwot":
            return None
        return "layout_network has no engine parameter in this build (uwot only)"
    engines = probe.get("layout_engines")
    if isinstance(engines, (list, tuple)) and engine not in engines:
        return f"build_info()['layout_engines'] = {list(engines)} does not include {engine!r}"
    if isinstance(engines, dict) and not engines.get(engine, False):
        return f"build_info()['layout_engines'] = {engines} does not enable {engine!r}"
    return None


def _run_main(cfg_json: str) -> None:
    import anndata as ad
    import pandas as pd
    import scipy.sparse as sp

    warnings.filterwarnings("ignore", category=DeprecationWarning)
    cfg = json.loads(cfg_json)
    import actionet as an

    result: Dict[str, Any] = {"status": "running", "dims": {}}
    result_file = Path(cfg["result_file"])
    cache = Path(cfg["cache_dir"])
    try:
        F = np.load(cache / "footprint.npy")
        G = sp.load_npz(cache / "graph.npz").tocsr()
        n = G.shape[0]
        adata = ad.AnnData(obs=pd.DataFrame(index=pd.RangeIndex(n).astype(str)), obsm={FOOTPRINT_KEY: F},
                           obsp={NETWORK_KEY: G})
        extra = {"engine": cfg["engine"]} if cfg["pass_engine"] else {}
        threads, seed, epochs = int(cfg["threads"]), int(cfg["seed"]), int(cfg["epochs"])
        for dims in cfg["dims"]:
            if dims == 2:
                init = an.scale(F.copy())
                n_epochs, key = epochs, "umap_2d"
            elif dims == 3:
                if "umap_2d" not in adata.obsm:
                    raise RuntimeError("the 3D pass starts from the 2D result; run dims 2 first")
                init = an.scale(np.column_stack([
                    adata.obsm["umap_2d"], F[:, 2] if F.shape[1] > 2 else np.zeros(n)]))
                n_epochs, key = epochs // 2, "umap_3d"
            else:
                raise ValueError(f"dims must be 2 or 3, got {dims}")
            with StageProfiler(key) as prof:
                an.layout_network(adata, network_key=NETWORK_KEY, initial_coords=init, n_components=dims,
                                  n_epochs=n_epochs, seed=seed, n_threads=threads, verbose=False,
                                  key_added=key, **LAYOUT_KWARGS, **extra)
            coords = np.asarray(adata.obsm[key])
            path = Path(cfg["coords"][str(dims)])
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, coords)
            row: Dict[str, Any] = {
                "n_epochs": n_epochs, "wall_s": round(prof.elapsed, 4),
                "peak_rss_mb": round(prof.peak_rss_mb, 1), "peak_rss_abs_mb": round(prof.peak_rss_abs_mb, 1),
                "rss_before_mb": round(prof._rss0, 1), "coords_file": path.name,
                "coords_sha256": sha256_file(path), "coords_dtype": str(coords.dtype),
                "coords_shape": list(coords.shape), "finite": bool(np.isfinite(coords).all()),
            }
            params_key = f"{key}_params"
            if params_key in adata.uns:
                row["uns_params"] = json.loads(json.dumps(dict(adata.uns[params_key]), default=_json_default))
            result["dims"][str(dims)] = row
            print(f"[run] {cfg['tag']} {dims}D: {prof.elapsed:.2f}s dRSS={prof.peak_rss_mb:.0f}MB", flush=True)
        result["status"] = "ok"
    except NotImplementedError as exc:
        result.update(status="skipped", note=f"NotImplementedError: {exc}")
    except Exception as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        print(result["traceback"], file=sys.stderr, flush=True)
    try:
        result["build_git"] = an.build_info().get("git")
    except Exception:
        pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["child_ru_maxrss_mb"] = round(ru / 1e6 if sys.platform == "darwin" else ru / 1e3, 1)
    write_json(result_file, result)


def _loadavg() -> Optional[List[float]]:
    """1, 5 and 15 minute load averages of the machine (timings are only indicative under load)."""
    try:
        return [round(v, 2) for v in os.getloadavg()]
    except OSError:
        return None


def run_tag(dataset: str, engine: str, threads: int, seed: int) -> str:
    return f"{dataset}__{engine}__t{threads}__s{seed}"


def coords_path(coords_root: Path, dataset: str, engine: str, threads: int, seed: int, dims: int) -> Path:
    return coords_root / dataset / engine / f"t{threads}_s{seed}_{dims}d.npy"


def run_one(dataset: str, engine: str, threads: int, seed: int, dims: Sequence[int], epochs: int,
            cache_dir: Path, coords_root: Path, out_dir: Path, probe: Mapping[str, Any],
            prep: Mapping[str, Any], timeout_s: float, force: bool) -> Dict[str, Any]:
    tag = run_tag(dataset, engine, threads, seed)
    run_file = out_dir / "runs" / f"{tag}.json"
    if run_file.exists() and not force:
        old = json.loads(run_file.read_text())
        same = (old.get("status") == "ok" and old.get("epochs") == epochs
                and sorted(int(d) for d in old.get("dims", {})) == sorted(dims)
                and old.get("inputs_sha256") == prep.get("sha256")
                and all(coords_path(coords_root, dataset, engine, threads, seed, d).exists() for d in dims))
        if same:
            print(f"[layout-quality] {tag}: done before; reusing (use --force to rerun)", flush=True)
            return old
    base: Dict[str, Any] = {
        "format_version": FORMAT_VERSION, "dataset": dataset, "engine": engine, "threads": threads,
        "seed": seed, "epochs": epochs, "epochs_3d": epochs // 2, "layout_kwargs": dict(LAYOUT_KWARGS),
        "sample": None, "inputs_sha256": prep.get("sha256"), "label_key": prep.get("label_key"),
        "n_obs": prep.get("n_obs"), "started_utc": utc_now(), "loadavg_start": _loadavg(),
    }
    reason = engine_skip_reason(engine, probe)
    if reason is not None:
        base.update(status="skipped", note=reason, dims={})
        print(f"[layout-quality] {tag}: skipped ({reason})", flush=True)
        write_json(run_file, base)
        return base
    result_file = coords_root / "_tmp" / f"{tag}.json"
    result_file.unlink(missing_ok=True)
    cfg = {
        "tag": tag, "engine": engine, "pass_engine": bool(probe["has_engine_param"]), "threads": threads,
        "seed": seed, "epochs": epochs, "dims": sorted(dims), "cache_dir": str(cache_dir),
        "result_file": str(result_file),
        "coords": {str(d): str(coords_path(coords_root, dataset, engine, threads, seed, d)) for d in dims},
    }
    log_path = coords_root / "logs" / f"{tag}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(Path(__file__).resolve()), "_run", json.dumps(cfg)]
    t0 = time.perf_counter()
    status = None
    try:
        with open(log_path, "w") as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=child_env(threads),
                                  cwd=str(REPO_ROOT), timeout=timeout_s)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        rc, status = None, "timeout"
    child = json.loads(result_file.read_text()) if result_file.exists() else {}
    result_file.unlink(missing_ok=True)
    base.update(child)
    if status == "timeout":
        base.update(status="timeout", error=f"wall time > {timeout_s:.0f}s")
    elif not child:
        base.update(status="crashed", error=f"exit code {rc}; see {log_path}")
    base["child_wall_s"] = round(time.perf_counter() - t0, 2)
    base["child_env_threads"] = {k: str(threads) for k in THREAD_ENV_VARS}
    base["finished_utc"] = utc_now()
    base["loadavg_end"] = _loadavg()
    write_json(run_file, base)
    walls = " ".join(f"{d}D {r['wall_s']:.2f}s/{r['peak_rss_mb']:.0f}MB" for d, r in sorted(base.get("dims", {}).items()))
    print(f"[layout-quality] {tag}: {base['status']} {walls}", flush=True)
    return base


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def draw_sample(n: int, size: int) -> np.ndarray:
    m = min(int(size), int(n))
    rng = np.random.default_rng(SAMPLE_SEED)
    return np.sort(rng.choice(n, size=m, replace=False)).astype(np.int64)


def _drop_self(nn: np.ndarray, self_idx: np.ndarray, k: int) -> np.ndarray:
    """First ``k`` neighbors other than the point itself (it can be missing or out of place with duplicates)."""
    is_self = nn == self_idx[:, None]
    order = np.argsort(is_self, axis=1, kind="stable")
    return np.take_along_axis(nn, order, axis=1)[:, :k]


def embedding_knn(Y: np.ndarray, rows: np.ndarray, k: int) -> np.ndarray:
    """k nearest neighbors (over all points of ``Y``) of the points ``rows``, without the point itself."""
    from scipy.spatial import cKDTree

    tree = cKDTree(Y)
    _, nn = tree.query(Y[rows], k=k + 1, workers=-1)
    return _drop_self(np.asarray(nn, dtype=np.int64), rows, k)


def graph_top_neighbors(G, rows: np.ndarray, k: int) -> List[np.ndarray]:
    """For each row, its up to ``k`` highest-weight neighbors (self-loops removed; ties by index)."""
    out = []
    indptr, indices, data = G.indptr, G.indices, G.data
    for i in rows:
        s, e = indptr[i], indptr[i + 1]
        cols = np.asarray(indices[s:e], dtype=np.int64)
        w = np.asarray(data[s:e], dtype=np.float64)
        keep = cols != i
        cols, w = cols[keep], w[keep]
        if cols.size > k:
            cols = cols[np.lexsort((cols, -w))[:k]]
        out.append(cols)
    return out


def neighborhood_preservation(graph_nbrs: Sequence[np.ndarray], emb_nn: np.ndarray) -> Tuple[float, int]:
    vals = []
    for g, e in zip(graph_nbrs, emb_nn):
        if g.size:
            vals.append(np.intersect1d(g, e, assume_unique=False).size / g.size)
    return (float(np.mean(vals)) if vals else float("nan")), len(vals)


def label_purity(codes: np.ndarray, rows: np.ndarray, emb_nn: np.ndarray) -> Tuple[float, int]:
    own = codes[rows]
    ok = own >= 0
    if not ok.any():
        return float("nan"), 0
    same = codes[emb_nn[ok]] == own[ok][:, None]
    return float(same.mean(axis=1).mean()), int(ok.sum())


def trustworthiness(X: np.ndarray, Y: np.ndarray, k: int, chunk: int = 256) -> float:
    """Venna and Kaski (2001) trustworthiness of ``Y`` against ``X`` (both the same point set).

    T(k) = 1 - 2 / (n k (2n - 3k - 1)) * sum_i sum_{j in U_k(i)} (r(i, j) - k), where U_k(i) are the
    embedding k-NN of i that are not among its k-NN in X, and r(i, j) is the rank of j by distance
    from i in X (1 = nearest). Here r(i, j) = 1 + #{l != i : d_X(i, l) < d_X(i, j)}.
    """
    from scipy.spatial import cKDTree
    from scipy.spatial.distance import cdist

    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    n = X.shape[0]
    if n <= 3 * k + 1:
        return float("nan")
    _, nn = cKDTree(Y).query(Y, k=k + 1, workers=-1)
    nn = _drop_self(np.asarray(nn, dtype=np.int64), np.arange(n), k)
    total = 0
    for s in range(0, n, chunk):
        rows = np.arange(s, min(n, s + chunk))
        D = cdist(X[rows], X, "sqeuclidean")
        D[np.arange(rows.size), rows] = np.inf
        d_nn = np.take_along_axis(D, nn[rows], axis=1)
        ranks = 1 + (D[:, None, :] < d_nn[:, :, None]).sum(axis=2)
        total += int(np.maximum(ranks - k, 0).sum())
    return float(1.0 - 2.0 / (n * k * (2.0 * n - 3.0 * k - 1.0)) * total)


def procrustes_error(n: np.ndarray, g: np.ndarray) -> float:
    """Same definition as ``tests/core_cleanup/harness.py::_procrustes_error``."""
    if not (np.isfinite(n).all() and np.isfinite(g).all()):
        return float("nan")
    nc = n - n.mean(axis=0)
    gc = g - g.mean(axis=0)
    denom = np.linalg.norm(gc)
    if denom == 0:
        return float(np.linalg.norm(nc))
    U, S, Vt = np.linalg.svd(nc.T @ gc)
    R = U @ Vt
    ss = float(np.sum(nc * nc))
    scale = float(S.sum() / ss) if ss > 0 else 1.0
    return float(np.linalg.norm(scale * nc @ R - gc) / denom)


class DatasetInputs:
    """Cached inputs and per-sample precomputations of one dataset, for the metrics."""

    def __init__(self, cache_dir: Path, sample_size: int, k: int):
        import scipy.sparse as sp

        self.cache_dir = cache_dir
        self.k = k
        self.S = np.load(cache_dir / "reduction.npy")
        self.G = sp.load_npz(cache_dir / "graph.npz").tocsr()
        self.codes = np.load(cache_dir / "labels.npy")
        self.n = self.G.shape[0]
        self.rows = draw_sample(self.n, sample_size)
        self.graph_nbrs = graph_top_neighbors(self.G, self.rows, k)
        deg = np.array([g.size for g in self.graph_nbrs])
        self.sample_info = {
            "size": int(self.rows.size), "seed": SAMPLE_SEED, "indices_sha256": sha256_array(self.rows),
            "n_without_graph_neighbors": int((deg == 0).sum()), "n_with_fewer_than_k": int((deg < k).sum()),
        }


def compute_metrics(inputs: DatasetInputs, Y: np.ndarray, ref: Optional[np.ndarray]) -> Dict[str, Any]:
    k = inputs.k
    rows = inputs.rows
    t0 = time.perf_counter()
    if not np.isfinite(Y).all():
        return {"error": "non-finite coordinates"}
    nn = embedding_knn(Y, rows, k)
    np_val, np_n = neighborhood_preservation(inputs.graph_nbrs, nn)
    lp_val, lp_n = label_purity(inputs.codes, rows, nn)
    tw = trustworthiness(inputs.S[rows], Y[rows], k)
    out = {
        "neighborhood_preservation": np_val, "neighborhood_preservation_n": np_n,
        "label_purity": lp_val, "label_purity_n": lp_n,
        "trustworthiness": tw,
        "procrustes_error": procrustes_error(Y, ref) if ref is not None else None,
        "metrics_s": round(time.perf_counter() - t0, 2),
    }
    return out


def update_metrics(dataset: str, cache_dir: Path, coords_root: Path, out_dir: Path, sample_size: int,
                   k: int) -> None:
    runs = [json.loads(p.read_text()) for p in sorted((out_dir / "runs").glob(f"{dataset}__*.json"))]
    runs = [r for r in runs if r.get("status") == "ok"]
    if not runs:
        return
    print(f"[layout-quality] {dataset}: metrics for {len(runs)} runs (sample {sample_size}, k={k})", flush=True)
    inputs = DatasetInputs(cache_dir, sample_size, k)
    for r in runs:
        for dims, row in r["dims"].items():
            d = int(dims)
            path = coords_path(coords_root, dataset, r["engine"], r["threads"], r["seed"], d)
            if not path.exists():
                row["metrics"] = {"error": f"coordinates not found: {path}"}
                continue
            Y = np.load(path)
            ref = None
            if r["seed"] != 0:
                ref_path = coords_path(coords_root, dataset, r["engine"], r["threads"], 0, d)
                ref = np.load(ref_path) if ref_path.exists() else None
            else:
                ref = Y
            row["metrics"] = compute_metrics(inputs, Y, ref)
        r["sample"] = inputs.sample_info
        r["metrics_version"] = METRICS_VERSION
        r["k"] = k
        write_json(out_dir / "runs" / f"{run_tag(dataset, r['engine'], r['threads'], r['seed'])}.json", r)
        vals = " ".join(
            f"{d}D np={m['metrics'].get('neighborhood_preservation', float('nan')):.4f} "
            f"lp={m['metrics'].get('label_purity', float('nan')):.4f} tw={m['metrics'].get('trustworthiness', float('nan')):.4f}"
            for d, m in sorted(r["dims"].items()))
        print(f"[layout-quality]   {run_tag(dataset, r['engine'], r['threads'], r['seed'])}: {vals}", flush=True)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _stats(values: Iterable[Optional[float]]) -> Dict[str, Any]:
    v = [float(x) for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return {"mean": None, "sd": None, "n": 0}
    sd = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    return {"mean": float(np.mean(v)), "sd": sd, "n": len(v), "min": float(min(v)), "max": float(max(v))}


def load_runs(out_dir: Path) -> List[Dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted((out_dir / "runs").glob("*.json"))]


def summarize(out_dir: Path, coords_root: Path, max_coords_kb: float = 1024) -> Dict[str, Any]:
    runs = load_runs(out_dir)
    ok = [r for r in runs if r.get("status") == "ok"]
    groups: Dict[Tuple[str, str, int, int], List[Dict[str, Any]]] = {}
    pooled: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = {}
    for r in ok:
        for dims, row in r["dims"].items():
            groups.setdefault((r["dataset"], r["engine"], int(dims), int(r["threads"])), []).append((r, row))
            pooled.setdefault((r["dataset"], r["engine"], int(dims)), []).append((r, row))

    def agg(items):
        m = {name: _stats(row.get("metrics", {}).get(name) for _, row in items) for name in QUALITY_METRICS}
        m["procrustes_error"] = _stats(row.get("metrics", {}).get("procrustes_error")
                                       for r, row in items if r["seed"] != 0)
        m["wall_s"] = _stats(row.get("wall_s") for _, row in items)
        m["peak_rss_mb"] = _stats(row.get("peak_rss_mb") for _, row in items)
        m["peak_rss_abs_mb"] = _stats(row.get("peak_rss_abs_mb") for _, row in items)
        return m

    rows = []
    for (ds, eng, dims, thr), items in sorted(groups.items(), key=lambda kv: (_ds_order(kv[0][0]), kv[0][1:])):
        rows.append({"dataset": ds, "engine": eng, "dims": dims, "threads": thr,
                     "seeds": sorted(r["seed"] for r, _ in items), **agg(items)})
    pooled_rows = []
    for (ds, eng, dims), items in sorted(pooled.items(), key=lambda kv: (_ds_order(kv[0][0]), kv[0][1:])):
        pooled_rows.append({"dataset": ds, "engine": eng, "dims": dims,
                            "threads": sorted({r["threads"] for r, _ in items}),
                            "seeds": sorted({r["seed"] for r, _ in items}), **agg(items)})

    # Determinism: the same seed across thread counts.
    det: Dict[Tuple[str, str, int, int], Dict[int, Tuple[str, Path]]] = {}
    for r in ok:
        for dims, row in r["dims"].items():
            det.setdefault((r["dataset"], r["engine"], int(r["seed"]), int(dims)), {})[int(r["threads"])] = (
                row["coords_sha256"], coords_path(coords_root, r["dataset"], r["engine"], r["threads"], r["seed"], int(dims)))
    det_rows = []
    for (ds, eng, seed, dims), by_thr in sorted(det.items(), key=lambda kv: (_ds_order(kv[0][0]), kv[0][1:])):
        thr = sorted(by_thr)
        shas = {t: by_thr[t][0] for t in thr}
        row: Dict[str, Any] = {"dataset": ds, "engine": eng, "seed": seed, "dims": dims, "threads": thr,
                               "bitwise_equal": len(set(shas.values())) == 1}
        if not row["bitwise_equal"] and len(thr) > 1:
            base_t = thr[0]
            try:
                base = np.load(by_thr[base_t][1])
                row["vs_threads"] = base_t
                row["procrustes_vs_lowest_threads"] = {
                    str(t): procrustes_error(np.load(by_thr[t][1]), base) for t in thr[1:]}
                row["max_abs_diff_vs_lowest_threads"] = {
                    str(t): float(np.max(np.abs(np.load(by_thr[t][1]) - base))) for t in thr[1:]}
            except OSError as exc:
                row["error"] = str(exc)
        det_rows.append(row)

    summary: Dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "generated_utc": utc_now(),
        "environment": environment(),
        "n_runs": len(runs),
        "status_counts": _counts(r.get("status") for r in runs),
        "skipped": sorted({(r["engine"], r.get("note", "")) for r in runs if r.get("status") == "skipped"}),
        "failed": [{"tag": run_tag(r["dataset"], r["engine"], r["threads"], r["seed"]), "status": r.get("status"),
                    "error": r.get("error")} for r in runs if r.get("status") not in ("ok", "skipped")],
        "rows": rows,
        "pooled": pooled_rows,
        "determinism": det_rows,
        "gate": gate_rows(pooled_rows, rows),
        "samples": {r["dataset"]: r.get("sample") for r in ok},
        "inputs_sha256": {r["dataset"]: r.get("inputs_sha256") for r in ok},
    }
    write_sha256sums(ok, coords_root, out_dir)
    summary["coords_in_results"] = export_small_coords(ok, coords_root, out_dir, max_coords_kb)
    write_json(out_dir / "summary.json", summary)
    (out_dir / "summary.md").write_text(render_markdown(summary))
    return summary


def _counts(values: Iterable[Any]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return out


def _ds_order(name: str) -> int:
    order = list(BENCH_DATASETS) + ["atlas"]
    return order.index(name) if name in order else len(order)


def gate_rows(pooled_rows: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The PL.5 quality and wall-time checks of each engine against uwot (empty with one engine)."""
    out: List[Dict[str, Any]] = []
    ref = {(r["dataset"], r["dims"]): r for r in pooled_rows if r["engine"] == "uwot"}
    for r in pooled_rows:
        if r["engine"] == "uwot" or (r["dataset"], r["dims"]) not in ref:
            continue
        u = ref[(r["dataset"], r["dims"])]
        for name in QUALITY_METRICS:
            um, us, nm = u[name]["mean"], u[name]["sd"], r[name]["mean"]
            if um is None or nm is None:
                continue
            margin = max(0.01, 2.0 * (us or 0.0))
            out.append({"check": "quality", "dataset": r["dataset"], "dims": r["dims"], "engine": r["engine"],
                        "metric": name, "uwot_mean": um, "uwot_sd": us, "new_mean": nm, "margin": margin,
                        "pass": bool(nm >= um - margin)})
    ref_t = {(r["dataset"], r["dims"], r["threads"]): r for r in rows if r["engine"] == "uwot"}
    for r in rows:
        key = (r["dataset"], r["dims"], r["threads"])
        if r["engine"] == "uwot" or key not in ref_t:
            continue
        u = ref_t[key]
        um, nm = u["wall_s"]["mean"], r["wall_s"]["mean"]
        if um is None or nm is None:
            continue
        out.append({"check": "wall_time", "dataset": r["dataset"], "dims": r["dims"], "threads": r["threads"],
                    "engine": r["engine"], "uwot_mean_s": um, "new_mean_s": nm, "ratio": nm / um if um else None,
                    "pass": bool(nm <= um),
                    "uwot_peak_rss_mb": u["peak_rss_mb"]["mean"], "new_peak_rss_mb": r["peak_rss_mb"]["mean"]})
    return out


def _fmt_ms(stat: Mapping[str, Any], digits: int) -> str:
    if not stat or stat.get("mean") is None:
        return "-"
    if stat.get("n", 0) > 1:
        return f"{stat['mean']:.{digits}f} ± {stat['sd']:.{digits}f}"
    return f"{stat['mean']:.{digits}f}"


def _table(header: Sequence[str], body: Sequence[Sequence[str]]) -> List[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return lines


def render_markdown(s: Mapping[str, Any]) -> str:
    env = s["environment"]
    g = env["git"]
    lines = [
        "# Layout quality (tests/benchmark_layout_quality.py)",
        "",
        f"Generated {s['generated_utc']}. actionet-python `{(g['actionet-python'] or {}).get('sha')}`, "
        f"libactionet `{(g['libactionet'] or {}).get('sha')}`, {env['machine'].get('machdep.cpu.brand_string', env['machine'].get('cpu', env['machine']['machine']))}, "
        f"{env['machine'].get('cpu_count')} logical CPUs.",
        "",
        f"Runs: {s['n_runs']} ({', '.join(f'{k}: {v}' for k, v in sorted(s['status_counts'].items()))}).",
        "",
        "Mean ± sd over seeds. Quality metrics at k = 15 on the fixed sample; Procrustes error against seed 0 "
        "(seeds other than 0 only). Wall time and dRSS (peak RSS above the start of the call) of the "
        "`layout_network` call.",
        "",
    ]
    if s["skipped"]:
        lines += ["Skipped: " + "; ".join(f"`{e}` ({n})" for e, n in s["skipped"]), ""]
    if s["failed"]:
        lines += ["Failed: " + "; ".join(f"`{f['tag']}` {f['status']}: {f['error']}" for f in s["failed"]), ""]
    lines += ["## Per thread count", ""]
    body = []
    for r in s["rows"]:
        body.append([r["dataset"], r["engine"], f"{r['dims']}D", r["threads"], len(r["seeds"]),
                     _fmt_ms(r["neighborhood_preservation"], 4), _fmt_ms(r["label_purity"], 4),
                     _fmt_ms(r["trustworthiness"], 4), _fmt_ms(r["procrustes_error"], 3),
                     _fmt_ms(r["wall_s"], 2), _fmt_ms(r["peak_rss_mb"], 0)])
    lines += _table(["dataset", "engine", "dims", "threads", "seeds", "neighborhood pres.", "label purity",
                     "trustworthiness", "Procrustes vs seed 0", "wall s", "dRSS MB"], body)
    lines += ["", "## Pooled over thread counts and seeds", ""]
    body = []
    for r in s["pooled"]:
        body.append([r["dataset"], r["engine"], f"{r['dims']}D", ",".join(map(str, r["threads"])),
                     r["neighborhood_preservation"]["n"],
                     _fmt_ms(r["neighborhood_preservation"], 4), _fmt_ms(r["label_purity"], 4),
                     _fmt_ms(r["trustworthiness"], 4)])
    lines += _table(["dataset", "engine", "dims", "threads", "runs", "neighborhood pres.", "label purity",
                     "trustworthiness"], body)
    lines += ["", "## Determinism across thread counts (same seed)", ""]
    body = []
    for r in s["determinism"]:
        extra = ""
        if not r["bitwise_equal"] and "procrustes_vs_lowest_threads" in r:
            extra = ", ".join(f"t{t}: {v:.2e}" for t, v in r["procrustes_vs_lowest_threads"].items())
        body.append([r["dataset"], r["engine"], r["seed"], f"{r['dims']}D", ",".join(map(str, r["threads"])),
                     "yes" if r["bitwise_equal"] else "no", extra])
    lines += _table(["dataset", "engine", "seed", "dims", "threads", "bitwise equal",
                     f"Procrustes vs lowest thread count"], body)
    if s["gate"]:
        lines += ["", "## PL.5 checks against uwot", ""]
        q = [r for r in s["gate"] if r["check"] == "quality"]
        lines += _table(["dataset", "dims", "engine", "metric", "uwot", "new", "margin", "pass"],
                        [[r["dataset"], f"{r['dims']}D", r["engine"], r["metric"],
                          f"{r['uwot_mean']:.4f} ± {r['uwot_sd']:.4f}", f"{r['new_mean']:.4f}", f"{r['margin']:.4f}",
                          "yes" if r["pass"] else "NO"] for r in q])
        w = [r for r in s["gate"] if r["check"] == "wall_time"]
        lines += [""]
        lines += _table(["dataset", "dims", "threads", "engine", "uwot s", "new s", "ratio", "pass",
                         "uwot dRSS MB", "new dRSS MB"],
                        [[r["dataset"], f"{r['dims']}D", r["threads"], r["engine"], f"{r['uwot_mean_s']:.2f}",
                          f"{r['new_mean_s']:.2f}", f"{r['ratio']:.2f}", "yes" if r["pass"] else "NO",
                          f"{r['uwot_peak_rss_mb']:.0f}", f"{r['new_peak_rss_mb']:.0f}"] for r in w])
    lines.append("")
    return "\n".join(lines)


def export_small_coords(ok_runs: Sequence[Mapping[str, Any]], coords_root: Path, out_dir: Path,
                        max_kb: float) -> List[str]:
    """Write ``coords_<dataset>.npz`` (compressed) to ``out_dir`` for datasets whose coordinates fit in ``max_kb``.

    Each distinct array of an engine (by SHA-256) is stored once, under ``<engine>_s<seed>_<dims>d_t<threads>``, where
    ``threads`` lists every thread count that gave these exact bytes (for example ``t1-4-14``).
    """
    import io

    written = []
    by_ds: Dict[str, Dict[Tuple[str, str], List[Tuple[int, Path, str, int, int]]]] = {}
    for r in ok_runs:
        for dims, row in r["dims"].items():
            by_ds.setdefault(r["dataset"], {}).setdefault((r["engine"], row["coords_sha256"]), []).append(
                (int(r["threads"]), coords_path(coords_root, r["dataset"], r["engine"], r["threads"], r["seed"], int(dims)),
                 r["engine"], int(r["seed"]), int(dims)))
    for ds, groups in by_ds.items():
        target = out_dir / f"coords_{ds}.npz"
        arrays: Dict[str, np.ndarray] = {}
        try:
            for sha, items in sorted(groups.items(), key=lambda kv: (kv[1][0][2], kv[1][0][3], kv[1][0][4])):
                items = sorted(items)
                engine, seed, dims = items[0][2], items[0][3], items[0][4]
                arrays[f"{engine}_s{seed}_{dims}d_t{'-'.join(str(t) for t, *_ in items)}"] = np.load(items[0][1])
        except OSError:
            continue
        raw = sum(a.nbytes for a in arrays.values())
        if raw > 8 * max_kb * 1024:  # cannot compress below the limit
            target.unlink(missing_ok=True)
            continue
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        if len(buf.getvalue()) <= max_kb * 1024:
            target.write_bytes(buf.getvalue())
            written.append(target.name)
        else:
            target.unlink(missing_ok=True)
    return written


def write_sha256sums(ok_runs: Sequence[Mapping[str, Any]], coords_root: Path, out_dir: Path) -> None:
    entries = []
    for r in ok_runs:
        for dims, row in r["dims"].items():
            rel = coords_path(coords_root, r["dataset"], r["engine"], r["threads"], r["seed"], int(dims)).relative_to(coords_root)
            entries.append((str(rel), row["coords_sha256"]))
    entries.sort()
    text = "".join(f"{sha}  {rel}\n" for rel, sha in entries)
    (out_dir / "SHA256SUMS").write_text(text)


# ---------------------------------------------------------------------------
# a/b reference grid
# ---------------------------------------------------------------------------


def fit_ab(spread: float, min_dist: float) -> Dict[str, Any]:
    """umap-learn's ``find_ab_params`` (BSD-3): fit 1 / (1 + a x^(2b)) to the offset exponential."""
    from scipy.optimize import curve_fit

    def curve(x, a, b):
        return 1.0 / (1.0 + a * x ** (2 * b))

    xv = np.linspace(0, spread * 3, AB_N_POINTS)
    yv = np.zeros(xv.shape)
    yv[xv < min_dist] = 1.0
    yv[xv >= min_dist] = np.exp(-(xv[xv >= min_dist] - min_dist) / spread)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        params, _ = curve_fit(curve, xv, yv)
    a, b = float(params[0]), float(params[1])
    resid = curve(xv, a, b) - yv
    return {"spread": spread, "min_dist": min_dist, "a": a, "b": b,
            "rms_residual": float(np.sqrt(np.mean(resid ** 2))), "max_abs_residual": float(np.max(np.abs(resid)))}


def write_ab_grid(out_dir: Path) -> Path:
    import scipy

    grid = [fit_ab(s, m) for s in AB_SPREADS for m in AB_MIN_DISTS]
    for pair in AB_PIPELINE_PAIRS:
        for g in grid:
            if g["spread"] == pair["spread"] and g["min_dist"] == pair["min_dist"]:
                g["used_by"] = pair["used_by"]
                break
        else:
            grid.append({**fit_ab(pair["spread"], pair["min_dist"]), "used_by": pair["used_by"]})
    doc = {
        "description": ("a and b of 1 / (1 + a x^(2b)) fitted to y = 1 for x < min_dist, else "
                        "exp(-(x - min_dist) / spread), on x = linspace(0, 3 * spread, 300) (x = 0 included), "
                        "with scipy.optimize.curve_fit defaults (Levenberg-Marquardt, p0 = (1, 1)), as "
                        "umap-learn's find_ab_params (BSD-3)."),
        "n_points": AB_N_POINTS,
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "generated_utc": utc_now(),
        "grid": grid,
    }
    path = out_dir / "ab_grid.json"
    write_json(path, doc)
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _int_list(value: str) -> List[int]:
    return [int(v) for v in value.split(",") if v.strip()]


def _str_list(value: str) -> List[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "_prepare":
        _prepare_main(argv[1], argv[2], int(argv[3]))
        return 0
    if argv and argv[0] == "_run":
        _run_main(argv[1])
        return 0

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engines", default="uwot", help="comma-separated: uwot, actionet (default: uwot)")
    p.add_argument("--datasets", default="small_full",
                   help=f"comma-separated: {', '.join(BENCH_DATASETS)}, and atlas when {ATLAS_ENV} is set")
    p.add_argument("--threads", default="1,4,14")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--dims", default="2,3", help="2 and/or 3; 3 needs 2 (the 3D pass starts from the 2D result)")
    p.add_argument("--epochs", type=int, default=LAYOUT_EPOCHS, help="2D epochs; the 3D pass uses half")
    p.add_argument("--sample", type=int, default=10000, help="cells in the metric sample (all if fewer)")
    p.add_argument("--k", type=int, default=15)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="per-run and summary JSON/Markdown")
    p.add_argument("--coords-dir", type=Path, default=DEFAULT_COORDS, help="coordinates (.npy) and logs")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE, help="per-dataset layout inputs")
    p.add_argument("--prep-threads", type=int, default=os.cpu_count() or 1)
    p.add_argument("--timeout", type=float, default=4 * 3600, help="seconds per child process")
    p.add_argument("--force", action="store_true", help="rerun runs that have results")
    p.add_argument("--refresh-cache", action="store_true", help="rebuild the input caches")
    p.add_argument("--ab-grid", action="store_true", help="write ab_grid.json to --out and exit")
    p.add_argument("--summarize-only", action="store_true", help="rebuild summary.{json,md} and SHA256SUMS")
    p.add_argument("--max-coords-kb", type=float, default=1024,
                   help="also write coords_<dataset>.npz to --out when it fits in this many KiB (0: never)")
    args = p.parse_args(argv)

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.ab_grid:
        path = write_ab_grid(out_dir)
        print(f"[layout-quality] wrote {path}", flush=True)
        return 0
    if args.summarize_only:
        summarize(out_dir, args.coords_dir, args.max_coords_kb)
        print(f"[layout-quality] wrote {out_dir / 'summary.md'}", flush=True)
        return 0

    engines = _str_list(args.engines)
    for e in engines:
        if e not in ENGINES:
            p.error(f"unknown engine {e!r}; expected {ENGINES}")
    datasets = _str_list(args.datasets)
    allowed = available_datasets()
    for d in datasets:
        if d not in allowed:
            p.error(f"unknown or unavailable dataset {d!r}; expected one of {allowed}")
    dims = sorted(set(_int_list(args.dims)))
    if not set(dims) <= {2, 3} or dims == [3]:
        p.error("--dims must be 2 or 2,3 (the 3D pass starts from the 2D result)")
    threads, seeds = _int_list(args.threads), _int_list(args.seeds)
    if 0 not in seeds:
        print("[layout-quality] note: seed 0 is not in --seeds; Procrustes errors need its runs", flush=True)

    probe = engine_probe()
    print(f"[layout-quality] engine probe: {probe}", flush=True)
    log_dir = args.coords_dir / "logs"
    done: List[str] = []
    for ds in datasets:
        path = dataset_config(ds)["path"]
        if not Path(path).exists():
            print(f"[layout-quality] {ds}: dataset file not found ({path}); skipping", flush=True)
            continue
        prep = ensure_cache(ds, args.cache_dir, args.prep_threads, args.refresh_cache, log_dir, args.timeout)
        for eng in engines:
            for thr in threads:
                for seed in seeds:
                    run_one(ds, eng, thr, seed, dims, args.epochs, args.cache_dir / ds, args.coords_dir, out_dir,
                            probe, prep, args.timeout, args.force)
        update_metrics(ds, args.cache_dir / ds, args.coords_dir, out_dir, args.sample, args.k)
        done.append(ds)
    summarize(out_dir, args.coords_dir, args.max_coords_kb)
    print(f"[layout-quality] datasets done: {done}; wrote {out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Atlas input cache of tests/benchmark_layout_quality.py without loading X into memory.

_prepare_main reads the whole atlas (ad.read_h5ad) and normalizes it in memory; at 1.48M cells that
peaked above the 188 GB of the machine (OOM kill, 2027-01-01). This script runs the same recipe on a
backed, read-only object: the normalization is reduce_kernel's lazy transform (normalize_anndata's
defaults: target_sum 1e4, natural log, pseudocount 1), so "auto" resolves to Halko (backed) instead of
Lanczos (in memory). Steps 1, 2 and 4 of run_actionet are those of _prepare_main. The files and
prep.json have the benchmark's format, so ensure_cache reuses them.

    python prep_atlas_backed.py <repo> <cache dir> <threads>
"""

import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np

repo, out, threads = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
sys.path.insert(0, str(repo / "tests"))
spec = importlib.util.spec_from_file_location("blq", repo / "tests" / "benchmark_layout_quality.py")
blq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(blq)

import anndata as ad  # noqa: E402
import h5py  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402

import actionet as an  # noqa: E402

out.mkdir(parents=True, exist_ok=True)
for name in blq.CACHE_FILES + ("prep.json",):
    (out / name).unlink(missing_ok=True)
cfg = blq.dataset_config("atlas")
timings = {}


def timed(name, fn):
    t0 = time.perf_counter()
    res = fn()
    timings[name] = round(time.perf_counter() - t0, 3)
    print(f"[prep] atlas: {name} {timings[name]:.1f}s", flush=True)
    return res


with h5py.File(cfg["path"], "r") as f:
    nnz = int(f["X"]["data"].shape[0])
# deterministic=True inserts on one thread: at 1.48M cells (ef_construction 6090) it had not finished
# after 2.8 h, so the atlas uses run_actionet's default. ATLAS_DETERMINISTIC=1 restores the benchmark's.
deterministic = os.environ.get("ATLAS_DETERMINISTIC", "0") == "1"
stage = out / "_stage_action.h5ad"  # the ACTION results, so that a rerun starts at the network
if stage.exists():
    b = timed("read_stage", lambda: ad.read_h5ad(stage))
    labels = pd.Categorical(b.obs["label"])
    n_obs, n_vars, params = b.n_obs, int(b.uns["n_vars"]), dict(b.uns["reduction_params"])
    timings.update({k: float(v) for k, v in b.uns["timings"].items()})
    label_key = cfg["label_key"]
else:
    a = timed("read_backed", lambda: ad.read_h5ad(cfg["path"], backed="r"))
    an.set_auto_persist(a, False)
    n_obs, n_vars = int(a.n_obs), int(a.n_vars)
    label_key = cfg["label_key"]
    labels = pd.Categorical(a.obs[label_key])
    lt = timed("lazy_transform", lambda: an.create_lazy_transform(a))
    timed("reduce_kernel", lambda: an.reduce_kernel(a, n_components=blq.N_COMPONENTS, svd_algorithm="auto", seed=0,
                                                     verbose=False, lazy_transform=lt, backed_n_threads=threads))
    params = dict(a.uns.get(f"{blq.REDUCTION_KEY}_reduction_params", {}))
    b = ad.AnnData(obs=pd.DataFrame({"label": labels}, index=a.obs_names.copy()),
                   obsm={blq.REDUCTION_KEY: np.asarray(a.obsm[blq.REDUCTION_KEY])})
    a.file.close()
    del a
    timed("run_action", lambda: an.run_action(
        b, k_min=2, k_max=30, reduction_key=blq.REDUCTION_KEY, prenormalize=True, max_iter=50,
        specificity_threshold=-3.0, min_observations=2, n_threads=threads, return_c_matrices=False,
        inplace=True, verbose=False))
    b.uns["n_vars"] = n_vars
    b.uns["reduction_params"] = {k: v for k, v in params.items() if v is not None}
    b.uns["timings"] = dict(timings)
    b.write_h5ad(stage)

timed("build_network", lambda: an.build_network(
    b, obsm_key="H_stacked", algorithm="k*nn", distance_metric="jsd", density=1.0, M=None,
    ef_construction=None, ef=None, k=100, mutual_edges_only=True, key_added=blq.NETWORK_KEY,
    n_threads=threads, inplace=True, deterministic=deterministic, verbose=False))
timed("diffusion", lambda: an.compute_network_diffusion(
    b, scores="H_merged", network_key=blq.NETWORK_KEY, norm_method="pagerank", key_added=blq.FOOTPRINT_KEY,
    n_threads=threads, inplace=True))

G = sp.csr_matrix(b.obsp[blq.NETWORK_KEY])
S = np.asarray(b.obsm[blq.REDUCTION_KEY])
F = np.asarray(b.obsm[blq.FOOTPRINT_KEY])
np.save(out / "reduction.npy", S)
np.save(out / "footprint.npy", F)
sp.save_npz(out / "graph.npz", G, compressed=False)
np.save(out / "labels.npy", np.asarray(labels.codes, dtype=np.int32))
deg = np.diff(G.indptr)
info = {
    "prep_version": blq.PREP_VERSION,
    "dataset": "atlas",
    "source": blq.source_identity(cfg["path"]),
    "n_obs": n_obs, "n_vars": n_vars, "nnz": nnz,
    "label_key": label_key,
    "label_categories": [str(c) for c in labels.categories],
    "n_unlabeled": int((labels.codes < 0).sum()),
    "reduction_shape": list(S.shape),
    "footprint_shape": list(F.shape),
    "graph": {"nnz": int(G.nnz), "dtype": str(G.dtype), "index_dtype": str(G.indices.dtype),
              "degree_min": int(deg.min()), "degree_median": float(np.median(deg)),
              "degree_max": int(deg.max()), "n_isolated": int((deg == 0).sum())},
    "sha256": {
        "reduction": blq.sha256_array(S), "footprint": blq.sha256_array(F),
        "graph_indptr": blq.sha256_array(G.indptr), "graph_indices": blq.sha256_array(G.indices),
        "graph_data": blq.sha256_array(G.data),
        "labels": blq.sha256_array(np.asarray(labels.codes, dtype=np.int32)),
    },
    "recipe": {
        "normalize": "lazy transform on the backed, read-only file (create_lazy_transform defaults = normalize_anndata "
                     "defaults); not _prepare_main's in-memory normalize_anndata, which exceeded 188 GB",
        "reduce_kernel": {"n_components": blq.N_COMPONENTS, "svd_algorithm": "auto", "seed": 0,
                          "resolved": params.get("svd_algorithm_name"), "lazy_transform": True},
        "run_action": "run_actionet step 1 arguments (k_min=2, k_max=30, return_c_matrices=False)",
        "build_network": f"run_actionet step 2 defaults (k*nn, jsd, density 1) with deterministic={deterministic}; "
                         "deterministic=True inserts on one thread and had not finished after 2.8 h at 1.48M cells",
        "diffusion": "run_actionet step 4 (H_merged, pagerank)",
        "batch_correction": "none (as the harness and perf_baseline)",
        "script": str(Path(__file__).resolve()),
    },
    "threads": threads,
    "timings_s": timings,
    "created_utc": blq.utc_now(),
    "git": {"actionet-python": blq.git_info(blq.REPO_ROOT), "libactionet": blq.git_info(blq.CORE_REPO)},
}
blq.write_json(out / "prep.json", info)
print(f"[prep] atlas: done, graph nnz {G.nnz}, reduction {params.get('svd_algorithm_name')}", flush=True)

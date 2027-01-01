"""Per-step golden harness for the core-cleanup program (plans/core_cleanup, phase P0.1).

The harness runs each step of the ``run_actionet`` path (plus batch correction,
imputation and backed subsetting) on a fixed dataset, stores the outputs as
golden ``.npz`` files, and compares later runs against them so a change can be
classified mechanically as parity tier T0, T1, T2 or T3
(see ``plans/core_cleanup/README.md``).

Main entry points:

- :class:`Runner` computes steps with cached prerequisite states. With
  ``feed=<golden dataset dir>`` each step's inputs are rebuilt from the
  upstream goldens, so a step is compared on exactly the inputs it saw at
  capture time, independent of upstream platform differences.
- :func:`capture` / :func:`save_step` / :func:`load_step` write and read goldens.
- :func:`compare` and :func:`classify` implement the tier rules.
- :func:`assert_dirs_equal` checks two golden directories for bitwise equality.
- :func:`resolve_expectation` picks the expected tiers for a test run (exact
  environment match -> T0, otherwise the per-step ``portable`` policy).

See ``tests/core_cleanup/README.md`` for the full description.
"""

from __future__ import annotations

import copy
import fnmatch
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
CORE_REPO = REPO_ROOT / "src" / "libactionet"
GOLDEN_ROOT = HERE / "goldens"
LOCAL_GOLDEN_ROOT = HERE / "goldens_local"
TOLERANCES_FILE = "tolerances.yaml"
MANIFEST_FILE = "manifest.json"
FORMAT_VERSION = 1

TIERS = ("T0", "T1", "T2", "T3")
TIER_RANK = {t: i for i, t in enumerate(TIERS)}

STEPS = (
    "reduce_kernel",
    "reduce_kernel_backed",
    "run_action",
    "build_network",
    "centrality",
    "diffusion",
    "layout",
    "colors",
    "layout_actionet",
    "colors_actionet",
    "batch_correction",
    "imputation",
    "subset_backed",
    "run_actionet",
    "run_actionet_backed",
)
PERF_ONLY_STEPS = ("run_actionet", "run_actionet_backed")
IN_MEMORY_STEPS = (
    "reduce_kernel",
    "run_action",
    "build_network",
    "centrality",
    "diffusion",
    "layout",
    "colors",
    "layout_actionet",
    "colors_actionet",
    "batch_correction",
    "imputation",
)
BACKED_STEPS = ("reduce_kernel_backed", "subset_backed")

N_COMPONENTS = 30
K_MIN, K_MAX = 2, 30
KNN_K = 30
N_IMPUTE_GENES = 20
REDUCTION_KEY = "action"
NETWORK_KEY = "actionet"
LAYOUT_EPOCHS = 100  # run_actionet's default with uwot; the 3D pass uses half
LAYOUT_EPOCHS_ACTIONET = 200  # run_actionet's default with the new engine (pipeline._DEFAULT_LAYOUT_EPOCHS)
SUPPORT_THRESHOLD = 1e-6  # DECISIONS "ACTION numerical decision stability"

# Synthetic dataset. Sized so that the committed goldens stay within a few MB
# and ``pytest tests/core_cleanup`` stays well under two minutes at one thread.
SYNTHETIC_PARAMS: Dict[str, Any] = {
    "n_cells": 1200,
    "n_genes": 1000,
    "n_types": 8,
    "n_batches": 3,
    "n_regions": 2,
    "markers_per_type": 25,
    "n_programs": 28,
    "program_genes": 40,
    "program_strength": 1.2,
    "program_decay": 0.94,
    "log_base_mean": -2.4,
    "batch_gene_frac": 0.25,
    "batch_lfc_sd": 0.5,
    "region_genes": 20,
    "seed": 0,
}


def log(msg: str) -> None:
    if os.environ.get("ACTIONET_HARNESS_QUIET", "") not in ("1", "true", "yes"):
        print(f"[harness] {msg}", file=sys.stderr, flush=True)


def scratch_dir() -> Path:
    """Scratch directory for large temporary files (gitignored ``data/``)."""
    env = os.environ.get("ACTIONET_HARNESS_SCRATCH", "").strip()
    path = Path(env) if env else REPO_ROOT / "data" / "_p0_scratch"
    path.mkdir(parents=True, exist_ok=True)
    return path


def benchmark_data_dir() -> Path:
    env = os.environ.get("ACTIONET_BENCHMARK_DATA_DIR", "").strip()
    if env:
        return Path(env)
    shared = Path("/data/actionet_benchmark")
    return shared if shared.is_dir() else REPO_ROOT / "data" / "actionet_benchmark"


def harness_threads(default: Optional[int] = None) -> int:
    """Thread count from ``ACTIONET_HARNESS_THREADS`` (``0``/``all`` = library auto)."""
    env = os.environ.get("ACTIONET_HARNESS_THREADS", "").strip().lower()
    if env:
        return 0 if env == "all" else int(env)
    return 4 if default is None else int(default)


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    source: str  # "synthetic" or "file"
    golden_steps: Tuple[str, ...]
    batch_key: str
    group_key: str
    strata_key: Union[str, Tuple[str, ...]]
    max_batch_frac: Optional[float]
    backed_formats: Tuple[str, ...]
    file_name: Optional[str] = None
    committed: bool = False

    @property
    def path(self) -> Optional[Path]:
        return benchmark_data_dir() / self.file_name if self.file_name else None

    @property
    def strata(self):
        return list(self.strata_key) if isinstance(self.strata_key, tuple) else self.strata_key


def _scale_spec(label: str) -> DatasetSpec:
    return DatasetSpec(
        name=f"scale_{label}",
        source="file",
        golden_steps=IN_MEMORY_STEPS + BACKED_STEPS,
        batch_key="UID",
        group_key="CellClass",
        strata_key=("Genotype", "Condition"),
        max_batch_frac=0.3,
        backed_formats=("csr",),
        file_name=f"scale_subset_{label}.h5ad",
    )


DATASETS: Dict[str, DatasetSpec] = {
    "synthetic_small": DatasetSpec(
        name="synthetic_small",
        source="synthetic",
        golden_steps=IN_MEMORY_STEPS,
        batch_key="batch",
        group_key="cell_type",
        strata_key="region",
        # No group is dominated at this value or at the default, so both give the same
        # correction; the grouped_default variant checks that.
        max_batch_frac=0.5,
        backed_formats=("csr", "csc"),
        committed=True,
    ),
    "synthetic_backed": DatasetSpec(
        name="synthetic_backed",
        source="synthetic",
        golden_steps=BACKED_STEPS,
        batch_key="batch",
        group_key="cell_type",
        strata_key="region",
        max_batch_frac=0.5,
        backed_formats=("csr", "csc"),
        committed=True,
    ),
}
for _label in ("25k", "50k", "100k", "150k", "200k"):
    DATASETS[f"scale_{_label}"] = _scale_spec(_label)

SYNTHETIC_DATASETS = ("synthetic_small", "synthetic_backed")
LOCAL_DATASETS = tuple(k for k in DATASETS if k.startswith("scale_"))


def get_dataset(name: str) -> DatasetSpec:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; expected one of {sorted(DATASETS)}")
    return DATASETS[name]


def dataset_available(name: str) -> Tuple[bool, str]:
    spec = get_dataset(name)
    if spec.source == "synthetic":
        return True, ""
    path = spec.path
    if path is None or not path.exists():
        return False, (
            f"{name}: {path} not found (set ACTIONET_BENCHMARK_DATA_DIR or place the file under "
            f"data/actionet_benchmark/)"
        )
    return True, ""


def make_synthetic_adata(sparse_fmt: str = "csr", **overrides):
    """Seeded synthetic counts with cell types, batches, regions and graded programs.

    - ``n_types`` cell types with ``markers_per_type`` marker genes each (log fold 1-2).
    - ``n_programs`` continuous gene programs with geometrically decaying strengths,
      so the top ``N_COMPONENTS`` singular values are signal with distinct gaps.
    - ``n_batches`` batches, each shifting a random 25% of genes (log fold sd 0.5)
      and the mean sequencing depth: a real batch effect for the correction step.
    - ``n_regions`` regions (strata for grouped correction) with ``region_genes``
      region-specific genes. Batches cut across regions and cell types.

    ``obs`` has categorical ``batch``, ``cell_type``, ``region``; ``var`` has
    ``marker_of`` (cell type or ``""``) and ``region_gene``.
    """
    import anndata as ad

    p = {**SYNTHETIC_PARAMS, **overrides}
    rng = np.random.default_rng(int(p["seed"]))
    n, g = int(p["n_cells"]), int(p["n_genes"])
    n_types, n_batches, n_regions = int(p["n_types"]), int(p["n_batches"]), int(p["n_regions"])
    n_markers, n_programs = int(p["markers_per_type"]), int(p["n_programs"])

    type_p = rng.dirichlet(np.full(n_types, 4.0))
    cell_type = rng.choice(n_types, n, p=type_p)
    batch_p = rng.dirichlet(np.full(n_batches, 8.0))
    batch = rng.choice(n_batches, n, p=batch_p)
    region = rng.integers(0, n_regions, n)

    log_base = rng.normal(float(p["log_base_mean"]), 1.0, g)
    L = np.zeros((n, g))
    markers = rng.permutation(g)[: n_types * n_markers].reshape(n_types, n_markers)
    for t in range(n_types):
        L[np.ix_(cell_type == t, markers[t])] += rng.uniform(1.0, 2.0, n_markers)

    strengths = float(p["program_strength"]) * float(p["program_decay"]) ** np.arange(n_programs)
    W = np.zeros((n_programs, g))
    for q in range(n_programs):
        genes = rng.choice(g, int(p["program_genes"]), replace=False)
        W[q, genes] = rng.normal(0.0, 1.0, genes.size)
    L += (rng.normal(0.0, 1.0, (n, n_programs)) * strengths) @ W

    for b in range(n_batches):
        mask = rng.random(g) < float(p["batch_gene_frac"])
        L[np.ix_(batch == b, mask)] += rng.normal(0.0, float(p["batch_lfc_sd"]), int(mask.sum()))
    region_genes = np.sort(rng.choice(g, int(p["region_genes"]), replace=False))
    for r in range(1, n_regions):
        L[np.ix_(region == r, region_genes)] += 1.0 * r

    log_depth = rng.normal(0.0, 0.35, n) + np.linspace(-0.3, 0.4, n_batches)[batch]
    mu = np.exp(log_base[None, :] + L + log_depth[:, None])
    counts = rng.poisson(mu).astype(np.float64)
    del L, mu

    X = sp.csr_matrix(counts)
    if sparse_fmt == "csc":
        X = X.tocsc()
    elif sparse_fmt == "dense":
        X = counts
    elif sparse_fmt != "csr":
        raise ValueError(f"unknown sparse_fmt {sparse_fmt!r}")

    obs = pd.DataFrame(
        {
            "batch": pd.Categorical([f"B{i}" for i in batch], categories=[f"B{i}" for i in range(n_batches)]),
            "cell_type": pd.Categorical(
                [f"CT{i}" for i in cell_type], categories=[f"CT{i}" for i in range(n_types)]
            ),
            "region": pd.Categorical([f"R{i}" for i in region], categories=[f"R{i}" for i in range(n_regions)]),
        },
        index=pd.Index([f"cell{i:05d}" for i in range(n)]),
    )
    marker_of = np.full(g, "", dtype=object)
    for t in range(n_types):
        marker_of[markers[t]] = f"CT{t}"
    region_flag = np.zeros(g, dtype=bool)
    region_flag[region_genes] = True
    var = pd.DataFrame(
        {"marker_of": marker_of.astype(str), "region_gene": region_flag},
        index=pd.Index([f"G{i:04d}" for i in range(g)]),
    )
    return ad.AnnData(X=X, obs=obs, var=var)


def impute_gene_list(counts) -> List[str]:
    """Deterministic 20-gene list for ``imputation``.

    Synthetic data: the two lowest-index markers of each cell type plus the
    lowest-index region genes. Other data: the ``N_IMPUTE_GENES`` genes detected
    in the most cells (ties broken by position).
    """
    names = np.asarray(counts.var_names, dtype=str)
    if "marker_of" in counts.var and "region_gene" in counts.var:
        marker_of = counts.var["marker_of"].to_numpy(dtype=str)
        chosen: List[int] = []
        for t in sorted({m for m in marker_of if m}, key=lambda s: int(s[2:])):
            chosen.extend(np.flatnonzero(marker_of == t)[:2].tolist())
        region = np.flatnonzero(counts.var["region_gene"].to_numpy(dtype=bool))
        chosen.extend([i for i in region if i not in chosen][: N_IMPUTE_GENES - len(chosen)])
        return [str(names[i]) for i in chosen[:N_IMPUTE_GENES]]
    X = counts.X
    if sp.issparse(X):
        X = X.tocsr()
        detected = np.bincount(X.indices[X.data != 0], minlength=X.shape[1])
    else:
        detected = np.count_nonzero(np.asarray(X), axis=0)
    order = np.lexsort((np.arange(detected.size), -detected))
    return [str(names[i]) for i in order[:N_IMPUTE_GENES]]


def subset_selections(n_obs: int, n_vars: int, seed: int = 0) -> Dict[str, Tuple[Optional[np.ndarray], Optional[np.ndarray]]]:
    """Seeded, sorted selections for ``subset_backed``: 5% / 50% of obs, 50% of var."""
    rng = np.random.default_rng(seed)

    def pick(total: int, frac: float) -> np.ndarray:
        return np.sort(rng.choice(total, max(1, int(round(frac * total))), replace=False)).astype(np.int64)

    obs5 = pick(n_obs, 0.05)
    obs50 = pick(n_obs, 0.50)
    var50 = pick(n_vars, 0.50)
    return {"obs5": (obs5, None), "obs50": (obs50, None), "var50": (None, var50)}


def fixed_color_input(n_obs: int) -> np.ndarray:
    """Platform-independent 3D input for the ``colors_fixed`` check."""
    return np.random.default_rng(7).standard_normal((n_obs, 3))


# ---------------------------------------------------------------------------
# Hashing and file helpers
# ---------------------------------------------------------------------------


def sha256_matrix(M) -> str:
    """sha256 over a canonical representation of a dense or sparse matrix.

    Sparse matrices are hashed as CSR (converted from CSC/COO if needed, stored
    order otherwise): shape, dtype, indptr/indices as int64, data bytes.
    """
    h = hashlib.sha256()
    if sp.issparse(M):
        C = M if M.format == "csr" else M.tocsr()
        h.update(f"csr|{C.shape[0]}x{C.shape[1]}|{np.dtype(C.dtype).str}".encode())
        h.update(np.ascontiguousarray(C.indptr, dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(C.indices, dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(C.data).tobytes())
    else:
        A = np.ascontiguousarray(np.asarray(M))
        h.update(f"dense|{'x'.join(map(str, A.shape))}|{A.dtype.str}".encode())
        h.update(A.tobytes())
    return h.hexdigest()


def sha256_h5_matrix(node, chunk: int = 1 << 24) -> str:
    """Streaming :func:`sha256_matrix` for an h5ad matrix element (h5py group/dataset).

    CSR groups are streamed; CSC groups and dense datasets are loaded.
    """
    import h5py
    from anndata.io import read_elem

    if isinstance(node, h5py.Group) and node.attrs.get("encoding-type", "") == "csr_matrix":
        shape = tuple(int(s) for s in node.attrs["shape"])
        data = node["data"]
        h = hashlib.sha256()
        h.update(f"csr|{shape[0]}x{shape[1]}|{np.dtype(data.dtype).str}".encode())
        for name, cast in (("indptr", np.int64), ("indices", np.int64), ("data", None)):
            ds = node[name]
            for start in range(0, ds.shape[0], chunk):
                block = ds[start : start + chunk]
                h.update(np.ascontiguousarray(block, dtype=cast).tobytes())
        return h.hexdigest()
    return sha256_matrix(read_elem(node))


def _hash_strings(h, values) -> None:
    for v in values:
        b = b"\x00<NA>" if v is None or (np.ndim(v) == 0 and pd.isna(v)) else str(v).encode()
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)


def _hash_values(h, values) -> None:
    """Hash a pandas Index/Series by value; string-like dtypes (object, str,
    string) hash identically so pandas' default string dtype does not matter."""
    dtype = values.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        h.update(f"cat|{bool(dtype.ordered)}".encode())
        _hash_strings(h, dtype.categories)
        h.update(np.asarray(values.codes if isinstance(values, pd.Index) else values.cat.codes, dtype=np.int64).tobytes())
    elif pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_numeric_dtype(dtype):
        arr = np.asarray(values)
        if arr.dtype == object:
            h.update(b"obj")
            _hash_strings(h, arr)
        else:
            arr = np.ascontiguousarray(arr.astype(arr.dtype.newbyteorder("<"), copy=False))
            h.update(f"num|{arr.dtype.str}".encode())
            h.update(arr.tobytes())
    else:
        h.update(b"str")
        _hash_strings(h, values)


def sha256_frame(df: pd.DataFrame) -> str:
    """sha256 over the index, column names and column values of a DataFrame."""
    h = hashlib.sha256()
    h.update(f"frame|{df.shape[0]}x{df.shape[1]}".encode())
    _hash_values(h, df.index)
    for col in df.columns:
        h.update(f"|col|{col}|".encode())
        _hash_values(h, df[col])
    return h.hexdigest()


def clone_file(src: Path, dst: Path) -> None:
    """Copy ``src`` to ``dst``, using an APFS clone / reflink when available."""
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    cmd = None
    if sys.platform == "darwin":
        cmd = ["cp", "-c", str(src), str(dst)]
    elif sys.platform.startswith("linux"):
        cmd = ["cp", "--reflink=auto", str(src), str(dst)]
    if cmd is not None:
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode == 0:
            os.chmod(dst, 0o644)
            return
    shutil.copyfile(src, dst)
    os.chmod(dst, 0o644)


def close_backed(adata) -> None:
    f = getattr(adata, "file", None)
    try:
        if f is not None and getattr(f, "is_open", False):
            f.close()
    except Exception:
        pass


def read_backed_matrix(X):
    if hasattr(X, "to_memory"):
        return X.to_memory()
    return np.asarray(X[...])


# ---------------------------------------------------------------------------
# Items, step results, golden storage
# ---------------------------------------------------------------------------

EXACT_KINDS = frozenset({"labels", "index", "checksum", "flag"})
FLOAT_KINDS = frozenset({"float", "diffusion", "colors", "embedding", "subspace", "svd_sigma", "layout"})
ALL_KINDS = EXACT_KINDS | FLOAT_KINDS | {"graph_csr", "digest"}


@dataclass
class Item:
    """One golden array. ``value`` is an ndarray, or a CSR matrix for ``graph_csr``."""

    kind: str
    value: Any

    def __post_init__(self) -> None:
        if self.kind not in ALL_KINDS:
            raise ValueError(f"unknown item kind {self.kind!r}")
        if self.kind == "graph_csr":
            if not sp.issparse(self.value):
                raise TypeError("graph_csr items must be scipy sparse matrices")
        elif self.kind in ("checksum", "digest"):
            self.value = np.asarray(str(self.value) if not isinstance(self.value, np.ndarray) else self.value)
        else:
            v = self.value
            if sp.issparse(v):
                v = v.toarray()
            v = np.asarray(v)
            if v.dtype == object:
                v = v.astype(str)
            self.value = v


@dataclass
class StepResult:
    step: str
    items: Dict[str, Item]
    params: Dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0
    warnings: List[str] = field(default_factory=list)


@dataclass
class GoldenStep:
    step: str
    items: Dict[str, Item]
    meta: Dict[str, Any]


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _float_bits_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


def _sparse_equal_exact(a, b) -> bool:
    if a.shape != b.shape or a.format != b.format:
        return False
    return (
        a.indptr.dtype == b.indptr.dtype
        and a.indices.dtype == b.indices.dtype
        and np.array_equal(a.indptr, b.indptr)
        and np.array_equal(a.indices, b.indices)
        and _float_bits_equal(a.data, b.data)
    )


def _encode_item(name: str, item: Item) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Return (npz arrays, meta) for one item, using lossless compact encodings."""
    v = item.value
    if item.kind == "graph_csr":
        G = v.tocsr() if v.format != "csr" else v
        meta = {"kind": item.kind, "encoding": "csr", "shape": list(G.shape), "class": type(v).__name__,
                "format": v.format}
        if G.shape[0] == G.shape[1] and G.nnz > 0:
            U = sp.triu(G, format="csr")
            U.indptr = U.indptr.astype(G.indptr.dtype, copy=False)
            U.indices = U.indices.astype(G.indices.dtype, copy=False)
            rebuilt = _decode_sym_triu(U.indptr, U.indices, U.data, G.shape, G.indptr.dtype, G.indices.dtype)
            if _sparse_equal_exact(rebuilt, G):
                meta["encoding"] = "csr_sym_triu"
                return ({f"{name}::indptr": U.indptr, f"{name}::indices": U.indices, f"{name}::data": U.data}, meta)
        return ({f"{name}::indptr": G.indptr, f"{name}::indices": G.indices, f"{name}::data": G.data}, meta)

    meta = {"kind": item.kind, "encoding": "raw", "dtype": v.dtype.str, "shape": list(v.shape)}
    if v.dtype.kind == "f" and v.ndim == 2 and v.size >= 4096:
        nz = np.count_nonzero(v)
        if nz <= 0.4 * v.size:
            S = sp.csr_matrix(v)
            dense = S.toarray()
            if v.flags.f_contiguous and not v.flags.c_contiguous:
                dense = np.asfortranarray(dense)
            if _float_bits_equal(dense.astype(v.dtype, copy=False), v):
                meta["encoding"] = "dense_as_csr"
                meta["order"] = "F" if (v.flags.f_contiguous and not v.flags.c_contiguous) else "C"
                return (
                    {
                        f"{name}::indptr": S.indptr.astype(np.int32),
                        f"{name}::indices": S.indices.astype(np.int32),
                        f"{name}::data": S.data.astype(v.dtype, copy=False),
                    },
                    meta,
                )
    return {name: v}, meta


def _decode_sym_triu(indptr, indices, data, shape, indptr_dtype, indices_dtype):
    U = sp.csr_matrix((data, indices, indptr), shape=tuple(shape))
    diag = U.diagonal()
    G = (U + U.T - sp.diags(diag, format="csr")).tocsr()
    G.sort_indices()
    G.indptr = G.indptr.astype(indptr_dtype, copy=False)
    G.indices = G.indices.astype(indices_dtype, copy=False)
    return G


def _decode_item(name: str, meta: Dict[str, Any], arrays: Mapping[str, np.ndarray]) -> Item:
    enc = meta["encoding"]
    kind = meta["kind"]
    if enc == "raw":
        return Item(kind, arrays[name])
    indptr, indices, data = arrays[f"{name}::indptr"], arrays[f"{name}::indices"], arrays[f"{name}::data"]
    if enc == "csr":
        return Item(kind, sp.csr_matrix((data, indices, indptr), shape=tuple(meta["shape"])))
    if enc == "csr_sym_triu":
        return Item(kind, _decode_sym_triu(indptr, indices, data, meta["shape"], indptr.dtype, indices.dtype))
    if enc == "dense_as_csr":
        dense = sp.csr_matrix((data, indices, indptr), shape=tuple(meta["shape"])).toarray()
        dense = dense.astype(np.dtype(meta["dtype"]), copy=False)
        if meta.get("order") == "F":
            dense = np.asfortranarray(dense)
        return Item(kind, dense)
    raise ValueError(f"unknown encoding {enc!r} for {name}")


def _write_npz_deterministic(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """``np.load``-readable npz with fixed zip timestamps, member order and LZMA members.

    LZMA (supported by ``zipfile``, hence by ``np.load``) is ~10% smaller than
    deflate on these float arrays; output is byte-identical for identical input.
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_LZMA) as zf:
        for key in sorted(arrays):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asanyarray(arrays[key]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{key}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_LZMA
            info.external_attr = 0o644 << 16
            zf.writestr(info, buf.getvalue(), compress_type=zipfile.ZIP_LZMA)
    os.replace(tmp, path)


def save_step(out_dir: Path, dataset: str, result: StepResult) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {}
    items_meta: Dict[str, Any] = {}
    for name in sorted(result.items):
        if "::" in name or name == "__meta__":
            raise ValueError(f"invalid item name {name!r}")
        enc_arrays, meta = _encode_item(name, result.items[name])
        arrays.update(enc_arrays)
        items_meta[name] = meta
    meta = {
        "format_version": FORMAT_VERSION,
        "dataset": dataset,
        "step": result.step,
        "params": result.params,
        "items": items_meta,
    }
    arrays["__meta__"] = np.asarray(json.dumps(meta, sort_keys=True, default=_json_default))
    path = out_dir / f"{result.step}.npz"
    _write_npz_deterministic(path, arrays)
    return path


def load_step(golden_dir: Path, step: str) -> GoldenStep:
    path = Path(golden_dir) / f"{step}.npz"
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays.pop("__meta__")))
    items = {name: _decode_item(name, m, arrays) for name, m in meta["items"].items()}
    return GoldenStep(step=meta["step"], items=items, meta=meta)


def golden_steps_in(golden_dir: Path) -> List[str]:
    return [s for s in STEPS if (Path(golden_dir) / f"{s}.npz").exists()]


# ---------------------------------------------------------------------------
# Environment, manifest, fingerprint
# ---------------------------------------------------------------------------


def _git_info(path: Path) -> Dict[str, Any]:
    def run(*args):
        try:
            proc = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, timeout=30)
            return proc.stdout.strip() if proc.returncode == 0 else None
        except Exception:
            return None

    sha = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"sha": sha, "dirty": bool(status) if status is not None else None, "branch": run("rev-parse", "--abbrev-ref", "HEAD")}


def _versions() -> Dict[str, Optional[str]]:
    from importlib.metadata import PackageNotFoundError, version

    out: Dict[str, Optional[str]] = {"python": platform.python_version()}
    for pkg in ("actionet", "numpy", "scipy", "anndata", "h5py", "pandas", "psutil", "threadpoolctl"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


_LINKED_LIBS_CACHE: Optional[List[str]] = None


def core_linked_libraries() -> List[str]:
    """Shared libraries linked by ``actionet._core`` (``otool -L`` / ``ldd``), best effort."""
    global _LINKED_LIBS_CACHE
    if _LINKED_LIBS_CACHE is not None:
        return _LINKED_LIBS_CACHE
    libs: List[str] = []
    try:
        from actionet import _core

        so = _core.__file__
        if sys.platform == "darwin":
            out = subprocess.run(["otool", "-L", so], capture_output=True, text=True, timeout=30).stdout
            for line in out.splitlines()[1:]:
                line = line.strip()
                if line:
                    libs.append(line.split(" (")[0])
        elif sys.platform.startswith("linux"):
            out = subprocess.run(["ldd", so], capture_output=True, text=True, timeout=30).stdout
            for line in out.splitlines():
                line = line.strip()
                if "=>" in line:
                    name, rest = line.split("=>", 1)
                    target = rest.strip().split(" (")[0].strip()
                    libs.append(target or name.strip())
                elif line:
                    libs.append(line.split(" (")[0])
    except Exception as exc:  # pragma: no cover - best effort
        libs = [f"<unavailable: {exc}>"]
    _LINKED_LIBS_CACHE = libs
    return libs


_RUNTIME_PATTERNS = ("blas", "lapack", "accelerate", "mkl", "openblas", "omp", "gomp", "iomp", "flexiblas", "veclib")


def _runtime_libs() -> List[str]:
    return sorted({os.path.basename(p) for p in core_linked_libraries() if any(k in p.lower() for k in _RUNTIME_PATTERNS)})


def _numpy_blas() -> Dict[str, Any]:
    try:
        cfg = np.show_config(mode="dicts")
        deps = cfg.get("Build Dependencies", {})
        return {"blas": deps.get("blas"), "lapack": deps.get("lapack")}
    except Exception as exc:  # pragma: no cover
        return {"error": str(exc)}


def _core_build_info() -> Optional[Any]:
    try:
        from actionet import _core

        if hasattr(_core, "build_info"):
            info = _core.build_info()
            return json.loads(json.dumps(info, default=_json_default))
    except Exception as exc:  # pragma: no cover
        return {"error": str(exc)}
    return None


def environment_fingerprint(threads: int) -> Dict[str, Any]:
    """Fields that must all match a manifest for the exact (T0) comparison mode."""
    blas = _numpy_blas().get("blas") or {}
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": __import__("scipy").__version__,
        "numpy_blas": f"{blas.get('name')} {blas.get('version')}" if isinstance(blas, dict) else str(blas),
        "core_runtime_libs": _runtime_libs(),
        "core_build_info": _core_build_info(),
        "backed_io_engine": os.environ.get("ACTIONET_BACKED_IO_ENGINE", "auto").strip().lower() or "auto",
        "layout_engine": os.environ.get("ACTIONET_LAYOUT_ENGINE", "default").strip().lower() or "default",
        "threads": int(threads),
    }


def fingerprint_id(fp: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(fp, sort_keys=True, default=_json_default).encode()).hexdigest()[:16]


def environment_info(threads: int) -> Dict[str, Any]:
    fp = environment_fingerprint(threads)
    try:
        cfg = np.show_config(mode="dicts")
    except Exception as exc:  # pragma: no cover
        cfg = {"error": str(exc)}
    threadpool = None
    try:
        import threadpoolctl  # type: ignore

        threadpool = threadpoolctl.threadpool_info()
    except Exception:
        threadpool = None
    libs = core_linked_libraries()
    return {
        "git": {"actionet-python": _git_info(REPO_ROOT), "libactionet": _git_info(CORE_REPO)},
        "versions": _versions(),
        "numpy_config": cfg,
        "threadpoolctl": threadpool,
        "core_linked_libraries": libs,
        "openmp_runtime": [p for p in libs if any(k in p.lower() for k in ("omp", "gomp", "iomp"))],
        "core_build_info": fp["core_build_info"],
        "threads": int(threads),
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "system": platform.system(),
        "env": {
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "ACTIONET_BACKED_IO_ENGINE",
                "ACTIONET_LAYOUT_ENGINE",
                "ACTIONET_HARNESS_THREADS",
            )
        },
        "fingerprint": fp,
        "fingerprint_id": fingerprint_id(fp),
    }


def write_manifest(out_dir: Path, dataset: str, threads: int, step_info: Mapping[str, Any],
                   dataset_info: Mapping[str, Any], feed_from: Optional[Path] = None) -> Path:
    out_dir = Path(out_dir)
    path = out_dir / MANIFEST_FILE
    env = environment_info(threads)
    steps: Dict[str, Any] = {}
    if path.exists():
        try:
            old = json.loads(path.read_text())
            steps.update(old.get("steps", {}))
            if old.get("fingerprint_id") != env["fingerprint_id"]:
                log(f"manifest {path}: environment fingerprint changed; per-step fingerprint_id records provenance")
        except Exception:
            pass
    sha = (env["git"]["actionet-python"] or {}).get("sha")
    core_sha = (env["git"]["libactionet"] or {}).get("sha")
    for step, info in step_info.items():
        steps[step] = {
            **info,
            "fingerprint_id": env["fingerprint_id"],
            "actionet_python_sha": sha,
            "libactionet_sha": core_sha,
            "threads": int(threads),
        }
    manifest = {
        "format_version": FORMAT_VERSION,
        "dataset": dataset,
        "dataset_info": dict(dataset_info),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "feed_from": str(feed_from) if feed_from else None,
        **env,
        "steps": {k: steps[k] for k in sorted(steps, key=lambda s: STEPS.index(s) if s in STEPS else 99)},
    }
    path.write_text(json.dumps(manifest, indent=2, sort_keys=False, default=_json_default) + "\n")
    return path


def load_manifest(golden_dir: Path) -> Dict[str, Any]:
    return json.loads((Path(golden_dir) / MANIFEST_FILE).read_text())


# ---------------------------------------------------------------------------
# Tolerances and expectations
# ---------------------------------------------------------------------------

DEFAULT_TOLERANCES: Dict[str, Any] = {
    "T1": {"rtol": 1e-8, "atol": 1e-10},
    "T2": {
        "float": {"rtol": 1e-6},
        "diffusion": {"rtol": 1e-6},
        "colors": {"atol": 1e-6},
        "svd_sigma": {"rtol": 1e-6},
        "subspace": {"max_sin": 1e-6},
        "embedding": {"rtol": 1e-6, "max_outlier_frac": 0.0},
        "graph_csr": {"min_jaccard": 0.999, "min_weight_corr": 0.99999},
        "layout": {"max_procrustes": 1e-6},
    },
    # ``portable`` = expectations when the environment fingerprint differs from the
    # golden manifest (other platform/BLAS/thread count). Values: T0|T1|T2|T3 (hard),
    # soft:T0|soft:T1|soft:T2 (xfail instead of fail), report (= soft:T2). Most specific
    # matching glob wins.
    "steps": {
        "reduce_kernel": {"portable": {"*": "soft:T2", "input/counts_sha256": "T0", "input/normalized_digest": "T3"}},
        "reduce_kernel_backed": {"portable": {"*": "report", "input/counts_sha256": "T0", "*/normalized_digest": "T3"}},
        "run_action": {"portable": {"*": "T1", "input/counts_sha256": "T0"}},
        "build_network": {"portable": {"*": "report", "input/counts_sha256": "T0"}},
        "centrality": {"portable": {"*": "T2"}},
        "diffusion": {"portable": {"*": "T2"}},
        # layout items gate on shape + finiteness only (Procrustes reported) unless T3
        "layout": {"portable": {"*": "T2"}},
        # compute_node_colors orients its SVD (D17), so its signs no longer depend on LAPACK
        "colors": {"portable": {"*": "T2"}},
        # The new engine's batch layout is exact on the golden's machine for every thread count,
        # so its values are gated there; across platforms they are not portable (reported; shape and
        # finiteness fail). Colors fed from the golden layout are T2.
        "layout_actionet": {"gate_layout_values": True, "portable": {"*": "report"}},
        "colors_actionet": {"portable": {"*": "T2"}},
        "batch_correction": {
            "portable": {"*": "soft:T2", "input/counts_sha256": "T0", "*/correction_rank": "T0", "grouped/groups": "T0"}
        },
        "imputation": {
            "portable": {"*": "soft:T2", "input/counts_sha256": "T0", "genes": "T0", "diffusion/*": "T2"}
        },
        # The python backed engine writes CSC input back as CSR (same content).
        "subset_backed": {"portable": {"*": "T0", "csc/*/X_layout": "soft:T0"}},
    },
}


def _deep_merge(base: Dict[str, Any], extra: Mapping[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_tolerances(golden_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Defaults, merged with ``tolerances.yaml`` from this directory, the golden root
    and the dataset golden directory (later files win)."""
    tol = copy.deepcopy(DEFAULT_TOLERANCES)
    candidates = [HERE / TOLERANCES_FILE]
    if golden_dir is not None:
        gd = Path(golden_dir)
        candidates += [gd.parent / TOLERANCES_FILE, gd / TOLERANCES_FILE]
    seen = set()
    for path in candidates:
        rp = path.resolve()
        if rp in seen or not path.exists():
            continue
        seen.add(rp)
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover
            raise ImportError(f"PyYAML is required to read {path} (pip install pyyaml)") from exc

        data = yaml.safe_load(path.read_text()) or {}
        tol = _deep_merge(tol, data)
    return tol


@dataclass(frozen=True)
class Expectation:
    tier: str
    soft: bool = False

    def __str__(self) -> str:
        return f"soft:{self.tier}" if self.soft else self.tier


def parse_expectation(value: Union[str, Expectation]) -> Expectation:
    if isinstance(value, Expectation):
        return value
    s = str(value).strip()
    if s == "report":
        return Expectation("T2", soft=True)
    soft = s.startswith("soft:")
    if soft:
        s = s[len("soft:"):]
    if s not in TIERS:
        raise ValueError(f"invalid expectation {value!r}")
    return Expectation(s, soft and s != "T3")


def _match_pattern(name: str, patterns: Iterable[str]) -> Optional[str]:
    patterns = list(patterns)
    if name in patterns:
        return name
    matches = [p for p in patterns if fnmatch.fnmatchcase(name, p)]
    if not matches:
        return None
    return max(matches, key=lambda p: (len(p.replace("*", "").replace("?", "")), len(p)))


def expectation_for(name: str, policy: Union[str, Expectation, Mapping[str, str]]) -> Expectation:
    if isinstance(policy, (str, Expectation)):
        return parse_expectation(policy)
    pat = _match_pattern(name, policy.keys())
    if pat is None:
        return Expectation("T0")
    return parse_expectation(policy[pat])


@dataclass
class ExpectationPlan:
    mode: str  # exact | portable | forced:<tier>
    policy: Union[str, Mapping[str, str]]
    reason: str


def resolve_expectation(step: str, manifest: Mapping[str, Any], threads: int,
                        tolerances: Optional[Mapping[str, Any]] = None,
                        env: Optional[Mapping[str, str]] = None) -> ExpectationPlan:
    """Expected tiers for comparing a fresh run of ``step`` against a golden.

    ``ACTIONET_GOLDEN_TIER=T0|T1|T2|T3`` forces one tier for every item. Otherwise
    the mode is ``exact`` (everything T0) when the current environment fingerprint
    equals the one recorded for the step, else ``portable`` (per-step policy).
    """
    env = os.environ if env is None else env
    tol = tolerances or DEFAULT_TOLERANCES
    forced = env.get("ACTIONET_GOLDEN_TIER", "").strip().upper()
    if forced:
        if forced not in TIERS:
            raise ValueError(f"ACTIONET_GOLDEN_TIER must be one of {TIERS}, got {forced!r}")
        return ExpectationPlan(f"forced:{forced}", forced, "ACTIONET_GOLDEN_TIER")
    current = environment_fingerprint(threads)
    recorded_id = (manifest.get("steps", {}).get(step, {}) or {}).get("fingerprint_id") or manifest.get("fingerprint_id")
    if recorded_id == fingerprint_id(current):
        return ExpectationPlan("exact", "T0", "environment fingerprint matches the golden manifest")
    recorded = manifest.get("fingerprint", {})
    diffs = sorted(k for k in set(recorded) | set(current) if recorded.get(k) != current.get(k))
    policy = (tol.get("steps", {}).get(step, {}) or {}).get("portable", {"*": "soft:T2"})
    return ExpectationPlan("portable", policy, "fingerprint differs in: " + ", ".join(diffs))


def _tolerance(tol: Mapping[str, Any], step: str, name: str, kind: str, tier: str) -> Dict[str, Any]:
    base = dict(tol["T1"]) if tier == "T1" else dict(tol["T2"].get(kind, {}))
    step_tol = tol.get("steps", {}).get(step, {}) or {}
    if tier == "T1":
        base.update(step_tol.get("T1", {}) or {})
    else:
        base.update((step_tol.get("T2", {}) or {}).get(kind, {}) or {})
    item_tol = step_tol.get("items", {}) or {}
    pat = _match_pattern(name, item_tol.keys())
    if pat is not None:
        base.update((item_tol[pat] or {}).get(tier, {}) or {})
    return base


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


@dataclass
class ItemResult:
    name: str
    kind: str
    expected: Expectation
    strict_tier: str
    ok: bool
    details: Dict[str, Any]
    structural: bool = False

    @property
    def soft(self) -> bool:
        return self.expected.soft and not self.structural


@dataclass
class CompareResult:
    step: str
    items: List[ItemResult]
    extra: List[str]
    policy: Any = None
    mode: str = ""

    @property
    def tier(self) -> str:
        if not self.items:
            return "T0"
        return TIERS[max(TIER_RANK[r.strict_tier] for r in self.items)]

    @property
    def hard_failures(self) -> List[ItemResult]:
        return [r for r in self.items if not r.ok and not r.soft]

    @property
    def soft_failures(self) -> List[ItemResult]:
        return [r for r in self.items if not r.ok and r.soft]

    @property
    def ok(self) -> bool:
        return not self.hard_failures

    def format(self, only_interesting: bool = False) -> str:
        lines = [f"step={self.step} mode={self.mode or '-'} classified={self.tier} "
                 f"hard_fail={len(self.hard_failures)} soft_fail={len(self.soft_failures)}"]
        for r in self.items:
            if only_interesting and r.ok and r.strict_tier == "T0":
                continue
            status = "ok  " if r.ok else ("XFAIL" if r.soft else "FAIL")
            det = ", ".join(f"{k}={_fmt(v)}" for k, v in r.details.items())
            lines.append(f"  {status:5s} {r.name:<34s} {r.kind:<10s} expect={str(r.expected):<8s} got={r.strict_tier}  {det}")
        if self.extra:
            lines.append(f"  extra items (not in golden): {', '.join(self.extra)}")
        return "\n".join(lines)


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        if v == 0 or (1e-3 <= abs(v) < 1e4):
            return f"{v:.4g}"
        return f"{v:.3e}"
    return str(v)


def _as_items(obj) -> Dict[str, Item]:
    if isinstance(obj, (StepResult, GoldenStep)):
        return obj.items
    return dict(obj)


def _eval_exact(new: np.ndarray, gold: np.ndarray) -> Tuple[str, Dict[str, Any]]:
    new, gold = np.asarray(new), np.asarray(gold)
    if new.shape != gold.shape:
        return "T3", {"shape_new": list(new.shape), "shape_gold": list(gold.shape)}
    if new.dtype == gold.dtype and (new.dtype.kind not in "fc" or _float_bits_equal(new, gold)) and np.array_equal(new, gold):
        return "T0", {}
    try:
        eq = new == gold
        if np.ndim(eq) == 0:
            eq = np.asarray([bool(eq)])
    except Exception:
        eq = np.zeros(1, dtype=bool)
    n_mismatch = int(np.size(eq) - np.count_nonzero(eq))
    if n_mismatch == 0:
        return "T1", {"note": f"dtype {gold.dtype} -> {new.dtype}"}
    det: Dict[str, Any] = {"n_mismatch": n_mismatch, "frac_mismatch": n_mismatch / max(1, np.size(eq))}
    if new.ndim == 0:
        det["new"] = str(new)[:24]
        det["gold"] = str(gold)[:24]
    return "T3", det


def _scale_per_column(g: np.ndarray) -> np.ndarray:
    if g.ndim >= 2:
        s = np.max(np.abs(g), axis=0, keepdims=True) if g.shape[0] else np.ones((1,) + g.shape[1:])
    else:
        s = np.asarray(np.max(np.abs(g)) if g.size else 1.0)
    return np.where(s > 0, s, 1.0)


def _t2_scaled(n: np.ndarray, g: np.ndarray, rtol: float) -> Tuple[bool, Dict[str, Any]]:
    scale = _scale_per_column(g)
    d = np.abs(n - g)
    ok = bool(np.all(d <= rtol * (np.abs(g) + scale)))
    return ok, {"max_scaled_diff": float(np.max(d / scale)) if d.size else 0.0}


def _max_sin_theta(A: np.ndarray, B: np.ndarray) -> float:
    A = np.atleast_2d(A.T).T if A.ndim == 1 else A
    B = np.atleast_2d(B.T).T if B.ndim == 1 else B
    Qa, _ = np.linalg.qr(A)
    Qb, _ = np.linalg.qr(B)
    R = Qb - Qa @ (Qa.T @ Qb)
    return float(np.linalg.norm(R, 2)) if R.size else 0.0


def _procrustes_error(n: np.ndarray, g: np.ndarray) -> float:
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


def _t2_rule(kind: str, n: np.ndarray, g: np.ndarray, tol: Mapping[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    if kind in ("float", "diffusion"):
        return _t2_scaled(n, g, float(tol.get("rtol", 1e-6)))
    if kind == "colors":
        d = float(np.max(np.abs(n - g))) if n.size else 0.0
        return d <= float(tol.get("atol", 1e-6)), {"max_abs_diff": d}
    if kind == "svd_sigma":
        denom = np.where(np.abs(g) > 0, np.abs(g), 1.0)
        rel = float(np.max(np.abs(n - g) / denom)) if n.size else 0.0
        det: Dict[str, Any] = {"max_rel_diff": rel}
        if n.size > 1 and np.std(n) > 0 and np.std(g) > 0:
            det["corr"] = float(np.corrcoef(n.ravel(), g.ravel())[0, 1])
        return rel <= float(tol.get("rtol", 1e-6)), det
    if kind == "subspace":
        s = _max_sin_theta(n, g)
        return s <= float(tol.get("max_sin", 1e-6)), {"max_sin_theta": s}
    if kind == "embedding":
        n2 = n.reshape(n.shape[0], -1)
        g2 = g.reshape(g.shape[0], -1)
        signs = np.sign(np.sum(n2 * g2, axis=0))
        signs[signs == 0] = 1.0
        na = n2 * signs
        scale = _scale_per_column(g2)
        d = np.abs(na - g2)
        excess = d > float(tol.get("rtol", 1e-6)) * (np.abs(g2) + scale)
        frac = float(np.count_nonzero(excess) / max(1, excess.size))
        det = {
            "max_scaled_diff": float(np.max(d / scale)) if d.size else 0.0,
            "sign_flips": int(np.count_nonzero(signs < 0)),
            "n_outliers": int(np.count_nonzero(excess)),
        }
        return frac <= float(tol.get("max_outlier_frac", 0.0)), det
    if kind == "layout":
        err = _procrustes_error(n.reshape(n.shape[0], -1), g.reshape(g.shape[0], -1))
        return err <= float(tol.get("max_procrustes", 1e-6)), {"procrustes_rel_err": err}
    raise ValueError(f"no T2 rule for kind {kind!r}")


def _eval_float(kind: str, new: np.ndarray, gold: np.ndarray, tol1: Mapping[str, Any],
                tol2: Mapping[str, Any]) -> Tuple[str, Dict[str, Any]]:
    new, gold = np.asarray(new), np.asarray(gold)
    if new.shape != gold.shape:
        det = {"shape_new": list(new.shape), "shape_gold": list(gold.shape)}
        if kind == "layout":
            det["finite"] = bool(np.isfinite(new).all())
        return "T3", det
    details: Dict[str, Any] = {}
    if kind == "layout":
        details["finite"] = bool(np.isfinite(new).all())
    if _float_bits_equal(new, gold):
        if kind == "layout":
            details["procrustes_rel_err"] = 0.0
        return "T0", details
    n64 = new.astype(np.float64, copy=False)
    g64 = gold.astype(np.float64, copy=False)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.abs(n64 - g64)
        finite = np.isfinite(d)
        details["max_abs_diff"] = float(np.max(d[finite])) if finite.any() else float("nan")
        nzg = (np.abs(g64) > 0) & finite
        details["max_rel_diff"] = float(np.max(d[nzg] / np.abs(g64[nzg]))) if nzg.any() else 0.0
        details["n_diff"] = int(np.count_nonzero(n64 != g64))
    if new.dtype != gold.dtype:
        details["dtype"] = f"{gold.dtype}->{new.dtype}"
    if kind == "layout":
        details["procrustes_rel_err"] = _procrustes_error(n64.reshape(n64.shape[0], -1), g64.reshape(g64.shape[0], -1))
    if np.allclose(n64, g64, rtol=float(tol1["rtol"]), atol=float(tol1["atol"]), equal_nan=True):
        return "T1", details
    if not (np.isfinite(n64) == np.isfinite(g64)).all():
        details["nonfinite_mismatch"] = True
        return "T3", details
    ok2, det2 = _t2_rule(kind, n64, g64, tol2)
    details.update(det2)
    return ("T2" if ok2 else "T3"), details


def _canonical_csr(G) -> sp.csr_matrix:
    C = sp.csr_matrix(G, copy=True)
    C.sum_duplicates()
    C.sort_indices()
    return C


def _eval_graph(new, gold, tol1: Mapping[str, Any], tol2: Mapping[str, Any]) -> Tuple[str, Dict[str, Any]]:
    if new.shape != gold.shape:
        return "T3", {"shape_new": list(new.shape), "shape_gold": list(gold.shape)}
    a = new.tocsr() if new.format != "csr" else new
    b = gold.tocsr() if gold.format != "csr" else gold
    if not np.isfinite(a.data).all():
        return "T3", {"nonfinite_mismatch": True, "nnz_new": int(a.nnz), "nnz_gold": int(b.nnz)}
    if _sparse_equal_exact(a, b):
        return "T0", {"nnz": int(b.nnz)}
    A, B = _canonical_csr(a), _canonical_csr(b)
    ncol = np.int64(A.shape[1])
    ka = np.repeat(np.arange(A.shape[0], dtype=np.int64), np.diff(A.indptr)) * ncol + A.indices.astype(np.int64)
    kb = np.repeat(np.arange(B.shape[0], dtype=np.int64), np.diff(B.indptr)) * ncol + B.indices.astype(np.int64)
    inter, ia, ib = np.intersect1d(ka, kb, assume_unique=True, return_indices=True)
    union = ka.size + kb.size - inter.size
    jacc = float(inter.size / union) if union else 1.0
    det: Dict[str, Any] = {"nnz_new": int(A.nnz), "nnz_gold": int(B.nnz), "jaccard": jacc}
    wa, wb = A.data.astype(np.float64), B.data.astype(np.float64)
    if inter.size:
        det["max_abs_w_diff_shared"] = float(np.max(np.abs(wa[ia] - wb[ib])))
    same_edges = inter.size == ka.size == kb.size
    if same_edges and np.allclose(wa, wb, rtol=float(tol1["rtol"]), atol=float(tol1["atol"])):
        return "T1", det
    # Weight correlation is taken over shared edges so that it measures weights
    # independently of the edge-set change that Jaccard already measures.
    corr = _corr(wa[ia], wb[ib])
    det["weight_corr"] = corr
    keys = np.union1d(ka, kb)
    va = np.zeros(keys.size)
    vb = np.zeros(keys.size)
    va[np.searchsorted(keys, ka)] = wa
    vb[np.searchsorted(keys, kb)] = wb
    det["weight_corr_union"] = _corr(va, vb)
    ok = jacc >= float(tol2.get("min_jaccard", 0.999)) and corr >= float(tol2.get("min_weight_corr", 0.99999))
    return ("T2" if ok else "T3"), det


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size > 1 and a.std() > 0 and b.std() > 0:
        return float(np.corrcoef(a, b)[0, 1])
    return 1.0 if np.array_equal(a, b) else 0.0


def evaluate_item(step: str, name: str, kind: str, new: Any, gold: Any,
                  tolerances: Optional[Mapping[str, Any]] = None) -> Tuple[str, Dict[str, Any]]:
    """Strictest tier at which ``new`` matches ``gold`` for one item, plus details."""
    tol = tolerances or DEFAULT_TOLERANCES
    if kind in EXACT_KINDS:
        return _eval_exact(new, gold)
    if kind == "digest":
        same = str(np.asarray(new)) == str(np.asarray(gold))
        return ("T0", {}) if same else ("T1", {"note": "digest differs; informational beyond T0"})
    if kind == "graph_csr":
        if not sp.issparse(new):
            return "T3", {"note": "new value is not sparse"}
        return _eval_graph(new, gold, _tolerance(tol, step, name, kind, "T1"), _tolerance(tol, step, name, kind, "T2"))
    if kind in FLOAT_KINDS:
        return _eval_float(kind, new, gold, _tolerance(tol, step, name, kind, "T1"), _tolerance(tol, step, name, kind, "T2"))
    raise ValueError(f"unknown kind {kind!r}")


def compare(step: str, new, golden, tier: Union[str, Expectation, Mapping[str, str]] = "T0",
            tolerances: Optional[Mapping[str, Any]] = None, mode: str = "") -> CompareResult:
    """Compare a fresh step result with its golden at ``tier``.

    ``tier`` is a tier string (``T0``..``T3``, optionally ``soft:``-prefixed) applied
    to every item, or a mapping of item-name globs to expectations (most specific
    wins). ``layout`` items only gate on shape and finiteness unless the expected
    tier is checked explicitly through :func:`classify`, or the step sets
    ``gate_layout_values`` in the tolerances. ``T3`` never fails.
    """
    new_items, gold_items = _as_items(new), _as_items(golden)
    tol = tolerances or DEFAULT_TOLERANCES
    gate_layout_values = bool((tol.get("steps", {}).get(step, {}) or {}).get("gate_layout_values", False))
    results: List[ItemResult] = []
    for name in sorted(gold_items):
        g = gold_items[name]
        exp = expectation_for(name, tier)
        if name not in new_items:
            results.append(
                ItemResult(name, g.kind, exp, "T3", exp.tier == "T3", {"missing": True}, structural=exp.tier != "T3")
            )
            continue
        n = new_items[name]
        strict, det = evaluate_item(step, name, g.kind, n.value, g.value, tol)
        if n.kind != g.kind:
            det["kind_changed"] = f"{g.kind}->{n.kind}"
        structural = (
            exp.tier != "T3"
            and (
                "kind_changed" in det
                or "shape_new" in det
                or det.get("nonfinite_mismatch", False)
                or det.get("note") == "new value is not sparse"
                or (g.kind == "graph_csr" and det.get("nnz_gold", 0) > 0 and det.get("nnz_new") == 0)
            )
        )
        if g.kind == "layout" and exp.tier != "T3" and not gate_layout_values:
            shape_ok = np.shape(n.value) == np.shape(g.value)
            ok = bool(shape_ok and np.isfinite(np.asarray(n.value, dtype=float)).all())
            structural = structural or not ok
        else:
            ok = TIER_RANK[strict] <= TIER_RANK[exp.tier] and not structural
        results.append(ItemResult(name, g.kind, exp, strict, ok, det, structural=structural))
    extra = sorted(set(new_items) - set(gold_items))
    return CompareResult(step, results, extra, policy=tier, mode=mode)


def classify(step: str, new, golden, tolerances: Optional[Mapping[str, Any]] = None) -> str:
    """Strictest tier (T0..T3) at which every item of ``new`` matches ``golden``."""
    return compare(step, new, golden, "T3", tolerances).tier


def assert_dirs_equal(a: Union[str, Path], b: Union[str, Path]) -> None:
    """Assert two golden directories (roots or dataset dirs) hold bitwise-identical data.

    Every ``.npz`` must contain the same arrays with identical dtype, shape and
    bytes. Manifests must match after dropping volatile fields (timestamps,
    timings, dirty flags, paths).
    """
    a, b = Path(a), Path(b)
    fa = sorted(p.relative_to(a).as_posix() for p in a.rglob("*") if p.is_file() and p.suffix in (".npz", ".json"))
    fb = sorted(p.relative_to(b).as_posix() for p in b.rglob("*") if p.is_file() and p.suffix in (".npz", ".json"))
    problems: List[str] = []
    if fa != fb:
        problems.append(f"file sets differ: only in A={sorted(set(fa) - set(fb))}, only in B={sorted(set(fb) - set(fa))}")
    for rel in sorted(set(fa) & set(fb)):
        pa, pb = a / rel, b / rel
        if rel.endswith(".npz"):
            with np.load(pa, allow_pickle=False) as za, np.load(pb, allow_pickle=False) as zb:
                ka, kb = sorted(za.files), sorted(zb.files)
                if ka != kb:
                    problems.append(f"{rel}: array keys differ ({sorted(set(ka) ^ set(kb))})")
                    continue
                for k in ka:
                    x, y = za[k], zb[k]
                    if x.dtype != y.dtype or x.shape != y.shape or np.ascontiguousarray(x).tobytes() != np.ascontiguousarray(y).tobytes():
                        problems.append(f"{rel}: array {k!r} differs")
        elif rel.endswith(MANIFEST_FILE):
            ma, mb = _stable_manifest(json.loads(pa.read_text())), _stable_manifest(json.loads(pb.read_text()))
            if ma != mb:
                diff_keys = sorted(k for k in set(ma) | set(mb) if ma.get(k) != mb.get(k))
                problems.append(f"{rel}: manifest differs in {diff_keys}")
    if problems:
        raise AssertionError("golden directories differ:\n  " + "\n  ".join(problems))


_VOLATILE_MANIFEST_KEYS = {"created_utc", "feed_from", "env"}
_VOLATILE_STEP_KEYS = {"seconds"}


def _stable_manifest(m: Mapping[str, Any]) -> Dict[str, Any]:
    out = {k: copy.deepcopy(v) for k, v in m.items() if k not in _VOLATILE_MANIFEST_KEYS}
    for repo in (out.get("git") or {}).values():
        if isinstance(repo, dict):
            repo.pop("dirty", None)
    for info in (out.get("steps") or {}).values():
        for k in _VOLATILE_STEP_KEYS:
            info.pop(k, None)
    return out


# ---------------------------------------------------------------------------
# Runner: step chain with cached prerequisite states
# ---------------------------------------------------------------------------

# state name -> (parent state, producing step)
STATE_CHAIN: Dict[str, Tuple[str, str]] = {
    "reduced": ("normalized", "reduce_kernel"),
    "action": ("reduced", "run_action"),
    "network": ("action", "build_network"),
    "diffused": ("network", "diffusion"),
    "layout": ("diffused", "layout"),
    "layout_actionet": ("diffused", "layout_actionet"),
}


def _light_copy(adata):
    """Copy of an in-memory AnnData without ``X``/layers (for steps that never read X)."""
    import anndata as ad

    def cp(v):
        return v.copy() if hasattr(v, "copy") else copy.deepcopy(v)

    return ad.AnnData(
        X=None,
        obs=adata.obs.copy(),
        var=adata.var.copy(),
        obsm={k: cp(v) for k, v in adata.obsm.items()},
        varm={k: cp(v) for k, v in adata.varm.items()},
        obsp={k: cp(v) for k, v in adata.obsp.items()},
        uns=copy.deepcopy(dict(adata.uns)),
    )


class Runner:
    """Computes harness steps for one dataset, caching prerequisite states.

    Parameters
    ----------
    dataset : dataset name (see :data:`DATASETS`).
    threads : thread count passed to every function with a thread parameter
        (``0`` = library auto). Defaults to ``ACTIONET_HARNESS_THREADS`` or 4.
    workdir : directory for temporary ``.h5ad`` files (default: a fresh dir under
        :func:`scratch_dir`, removed by :meth:`close`).
    feed : golden dataset directory. When set, prerequisite states are rebuilt
        from upstream goldens instead of being recomputed.
    """

    def __init__(self, dataset: str, threads: Optional[int] = None, workdir: Optional[Path] = None,
                 feed: Optional[Path] = None):
        self.spec = get_dataset(dataset)
        ok, why = dataset_available(dataset)
        if not ok:
            raise FileNotFoundError(why)
        self.threads = harness_threads() if threads is None else int(threads)
        self._own_workdir = workdir is None
        if workdir is None:
            workdir = Path(tempfile.mkdtemp(prefix=f"p0_{dataset}_", dir=scratch_dir()))
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.feed = Path(feed) if feed is not None else None
        self._counts = None
        self._states: Dict[str, Any] = {}
        self._results: Dict[str, StepResult] = {}
        self._files: Dict[str, Path] = {}
        self._input_items: Optional[Dict[str, Item]] = None
        self._impute_genes: Optional[List[str]] = None

    def __enter__(self) -> "Runner":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._states.clear()
        if self._own_workdir:
            shutil.rmtree(self.workdir, ignore_errors=True)

    # -- inputs ---------------------------------------------------------------

    def counts(self):
        """Raw counts (in memory, cached; do not mutate)."""
        if self._counts is None:
            if self.spec.source == "synthetic":
                self._counts = make_synthetic_adata("csr")
            else:
                import anndata as ad

                log(f"loading {self.spec.path} into memory (read-only)")
                self._counts = ad.read_h5ad(self.spec.path)
        return self._counts

    def dataset_info(self) -> Dict[str, Any]:
        c = self.counts()
        info: Dict[str, Any] = {
            "n_obs": int(c.n_obs),
            "n_vars": int(c.n_vars),
            "nnz": int(c.X.nnz) if sp.issparse(c.X) else int(np.prod(c.X.shape)),
            "counts_sha256": self.input_items()["input/counts_sha256"].value.item(),
        }
        if self.spec.source == "synthetic":
            info["generator"] = dict(SYNTHETIC_PARAMS)
        else:
            p = self.spec.path
            info["source"] = str(p)
            info["source_size"] = p.stat().st_size
        return info

    def input_items(self) -> Dict[str, Item]:
        if self._input_items is None:
            self._input_items = {"input/counts_sha256": Item("checksum", sha256_matrix(self.counts().X))}
        return dict(self._input_items)

    def impute_genes(self) -> List[str]:
        if self._impute_genes is None:
            self._impute_genes = impute_gene_list(self.counts())
        return list(self._impute_genes)

    def workfile(self, name: str) -> Path:
        return self.workdir / name

    def counts_file(self, fmt: str, extras: bool = False) -> Path:
        """An ``.h5ad`` with the raw counts in ``fmt`` (cached template; clone before writing)."""
        key = f"counts_{fmt}_{'extras' if extras else 'plain'}"
        if key in self._files:
            return self._files[key]
        path = self.workfile(f"{key}.h5ad")
        if self.spec.source == "file":
            if fmt != "csr":
                raise ValueError(f"{self.spec.name}: only the source format (csr) is supported for backed steps")
            # Templates for file datasets are the read-only source itself; callers clone it.
            self._files[key] = self.spec.path
            return self.spec.path
        a = self.counts().copy()
        if fmt == "csc":
            a.X = sp.csc_matrix(a.X)
        if extras:
            n = a.n_obs
            rng = np.random.default_rng(1)
            a.layers["counts"] = a.X.copy()
            a.obsm["X_fixed"] = rng.standard_normal((n, 4))
            R = sp.random(n, n, density=min(1.0, 10.0 / n), random_state=np.random.RandomState(2), format="csr")
            a.obsp["fixed_graph"] = (R + R.T).tocsr()
        a.write_h5ad(path)
        self._files[key] = path
        return path

    # -- states ---------------------------------------------------------------

    def _state_obj(self, name: str):
        if name in self._states:
            return self._states[name]
        if name == "normalized":
            import actionet as an

            a = self.counts().copy()
            an.normalize_anndata(a)
            self._states[name] = a
            return a
        if name not in STATE_CHAIN:
            raise KeyError(f"unknown state {name!r}")
        parent, producer = STATE_CHAIN[name]
        if self._fed(name):
            golden = load_step(self.feed, producer)
            base = _light_copy(self._state_obj(parent))
            FEEDERS[name](base, golden.items)
            self._states[name] = base
        else:
            self.run(producer)
            if name not in self._states:
                raise RuntimeError(f"step {producer} did not register state {name!r}")
        return self._states[name]

    def state(self, name: str, need_x: bool = True):
        """A fresh copy of prerequisite state ``name``.

        Chain states are stored without ``X``; with ``need_x`` the normalized
        matrix is attached to the copy.
        """
        obj = self._state_obj(name)
        if not need_x:
            return _light_copy(obj)
        if obj.X is not None:
            return obj.copy()
        out = _light_copy(obj)
        out.X = self._state_obj("normalized").X.copy()
        return out

    def _fed(self, name: str) -> bool:
        return self.feed is not None and (self.feed / f"{STATE_CHAIN[name][1]}.npz").exists()

    def set_state(self, name: str, adata) -> None:
        """Register the state a step produced; fed states always come from the golden."""
        if self._fed(name):
            return
        self._states[name] = _light_copy(adata) if adata.X is not None else adata

    # -- steps ----------------------------------------------------------------

    def run(self, step: str) -> StepResult:
        if step in self._results:
            return self._results[step]
        if step not in STEP_FUNCS:
            raise ValueError(f"step {step!r} has no golden implementation (perf-only or unknown)")
        log(f"{self.spec.name}: running {step} (threads={self.threads}{', golden-fed' if self.feed else ''})")
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = STEP_FUNCS[step](self)
        result.seconds = time.perf_counter() - t0
        msgs = []
        for w in caught:
            if issubclass(w.category, (DeprecationWarning, PendingDeprecationWarning, FutureWarning)):
                continue
            msgs.append(f"{w.category.__name__}: {str(w.message).splitlines()[0][:300]}")
        result.warnings = sorted(set(msgs))
        for name, item in self.input_items().items():
            result.items.setdefault(name, item)
        self._results[step] = result
        return result


# ---------------------------------------------------------------------------
# Library calls shared by the golden steps and perf_baseline.py
# ---------------------------------------------------------------------------


def op_normalize(a) -> None:
    import actionet as an

    an.normalize_anndata(a)


def op_reduce(a, svd_algorithm: str, threads: int, backed: bool = False) -> None:
    import actionet as an

    extra = {"backed_n_threads": threads} if backed else {}
    an.reduce_kernel(a, n_components=N_COMPONENTS, svd_algorithm=svd_algorithm, seed=0, verbose=False, **extra)


def op_run_action(a, threads: int, return_c_matrices: bool = True) -> None:
    import actionet as an

    an.run_action(a, k_min=K_MIN, k_max=K_MAX, reduction_key=REDUCTION_KEY, n_threads=threads,
                  return_c_matrices=return_c_matrices)


def op_build_network(a, threads: int, variant: str) -> str:
    """``kstar`` (defaults) or ``knn`` (k=KNN_K); returns the obsp key written."""
    import actionet as an

    if variant == "kstar":
        an.build_network(a, n_threads=threads, key_added=NETWORK_KEY)
        return NETWORK_KEY
    if variant == "knn":
        an.build_network(a, algorithm="knn", k=KNN_K, n_threads=threads, key_added="knn")
        return "knn"
    raise ValueError(variant)


def op_centrality(a, threads: int) -> None:
    import actionet as an

    an.compute_network_centrality(a, algorithm="local_coreness", labels="assigned_archetype",
                                  network_key=NETWORK_KEY, key_added="node_centrality", n_threads=threads)


def op_diffusion(a, threads: int) -> None:
    import actionet as an

    an.compute_network_diffusion(a, scores="H_merged", norm_method="pagerank", approx=True,
                                 network_key=NETWORK_KEY, key_added="archetype_footprint", n_threads=threads)


def op_layout(a, threads: int, dims: int, engine: str = "uwot", epochs_2d: int = LAYOUT_EPOCHS) -> None:
    """The run_actionet layout recipe; the 3D pass starts from the 2D result.

    The engine is pinned rather than taken from ACTIONET_LAYOUT_ENGINE: the `layout` goldens are
    uwot's, the `layout_actionet` goldens the new engine's.
    """
    import actionet as an

    footprint = np.asarray(a.obsm["archetype_footprint"])
    if dims == 2:
        init = an.scale(footprint.copy())
        epochs, key = epochs_2d, "umap_2d_actionet"
    elif dims == 3:
        init = an.scale(np.column_stack([
            a.obsm["umap_2d_actionet"],
            footprint[:, 2] if footprint.shape[1] > 2 else np.zeros(a.n_obs),
        ]))
        if engine == "actionet" and footprint.shape[1] < 3:
            # run_actionet's z-jitter for the new engine (D9), with the recipe's seed 0
            init[:, 2] += np.random.default_rng(0).normal(0.0, 1e-4, a.n_obs)
        epochs, key = max(1, epochs_2d // 2), "umap_3d_actionet"
    else:
        raise ValueError(dims)
    an.layout_network(a, network_key=NETWORK_KEY, initial_coords=init, method="umap", n_components=dims,
                      min_dist=1.0, spread=1.0, n_epochs=epochs, seed=0, n_threads=threads, verbose=False,
                      key_added=key, engine=engine)


def op_colors(a, threads: int) -> None:
    import actionet as an

    an.compute_node_colors(a, embedding_key="umap_3d_actionet", key_added="colors_actionet", n_threads=threads)


def op_batch_correction(a, spec: "DatasetSpec", variant: str) -> str:
    """``vanilla``, ``grouped`` or ``grouped_default`` (the library's default
    ``max_batch_frac``); returns the corrected reduction key."""
    import actionet as an

    if variant == "vanilla":
        an.correct_batch_effect(a, batch_key=spec.batch_key, reduction_key=REDUCTION_KEY)
        return f"{REDUCTION_KEY}_corrected"
    if variant == "grouped":
        an.correct_batch_effect(a, batch_key=spec.batch_key, reduction_key=REDUCTION_KEY, groups=spec.group_key,
                                strata_key=spec.strata, max_batch_frac=spec.max_batch_frac,
                                corrected_suffix="grouped")
        return f"{REDUCTION_KEY}_grouped"
    if variant == "grouped_default":
        an.correct_batch_effect(a, batch_key=spec.batch_key, reduction_key=REDUCTION_KEY, groups=spec.group_key,
                                strata_key=spec.strata, corrected_suffix="grouped_default")
        return f"{REDUCTION_KEY}_grouped_default"
    raise ValueError(variant)


def op_specificity(a, threads: int) -> None:
    import actionet as an

    an.compute_archetype_feature_specificity(a, archetype_key="archetype_footprint", n_threads=threads)


def op_impute(a, genes: Sequence[str], method: str, threads: int) -> pd.DataFrame:
    import actionet as an

    return an.impute_features(a, list(genes), method=method, network_key=NETWORK_KEY,
                              reduction_key=REDUCTION_KEY, n_threads=threads)


def op_subset_backed(a, obs_idx, var_idx) -> None:
    import actionet as an

    an.subset_anndata(a, obs_idx=obs_idx, var_idx=var_idx, inplace=True)


def op_run_actionet(a, threads: int) -> None:
    import actionet as an

    an.run_actionet(a, k_min=K_MIN, k_max=K_MAX, reduction_key=REDUCTION_KEY, network_key=NETWORK_KEY,
                    n_threads=threads, seed=0)


def _reduction_items(prefix: str, a, key: str, with_alg: bool = True) -> Dict[str, Item]:
    params = a.uns[f"{key}_reduction_params"]
    items = {
        f"{prefix}/S_r": Item("embedding", np.asarray(a.obsm[key])),
        f"{prefix}/B": Item("float", np.asarray(a.obsm[f"{key}_B"])),
        f"{prefix}/U": Item("subspace", np.asarray(a.varm[f"{key}_U"])),
        f"{prefix}/A": Item("float", np.asarray(a.varm[f"{key}_A"])),
        f"{prefix}/sigma": Item("svd_sigma", np.asarray(params["sigma"], dtype=float).ravel()),
    }
    if with_alg:
        items[f"{prefix}/svd_algorithm"] = Item("labels", np.asarray([int(params["svd_algorithm"])]))
    return items


def _step_reduce_kernel(r: Runner) -> StepResult:
    base = r._state_obj("normalized")
    items: Dict[str, Item] = {"input/normalized_digest": Item("digest", sha256_matrix(base.X))}
    for variant, alg in (("lanczos", "auto"), ("halko", "halko")):
        a = base.copy()
        op_reduce(a, alg, r.threads)
        items.update(_reduction_items(variant, a, REDUCTION_KEY))
        if variant == "lanczos":
            r.set_state("reduced", a)
    return StepResult("reduce_kernel", items, params={
        "n_components": N_COMPONENTS, "seed": 0, "variants": {"lanczos": "auto", "halko": "halko"},
        "normalize": "normalize_anndata defaults",
    })


def _step_reduce_kernel_backed(r: Runner) -> StepResult:
    import anndata as ad
    import h5py

    items: Dict[str, Item] = {}
    for fmt in r.spec.backed_formats:
        path = r.workfile(f"reduce_backed_{fmt}.h5ad")
        clone_file(r.counts_file(fmt), path)
        a = ad.read_h5ad(path, backed="r+")
        try:
            op_normalize(a)
        finally:
            close_backed(a)
        with h5py.File(path, "r") as f:
            items[f"{fmt}/normalized_digest"] = Item("digest", sha256_h5_matrix(f["X"]))
        a = ad.read_h5ad(path, backed="r+")
        try:
            op_reduce(a, "auto", r.threads, backed=True)
            items.update(_reduction_items(fmt, a, REDUCTION_KEY))
        finally:
            close_backed(a)
            path.unlink(missing_ok=True)
    return StepResult("reduce_kernel_backed", items, params={
        "n_components": N_COMPONENTS, "seed": 0, "svd_algorithm": "auto", "formats": list(r.spec.backed_formats),
    })


def _support_indices(C: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.asarray(C).ravel(order="C") > SUPPORT_THRESHOLD).astype(np.int64)


def _step_run_action(r: Runner) -> StepResult:
    a = r.state("reduced", need_x=False)
    op_run_action(a, r.threads)
    items = {
        "H_stacked": Item("float", np.asarray(a.obsm["H_stacked"])),
        "H_merged": Item("float", np.asarray(a.obsm["H_merged"])),
        "C_stacked": Item("float", np.asarray(a.obsm["C_stacked"])),
        "C_merged": Item("float", np.asarray(a.obsm["C_merged"])),
        "assigned_archetype": Item("labels", np.asarray(a.obs["assigned_archetype"].to_numpy())),
        "C_stacked_support": Item("labels", _support_indices(a.obsm["C_stacked"])),
        "C_merged_support": Item("labels", _support_indices(a.obsm["C_merged"])),
    }
    r.set_state("action", a)
    b = r.state("reduced", need_x=False)
    op_run_action(b, r.threads, return_c_matrices=False)
    same = (
        _float_bits_equal(np.asarray(b.obsm["H_stacked"]), items["H_stacked"].value)
        and _float_bits_equal(np.asarray(b.obsm["H_merged"]), items["H_merged"].value)
        and np.array_equal(np.asarray(b.obs["assigned_archetype"].to_numpy()), items["assigned_archetype"].value)
        and "C_stacked" not in b.obsm
    )
    items["no_c_matrices/same_H_and_assignments"] = Item("flag", np.asarray([bool(same)]))
    return StepResult("run_action", items, params={
        "k_min": K_MIN, "k_max": K_MAX, "defaults": "run_action defaults (return_c_matrices=True)",
        "second_run": "return_c_matrices=False (as in run_actionet)",
        "support_threshold": SUPPORT_THRESHOLD,
        "landmarks": "not exposed by actionet.run_action; C support patterns captured instead",
    })


def _step_build_network(r: Runner) -> StepResult:
    a = r.state("action", need_x=False)
    key = op_build_network(a, r.threads, "kstar")
    items = {"kstar/graph": Item("graph_csr", a.obsp[key])}
    r.set_state("network", a)
    b = r.state("action", need_x=False)
    key = op_build_network(b, r.threads, "knn")
    items["knn/graph"] = Item("graph_csr", b.obsp[key])
    return StepResult("build_network", items, params={
        "kstar": "build_network defaults (k*nn, jsd)", "knn": {"algorithm": "knn", "k": KNN_K},
    })


def _step_centrality(r: Runner) -> StepResult:
    a = r.state("network", need_x=False)
    op_centrality(a, r.threads)
    return StepResult("centrality", {"node_centrality": Item("float", a.obs["node_centrality"].to_numpy())},
                      params={"algorithm": "local_coreness", "labels": "assigned_archetype"})


def _step_diffusion(r: Runner) -> StepResult:
    a = r.state("network", need_x=False)
    op_diffusion(a, r.threads)
    items = {"archetype_footprint": Item("diffusion", np.asarray(a.obsm["archetype_footprint"]))}
    r.set_state("diffused", a)
    return StepResult("diffusion", items, params={"scores": "H_merged", "norm_method": "pagerank", "approx": True})


def _step_layout(r: Runner) -> StepResult:
    a = r.state("diffused", need_x=False)
    op_layout(a, r.threads, 2)
    op_layout(a, r.threads, 3)
    items = {
        "umap_2d": Item("layout", np.asarray(a.obsm["umap_2d_actionet"])),
        "umap_3d": Item("layout", np.asarray(a.obsm["umap_3d_actionet"])),
    }
    r.set_state("layout", a)
    return StepResult("layout", items, params={"recipe": "run_actionet layout recipe", "n_epochs_2d": LAYOUT_EPOCHS,
                                               "n_epochs_3d": LAYOUT_EPOCHS // 2, "seed": 0})


def _step_colors(r: Runner) -> StepResult:
    import actionet as an

    a = r.state("layout", need_x=False)
    op_colors(a, r.threads)
    fixed = an.compute_node_colors(fixed_color_input(a.n_obs), n_threads=r.threads)
    return StepResult("colors", {
        "colors_layout": Item("colors", np.asarray(a.obsm["colors_actionet"])),
        "colors_fixed": Item("colors", np.asarray(fixed)),
    }, params={"embedding_key": "umap_3d_actionet", "fixed_input": "default_rng(7).standard_normal((n_obs, 3))"})


def _step_layout_actionet(r: Runner) -> StepResult:
    """The layout recipe with the new engine and its run_actionet default epochs, from the same state
    as `layout`; its own state, so the uwot `colors` step never sees it."""
    a = r.state("diffused", need_x=False)
    op_layout(a, r.threads, 2, engine="actionet", epochs_2d=LAYOUT_EPOCHS_ACTIONET)
    op_layout(a, r.threads, 3, engine="actionet", epochs_2d=LAYOUT_EPOCHS_ACTIONET)
    items = {
        "umap_2d": Item("layout", np.asarray(a.obsm["umap_2d_actionet"])),
        "umap_3d": Item("layout", np.asarray(a.obsm["umap_3d_actionet"])),
    }
    r.set_state("layout_actionet", a)
    return StepResult("layout_actionet", items, params={
        "recipe": "run_actionet layout recipe", "engine": "actionet", "n_epochs_2d": LAYOUT_EPOCHS_ACTIONET,
        "n_epochs_3d": max(1, LAYOUT_EPOCHS_ACTIONET // 2), "seed": 0})


def _step_colors_actionet(r: Runner) -> StepResult:
    a = r.state("layout_actionet", need_x=False)
    op_colors(a, r.threads)
    return StepResult("colors_actionet", {
        "colors_layout": Item("colors", np.asarray(a.obsm["colors_actionet"])),
    }, params={"embedding_key": "umap_3d_actionet", "layout_step": "layout_actionet"})


def _step_batch_correction(r: Runner) -> StepResult:
    spec = r.spec
    items: Dict[str, Item] = {}
    a = r.state("reduced", need_x=True)
    key = op_batch_correction(a, spec, "vanilla")
    items.update(_reduction_items("vanilla", a, key, with_alg=False))
    items["vanilla/correction_rank"] = Item("labels", np.asarray([int(a.uns[f"{key}_reduction_params"]["correction_rank"])]))
    del a
    b = r.state("reduced", need_x=True)
    key = op_batch_correction(b, spec, "grouped")
    items.update(_reduction_items("grouped", b, key, with_alg=False))
    params = b.uns[f"{key}_reduction_params"]
    items["grouped/correction_rank"] = Item("labels", np.asarray([int(params["correction_rank"])]))
    items["grouped/n_groups"] = Item("labels", np.asarray([int(params["grouped_design"]["n_groups"])]))
    items["grouped/groups"] = Item("labels", np.asarray(b.obs[f"{key}_groups"].astype(str).to_numpy(), dtype=str))
    del b
    # The default variant is stored as its equality with ``grouped`` (bitwise, every
    # output) plus its discrete outputs, which keeps the golden small.
    c = r.state("reduced", need_x=True)
    key = op_batch_correction(c, spec, "grouped_default")
    default = _reduction_items("grouped_default", c, key, with_alg=False)
    params = c.uns[f"{key}_reduction_params"]
    same = all(
        _float_bits_equal(default[f"grouped_default/{name}"].value, items[f"grouped/{name}"].value)
        for name in ("S_r", "B", "U", "A", "sigma")
    ) and np.array_equal(c.obs[f"{key}_groups"].astype(str).to_numpy(), items["grouped/groups"].value)
    items["grouped_default/same_as_grouped"] = Item("flag", np.asarray([bool(same)]))
    items["grouped_default/effective_max_batch_frac"] = Item(
        "float", np.asarray(params["grouped_design"]["batch_confounding"]["effective_max_batch_frac"], dtype=float))
    items["grouped_default/correction_rank"] = Item("labels", np.asarray([int(params["correction_rank"])]))
    items["grouped_default/n_groups"] = Item("labels", np.asarray([int(params["grouped_design"]["n_groups"])]))
    return StepResult("batch_correction", items, params={
        "vanilla": {"batch_key": spec.batch_key},
        "grouped": {"batch_key": spec.batch_key, "groups": spec.group_key, "strata_key": spec.strata,
                    "max_batch_frac": spec.max_batch_frac},
        "grouped_default": {"batch_key": spec.batch_key, "groups": spec.group_key, "strata_key": spec.strata,
                            "max_batch_frac": "library default"},
    })


def _step_imputation(r: Runner) -> StepResult:
    a = r.state("diffused", need_x=True)
    genes = r.impute_genes()
    op_specificity(a, r.threads)
    idx = a.var_names.get_indexer(genes)
    items: Dict[str, Item] = {
        "genes": Item("index", np.asarray(genes, dtype=str)),
        "archetype_feat_profile": Item("float", np.asarray(a.varm["archetype_feat_profile"])[idx, :]),
    }
    for method, kind in (("diffusion", "diffusion"), ("pca", "diffusion"), ("archetypes", "float")):
        df = op_impute(a, genes, method, r.threads)
        if list(df.columns) != genes:
            raise RuntimeError(f"impute_features({method}) returned unexpected columns {list(df.columns)[:5]}")
        items[f"{method}/imputed"] = Item(kind, df.to_numpy())
    return StepResult("imputation", items, params={
        "methods": ["diffusion", "pca", "archetypes"], "profile": "compute_archetype_feature_specificity defaults",
    })


def describe_h5ad(path: Path, prefix: str) -> Dict[str, Item]:
    """Checksums and structure of an ``.h5ad`` written by a backed subset."""
    import h5py
    from anndata.io import read_elem

    items: Dict[str, Item] = {}
    with h5py.File(path, "r") as f:
        X = f["X"]
        enc = X.attrs.get("encoding-type", "array")
        enc = enc.decode() if isinstance(enc, bytes) else str(enc)
        if isinstance(X, h5py.Group):
            shape = [int(s) for s in X.attrs["shape"]]
            dtype = str(X["data"].dtype)
        else:
            shape, dtype = list(X.shape), str(X.dtype)
        items[f"{prefix}/X_sha256"] = Item("checksum", sha256_h5_matrix(X))
        items[f"{prefix}/X_layout"] = Item("labels", np.asarray([enc, dtype, "x".join(map(str, shape))], dtype=str))
        obs = read_elem(f["obs"])
        var = read_elem(f["var"])
        for axis, frame in (("obs", obs), ("var", var)):
            names = np.asarray(frame.index, dtype=str)
            if names.size <= 20000:
                items[f"{prefix}/{axis}_names"] = Item("index", names)
            else:
                items[f"{prefix}/{axis}_names_sha256"] = Item(
                    "checksum", hashlib.sha256("\n".join(names.tolist()).encode()).hexdigest())
            items[f"{prefix}/{axis}_sha256"] = Item("checksum", sha256_frame(frame))
        for group in ("obsm", "varm", "obsp", "varp", "layers"):
            keys: List[str] = []
            if group in f:
                for k in sorted(f[group].keys()):
                    val = read_elem(f[group][k])
                    shape_k = "x".join(map(str, np.shape(val))) if not isinstance(val, pd.DataFrame) else f"{val.shape[0]}x{val.shape[1]}"
                    keys.append(f"{k}:{shape_k}")
                    digest = sha256_frame(val) if isinstance(val, pd.DataFrame) else sha256_matrix(val)
                    items[f"{prefix}/{group}/{k}_sha256"] = Item("checksum", digest)
            items[f"{prefix}/{group}_keys"] = Item("index", np.asarray(keys, dtype=str))
    return items


def _step_subset_backed(r: Runner) -> StepResult:
    import anndata as ad

    counts = r.counts()
    sels = subset_selections(counts.n_obs, counts.n_vars)
    items: Dict[str, Item] = {}
    for name, (oi, vi) in sels.items():
        items[f"selections/{name}"] = Item("index", oi if oi is not None else vi)
    extras = r.spec.source == "synthetic"
    for fmt in r.spec.backed_formats:
        src = r.counts_file(fmt, extras=extras)
        for name, (oi, vi) in sels.items():
            path = r.workfile(f"subset_{fmt}_{name}.h5ad")
            clone_file(src, path)
            a = ad.read_h5ad(path, backed="r+")
            try:
                op_subset_backed(a, oi, vi)
                final = Path(a.filename)
            finally:
                close_backed(a)
            items.update(describe_h5ad(final, f"{fmt}/{name}"))
            final.unlink(missing_ok=True)
            path.unlink(missing_ok=True)
    return StepResult("subset_backed", items, params={
        "selections": {k: ("obs" if v[0] is not None else "var") for k, v in sels.items()},
        "fractions": {"obs5": 0.05, "obs50": 0.5, "var50": 0.5}, "inplace": True,
        "input": "raw counts h5ad" + (" + layers['counts'], obsm['X_fixed'], obsp['fixed_graph']" if extras else ""),
    })


STEP_FUNCS: Dict[str, Callable[[Runner], StepResult]] = {
    "reduce_kernel": _step_reduce_kernel,
    "reduce_kernel_backed": _step_reduce_kernel_backed,
    "run_action": _step_run_action,
    "build_network": _step_build_network,
    "centrality": _step_centrality,
    "diffusion": _step_diffusion,
    "layout": _step_layout,
    "colors": _step_colors,
    "layout_actionet": _step_layout_actionet,
    "colors_actionet": _step_colors_actionet,
    "batch_correction": _step_batch_correction,
    "imputation": _step_imputation,
    "subset_backed": _step_subset_backed,
}


def _feed_reduced(a, items: Mapping[str, Item]) -> None:
    if "lanczos/S_r" not in items:
        raise ValueError("the reduce_kernel goldens have no 'lanczos' items (captured before PI?); recapture them: "
                         "python tests/core_cleanup/capture_goldens.py --dataset <dataset>")
    a.obsm[REDUCTION_KEY] = items["lanczos/S_r"].value
    a.obsm[f"{REDUCTION_KEY}_B"] = items["lanczos/B"].value
    a.varm[f"{REDUCTION_KEY}_U"] = items["lanczos/U"].value
    a.varm[f"{REDUCTION_KEY}_A"] = items["lanczos/A"].value
    a.uns[f"{REDUCTION_KEY}_reduction_params"] = {
        "sigma": items["lanczos/sigma"].value,
        "n_components": int(items["lanczos/sigma"].value.size),
        "svd_algorithm": int(items["lanczos/svd_algorithm"].value[0]),
    }


def _feed_action(a, items: Mapping[str, Item]) -> None:
    for key in ("H_stacked", "H_merged", "C_stacked", "C_merged"):
        a.obsm[key] = items[key].value
    a.obs["assigned_archetype"] = items["assigned_archetype"].value


def _feed_network(a, items: Mapping[str, Item]) -> None:
    a.obsp[NETWORK_KEY] = items["kstar/graph"].value


def _feed_diffused(a, items: Mapping[str, Item]) -> None:
    a.obsm["archetype_footprint"] = items["archetype_footprint"].value


def _feed_layout(a, items: Mapping[str, Item]) -> None:
    a.obsm["umap_2d_actionet"] = items["umap_2d"].value
    a.obsm["umap_3d_actionet"] = items["umap_3d"].value


FEEDERS: Dict[str, Callable[[Any, Mapping[str, Item]], None]] = {
    "reduced": _feed_reduced,
    "action": _feed_action,
    "network": _feed_network,
    "diffused": _feed_diffused,
    "layout": _feed_layout,
    "layout_actionet": _feed_layout,
}


# ---------------------------------------------------------------------------
# Capture and classification drivers
# ---------------------------------------------------------------------------


def default_out_root(dataset: str) -> Path:
    return GOLDEN_ROOT if get_dataset(dataset).committed else LOCAL_GOLDEN_ROOT


def capture(dataset: str, out_root: Optional[Path] = None, steps: Optional[Sequence[str]] = None,
            threads: Optional[int] = None, feed_from: Optional[Path] = None) -> Path:
    """Capture goldens for ``dataset`` into ``<out_root>/<dataset>/`` and write the manifest."""
    spec = get_dataset(dataset)
    out_root = Path(out_root) if out_root is not None else default_out_root(dataset)
    steps = list(steps) if steps else list(spec.golden_steps)
    bad = [s for s in steps if s not in spec.golden_steps]
    if bad:
        raise ValueError(f"steps {bad} are not golden steps of {dataset} (golden steps: {list(spec.golden_steps)})")
    if threads is None:
        threads = 1 if spec.committed else harness_threads()
    out_dir = out_root / dataset
    feed = Path(feed_from) / dataset if feed_from is not None else None
    if feed is not None and not feed.exists():
        raise FileNotFoundError(f"feed directory {feed} does not exist")
    step_info: Dict[str, Any] = {}
    with Runner(dataset, threads=threads, feed=feed) as runner:
        for step in steps:
            res = runner.run(step)
            path = save_step(out_dir, dataset, res)
            step_info[step] = {
                "file": path.name,
                "seconds": round(res.seconds, 3),
                "n_items": len(res.items),
                "bytes": path.stat().st_size,
                "warnings": res.warnings,
            }
            log(f"{dataset}/{step}: {len(res.items)} items, {path.stat().st_size / 1e3:.1f} kB, {res.seconds:.2f}s")
        write_manifest(out_dir, dataset, threads, step_info, runner.dataset_info(), feed_from=feed)
    return out_dir


def _dataset_dirs(root: Path) -> Dict[str, Path]:
    root = Path(root)
    if (root / MANIFEST_FILE).exists():
        return {root.name: root}
    return {p.name: p for p in sorted(root.iterdir()) if p.is_dir() and (p / MANIFEST_FILE).exists()}


def classify_dirs(new_root: Path, golden_root: Path) -> List[Dict[str, Any]]:
    """Per-(dataset, step) classification of one golden directory against another."""
    rows: List[Dict[str, Any]] = []
    new_dirs, gold_dirs = _dataset_dirs(new_root), _dataset_dirs(golden_root)
    for ds in sorted(set(new_dirs) & set(gold_dirs)):
        tol = load_tolerances(gold_dirs[ds])
        for step in golden_steps_in(gold_dirs[ds]):
            if not (new_dirs[ds] / f"{step}.npz").exists():
                rows.append({"dataset": ds, "step": step, "tier": "missing", "result": None})
                continue
            res = compare(step, load_step(new_dirs[ds], step), load_step(gold_dirs[ds], step), "T3", tol)
            rows.append({"dataset": ds, "step": step, "tier": res.tier, "result": res})
    return rows


def format_classification(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = ["| dataset | step | tier | limiting items |", "|---|---|---|---|"]
    for row in rows:
        res: Optional[CompareResult] = row["result"]
        limiting = ""
        if res is not None and res.tier != "T0":
            worst = [it for it in res.items if it.strict_tier == res.tier]
            parts = []
            for it in worst[:4]:
                det = ", ".join(f"{k}={_fmt(v)}" for k, v in list(it.details.items())[:3])
                parts.append(f"`{it.name}` ({det})")
            limiting = "; ".join(parts) + (f"; +{len(worst) - 4} more" if len(worst) > 4 else "")
        lines.append(f"| {row['dataset']} | {row['step']} | {row['tier']} | {limiting} |")
    return "\n".join(lines)

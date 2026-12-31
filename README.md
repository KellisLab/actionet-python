# ACTIONet Python

Python bindings for ACTIONet (Action-based Cell-Type Identification and Organism Niche Extraction Tool), a single-cell multi-resolution data analysis toolkit.

This package wraps the C++ backend `libactionet` without modifications, providing a Python interface with AnnData as the core data container, designed to integrate seamlessly with the scanpy ecosystem.

## Documentation

- **API reference & guides**: <https://kellislab.github.io/actionet-python/> (auto-built from docstrings on every push to `dev`).
- **Build locally**: `pip install -e ".[docs]" && mkdocs serve` and open <http://127.0.0.1:8000>.
- **C++ core** (`libactionet`) has its own docs (planned) at <https://github.com/KellisLab/libactionet>.


## Features

- **Full C++ backend**: Leverages the high-performance `libactionet` C++ library
- **OpenMP parallelism**: Multi-threaded C++ execution via OpenMP for all compute-intensive operations
- **AnnData integration**: Native support for AnnData objects used throughout the Python single-cell ecosystem
- **Scanpy compatibility**: Works alongside standard scanpy workflows
- **Multi-resolution analysis**: ACTION decomposition for multi-scale archetype discovery
- **Network-based analysis**: Build and analyze cell-cell interaction networks
- **Out-of-core computation**: Backed (HDF5-streamed) operator paths for datasets larger than RAM
- **Cross-platform**: Supports macOS (Intel & Apple Silicon) and Linux

## Installation

### Prerequisites

A C++17 compiler, CMake (≥ 3.19), BLAS/LAPACK, HDF5 (C library), and **OpenMP** are required. OpenMP is a hard build requirement — the build will fail without it.

Python 3.12 or newer. pip installs the Python dependencies; AnnData can be any release from 0.12.10 to 0.14 (0.14 needs Python 3.13).

**macOS:**
```bash
# Install Xcode Command Line Tools
xcode-select --install

# Install dependencies via Homebrew
brew install cmake openblas lapack libomp hdf5
```

**Linux (Debian/Ubuntu):**
```bash
sudo apt-get update
sudo apt-get install build-essential cmake libopenblas-dev liblapack-dev libhdf5-dev libgomp1
```

**Conda (rootless / HPC):**
```bash
conda install -c conda-forge cmake compilers openblas lapack hdf5
```

### Install from source

```bash
# Clone repository
git clone https://github.com/KellisLab/actionet-python.git
cd actionet-python

# Initialize libactionet submodule
git submodule update --init --recursive

# Install in development mode
pip install -e .

# Or build and install
pip install .
```

### HDF5: use a single libhdf5

The extension links the HDF5 C library found at build time (HDF5 >= 1.10.7, not 1.12.0; with 1.10.10, 1.12.3, 1.14 or later, [files that are not in memory are read faster on Linux](docs/api/io.md#the-first-read-of-a-file)), while h5py wheels bundle their own copy. Two copies in one process keep separate global state and locks: the native backed-I/O code and h5py can't share one lock, same-file opens interact only through OS file locks, and filter plugins visible to one copy may be missing in the other. ACTIONet emits an `HDF5RuntimeWarning` on the first backed operation when it detects this. Recommended setups:

- **conda-forge (recommended):** install `h5py` and `hdf5` from conda-forge and build ACTIONet in the same environment, so both use the environment's `libhdf5`:
  ```bash
  conda install -c conda-forge h5py hdf5
  CMAKE_PREFIX_PATH="$CONDA_PREFIX" pip install .
  ```
- **pip:** build h5py from source against the HDF5 the extension links: `HDF5_DIR=<prefix> pip install --no-binary=h5py h5py` (e.g. `<prefix>` = `$(brew --prefix hdf5)` on macOS).

Check with `python -c "import actionet; actionet.build_info(print_=True)"`: the HDF5 section should list one loaded library, with a runtime version equal to `h5py_hdf5_version` in the Python section.

Native HDF5 calls are serialized: only one thread of the process is inside them at a time, so native backed reads started from several Python threads never run inside HDF5 together. With a single libhdf5, ACTIONet also takes h5py's lock around each of its HDF5 sections (one open, one chunk read, one close), so its calls and h5py's never overlap, and h5py waits for one section at a time, not for a whole solve. With two copies there is nothing to share, and each copy is serialized on its own. A native operator object is still used by one thread at a time.

Native read-only opens use HDF5's default file locking, like h5py, so they can share a file AnnData already holds open; if that open fails they retry once with locking disabled. ACTIONet honors `HDF5_USE_FILE_LOCKING` and never sets it. If another handle still holds the file (for example a writer in another process), the open raises `actionet.io.BackedFileLockError`, a `RuntimeError`; backed compute functions retry it a few times first. `HDF5_USE_FILE_LOCKING=TRUE` or `BEST_EFFORT` makes the retry lock as well.

### Building with Intel MKL

Intel MKL is an alternative BLAS/LAPACK backend (see [Performance](#performance) below). ACTIONet will automatically detect and use MKL if available.

#### Option 1: Using Conda (Easiest)

```bash
# Create a new environment with MKL
conda create -n actionet-mkl python=3.12
conda activate actionet-mkl

# Install Intel MKL and build dependencies
conda install -c conda-forge cmake compilers numpy scipy mkl mkl-include

# Clone and build ACTIONet
git clone https://github.com/KellisLab/actionet-python.git
cd actionet-python
git submodule update --init --recursive

# Build with MKL (automatically detected)
pip install -e .
```

#### Option 2: Using Intel oneAPI (Most Optimized)

For maximum performance, use Intel's oneAPI toolkit with the Intel C++ compiler:

```bash
# Download and install Intel oneAPI Base Toolkit
# https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit.html

# Source the Intel environment
source /opt/intel/oneapi/setvars.sh

# Set environment variables for Intel MKL and compiler
export CC=icx
export CXX=icpx
export MKLROOT=/opt/intel/oneapi/mkl/latest

# Clone and build
git clone https://github.com/KellisLab/actionet-python.git
cd actionet-python
git submodule update --init --recursive

# Build with Intel compiler and MKL
pip install -e .
```

#### Option 3: System MKL (Linux)

```bash
# Install Intel MKL from package manager (Ubuntu/Debian)
wget -O- https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB | gpg --dearmor | sudo tee /usr/share/keyrings/oneapi-archive-keyring.gpg > /dev/null
echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" | sudo tee /etc/apt/sources.list.d/oneAPI.list
sudo apt update
sudo apt install intel-oneapi-mkl intel-oneapi-mkl-devel

# Source MKL environment
source /opt/intel/oneapi/mkl/latest/env/vars.sh

# Build ACTIONet
cd actionet-python
pip install -e .
```

#### Verifying MKL Usage

After installation, verify that MKL is being used:

```python
import numpy as np
print(np.__config__.show())  # Should show MKL in BLAS/LAPACK info
```

#### Performance Tuning with MKL

For optimal performance, set these environment variables:

```bash
# Use all available cores
export MKL_NUM_THREADS=$(nproc)

# For GNU OpenMP runtime (conda default)
export MKL_THREADING_LAYER=GNU
export OMP_NUM_THREADS=$(nproc)

# For Intel OpenMP runtime (Intel compiler)
export MKL_THREADING_LAYER=INTEL
export OMP_NUM_THREADS=$(nproc)

# Disable MKL's internal threading (if using external parallelization)
export MKL_NUM_THREADS=1
```

#### Performance

MKL is not required for good performance. On Linux, MKL and OpenBLAS builds with identical compiler flags were within 4% of each other on five pipeline steps (25k cells, 4 threads); high thread counts have not been compared. With `mkl_rt` (`BLA_VENDOR=Intel10_64_dyn`), the extension selects MKL's threading layer at import to match its OpenMP runtime, unless `MKL_THREADING_LAYER` is set.

#### Troubleshooting MKL Builds

**MKL not detected:**
- Ensure `MKLROOT` environment variable is set
- Verify `mkl-include` is installed (conda) or headers are in `/opt/intel/oneapi/mkl/latest/include`

**Mixed OpenMP runtime warnings:**
- Set `MKL_THREADING_LAYER=GNU` for conda environments
- Set `MKL_THREADING_LAYER=INTEL` for Intel oneAPI builds
- OpenMP is required and cannot be disabled; ensure a compatible runtime is installed

**Link errors with Intel compiler:**
- Ensure `setvars.sh` is sourced before building
- Try: `export LDFLAGS="-L${MKLROOT}/lib/intel64"`

**`ImportError: libiomp5.so` (or an MKL library) at import:**
- The build was made with `-DACTIONET_RPATH_LINK_DIRS=OFF`; source `setvars.sh` before importing, or rebuild with the option on (the default)

### GPU support (planned, not yet implemented)

An NVIDIA CUDA backend for SVD is on the roadmap but **not currently implemented on `dev`.** A prior attempt (`dev-gpu-v2` branch, scrapped July 2026) added CMake and Python plumbing but crashed on first hardware sign-off; the code was removed for a clean re-attempt on real hardware. `pip install .` currently produces a CPU-only build.

The v1 GPU target is Linux x86_64 / WSL2 with NVIDIA Ampere+ hardware (SM 8.0+) and CUDA 12.2+. macOS remains CPU-only, native Windows is out of scope, and R-facing GPU APIs are deferred.

The environment file `environment-gpu.yml` (CUDA 12.2 with GCC 12) is retained for the future re-attempt; until GPU support is wired into the build, it produces the same CPU-only build. The current roadmap lives in [`plans/GPU_INTEGRATION.md`](plans/GPU_INTEGRATION.md) (Python surface), [`plans/GPU_BACKED_SVD_AGENT_LAUNCHPAD.md`](plans/GPU_BACKED_SVD_AGENT_LAUNCHPAD.md) (GPU-backed SVD launchpad), and [`src/libactionet/plans/GPU_BACKEND_PLAN.md`](src/libactionet/plans/GPU_BACKEND_PLAN.md) (C++ + build).

---

## Quick Start

```python
import actionet as an
import anndata as ad

# Load data
adata = ad.read_h5ad("your_data.h5ad")

# Preprocess (if not already done)
an.normalize_anndata(adata)

# ACTIONet pipeline
an.reduce_kernel(adata, n_components=50)  # Kernel reduction
an.run_action(adata, k_min=2, k_max=30)   # ACTION decomposition
an.build_network(adata)                    # Build cell network
an.layout_network(adata)                   # UMAP layout

# Feature specificity
an.compute_feature_specificity(adata, labels='assigned_archetype')

# Or run the full pipeline in one call
an.run_actionet(adata, k_min=2, k_max=30)
```

## QC Plotting

ACTIONet includes a lets-plot based QC violin helper for per-cell metrics stored in ``adata.obs``.

```python
import actionet as an

an.plot_qc_violin(
    adata,
    keys=["n_counts", "n_genes"],
    groupby="CellLabel",
    log_trans="log10",
    title="QC metrics",
)
```

## Core Functions

### Preprocessing

```python
an.normalize_anndata(adata, target_sum=1e4, pseudocount=1.0, log_base=None)
```
Normalize and log-transform count data. Stores normalized counts in `adata.layers['logcounts']`.

```python
an.filter_anndata(adata, min_genes=200, min_cells=3)
```
Filter cells and genes by minimum thresholds.

### Guide Calling (Fit-First GMM)

```python
an.fit_guides_gmm(...)
an.derive_guide_thresholds(...)
an.sweep_guide_thresholds(...)
an.guide_call_gmm(...)
```
Fast per-guide 2-component shared-variance GMM calling for `cells x guides` matrices.
Default behavior is fit-first: fit once, then derive/sweep thresholds post-hoc without refitting.

- Full API docs: `docs/guide_calling.md`
- Supports in-memory sparse matrices, dense numpy arrays, AnnData, and backed operators.
- `guide_call_gmm(..., result_mode="auto")` skips fitting when explicit raw thresholds are provided.

### Dimensionality Reduction

```python
an.reduce_kernel(adata, n_components=50, layer=None, key_added='action')
```
Compute reduced kernel matrix using SVD. **Automatically selects the optimal SVD algorithm** based on matrix properties (sparse vs dense, storage mode) with negligible overhead (~1-2 microseconds).

New in OOM v1:
- Backed sparse AnnData `.X` is executed through an out-of-memory operator path (Halko by default; Lanczos also supported).
- The layers of a backed AnnData are in memory (AnnData keeps only `.X` on disk). They are used as they are there, edits
  included, and the `backed_*` options below have no effect on them. See the
  [backed I/O guide](docs/api/io.md#layers-of-a-backed-object).
- You can reuse an external SVD via `precomputed_svd`:
  `an.reduce_kernel(adata, precomputed_svd=an.run_svd(adata.X, n_components=50))`.
  The last component is then unreliable, and a warning says so. Without it,
  `reduce_kernel` solves for the kernel directly, to the accuracy of the algorithm below.
- Explicit helper for this workflow: `an.reduce_kernel_from_svd(...)`.
- Backed SVD/reduction paths expose `backed_n_threads`:
  `an.run_svd(adata_backed, n_components=50, backed_n_threads=8)`
  `an.reduce_kernel(adata_backed, n_components=50, backed_n_threads=8)`
  (`0` = auto, `1` = serial debug path).
- Backed solves (`run_svd`, `reduce_kernel`, `correct_batch_effect`,
  `correct_basal_expression`) keep a sparse matrix in memory after their first
  pass when it fits a memory budget, so the other passes read nothing
  (`backed_resident="auto"`, the default). The matrix takes 12 bytes per
  stored value (6.2 GB for 519 million values) until the call returns; the
  budget is a quarter of the memory limit of the process (its cgroup limit in
  a SLURM job or a container) and at most half of the memory available.
  Results are bitwise the same. `backed_resident=False` reads the file on
  every pass, as before; `backed_resident_budget_mb=...` sets the budget.
  Dense backed matrices ignore the option and are slow (every pass reads the
  whole matrix): store them as CSR or load them into memory. See the
  [backed I/O guide](docs/api/io.md#keeping-the-matrix-in-memory-during-a-solve).
- Backed workflows can tune write-heavy preparation independently from
  compute streaming. For example,
  `an.run_svd(adata_backed, backed_chunk_size=8192, backed_write_chunk_size=32768)`
  keeps the tuned compute chunk while using larger HDF5 transfers for
  automatic decompression. Python-side defaults are now `8192` for read/compute
  and `16384` for write. See the
  [backed I/O guide](docs/api/io.md#readcompute-versus-write-chunks).

Available algorithms:
- **Lanczos** (`'lanczos'`, default for in-memory sparse): Clean-room Thick-Restart Block Golub-Kahan-Lanczos (`block_size = 8`), singular values accurate to about `1e-9`–`1e-6`, bitwise thread-count deterministic on sparse inputs, and faster than Halko-5 on sparse in-memory matrices with `+0.04-0.08x` RAM overhead. Supports sparse `nnz > 2^31 - 1` directly (64-bit clean via Armadillo's `ARMA_64BIT_WORD`).
- **Halko** (`'halko'`, default for dense and backed): Randomized SVD (fastest for dense; a fixed number of passes gives NNZ-proportional I/O cost for backed inputs: `iters+1` over a CSR file with at least as many cells as genes, `2*(iters+1)` otherwise). Its weakest components can be a few percent off; pass `svd_algorithm='lanczos'` when that matters.

Per-axis row/column counts must fit in `INT_MAX` (~2.1B) for all algorithms; requests exceeding this raise a clear error from the SVD entry point.

### ACTION Decomposition

```python
an.run_action(adata, k_min=2, k_max=30, reduction_key='action')
```
Multi-resolution archetypal analysis to identify cell states.

### Network Construction

```python
an.build_network(adata, obsm_key='H_stacked', 
                 algorithm='k*nn', distance_metric='jsd')
```
Build cell-cell interaction network from archetype footprints. The HNSW index
parameters `M`, `ef_construction`, and `ef` default to `None` and are resolved
automatically from the algorithm, `k` (for `knn`), and the number of cells (for
`k*nn`). Pass explicit integers only to override them.

### Network Diffusion

```python
an.compute_network_diffusion(adata, scores='H_merged', 
                              network_key='actionet', alpha=0.85)
```
Smooth scores over the network topology.

### Feature Specificity

```python
an.compute_feature_specificity(adata, labels='assigned_archetype')
```
Compute archetype/cluster-specific marker genes.

### Layout Visualization

```python
an.layout_network(adata, network_key='actionet',
                  method='umap', n_components=2)
```
Compute 2D/3D layout using UMAP or t-SNE.

### Batch Correction

```python
an.correct_batch_effect(adata, batch_key='batch',
                        reduction_key='action',
                        corrected_suffix='corrected')
```
Remove batch effects from reduced representation using orthogonalization. This
runs a new SVD and takes about as long as `reduce_kernel`. Use the same data,
`layer` and `lazy_transform` as for the reduction.
With only `batch_key`, each batch's mean deviation is removed. This is the
right default for strong technical batches with similar cell-type composition.

```python
an.correct_batch_effect(adata, batch_key='Donor', groups='auto',
                        strata_key='Region')
```
Within-group correction compares batches only between cells of the same
cluster and stratum. Use it when batches differ in composition:
- `groups` keeps composition differences out of the correction.
- `strata_key` (one or more columns) protects covariates such as brain region,
  or disease status when batches are donors.
- `depth` removes the within-group sequencing-depth axis.

`groups='auto'` needs clusters that follow cell type. A warning is raised when
they follow batches instead. See `docs/api/batch_correction.md` for choosing a
configuration, and `an.build_batch_design` and `an.estimate_batch_groups` for
step-by-step control.

```python
an.correct_basal_expression(adata, basal_genes=['ACTB', 'GAPDH'],
                            reduction_key='action',
                            corrected_key='action_basal_corrected')
```
Correct for basal/housekeeping gene expression.

### Imputation

```python
an.impute_features(adata, features=['GENE1', 'GENE2'],
                   network_key='actionet', alpha=0.85)
```
Impute gene expression using network diffusion.

```python
an.smooth_kernel(adata, reduction_key='action',
                 key_added='action_smoothed', alpha=0.85)
```
Smooth reduced representation using network diffusion.

### Annotation

```python
an.find_markers(adata, labels='assigned_archetype', layer='logcounts')
```
Identify marker genes for each group.

```python
an.annotate_cells(adata, marker_dict={'CellType': ['GENE1', 'GENE2']})
```
Annotate cells using marker gene dictionaries.

### Clustering

```python
an.cluster_network(adata, network_key='actionet', resolution=1.0)
```
Leiden clustering on the ACTIONet graph.

## AnnData Structure

ACTIONet stores results in standard AnnData slots:

- **adata.obsm**: Dimensionality reductions and archetype matrices
  - `action`: Reduced kernel representation
  - `H_stacked`: Stacked archetype matrix (all scales)
  - `H_merged`: Merged archetype matrix (unified)
  - `X_umap`: UMAP coordinates
  
- **adata.obsp**: Cell-cell networks
  - `actionet`: ACTIONet graph adjacency matrix
  
- **adata.obs**: Cell metadata
  - `assigned_archetype`: Discrete archetype assignments
  
- **adata.varm**: Gene/feature metadata
  - `specificity_upper`: Marker gene scores (upper-tail)
  - `specificity_lower`: Marker gene scores (lower-tail)
  
- **adata.uns**: Parameters and auxiliary data
  - `action_reduction_params`: Kernel reduction parameters (`action_params` in files from earlier versions)
  - `action_params`: Parameters of `run_action`

## R → Python API Mapping

| R Function | Python Function | Notes |
|------------|----------------|-------|
| `reduce()` | `an.reduce_kernel()` | Kernel reduction |
| `runACTION()` | `an.run_action()` | ACTION decomposition |
| `buildNetwork()` | `an.build_network()` | Network construction |
| `computeNetworkDiffusion()` | `an.compute_network_diffusion()` | Network smoothing |
| `compute_archetype_feature_specificity()` | `an.compute_feature_specificity()` | Marker genes (label-based) |
| `compute_archetype_feature_specificity()` | `an.compute_archetype_feature_specificity()` | Per-archetype specificity |
| `layoutNetwork()` | `an.layout_network()` | UMAP/t-SNE layout |
| `runSVD()` | `an.run_svd()` | SVD decomposition |
| `orthogonalizeBatchEffect()` | `an.correct_batch_effect()` | Batch correction |
| `orthogonalizeBasal()` | `an.correct_basal_expression()` | Basal correction |
| `imputeFeatures()` | `an.impute_features()` | Network diffusion imputation |
| `smoothKernel()` | `an.smooth_kernel()` | Kernel smoothing |
| `findMarkers()` | `an.find_markers()` | Marker detection |
| `annotateCells()` | `an.annotate_cells()` | Cell annotation |
| `annotateClusters()` | `an.annotate_clusters()` | Cluster annotation |
| `clusterNetwork()` | `an.cluster_network()` | Leiden clustering |
| `run_SPA()` | `an.run_spa()` | Sparse archetypal analysis |
| `run_simplex_regression()` | `an.run_simplex_regression()` | Simplex regression |
| `run_label_propagation()` | `an.run_label_propagation()` | Label propagation |
| `colMaps(ace)` | `adata.obsm` | Cell-level embeddings |
| `colNets(ace)` | `adata.obsp` | Cell-level networks |
| `metadata(ace)` | `adata.obs` | Cell annotations |
| `rowMaps(ace)` | `adata.varm` | Gene-level annotations |

### Data Container Translation

| R (ACTIONetExperiment) | Python (AnnData) |
|------------------------|------------------|
| `assays(ace)$counts` | `adata.X` or `adata.layers['counts']` |
| `assays(ace)$logcounts` | `adata.layers['logcounts']` |
| `colMaps(ace)$ACTION` | `adata.obsm['action']` |
| `colMaps(ace)$H_stacked` | `adata.obsm['H_stacked']` |
| `colNets(ace)$ACTIONet` | `adata.obsp['actionet']` |
| `metadata(ace)$assigned_archetype` | `adata.obs['assigned_archetype']` |
| `rowMaps(ace)$specificity` | `adata.varm['specificity_upper']` |

## Building From Source

### Build Configuration

The build system uses `scikit-build-core` with CMake. Key options:

```bash
# Standard build
pip install .

# Verbose build output
pip install . -v
```

Link-time optimization (LTO) of the `_core` extension is on by default in Release builds; disable it with `-C cmake.define.ACTIONET_ENABLE_LTO=OFF` (or `CMAKE_ARGS="-DACTIONET_ENABLE_LTO=OFF"`). LTO of the static `libactionet` library is opt-in: `-DACTIONET_ENABLE_LIBRARY_LTO=ON`, or `--library-lto` below.

Source builds embed the directories of linked libraries outside the system directories (e.g. MKL, `libiomp5`, a conda or module HDF5, including directories that only `LIBRARY_PATH` names, as with oneAPI's `setvars.sh`) in the extension's RPATH, after `$ORIGIN` (`@loader_path` on macOS), so `import actionet` works without the build environment loaded. These are absolute paths: when producing redistributable wheels, set `-DACTIONET_RPATH_LINK_DIRS=OFF` and repair the wheels with `auditwheel` (Linux) or `delocate` (macOS) instead. MKL builds with the option off need the oneAPI environment (`source /opt/intel/oneapi/setvars.sh`) at runtime.

`LIBACTIONET_ENABLE_HDF5=OFF` is rejected at configure time: backed H5AD I/O is part of the Python API. Only standalone `libactionet` builds (`cmake -S src/libactionet`) can disable HDF5.

### Optimized Builds

`install_optimized.sh` wraps `pip install .`, prints the compiler flags and `CMAKE_ARGS` it uses, and forwards other arguments (e.g. `-v`) to pip; `-e` makes the install editable:

```bash
./install_optimized.sh                     # portable -O3 build
./install_optimized.sh --native            # tune for this machine's CPU
./install_optimized.sh --fp-contract-fast  # add -ffp-contract=fast
./install_optimized.sh --library-lto       # also LTO the static libactionet library
```

- `--native` adds `-march=native -mtune=native` (x86_64) or `-mcpu=native` (arm64). It mostly affects the `l2` and `ip` distances of `build_network`, whose SIMD instructions are chosen at compile time. The default `jsd` distance does not need it: every x86_64 build uses AVX2 or AVX-512 for it when the CPU has them. **The build is machine-specific:** a binary built on a newer node can crash with `SIGILL` (illegal instruction) on older nodes of a heterogeneous cluster that share the install. Build on the oldest node type, or keep one install per node type.
- `--fp-contract-fast` lets the compiler fuse multiply-adds, so results differ slightly between builds. Without it, `--native` turns that off on x86_64 (`-ffp-contract=off`), because GCC would otherwise fuse by default on CPUs with FMA instructions. Fusing makes SVD and batch correction about 5-10% faster.
- The script honors `ACTIONET_OPENMP_RUNTIME=GNU|INTEL|LLVM` and appends its settings to any `CXXFLAGS` and `CMAKE_ARGS` already set.

The manual equivalent of `--native` on x86_64 (on arm64, use `-mcpu=native`):

```bash
CMAKE_ARGS="-DCMAKE_CXX_FLAGS='-O3 -ffp-contract=off -march=native'" pip install .
```

### Platform-Specific Notes

**macOS:**
- Default deployment target: macOS 11.0
- Builds native architecture (x86_64 or arm64)
- Uses Accelerate framework for BLAS/LAPACK
- OpenMP via Homebrew `libomp` (required: `brew install libomp`)
- Set `CMAKE_OSX_ARCHITECTURES` for cross-compilation

**Linux:**
- Targets glibc ≥ 2.17
- OpenMP via `libgomp` with GCC and `libomp` with Clang by default (`libiomp5` when MKL and `libiomp5` are found); override with `-C cmake.define.LIBACTIONET_OPENMP_RUNTIME=GNU|INTEL|LLVM`. If the selected runtime is not found, configure fails instead of using another one (point `OPENMP_OMP_LIBRARY` / `OPENMP_IOMP5_LIBRARY` at the library). Clang cannot use `GNU`: its OpenMP code needs `libomp` or `libiomp5`
- Intel MKL is supported as an alternative to OpenBLAS (see installation section above)

### Troubleshooting

**Submodule not initialized:**
```bash
git submodule update --init --recursive
```

**Missing Armadillo:**
Armadillo headers are bundled in `libactionet/include/extern`. If CMake can't find them, check submodule status.

**OpenMP errors:**
OpenMP is a hard requirement. The build will fail if no OpenMP runtime is found.
- **Linux:** Install `libgomp` for GCC (`apt install libgomp1` or `yum install libgomp`), or `libomp` for Clang (`apt install libomp-dev`).
- **macOS:** Install `libomp` via Homebrew (`brew install libomp`).
- **Conda:** Install compilers (`conda install -c conda-forge compilers`).

Avoid mixing OpenMP runtimes with MKL:
- When ACTIONet links MKL through `mkl_rt` (`BLA_VENDOR=Intel10_64_dyn`), it selects MKL's threading layer to match its OpenMP runtime when it is imported.
- An explicit MKL link line needs the matching threading library, chosen at build time with `MKL_THREADING`.
- `MKL_THREADING_LAYER` is read when MKL initializes, so it only has an effect at runtime, not during `pip install`. Set it to `GNU` when another package's MKL (e.g., an MKL-linked numpy) shares the process with GNU OpenMP.

Examples:
```bash
# GNU OpenMP with an explicit MKL link line that uses mkl_gnu_thread
pip install . -C cmake.define.LIBACTIONET_OPENMP_RUNTIME=GNU -C cmake.define.MKL_THREADING=GNU

# Intel OpenMP (libiomp5)
pip install . -C cmake.define.LIBACTIONET_OPENMP_RUNTIME=INTEL

# At runtime: align another package's MKL with GNU OpenMP
MKL_THREADING_LAYER=GNU python my_script.py
```

**Linking errors on macOS:**
Ensure Xcode Command Line Tools are installed and up to date.

## Reporting problems

Please include the output of this command in bug reports. It lists the build configuration (compiler, BLAS, OpenMP, Armadillo, SIMD, HDF5, git SHAs) and the libraries loaded at runtime:

```bash
python -c "import actionet; actionet.build_info(print_=True)"
```

## Development

### Running Tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

### Code Formatting

```bash
black src/actionet examples tests
ruff check src/actionet examples tests
```

## Omissions Report

The following R package components are **not implemented** in this Python translation:

### Omitted Components

1. **R-specific visualization helpers** (`plots.R`, `r_visualization.R`, `utils_plotting_*.R`)
   - **Reason**: Python ecosystem has mature alternatives.
   - **Alternative**: Use `scanpy.pl.*` functions for visualization.

2. **R-specific data I/O** (`data.R`)
   - **Reason**: AnnData provides native I/O; scanpy handles format conversion.
   - **Alternative**: `scanpy.read_*()` and `adata.write_h5ad()`.

3. **Parallel backend utilities** (`utils_parallel.R`)
   - **Reason**: Different parallelization approach. C++ threading via OpenMP is preserved.
   - **Alternative**: Use `n_threads` parameter in functions.

4. **Enrichment database utilities** (`enrichment.R`)
   - **Reason**: Python has dedicated packages.
   - **Alternative**: Use `gseapy`, `gprofiler-official`, or `decoupler`.

5. **Projection** (`projection.R`)
   - **Reason**: Requires R-specific reference dataset handling.
   - **Alternative**: Future work or use `scvi-tools` for reference mapping.

6. **Pseudobulk DGE** (`pseudobulk_DGE.R`)
   - **Reason**: Wrapper around R statistics packages.
   - **Alternative**: Use `scanpy.tl.rank_genes_groups()`, `pydeseq2`, or call R via `rpy2`.

7. **Marker detection helpers** (`marker_detection.R`)
   - **Reason**: High-level R wrappers.
   - **Alternative**: `an.compute_feature_specificity()` + post-processing.

8. **Alignment** (`alignment.R`)
   - **Reason**: Multi-dataset alignment utilities specific to R workflows.
   - **Alternative**: Use scanpy integration tools or scvi-tools.

9. **Filter ACE** (`filter_ace.R`)
   - **Reason**: ACTIONetExperiment-specific filtering.
   - **Alternative**: Standard AnnData filtering: `adata[adata.obs['column'] > threshold, :]`.

10. **Autocorrelation statistics** (Moran's I, Geary's C)
    - **Reason**: Low usage; available via squidpy for spatial data.
    - **Alternative**: `squidpy.gr.spatial_autocorr()`.

13. **Maximum-weight matching (MWM)**
    - **Reason**: Utility for batch alignment (omitted feature).
    - **Alternative**: `scipy.optimize.linear_sum_assignment()`.

14. **XICOR correlation**
    - **Reason**: Specialized rank-based correlation; niche use case.
    - **Alternative**: `scipy.stats.spearmanr()` or pandas correlation methods.

### Implemented Core Modules

✅ **Action decomposition**: All archetypal analysis functions  
✅ **Network construction**: Full graph building pipeline  
✅ **Network diffusion**: Smoothing and propagation  
✅ **Feature specificity**: Marker gene identification  
✅ **SVD/Kernel reduction**: Dimensionality reduction (in-memory and backed/out-of-core)  
✅ **Visualization layouts**: UMAP/t-SNE via C++ backend  
✅ **Matrix operations**: Aggregation, normalization, transforms  
✅ **Batch correction**: Orthogonalization-based batch effect and basal expression correction  
✅ **Imputation**: Network diffusion and archetype-based gene expression imputation  
✅ **Clustering**: Leiden clustering via igraph  
✅ **Annotation**: Marker detection and cell/cluster annotation  
✅ **Preprocessing**: Filtering, normalization, backed decompression  
✅ **Plotting**: UMAP, feature expression overlays, QC violin plots (lets-plot, matplotlib, Plotly)  
✅ **Pipeline**: End-to-end `run_actionet()` orchestration

## License

MIT

## Links

- **C++ Backend**: https://github.com/KellisLab/libactionet
- **R Package**: https://github.com/KellisLab/actionet-r
- **R Data Container**: https://github.com/shmohammadi86/ACTIONetExperiment
- **AnnData**: https://anndata.readthedocs.io
- **scanpy**: https://scanpy.readthedocs.io

## Plotting (preview)

UMAP plots use `lets-plot` for static rendering and Plotly WebGL for interactive views. Install plotting extras first.

```bash
pip install -e ".[plotting]"
```

```python
import actionet as act
from lets_plot import LetsPlot

# Prefer static notebook rendering for lets-plot UMAPs.
LetsPlot.setup_html(no_js=True)

# adata.obsm["X_umap"] must exist
p_static = act.plot_umap(adata, color="cluster")
p_png = p_static.to_png()
fig_raster = act.plot_umap_raster(adata, color="cluster")
fig = act.plot_umap_interactive(adata, color="gene1")

# Feature expression overlays
plots = act.plot_feature_expression(
    adata,
    features=["GeneA", "GeneB"],
    features_use=None,
    alpha=0,
    layer="logcounts",
)

plots_raster = act.plot_feature_expression_raster(
    adata,
    features=["GeneA", "GeneB"],
    alpha=0,
    layer="logcounts",
)
```

`plot_umap()` now disables lets-plot sampling and tooltips by default for fidelity-first static rendering. For very large notebook outputs, prefer `PlotSpec.to_png()` / `to_pdf()` first; move to `plot_umap_raster()` when full lets-plot specs become too heavy.

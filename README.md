# ACTIONet (Python)

ACTIONet is a toolkit for single-cell analysis built on archetypal analysis. It decomposes cells
into archetypes, cell states of which every cell is a mixture, at several resolutions at once,
and builds a network of cells from them for markers, annotation, imputation and batch
correction. This package is the Python front-end: it works on AnnData objects and computes in the
C++ core [`libactionet`](https://github.com/KellisLab/libactionet).

**Documentation:** <https://kellislab.github.io/actionet-python/>

## Features

- Multiresolution archetypal analysis (ACTION), cell networks and their layouts.
- Marker genes, cell and cluster annotation, network diffusion and imputation.
- Batch correction by orthogonalization, and guide calling for Perturb-seq.
- Works on `AnnData` in memory, or backed on `.h5ad` files larger than memory.
- Multithreaded C++ (OpenMP) on Linux and macOS.

## Installation

actionet is built from source. It needs Python 3.12 or newer, a C++17 compiler, CMake 3.19 or
newer, BLAS/LAPACK, the HDF5 C library and OpenMP. On macOS: `brew install cmake libomp hdf5`.
On Debian or Ubuntu:
`sudo apt-get install build-essential cmake python3-dev libopenblas-dev libhdf5-dev`.

```bash
git clone --recurse-submodules https://github.com/KellisLab/actionet-python.git
cd actionet-python
pip install .                # or ".[plotting]" for the plotting functions
```

Do not `pip install actionet` from PyPI: that name belongs to an earlier, separate package. See
[Installation](https://kellislab.github.io/actionet-python/installation/) for conda and HPC
setups, MKL, optimized builds and troubleshooting.

## Quick start

```python
import anndata as ad
import actionet as an

adata = ad.read_h5ad("counts.h5ad")   # raw counts, cells x genes
an.normalize_anndata(adata)           # library size and log1p
an.reduce_kernel(adata)               # obsm["action"]
an.run_actionet(adata)                # archetypes, network, layouts
markers = an.find_markers(adata, labels="assigned_archetype")
an.plot_umap(adata)                   # needs the plotting extra
```

The [Quick start](https://kellislab.github.io/actionet-python/quickstart/) runs each step on its
own and lists where the results are stored.

## Reporting problems

Open an issue at <https://github.com/KellisLab/actionet-python/issues> and include the output of:

```bash
python -c "import actionet; actionet.build_info(print_=True)"
```

## Development

```bash
pip install -e ".[dev]"
python -m pytest tests -m "not benchmark"   # tests
black src/actionet tests                     # formatting
ruff check src/actionet tests                # linting
```

The docs site is built from the sources, without building the package (pip 25.1 or newer).
Docstrings follow [`context/DOCSTRING_STYLE.md`](context/DOCSTRING_STYLE.md).

```bash
pip install --group docs
mkdocs serve                 # http://127.0.0.1:8000; CI runs `mkdocs build --strict`
```

## License and related repositories

MIT ([LICENSE](LICENSE)). The compiled extension includes third-party code under its own
licenses: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The C++ core is
[`libactionet`](https://github.com/KellisLab/libactionet); the R front-end is
[`actionet-r`](https://github.com/KellisLab/actionet-r).

If you use ACTIONet, please cite:

- Mohammadi S, Davila-Velderrain J, Kellis M. A multiresolution framework to characterize
  single-cell state landscapes. *Nature Communications* 11, 5399 (2020).
  [doi:10.1038/s41467-020-18416-6](https://doi.org/10.1038/s41467-020-18416-6)
- Mohammadi S, Ravindra V, Gleich DF, Grama A. A geometric approach to characterize the
  functional identity of single cells. *Nature Communications* 9, 1516 (2018).
  [doi:10.1038/s41467-018-03933-2](https://doi.org/10.1038/s41467-018-03933-2)

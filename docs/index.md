# ACTIONet (Python)

ACTIONet is a toolkit for single-cell analysis built on archetypal analysis. It reduces an
expression matrix, decomposes the cells into archetypes, cell states of which every cell is a
mixture, at several resolutions at once (ACTION), and builds a network of cells from their
archetype footprints. The archetypes, the network and its layouts are the basis for marker genes,
annotation, imputation and batch correction. This package is the Python front-end: it works on
[AnnData](https://anndata.readthedocs.io/) objects, computes in the C++ core
[`libactionet`](https://github.com/KellisLab/libactionet) on all CPU cores, and can work on
`.h5ad` files that do not fit in memory.

## Get started

- [Installation](installation.md): requirements, system packages and build options.
- [Quick start](quickstart.md): a first analysis, step by step and in one call.

## Guides

- [Backed mode](guides/backed_mode.md): working on `.h5ad` files opened with `backed="r+"`.
- [Batch correction](guides/batch_correction.md): choosing a correction for your batches.
- [Guide calling](guides/guide_calling.md): assigning guides to cells from a cells x guides
  count matrix (Perturb-seq).

## Reference

- [API reference](api/index.md): every public function and class.
- [Architecture](architecture.md): how the Python package, the bindings and the C++ core fit
  together.
- Benchmarks: [SVD algorithms](svd_algorithm_benchmark.md) and
  [batch correction](batch_correction_benchmark.md).

The C++ core and the R package, [`actionet-r`](https://github.com/KellisLab/actionet-r), are
documented in their own repositories.

## Citation

If you use ACTIONet, please cite:

- Mohammadi S, Davila-Velderrain J, Kellis M. A multiresolution framework to characterize
  single-cell state landscapes. *Nature Communications* 11, 5399 (2020).
  [doi:10.1038/s41467-020-18416-6](https://doi.org/10.1038/s41467-020-18416-6)
- Mohammadi S, Ravindra V, Gleich DF, Grama A. A geometric approach to characterize the
  functional identity of single cells. *Nature Communications* 9, 1516 (2018).
  [doi:10.1038/s41467-018-03933-2](https://doi.org/10.1038/s41467-018-03933-2)

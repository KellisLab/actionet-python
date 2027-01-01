## Primary
* Finalize batch correction defaults.
* Consolidate plotting paths with render backend (lets_plot or matplotlib)
* NaN and Inf support for _anndata_io
* Recreate LazyTransform from uns
* Numerical precision inconsistency
  * Mix of float32 and float64 (mainly in operator, sometimes in-mem) causes drift within and across modes
  * C++ uses 64-bit, R/Rcpp does also — always consistent
* Fix R/Python result parity
* Reorganize and consolidate code
  * Audit for dead functions
* Interactive cell selector
* UMAP points have no stroke
* `compute_archetype_feature_specificity()`: `key_added` > `key_prefix`
* Make archetype specificity and network centrality optional in `run_actionet()`
* Split _backed_persist.py 
* [Deferred] Simplify anndata 0.13 backed compatibility patch once `anndata>=0.13` is the floor
  * `src/actionet/io/object_writer.py` and the `_real_layer_keys` helper skip the `None` key of
    `adata.layers.keys()` (anndata 0.13 aliases `.X` as `layers[None]`).
  * `reattach` in `src/actionet/io/backed_adapter.py` uses `adata._layers` and the other private dicts, because
    anndata 0.12 checks every value on access, which fails for a handle into a closed file.
## Secondary
* Consolidate normalization code-paths
* Add network centrality to run_actionet?
* Lazy transform in-memory?
* Allow changes to lazy transform params
  * Force recompute of attributes
* compute_transparency() use scale()
* Explore more accurate and faster log approximations for JSD and lazy transform
* Combine plot_umap* paths with `raster=bool`
* Python `compute_feature_specificity()` in-mem is still garbage (maybe not?)


## From the docs cleanup
Fixed on branch `core-cleanup/docs-findings`, except for what is listed here. Minor open items are in
`plans/DOCS_CLEANUP_FINDINGS.md` (those without a mark); the layout items are in
`plans/core_cleanup/PL_umap_layout.md`.
* After PL is merged
  * `compute_node_colors` fails on `csr_array`: `sp.issparse` instead of `isinstance(obj, sp.spmatrix)`.
  * About 790 ruff findings in `src/actionet` (mostly `Optional`/`Union` and import order):
    `ruff check --fix` in one commit, listed in `.git-blame-ignore-revs`.
* `annotate_archetypes(labels=...)` with missing labels: `TypeError`, or NaN as a category.
* PerturbseqPipeline: `plans/PERTURBSEQ_PIPELINE_UPDATES.md`
* Docs, deferred by the user
  * `CHANGELOG.md`: the entries wait in `context/MAINTAINER_NOTES.md`, "For the future changelog".
  * Guides and tutorials: `docs/guides/backed_mode.md` is long and keeps timings of one machine;
    `docs/architecture.md` and the benchmark pages were not reviewed.
  * Publish the R mapping (`context/MAINTAINER_NOTES.md`, "R front-end") once the port is complete.
  * The PyPI name `actionet` belongs to the earlier ACTIONet 0.4.1.
  * First deploy of the docs site: enable GitHub Pages on the `gh-pages` branch
    (`.github/workflows/docs.yml`).

## Done
* Findings of the docs cleanup: errors, early checks, `verbose`, parameter names, labels, annotation,
  storage-independent normalization, subsets, memory of the lazy QC (2026-12-31)
* Docstrings rewritten from the code, with a style guide (`context/DOCSTRING_STYLE.md`) that
  `mkdocs build --strict` enforces; maintainer content moved to `context/MAINTAINER_NOTES.md`
* Documentation audit: docs site, installation, quick start, README (docs cleanup, 2026-12-31)
* ARMA_DONT_USE_WRAPPER multiple redefinition
* Parallel specificity bug (fixed???)
* Standardize key args
* Test impute features
* Implement plotFeatures
* Test backed SVD
* MatrixSource supports layers, but layers can't be backed.
  * Added validation logic
* Add pseudocount to `normalize_anndata()`
* `compute_feature_specificity` backed/in-mem parity
* Fix memory usage in `compute_network_diffusion()` (in-memory)
* Speed up plot/impute features
  * I/O bound. Probably as good as it's gonna get
* Add run_lpa/propagate_labels
* Decouple archetype specificity from run_actionet
  * Compute specificity on the fly for `impute_from_archetypes()`
* Decouple compute_network_diffusion from anndata
* Add 3D to plotly
* Optionally omit C_* and specificity matrices to reduce object size
* Document everything (OpenMP hard requirement, README overhaul, context files updated)
* annotate_cells enrichment → DataFrame
* Fixed violin/boxplot alignment
* Delete PRIMME sources, headers, vendored tree, CMake wiring, `ALG_PRIMME`, and remaining test/wrapper references (see `context/DECISIONS.md` "SVD algorithm strategy").
* Delete Feng SVD C++ sources (`svd_feng.{cpp,hpp}`), the `ALG_FENG` enum, and Feng switch cases in `runSVD`/`runSVD_Operator`. A reminder to patch the standalone `actionet-r` package is tracked in `src/libactionet/TODO.md`.

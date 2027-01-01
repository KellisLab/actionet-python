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
Open items of `plans/DOCS_CLEANUP_FINDINGS.md` (details and file lines there). The six most important
bugs are fixed (marked **Fixed** there); the layout items are in `plans/core_cleanup/PL_umap_layout.md`.
* Decisions for the user
  * `run_label_propagation`: which values mean "unlabeled" (NaN, `None`, a category?). NaN is a label of
    its own today and spreads; the core takes `-1`.
  * Errors: raise `ValueError` for bad input everywhere. Today some come from C++ as `RuntimeError`
    (`build_network` options, a shape mismatch in `reduce_kernel_from_svd`, an all-zero matrix), and
    missing layers and columns are bare `KeyError`s.
  * Printing: the core prints for the specificity functions, the corrections and the layout without
    a `verbose`; `aggregate_anndata(min_count=...)` prints instead of warning.
  * Names: `layer_name` (filters) vs `layer`; `chunk_size` (QC) vs `backed_chunk_size`;
    `backed_write_chunk_size=None` accepted by some writers only; axis conventions of `matrix_sums`,
    `aggregate_anndata` and `aggregate_matrix`; `variance_floor` is a floor on sigma;
    `compute_archetype_feature_specificity` writes `{key}_feat_specificity_*`, `annotate_archetypes`
    reads `{specificity_key}_*`.
  * `find_markers` always recomputes specificity; it could read what `compute_feature_specificity` wrote.
  * `obs["assigned_archetype"]` is int32, so plots need `color_type="categorical"`.
  * `local_pagerank` takes each cell's largest score over all groups (as R does), not its own group's.
* Bugs
  * `annotate_archetypes` marker mode reads `obsm["archetype_footprint"]` and ignores `archetype_slot`.
  * `annotate_cells`: signed markers (`"CD8A-"`) are looked up literally; sets with one matching gene
    score 0, and all-zero scores pick the first cell type.
  * `aggregate_*`: NaN group labels raise under pandas 3; several `by` columns joined with `"_"` can
    merge groups.
  * `cluster_network` reads only the upper triangle: an asymmetric network loses edges.
  * `normalize_anndata`: `dtype_out="float16"` writes a backed file that AnnData cannot read;
    `log_base=1` gives inf; with `pseudocount != 1`, sparse and dense results differ.
  * Backed views and read-only files are found only after the computation (`run_action`,
    `run_label_propagation`, the specificity functions, `run_actionet`); `set_auto_persist(view)` and
    `materialize_backed(non_view, filename)` do nothing silently; `create_lazy_transform` accepts a view.
  * `checkpoint_backed(validate=True)` warns that `None` in `uns` is skipped; AnnData stores it.
  * Inputs that fail: feature names as a numpy array (`get_feature_abundance`, `plot_qc_violin`),
    several arrays in `keys` (`plot_qc_violin*`), `csr_array` (`compute_node_colors`), sparse
    `obsm`/`scores` (`build_network`, `compute_network_diffusion`).
  * Subsets: empty selections and `output_file` behave differently in `subset_anndata` and
    `apply_filter`.
  * QC with a lazy transform makes each block dense (about 2.2 GB at 8192 x 33k genes).
  * Guide calling: `n_threads` does not reach the in-memory call step; `fit_guides_gmm` errors name
    `guide_call_gmm`; passing one threshold copies it to the other.
  * `correct_batch_effect(groups="auto")` writes the group labels before the solve, and they stay if it
    fails.
  * `compute_network_diffusion(approx=False)` ignores `tol`.
  * `import_anndata_generic` without headers gives integer columns that `write_h5ad` refuses.
* Cleanup
  * `LazyTransform` validation attributes should be private; `open_backed_operator_for`'s `source` is
    internal. Error messages of the lazy transform name old parameters.
  * Warning `stacklevel`s point inside actionet (`reduce_kernel_from_svd`, `_encode_markers`,
    `HDF5RuntimeWarning`).
  * A missing layer in `open_backed_operator_for` prints HDF5's full error stack.
  * Annotations that the docs show wrongly: `compute_archetype_centrality(assignments: np.ndarray)`
    also takes a column name; `create_lazy_transform` returns the string `"LazyTransform"`.
  * Unreachable igraph `ImportError` branch in `_leiden_membership`; an unprofessional comment at
    `annotation.py:403`.
  * Module docstrings of the subpackages still use Sphinx roles (they are not rendered).
  * About 780 ruff findings in `src/actionet`, nearly all older than the cleanup (mostly `Optional`/`Union` and
    import order); `ruff check --fix` would remove most.
* Docs, deferred by the user
  * `CHANGELOG.md`: the entries wait in `context/MAINTAINER_NOTES.md`, "For the future changelog".
  * Guides and tutorials: `docs/guides/backed_mode.md` is long and keeps timings of one machine;
    `docs/architecture.md` and the benchmark pages were not reviewed.
  * Publish the R mapping (`context/MAINTAINER_NOTES.md`, "R front-end") once the port is complete.
  * The PyPI name `actionet` belongs to the earlier ACTIONet 0.4.1.
  * First deploy of the docs site: enable GitHub Pages on the `gh-pages` branch
    (`.github/workflows/docs.yml`).

## Done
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

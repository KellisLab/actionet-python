# Maintainer notes

Knowledge for authors and maintainers that does not belong in user docstrings
(`context/DOCSTRING_STYLE.md`). Decisions and their reasons are in `context/DECISIONS.md`; a detail of
one function is a comment in its body. This file holds the rest: details shared by several
functions, private switches, the R front-end, and behavior changes for a future changelog.

## Documentation builds

The Docs workflow runs `mkdocs build --strict` and saves the built site as the `docs-site`
Actions artifact, downloadable from the workflow run's summary. GitHub Pages is not enabled.
Generated HTML is not committed to a branch: the former `mkdocs gh-deploy` step created a
`github-actions[bot]` commit on `gh-pages` on 2027-01-02, which added bot attribution to the
repository. That generated branch was backed up and removed.

## Private switches

Environment variables that users are not told about.

- `ACTIONET_BACKED_IO_ENGINE=auto|native|python` is the one-release rollback switch of backed
  transfers (`context/DECISIONS.md`, "Native H5AD backed-I/O boundary"). An empty value is
  rejected.
  - `auto` (default) uses the native engine for supported matrices and falls back to the Python
    engine before anything is written when capability inspection rejects a matrix. The first
    fallback for a matrix is a warning of the logger `actionet.io.native_h5ad`, for example for
    an LZF-compressed matrix when h5py and actionet load different HDF5 libraries.
  - `native` requires native support for every backed matrix; a CI leg runs the suite with it.
  - `python` is the earlier Python/SciPy path. There `backed_write_chunk_size` of the rewrites
    (`checkpoint_backed`, `materialize_backed`, `subset_backed_inplace`, `subset_anndata`,
    `filter_anndata`, `normalize_anndata`, `decompress_backed_storage`) is the coupled read/write
    row stride; the native engine uses it as a row ceiling under a 128 MiB buffer.
  - It also decides how `compute_filter_masks` and `filter_anndata` read a backed sparse matrix
    for their statistics: with `python`, by row chunks and without a copy kept in memory.
  - An error after a native transfer has begun aborts the rewrite; it is never retried with the
    Python engine.
- `ACTIONET_H5AD_DEEP_VALIDATE=1` also loads a new file with AnnData before it replaces the old
  one, for debugging.
- Rewrite profiling (`tests/core_cleanup/profile_backed_subset.py`) reports the final `fsync` as
  `transaction_commit` with `temp_fsync_s`. The size of the HDF5 file is not a progress indicator
  for contiguous datasets.
- `tests/benchmark_backed_write_chunks.py` compares write chunk sizes on one file system (wall
  time, peak RSS, process I/O for repacking, decompression, subsetting, normalization and the
  decompression of a solve). Its speedup gate is opt-in and not run in CI, because file system
  speed depends on the hardware:

  ```bash
  python tests/benchmark_backed_write_chunks.py data/example.h5ad \
    --chunk-sizes 4096 32768 --min-repack-speedup 2.0
  ```

## Backed I/O

- **Native transfers.** `libactionet` inspects, validates, selects and copies backed dense, CSR
  and CSC matrices with version-checked H5AD encodings; AnnData owns the container and the
  metadata codec and is not the bulk reader. Transfers keep the orientation, exact values and
  dtypes, ordered or repeated selectors, and compatible chunks and filters; a repack can ask for
  uncompressed output. A transfer reads at most `backed_write_chunk_size` rows and at most
  128 MiB at a time, merges nearby sparse ranges, and chooses between reading selected ranges and
  a bounded sequential scan.
- **One rewrite transaction.** Subset, materialization, repack, decompression, normalization and
  persistence go through `actionet.io.rewrite.run_rewrite`: a temporary file in the same
  directory, validated by metadata and synced before it replaces the original atomically. Work in
  place also checks the inode, size and modification time of the source just before the commit
  (`context/DECISIONS.md`, "A rewrite stores the object as it is in memory").
- **Locks.** Native read-only opens use HDF5's default file locking, like h5py, and retry once with
  locking disabled. actionet honors `HDF5_USE_FILE_LOCKING` and never sets it; `TRUE` or
  `BEST_EFFORT` makes the retry lock as well. A file that is locked because AnnData holds it open
  (some network file systems) is read again after that handle was closed, and the handle is
  opened again afterwards (`context/DECISIONS.md`, "HDF5 version floor and file-locking policy").
- The corrections take neither `backed_write_chunk_size` nor `backed_target_chunk_mb`;
  decompression copies 16384 rows at a time.
- **Lock retries differ.** An operator open tries `retry_attempts=3` times with AnnData's handle
  released throughout (waits 0.25 s, 0.5 s). A native read inside a rewrite
  (`native_h5ad.read_natively`) tries once with the handle, then up to 3 times without it (waits
  0.25, 0.5, 0.75 s), checking the source fingerprint before each. The docs say "tried several
  times".

## Numerics and solvers

- Sparse matrices may have more than 2^31 - 1 stored values (64-bit sparse indices,
  `ARMA_64BIT_WORD`); each dimension must fit `INT_MAX`.
- Progress of the core is printed only if `ExecutionPolicy::verbose` is set (the corrections:
  the `verbose` argument of `orthogonalize`). Overloads with a thread count, which R uses, print.
- Warnings go through `actionet._warnings.warn`, which names the line outside the package.
- `svd_backend_requested` and `svd_backend_resolved` in the parameter records and in the full
  result of `run_svd` are placeholders for GPU dispatch; both are always `"cpu"`.

## GPU

Not implemented. `environment-gpu.yml` (CUDA 12.2 with GCC 12) is kept for a future attempt and
builds the CPU version today. Plans: `plans/GPU_INTEGRATION.md`,
`plans/GPU_BACKED_SVD_AGENT_LAUNCHPAD.md`, `src/libactionet/plans/GPU_BACKEND_PLAN.md`.

## Parameter records in `uns`

The docstrings name only the fields of a record that users read. The full record of
`reduce_kernel`, `uns[f"{key_added}_reduction_params"]` (the corrections add their own fields;
see `context/DECISIONS.md`, "Parameter records in `uns`"):

- `sigma`: the singular values, one per component.
- `n_components`: as requested; `n_components_resolved`: as computed.
- `layer`: the layer, `None` for `X`.
- `svd_algorithm`: the solver used, `0` for Lanczos and `1` for Halko, `None` with
  `precomputed_svd`; `svd_algorithm_name`: `"lanczos"`, `"halko"` or `"none"`.
- `svd_backend_requested`, `svd_backend_resolved`: always `"cpu"`, a placeholder for GPU dispatch.
- `used_precomputed_svd`: whether `precomputed_svd` was given.
- `operator_mode`: whether the matrix was read from the backed file; `False` for a layer.
- `max_iter`, `seed`: as given; `svd_converged`, `svd_n_restarts`, `svd_n_matvec`: the solver's
  diagnostics. Absent with `precomputed_svd`.
- `lazy_logcounts`: whether `lazy_transform` was given; the keys that start with `lazy_` record
  its parameters.

The corrections add `batch_key`, `original_reduction`, `n_components_resolved`,
`correction_rank` and, for within-group designs, `grouped_design`: `groups` (the column name,
`"auto"`, `"array"` or `"none"`), `strata_key` (a str, or a list if more than one), `depth` (the
name, `"array"` or `None`), `max_batch_frac`, `decorrelate_from_reduction`, `merged_groups`,
`n_groups`, `n_batches`, `design_columns`, and `batch_confounding` (only with more than one
cluster). `correct_basal_expression` adds `basal_genes`, `n_basal_genes_requested` (after
de-duplication) and `n_basal_genes_matched`.

The record of `layout_network`, `uns[f"{key_added}_params"]` (with the resolved `key_added`):
`network_key`, `initial_coords` (`"svd"`, the `obsm` key, or `"array"`), and the arguments as
given: `method`, `n_components`, `spread`, `min_dist`, `n_epochs`, `learning_rate`,
`repulsion_strength`, `negative_sample_rate`, `batch`, `a`, `b`, `opt_method`, `alpha`, `beta1`,
`beta2`, `eps`, `seed`. Then the values the layout used: `resolved_n_epochs`, `resolved_alpha`,
`resolved_a` and `resolved_b` (not for `largevis`), and `resolved_opt_method`, the optimizer that
ran (`"adam"` in batch mode, `"sgd"` with `batch=False`); `opt_method` stays as given.

The record of `run_action`, `uns["action_params"]`: `k_min`, `k_max` (as given, `-1` included),
`k_max_effective` (the value used), `max_iter`, `tolerance`, `specificity_threshold`,
`min_observations`, `prenormalize`, `reduction_key`, `n_stacked`, `n_merged`.

## R front-end

The R package [`actionet-r`](https://github.com/KellisLab/actionet-r) is the reference for many
behaviors (`context/AGENT_PLAYBOOK.md`, "Parity with R front-end"). The tables below moved here
from the README. Names were checked against `actionet-r` at `bfaf1e8` (2026-08-01): R names are
exports of its `NAMESPACE` unless marked internal.

**To do:** when the Python port covers the R package, promote the function mapping and the
container table to a public docs page for users coming from R. Until then they stay here, because
the port is incomplete.

### Function mapping

| R (`actionet-r`) | Python (`actionet`) |
| --- | --- |
| `normalize.ace()` | `normalize_anndata()` |
| `filterActionet()` | `filter_anndata()` |
| `reduceKernel()` | `reduce_kernel()` |
| `smoothKernel()` | `smooth_kernel()` |
| `runSVD()` | `run_svd()` |
| `runACTION()` | `run_action()` |
| `mergeArchetypes()` | `merge_archetypes()` |
| `runACTIONet()` | `run_actionet()` |
| `buildNetwork()` | `build_network()` |
| `networkDiffusion()` | `compute_network_diffusion()` |
| `networkCentrality()` | `compute_network_centrality()` |
| `propagateLabels()` | `run_label_propagation()` |
| `clusterNetwork()` | `cluster_network()` |
| `layoutNetwork()` | `layout_network()` |
| `computeNodeColors()` | `compute_node_colors()` |
| `computeFeatureSpecificity()` | `compute_feature_specificity()` |
| `archetypeFeatureSpecificity()` | `compute_archetype_feature_specificity()` |
| `findMarkers()` | `find_markers()` |
| `annotateCells()` | `annotate_cells()` |
| `annotateClusters()` | `annotate_clusters()` |
| `annotateArchetypes()` | `annotate_archetypes()` |
| `imputeFeatures()` | `impute_features()` |
| `correctBatchEffect()` | `correct_batch_effect()` |
| `C_orthogonalizeBasal()` (internal) | `correct_basal_expression()` |
| `aggregateMatrix()` | `aggregate_matrix()` |
| `getFeatureAbundance()` | `get_feature_abundance()` |
| `plotFeatureDist()` | `plot_qc_violin()` |
| `plotMitoDist()` | `plot_mito_violin()` |
| `C_runSPA()` (internal) | `run_spa()` |
| `C_runSimplexRegression()` (internal) | `run_simplex_regression()` |

The README's earlier table used older R names (`reduce`, `computeNetworkDiffusion`,
`compute_archetype_feature_specificity`, `orthogonalizeBatchEffect`, `orthogonalizeBasal`,
`run_SPA`, `run_simplex_regression`, `run_label_propagation`); none of them is exported now.

### Data containers

`actionet-r` works on anndataR `AnnData` objects through accessor functions
(`R/utils_anndata_adapter.R`); `ACTIONetExperiment` (ACE, deprecated) is only a suggested
dependency. The accessors map to AnnData slots:

| R accessor | Python (AnnData) |
| --- | --- |
| `colMaps(adata)` | `adata.obsm` |
| `colNets(adata)` | `adata.obsp` |
| `rowMaps(adata)` | `adata.varm` |
| `metadata(ace)` (ACE) | `adata.obs` |
| `assays(ace)$counts` (ACE) | `adata.X` or `adata.layers["counts"]` |
| `assays(ace)$logcounts` (ACE) | `adata.layers["logcounts"]` |
| `colMaps(ace)$ACTION` (ACE) | `adata.obsm["action"]` |
| `colMaps(ace)$H_stacked` | `adata.obsm["H_stacked"]` |
| `colNets(ace)$ACTIONet` (ACE) | `adata.obsp["actionet"]` |
| `metadata(ace)$assigned_archetype` (ACE) | `adata.obs["assigned_archetype"]` |
| `rowMaps(ace)$specificity` (ACE) | `adata.varm["specificity_upper"]` |

`import_anndata_generic` ports `import.se.generic` of `spineda-utils` (`R/misc_sc_functions.R`),
not an `actionet-r` export. Python drops `aggr` and `as_Csparse`, puts the counts in `X` (R: the
assay `counts`), makes names unique, and filters only if `prefil_params` is given (R calls
`filter.ace` with its defaults).

`normalize.ace()` scales to the median library size (`scale_param = median`), uses log2, computes
library sizes as sums of absolute values and transforms only nonzero values, dense included.
`normalize_anndata()` uses `target_sum=1e4`, the natural log, plain sums, and transforms the zeros
of a dense matrix.

`filterActionet` counts `X > 0`; `filter_anndata` counts stored entries (explicit zeros too). With
`return_fil_ace=FALSE` R returns only the removed names, 1-based, as `cols_filtered` and
`rows_filtered`; Python returns all of them with a mask, 0-based, as `fil_vars` and `fil_obs`. R
and Python call the parameter `layer`.

`_data/mito_features.csv` is `actionet-r`'s `mito_human_mouse_biomart_240924` (`R/sysdata.rda`,
used by `.get_mito_feats()`). R's `getFeatureAbundance` treats a list that covers every feature as
`"all"`; Python does not. R's `plotFeatureDist` stops when `log_trans` is used with a metric other
than counts; Python allows it. `plot_mito_violin` defaults to `metric="fraction"`, R's
`plotMitoDist` to `"counts"`.

`scale` differs from R's `base::scale`: with `center=FALSE` R divides by the root mean square,
Python by the standard deviation; R skips `NA` (`na.rm`), while in Python a NaN makes its column
NaN; R returns NaN for a constant column, Python divides by 1; R attaches the `scaled:center` and
`scaled:scale` attributes.

`cluster_network` follows `clusterNetwork()`: Leiden (igraph) on the stored network; clusters
smaller than `min_size` become 0 and the rest are numbered by decreasing size. Python adds `beta`
(R fixes 0.01), `random_state` and the `uns[f"{key_added}_params"]` record. R's
`networkCentrality` requires `label_attr` for plain `"pagerank"`; Python does not.
`"local_pagerank"` gives a cell the score of its own group; R takes the largest score over all
groups, which for a cell between groups can be that of another group.

`runACTIONet()` ends with `archetypeFeatureSpecificity` on `archetype_footprint` (layer
`logcounts`); `run_actionet()` does not (`compute_archetype_feature_specificity` reads
`archetype_footprint` by default). R halves `layout_epochs` as a float and requires a third column
of the footprints for the 3D start; Python uses `max(1, n // 2)` and, for a start with two
columns, a third one of seeded N(0, 1e-4) noise. R passes explicit HNSW values
(16/200/200); Python resolves `None` in the core, which differs only for `knn` (400/500 at
`k=100`). Python adds `layout_init_key`, `network_deterministic`, `verbose` and `inplace`.

Known divergence: `normalize.ace()` writes a `logcounts` layer and `runACTIONet()` reads
`layer = "logcounts"` by default; `normalize_anndata()` replaces `X` unless `layer_added` is
given, and `run_actionet()` starts from an existing reduction. The R package also stores the
archetype matrices sparse; Python stores them dense.

### R features not in Python

From the README's former "Omissions report", with the reason given there and the suggested
alternative. Files are under `actionet-r/R/`; those under `_old_R/` are no longer in the R
package's code either.

| R component | Reason | Alternative in Python |
| --- | --- | --- |
| Visualization helpers (`plots.R`, `r_visualization.R`, `utils_plotting_*.R`) | Python has mature plotting | `scanpy.pl`, and actionet's own `plot_*` functions |
| Data I/O (`data.R`) | AnnData has native I/O | `anndata.read_h5ad`, `scanpy.read_*` |
| Parallel backend (`utils_parallel.R`) | C++ threads through OpenMP instead | `n_threads` parameters |
| Enrichment (`enrichment.R`, `assess.*`) | Dedicated Python packages | `gseapy`, `gprofiler-official`, `decoupler` |
| Projection (`_old_R/projection.R`; `projectArchs` in `annotation.R`) | Needs R reference handling | Future work, or `scvi-tools` |
| Pseudobulk DGE (`pseudobulk_DGE.R`) | Wraps R statistics packages | `pydeseq2`, `scanpy.tl.rank_genes_groups`, `rpy2` |
| Marker helpers (`marker_detection.R`) | High-level R wrappers | `compute_feature_specificity` and post-processing |
| Alignment (`_old_R/alignment.R`) | R-specific multi-dataset alignment | scanpy integration tools, `scvi-tools` |
| `filterActionetByAttr` (`filter_ace.R`) | ACE-specific filtering | `adata[mask]`, `subset_anndata` |
| Autocorrelation (Moran's I, Geary's C; `networkAutocorrelation`) | Low use | `squidpy.gr.spatial_autocorr` |
| Maximum-weight matching (MWM) | Used by alignment only | `scipy.optimize.linear_sum_assignment` |
| XICOR correlation | Niche | `scipy.stats.spearmanr` |

Not in the former report, but exported by `actionet-r` and without a Python counterpart:
`correctBatchEffectFastMNN`, `normalize.multiBatchNorm`, `variance.adjusted.limma`,
`impute.genes.using.archetypes`, `impute.specific.genes.using.archetypes`, the
`annotate.*.using.*` helpers, `getMitoAbundance` (Python has
`get_mito_feats` and `get_feature_abundance`), `toAnnData` and `toACTIONetExperiment`.

### Implemented in Python

ACTION decomposition and archetype tools; network construction, diffusion, centrality, label
propagation and Leiden clustering (igraph); feature specificity and markers; SVD and kernel
reduction (in memory and backed); layouts (UMAP and related methods of the C++ core) and node
colors; matrix aggregation, normalization and scaling; batch and basal-expression correction;
imputation by network diffusion; cell, cluster and archetype annotation; filtering,
normalization and backed decompression; plotting (UMAP, feature expression, QC and
mitochondrial violins with lets-plot, matplotlib and Plotly); the `run_actionet` pipeline.
Python-only: backed (out-of-core) mode, lazy transforms, guide calling.

## For the future changelog

Behavior changes that users of earlier versions may notice. They move to `CHANGELOG.md` when it is
started.

- Reduction parameters are stored in `uns[f"{key}_reduction_params"]`, for example
  `uns["action_reduction_params"]`; the earlier name `uns[f"{key}_params"]` is still read.
  `uns["action_params"]` now holds the parameters of `run_action`.
- `backed_write_chunk_size=None` uses `16384`; it used to inherit `backed_chunk_size`.
- `actionet.io.__all__` lists only the public names; the others can still be imported by name.
- The modules `actionet/action/run_action.py` and `actionet/tools/scale.py` are now
  `_run_action.py` and `_scale.py`; `an.run_action` and `an.scale` are unchanged.
- `HDF5RuntimeWarning` points to the installation docs instead of a README section.
- Batch corrections solve the corrected matrix directly. Results differ from earlier versions,
  which updated the existing reduction and left removed batch directions in its last components,
  about one per batch.
- `plot_umap` draws every cell and shows no tooltips by default (`sampling="none"`,
  `tooltips="none"`).
- Integer cluster labels are compacted: specificity has one column per distinct non-negative
  label, in ascending order, and `annotate_clusters` returns those labels as `cluster_names`.
  Earlier versions had a column for every integer from 0 to the largest label.
- A `LazyTransform` checks the sums of its sampled cells on every use, not only the first: after
  `X` is normalized in place, the next use raises `ValueError` instead of applying the old scales.
- `apply_filter` on a backed object reads integer arrays as positions, as in memory (they were
  taken as a mask), and raises `ValueError` for a mask of the wrong length.
- `annotate_clusters` raises when the specificity results of `specificity_key` do not match the
  clusters, for integer labels as well (it named the columns 0..n-1). It still reads the layout of
  uncompacted integer labels, a column for every integer from 0 to the largest label.
- `aggregate_anndata` works on a backed sparse `X`, which it reads into memory.
- `guide_call_gmm(result_mode="auto")` reports `metadata["result_mode"] == "full"` when the result
  includes `"fits"`; it reported `"simple"` when it derived the thresholds.
- `plot_umap_interactive` with RGB colors draws one trace without a legend, instead of a trace and
  a legend entry per distinct color.
- Bad input raises `ValueError` everywhere. Missing layers and columns raised `KeyError` (also
  unknown names in `fixed_labels` and a missing key of an SVD result), and unknown options of
  `build_network`, arrays of the wrong shape and matrices of zeros raised `RuntimeError`.
- Functions that store results refuse a view of a backed object, and a backed object that was
  opened read-only, before they compute. With `set_auto_persist(adata, False)` a read-only object
  works as before.
- `set_auto_persist` and `create_lazy_transform` raise for a view of a backed object, and
  `materialize_backed(adata, filename)` raises if `adata` is not a view. They did nothing, or
  failed later.
- The specificity functions, `find_markers`, `annotate_clusters`, `annotate_archetypes` and the
  corrections have a `verbose` parameter. `aggregate_anndata(min_count=...)` warns about the groups
  it leaves out instead of printing them.
- Renamed parameters, without aliases: `layer_name` is `layer` (`filter_anndata`,
  `compute_filter_masks`); `chunk_size` is `backed_chunk_size` (`matrix_sums`,
  `get_feature_abundance`, the violin plots, `open_backed_operator_for`) and
  `backed_write_chunk_size` (`decompress_backed_storage`); `variance_floor` is `sigma_floor`
  (`fit_guides_gmm`, `guide_call_gmm`, also in `"fit_params"`), because it bounds the standard
  deviation. The C++ parameter is still `variance_floor`.
- `aggregate_matrix(dim=1)` is `axis=1` and `dim=2` is `axis=0`, the axis that is aggregated, as in
  `aggregate_anndata`. The default still aggregates columns.
- `annotate_archetypes(specificity_key=...)` takes the `key_added` of
  `compute_archetype_feature_specificity` (`"archetype"`, was `"archetype_feat_specificity"`).
- Every function with `backed_write_chunk_size` accepts `None`, which means `16384`.
- `run_label_propagation`: missing values and negative integers mark cells without a label. They
  spread nothing and can receive a label. NaN was a label of its own.
- `compute_network_centrality(algorithm="local_pagerank")` gives each cell the score of its own
  group, not the largest over all groups. On the test atlases 1-11% of the cells change.
- Plots with `color_type="auto"` give booleans, and integers with at most 100 distinct values, one
  color per value instead of a gradient.
- `find_markers(specificity_key=...)` reads stored specificity.
- `annotate_archetypes` with `markers` reads `archetype_slot`, which it ignored. Its default is now
  `None` (the footprint for `markers`, `H_merged` otherwise), which gives the same results.
- `annotate_cells`, `annotate_clusters` and `annotate_archetypes` give `None` where no cell type
  has evidence (every score is 0); they gave the first cell type. A cell type with one marker is
  scored. `"CD8A+"` means `"CD8A"`, and negative markers (`"CD8A-"`) are left out with a warning.
- `annotate_cells(method="actionet")` works on matrices with stored zeros; it failed with an
  internal error.
- `cluster_network` uses the larger weight of each pair of cells of an asymmetric network, with a
  warning. It used the upper triangle only.
- `compute_network_diffusion(approx=False)` stops at `tol`; it always ran `max_iter` steps.
- `aggregate_matrix` and `aggregate_anndata` raise for missing group labels under every pandas
  version (with pandas 2 they formed a group `"nan"`). NaN in a plain list of strings counts as
  missing in every function that takes labels. Combinations of several `by` columns with the same
  joined label are separate groups, with a number appended to the label and a warning.
- `normalize_anndata` keeps zeros at zero for every `pseudocount`. A dense matrix had
  `log(pseudocount)` there, and so had stored zeros of a sparse one. `log_base=1` and a `dtype_out`
  other than `float32` and `float64` raise.
- `subset_anndata`, `apply_filter` and `filter_anndata` raise `ValueError` if no cell or no gene is
  left; in memory, the last two returned an empty object. `apply_filter` raises `ValueError` instead
  of `IndexError` for a wrong selector in memory.
- `subset_anndata(inplace=True, output_file=...)` moves the object to the new file, as
  `apply_filter` does; it ignored `output_file` and rewrote the file of the object.
- QC functions with a lazy transform keep sparse blocks sparse.
- `guide_call_gmm` with one given threshold derives the other from the fit; it used the given one
  for both.
- Violin plots of several arrays return a dict with the keys `"values_0"`, ... or the name of the
  Series.
- `import_anndata_generic` without headers names the columns `"0"`, `"1"`, ... (str, not int).
- `open_backed_operator_for` has no `source` parameter, and the attributes that a `LazyTransform` uses
  to check its matrix (`source_shape`, `matrix_fingerprint`, `validation_row_indices`, ...) are
  private.
- `layout_network` writes `obsm[f"{method}_{n_components}d_{network_key}"]` by default
  (`"umap_2d_actionet"`), the key of `run_actionet` and the default `basis` of the plots; it wrote
  `obsm["X_umap"]`. Pass `key_added="X_umap"` for scanpy's plots. `compute_node_colors` writes
  `obsm["colors_actionet"]` by default, the key that `plot_umap` reads; it wrote
  `obsm[f"colors_{embedding_key}"]`, which `key_added=None` still gives.
- `layout_network` also writes its parameters, `uns[f"{key_added}_params"]`.
- `run_actionet` checks its layout arguments, `seed` and the coordinates of `layout_init_key`
  before its first step, so bad ones no longer leave the results of the earlier steps behind.
  `layout_network` checks its arguments before it computes its own start. `layout_method` is lowercased, and so are the keys it names.
- `run_actionet(layout_epochs=1)` gives the 3D layout 1 epoch; it gave it `0`, the automatic
  number (500 or 200).
- `compute_node_colors` takes sparse arrays (`csr_array`) and sparse coordinates in `obsm`.
  `layout_network(initial_coords=)` and `run_actionet(layout_init_key=)` take sparse coordinates too.
- `annotate_archetypes(labels=...)`: cells with a missing label or a negative integer count for no
  label. `None` raised `TypeError`, and NaN and negative integers were labels of their own.
- The UMAP layout is libactionet's own (`layoutUmap`); the uwot-based layout is removed. Layouts,
  and the node colors computed from them, differ from earlier versions. Batch mode (the default)
  gives the same layout for every number of threads.
- `layout_network` no longer takes `approx_pow`, `pcg_rand`, `rng_type`, `grain_size`, `ai` or `aj`,
  and passing one raises `TypeError`. `method="leopold"` and `"leopold2"` raise `ValueError`.
  `opt_method="sgd"` with `batch=True` raises `ValueError`; `batch=False` runs SGD in place.
- `layout_network` has no `engine` parameter and `run_actionet` no `layout_engine`; passing them
  raises `TypeError`. `build_info()` has no `"layout_engines"` entry.
- `run_actionet` runs 200 layout epochs in 2D and 100 in 3D (`layout_epochs=200`); it ran 100 and
  50. When its initial coordinates have only two columns, the third column of the 3D layout's
  start is seeded N(0, 1e-4) noise instead of zeros.
- `layout_network(verbose=False)` prints nothing; it printed "Optimization finished".
- `compute_node_colors` refuses a backed view or a read-only backed file (with auto-persist on)
  before it computes, with the message of the other functions; a read-only file got the colors in
  memory and then raised, and a view raised anndata's error after an `ImplicitModificationWarning`.
- `plot_feature_expression` and `plot_feature_expression_raster` always draw a gradient; integer
  values (such as counts with `method="none"`) were drawn as categories.
- `plot_umap_interactive` raises ValueError, not KeyError, when a `hover_text` column is not in
  `adata.obs`.
- `plot_qc_violin_raster` and `plot_mito_violin_raster` draw a line for a group whose values are all
  equal (they raised `numpy.linalg.LinAlgError`), and nothing for a group without finite values
  (they drew a line at a wrong height).
- `plot_qc_violin` and `plot_qc_violin_raster` raise ValueError, not TypeError, for `keys` given as
  a list of numbers; pass values as an array or Series.
- `find_markers`, `compute_feature_specificity` and `annotate_clusters`: in a nullable integer
  column or a categorical of integers, missing values and negative integers count for no group, and
  group names stay integers; `-1` was a group, and the names were floats (`-1.0, 0.0, ...`).
  `annotate_archetypes(labels=...)` keeps integer names for such columns too.
- `compute_network_centrality` (local algorithms) and `compute_archetype_centrality`: cells with a
  negative integer label get `0`, with the warning of missing labels, instead of forming a group.
- `find_markers` accepts `labels_use` with `specificity_key` and returns those columns of the stored
  scores; it raises ValueError for a `return_type` other than `"dataframe"` or `"dict"`, and checks
  `result` before it computes.
- The backed-view error of `find_markers`, `annotate_clusters` and `annotate_archetypes` names
  `compute_feature_specificity` or `compute_archetype_feature_specificity`, not a private function.
- `reduce_kernel_from_svd` names itself and `svd_result` in its warning and errors; they named
  `reduce_kernel` and `precomputed_svd`.
- An SVD that does not fit the matrix (`svd_result` of `reduce_kernel_from_svd`, `precomputed_svd`
  of `reduce_kernel`) raises a ValueError that names the argument and the expected shapes; it raised
  the core's message, naming `applyKernelPostSVD`, or a RuntimeError for 2-D singular values.
- `checkpoint_backed(validate=True)`: a failed check raises a `ValueError` subclass
  (`actionet.io.anndata_io.ValidationError`), so `except ValueError` catches it; it was a plain
  `Exception`.
- `normalize_anndata`: a `dtype_out` that is not a dtype (such as `"foo"`) raises ValueError, not
  TypeError.
- `estimate_batch_groups` and `build_batch_design` with `key_added` refuse a backed view or a
  read-only backed file with ValueError before they compute; they failed after kNN and Leiden, or
  after building the design.
- `correct_basal_expression` deletes `obs[f"{corrected_key}_groups"]` that a grouped
  `correct_batch_effect` left under the same key.
- `guide_call_gmm` checks `method`, and with `method="quantile"` `bg_quantile` and `fg_quantile`,
  before it fits, also when both thresholds are given (`method="bad"` with both thresholds passed);
  `threshold_scale` is checked before the input is opened.
- `anndata_to_matrix(transpose=True)` raises ValueError, not AttributeError, for the `X` of a backed
  object that is not a view.

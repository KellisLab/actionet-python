# Code findings of the docs cleanup

Found while the docstrings were rewritten from the code (branch `docs-cleanup`, 2026-12-31). None is
fixed: the cleanup changed only docstrings and comments. The docstrings describe the code as it
is, so fixing an item below may need a docstring update too.

Items marked **Fixed** or **Deferred** below were handled after the cleanup, one commit each, with
a regression test in `tests/`.

The second round (branch `core-cleanup/docs-findings`, 2026-12-31) handled the items of `TODO.md`,
"From the docs cleanup". Its tests are `tests/test_errors_and_messages.py`,
`test_warning_locations.py`, `test_parameter_names.py`, `test_label_semantics.py` and
`test_data_handling.py`; the decisions are in `context/DECISIONS.md`, "Public behavior after the docs
cleanup". Items below without a mark are open, and minor.

## Most important

- **Stale `LazyTransform` applied silently (correctness).** A transform used once, then `X`
  normalized in place (same shape, dtype and number of values): the next use applies the old row
  scales without an error (reproduced). The fingerprint holds only path, shape, dtype and nnz, and
  the sampled row sums are checked only on first use (`_validated`).
  **Fixed:** the sampled row sums are checked on every use (`_validated` is gone); test
  `tests/backed/test_lazy_transform_cache.py::test_lazy_transform_refuses_x_normalized_in_place_after_use`.
- **Default keys disagree.** `plot_umap*` and `plot_feature_expression*` default to
  `basis="umap_2d_actionet"` (written by `run_actionet`), while `layout_network` writes
  `obsm["X_umap"]`. `compute_node_colors` writes `colors_{embedding_key}`, while `plot_umap`'s
  `color_slot` reads `colors_actionet`. (PL rewrites `layout_network`.)
  **Fixed** on `dev-core-cleanup`, before PL (user decision, 2027-01-01: ACTIONet's names
  everywhere): `layout_network` writes `obsm[f"{method}_{n_components}d_{network_key}"]` by default
  (`"umap_2d_actionet"`; `"umap_3d_actionet"` with `n_components=3`), and `compute_node_colors`
  writes `"colors_actionet"` (`key_added=None` still gives `f"colors_{embedding_key}"`). The readers
  keep their defaults, which now match, the 3D fallback of `plot_umap_interactive` included; tests
  `tests/test_layout_network_uwot_options.py` (`test_layout_network_default_key_*`,
  `test_default_keys_*`) and `tests/test_node_colors.py::test_default_key_is_the_one_plot_umap_reads`.
- **`apply_filter` misreads integer arrays when backed**: `np.where(mask)` makes `[0, 1, 2]` keep rows
  1 and 2; in memory they are indexed. A too-short mask is accepted when backed.
  **Fixed:** when backed, integer arrays are positions, as in memory, and a mask of the wrong
  length or a position out of range raises `ValueError` (in memory anndata still raises
  `IndexError`); test `tests/test_subset_anndata.py::TestApplyFilterSelectors`.
- **`annotate_clusters` silently renames clusters** (`annotation.py:861-864`) when an integer
  clustering has another number of clusters than the specificity columns; the string case raises.
  **Fixed:** both cases raise `ValueError`, except integer labels whose results have a column for
  each integer from 0 to the largest label (the uncompacted layout, where those names are right);
  test `tests/test_annotate_clusters.py`.
- **`run_label_propagation` has no "unlabeled" value**: NaN becomes a label of its own and spreads.
  **Fixed:** missing values and negative integers mean "unlabeled" (user decision); test
  `tests/test_label_semantics.py`.
- **`aggregate_anndata` fails on a backed sparse `X`.** **Fixed:** the matrix of a backed object
  is read into memory once, after the groups are known; test `tests/test_aggregate_anndata.py`.
- **`guide_call_gmm(result_mode="auto")`** without given thresholds returns the fits but reports
  `metadata["result_mode"] == "simple"`. **Fixed:** `"auto"` is reported as `"full"` when the
  result includes the fits and `"simple"` otherwise; the payload is unchanged; test
  `tests/test_guide_calling.py::test_auto_result_mode_reports_whether_fits_are_included`.
- **`plot_umap_interactive` with RGB colors** (the default after `run_actionet`) makes one trace per
  distinct color: 5000 cells give 4999 traces. **Fixed:** RGB colors are one trace with a color
  per point and no legend (5000 cells: 1 trace, 0.1 s instead of 5 s); test
  `tests/test_plotting_interactive.py`.

## All findings: pilot (decomposition)
- reduce_kernel_from_svd: UserWarning uses stacklevel=2 (kernel.py:237), points into kernel.py, not the caller. **Fixed.**
- reduce_kernel_from_svd: a shape mismatch raises a C++ RuntimeError ("applyKernelPostSVD: B.n_rows != U.n_rows"), not ValueError; has no allow_compressed. **Fixed.**
- All-zero matrix: RuntimeError naming an internal function ("computeKernelPerturbationTerms: mean vector has zero norm"). **Fixed.**
- Negative max_iter accepted and stored as given; backed_n_threads=None raises TypeError; run_svd ignores layer for a matrix input.
- aggregate_anndata fails on a backed X. **Fixed** (see Most important).
- set_auto_persist(view, False) has no effect (read, not run). **Fixed.**
- create_lazy_transform(key_added=...) does not save to the file, though its docstring says it can be recreated after reopening.
- Eight references to the nonexistent module actionet.lazy_transform (annotation.py, specificity.py, imputation.py, feature_expression.py). **Fixed.**
- layout_network prints "Optimization finished" regardless of verbose.
- Shared-parameter inconsistencies: compute_filter_masks does not validate backed_chunk_size; writers with backed_write_chunk_size=None raise TypeError; corrections hard-code 16384; filter functions call layer `layer_name`, QC functions call backed_chunk_size `chunk_size`. **Fixed**, except that the corrections still decompress 16384 rows at a time and compute_filter_masks does not validate backed_chunk_size.

## All findings: install/quick start agent
- layout_network writes obsm["X_umap"] by default, plot_umap defaults to basis "umap_2d_actionet" (PL touches layout_network). **Fixed** (see Most important).
- assigned_archetype is int32, so plot_umap needs color_type="categorical" for one color per archetype. **Fixed.**
- find_markers recomputes specificity after compute_feature_specificity. **Fixed.**
- normalize_anndata docstring says it mimics R normalize.ace, but it replaces X; R writes a logcounts layer.
- PyPI: the name `actionet` is taken by ACTIONet 0.4.1 (earlier Python package, github.com/shmohammadi86/ACTIONet).

## All findings: ACTION group
- run_label_propagation has no "unlabeled" value: NaN becomes a label of its own and spreads; None among strings or a Categorical with NaN raises TypeError from np.unique. The core supports unknown labels (-1). **Fixed:** missing values and negative integers (user decision).
- compute_archetype_centrality is annotated `assignments: np.ndarray`, but an obs column name works; the site shows ndarray. **Fixed.**
- run_action and run_label_propagation find a read-only file or backed view only after computing (in persist_updates); for a view the error is anndata's "pass a filename", after an ImplicitModificationWarning. **Fixed.**
- specificity_threshold: run_action refuses -inf, collect_archetypes only refuses NaN (so -inf there disables the filter).
- bindings/wp_action.cpp:41 still names src/actionet/action/run_action.py (now _run_action.py). **Fixed.**

## All findings: annotation group
- The C++ core prints "Computing feature specificity ... done" on every call (specificity.cpp:241/250, 260/269, 435/463, 550/576): both specificity functions, find_markers, annotate_clusters, annotate_archetypes. Only annotate_cells has verbose, and only for LPA. **Fixed.**
- find_markers always recomputes specificity, even after compute_feature_specificity. **Fixed.**
- Signed markers ("G1+") are looked up literally: the cell type gets no markers, only a UserWarning, labels still assigned. **Fixed.**
- annotation.py:861-864 silently renames columns 0..n-1 when an integer clustering's cluster count differs from the specificity columns (mislabels clusters); the string case raises. Suggest raising in both. **Fixed** (see Most important).
- annotate_archetypes marker mode reads obsm["archetype_footprint"] and ignores archetype_slot (default H_merged); raises without run_actionet's footprint even when H_merged exists. **Fixed.**
- compute_archetype_feature_specificity writes {key}_feat_specificity_upper/_lower, annotate_archetypes reads {specificity_key}_upper (users pass "archetype_feat_specificity"); annotate_archetypes accepts a missing _lower, annotate_clusters requires it. **Fixed.**
- assess_enrichment skips marker sets with at most one matching gene (score 0 everywhere); with all scores 0 argmax picks the first cell type. **Fixed.**
- annotate_clusters cluster_key=None default, but it is required ("Cluster key 'None' not found").
- Specificity functions on a read-only backed file compute and write in memory before raising; inplace=False is checked up front. **Fixed.**
- _encode_markers UserWarning stacklevel (annotation.py:1244) points inside annotation.py. **Fixed.**
- annotation.py:400 has an unprofessional comment ("generally disgusting"). **Fixed.**

## All findings: utilities group
- aggregate_anndata fails on a backed sparse X (sum/mean/var: ValueError from np.asarray on _CSRDataset; count_nonzero: IndexError). **Fixed** (see Most important).
- Bare KeyError('name') for a missing layer (aggregate_anndata, anndata_to_matrix) and a missing `by` column. **Fixed.**
- pandas 3: NaN in group labels raises TypeError in np.unique (aggregate_anndata via astype(str); aggregate_matrix for NaN in string/object/Categorical labels). Under pandas 2 NaN became a group "nan". **Fixed.**
- count_nonzero: sparse with todense=False counts stored entries (explicit zeros too), todense=True counts true nonzeros; matrix_sums(nonzero=True) counts stored entries.
- Several `by` columns joined with "_" can collide ("a_b"+"c" vs "a"+"b_c") and merge groups silently. **Fixed.**
- min_count reports dropped groups with print, not a warning. **Fixed.**
- scale: np.bool_ is treated as an array (with one column np.True_ subtracts 1.0; otherwise ValueError); a single row gives NaN plus RuntimeWarning.
- Axis conventions differ: matrix_sums numpy-style (axis=1 per row), aggregate_anndata axis=0 aggregates rows, aggregate_matrix R-style dim 1/2. **Fixed.**
- tools/__init__.py module docstring names :mod:scale (now _scale) with Sphinx roles. **Fixed.**

## All findings: network group
- build_network raises RuntimeError (C++) for an unknown algorithm or distance_metric, M < 2, density <= 0, k < 0; M=0 and non-integers raise ValueError. Inconsistent with the ValueError convention. **Fixed.**
- A sparse obsm[obsm_key] (build_network) or sparse scores (compute_network_diffusion) fails with "RuntimeError: H/X0: expected a 2D array, got 0D". **Fixed.**
- impute_features "archetypes" silently ignores lazy_transform, layer, n_threads, the network options and alpha, without validation.
- local_pagerank gives each cell its largest score over all groups, not its own group's (matches R; name suggests otherwise). Confirm intended. **Fixed.**
- compute_network_centrality looks up labels (and can raise) for "coreness"/"pagerank", which do not use them; no length check of array labels there.
- cluster_network reads only the upper triangle: an asymmetric network silently loses edges. CPM at resolution 1.0 labels every cell 0 on jsd weights. **Fixed** (the asymmetric network; the resolution of CPM is documented).
- The igraph ImportError branch in _leiden_membership is unreachable (igraph is required). **Fixed.**
- compute_network_diffusion(approx=False) ignores tol and always runs max_iter steps. **Fixed.**
- network/__init__.py module docstring: "Python mirror of libactionet's C++ network/ module". Kept.

## All findings: io group
- BUG (correctness): a stale LazyTransform can be applied silently. Used once, then X normalized in place (same shape, dtype, nnz): the next use applies the old row scales without error (reproduced). The fingerprint holds only path, shape, dtype, nnz, and the sampled sums are checked only on first use (_validated). **Fixed** (see Most important).
- set_auto_persist on a view does nothing, silently (stores the view's id; get_auto_persist looks up the parent). **Fixed.**
- create_lazy_transform accepts a view of a backed object; every consumer then rejects it. **Fixed.**
- Lazy parameter errors name old parameters (lazy_target_sum, lazy_log_base, lazy_pseudocount, "lazy_logcounts=True", "Stage-1 lazy logcounts"). **Fixed.**
- materialize_backed(adata, filename) on a non-view writes no file and says nothing. **Fixed.**
- checkpoint_backed(validate=True) warns "None values will be skipped" for None in uns; anndata 0.13 stores None. Triggered by create_lazy_transform's default uns record (log_base=None). From anndata_io._validate_uns_value. **Fixed.**
- open_backed_operator_for reports an invalid chunk_size as "backed_chunk_size must be > 0". **Fixed.**
- A missing layer in open_backed_operator_for prints a full HDF5-DIAG stack (probe_object_type in create_backed_operator.cpp does not silence HDF5 error printing). **Fixed.**
- create_lazy_transform's return annotation is the string "LazyTransform" (renders with quotes). **Fixed.**
- HDF5RuntimeWarning stacklevel=2 points at native_h5ad.py:92, not user code. **Fixed.**
- LazyTransform public attributes that should be private: source_group_path, source_shape, matrix_fingerprint, validation_row_indices, validation_row_sums. open_backed_operator_for: `source` is internal (MatrixSource); `context` is required without a default. **Fixed:** the attributes are private and `source` is gone; `context` is still required.

## All findings: batch correction and guide calling group
- guide_call_gmm(result_mode="auto") without given thresholds includes "fits", but metadata["result_mode"] says "simple" (guide_calling.py:884, :912). Old docstring and guide promise a minimal payload. **Fixed** (metadata; see Most important).
- Passing only one of background_thresholds/foreground_thresholds copies it to the other, so the ValueError at guide_calling.py:808 is unreachable. **Fixed.**
- variance_floor is a floor on the standard deviation (sigma), not the variance (name). **Fixed.**
- fit_guides_gmm opens the operator with context="guide_call_gmm": its errors name the wrong function. **Fixed.**
- guide_call_gmm: n_threads does not reach the in-memory call step. **Fixed.**
- estimate_batch_groups(key_added=...) stores int32 labels; the other group columns are categorical strings.
- correct_batch_effect(groups="auto", group_kwargs={"key_added": ...}) writes the labels (and rewrites a backed file) before the solve; they stay if the correction fails. **Fixed.**

## All findings: preprocessing group
- apply_filter with integer arrays: backed paths use np.where(mask), so [0, 1, 2] keeps rows 1 and 2; the in-memory path indexes with them. A too-short mask is accepted when backed, IndexError in memory. **Fixed** (see Most important).
- Empty selections are inconsistent: subset_anndata always raises; apply_filter/filter_anndata in memory return 0 x n; backed apply_filter raises only in place without output_file. **Fixed.**
- output_file differs: with inplace=True apply_filter re-points adata to output_file (works from a read-only source), subset_anndata ignores output_file. **Fixed.**
- normalize_anndata with pseudocount != 1: sparse transforms only stored values (zeros stay 0), dense gives log(pc) for zeros. **Fixed.**
- normalize_anndata log_base=1 is accepted and produces inf (divide-by-zero warning). **Fixed.**
- normalize_anndata dtype_out="float16" on a backed sparse X writes a file AnnData cannot read (native engine raises). **Fixed.**
- normalize_anndata backed vs in memory for non-integer float32 data: ~2e-7 difference with dtype_out="float64" (cell totals summed in float32 when backed).
- dtype_out ignored in memory (always float64) and with inplace=False on a backed object.
- normalize_anndata negative-value UserWarning only for in-memory sparse input.
- import_anndata_generic: without headers obs/var columns are integers and write_h5ad raises TypeError; AnnData warns about duplicate names before they are made unique; prefilter=True without prefil_params filters nothing. **Fixed** (the column names).

## All findings: visualization group
- Default keys disagree: plot_umap* and plot_feature_expression* default to basis="umap_2d_actionet" (run_actionet), layout_network writes X_umap; compute_node_colors writes colors_{embedding_key} (colors_umap_3d_actionet), plot_umap's color_slot reads colors_actionet. **Fixed** (see Most important).
- get_feature_abundance and plot_qc_violin(features=...) fail with a numpy array or pandas Index (features == "all" is ambiguous); lists work. **Fixed.**
- plot_umap_interactive with RGB colors (default color_slot after run_actionet) makes one trace and legend entry per distinct color: 5000 cells -> 4999 traces, 4.6 s (**Fixed**, see Most important). Continuous NaN values ignore na_color.
- plot_qc_violin* with several arrays in keys raises TypeError (result dict keyed by arrays). **Fixed.**
- compute_node_colors raises IndexError on scipy sparse arrays (csr_array); only sp.spmatrix is checked. Open until PL is merged (`layout.py`).
- QC with lazy_transform densifies each block: chunk_size x genes x 8 B (about 2.2 GB at 8192 x 33k), for features="all" and the total pass of fraction/percent/ratio. **Fixed.**
- Unknown palette names fall back to tab20 silently; order="random" is not seeded; with lets-plot vmin/vmax only clip (raster and Plotly fix the range); missing group labels become "nan" (features path) or "NA" (keys path); a missing groupby is reported only after the full pass.
- plot_feature_expression: missing features warn only in imputed modes; "No features found in 'features_use'" is misleading with features_use=None; imputed modes always print impute_features progress (no verbose); the raster single_plot grid draws every feature twice; the 3D fallback is hard-coded to umap_3d_actionet.

## All findings: pipeline group
- run_actionet(layout_epochs=1) gives the 3D layout 0 epochs, which the core takes as automatic (500 or 200), more than the 2D layout.
- Late validation: an invalid layout_method or a one-column layout_init_key raises only at step 5; an invalid network_metric raises RuntimeError only at step 2; earlier steps have already written their results.
- Read-only backed object with auto-persist on: ACTION is computed, then its save raises (an upfront require_copyable-like check would fail sooner). A backed view fails inside run_action with anndata's "pass a filename" error. **Fixed.**
- With auto-persist off, a read-only backed object works, so the shared Raises wording is not true in that case.

## Found in the second round
- annotate_cells(method="actionet") failed on a matrix with stored zeros ("spglue_merge::subview_merge(): count != merge_n_nonzero"), from assigning columns to an arma::sp_mat in computeFeatureStats. **Fixed.**
- NaN in a plain list of strings became the label "nan" in every function that takes labels (np.asarray). **Fixed.**
- annotate_archetypes(labels=...) with missing labels: None among strings raises TypeError, and NaN among numbers is a category of its own. Open; cells without a label should count for no label, as in run_label_propagation.

# Docs review after PL and the bug fixes (2027-01-02)

Review of the docs at `55bddc4` (dev-core-cleanup), after PL Stage 3 and the docs-cleanup bug
fixes.

## Status

Fixed on the branch `docs-review-fixes` (user, 2027-01-02: "Fix docs and bugs"), with tests in
`tests/test_review_fixes_{layout,plots,labels,network,io,tools}.py`, and changelog entries in
`context/MAINTAINER_NOTES.md` ("For the future changelog"). `check_docstrings.py` now also fails
on commas and braces in any type, on option lists that open with "One of" and on docstring lines
over 100 characters, and the docs hook links `BackedFileLockError` in Raises sections. Open:

- Label propagation prints its progress with `\r` and no newline ("LPA iteration 0/3LPA
  iteration 1/3..."): the print is in libactionet (`src/network/label_propagation.cpp`).
- The backed-view error of `find_markers`, `annotate_clusters` and `annotate_archetypes` names
  `compute_feature_specificity`, which they call, not the function the user called.
- `build_network` Raises leaves out the rare bad `density`, `M` and `k`, which raise `ValueError`.
- `docs/architecture.md` is still unreviewed (the link and the diagram are fixed).
- Material for MkDocs: see TODO.md.

## What was checked

- `mkdocs build --strict` passes; `docs/hooks/check_docstrings.py` reports 0 errors and 0 review
  lines on all 68 documented objects. Of these, 47 changed code and docstring since `de6c85e`,
  9 changed code only, none changed docstring only.
- Every public docstring was compared with the code (six reviewers, one per group of API pages),
  with small runs on synthetic data to confirm behavior. I re-ran three of the claims myself
  (build_network errors, centrality of `-1` labels, a backed subset that keeps everything).
- The quick start was run as written on synthetic counts (1,800 x 14,000): 2.2 s step by step,
  1.2 s in one call; every key in its results table is where it says.
- Every `an.*(...)` call and keyword in README and the non-API pages exists in the current API;
  no page mentions uwot, the removed engine options or `layout_engines`.
- The rendered site was looked at (home, API index, quick start table, `layout_network`).

## Code bugs (the docstrings are right, or should stay)

1. **Negative integer labels form a group** in `compute_network_centrality` and
   `compute_archetype_centrality` (`network/centrality.py:26-27`, `_encode_labels` uses
   `pd.Categorical` codes). DECISIONS says missing values and negative integers mean no label in
   every function; `-1` cells get local PageRank up to 0.90, with no warning. Use
   `tools.anndata.unlabeled_mask`.
2. **Specificity label encoding misses NA-able integer columns**
   (`annotation/specificity.py:51-118`): with a nullable `Int64` column, or a Categorical of
   integers with missing values, `-1` becomes a group and the names become floats
   (`find_markers` columns `[-1.0, 0.0, 1.0, 2.0]`; also `compute_feature_specificity`,
   `annotate_clusters`). Use `unlabeled_mask`.
3. **`plot_feature_expression` and `_raster`, dict path** (`visualization/feature_expression.py:182-194`):
   `_render_feature_expression` does not pass `color_type="continuous"`, so integer values with
   at most 100 distinct values are drawn as categories (and `cmap` warns it has no effect). The
   raster grid already passes it.
4. **Writers that refuse only after computing:** `compute_node_colors`
   (`visualization/layout.py:398-428`), and `estimate_batch_groups` and `build_batch_design`
   with `key_added` (`tools/_batch_design.py`). A backed view or a read-only backed file fails
   after the work, from anndata or `persist_updates`. Call `require_copyable` first, as the
   other writers do (MAINTAINER_NOTES: writers refuse these cases "before they compute").
5. **`plot_umap_interactive`**: a missing `hover_text` column raises a bare `KeyError`
   (`visualization/umap.py:1238`); the docstring and the package rule say `ValueError`.
6. **`plot_qc_violin_raster`, `plot_mito_violin_raster`**: a group whose values are all equal
   raises `LinAlgError` from `gaussian_kde` (`visualization/qc.py:1113-1120`); only groups of
   fewer than 2 values are handled.
7. **`checkpoint_backed(validate=True)`** raises `actionet.io.anndata_io.ValidationError`, a
   subclass of `Exception` (`io/anndata_io.py:12`), neither `ValueError` nor exported.
8. **`guide_call_gmm`** checks `method`, `bg_quantile` and `fg_quantile` only when it derives a
   threshold, after the fit; with both thresholds given, `method="bad"` passes silently.
9. **`find_markers`**: `labels_use` refuses `specificity_key` "because the scores depend on which
   cells are labeled", but each group's scores are independent (equal to the full result's
   columns, max difference 0.0). Any `return_type` other than `"dataframe"` returns a dict.
10. **`correct_basal_expression`** under the key of an earlier grouped `correct_batch_effect`
    leaves the stale `obs[f"{key}_groups"]` column (or document it; see below).
11. **Messages**: `reduce_kernel_from_svd`'s warning names `reduce_kernel`'s `precomputed_svd`, and
    a wrong `svd_result` shape names `applyKernelPostSVD`; the backed-view error of
    `find_markers` and the `annotate_*` functions names `compute_feature_specificity_sparse`;
    label propagation prints "LPA iteration 0/3LPA iteration 1/3..." without line breaks.

## Docstrings that say something false

- `build_network` (`network/build.py:151-152`): Raises `RuntimeError` for an unknown `algorithm`
  or `distance_metric`; both raise `ValueError`. Move the case into the ValueError entry.
- `subset_anndata`, `apply_filter`, `filter_anndata`, `subset_backed_inplace`, `set_auto_persist`:
  "The new file also holds the edits made to the object since it was last written" is false when
  the selection keeps every cell and gene in order, which writes nothing
  (`io/subset.py:246-249`). Say so, as `decompress_backed_storage` does.
- `actionet.io.open_backed_operator_for` (`io/operator.py:318-320`): `io_target_chunk_bytes`
  names `chunk_size`, renamed `backed_chunk_size`.
- `get_feature_abundance`, `plot_qc_violin`, `plot_qc_violin_raster`, `plot_mito_violin`,
  `plot_mito_violin_raster` (`visualization/qc.py:240, 657, 971, 1277, 1459`): "With
  `lazy_transform` a block is dense" is stale since sparse blocks stay sparse (6c3c060). Delete
  the sentence.
- `normalize_anndata` (`preprocessing/normalize.py:90-92`): `dtype_out` applies only with
  `inplace=True`; with `inplace=False` a backed object is loaded and the result is `float64`.
- `compute_filter_masks`, `filter_anndata` (`preprocessing/filter.py:248, 626`): "detected if the
  matrix stores a value" is wrong for a dense matrix (nonzero values count). Notes at
  `filter.py:292-294`: only a compressed sparse `X` is kept in memory between iterations.
- `find_markers` (`annotation/annotation.py:193-195`): the backed-view error applies only without
  `specificity_key`.
- `correct_batch_effect` (`tools/batch_correction.py`): "Other corrections delete this column"
  (`{key}_groups`, :291-293) holds only for an ungrouped `correct_batch_effect`; `groups=None`
  "compares batches over all cells" is false with `strata_key` (:231-232; use "makes all cells
  one group"); `batch_confounding` is present only with more than one group, and
  `effective_max_batch_frac` is inside it (:286-290).
- `guide_call_gmm` (`tools/guide_calling.py:715-718`): `result_mode="auto"` is `"full"` unless
  both thresholds are given.
- `anndata_to_matrix` (`tools/anndata.py:28-35`): a backed view returns an in-memory matrix;
  `transpose=True` copies, and fails on a backed `X`.
- `plot_qc_violin`, `_raster` (`qc.py:659-662, 1279-1282`): `keys` as "one value per cell"
  accepts an ndarray or Series, not a list of floats; a list of arrays gives one figure each.
- `plot_umap_interactive` (`umap.py:1108-1110`): `fig_size=None` raises; its entries may be
  `None` (default `(None, None)`).
- `plot_umap`, `_raster`, `_interactive`: `color_type="auto"` also gives booleans one color per
  value; an unknown `cmap` raises only for continuous colors.
- `layout_network` (`visualization/layout.py`): `spread`, `min_dist`, `a`, `b` are "`"umap"`
  only" but are validated for every method, and `a` without `b` raises (:111-133); "improves
  the UMAP objective" is not true of `"largevis"` (:91-92).
- `compute_node_colors` (`layout.py:360-362`): `run_actionet` writes `"colors_actionet"` only
  with its default `network_key`.
- `run_actionet` (`pipeline.py`): the determinism sentence of Notes contradicts itself
  (:225-227); the non-finite check of `layout_init_key` covers only the columns the layouts use
  (:202-203).
- `smooth_kernel` (`decomposition/kernel.py:430-431`): `alpha=0` returns the factors of the
  uncentered matrix, not `obsm[reduction_key]`.
- Page intros: `docs/api/pipeline.md` ("the whole ACTIONet workflow"; it starts from a kernel
  reduction) and `docs/api/decomposition.md` (`run_svd` is not the input of ACTION;
  `smooth_kernel` is not covered).

## Missing from docstrings

- `run_actionet` Returns and the quick-start table: the layout parameter records
  `uns[f"{layout_method}_2d_{network_key}_params"]` and the 3D one.
- `correct_batch_effect`: Returns lacks `obs[group_kwargs["key_added"]]` (with `groups="auto"`);
  Raises lacks "every group is dominated by one batch".
- `layout_network` Raises: a `layer` missing from `adata.layers` (with `initial_coords=None`);
  `inplace=False` for a backed `adata`.
- `smooth_kernel` Raises: a backed view or read-only file (unless `return_raw=True`); `alpha`
  outside [0, 1].
- `reduce_kernel_from_svd` Raises: `actionet.io.BackedFileLockError`, as `reduce_kernel` has.
- `LazyTransform`, `create_lazy_transform` Raises: a view of a backed object.
- `find_markers`: no Warns section for `lazy_transform` with `specificity_key`, and
  `backed_chunk_size` is unused then too (add `find_markers` to the guide's known differences).
- `estimate_batch_groups`, `build_batch_design` Raises: with code bug 4.
- `import_anndata_generic` Raises: `prefilter` that leaves no cell or gene.
  `plot_mito_violin`, `_raster` Raises: an unknown `species` or `id_type`.
- Raises with `return_raw=True`: the read-only and `inplace=False` clauses do not apply
  (`compute_feature_specificity`, `compute_archetype_feature_specificity`,
  `run_label_propagation`).
- Smaller: dict keys of `plot_qc_violin` with arrays (`"values_0"`, ... or the Series name);
  `decompose_action` per-k entries are lists; shapes of `reduce_kernel`'s `A` and `B` (genes x 2,
  cells x 2); `annotate_clusters` `cluster_key` does not say that missing and negative labels
  belong to no cluster; `verbose` of `annotate_clusters` and `annotate_archetypes` prints only
  when specificity is computed; `annotate_clusters` `"enrichment"` column order; `find_markers`
  `labels` lacks "these still count among all cells".

## Rendering and style

- **Comma types render as tuples** in Returns of 7 objects: `run_label_propagation`,
  `compute_feature_specificity`, `compute_archetype_feature_specificity`, `cluster_network`,
  `compute_network_centrality`, `compute_network_diffusion`, `filter_anndata`
  (`AnnData, numpy.ndarray or None` shows as `(AnnData, ndarray or None)`). These predate the bug
  fixes: the cleanup fixed comma types in Parameters only.
- **`actionet.io.BackedFileLockError` never links from Raises** (25 occurrences on 9 pages): griffe
  cannot resolve a class defined in `_core`. The style guide's "it links by itself"
  (`context/DOCSTRING_STYLE.md:131`) is false. Fix the rendering (for example in the hook) or
  write the link in the description, and correct the guide.
- **Lines over 100 characters** in 7 docstrings: `action/archetypes.py:477, 483`,
  `annotation/annotation.py:1007`, `tools/guide_calling.py:760`, `io/operator.py:364`,
  `preprocessing/filter.py:671`, `preprocessing/normalize.py:113`.
- **"One of `a` or `b`. Solver."** pattern instead of the guide's "Solver: `a` or `b`.": the
  reference examples (`reduce_kernel` `svd_algorithm`, `run_svd` `algorithm`) and
  `cluster_network`, `compute_network_centrality`, `impute_features`, `aggregate_matrix` and the
  plot options. Both solver arguments also accept `None`.
- `run_action` (`action/_run_action.py:86-88`): "A reduction record that other versions, or the R
  package, left in `uns["action_params"]`..." is history and an R remark.
- Signatures: `compute_node_colors` is annotated `-> AnnData | ndarray | None` but never returns
  `None`; `compute_network_diffusion` `scores` lacks `sp.spmatrix`, which works.
- Wording: `layout_network` `layer` drops the shared backed-layer sentence, and `opt_method` is
  hard to parse; `reduce_kernel` and `reduce_kernel_from_svd` Raises differ from the guide's fixed
  wording; `find_markers` `return_type` is redundant; `aggregate_anndata` Raises has a ragged
  wrap; `backed_chunk_size` has two wordings (`normalize_anndata` vs `LazyTransform`);
  `set_auto_persist`'s example lacks `import actionet as an`; `features` accepts `array_like`
  of str; `build_network` Notes could link `build_info`.
- Page intros: `action.md` (label propagation, centrality), `annotation.md` (archetypes),
  `preprocessing.md` (decompression), `io.md` (operator, the HDF5 classes); the io summary table
  lacks the hand-written `BackedFileLockError`.

## Non-API pages and tooling

- `README.md`, License: mention `THIRD_PARTY_NOTICES.md` next to MIT.
- `docs/guides/backed_mode.md:208, 245` names `_core.create_backed_operator` and `_core`.
- `docs/architecture.md` (not reviewed, deferred): the libactionet GPU-plan link goes through
  the submodule path in actionet-python and 404s on GitHub; the diagram says "optional CUDA",
  though no GPU build exists.
- Material for MkDocs reaches end of life on 2027-05-05 (the build prints it); its successor is
  Zensical. A decision for the next months, not now.
- `check_docstrings.py` gaps that let the items above through: comma types outside Parameters,
  body lines over 100 characters.

## Found clean

`run_archetypal_analysis`, `collect_archetypes`, `merge_archetypes`, `run_simplex_regression`,
`run_spa`, `annotate_cells`, `run_svd`, `cluster_network` and `impute_features` (apart from the
cross-cutting style items), `get_auto_persist`, `materialize_backed`, `decompress_backed_storage`,
`HDF5RuntimeWarning`, the hand-written `BackedFileLockError` section, `scale`, `matrix_sums`,
`build_info`, `fit_guides_gmm`, `derive_guide_thresholds`, `sweep_guide_thresholds`,
`get_mito_feats`; `docs/installation.md`; the batch-correction and guide-calling guides. The
defaults tied to the new layout and color keys are right everywhere.

# Action

ACTION decomposition and archetypal-analysis primitives.

`run_action` is the high-level entry point: it takes an `AnnData` with a
reduced representation and produces cell-to-archetype assignments. The
lower-level routines below let you compose or run individual stages of
archetypal analysis manually.

## What `run_action` stores

| Slot | Content |
|---|---|
| `obsm["H_stacked"]`, `obsm["H_merged"]` | Cells x archetypes, for all retained archetypes and the merged set |
| `obsm["C_stacked"]`, `obsm["C_merged"]` | The same for `C`, with `return_c_matrices=True` |
| `obs["assigned_archetype"]` | Merged archetype of each cell, 0-based |
| `uns["action_params"]` | Parameters of the run, whatever `reduction_key` is |

- **`k_max`** cannot exceed the number of components of the reduction. Larger
  values are lowered to it with a warning, and
  `uns["action_params"]["k_max_effective"]` records the value used. `k_max=-1`
  asks for that maximum. To use a larger `k_max`, run `reduce_kernel` with more
  components.
- **`C` matrices of an earlier run** are removed with `return_c_matrices=False`,
  so they never sit next to an `H` they don't belong to. Backed objects are the
  exception: the file keeps them.
- **Reduction parameters**, `sigma` included, are in
  `uns["<reduction_key>_reduction_params"]`. Earlier versions, and R, keep them in
  `uns["<reduction_key>_params"]`. Python reads both, and `run_action` moves an
  old `uns["action_params"]` record to the new slot before writing its own.
- **`tolerance`** below machine epsilon (about 2.2e-16) turns early stopping off,
  so the result is that of `max_iter` iterations. This includes the defaults of
  `run_action` (1e-100) and `decompose_action` (1e-16).
- **`specificity_threshold`** is a z-score. Archetypes below it are dropped, so a
  more negative value keeps more of them.
- **Invalid input** raises `ValueError`: `k_min` below 2, `max_iter` below 1, a NaN
  `tolerance`, NaN or infinite values in the reduction, or thresholds that prune
  every archetype. The lower-level functions check their input in the same way,
  except `run_simplex_regression`.

## Top-level

::: actionet.action
    options:
      members:
        - run_action
        - run_archetypal_analysis
        - decompose_action
        - collect_archetypes
        - merge_archetypes
        - run_simplex_regression
        - run_spa
        - run_label_propagation
        - compute_archetype_centrality

"""General-purpose data manipulation and grouped-aggregation tools.

This subpackage collects the "everyday" helpers used across the rest
of ACTIONet:

- `_scale`: `scale`, `l1_norm_scale`.
- `aggregate` — `aggregate_matrix`, `aggregate_anndata`,
  `matrix_sums`.
- `anndata` — `anndata_to_matrix`, `resolve_network`,
  `norm_method_to_int`, `as_plain_labels`, `label_array`,
  `unlabeled_mask`.
- `guide_calling` — fit-first per-guide 2-component GMM guide-RNA
  calling for perturb-seq (cells x guides).
- `batch_correction` — orthogonalization-based batch-effect and
  basal-expression correction on ACTIONet reductions, including
  within-group batch designs.
"""

from ._scale import l1_norm_scale, scale
from .aggregate import aggregate_anndata, aggregate_matrix, matrix_sums
from .anndata import (
    anndata_to_matrix,
    as_plain_labels,
    norm_method_to_int,
    resolve_network,
)
from .batch_correction import (
    build_batch_design,
    correct_basal_expression,
    correct_batch_effect,
    estimate_batch_groups,
)
from .guide_calling import (
    derive_guide_thresholds,
    fit_guides_gmm,
    guide_call_gmm,
    sweep_guide_thresholds,
)

__all__ = [
    "aggregate_anndata",
    "aggregate_matrix",
    "anndata_to_matrix",
    "as_plain_labels",
    "build_batch_design",
    "correct_basal_expression",
    "correct_batch_effect",
    "derive_guide_thresholds",
    "estimate_batch_groups",
    "fit_guides_gmm",
    "guide_call_gmm",
    "l1_norm_scale",
    "matrix_sums",
    "norm_method_to_int",
    "resolve_network",
    "scale",
    "sweep_guide_thresholds",
]

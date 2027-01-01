# Guide calling

Call the guide RNAs of every cell in perturb-seq data, fitting each guide first and deriving
thresholds from the fits.

## Overview

The guide-calling stack models each guide independently with a 1D, 2-component Gaussian mixture model (shared variance):

- Input orientation is fixed to **`cells x guides`**.
- The fit stage operates on stored nonzero values passing `min_counts`.
- With `apply_log10p1=True` (default), fitting happens in transformed space (`log10(1 + count)`).
- Thresholds are derived from compact fit parameters without refitting.

## Functions

- [`fit_guides_gmm`][actionet.fit_guides_gmm]: fit the mixture of every guide.
- [`derive_guide_thresholds`][actionet.derive_guide_thresholds]: thresholds from the fits,
  without refitting.
- [`sweep_guide_thresholds`][actionet.sweep_guide_thresholds]: thresholds for a grid of
  quantiles.
- [`guide_call_gmm`][actionet.guide_call_gmm]: fit, threshold and call in one step.

## Typical Fit-First Workflow

```python
import numpy as np
import actionet as an

# 1) Fit once (compact per-guide parameters)
fits = an.fit_guides_gmm(
    adata,                  # AnnData, sparse matrix, ndarray, or backed operator
    layer=None,
    min_counts=10,
    n_init=8,
    n_threads=16,
)

# 2) Derive baseline thresholds without refit
thr = an.derive_guide_thresholds(
    fits,
    method="quantile",
    bg_quantile=0.99,
    fg_quantile=0.01,
    output_scale="raw",
)

# 3) Sweep quantiles for tuning/diagnostics (still no refit)
sweep = an.sweep_guide_thresholds(
    fits,
    bg_quantiles=np.array([0.95, 0.99]),
    fg_quantiles=np.array([0.01, 0.05]),
)

# 4) Apply explicit chosen thresholds in simple mode
res = an.guide_call_gmm(
    adata,
    background_thresholds=thr["background"],
    foreground_thresholds=thr["foreground"],
    threshold_scale="raw",
    result_mode="simple",   # no fit payload returned
)

foreground_calls = res["assignments"]["foreground"]  # sparse cells x guides
```

This pattern keeps runtime low for repeated threshold tuning because expensive fitting is done once.

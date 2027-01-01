# PL.5 gate, addendum (2027-01-01): batch SGD, in-place mode and epochs

Extra runs after the gate, to settle three questions: whether batch SGD is worth keeping, how the new engine's in-place mode
compares with uwot's own, and why batch mode scores lower than in-place in 2D at 200k cells. Same machine, inputs, metrics
and script as the gate (`../README.md`). Build: actionet-python `75b5ee1`, libactionet `4c268ae` (the gate's engine with
the review fixes merged; its output is bitwise equal to the gate's). Coordinates are in `data/pl_gate/addendum/`.

```bash
B=tests/benchmark_layout_quality.py; CACHE=../actionet-python-umap-ref/data/pl_reference_cache
COMMON="--threads 14 --max-coords-kb 0 --cache-dir $CACHE"
# uwot batch SGD, 25k, seeds 0-2 (the new engine's runs are in ../variants/sgd_batch and sgd_batch_alpha0.01)
python $B --engines uwot --datasets scale_subset_25k --seeds 0,1,2 $COMMON --layout-kwargs '{"opt_method": "sgd", "alpha": 1}'
python $B --engines uwot --datasets scale_subset_25k --seeds 0,1,2 $COMMON --layout-kwargs '{"opt_method": "sgd", "alpha": 0.01}'
# interleaved timing, Adam against batch SGD (alpha 0.01), both engines
python $B --timing --timing-name timing_25k --datasets scale_subset_25k --threads 1,14 --timing-reps 2 --cache-dir $CACHE \
    --timing-arms '[{"name": "uwot_adam", "engine": "uwot"}, {"name": "uwot_sgd", "engine": "uwot", "layout_kwargs": {"opt_method": "sgd", "alpha": 0.01}}, {"name": "actionet_adam", "engine": "actionet"}, {"name": "actionet_sgd", "engine": "actionet", "layout_kwargs": {"opt_method": "sgd", "alpha": 0.01}}]'
python $B --timing --timing-name timing_200k --datasets scale_subset_200k --threads 14 ...   # same arms
# uwot in place, all datasets, seeds 0-2 (the new engine's runs are in ../variants/sgd_inplace)
python $B --engines uwot --datasets small_full,scale_subset_25k,scale_subset_200k --seeds 0,1,2 $COMMON --layout-kwargs '{"batch": false}'
# batch Adam with more epochs, 200k, seed 0 (the gate uses the pipeline's 100 in 2D and 50 in 3D)
python $B --engines actionet,uwot --datasets scale_subset_200k --seeds 0 $COMMON --epochs 200
python $B --engines actionet,uwot --datasets scale_subset_200k --seeds 0 $COMMON --epochs 400
```

## Findings

**Batch SGD fails the same way in both engines.** 25k, 2D, 14 threads, seeds 0-2, label purity: Adam 0.9938 (uwot) and
0.9937 (new engine); SGD at step 1 0.556 and 0.557; SGD at step 0.01 0.972 and 0.971.

**Batch SGD is no faster than Adam.** Medians of two interleaved repeats: 200k 2D at 14 threads 25.6 s (Adam) against
25.8 s (SGD) in the new engine, 39.3 s against 41.2 s in uwot; 25k at 1 thread equal to 0.05 s in both engines. The optimizer
pass is a small part of an epoch.

**In place, the new engine is at least as good as uwot and slower.** 14 threads, seeds 0-2, new engine against uwot:

| dataset | dims | neighborhood pres. | label purity | trustworthiness | wall s |
|---|---|---|---|---|---|
| small_full | 2D | 0.2413 / 0.2193 | 0.9959 / 0.9958 | 0.9667 / 0.9653 | 1.06 / 0.86 |
| small_full | 3D | 0.3254 / 0.2609 | 0.9959 / 0.9958 | 0.9780 / 0.9755 | 0.55 / 0.46 |
| 25k | 2D | 0.1384 / 0.1185 | 0.9969 / 0.9968 | 0.9764 / 0.9756 | 6.07 / 4.66 |
| 25k | 3D | 0.2036 / 0.1442 | 0.9970 / 0.9966 | 0.9845 / 0.9819 | 3.23 / 2.44 |
| 200k | 2D | 0.0425 / 0.0326 | 0.9978 / 0.9980 | 0.9723 / 0.9713 | 103.2 / 74.4 |
| 200k | 3D | 0.0910 / 0.0531 | 0.9981 / 0.9980 | 0.9847 / 0.9822 | 55.4 / 40.4 |

In-place mode is the one configuration where the new engine is slower than uwot (1.2-1.4x at 14 threads). It uses 1.8 GB
against 11.8 GB at 200k.

**The 200k 2D gap between batch and in-place is the epoch count, not batch mode.** 200k, 2D, 14 threads, seed 0:

| epochs (2D) | engine | neighborhood pres. | label purity | trustworthiness | wall s |
|---|---|---|---|---|---|
| 100 (gate) | new engine | 0.0414 | 0.9592 | 0.9481 | 25.6 |
| 100 (reference) | uwot | 0.0417 | 0.9594 | 0.9486 | 39.3 |
| 200 | new engine | 0.0469 | 0.9979 | 0.9695 | 51.6 |
| 200 | uwot | 0.0470 | 0.9978 | 0.9695 | 85.0 |
| 400 | new engine | 0.0485 | 0.9982 | 0.9707 | 108.2 |
| 400 | uwot | 0.0492 | 0.9983 | 0.9708 | 162.1 |
| 100, in place | new engine | 0.0423 | 0.9981 | 0.9724 | 101.8 |

The 100-epoch batch wall times are the interleaved timing medians (the quality runs overlapped other work).

Batch Adam moves each vertex once per epoch; at 200k cells, the pipeline's `layout_epochs=100` leaves both engines short of
convergence in 2D. At 200 epochs batch mode matches in-place on label purity, beats it on neighborhood preservation, and takes
half the time. The 3D pass starts from the 2D result and is at 0.998 already at 100 + 50 epochs.

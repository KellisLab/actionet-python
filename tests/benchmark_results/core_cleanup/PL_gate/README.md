# PL.5 gate: the new layout engine against uwot

The PL.5 gate measurements of `plans/core_cleanup/PL_umap_layout.md` and the §16.3 obligations of
`PL_umap_layout_spec.md`, run on 2026-12-31 with `tests/benchmark_layout_quality.py`. The new engine
(`layout_network(engine="actionet")`) is compared with uwot on the same inputs. uwot was run as a black
box. `summary.md` has every table, and `summary.json` has the numbers behind them.

## Build, inputs and machine

- **Build:** the `.venv` of the `feature/umap-layout` worktree, not rebuilt. `build_info()` reports
  actionet-python `13d5a7c` and libactionet `30586c1`, both clean, with `layout_engines == ['uwot', 'actionet']`.
  - The branch tip was `6b92507` at the start and `ce7c686` at the end. The commits after `13d5a7c`
    change only tests and plan files (`test_layout_network_uwot_options.py`, `PL_independence_scan.md`,
    `PL_umap_layout_spec.md`), so the measured engine is the engine on the branch.
  - Toolchain as in `PL_reference/README.md`: AppleClang 21.0.0, Release `-O3`, Accelerate, LLVM
    `libomp` 23.1.8, Python 3.14.5, numpy 2.5.4, scipy 1.18.1.
- **Inputs:** the reference cache, used read-only
  (`../actionet-python-umap-ref/data/pl_reference_cache`). Before the runs, the SHA-256 sums were
  recomputed from the arrays. They equal those in `prep.json` and in every uwot reference run
  (`summary.md`, "Inputs shared with the reference"). The metric sample and k are the same too.
- **Machine:** Apple M4 Pro, 14 cores (10 performance, 4 efficiency), 48 GB, macOS 27.3.1.

## Commands

```bash
B=tests/benchmark_layout_quality.py; G=tests/benchmark_results/core_cleanup/PL_gate
REF=tests/benchmark_results/core_cleanup/PL_reference
CACHE=../actionet-python-umap-ref/data/pl_reference_cache
COMMON="--cache-dir $CACHE --reference $REF"
# 1. quality A/B (the uwot side is the PL_reference capture)
python $B --engines actionet --datasets small_full,scale_subset_25k,scale_subset_200k --threads 1,4,14 \
    --seeds 0,1,2 --dims 2,3 --out $G --coords-dir data/pl_gate $COMMON
# 2. interleaved timing: seed 0, uwot then actionet, twice (A B A B)
python $B --timing --engines uwot,actionet --datasets scale_subset_25k,scale_subset_200k --threads 1,4,14 \
    --timing-reps 2 --out $G --coords-dir data/pl_gate $COMMON
python $B --timing --timing-name timing_approx_pow --datasets scale_subset_25k,scale_subset_200k --threads 1,14 \
    --timing-reps 2 --out $G --coords-dir data/pl_gate $COMMON --timing-arms \
    '[{"name": "approx_pow_true", "engine": "actionet"}, {"name": "approx_pow_false", "engine": "actionet", "layout_kwargs": {"approx_pow": false}}]'
# 3. variants, 14 threads, seeds 0-2 (largevis: both engines, 25k only)
V="--threads 14 --seeds 0,1,2 --max-coords-kb 0 $COMMON"
python $B --engines actionet --datasets small_full,scale_subset_25k,scale_subset_200k $V \
    --out $G/variants/eta1 --coords-dir data/pl_gate/variants/eta1 --set-env ACTIONET_LAYOUT_ATTRACTION_SCALE=1
python $B ... --out $G/variants/sgd_batch ... --layout-kwargs '{"opt_method": "sgd"}'     # also alpha 0.01, 0.001
python $B ... --out $G/variants/sgd_inplace ... --layout-kwargs '{"batch": false}'
python $B ... --out $G/variants/approx_pow_false ... --layout-kwargs '{"approx_pow": false}'
python $B --engines uwot,actionet --datasets scale_subset_25k $V --out $G/variants/largevis \
    --coords-dir data/pl_gate/variants/largevis --layout-kwargs '{"method": "largevis"}'
# (batch SGD alpha 0.1 and 0.0001: scale_subset_25k only)
# 4. step sizes (observer built as below); in-place on one thread, so that the replay is exact
python $B --step-size --observer <binary> --datasets <ds> --seeds 0 --threads 14 \
    --step-modes adam,sgd,sgd@0.1,sgd@0.01,sgd@0.001 --out $G --coords-dir data/pl_gate --cache-dir $CACHE
python $B --step-size --observer <binary> --datasets <ds> --seeds 0 --threads 1 --step-modes inplace ...
# 5. figures, and the summary
python $B --figures --datasets small_full,scale_subset_25k,scale_subset_200k --out $G --coords-dir data/pl_gate \
    --cache-dir $CACHE --reference-coords ../actionet-python-umap-ref/data/pl_reference
python $B --summarize-only --out $G --coords-dir data/pl_gate --reference $REF
```

The script's `--step-size` mode, which ran the observer, was removed on 2027-01-02, and the engines it compared
before that; the last commit with the mode is `478915c`. The script also refuses this directory as `--out` now.

**The step-size observer** is `step_size_observer.cpp`. It replays the engine of the gate (libactionet `30586c1`); PL.6
removed batch SGD (`sgd_pass`) and the approximate power, so it no longer compiles against later engines, and the `sgd`
step modes and batch-SGD variants of the commands below apply to the gate's engine only. The engine has no per-epoch hook, so this small
program replays `layoutUmap`'s epoch loop with the engine's own internal stages: `prepare_edges`,
`batch_gradient`, `adam_pass` / `sgd_pass` and `inplace_epoch`, from `_umap_engine.hpp`. After each epoch
it records the step statistics. It then runs `layoutUmap` on the same inputs and compares the bytes, and
every replay matches the engine exactly (`replay = engine` in the table). It was compiled with the
build's flags from `compile_commands.json` and linked against the build's `libactionet.a`:

```bash
clang++ <the flags of umap_layout.cpp> -I src/libactionet/src step_size_observer.cpp -o step_size_observer \
    build/cp314-cp314-macosx_27_0_arm64/src/libactionet/libactionet.a -L/opt/homebrew/opt/libomp/lib -lomp \
    -framework Accelerate -L/opt/homebrew/lib -lhdf5
```

## Machine load

- **Quality runs:** these overlapped with other agents' builds. During the 200k run at 1 thread,
  seed 1, the 1-minute load average reached about 50, and other processes kept 9.4 cores busy on average.
  Their wall times (the "Wall time of the quality runs" table) are not used for the check. Their
  coordinates do not depend on load.
- **Interleaved timing:**
  - Each run records its load averages and `external_busy_cores`: the machine's busy CPU time minus the
    run's own, divided by its wall time. The idle machine shows about 0.4-0.7 cores (desktop
    processes).
  - Before each pair, the script waited until the 1-minute load average was at most 4. A pair
    would have been repeated if other processes had kept more than 4 cores busy during it. The 1-minute
    load average rises with the run's own threads, so it cannot serve for this.
  - All 20 pairs (12 engine pairs, 8 `approx_pow` pairs) ran with at most 0.74 external cores, and
    none was repeated. The waits before a pair were 0-165 s.
  - The two repeats of a run differ by 0.6% at the median, and by at most 8% (uwot, 25k 3D at 14
    threads, 1.28 s against 1.39 s).
- **Variants:** some ran while other agents were building (load averages up to about 38). Only their
  quality is used.

## Results

### Quality (PL.5): 18 of 18 rows pass

The new mean is at least uwot's mean minus `max(0.01, 2 x uwot's seed sd)`, pooled over threads 1, 4
and 14 and seeds 0-2. The margin is 0.01 in every row. The two engines differ by -0.0006 to +0.0023.
The smallest slack is **+0.0094**, at `small_full` 2D and `scale_subset_25k` 2D neighborhood
preservation. The full table is in `summary.md`, "PL.5 checks against uwot".

| dataset | dims | neighborhood pres. (uwot / actionet) | label purity | trustworthiness |
|---|---|---|---|---|
| small_full | 2D | 0.2529 / 0.2524 | 0.9957 / 0.9960 | 0.9640 / 0.9635 |
| small_full | 3D | 0.3627 / 0.3650 | 0.9961 / 0.9960 | 0.9788 / 0.9789 |
| scale_subset_25k | 2D | 0.1489 / 0.1483 | 0.9938 / 0.9937 | 0.9740 / 0.9741 |
| scale_subset_25k | 3D | 0.2360 / 0.2377 | 0.9973 / 0.9971 | 0.9846 / 0.9846 |
| scale_subset_200k | 2D | 0.0418 / 0.0418 | 0.9597 / 0.9602 | 0.9483 / 0.9486 |
| scale_subset_200k | 3D | 0.1084 / 0.1089 | 0.9981 / 0.9982 | 0.9843 / 0.9843 |

### Wall time (PL.5): no slower than uwot in every case

Median of two interleaved runs, in seconds (uwot / actionet, and the ratio):

| dataset | dims | 1 thread | 4 threads | 14 threads |
|---|---|---|---|---|
| 25k | 2D | 14.09 / 12.16 (0.86) | 5.57 / 3.19 (0.57) | 2.47 / 1.36 (0.55) |
| 25k | 3D | 8.00 / 6.87 (0.86) | 3.21 / 1.80 (0.56) | 1.33 / 0.76 (0.57) |
| 200k | 2D | 254.57 / 220.01 (0.86) | 107.25 / 61.31 (0.57) | 38.58 / 25.59 (0.66) |
| 200k | 3D | 144.82 / 124.31 (0.86) | 61.48 / 33.85 (0.55) | 23.44 / 14.90 (0.64) |

### Memory (PL.5)

2D dRSS at 200k: **1.81 GB** for actionet against **11.75 GB** for uwot, 6.5 times less. At 25k it is
108 MB against 697 MB. The peak RSS of a whole 200k run, with the inputs loaded, is 3.1 GB against
13.0 GB.

### Determinism (PL.5)

The new engine's batch output is bitwise equal at 1, 4 and 14 threads, for every dataset, seed and
dimension (18 of 18 rows in `summary.md`).
- The interleaved timing reruns give the same bytes as the quality runs.
- **uwot is unchanged (T0):** the uwot timing runs give the bytes of the `PL_reference` runs, at every
  thread count on 25k and 200k.

### §16.3 obligations

- **Attraction factor.** η = 1 (`ACTIONET_LAYOUT_ATTRACTION_SCALE=1`) also passes all 18 rows, with a
  smallest slack of +0.0064 against +0.0094 for η = 2.
  - The η = 1 results move in both directions. 200k 2D label purity is +0.0041; 25k 2D label purity is
    -0.0034; 200k 3D neighborhood preservation is -0.0025; `small_full` 2D trustworthiness is +0.0036.
  - η = 2 stays within 0.0023 of uwot everywhere.
  - Neither value is better on every row. The data support keeping η = 2, the default, for the reason of
    §7.2.
- **Batch SGD** (`opt_method="sgd"`, `batch=True`).
  - At the default step (α = 1), the layouts break down. 25k 2D label purity is 0.557 against
    0.994, and every row fails.
  - Smaller steps help, with the best at α = 0.01: 12 of 18 rows pass, and the largest shortfall is 25k
    2D label purity, 0.9709 against 0.9938.
  - The tested steps, with 25k 2D label purity: α = 0.1 gives 0.778, α = 0.001 gives 0.805, and α = 1e-4
    gives 0.571.
  - No tested α matches batch Adam.
- **In-place SGD** (`batch=False`, 14 threads, Hogwild).
  - 13 of 18 rows pass. In 3D it loses neighborhood preservation (25k 0.204 against 0.236), and in 2D it
    loses a little on `small_full` and 25k.
  - In 2D at 200k it is much better than both batch engines: label purity 0.998 against 0.960, and
    trustworthiness 0.972 against 0.948.
  - It is about four times slower than batch mode: 103 s against 25.6 s for 200k 2D at 14 threads.
- **Step sizes per epoch** (`step_size/`; `summary.md`, "Step sizes per epoch").
  - Batch Adam's steps are at most 1.0 layout standard deviations (SD), in epoch 0. They are about
    0.16-0.18 SD in the middle epoch and 0.003-0.004 SD in the last.
  - Batch SGD at α = 1 moves coordinates by up to 2,060, 8,160 and 24,000 SD in epoch 1 (the 99th
    percentile is 1,400, 5,500 and 12,700), for `small_full`, 25k and 200k. That is the epoch in which
    most edges first fall due. The steps scale with α and with the graph degree.
  - At α = 0.01, epoch 1 still reaches 22, 82 and 275 SD, and the later epochs are small. A per-epoch
    α cannot fix both ends. This is why no α matches Adam.
  - In-place SGD peaks at 17-22 SD in epoch 1.
  - So batch SGD's steps exceed the layout's scale. As §16.3 asks, a recommended α for batch SGD should
    go into `_layout_actionet.py` and the docstring: **α = 0.01 is the best tested value**, and batch Adam
    should be preferred.
- **`approx_pow`.**
  - Timing: `approx_pow=False` is 2% faster at 1 thread, on both datasets and both dimensions. At 14
    threads it is 4% faster at 25k 2D and 7% slower at 200k 2D; the 3D ratios are 0.98 and 1.01.
  - Quality is within 0.0005 of the default in every row (`variants/approx_pow_false`).
  - There is no consistent speed difference, so under §5.5 the flag becomes a no-op.
- **`largevis`**, 25k, seeds 0-2, 14 threads, both engines.
  - The new engine matches uwot: neighborhood preservation 0.1486 against 0.1476 (2D) and 0.1739 against
    0.1716 (3D); label purity and trustworthiness within 0.0002. Every row passes the PL.5 margin.
  - It is 2.8 times faster (0.68 s against 1.89 s, 2D).
  - It does not lag uwot, so the degree^0.75 negatives of §5.4 (Q2) need no revisit.

### Visual review

`figures/<dataset>_{2d,3d}.png` show uwot (left) and actionet (right) for seed 0 at 14 threads, colored
by the label key. The 3D figures show axes 1-2 and 1-3. The 200k figures plot a fixed random subset of
60,000 cells. The PNGs use a 256-color palette and are 55-238 KB. Up to rotation and reflection, the
layouts show the same clusters in the same arrangement.

## Other observations

- The engine is silent with `verbose=False`; its logs hold only the benchmark's own lines. uwot prints
  `Optimization finished`.
- The engine's fitted curve for spread = min_dist = 1 is a = 0.1149666, b = 1.9292938. The
  scipy-based `PL_reference/ab_grid.json` gives 0.1149758 and 1.9292370, a relative difference of 8e-5
  and 3e-5, inside the rtol of 1e-3 of the PL.3 test.

## Files

| path | content |
|---|---|
| `summary.md`, `summary.json` | all tables: per thread count, pooled, determinism, PL.5 checks, interleaved timing, variants, step sizes |
| `runs/` | the 27 quality runs of the new engine (metrics per dimension, wall time, RSS, load) |
| `timing/`, `timing_approx_pow/` | the interleaved runs (`rep<r>/<arm>/runs/`), `arms.json` and the pair log `attempts.jsonl` |
| `variants/<name>/` | the variant run sets, each with its own summary against the uwot reference |
| `step_size/` | per-epoch step statistics of each mode; `step_size_observer.cpp` is the replay program |
| `figures/` | the side-by-side PNGs |
| `coords_small_full.npz` | the new engine's `small_full` coordinates (one array per seed and dimension; identical at all thread counts) |
| `SHA256SUMS` | SHA-256 of all 266 coordinate files under `data/pl_gate/` (runs, timing, variants) |

The other coordinates (422 MB) and the observer's inputs (961 MB) stay under the gitignored `data/pl_gate/`.
As in `PL_reference`, these files were added with `git add -f`.

# PL Linux check (2027-01-01, Xeon 8581C, 48 threads)

Results and findings: `plans/core_cleanup/linux_mkl/PL_LINUX_RESULTS.md`. Build: `dev-core-cleanup` at `4ba48b8` / `d05e2d4`, GCC 13 with
OpenBLAS unless named. Coordinates, logs and the input caches: `/data/actionet_pl_check/` on the server.

- `quality/`: step 2 on `small_full`, `scale_subset_25k`, `scale_subset_200k` (both engines, threads 1, 4, 16, 48, seeds 0-2), and in `summary.md`,
  "Interleaved timing", step 3 (threads 1, 16, 48); `coords_small_full.npz` has the Linux coordinates of step 4.
- `atlas/`: step 2 on the atlas (threads 16, 48, seeds 0, 1). `atlas_e200/`, `atlas_e400/`: step 3b.
- `goldens/`: the classification of `layout_actionet` and `colors_actionet` against the macOS goldens, per build, fed and unfed.
- `step4_cross_platform.md`: step 4. `speed_probe.txt`: Finding 1 (25k, one thread, uwot with and without `approx_pow`, portable and `-march=native`).
- `build_info/`: `build_info()` of the six builds. `inputs/`: `prep.json` of each input cache; the atlas's records how it was built (Finding 3).
- `faster_power/`: the follow-up to Finding 1 (parent `88a04fe`, libactionet `05ce89c`, full build): the new engine's quality and
  determinism at threads 4, 16, 48 against this check's uwot runs (`--reference`), the interleaved timing against uwot, and one atlas run.
- `scripts/`: the environment (`env.sh`), the suites, the golden captures, the benchmark commands (`step2.sh`), the atlas cache
  (`prep_atlas_backed.py`), step 4 and the speed probe.

```bash
B=tests/benchmark_layout_quality.py; R=/data/actionet_pl_check/results; W=/data/actionet_pl_check/work
export ACTIONET_ATLAS_H5AD=/data/tau_project/tmp/adata_agg_ALL_fil.h5ad ACTIONET_ATLAS_LABEL_KEY=full_label
python tests/benchmark_results/core_cleanup/PL_linux/scripts/prep_atlas_backed.py . $W/pl_cache/atlas 48   # the other caches build themselves
python $B --engines uwot,actionet --datasets small_full,scale_subset_25k,scale_subset_200k --threads 1,4,16,48 --seeds 0,1,2 \
    --out $R/pl_linux --coords-dir $W/pl_coords --cache-dir $W/pl_cache
python $B --engines uwot,actionet --datasets atlas --threads 16,48 --seeds 0,1 --out $R/pl_linux_atlas --coords-dir $W/pl_coords --cache-dir $W/pl_cache
python $B --timing --engines uwot,actionet --datasets scale_subset_25k,scale_subset_200k --threads 1,16,48 --timing-reps 2 \
    --out $R/pl_linux --coords-dir $W/pl_coords --cache-dir $W/pl_cache
for e in 200 400; do python $B --engines actionet --datasets atlas --threads 48 --seeds 0 --epochs $e \
    --out $R/pl_linux_atlas_e$e --coords-dir $W/pl_coords_e$e --cache-dir $W/pl_cache; done
```

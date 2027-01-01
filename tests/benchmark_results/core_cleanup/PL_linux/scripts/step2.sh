#!/bin/bash
# step2.sh <small|atlas>: section 2 of PL_LINUX_CHECK.md in the GCC/OpenBLAS build
. /data/actionet_pl_check/work/env.sh gcc; cd $S; RESULTS=$R; WORK=$W
export ACTIONET_ATLAS_H5AD=/data/tau_project/tmp/adata_agg_ALL_fil.h5ad ACTIONET_ATLAS_LABEL_KEY=full_label PYTHONUNBUFFERED=1
case $1 in
  small) $PY tests/benchmark_layout_quality.py --engines uwot,actionet \
      --datasets small_full,scale_subset_25k,scale_subset_200k --threads 1,4,16,48 --seeds 0,1,2 \
      --out $RESULTS/pl_linux --coords-dir $WORK/pl_coords --cache-dir $WORK/pl_cache;;
  atlas) $PY tests/benchmark_layout_quality.py --engines uwot,actionet \
      --datasets atlas --threads 16,48 --seeds 0,1 \
      --out $RESULTS/pl_linux_atlas --coords-dir $WORK/pl_coords --cache-dir $WORK/pl_cache;;
  timing) $PY tests/benchmark_layout_quality.py --timing --engines uwot,actionet \
      --datasets scale_subset_25k,scale_subset_200k --threads 1,16,48 --timing-reps 2 \
      --out $RESULTS/pl_linux --coords-dir $WORK/pl_coords --cache-dir $WORK/pl_cache;;
  epochs) for e in 200 400; do
      $PY tests/benchmark_layout_quality.py --engines actionet --datasets atlas --threads 48 --seeds 0 --epochs $e \
          --out $RESULTS/pl_linux_atlas_e$e --coords-dir $WORK/pl_coords_e$e --cache-dir $WORK/pl_cache; done;;
esac

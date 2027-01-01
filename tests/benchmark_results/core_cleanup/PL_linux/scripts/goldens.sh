#!/bin/bash
# goldens.sh <variant>: capture layout_actionet and colors_actionet for synthetic_small, fed and unfed, and classify both
. /data/actionet_pl_check/work/env.sh $1; cd $S; G=$R/goldens; mkdir -p $G
export ACTIONET_HARNESS_QUIET=1 OMP_NUM_THREADS=1
for mode in fed unfed; do
  F=(); [ $mode = fed ] && F=(--feed-from tests/core_cleanup/goldens)
  export ACTIONET_HARNESS_SCRATCH=$SC/tmp/g_${v}_$mode; mkdir -p $ACTIONET_HARNESS_SCRATCH
  $PY tests/core_cleanup/capture_goldens.py --dataset synthetic_small --steps layout_actionet,colors_actionet \
      --out $W/g_linux_${v}_$mode "${F[@]}" > $G/capture_${v}_$mode.log 2>&1 || { echo "$v $mode capture failed"; tail -5 $G/capture_${v}_$mode.log; }
  $PY tests/core_cleanup/capture_goldens.py --classify $W/g_linux_${v}_$mode tests/core_cleanup/goldens -v > $G/classify_${v}_$mode.txt 2>&1
  echo "== $v $mode"; grep -E "layout_actionet|colors_actionet" $G/classify_${v}_$mode.txt | head -4
done

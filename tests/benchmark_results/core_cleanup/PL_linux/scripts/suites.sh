#!/bin/bash
# suites.sh <out name> <slots> <cpus per slot> <variant>...: every test file and mode as a job of its own, one queue for all variants.
# Modes: default (engine default), actionet (ACTIONET_LAYOUT_ENGINE=actionet), cc (tests/core_cleanup without the marker filter).
# The nouwot variant runs the default mode only.
export O=/data/actionet_pl_check/results/$1 N=$3; n=$2; shift 3; rm -rf $O; mkdir -p $O
job() { IFS=: read var mode f <<< "$1"; . /data/actionet_pl_check/work/env.sh $var; cd $S
  id=${mode}_$(echo ${f#tests/} | tr '/ ' '__'); d=$O/$var; mkdir -p $d $SC/tmp/$var.$id; c=$((SLOT*N))
  M=(-m "not benchmark"); [ $mode = actionet ] && export ACTIONET_LAYOUT_ENGINE=actionet; [ $mode = cc ] && M=()
  export TMPDIR=$SC/tmp/$var.$id ACTIONET_HARNESS_SCRATCH=$SC/tmp/$var.$id/h
  t=$SECONDS; taskset -c $c-$((c+N-1)) $PY -m pytest $f -q "${M[@]}" -p no:cacheprovider -rfEsxX --tb=short > $d/$id.log 2>&1; echo "$? $((SECONDS-t))" > $d/$id.res; rm -rf $TMPDIR; }
export -f job
for v in $*; do . /data/actionet_pl_check/work/env.sh $v; cd $S
  files=$(find tests -name 'test_*.py' -not -path '*/_old/*' -printf '%s %p\n' | sort -rn | cut -d' ' -f2)
  for f in $files; do echo $v:default:$f; [ $v = nouwot ] || echo $v:actionet:$f; done
  [ $v = nouwot ] || for f in $(ls tests/core_cleanup/test_*.py); do echo $v:cc:$f; done; done > $O/jobs
echo "$(wc -l < $O/jobs) jobs"; time xargs -a $O/jobs -P $n --process-slot-var=SLOT -I{} bash -c 'job {}'
for v in $*; do echo "== $v"; python3 /data/actionet_p8_check/scratch/wrapup/count.py $O/$v; echo "exit codes: $(cut -d' ' -f1 $O/$v/*.res | sort | uniq -c | tr '\n' ' ')"; grep -h "^FAILED\|^ERROR" $O/$v/*.log | cut -c1-230; done

# Source with a variant: gcc | clang | mkl | nouwot (pip environments), cf (conda-forge, one libhdf5).
v=$1; W=/data/actionet_pl_check/work; R=/data/actionet_pl_check/results; SC=/data/actionet_pl_check/scratch
for x in $(env | grep -i "oneapi\|intel\|mkl\|conda" | cut -d= -f1); do unset "$x"; done; unset LD_LIBRARY_PATH PYTHONPATH SETVARS_COMPLETED CC CXX
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin TMPDIR=$SC/tmp PIP_CACHE_DIR=$SC/pip_cache
export ACTIONET_BENCHMARK_DATA_DIR=/data/actionet_benchmark
CM="-DBLA_VENDOR=OpenBLAS -DLIBACTIONET_OPENMP_RUNTIME=GNU"; PY=$W/venv_$v/bin/python; S=$W/src_$v
case $v in
  clang) export CC=clang CXX=clang++; CM="-DBLA_VENDOR=OpenBLAS -DLIBACTIONET_OPENMP_RUNTIME=LLVM";;
  mkl) CM="-DBLA_VENDOR=Intel10_64_dyn -DLIBACTIONET_OPENMP_RUNTIME=INTEL";;
  nouwot) CM="$CM -DLIBACTIONET_WITH_UWOT=OFF";;
  native) CM="$CM -DCMAKE_CXX_FLAGS=-march=native -DCMAKE_C_FLAGS=-march=native";;
  cf) E=$W/cf_env2; PY=$E/bin/python; export CONDA_PREFIX=$E PATH=$E/bin:$PATH
      CM="-DBLA_VENDOR=OpenBLAS -DCMAKE_PREFIX_PATH=$E -DHDF5_ROOT=$E";;
esac
[ $v = cf ] || export PATH=$W/venv_$v/bin:$PATH

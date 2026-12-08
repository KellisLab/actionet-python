# P2 on Linux: build, ABI and runtime checks, and the library-LTO gate

This checks the P2 build and ABI changes on one Linux machine, ideally the 24-core Xeon used for the P1 check, so the numbers compare with `P1_LINUX_RESULTS.md`. It answers five questions:

- Do the GCC builds (OpenBLAS with libgomp, MKL through `mkl_rt` with libiomp5) compile every translation unit with OpenMP, link one OpenMP runtime, and export only a few symbols?
- Optionally: do Clang with `AUTO` and GCC with the LLVM runtime link libomp alone, and does Clang with the GNU runtime fail at configure?
- Does the MKL build select its threading layer at import, and import without the oneAPI environment?
- Do the tests pass without `HDF5_USE_FILE_LOCKING`, both with pip h5py (two libhdf5 copies) and in a conda-forge environment with one shared libhdf5?
- Is library LTO slower on Linux? This is the Linux half of the P2.5 gate; on macOS it was neutral.

macOS results for comparison are in [RESULTS.md](../RESULTS.md) ("P2 - Build and ABI hygiene") and `tests/benchmark_results/core_cleanup/P2_build_perf.md`.

| Build | BLAS | OpenMP | Purpose |
|---|---|---|---|
| `openblas` | system OpenBLAS | libgomp | Default build: checks, tests, LTO gate baseline |
| `openblas_liblto` | system OpenBLAS | libgomp | `ACTIONET_ENABLE_LIBRARY_LTO=ON`: `-Wodr`, `gcc-ar`, LTO gate |
| `mkl_iomp` | MKL `mkl_rt` | libiomp5 | MKL layer selection, RPATH, tests |
| `mkl_gomp` | MKL `mkl_rt` | libgomp | The case P2.7 fixes: MKL must use its GNU layer and not load libiomp5 |
| `clang_openblas` (optional) | system OpenBLAS | libomp | Clang on Linux; needs `clang` and `libomp-dev` |
| `clang_auto` (optional) | system OpenBLAS | libomp | Clang with `AUTO`, which must select LLVM; needs `clang` and `libomp-dev` |
| `gcc_llvm` (optional) | system OpenBLAS | libomp | GCC with `LIBACTIONET_OPENMP_RUNTIME=LLVM`, which must link libomp alone; needs `libomp-dev` |
| `cf` | conda-forge OpenBLAS | conda libgomp | One libhdf5 shared by h5py and `_core` |

All builds use the same source checkout: the P2 tip of `core-cleanup/p2-build-abi` in both repos, that is, the commits that contain this file.

**Budget:** about 2 hours, half of it the LTO gate. The machine needs about 16 GB of RAM, about 10 GB of free scratch space, and the dataset `scale_subset_25k.h5ad`.

## 1. Setup

You need:

- git and conda (or mamba);
- Python 3.12 or newer with `venv`;
- GCC with OpenMP, the HDF5 C library and headers (1.10.7 or newer, not 1.12.0), and OpenBLAS;
- oneAPI MKL and the Intel OpenMP runtime (`libiomp5`), loaded with `setvars.sh` or a module.

Run this block in every shell used below. Use `tmux` or `screen` for section 9.

```bash
export WORK=$HOME/actionet_p2_check                   # source, venvs and build trees
export OUT=$HOME/actionet_p2_check_results            # everything to send back
export ACTIONET_BENCHMARK_DATA_DIR=/path/to/datasets  # holds scale_subset_25k.h5ad
export ACTIONET_HARNESS_SCRATCH=/path/to/scratch      # about 10 GB free
export ONEAPI_SETVARS=/opt/intel/oneapi/setvars.sh    # or your module's equivalent
export P1_RESULTS=/path/to/p1_check/results           # optional: the P1 check's results/ directory (section 7)
unset ACTIONET_BACKED_IO_ENGINE HDF5_USE_FILE_LOCKING MKL_THREADING_LAYER MKL_INTERFACE_LAYER
SRC=$WORK/src
mkdir -p "$WORK" "$OUT/lto" "$ACTIONET_HARNESS_SCRATCH"
```

Unlike the P1 check, do **not** set `HDF5_USE_FILE_LOCKING`; P2 removed the need for it, and that is one of the things being checked. Load oneAPI only where a step says so, inside a subshell.

## 2. Get the source (about 2 minutes)

If both branches are on GitHub:

```bash
git clone --recurse-submodules -b core-cleanup/p2-build-abi https://github.com/KellisLab/actionet-python.git "$SRC"
```

If they are not pushed, make git bundles on the Mac, copy them to `$HOME` on the Linux machine, and clone from them. The bundles keep the history, so `build_info()` still reports the git SHAs:

```bash
# On the Mac, from the actionet-python checkout
git bundle create /tmp/actionet_p2_parent.bundle core-cleanup/p2-build-abi
git -C src/libactionet bundle create /tmp/actionet_p2_libactionet.bundle core-cleanup/p2-build-abi

# On the Linux machine
git clone -b core-cleanup/p2-build-abi ~/actionet_p2_parent.bundle "$SRC"
git -C "$SRC" config submodule.src/libactionet.url ~/actionet_p2_libactionet.bundle
git -C "$SRC" -c protocol.file.allow=always submodule update --init
```

Record the system and the commits:

```bash
{ uname -a; lscpu; free -g; nproc; gcc --version | head -1; cmake --version | head -1; python3 --version
  git -C "$SRC" log --oneline -1; git -C "$SRC/src/libactionet" log --oneline -1
} > "$OUT/system.txt" 2>&1
```

## 3. Builds (about 10 minutes)

Each build gets its own venv and CMake build directory. The build log keeps the full configure and compile output.

```bash
build() {  # build <name> <CMake args...>
    local name=$1; shift
    python3 -m venv "$WORK/venv_$name"
    "$WORK/venv_$name/bin/python" -m pip install -q -U pip
    CMAKE_ARGS="$*" "$WORK/venv_$name/bin/python" -m pip install -v "$SRC[dev]" \
        -Cbuild-dir="$WORK/build_$name" > "$OUT/build_$name.log" 2>&1
    echo "$name install exit $?"
    "$WORK/venv_$name/bin/python" -m pip freeze > "$OUT/pip_freeze_$name.txt"
}

build openblas        -DBLA_VENDOR=OpenBLAS -DLIBACTIONET_OPENMP_RUNTIME=GNU
build openblas_liblto -DBLA_VENDOR=OpenBLAS -DLIBACTIONET_OPENMP_RUNTIME=GNU -DACTIONET_ENABLE_LIBRARY_LTO=ON
( source "$ONEAPI_SETVARS" > /dev/null
  build mkl_iomp -DBLA_VENDOR=Intel10_64_dyn -DLIBACTIONET_OPENMP_RUNTIME=INTEL
  build mkl_gomp -DBLA_VENDOR=Intel10_64_dyn -DLIBACTIONET_OPENMP_RUNTIME=GNU )
# Optional:
CC=clang CXX=clang++ build clang_openblas -DBLA_VENDOR=OpenBLAS -DLIBACTIONET_OPENMP_RUNTIME=LLVM
CC=clang CXX=clang++ build clang_auto -DBLA_VENDOR=OpenBLAS
build gcc_llvm -DBLA_VENDOR=OpenBLAS -DLIBACTIONET_OPENMP_RUNTIME=LLVM
```

`BLA_VENDOR=Intel10_64_dyn` selects `mkl_rt`. Without it, MKL auto-detection picks the explicit `mkl_intel_lp64` + `mkl_intel_thread` + `mkl_core` link line (as in the P1 MKL build), where the threading layer is fixed at link time and the import-time selection does not apply.

## 4. Build checks (about 5 minutes)

Run outside the oneAPI environment, so `ldd` and `import actionet` also test the MKL builds' RPATH. Drop the optional builds you skipped (`clang_openblas`, `clang_auto`, `gcc_llvm`) from the list.

```bash
cat > "$OUT/omp_tus.py" <<'EOF'
import json, sys
cmds = json.load(open(sys.argv[1]))
def has_omp(c):
    s = c.get("command") or " ".join(c.get("arguments", []))
    return "-fopenmp" in s
for label, part in (("binding", "/src/actionet/bindings/"), ("library", "/src/libactionet/src/")):
    tus = [c for c in cmds if part in c["file"]]
    print(f"{label} TUs with -fopenmp: {sum(map(has_omp, tus))}/{len(tus)}")
EOF

BUILDS="openblas openblas_liblto mkl_iomp mkl_gomp clang_openblas clang_auto gcc_llvm"
for b in $BUILDS; do
    V=$WORK/venv_$b; L=$OUT/build_$b.log
    CORE=$(ls "$V"/lib/python3*/site-packages/actionet/_core*.so)
    { echo "== $b"
      python3 "$OUT/omp_tus.py" "$WORK/build_$b/compile_commands.json"
      echo "exported symbols: $(nm -D --defined-only "$CORE" | wc -l)"
      nm -D --defined-only "$CORE"
      echo "GNU unique symbols: $(nm -D "$CORE" | awk '$2 == "u"' | wc -l)"
      ldd "$CORE"
      grep -E 'ACTIONET_CXX_HAS_FNO_GNU_UNIQUE|ACTIONET_LINKER_HAS_EXCLUDE_LIBS' "$L"
      echo "libgomp fallback warnings: $(grep -c 'GNU OpenMP (libgomp) not found' "$L")"
      grep -E 'AUTO OpenMP:|OpenMP runtime: |libomp not found' "$L"
      echo "ODR warnings: $(grep -cE 'Wodr|One Definition Rule' "$L")"
      echo "gcc-ar lines: $(grep -c 'gcc-ar' "$L")"
      grep -E 'BLAS vendor:|HDF5 version:|More than one OpenMP runtime|MKL link line uses|threading layer and LP64' "$L"
    } > "$OUT/check_$b.txt" 2>&1
    (cd "$OUT" && "$V/bin/python" -c "import actionet; actionet.build_info(print_=True)") > "$OUT/build_info_$b.txt" 2>&1
done
head -n 4 "$OUT"/check_*.txt
```

Runtime check. This runs a small pipeline, then reports the MKL layer status and the OpenMP, BLAS and HDF5 libraries actually loaded:

```bash
cat > "$OUT/runtime_check.py" <<'EOF'
import sys
sys.path.insert(0, sys.argv[1] + "/tests/core_cleanup")
import actionet, harness
a = harness.make_synthetic_adata()
harness.op_normalize(a)
harness.op_reduce(a, "auto", threads=4)
harness.op_run_action(a, threads=4)
harness.op_build_network(a, threads=4, variant="kstar")
bi = actionet.build_info()
for key in ("mkl_threading_layer", "mkl_interface_layer"):
    print(f"{key}: {bi['blas'][key]}")
print("loaded OpenMP runtimes:", bi["openmp"]["loaded_runtimes"])
print("loaded libhdf5:", bi["hdf5"]["loaded_libraries"])
keys = ("mkl", "blas", "lapack", "gomp", "iomp", "libomp", "hdf5")
libs = sorted({l.split()[-1] for l in open("/proc/self/maps") if any(k in l.split()[-1] for k in keys)})
print("LOADED LIBRARIES:", *libs, sep="\n  ")
EOF
for b in $BUILDS; do
    (cd "$OUT" && "$WORK/venv_$b/bin/python" runtime_check.py "$SRC") > "$OUT/runtime_$b.txt" 2>&1
done
```

## 5. MKL layer checks (about 2 minutes)

The MKL builds select MKL's threading layer at import (INTEL for libiomp5, GNU for libgomp) and the LP64 interface, unless the environment sets them. If another package has already initialized MKL, the selection cannot take effect and `build_info()` must say so instead of failing. The block below simulates that by initializing the same `libmkl_rt` with the sequential layer before importing actionet. If an MKL-linked numpy for this Python is at hand, also repeat it with `import numpy; numpy.ones((64, 64)) @ numpy.ones((64, 64))` in place of the `ctypes` lines.

```bash
for b in mkl_iomp mkl_gomp; do
    V=$WORK/venv_$b/bin/python
    CORE=$(ls "$WORK/venv_$b"/lib/python3*/site-packages/actionet/_core*.so)
    MKLRT=$(ldd "$CORE" | awk '/libmkl_rt/ {print $3}')
    (cd "$OUT" && "$V" - "$MKLRT" <<'EOF'
import ctypes, sys
mkl = ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL)
mkl.MKL_Set_Threading_Layer(1)        # SEQUENTIAL, as another MKL user might choose
x = (ctypes.c_double * 2)(1.0, 2.0)
mkl.cblas_ddot.restype = ctypes.c_double
mkl.cblas_ddot(2, x, 1, x, 1)         # first MKL call: the layer is now fixed
import actionet
print(actionet.build_info()["blas"]["mkl_threading_layer"])
EOF
    ) > "$OUT/mkl_preinit_$b.txt" 2>&1
    (cd "$OUT" && MKL_THREADING_LAYER=SEQUENTIAL "$V" -c \
        'import actionet; print(actionet.build_info()["blas"]["mkl_threading_layer"])') > "$OUT/mkl_env_$b.txt" 2>&1
done
cat "$OUT"/mkl_preinit_*.txt "$OUT"/mkl_env_*.txt
```

## 6. Configure checks and the C++ tests (about 5 minutes)

```bash
# ILP64 BLAS is rejected at configure time
( source "$ONEAPI_SETVARS" > /dev/null
  cmake -S "$SRC/src/libactionet" -B "$WORK/cfg_ilp64" -DBLA_VENDOR=Intel10_64ilp > "$OUT/cfg_ilp64.log" 2>&1
  echo "ilp64 configure exit $? (expect non-zero)"
  # An explicit MKL link line whose threading library does not match the OpenMP runtime
  cmake -S "$SRC/src/libactionet" -B "$WORK/cfg_mixed" -DMKL_THREADING=INTEL -DLIBACTIONET_OPENMP_RUNTIME=GNU \
      > "$OUT/cfg_mixed.log" 2>&1
  echo "mixed configure exit $?" )
grep -n 'ILP64' "$OUT/cfg_ilp64.log" | head -3
grep -n -A3 'MKL link line uses\|More than one OpenMP runtime' "$OUT/cfg_mixed.log"

# Optional (needs clang): Clang with the GNU runtime is rejected
CC=clang CXX=clang++ cmake -S "$SRC/src/libactionet" -B "$WORK/cfg_clang_gnu" -DBLA_VENDOR=OpenBLAS \
    -DLIBACTIONET_OPENMP_RUNTIME=GNU > "$OUT/cfg_clang_gnu.log" 2>&1
echo "clang+GNU configure exit $? (expect non-zero)"
grep -m1 -A2 'LIBACTIONET_OPENMP_RUNTIME=GNU is not supported' "$OUT/cfg_clang_gnu.log"

# Library-only builds: with HDF5 (includes the held-file locking tests) and without
for h in ON OFF; do
    cmake -S "$SRC/src/libactionet" -B "$WORK/cpp_hdf5_$h" -DCMAKE_BUILD_TYPE=Release -DBLA_VENDOR=OpenBLAS \
        -DLIBACTIONET_OPENMP_RUNTIME=GNU -DLIBACTIONET_ENABLE_HDF5=$h -DLIBACTIONET_BUILD_TESTS=ON > "$OUT/cpp_hdf5_$h.log" 2>&1 &&
    cmake --build "$WORK/cpp_hdf5_$h" -j >> "$OUT/cpp_hdf5_$h.log" 2>&1 &&
    ctest --test-dir "$WORK/cpp_hdf5_$h" --output-on-failure >> "$OUT/cpp_hdf5_$h.log" 2>&1
    echo "C++ HDF5=$h exit $?"; grep 'tests passed' "$OUT/cpp_hdf5_$h.log"
done

# The Python build refuses HDF5=OFF early, with a clear message
CMAKE_ARGS="-DLIBACTIONET_ENABLE_HDF5=OFF" "$WORK/venv_openblas/bin/python" -m pip wheel --no-deps -w "$WORK/wheel_nohdf5" \
    "$SRC" -Cbuild-dir="$WORK/build_py_nohdf5" > "$OUT/py_nohdf5.log" 2>&1
echo "python HDF5=OFF exit $? (expect non-zero)"; grep -m1 -A1 'LIBACTIONET_ENABLE_HDF5=OFF is not supported' "$OUT/py_nohdf5.log"
```

## 7. Tests and goldens (about 15 minutes)

All three engine legs and the goldens, for the OpenBLAS and the MKL/libiomp5 builds, without the oneAPI environment:

```bash
cd "$SRC"
for b in openblas mkl_iomp; do
    V=$WORK/venv_$b/bin/python
    for leg in default native python; do
        if [ "$leg" = default ]; then E=(env -u ACTIONET_BACKED_IO_ENGINE); else E=(env ACTIONET_BACKED_IO_ENGINE=$leg); fi
        "${E[@]}" "$V" -m pytest tests -q -m "not benchmark" --ignore=tests/core_cleanup -rfEsxX -p no:cacheprovider \
            > "$OUT/pytest_${b}_$leg.log" 2>&1
        echo "$b $leg: $(tail -1 "$OUT/pytest_${b}_$leg.log")"
    done
    "$V" -m pytest tests/core_cleanup -q -rfEsxX -p no:cacheprovider > "$OUT/pytest_${b}_goldens.log" 2>&1
    echo "$b goldens: $(tail -1 "$OUT/pytest_${b}_goldens.log")"
done
```

Optional, P2 against P1 on this machine. The P1 check captured `goldens_p1_vanilla` with the same configuration as the `openblas` build (OpenBLAS, libgomp, default flags). It is in the P1 check's `results/` directory, and in its export tarball under `parity/captures/`:

```bash
cd "$SRC"
"$WORK/venv_openblas/bin/python" tests/core_cleanup/capture_goldens.py --dataset synthetic --out "$OUT/goldens_p2_openblas"
"$WORK/venv_openblas/bin/python" tests/core_cleanup/capture_goldens.py --classify "$OUT/goldens_p2_openblas" \
    "$P1_RESULTS/goldens_p1_vanilla" -v > "$OUT/classify_p2_vs_p1_openblas.txt"
head -13 "$OUT/classify_p2_vs_p1_openblas.txt"
```

## 8. conda-forge, one libhdf5 (about 15 minutes)

h5py and `_core` share the environment's `libhdf5`. This is the setup where native opens failed before P2 (GitHub CI), and the one the README recommends.

```bash
eval "$(conda shell.bash hook)"
conda create -y -p "$WORK/cf_env" -c conda-forge --override-channels python=3.12 pip numpy scipy h5py hdf5 \
    compilers cmake ninja openblas "libblas=*=*openblas" "liblapack=*=*openblas" > "$OUT/cf_env_create.log" 2>&1
( conda activate "$WORK/cf_env"
  # As an environment variable: a -DCMAKE_PREFIX_PATH in CMAKE_ARGS replaces scikit-build-core's
  # prefix list, and CMake then cannot find pybind11.
  CMAKE_PREFIX_PATH="$CONDA_PREFIX" CMAKE_ARGS="-DBLA_VENDOR=OpenBLAS -DLIBACTIONET_OPENMP_RUNTIME=GNU" \
      python -m pip install -v "$SRC[dev]" -Cbuild-dir="$WORK/build_cf" > "$OUT/build_cf.log" 2>&1
  echo "cf install exit $?"
  python -m pip freeze > "$OUT/pip_freeze_cf.txt"
  (cd "$OUT" && python -c "import actionet; actionet.build_info(print_=True)") > "$OUT/build_info_cf.txt" 2>&1
  (cd "$OUT" && python runtime_check.py "$SRC") > "$OUT/runtime_cf.txt" 2>&1
  cd "$SRC"
  for leg in default native python; do
      if [ "$leg" = default ]; then E=(env -u ACTIONET_BACKED_IO_ENGINE); else E=(env ACTIONET_BACKED_IO_ENGINE=$leg); fi
      "${E[@]}" python -m pytest tests -q -m "not benchmark" --ignore=tests/core_cleanup -rfEsxX -p no:cacheprovider \
          > "$OUT/pytest_cf_$leg.log" 2>&1
      echo "cf $leg: $(tail -1 "$OUT/pytest_cf_$leg.log")"
  done
  python -m pytest tests/core_cleanup -q -rfEsxX -p no:cacheprovider > "$OUT/pytest_cf_goldens.log" 2>&1
  echo "cf goldens: $(tail -1 "$OUT/pytest_cf_goldens.log")" )
grep -A3 '^HDF5' "$OUT/build_info_cf.txt"; grep h5py_hdf5_version "$OUT/build_info_cf.txt"
```

## 9. Library-LTO gate (about 45 minutes)

Same rule as on macOS: library LTO is "slower" on a step if its median is more than 3% above the default build's and the trial ranges do not overlap. Gate steps are `reduce_kernel` IRLB and Halko, `run_action`, `batch_correction` and `imputation`, on `scale_25k`, with 3 trials. The rounds alternate the build order so that drift affects both builds equally. Keep the machine otherwise idle.

```bash
cd "$SRC"
for round in 1 2 3; do
    if [ $((round % 2)) = 1 ]; then order="openblas openblas_liblto"; else order="openblas_liblto openblas"; fi
    for b in $order; do
        "$WORK/venv_$b/bin/python" tests/core_cleanup/perf_baseline.py --datasets scale_25k \
            --steps reduce_kernel,run_action,batch_correction,imputation --threads 4,all --trials 1 \
            --prep-dir "$ACTIONET_HARNESS_SCRATCH/perf_cache_p2" --out "$OUT/lto/r${round}_$b" \
            --note "P2 Linux LTO gate: round $round, $b" > "$OUT/lto/r${round}_$b.log" 2>&1
        echo "round $round $b exit $?"
    done
done

cat > "$OUT/lto_gate.py" <<'EOF'
import json, statistics, sys
from collections import defaultdict
from pathlib import Path

walls, rss = defaultdict(list), defaultdict(list)
for d in sorted(Path(sys.argv[1]).glob("r*_*")):
    if not d.is_dir():
        continue
    build = d.name.split("_", 1)[1]
    for r in json.loads((d / "results.json").read_text())["rows"]:
        if r["status"] != "ok":
            print(f"{d.name}: not ok: {r['step']} {r['variant']} t={r['threads']} {r['status']}", file=sys.stderr)
            continue
        key = (r["step"], r["variant"], str(r["threads"]))
        walls[(build, *key)].append(r["wall_s"])
        rss[(build, *key)].append(r["peak_rss_mb"])

print("| step | variant | threads | default wall s | libLTO wall s | ratio | verdict | dRSS MB default / libLTO |")
print("|---|---|---|---|---|---|---|---|")
for key in sorted({k[1:] for k in walls}):
    a, n = walls.get(("openblas", *key)), walls.get(("openblas_liblto", *key))
    if not a or not n:
        print(f"missing: {key}", file=sys.stderr)
        continue
    ma, mn = statistics.median(a), statistics.median(n)
    ratio = mn / ma
    verdict = ("slower" if ratio > 1.03 and min(n) > max(a)
               else "faster" if ratio < 0.97 and max(n) < min(a) else "same")
    print(f"| {' | '.join(key)} | {ma:.3f} ({min(a):.3f}-{max(a):.3f}) | {mn:.3f} ({min(n):.3f}-{max(n):.3f}) "
          f"| {ratio:.3f} | {verdict} | {statistics.median(rss[('openblas', *key)]):.0f} / "
          f"{statistics.median(rss[('openblas_liblto', *key)]):.0f} |")
EOF
python3 "$OUT/lto_gate.py" "$OUT/lto" | tee "$OUT/lto_gate.md"
```

The default already applies LTO to `_core` only. A "slower" verdict on any gate step keeps library LTO opt-in. If it is faster on some steps and slower on none, record it; changing the default is a separate decision.

## 10. Record and send back

Write the findings to `plans/core_cleanup/linux_mkl/P2_LINUX_RESULTS.md`, in the format of `P1_LINUX_RESULTS.md`:

- outcome first;
- machine and builds;
- one row per check below, with the observed value;
- the `build_info(print_=True)` output of each build (`build_info_*.txt`), which `RESULTS.md` needs for every build-matrix entry;
- test counts;
- the LTO gate table;
- anything that differed from this document.

Then add a short "Linux check" note to the P2 section of `RESULTS.md`.

```bash
tar czf ~/actionet_p2_check_results.tgz -C "$(dirname "$OUT")" "$(basename "$OUT")"
```

The tarball holds the build logs, check outputs, `build_info` outputs, test logs, perf results and the gate table. The build trees and venvs stay in `$WORK`.

## Expected results

| Check | Expected |
|---|---|
| Install | Every build succeeds and `import actionet` works without the oneAPI environment |
| OpenMP flag (`check_*.txt`) | Binding TUs 11/11 and library TUs 37/37, in every build (P1: 0/9 binding TUs) |
| `-Wodr` with library LTO | 0 in `openblas_liblto` (P1: 15 with LTO on both targets) |
| `gcc-ar` | Appears in `openblas_liblto`'s build log |
| Exported symbols (`nm -D --defined-only`) | About 1 to 3: `PyInit__core`, plus possibly the two lock variables of Armadillo's named `omp critical` sections (macOS: 3, down from 225). No GNU unique (`u`) symbols |
| Flag checks | GCC: `ACTIONET_CXX_HAS_FNO_GNU_UNIQUE` and `ACTIONET_LINKER_HAS_EXCLUDE_LIBS` succeed. Clang: the `-fno-gnu-unique` check fails and the build still succeeds |
| libgomp detection | No "GNU OpenMP (libgomp) not found" warning (P1 had one on Ubuntu) |
| `ldd` | One OpenMP runtime and one libhdf5. The MKL builds resolve `libmkl_rt` and `libiomp5` with no "not found" |
| Loaded libraries (`runtime_*.txt`) | One OpenMP runtime; `mkl_gomp` loads libgomp and no libiomp5. Two libhdf5 with pip h5py (one inside h5py's package), one in `cf` |
| MKL layers (`runtime_*.txt`) | `mkl_iomp`: threading INTEL, `applied`. `mkl_gomp`: threading GNU, `applied`. Interface LP64, `applied`. Builds without `mkl_rt` report `None` |
| MKL already initialized (`mkl_preinit_*.txt`) | `not_applied`, `effective` SEQUENTIAL, and no error. If it says `applied`, the detection does not work as designed: record it |
| `MKL_THREADING_LAYER` set (`mkl_env_*.txt`) | `skipped_env`, `env` SEQUENTIAL |
| OpenMP selection (`check_clang_auto.txt`, `check_gcc_llvm.txt`, `runtime_*.txt`) | `clang_auto` logs "AUTO OpenMP: Clang compiler detected; selecting LLVM runtime". Both builds log "OpenMP runtime: LLVM", show libomp and no libgomp in `ldd` and in the loaded libraries, and report runtime LLVM in `build_info()`. A "libomp not found" warning means `find_library` missed libomp and FindOpenMP's result was used: record it |
| Clang with `GNU` (`cfg_clang_gnu.log`) | Configure fails with "LIBACTIONET_OPENMP_RUNTIME=GNU is not supported with Clang" |
| ILP64 | Configure fails with a message naming ILP64 |
| Mismatched MKL threading library | Warning "MKL link line uses mkl_intel_thread (Intel OpenMP) but the OpenMP runtime is GNU" |
| C++ tests | ctest passes with HDF5 on and off. The Python build with HDF5 off fails early with "LIBACTIONET_ENABLE_HDF5=OFF is not supported" |
| Test legs | 0 unexpected failures. macOS: default 789 passed, 1 skipped; native 783 passed + 6 `native_gap` xfails; python 786 passed + the 3 known D13 failures |
| Goldens | Pass in portable mode, with a few soft xfails (P1 Linux: 17 passed, 3 xfailed) |
| `classify_p2_vs_p1_openblas.txt` | T0 on all 11 steps. If a step moved, P2.1 allows T2 from Armadillo OpenMP paths now enabled in the bindings: record which step |
| conda-forge | One loaded libhdf5, runtime version equal to `h5py_hdf5_version`, and the legs pass as above without `HDF5_USE_FILE_LOCKING` |
| LTO gate | macOS: neutral (ratios 0.98-1.01). P1's Linux runs saw the old optimized flag set, which included library LTO, make Halko 21% and IRLB 13% slower, so "slower" here is plausible |

Each perf cell has 3 trials. Differences under about 3% are noise, and `scale_25k` steps under a second are mostly noise.

## Notes

1. **MKL environment.** Load oneAPI only to build. Everything else runs without it, which tests the RPATH entries that `ACTIONET_RPATH_LINK_DIRS` (default ON) embeds. Builds made with `-DACTIONET_RPATH_LINK_DIRS=OFF` need `setvars.sh` at runtime by design.
2. **MKL headers.** The P1 oneAPI install shipped the MKL libraries without headers. The build still works; `build_info()` then shows `mkl_headers: no` with `mkl_rt: yes`, and the layer selection still runs because it does not need the headers.
3. **Threads.** For numeric thread counts the perf script sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and related variables itself; for `all` it clears them.

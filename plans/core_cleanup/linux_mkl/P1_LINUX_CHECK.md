# P1 on Linux/MKL: minimal perf comparison and parity check

This compares P1 against the P0 baseline on one Linux/MKL machine. It answers three questions:

- Does a fresh install build and run?
- Do the results match the reference within tolerance?
- Roughly how do P1's speed and memory compare with the baseline?

Both builds are installed from GitHub with pip and the package's declared dependencies, and each build runs its own copy of the test and perf scripts.

| Build | Branch | actionet-python | libactionet |
|---|---|---|---|
| Baseline | `core-cleanup/p0-baselines` | `b27dc23` | `bcd3bfd` |
| P1 | `core-cleanup/p1-hotfixes` | `a71371c` | `c84fde3` |

The baseline's library code is identical to `dev`; P0 only added the test and benchmark scripts.

**Budget:** about 2.5 to 3 hours, mostly the `scale_200k` perf runs (about 50 minutes per build on the Mac with 14 threads). The machine needs:

- 32 GB of RAM (the largest benchmark process peaked at 23 GB on the Mac);
- about 20 GB of free scratch space;
- the datasets `scale_subset_25k.h5ad` and `scale_subset_200k.h5ad`.

## 1. Setup

You need:

- git;
- Python 3.12 or newer with `venv`;
- a C++17 compiler with OpenMP;
- the HDF5 C library and headers;
- MKL visible to CMake, for example with `MKLROOT` set by your oneAPI or module environment.

pip downloads CMake and Ninja if they are missing.

Run this block in every shell used below. Use `tmux` or `screen` for section 5.

```bash
export WORK=$HOME/actionet_p1_check                   # the two clones
export OUT=$HOME/actionet_p1_check_results            # everything to send back
export ACTIONET_BENCHMARK_DATA_DIR=/path/to/datasets  # holds scale_subset_25k.h5ad and scale_subset_200k.h5ad
export ACTIONET_HARNESS_SCRATCH=/path/to/scratch      # about 20 GB free
export HDF5_USE_FILE_LOCKING=FALSE                    # see note 1
unset ACTIONET_BACKED_IO_ENGINE
P0=$WORK/p0
P1=$WORK/p1
mkdir -p "$WORK" "$OUT" "$ACTIONET_HARNESS_SCRATCH"
```

## 2. Install both builds (about 5 minutes)

```bash
git clone --recurse-submodules -b core-cleanup/p0-baselines https://github.com/KellisLab/actionet-python.git "$P0"
git clone --recurse-submodules -b core-cleanup/p1-hotfixes https://github.com/KellisLab/actionet-python.git "$P1"

python3 -m venv "$P0/.venv"
"$P0/.venv/bin/python" -m pip install -U pip
"$P0/.venv/bin/python" -m pip install -v "$P0[dev,plotting]" psutil pyyaml > "$OUT/build_p0.log" 2>&1; echo "p0 install exit $?"

python3 -m venv "$P1/.venv"
"$P1/.venv/bin/python" -m pip install -U pip
"$P1/.venv/bin/python" -m pip install -v "$P1[dev,plotting]" psutil pyyaml > "$OUT/build_p1.log" 2>&1; echo "p1 install exit $?"
```

The test harness needs `psutil` and `pyyaml`, which the package does not declare.

## 3. Build validation

Record what each build linked:

```bash
{ uname -a; lscpu; free -g; nproc; python3 --version; } > "$OUT/system.txt" 2>&1
for s in p0 p1; do
    d=$WORK/$s
    { git -C "$d" log --oneline -1
      git -C "$d/src/libactionet" log --oneline -1
      grep -E '^ *-- ' "$OUT/build_$s.log" | grep -Ei 'hdf5|blas|lapack|mkl|openmp'
      ldd "$(cd "$OUT" && "$d/.venv/bin/python" -c 'import actionet._core as c; print(c.__file__)')"
    } > "$OUT/${s}_build.txt" 2>&1
    "$d/.venv/bin/python" -m pip freeze > "$OUT/${s}_pip_freeze.txt"
done
cat "$OUT/p1_build.txt"
```

Runtime check on P1. This runs a small pipeline, then lists the BLAS, OpenMP and HDF5 libraries actually loaded:

```bash
cd "$P1"
.venv/bin/python - > "$OUT/p1_runtime_libs.txt" 2>&1 <<'EOF'
import sys
sys.path.insert(0, "tests/core_cleanup")
import h5py, harness
a = harness.make_synthetic_adata()
harness.op_normalize(a)
harness.op_reduce(a, "auto", threads=4)
harness.op_run_action(a, threads=4)
harness.op_build_network(a, threads=4, variant="kstar")
keys = ("mkl", "blas", "lapack", "gomp", "iomp", "libomp", "hdf5")
libs = sorted({f.split()[-1] for f in open("/proc/self/maps") if any(k in f.split()[-1] for k in keys)})
print("LOADED LIBRARIES:", *libs, sep="\n  ")
EOF
sed -n '/^LOADED/,$p' "$OUT/p1_runtime_libs.txt"
```

Expected: MKL libraries, one OpenMP runtime, and two `libhdf5` files, one of them inside h5py's package directory.

## 4. Tests and parity (about 15 minutes)

P1 test suite, then P1 against the committed reference outputs:

```bash
cd "$P1"
.venv/bin/python -m pytest tests -q -m "not benchmark" --ignore=tests/core_cleanup -rfEsxX -p no:cacheprovider > "$OUT/p1_pytest.log" 2>&1
tail -1 "$OUT/p1_pytest.log"
.venv/bin/python -m pytest tests/core_cleanup -q -rfEsxX -p no:cacheprovider > "$OUT/p1_pytest_goldens.log" 2>&1
tail -1 "$OUT/p1_pytest_goldens.log"
```

The committed reference outputs were generated on macOS. On another machine the golden tests run in portable mode: each step is checked against the tolerances in `tests/core_cleanup/tolerances.yaml`, and items marked soft show up as xfail rather than failures.

P1 against the baseline on this machine. The synthetic captures run at 1 thread and take about a minute each:

```bash
cd "$P0" && .venv/bin/python tests/core_cleanup/capture_goldens.py --dataset synthetic --out "$OUT/goldens_p0"
cd "$P1" && .venv/bin/python tests/core_cleanup/capture_goldens.py --dataset synthetic --out "$OUT/goldens_p1"
cd "$P1"
.venv/bin/python tests/core_cleanup/capture_goldens.py --classify "$OUT/goldens_p1" "$OUT/goldens_p0" -v > "$OUT/classify_p1_vs_p0.txt"
.venv/bin/python tests/core_cleanup/capture_goldens.py --classify "$OUT/goldens_p1" tests/core_cleanup/goldens -v > "$OUT/classify_p1_vs_reference.txt"
head -13 "$OUT/classify_p1_vs_p0.txt" "$OUT/classify_p1_vs_reference.txt"
```

## 5. Perf comparison (about 2 hours)

Each pair runs the baseline first, then P1. Both use one prerequisite cache, built by the first run, so they time identical inputs. Keep the machine otherwise idle.

```bash
cd "$P0" && .venv/bin/python tests/core_cleanup/perf_baseline.py --datasets scale_25k --threads 4,all \
    --prep-dir "$ACTIONET_HARNESS_SCRATCH/perf_cache" --out "$OUT/perf_p0_25k" --note "Linux baseline"
cd "$P1" && .venv/bin/python tests/core_cleanup/perf_baseline.py --datasets scale_25k --threads 4,all \
    --prep-dir "$ACTIONET_HARNESS_SCRATCH/perf_cache" --out "$OUT/perf_p1_25k" --note "Linux P1"

cd "$P0" && .venv/bin/python tests/core_cleanup/perf_baseline.py --datasets scale_200k --threads 4,all \
    --steps reduce_kernel,run_action,diffusion,run_actionet_backed \
    --prep-dir "$ACTIONET_HARNESS_SCRATCH/perf_cache" --out "$OUT/perf_p0_200k" --note "Linux baseline"
cd "$P1" && .venv/bin/python tests/core_cleanup/perf_baseline.py --datasets scale_200k --threads 4,all \
    --steps reduce_kernel,run_action,diffusion,run_actionet_backed \
    --prep-dir "$ACTIONET_HARNESS_SCRATCH/perf_cache" --out "$OUT/perf_p1_200k" --note "Linux P1"
```

What each pair covers:

- **`scale_25k`:** all 13 steps, at 4 threads and all threads. This is a broad smoke test and rough profile, about 8 minutes per build on the Mac.
- **`scale_200k`:** the three steps P1 changed, plus `reduce_kernel` as an unchanged control. About 47 minutes per build on the Mac, plus about 9 minutes the first time to build the 200k prerequisite cache.

Side-by-side tables:

```bash
cat > "$OUT/compare_perf.py" <<'EOF'
import json, sys

def load(d):
    rows = json.load(open(f"{d}/results.json"))["rows"]
    bad = [(r["dataset"], r["step"], r["variant"], r["threads"], r["status"]) for r in rows if r["status"] != "ok"]
    for b in bad:
        print(f"{d}: not ok: {b}", file=sys.stderr)
    return {(r["dataset"], r["step"], r["variant"], str(r["threads"])): r for r in rows if r["status"] == "ok"}

base, new = load(sys.argv[1]), load(sys.argv[2])
print("| dataset | step | variant | threads | base wall s | P1 wall s | P1/base | base dRSS MB | P1 dRSS MB |")
print("|---|---|---|---|---|---|---|---|---|")
for k in sorted(base.keys() & new.keys()):
    b, n = base[k], new[k]
    print(f"| {' | '.join(k)} | {b['wall_s']:.2f} | {n['wall_s']:.2f} | {n['wall_s'] / max(b['wall_s'], 1e-9):.2f} "
          f"| {b['peak_rss_mb']:.0f} | {n['peak_rss_mb']:.0f} |")
for k in sorted(base.keys() ^ new.keys()):
    print(f"only in {'base' if k in base else 'P1'}: {k}", file=sys.stderr)
EOF
python3 "$OUT/compare_perf.py" "$OUT/perf_p0_25k" "$OUT/perf_p1_25k" > "$OUT/compare_25k.md"
python3 "$OUT/compare_perf.py" "$OUT/perf_p0_200k" "$OUT/perf_p1_200k" > "$OUT/compare_200k.md"
cat "$OUT/compare_200k.md"
```

## 6. Send back

```bash
tar czf ~/actionet_p1_check_results.tgz -C "$(dirname "$OUT")" "$(basename "$OUT")"
```

The tarball is a few tens of MB and holds the build logs, test logs, golden captures, tier tables, perf results and comparison tables.

## Expected results

| Check | Expected |
|---|---|
| Install | Both builds succeed and `actionet._core` imports |
| Linkage | MKL appears in `ldd` or the loaded libraries, with one OpenMP runtime |
| P1 test suite | 0 failures (macOS: 773 passed, 1 skipped) |
| P1 golden tests | Pass, with a few xfailed (Linux CI with OpenBLAS: 16 passed, 4 xfailed) |
| `classify_p1_vs_p0.txt` | T0 for all 11 steps. `batch_correction` lists four extra items under `grouped_default/` (the new default-`max_batch_frac` variant); classify reports them, they are not failures |
| `classify_p1_vs_reference.txt` | Informational. Cross-platform results are usually T1 or T2 per step, and `build_network` is report-only |
| Perf, `scale_200k`, P1/baseline wall time | macOS reference, at 4 threads and at all threads: `run_action` 0.72 and 0.93; `diffusion` 0.50 and 0.40, with about half the memory; `run_actionet_backed` total 0.85 and 0.92, with about 20% less memory; `reduce_kernel` about 1.0 (control) |
| Perf, `scale_25k`, P1/baseline wall time | macOS rehearsal of these exact commands, at 4 threads and at all threads: `run_action` 0.69 and 1.00; `diffusion` 0.46 and 0.38; `run_actionet_backed` total 0.77 and 0.85; `run_actionet` total 0.78 and 0.93; every other step between 0.9 and 1.1 |

Each cell is a single trial, so differences under 5 to 10% are noise. `scale_25k` steps that take under a second are mostly noise. P1's `run_action` at 4 threads uses about 0.7 GB more peak memory than the baseline. That is expected: the largest k levels now run together.

## Notes

1. **`HDF5_USE_FILE_LOCKING=FALSE`** works around a known issue that predates P1 and is planned for P2.
   - **When it happens:** h5py and the extension load the same `libhdf5`, as in conda environments or when h5py is built against the system HDF5.
   - **Effect:** the native backed reader cannot open a file that anndata already holds open. HDF5 reports "file locking flag values don't match", and the native backed paths fail or fall back to the Python engine. This is why GitHub CI fails on both branches.
   - **pip install:** the PyPI h5py wheel bundles its own `libhdf5`, so the issue does not arise and the variable changes nothing.
   - **Fairness:** the variable is set for both builds, so the comparison is unaffected either way.
2. If CMake picks a BLAS other than MKL, the run is still a valid P1-versus-baseline comparison. Section 3 records which BLAS was used.
3. Keep the environment identical for both builds. For numeric thread counts the perf script sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and related variables itself; for `all` it clears them.

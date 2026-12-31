# P9 on Linux: ext4, network file systems and the atlas

**Done on 2026-12-31:** [P9_LINUX_RESULTS.md](P9_LINUX_RESULTS.md). Corrections to the steps below: run `reference_products.py` with the same number of CPUs for both builds. On ext4 the atlas cases that change
their file (saves, a view in place, normalization) need `--copy-method full`; the others read the atlas itself. The profiler of the base cannot read the atlas. Not run: network file systems.

P9 was developed on arm64 macOS with APFS and two HDF5 libraries (h5py's own and Homebrew's). This check covers what could not be tested there:

1. **File systems.** On APFS a save changes a clone of the file. The Linux server has ext4, which has no clones: every save writes a complete file. The
   `FICLONE` path (XFS with reflinks, Btrfs) has never run.
2. **Pacing of writes.** The transfers use `sync_file_range` on Linux only.
3. **One shared HDF5 library** (conda-forge), where h5py's lock and the native guard interact.
4. **The atlas.** Check 10 of [PRE_P8_LINUX_CHECK.md](PRE_P8_LINUX_CHECK.md), deferred to here. It confirms or corrects the targets in the spec's "Acceptance".

Branch `core-cleanup/p9-backed-subset` in both repos. Base for comparisons: `bfbd54d` / `54087ac`. The machine of the P8 check (Xeon 8581C, 24 cores / 48 threads).

## 1. Builds and suites

GCC 13 with OpenBLAS in a pip environment, Clang, and conda-forge with one shared HDF5 library. Expect no compiler warnings.

```bash
pytest tests -q -m "not benchmark"
ACTIONET_BACKED_IO_ENGINE=native pytest tests/backed tests/test_subset_anndata.py -q
ACTIONET_BACKED_IO_ENGINE=python pytest tests/backed tests/test_subset_anndata.py -q
(cd src/libactionet && cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build -j && ctest --test-dir build --output-on-failure)
```

Expected: no failure and no xfail on any engine. On ext4 `tests/backed/test_rewrite_keeps_edits.py` skips one test (no clones), and its "clone" cases write copies.

## 2. Same stored output

With the script of this branch, on the base build and then on the P9 build:

```bash
python tests/backed/reference_rewrites.py --large scale_subset_25k.h5ad --write base.json     # base build
python tests/backed/reference_rewrites.py --large scale_subset_25k.h5ad --compare base.json   # P9 build
python tests/backed/reference_products.py --compare products.json                              # hashes of the base build
```

Expected: 0 differences under `native|`, no `values  differ` for `X`. The layout of other elements differs on purpose (compression kept, contiguous small arrays).

## 3. A file system with clones, if there is one

A loop device is enough: `mkfs.xfs -m reflink=1` on a file of 20 GB, mounted at `$CLONES`. Then

```bash
TMPDIR=$CLONES pytest tests/backed/test_rewrite_keeps_edits.py -q --basetemp=$CLONES/pytest   # 0 skipped for "no clones"
```

and one save of an `obs` column in `scale_subset_200k.h5ad` on that disk (macOS: 0.2 s).

## 4. Times

`tests/core_cleanup/profile_backed_subset.py --matrix full` on `scale_subset_200k.h5ad`, on ext4, base and P9. The base needs the script of its own commit. Do the 48-thread
default and 8 threads. Look at: X transfers, saves (a copy of `X` at the speed of the disk), filter masks, and the time of the final `fsync`.

Filter masks on an uncompressed file that is not in the page cache: `compute_filter_masks` streams it on every pass. If storage is slow enough that keeping it in memory pays (`resident="auto"` in
`_iterate_filter_native`), record the numbers. On the Mac it saved 0-13% and took 6.6 instead of 0.6 GB at 200k cells.

`actionet-r` against the new core: it globs or lists the sources; `h5ad_matrix_io.cpp` is six files now.

## 5. Atlas

```bash
export ACTIONET_ATLAS_H5AD=/data/tau_project/tmp/adata_agg_ALL_fil.h5ad   # never opened for writing
python tests/core_cleanup/profile_backed_subset.py --dataset atlas --matrix full --no-augment --label atlas
```

It works on private copies and needs about 180 GB of free space on `/data`; check that first. Compare with the acceptance list of
[P9_backed_subset_read_persist.md](../P9_backed_subset_read_persist.md).

## 6. Send back

`build_info()` of each build, test summaries, the comparison of step 2, the tables of steps 4 and 5. They go into `P9_LINUX_RESULTS.md` next to this file, with a summary in
[RESULTS.md](../RESULTS.md).

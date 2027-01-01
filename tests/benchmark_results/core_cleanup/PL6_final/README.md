# PL.6: the gate on the final engine (2027-01-01, macOS)

The PL.5 checks, run again on the engine as PL.6 leaves it: attraction factor fixed at 2, no batch SGD, the power always
exact (`approx_pow` has no effect). Build: actionet-python `d777ac3`, libactionet `6ebb50c` (`summary.md` has the full
SHAs). Machine, inputs, metrics and script as in the gate (`../PL_gate/README.md`); the uwot side is the PL.1 reference
capture (`../PL_reference/`), whose inputs are checked by SHA-256 (`summary.md`, "Inputs shared with the reference").
Coordinates are in `data/pl6_final/`; their checksums are in `SHA256SUMS`.

```bash
B=tests/benchmark_layout_quality.py; G=tests/benchmark_results/core_cleanup/PL6_final; D=data/pl6_final
REF=tests/benchmark_results/core_cleanup/PL_reference; CACHE=../actionet-python-umap-ref/data/pl_reference_cache
# 1. quality and determinism, the gate's recipe (100 epochs in 2D, 50 in 3D)
python $B --engines actionet --datasets small_full,scale_subset_25k,scale_subset_200k --threads 1,4,14 \
    --seeds 0,1,2 --dims 2,3 --out $G --coords-dir $D --cache-dir $CACHE --reference $REF
# 2. run_actionet's default with the new engine (200 epochs in 2D, 100 in 3D)
python $B --engines actionet --datasets small_full,scale_subset_25k,scale_subset_200k --threads 14 \
    --seeds 0,1,2 --epochs 200 --max-coords-kb 0 --out $G/epochs200 --coords-dir $D/epochs200 --cache-dir $CACHE
# 3. interleaved timing against uwot
python $B --timing --engines uwot,actionet --datasets scale_subset_25k --threads 1,4,14 --timing-reps 2 \
    --out $G --coords-dir $D --cache-dir $CACHE --timing-name timing_25k
python $B --timing --engines uwot,actionet --datasets scale_subset_200k --threads 4,14 --timing-reps 2 \
    --out $G --coords-dir $D --cache-dir $CACHE --timing-name timing_200k
python $B --summarize-only --out $G --coords-dir $D --reference $REF
```

## Results

- **Quality:** 18 of 18 rows pass against uwot (margin 0.01); the new engine is within -0.0010 to +0.0025 of uwot, and the
  smallest slack is +0.0090 (small_full 2D neighborhood preservation, 0.2519 against 0.2529). At the gate it was +0.0094;
  the exact power moved the rows by at most 0.0004.
- **Determinism:** bitwise equal at 1, 4 and 14 threads for every dataset, seed and dimension (18 of 18). The timing runs
  reproduce the quality runs' bytes, and uwot's timing runs reproduce the reference bytes (uwot unchanged).
- **Speed** (interleaved, medians of two repeats, new / uwot): 25k 0.84 and 0.85 at 1 thread, 0.62 at 4, 0.52 at 14; 200k
  0.68 and 0.65 at 4 threads, 0.64 and 0.60 at 14 (2D and 3D). At 1 thread on 200k, from the quality runs (not
  interleaved): 0.82 and 0.83.
- **Memory:** the 200k 2D layout call needs 1.81 GB above its start, against 11.7 GB for uwot.
- **run_actionet's default (200 epochs), 14 threads, seeds 0-2:** 200k 2D label purity 0.9979, trustworthiness 0.9697,
  neighborhood preservation 0.0470 (at 100 epochs: 0.9602, 0.9486, 0.0419); 25k 2D 0.9971, 0.9762, 0.1568; small_full 2D
  0.9963, 0.9673, 0.2663. The 200k 2D layout takes 57 s here (quality runs, not interleaved), about twice the 100-epoch time.

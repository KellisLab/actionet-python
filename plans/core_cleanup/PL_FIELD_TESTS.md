# PL field tests: the new layout engine in real work

**Status: closed (2027-01-01).** Stage 2 of [PL_umap_layout.md](PL_umap_layout.md) is complete, and
uwot was removed in Stage 3. The sections below describe the Stage 2 builds, where both engines
existed; since Stage 3 there is no engine choice, and the removed arguments raise `TypeError`.

## Sign-off

- **2027-01-01, the maintainer (user):** "Real-world tests of the actionet UMAP engine have been
  successful. PL phase may proceed." This starts Stage 3. No dataset rows were logged in the table
  below.

## Stage 2 (historical)

The new engine (`engine="actionet"`) ran beside uwot, which stayed the default, until the
maintainer signed off on removing uwot (Stage 3). This log is what that sign-off rests on; there
was no fixed checklist.

### Opting in

On a build of `dev-core-cleanup` since 2027-01-01, or of `feature/umap-layout` (`an.build_info()["layout_engines"]` lists
`"actionet"`):

```bash
export ACTIONET_LAYOUT_ENGINE=actionet   # every layout_network and run_actionet call
```

or per call: `an.layout_network(adata, engine="actionet")`, `an.run_actionet(adata, layout_engine="actionet")`.
The Perturb-seq pipeline needs no code change; the variable is enough. Its defaults (`rng_type=None`,
`grain_size=1`) do not warn.

### Defaults of the new engine

- `run_actionet` runs **200 epochs** in 2D and 100 in 3D with the new engine (uwot keeps 100 and 50).
  At 200k cells, 100 batch epochs leave the 2D layout unconverged in both engines (label purity 0.96
  against 0.998 at 200; PL_gate addendum). For a comparison of the engines alone, pass the same
  `layout_epochs` to both.
- Batch mode (`batch=True`) with Adam. The layout is bitwise the same for every number of threads on
  one machine.
- `approx_pow` is ignored (the power is always within one unit in the last place of the exact value).

### Known differences from uwot

- `opt_method="sgd"` with `batch=True` raises `ValueError`: batch SGD fails at the default step in
  both engines. `batch=False` is SGD.
- `method="leopold"` and `"leopold2"` raise `ValueError`.
- `pcg_rand`, `rng_type`, `grain_size`, `ai` and `aj` are ignored, with one `UserWarning`.
- In-place mode (`batch=False`) is 1.2-1.4x slower than uwot's at 14 threads, at equal or better
  quality, and differs between runs with more than one thread. It stays an option; whether it
  survives uwot's removal depends on whether anyone uses it.
- Memory: about 1.8 GB against 11.8 GB for a 200k-cell 2D layout.
- `verbose=False` prints nothing (uwot prints "Optimization finished").

### What to record

One row per run. Compare with uwot on the same data where you can (same `layout_epochs`, same
init). Look for: clusters split or merged compared with uwot, strands crossing clusters, isolated
points, a flat 3D layout, errors and warnings, time and memory.

| date | who | dataset (cells, source) | caller | settings (method, dims, epochs, batch, threads, seed) | outcome vs uwot | time / memory | issues |
|---|---|---|---|---|---|---|---|
| | | | | | | | |

Issues go to the PL plan's Stage 2 section; fixes to the engine come from a clean-room agent, on a
`feature/umap-layout-impl` branch taken from `dev-core-cleanup`.

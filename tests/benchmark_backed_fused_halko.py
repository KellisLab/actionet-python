"""Fused against unfused backed Halko: the evidence for the ``fuse_normal`` default (core-cleanup P8.10).

A backed sparse operator can compute a normal product in one pass over a CSR
file, and Halko then runs its fused variant: ``iters + 1`` passes instead of
``2 * (iters + 1)``. The fused variant always sketches the genes
(``A * Omega``); the unfused one sketches the smaller side. So

- with at least as many cells as genes both apply the same polynomial to the
  same sketch and agree up to rounding;
- with fewer cells than genes they start from different sketches and agree
  only at the level of Halko's own error.

**Which files fuse.** The evidence of slice D2 was measured with a build in
which ``fuse_normal=True`` fused every CSR file (parent ``770f815``, libactionet
``e3465d3``). Since the decision that followed (2026-12-29), an operator fuses
only when its CSR file has at least as many cells as genes, and the option is
on by default. On a file with fewer cells than genes (``scale_subset_25k``) the
"fused" column of ``accuracy`` is therefore the unfused solve now: the script
says so, checks that the two are the same bits, and its comparison of two
variants there can no longer be reproduced from Python.

``accuracy`` measures both, for one ``.h5ad`` file with a sparse CSR ``/X`` of
raw counts, 30 components, and three computations: ``run_svd`` on the stored
values, ``run_svd`` with the library's lazy log-normalization
(``create_lazy_transform`` defaults), and ``reduce_kernel`` on the same
log-normalized matrix. Per seed it reports

- fused against unfused: the largest relative difference of the singular
  values, and the largest sine of the principal angles between the left and
  between the right singular subspaces;
- for scale, the same distances between two seeds of one variant;
- with ``--arpack``: the relative error of every singular value of both
  variants against ARPACK (``scipy.sparse.linalg.svds``, ``tol=1e-13``, on the
  matrix in memory; for the kernel on the operator ``S (I + C A')``);
- with ``--lanczos``: the library's Lanczos at its default tolerance as a
  reference: its singular values (the reference for the errors when ARPACK is
  not run), and the distance of both variants' subspaces from its subspaces,
  for all 30 components and for the leading 20 (how far they stick out of the
  30-dimensional reference subspace);
- with ``--csc FILE`` (the same matrix stored by column, which cannot fuse):
  whether its results are the bits of the unfused CSR ones, and how far the
  fused CSR results are from them.

For the kernel the left basis is the one ``reduce_kernel`` returns,
``S_r / sigma``, which is rounded to a grid of ``0.01 / sqrt(cells)``: against
another solver its sines have a floor of about 3e-3.

    python tests/benchmark_backed_fused_halko.py accuracy FILE --seeds 0,1,2,3,4 --arpack --lanczos --json out.json
    python tests/benchmark_backed_fused_halko.py accuracy FILE --csc FILE_CSC --json out.json

The operators keep the matrix in memory (resident mode), which changes no
result.

``downstream`` runs the golden step ``reduce_kernel_backed`` of
``tests/core_cleanup`` on its synthetic dataset (1,200 x 1,000: its CSR file
fuses) with the fused pass forced off and on, classifies both against the committed golden and against each other
with the harness's tier rules, and then compares ``run_action`` fed from the
two reductions of the CSR file at T1 (identical discrete decisions):

    python tests/benchmark_backed_fused_halko.py downstream --json out.json

Part of core-cleanup P8, slice D2 (``plans/core_cleanup/RESULTS.md``).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

RESIDENT_KEEP = 2**64 - 1
HALKO, LANCZOS = 1, 0
COMPUTATIONS = ("svd_raw", "svd_lognorm", "kernel")
LEADING = 20


def max_sine(A, B) -> float:
    """Largest sine of the principal angles between the column spaces of ``A`` and ``B``.

    With fewer columns in ``B`` than in ``A``: how far the space of ``B`` sticks out of that of ``A``.
    """
    Qa, _ = np.linalg.qr(np.asarray(A))
    Qb, _ = np.linalg.qr(np.asarray(B))
    return float(np.linalg.svd(Qb - Qa @ (Qa.T @ Qb), compute_uv=False)[0])


def relative(values, reference):
    values, reference = np.asarray(values, dtype=float), np.asarray(reference, dtype=float)
    return np.abs(values - reference) / np.abs(reference)


def distance(a, b) -> dict:
    """Two solves of one matrix: largest relative sigma difference and largest left and right sines."""
    return {"sigma": float(relative(a["sigma"], b["sigma"]).max()), "left": max_sine(a["left"], b["left"]),
            "right": max_sine(a["right"], b["right"])}


def lazy_parameters(path):
    """The operator parameters of the library's default lazy log-normalization of ``path``."""
    import anndata as ad

    import actionet as an
    from actionet.io.lazy_transform import _resolve_lazy_backed_transform
    from actionet.io.matrix_source import MatrixSource

    adata = ad.read_h5ad(path, backed="r")
    try:
        lazy = an.create_lazy_transform(adata)
        scale, apply_log1p, log_scale = _resolve_lazy_backed_transform(
            MatrixSource(adata, layer=None), lazy_transform=lazy, backed_chunk_size=8192)
        return {"row_scale_factors": np.array(scale, dtype=np.float64), "apply_log1p": bool(apply_log1p),
                "log_scale": float(log_scale)}
    finally:
        adata.file.close()


def solve(op, computation, seed, algorithm=HALKO, k=30):
    """``sigma``, a left basis (cells x k) and a right basis (genes x k), and the kernel's gene-side terms."""
    from actionet import _core

    if computation == "kernel":
        r = _core.reduce_kernel(op, k, algorithm, 0, seed, False)
        sigma = np.asarray(r["sigma"]).ravel()
        return {"sigma": sigma, "left": np.asarray(r["S_r"]) / sigma, "right": np.asarray(r["U"]),
                "A": np.asarray(r["A"])}
    r = _core.run_svd(op, k=k, max_it=0, seed=seed, algorithm=algorithm, verbose=False)
    return {"sigma": np.asarray(r["d"]).ravel(), "left": np.asarray(r["u"]), "right": np.asarray(r["v"])}


def run_variant(path, transforms, seeds, *, fuse, threads, lanczos=False):
    """Every computation and seed on operators with one ``fuse_normal`` setting.

    One operator per transform is open at a time; each keeps its matrix in memory.
    """
    from actionet import _core

    out = {c: {} for c in COMPUTATIONS}
    reference = {}
    fused_flag = None
    for tname, computations in (("raw", ("svd_raw",)), ("lognorm", ("svd_lognorm", "kernel"))):
        op = _core.create_backed_operator(file_path=path, group_path="/X", chunk_size=8192, n_threads=threads,
                                          resident_budget_bytes=RESIDENT_KEEP, fuse_normal=fuse, **transforms[tname])
        try:
            fused_flag = bool(op.normal_matmat_is_fused)
            for computation in computations:
                for seed in seeds:
                    out[computation][seed] = solve(op, computation, seed)
                if lanczos:
                    reference[computation] = solve(op, computation, 0, algorithm=LANCZOS)
        finally:
            _core.close_backed_operator(op)
    return out, reference, fused_flag


def arpack_references(path, transforms, kernel_A, k=30):
    """Singular values of the three matrices from ARPACK, on the matrix in memory."""
    import h5py
    import scipy.sparse as sp
    from scipy.sparse.linalg import LinearOperator, svds

    with h5py.File(path, "r") as f:
        g = f["X"]
        shape = tuple(int(v) for v in g.attrs["shape"])
        counts = sp.csr_matrix((g["data"][:].astype(np.float64), g["indices"][:], g["indptr"][:]), shape=shape)
    t = transforms["lognorm"]
    normalized = counts.copy()
    normalized.data = np.log1p(normalized.data * np.repeat(t["row_scale_factors"], np.diff(counts.indptr))) \
        * t["log_scale"]
    normalized_t = sp.csr_matrix(normalized.T)

    # The matrix of the kernel: S (I + C A'), with C from A as in historyFilter.
    A = np.asarray(kernel_A, dtype=np.float64)
    C = -A.copy()
    C[:, 1] = A[:, 0].mean() * A[:, 0] - 1.0 / A.shape[0]

    def forward(x):
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        return normalized @ (x + C @ (A.T @ x))

    def transposed(y):
        w = normalized_t @ np.asarray(y, dtype=np.float64).reshape(-1)
        return w + A @ (C.T @ w)

    centered = LinearOperator(shape, matvec=forward, rmatvec=transposed, dtype=np.float64)
    # A fixed start vector: svds draws one otherwise, and the result then changes in the last digits.
    v0 = np.random.default_rng(0).standard_normal(min(shape))
    out = {}
    for name, matrix in (("svd_raw", counts), ("svd_lognorm", normalized), ("kernel", centered)):
        start = time.perf_counter()
        s = svds(matrix, k=k, tol=1e-13, ncv=min(min(shape) - 1, 4 * k), return_singular_vectors=False, v0=v0)
        out[name] = np.sort(np.asarray(s))[::-1]
        print(f"  ARPACK {name}: {time.perf_counter() - start:.0f} s", flush=True)
    return out


def subspace_errors(solution, reference) -> dict:
    """A Halko solve against the reference subspaces: all components, and the leading ones."""
    return {
        "left": max_sine(reference["left"], solution["left"]),
        "right": max_sine(reference["right"], solution["right"]),
        "left_leading": max_sine(reference["left"], solution["left"][:, :LEADING]),
        "right_leading": max_sine(reference["right"], solution["right"][:, :LEADING]),
    }


def accuracy(args) -> None:
    import h5py

    seeds = [int(s) for s in args.seeds.split(",")]
    with h5py.File(args.file, "r") as f:
        shape = tuple(int(v) for v in f["X"].attrs["shape"])
        assert f["X"].attrs["encoding-type"] == "csr_matrix", "FILE must hold a CSR matrix"
    if args.csc:
        with h5py.File(args.csc, "r") as f:
            assert f["X"].attrs["encoding-type"] == "csc_matrix", "--csc must hold a CSC matrix"
            assert tuple(int(v) for v in f["X"].attrs["shape"]) == shape
    transforms = {"raw": {}, "lognorm": lazy_parameters(args.file)}
    print(f"{args.file}: {shape[0]} cells x {shape[1]} genes "
          f"({'cells >= genes' if shape[0] >= shape[1] else 'cells < genes'}), seeds {seeds}", flush=True)

    start = time.perf_counter()
    fused, _, flag_on = run_variant(args.file, transforms, seeds, fuse=True, threads=args.threads)
    unfused, lanczos, flag_off = run_variant(args.file, transforms, seeds, fuse=False, threads=args.threads,
                                             lanczos=args.lanczos)
    assert not flag_off, "an operator must not fuse with fuse_normal=False"
    assert flag_on == (shape[0] >= shape[1]), "a CSR file fuses exactly when it has at least as many cells as genes"
    if not flag_on:
        same_bits = all(np.array_equal(fused[c][s][key], unfused[c][s][key])
                        for c in COMPUTATIONS for s in seeds for key in ("sigma", "left", "right"))
        print("  fewer cells than genes: the operator does not fuse, and fuse_normal=True is the unfused solve "
              f"(bitwise equal: {same_bits})", flush=True)
        assert same_bits
    print(f"  solves: {time.perf_counter() - start:.0f} s", flush=True)
    csc = None
    if args.csc:
        csc, _, csc_flag = run_variant(args.csc, transforms, seeds, fuse=True, threads=args.threads)
        assert not csc_flag, "a CSC file must not fuse"
    arpack = None
    if args.arpack:
        assert np.array_equal(fused["kernel"][seeds[0]]["A"], unfused["kernel"][seeds[0]]["A"])
        arpack = arpack_references(args.file, transforms, unfused["kernel"][seeds[0]]["A"])

    report = {"file": args.file, "csc": args.csc, "shape": list(shape), "k": 30, "seeds": seeds,
              "fused": bool(flag_on), "threads": args.threads, "leading": LEADING, "computations": {}}
    pairs = list(zip(seeds[:-1], seeds[1:]))
    for computation in COMPUTATIONS:
        f, u = fused[computation], unfused[computation]
        entry = {
            "fused_vs_unfused": {s: distance(f[s], u[s]) for s in seeds},
            "seed_to_seed_unfused": {f"{a},{b}": distance(u[a], u[b]) for a, b in pairs},
            "seed_to_seed_fused": {f"{a},{b}": distance(f[a], f[b]) for a, b in pairs},
            "sigma_fused": {s: f[s]["sigma"].tolist() for s in seeds},
            "sigma_unfused": {s: u[s]["sigma"].tolist() for s in seeds},
        }
        if csc is not None:
            c = csc[computation]
            entry["csc"] = {s: {
                "unfused_csc_has_the_bits_of_unfused_csr": bool(
                    np.array_equal(c[s]["sigma"], u[s]["sigma"]) and np.array_equal(c[s]["left"], u[s]["left"])
                    and np.array_equal(c[s]["right"], u[s]["right"])),
                "fused_csr_vs_unfused_csc": distance(f[s], c[s]),
            } for s in seeds}
        if args.lanczos:
            ref = lanczos[computation]
            entry["reference_lanczos"] = ref["sigma"].tolist()
            entry["subspace_error_fused"] = {s: subspace_errors(f[s], ref) for s in seeds}
            entry["subspace_error_unfused"] = {s: subspace_errors(u[s], ref) for s in seeds}
        reference = None
        if arpack is not None:
            reference, entry["reference"] = arpack[computation], "arpack"
            entry["reference_arpack"] = reference.tolist()
            if args.lanczos:
                entry["lanczos_vs_arpack"] = float(relative(lanczos[computation]["sigma"], reference).max())
        elif args.lanczos:
            reference, entry["reference"] = lanczos[computation]["sigma"], "lanczos"
        if reference is not None:
            entry["error_fused"] = {s: relative(f[s]["sigma"], reference).tolist() for s in seeds}
            entry["error_unfused"] = {s: relative(u[s]["sigma"], reference).tolist() for s in seeds}
        report["computations"][computation] = entry

    def row(d):
        return f"{d['sigma']:10.2e} {d['left']:10.2e} {d['right']:10.2e}"

    print("\nfused against unfused (largest over the 30 components)")
    print(f"  {'computation':12s} {'seed':>5s} {'sigma':>10s} {'left sine':>10s} {'right sine':>10s}")
    for computation in COMPUTATIONS:
        for seed in seeds:
            print(f"  {computation:12s} {seed:5d} {row(report['computations'][computation]['fused_vs_unfused'][seed])}")
    if pairs:
        print("\nfor scale: one seed against the next, within the unfused and within the fused variant")
        for computation in COMPUTATIONS:
            entry = report["computations"][computation]
            for key in entry["seed_to_seed_unfused"]:
                print(f"  {computation:12s} {key:>5s} unfused {row(entry['seed_to_seed_unfused'][key])}"
                      f"   fused {row(entry['seed_to_seed_fused'][key])}")
    if csc is not None:
        print("\nCSC file: unfused CSC == unfused CSR bitwise; fused CSR against unfused CSC")
        for computation in COMPUTATIONS:
            for seed in seeds:
                d = report["computations"][computation]["csc"][seed]
                print(f"  {computation:12s} {seed:5d} {str(d['unfused_csc_has_the_bits_of_unfused_csr']):>6s} "
                      f"{row(d['fused_csr_vs_unfused_csc'])}")
    if args.lanczos:
        print(f"\nsubspaces against Lanczos: left and right sine of all 30 components, and of the leading {LEADING}")
        for computation in COMPUTATIONS:
            entry = report["computations"][computation]
            for seed in seeds:
                a, b = entry["subspace_error_fused"][seed], entry["subspace_error_unfused"][seed]
                print(f"  {computation:12s} {seed:5d} fused {a['left']:.2e} {a['right']:.2e} | {a['left_leading']:.2e} "
                      f"{a['right_leading']:.2e}   unfused {b['left']:.2e} {b['right']:.2e} | "
                      f"{b['left_leading']:.2e} {b['right_leading']:.2e}")
    if args.arpack or args.lanczos:
        print("\nrelative sigma error: fused, unfused (worst and mean over the components), "
              "and the components where fused <= unfused")
        for computation in COMPUTATIONS:
            entry = report["computations"][computation]
            note = f", Lanczos against ARPACK {entry['lanczos_vs_arpack']:.1e}" if "lanczos_vs_arpack" in entry else ""
            print(f"  {computation}: reference {entry['reference']}{note}")
            for seed in seeds:
                ef, eu = np.array(entry["error_fused"][seed]), np.array(entry["error_unfused"][seed])
                print(f"    seed {seed}: fused worst {ef.max():.2e} mean {ef.mean():.2e} | unfused worst {eu.max():.2e} "
                      f"mean {eu.mean():.2e} | fused <= unfused in {int((ef <= eu).sum())} of {ef.size}")
    if args.json:
        with open(args.json, "w") as out:
            json.dump(report, out, indent=1)


def downstream(args) -> None:
    """The golden step ``reduce_kernel_backed`` and ``run_action`` behind it, with the fused pass off and on."""
    import os
    import sys

    import anndata as ad

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core_cleanup"))
    import harness

    from actionet.decomposition import svd as svd_module

    threads = harness.harness_threads() if args.threads is None else args.threads
    original = svd_module.open_backed_operator_for
    reductions, counts = {}, None
    for name, flag in (("unfused", False), ("fused", True)):
        def forced(*a, _flag=flag, **kw):
            kw["fuse_normal"] = _flag
            return original(*a, **kw)

        svd_module.open_backed_operator_for = forced
        try:
            with harness.Runner("synthetic_backed", threads=threads) as runner:
                reductions[name] = runner.run("reduce_kernel_backed")
                counts = runner.counts()
        finally:
            svd_module.open_backed_operator_for = original

    golden_dir = harness.GOLDEN_ROOT / "synthetic_backed"
    golden = harness.load_step(golden_dir, "reduce_kernel_backed")
    tolerances = harness.load_tolerances(golden_dir)
    report = {"threads": threads, "reduce_kernel_backed": {}, "run_action": {}}

    def show(title, result):
        print(f"\n{title}: strictest tier at which every item matches: {result.tier}")
        print(result.format())
        return {"tier": result.tier, "items": {r.name: {"tier": r.strict_tier, "details": {
            k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in r.details.items()}}
            for r in result.items}}

    for name in ("unfused", "fused"):
        report["reduce_kernel_backed"][f"{name}_vs_golden"] = show(
            f"reduce_kernel_backed, {name}, against the committed golden",
            harness.compare("reduce_kernel_backed", reductions[name], golden, "T3", tolerances))
    report["reduce_kernel_backed"]["fused_vs_unfused"] = show(
        "reduce_kernel_backed, fused against unfused",
        harness.compare("reduce_kernel_backed", reductions["fused"], reductions["unfused"], "T3", tolerances))

    # run_action fed from the reduction of the CSR file, as the harness feeds a state from items.
    actions = {}
    for name, result in reductions.items():
        a = ad.AnnData(obs=counts.obs.copy(), var=counts.var.copy())
        harness._feed_reduced(a, {f"lanczos/{key}": result.items[f"csr/{key}"]
                                  for key in ("S_r", "B", "U", "A", "sigma", "svd_algorithm")})
        harness.op_run_action(a, threads)
        actions[name] = {
            "H_stacked": harness.Item("float", np.asarray(a.obsm["H_stacked"])),
            "H_merged": harness.Item("float", np.asarray(a.obsm["H_merged"])),
            "C_stacked": harness.Item("float", np.asarray(a.obsm["C_stacked"])),
            "C_merged": harness.Item("float", np.asarray(a.obsm["C_merged"])),
            "assigned_archetype": harness.Item("labels", np.asarray(a.obs["assigned_archetype"].to_numpy())),
            "C_stacked_support": harness.Item("labels", harness._support_indices(a.obsm["C_stacked"])),
            "C_merged_support": harness.Item("labels", harness._support_indices(a.obsm["C_merged"])),
        }
    result = harness.compare("run_action", actions["fused"], actions["unfused"], "T1", tolerances)
    report["run_action"]["fused_vs_unfused"] = show("run_action fed from the fused against the unfused reduction", result)
    report["run_action"]["is_T1"] = bool(result.ok)
    print(f"\nrun_action is T1 between the fused and the unfused reduction: {result.ok}")
    if args.json:
        with open(args.json, "w") as out:
            json.dump(report, out, indent=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("accuracy")
    p.add_argument("file", help=".h5ad file with a sparse CSR /X of raw counts")
    p.add_argument("--csc", help="the same matrix stored as CSC")
    p.add_argument("--seeds", default="0")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--arpack", action="store_true", help="sigma errors against ARPACK on the in-memory matrix")
    p.add_argument("--lanczos", action="store_true",
                   help="the library's Lanczos as a reference: subspaces, and sigma when ARPACK is not run")
    p.add_argument("--json", help="write the numbers to this JSON file")
    p.set_defaults(run=accuracy)

    p = commands.add_parser("downstream")
    p.add_argument("--threads", type=int, default=None, help="default: that of the golden harness")
    p.add_argument("--json", help="write the tiers to this JSON file")
    p.set_defaults(run=downstream)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

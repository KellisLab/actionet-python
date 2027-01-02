# Docstring style

Docstrings of the public API are its reference: the docs site renders them (mkdocstrings, NumPy
style, Markdown), and `help()` shows them. They are written for people who call the function,
not for people who maintain it.

Keep them short. A docstring says what a user needs to call the function and read its results,
and links a guide for the rest. Accuracy comes first: nothing in it may be wrong, and nothing a
user commonly needs may be missing, but completeness is not a goal (user decision, 2026-12-31).

The public API is `actionet.__all__`, plus the names of `actionet.io` that `docs/api/io.md`
renders. Private functions (`_name`) need a docstring only where it helps a maintainer; these rules
apply to them loosely.

Check a docstring with `python docs/hooks/check_docstrings.py <name>` (see the file for details).
It checks the summary line, Sphinx roles, commas, braces and `array-like` in types (Returns and
Raises included), option lists that open with "One of", lines over 100 characters, the
parameters against the signature, and the Returns section. `mkdocs build --strict` runs it on
every rendered object and must pass. It cannot check that a docstring is true: read the code.

## What a docstring contains

1. **Summary**: one line, at most 100 characters, imperative, ending with a period. It is the
   description in the API tables. "Compute the kernel reduction of a cells x genes matrix.", not
   "This function computes ..." or "Python implementation of ...".
2. **Description** (optional): one or two short paragraphs. What the function computes, in the
   user's terms, what it reads from the `AnnData` and what it changes. Name the method in a
   sentence if it matters for interpreting results; leave derivations and fine numerical details
   out (they become comments in the code).
3. **Parameters**: every parameter, in signature order.
4. **Returns** (or **Yields**): what is returned. A function that writes into `adata` lists the
   keys it writes (see below).
5. **Raises**: the errors users commonly hit: a missing key, an invalid choice, a backed view or
   read-only file. Not wrong argument types, rarely met validation, or internal errors. At most
   about three entries.
6. **Warns** (optional): warnings a caller will see, and when.
7. **See Also** (optional): related public functions.
8. **Notes** (optional): only what changes how a user interprets results: a numerical caveat,
   which results are reproducible, a limitation. A short paragraph each; link a guide page for
   more.
9. **Examples**: only for the main entry points (a pipeline step, a function users call
   directly), one short example.

## What stays out, and where it goes

| Content | Destination |
| --- | --- |
| History: "used to", "no longer", "results differ from earlier versions", renamed keys | `context/MAINTAINER_NOTES.md`, "For the future changelog" |
| Decisions and their reasons, plan and decision ids (P8.3, D16), dates, "decided by the user" | `context/DECISIONS.md`, if not recorded there already |
| Implementation detail of one function that does not change what the user sees (buffers, engines, kernels, threads, GIL, HDF5 locks, private helpers, `_core` names) | A comment in that function's body, next to the code it explains |
| Implementation detail shared by several functions | `context/MAINTAINER_NOTES.md` |
| Private switches (`ACTIONET_BACKED_IO_ENGINE`, `ACTIONET_H5AD_DEEP_VALIDATE`, profiling) | `context/MAINTAINER_NOTES.md` |
| Timings and other measurements on one machine | The benchmark pages, or a guide page; a docstring may say "several times faster" |
| Remarks about the R package (`actionet-r`), its function names, parity | `context/MAINTAINER_NOTES.md`, "R front-end" |
| Anything already explained in a guide page | A link to the guide's section |

Keep what changes what the user gets: "Halko's weakest components can be a few percent off; pass
`"lanczos"` when that matters" stays. "Lanczos uses a thick-restart block Golub-Kahan solver
with 2 restarts" goes to a comment or the notes.

## Parameters

```
n_components : int
    Number of components to compute.
svd_algorithm : str
    Solver: `"auto"`, `"lanczos"` or `"halko"`. `"auto"` uses Halko for dense data and for
    backed objects, Lanczos otherwise.
layer : str or None
    Layer to use. `None` uses `X`.
```

- Write the type in NumPy words: `int`, `float`, `bool`, `str`, `str or None`,
  `array_like` (not `array-like`, which renders as "array - like"), `numpy.ndarray`,
  `scipy.sparse.csr_matrix`, `AnnData`, `LazyTransform or None`. Not `Optional[str]`.
- Do not restate the default: the site and `help()` show the signature. Explain a default only if
  its meaning is not obvious: `None`, `0`, `-1` or `"auto"`. A default taken from a named constant
  shows as the constant's name in the signature, so give its value: "`8192` by default".
- The type line holds type names only. Name the accepted values of a string option in the
  description: `svd_algorithm : str`, then "Solver: `"auto"`, `"lanczos"` or `"halko"`."
  Do not use numpydoc braces (`{"a", "b"}`): the docs tool then shows the first value as the
  default, whatever the signature says, drops what follows the braces (`or None`), and loses
  the quotes. `bool or "auto"` loses its quotes too: write `bool or str`.
- Join alternatives with "or", not commas: `str or array_like or None`. A type with commas that
  reads as Python is shown as a tuple in parentheses. Leave out numpydoc's `, optional`.
- One or two sentences. Put longer explanations in Notes or a guide, and link them.
- Say units and shapes: "in MiB", "cells x genes", "0-based".
- Parameters that many functions share use the wording of "Shared parameters" below, word for
  word, so that the reference reads the same everywhere. A function may add one sentence after it
  for what is specific to it ("Used here only to decompress a compressed matrix."). If the shared
  wording is wrong for a function, write its own and say why in your report.

## Returns, and what a function writes into `adata`

```
Returns
-------
AnnData or None
    A copy with the results if `inplace=False`, otherwise `None`. Results are written to:

    - `adata.obsm[f"{key_added}_U"]`: cells x components.
    - `adata.uns[f"{key_added}_reduction_params"]`: the parameters of the run (see Notes).
```

- List every key written, with its shape or type. Keys built from parameters are f-strings.
- Say what happens on a backed object if it differs (for example, whether results are saved to
  the file; see [the backed mode guide](../docs/guides/backed_mode.md)).
- A parameter record (`uns[...]`) gets one line in Returns ("the parameters and solver
  diagnostics of the run"). List its fields only where users read them, in a short list.
- A function that changes `adata` and returns it (no `inplace`): "`adata` itself, with ..."
- Backed objects, in the same words everywhere: "For a backed `adata` the results are also saved
  to its file, unless [`set_auto_persist`][actionet.set_auto_persist] is off."

## Raises and Warns

```
Raises
------
ValueError
    If `n_components` is below 1; if `adata` is a view of a backed object, or a backed `adata`
    was opened read-only.
actionet.io.BackedFileLockError
    If another process holds the backed file.

Warns
-----
RuntimeWarning
    If Lanczos does not converge within `max_iter` restarts.
```

- One entry per exception or warning class, with the class on its own line. Several conditions of
  one class are joined with semicolons.
- A class that `actionet` does not export at the top level is written with its full path
  (`actionet.io.BackedFileLockError`); it links by itself. `BackedFileLockError` is defined in the
  C++ extension, which the docs tool cannot read: it is documented by hand in `docs/api/io.md`,
  under a heading with the anchor `{ #actionet.io.BackedFileLockError }`, and the docs hook links
  it in Raises sections.
- Document an error users commonly cause, whatever raises it, the C++ extension included. Leave
  out type errors for wrong argument types, rarely met validation (out-of-range chunk sizes and
  the like), and errors that only a bug can cause.
- Backed views and read-only files, in the same words everywhere: "if `adata` is a view of a
  backed object, or a backed `adata` was opened read-only".

## Format

- Markdown, rendered by mkdocstrings. Code in single backticks: `` `adata.obsm["H_stacked"]` ``,
  `` `None` ``, `` `"auto"` ``. Parameter names in backticks too, not `*italics*`.
- **No Sphinx roles.** `` :func:`x` ``, `` :class:`x` `` and the like are shown as typed. Link a
  public object with a cross-reference: ``[`run_svd`][actionet.run_svd]``. Use the top-level path
  (`actionet.<name>`) for what `actionet` exports, `actionet.io.<name>` for the rest. Objects of other
  packages link the same way: ``[`AnnData`][anndata.AnnData]``, ``[`csr_matrix`][scipy.sparse.csr_matrix]``.
- Link a guide section by its anchor: `[backed mode](../guides/backed_mode.md#keeping-the-matrix-in-memory-during-a-solve)`
  does not work from a docstring, because the link is relative to the page that renders it. Use
  the cross-reference syntax with the heading's anchor instead:
  `[keeping the matrix in memory][keeping-the-matrix-in-memory-during-a-solve]`.
- A blank line before a bullet list, inside a parameter description too.
- **See Also** is a Markdown list of cross-references, not the numpydoc `name : text` form,
  which renders as one paragraph without links:

  ```
  See Also
  --------
  - [`run_svd`][actionet.run_svd]: Truncated SVD of the matrix as it is.
  - [`smooth_kernel`][actionet.smooth_kernel]: Smooth the cell factors over the network.
  ```
- No LaTeX. Formulas in backticks: `log1p(x * s) / ln(base)`.
- Lines of at most 100 characters (the ruff setting), the docstring's own lines included.
- Section headers exactly as NumPy has them, underlined with dashes of the same length.

## Shared parameters

Verified across the package in the pilot. Where a function behaves differently, it adds a
sentence or writes its own description.

```
adata : AnnData
    Cells x genes, in memory or backed.
layer : str or None
    Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
    ([layers of a backed object][layers-of-a-backed-object]).
key_added : str
    Key of the results (see Returns).
inplace : bool
    Write the results into `adata`. If `False`, write them into a copy and return it; not
    available for a backed `adata`.
verbose : bool
    Print progress messages.
n_threads : int
    Number of threads. `0` uses all OpenMP threads.
svd_algorithm : str
    Solver: `"auto"`, `"lanczos"` or `"halko"`. `"auto"` uses Halko for dense data and for
    backed objects, Lanczos otherwise. Halko's weakest components can be a few percent off.
backed_chunk_size : int
    Largest number of rows (columns of a CSC file) in a block read from a backed file.
    `8192` by default.
backed_target_chunk_mb : float or None
    Target size in MiB of a block of a backed matrix in memory. `None` chooses it from
    `backed_chunk_size` and the matrix.
backed_write_chunk_size : int or None
    Largest number of rows (columns of a CSC file) that a rewrite of a backed file copies
    at a time. `None` uses `16384`.
lazy_transform : LazyTransform or None
    Normalization of a backed `X` as it is read, from
    [`create_lazy_transform`][actionet.create_lazy_transform]; not for layers or in-memory data.
allow_compressed : bool
    Read a compressed backed matrix as it is. If `False`, it is first decompressed to a
    temporary file, which the many passes of a solve read faster.
backed_n_threads : int
    Number of threads for a matrix that is read from a backed file. `0` uses all OpenMP
    threads.
backed_resident : bool or str
    Keep a backed sparse matrix in memory between passes, which changes no result; `"auto"`
    does so within the budget ([resident mode][keeping-the-matrix-in-memory-during-a-solve]).
backed_resident_budget_mb : float or None
    Memory budget in MiB for `backed_resident="auto"`. `None` uses the smaller of a quarter
    of the memory limit and half of the available memory.
```

In the solvers (`run_svd`, `reduce_kernel`, the corrections), `backed_write_chunk_size` only sizes
decompression:

```
backed_write_chunk_size : int or None
    Largest number of rows (columns of a CSC file) copied at a time to decompress a
    compressed backed matrix (see `allow_compressed`). `None` uses `16384`.
```

For the SVD solvers only (`max_iter` and `seed` mean other things elsewhere):

```
max_iter : int
    Lanczos: the most restarts (`1000` if `0`); Halko: the power iterations (`5` if `0`).
seed : int
    Seed of the random start of the solver.
```

Known differences, to describe in the function's own docstring rather than in the shared wording:

- `backed_write_chunk_size`: the solvers use it only to decompress.
- `backed_chunk_size`: in `normalize_anndata` and `LazyTransform` it only sizes a pass for row
  sums.
- `lazy_transform`: ignored in some modes (archetype modes of `impute_features` and
  `plot_feature_expression`, `annotate_archetypes` with labels or scores), with a warning in
  `find_markers`, `annotate_clusters` and `annotate_archetypes` when `specificity_key` is given.
- `inplace`: `apply_filter`, `filter_anndata`, `subset_anndata` and `normalize_anndata` return a
  new in-memory object with `inplace=False`, also for a backed `adata` (`subset_anndata` and
  `apply_filter` with `output_file`: the backed object of that file); `return_raw=True`
  overrides `inplace`.
- `layer`: in `open_backed_operator_for` it is the layer in the file.

## Example

`reduce_kernel` and `smooth_kernel` in `src/actionet/decomposition/kernel.py`, and `run_svd` in
`svd.py`, follow these rules and are the reference for the rest.

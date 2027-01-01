# Updates that PerturbseqPipeline needs

Changes of actionet's API that break or change calls in `PerturbseqPipeline`, found while the
findings of the docs cleanup were fixed (branch `core-cleanup/docs-findings`). The pipeline is
updated separately (user decision, 2026-12-31); nothing in it was edited.

Line numbers are those of `PerturbseqPipeline` at `357976c` (branch `dev-core`), below
`src/pertpipeline/`. There are no aliases: an old parameter name raises `TypeError`.

## Renamed parameters

| Call | Old | New | Where |
| --- | --- | --- | --- |
| `filter_anndata` | `layer_name=` | `layer=` | `stages/preview.py:399`, `stages/secondary_analysis.py:246` |
| `matrix_sums` | `chunk_size=` | `backed_chunk_size=` | `stages/doublet_calling.py:238`, `stages/secondary_analysis.py:266`, `peff/knockdown.py:1126` |
| `aggregate_matrix` | `dim=1` | `axis=1` (`dim=2` is `axis=0`) | `stages/guide_calling.py:396` |

`stages/doublet_calling.py:236` catches every exception of `matrix_sums` and falls back to its own
loop. With the old name it does not fail: it prints "actionet.matrix_sums unavailable" (if
verbose) and takes the slower path. Change this call first, and consider a narrower `except`.

## Calls that are already wrong today

Not caused by this branch.

- `apply_filter(..., backed_chunk_size=...)`: `peff/knockdown.py:1018`, `:1134` and `:1491`.
  `apply_filter` has no `backed_chunk_size`; its parameter is `backed_write_chunk_size`. These
  calls raise `TypeError`.

## Changed behavior to check

- `annotate_cells`: `"labels"` holds `None` for cells without evidence for any cell type; they got
  the first cell type of the marker table. `stages/cell_annotation.py:275-287` writes the labels to
  `obs`. Check code after it that compares, groups by or exports the labels, and choose a name
  such as `"Unknown"` if a string is needed: `pd.Series(labels).fillna("Unknown")`.
- An empty selection raises `ValueError` in `apply_filter` and `filter_anndata` too, in memory as well.
  `peff/knockdown.py` calls `apply_filter` at `:1018`, `:1134`, `:1192` and `:1491` and
  `filter_anndata` at `:1111` and `:1171`. `subset_anndata` always did: the branch for
  `tad.shape[0] == 0` after it (`peff/knockdown.py:877`) is never reached. Test the mask instead.
- `normalize_anndata(pseudocount=...)`: stored zeros, and the zeros of dense matrices, stay 0 for a
  `pseudocount` other than 1 (`stages/secondary_analysis.py:286`, `stages/preview.py:426`). Sparse
  counts without stored zeros give the same result as before.
- `cluster_network` warns for an asymmetric network. Networks from `build_network` are symmetric.

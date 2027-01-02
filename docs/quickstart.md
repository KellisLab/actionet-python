# Quick start

This page runs ACTIONet on an `AnnData` of raw counts (cells x genes) held in memory: first step
by step, then in one call. On 1,800 cells and 14,000 genes, each version takes a few seconds.
See [Installation](installation.md) first; the plot needs the `plotting` extra.

```python
import anndata as ad
import actionet as an

adata = ad.read_h5ad("counts.h5ad")  # raw counts in adata.X
```

## Step by step

```python
# Normalize: scale every cell to 10,000 counts, then log1p. This replaces adata.X.
an.normalize_anndata(adata)

# Reduce: kernel reduction with 30 components.
an.reduce_kernel(adata, n_components=30)

# ACTION: archetypes for k = 2 to 30, pruned and merged across k.
an.run_action(adata, k_min=2, k_max=30)

# Network: a graph of cells, built from their archetype footprints.
an.build_network(adata)

# Layout: 2D UMAP of the network.
an.layout_network(adata)

# Markers: specificity of every gene for every archetype, and the top genes of each.
an.compute_feature_specificity(adata, labels="assigned_archetype")
markers = an.find_markers(adata, labels="assigned_archetype", top_genes=10)
```

`markers` is a table with one column per archetype and its 10 most specific genes as rows.
`assigned_archetype` holds, for every cell, the merged archetype that it belongs to most.

```python
p = an.plot_umap(adata, color="assigned_archetype")
p.to_png("umap.png")  # in a notebook, `p` is shown by itself
```

Integer labels with up to 100 distinct values get one color each; `color_type="continuous"`
asks for a gradient instead.

To keep the counts in `X`, write the normalized values to a layer with
`an.normalize_anndata(adata, layer_added="logcounts")`, and pass `layer="logcounts"` to
`reduce_kernel`, `compute_feature_specificity` and `find_markers`.

## In one call

[`run_actionet`][actionet.run_actionet] runs ACTION, the network, the network centrality of
every cell, archetype footprints smoothed over the network, 2D and 3D layouts and a color for
every cell. It starts from the reduction, so normalize and reduce first:

```python
adata = ad.read_h5ad("counts.h5ad")
an.normalize_anndata(adata)
an.reduce_kernel(adata)
an.run_actionet(adata)

p = an.plot_umap(adata)  # 2D layout, cells colored by their position in the 3D layout
```

## Where results are stored

| Key | Written by | Contents |
| --- | --- | --- |
| `obsm["action"]` | `reduce_kernel` | Kernel reduction, cells x components |
| `varm["action_U"]`, `varm["action_A"]`, `obsm["action_B"]` | `reduce_kernel` | Further terms of the reduction, used by `smooth_kernel` and the batch corrections |
| `uns["action_reduction_params"]` | `reduce_kernel` | Parameters of the reduction |
| `obsm["H_stacked"]` | `run_action` | Archetype weights of every cell, for all k, cells x archetypes |
| `obsm["H_merged"]` | `run_action` | Weights of the merged archetypes, cells x archetypes |
| `obsm["C_stacked"]`, `obsm["C_merged"]` | `run_action` | Archetypes as combinations of cells, cells x archetypes (removed by `run_actionet`) |
| `obs["assigned_archetype"]` | `run_action` | Merged archetype of every cell (0-based) |
| `uns["action_params"]` | `run_action` | Parameters of the ACTION run |
| `obsp["actionet"]` | `build_network` | Network of cells, cells x cells (sparse, symmetric) |
| `obsm["umap_2d_actionet"]` | `layout_network` | 2D layout, cells x 2 |
| `uns["umap_2d_actionet_params"]` | `layout_network` | Parameters of the layout |
| `varm["specificity_profile"]`, `varm["specificity_upper"]`, `varm["specificity_lower"]` | `compute_feature_specificity` | Mean expression per archetype, and the upper- and lower-tail specificity of every gene, genes x archetypes |
| `obs["node_centrality"]` | `run_actionet` | Centrality of every cell within its archetype |
| `obsm["archetype_footprint"]` | `run_actionet` | `H_merged` smoothed over the network |
| `obsm["umap_2d_actionet"]`, `obsm["umap_3d_actionet"]` | `run_actionet` | 2D and 3D layouts (3D with `layout_3d=True`, the default) |
| `uns["umap_2d_actionet_params"]`, `uns["umap_3d_actionet_params"]` | `run_actionet` | Parameters of the layouts |
| `obsm["colors_actionet"]` | `run_actionet` | RGB color of every cell, from the 3D layout |

Some names follow parameters: `key_added` of `reduce_kernel` (`"action"`), `network_key`
(`"actionet"`), `key_added` of `layout_network` and of `compute_feature_specificity`, and the
layout method of `layout_network` and `run_actionet` (`umap_*`). The others are fixed.

## Progress messages

With `verbose=True`, `run_actionet` reports its steps to the logger `actionet.progress` at level
INFO, or prints them if logging is not configured. The C++ core prints some messages of its own,
which logging does not capture.

## Large files

A file that does not fit in memory can be opened backed, with
`ad.read_h5ad("counts.h5ad", backed="r+")`. The same calls then read `X` from the file and save
their results to it. See [Backed mode](guides/backed_mode.md).

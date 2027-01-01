"""One 2D layout of scale_subset_25k on one thread; prints the wall time of the layout_network call.

    python speed_probe.py <label> <engine> <approx_pow 0|1>
"""
import sys
import time

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

import actionet as an

label, engine, approx = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
c = "/data/actionet_pl_check/work/pl_cache/scale_subset_25k"
F = np.load(f"{c}/footprint.npy")
G = sp.load_npz(f"{c}/graph.npz").tocsr()
a = ad.AnnData(obs=pd.DataFrame(index=pd.RangeIndex(G.shape[0]).astype(str)), obsm={"archetype_footprint": F},
               obsp={"actionet": G})
t = time.perf_counter()
an.layout_network(a, network_key="actionet", initial_coords=an.scale(F.copy()), n_components=2, n_epochs=100, seed=0,
                  n_threads=1, verbose=False, key_added="u", method="umap", min_dist=1.0, spread=1.0, engine=engine,
                  approx_pow=approx)
print(f"{label} {time.perf_counter() - t:.2f}", flush=True)

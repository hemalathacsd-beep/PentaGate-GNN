"""Dataset statistics (Table 3) and model parameter counts (Table 14) from the code and data.

Usage: python scripts/statistics.py
Wall-clock times in Table 14 are measured with pentagate_benchmark.py and depend on the machine.
"""
import json
import os
import sys

import jax
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import pentagate_benchmark as B  # noqa: E402

print("Dataset             Nodes   Edges  Features  Classes      h   Train / Val / Test (split 0)")
for ds in ["cora", "citeseer", "chameleon", "squirrel"]:
    D = B.load(ds)
    E, y = D["E"], D["y"]
    h = (y[E[:, 0]] == y[E[:, 1]]).mean()            # edge homophily, Eq. (1)
    tr, va, te = [np.asarray(m, bool).sum() for m in D["splits"][0]]
    print(f"{ds:<16} {len(y):>7} {len(E) // 2:>7} {D['X'].shape[1]:>9} {int(y.max()) + 1:>8} {h:>6.3f}   {tr} / {va} / {te}")

print("\nParameters on Cora (selected configurations of the main comparison)")
D = B.load("cora")
F, C = D["X"].shape[1], int(D["y"].max()) + 1
cfgs = json.load(open(os.path.join(ROOT, "results", "cora_main.json")))   # written by pentagate_benchmark.py
for m in ["GCN", "GAT", "GraphSAGE", "H2GCN", "MixHop", "APPNP", "GPR-GNN", "PentaGate-GNN-LC1"]:
    init, _ = B.MODELS[m](F, C, cfgs[m]["cfg"])
    n = sum(x.size for x in jax.tree_util.tree_leaves(init(jax.random.PRNGKey(0))))
    print(f"{m:<20} {n:>8,}")

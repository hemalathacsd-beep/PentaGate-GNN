#!/usr/bin/env bash
# Reproduces every result of the paper: Tables 4 and 6-13, Figures 3-5 and main_results.csv.
# CPU only, about 6-8 hours on two cores. Runs are deterministic (fixed seeds, single-threaded CPU JAX).
set -euo pipefail
cd "$(dirname "$0")"
PY="python3 -I"

$PY src/download_data.py

for ds in cora citeseer chameleon squirrel; do
  # main comparison: eight baselines (CaGCN is computed from the GCN runs) and PentaGate-GNN with lambda_c = 1
  $PY src/pentagate_benchmark.py "$ds" GCN,GAT,GraphSAGE,H2GCN,MixHop,APPNP,GPR-GNN,PentaGate-GNN-LC1 main
  # ablation: PentaGate-GNN with lambda_c = 0 and GPR-GNN with consistency training
  $PY src/pentagate_benchmark.py "$ds" PentaGate-GNN-LC0,GPR-GNN-CR ablation
done

$PY src/select_lambda.py          # choose lambda_c on validation accuracy
$PY scripts/make_results.py       # tables, figures and main_results.csv in outputs/
$PY scripts/statistics.py         # dataset statistics (Table 3) and parameter counts (Table 14)

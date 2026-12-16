# PentaGate-GNN

Official code for the paper **"PentaGate-GNN: A Penta-Channel Gated Graph Neural Network with Consistency
Regularisation and Entropy-Aware Calibration for Node Classification on Homophilic and Heterophilic Graphs"**.

The code trains PentaGate-GNN and eight baselines (GCN, GAT, GraphSAGE, H2GCN, MixHop, APPNP, GPR-GNN,
CaGCN) on Cora, CiteSeer, Chameleon-Filtered and Squirrel-Filtered under one protocol, and produces every
result reported in the paper: the main comparison (Tables 6–9), the accuracy ranks (Table 10), the
significance tests (Table 11), the ablation study (Table 13), the selected hyper-parameters (Table 4),
the calibration figure (Figure 3), the confusion matrices (Figure 4) and the training curves (Figure 5).

Training runs on the CPU with fixed seeds and single-threaded execution, so the results are reproduced
exactly with the package versions in `requirements.txt`.

## Installation

```bash
pip install -r requirements.txt
```

## Reproducing all results

```bash
./reproduce.sh
```

This downloads the datasets, runs all experiments (about 6–8 hours on a two-core CPU) and writes the
results to `results/` and the tables, figures and a CSV summary to `outputs/`.

## Step by step

```bash
python3 src/download_data.py                                   # datasets into data/

# main comparison (CaGCN is computed automatically from the GCN runs)
python3 src/pentagate_benchmark.py cora GCN,GAT,GraphSAGE,H2GCN,MixHop,APPNP,GPR-GNN,PentaGate-GNN-LC1 main
# ablation
python3 src/pentagate_benchmark.py cora PentaGate-GNN-LC0,GPR-GNN-CR ablation
# ... repeat for citeseer, chameleon and squirrel

python3 src/select_lambda.py        # choose lambda_c in {0, 1} on validation accuracy
python3 scripts/make_results.py     # tables, figures and outputs/main_results.csv
python3 scripts/statistics.py       # dataset statistics and parameter counts
```

## Files

| File | Purpose |
|---|---|
| `src/pentagate_benchmark.py` | Data loading, all models, training, hyper-parameter selection, calibration and metrics |
| `src/select_lambda.py` | Selects the consistency weight λc of PentaGate-GNN on validation accuracy |
| `src/download_data.py` | Downloads the four datasets |
| `scripts/make_results.py` | Builds all results tables and figures from `results/` |
| `scripts/statistics.py` | Dataset statistics (Table 3) and model parameter counts (Table 14) |
| `reproduce.sh` | Runs everything in order |

## Models

| Name | Meaning |
|---|---|
| `GCN`, `GAT`, `GraphSAGE`, `H2GCN`, `MixHop`, `APPNP`, `GPR-GNN` | Baselines |
| `CaGCN` | Topology-aware calibration of the trained GCN (computed from the `GCN` runs) |
| `PentaGate-GNN-LC1` | PentaGate-GNN with two DropNode views and consistency training (λc = 1) |
| `PentaGate-GNN-LC0` | PentaGate-GNN without consistency training (λc = 0) |
| `GPR-GNN-CR` | Ablation: GPR-GNN with the same consistency training |
| `PentaGate-GNN` | Proposed model: the λc setting selected on validation accuracy |

## Experimental protocol

* Adam with decoupled weight decay, learning rate 0.01, hidden size 64, at most 500 epochs, early stopping
  on validation loss with patience 100 (minimum improvement 1e-4), restoring the best checkpoint.
* Grid: dropout {0.5, 0.6} × weight decay {5e-4, 5e-5}, selected by mean validation accuracy over two runs
  (seeds 0 and 1; splits 0 and 1 on the Wikipedia graphs). PentaGate-GNN additionally selects λc ∈ {0, 1}.
* Fixed settings: α = 0.1 and K = 10 for APPNP, GPR-GNN and the low-pass channel of PentaGate-GNN; GAT with
  two layers of eight heads of eight units; MixHop with two layers and powers {0, 1, 2}; H2GCN with an
  embedding layer and two rounds of 1-hop and exact 2-hop aggregation; GraphSAGE with mean aggregation;
  gate temperature τ = 3; consistency training with DropNode rate 0.5, two views and sharpening
  temperature 0.5.
* Evaluation: 10 runs with seeds 100–109; Planetoid splits for Cora and CiteSeer, the ten official splits
  for Chameleon-Filtered and Squirrel-Filtered.
* Calibration on validation nodes: global temperature (400 log-spaced values in [0.2, 10]) and the
  entropy-aware temperature T_i = exp(a + b·H̃_i) with a ∈ [−1.5, 1.5], b ∈ [−3, 3] (step 0.1).
  CaGCN uses a two-layer GCN calibrator with 16 hidden units trained for 200 steps.
* Metrics: accuracy, macro ROC-AUC (one-vs-rest), macro-F1, macro precision and ECE (15 bins), reported
  after entropy-aware calibration; paired two-tailed t-tests over the 10 seed-matched runs.

## Data

* Cora, CiteSeer: https://github.com/kimiyoung/planetoid
* Chameleon-Filtered, Squirrel-Filtered: https://github.com/yandex-research/heterophilous-graphs

## Requirements

Python 3.13, CPU only; package versions in `requirements.txt`.

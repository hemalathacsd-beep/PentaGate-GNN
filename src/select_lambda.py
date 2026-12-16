"""Select the consistency weight lambda_c in {0, 1} of PentaGate-GNN on validation accuracy.

PentaGate-GNN-LC1 (lambda_c = 1: two DropNode views and the consistency loss) and PentaGate-GNN-LC0
(lambda_c = 0: a single view without DropNode) are each tuned on the same 4-configuration grid by
pentagate_benchmark.py. For every dataset the setting whose selected configuration has the higher mean
validation accuracy is kept as the proposed model. The test results are not used for this choice.

Writes results/<dataset>_selected.json (key "PentaGate-GNN") and copies the logged representative run
of the selected setting to results/<dataset>_selected_{y_true.npy, y_pred.npy, log.json} (Figures 4-5).
"""
import json
import os
import shutil

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

for ds in ["cora", "citeseer", "chameleon", "squirrel"]:
    lc1 = json.load(open(f"{R}/{ds}_main.json"))["PentaGate-GNN-LC1"]
    lc0 = json.load(open(f"{R}/{ds}_ablation.json"))["PentaGate-GNN-LC0"]
    use_lc1 = lc1["val"] >= lc0["val"]
    chosen, name = (lc1, "PentaGate-GNN-LC1") if use_lc1 else (lc0, "PentaGate-GNN-LC0")
    out = {"PentaGate-GNN": dict(chosen, lambda_c=1.0 if use_lc1 else 0.0,
                                 val_lambda1=lc1["val"], val_lambda0=lc0["val"])}
    json.dump(out, open(f"{R}/{ds}_selected.json", "w"), indent=1)
    for part in ["y_true.npy", "y_pred.npy", "log.json"]:
        shutil.copy(f"{R}/{ds}_{name}_{part}", f"{R}/{ds}_selected_{part}")
    print(f"{ds}: lambda_c = {out['PentaGate-GNN']['lambda_c']:.0f} "
          f"(validation accuracy {lc1['val']:.4f} with lambda_c = 1, {lc0['val']:.4f} with lambda_c = 0)")

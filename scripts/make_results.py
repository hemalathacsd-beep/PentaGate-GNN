"""Build every results table and results figure of the paper from the run files in results/.

Outputs (written to outputs/):
  tables/res_<dataset>.tex  Tables 6-9: accuracy, ROC-AUC, Macro-F1, precision, ECE of all models
  tables/rank.tex           Table 10: accuracy rank of every model on each dataset and mean rank
  tables/sig.tex            Table 11: paired t-tests of PentaGate-GNN against every baseline
  tables/ablation.tex       Table 13: ablation of the architecture, consistency training and calibration
  tables/hparams.tex        Table 4: selected hyper-parameters
  figures/fig3_ece.pdf      Figure 3: calibrated ECE of all models
  figures/fig4_confusion.pdf  Figure 4: confusion matrices of PentaGate-GNN
  figures/fig5_curves.pdf   Figure 5: training, validation and test accuracy and loss curves
  main_results.csv          all metrics (mean and standard deviation over 10 runs) and accuracy ranks
"""
import json
import os
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results"); P = os.path.join(ROOT, "outputs")
DS = [("cora", "Cora"), ("citeseer", "CiteSeer"), ("chameleon", "Chameleon-Filtered"), ("squirrel", "Squirrel-Filtered")]
NRUN = {"cora": 10, "citeseer": 10, "chameleon": 10, "squirrel": 10}
# main comparison: baselines (+ CaGCN) and the validation-selected PentaGate-GNN
FILES = {ds: [f"{ds}_main.json", f"{ds}_selected.json"] for ds, _ in DS}
# ablation variants
ABL = {ds: {"PentaGate w/o CR": (f"{ds}_ablation.json", "PentaGate-GNN-LC0"),
            "GPR-GNN + CR": (f"{ds}_ablation.json", "GPR-GNN-CR"),
            "LC1": (f"{ds}_main.json", "PentaGate-GNN-LC1")} for ds, _ in DS}
ORDER = ["GCN", "GAT", "GraphSAGE", "H2GCN", "MixHop", "APPNP", "GPR-GNN", "CaGCN", "PentaGate-GNN"]
NAME = {"PentaGate-GNN": "\\textbf{PentaGate-GNN (proposed)}"}
M = ["acc", "auc", "f1", "prec", "ece"]


def load(ds):
    S = {}
    for f in FILES[ds]:
        S.update(json.load(open(f"{R}/{f}")))
    return S


def runs(S, k):
    return S[k].get("runs_et") or S[k]["runs"]


def fmt(v, m):
    return f"{v.mean():.3f}$\\pm${v.std():.3f}" if m == "ece" else f"{100*v.mean():.2f}$\\pm${100*v.std():.2f}"


def fp(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


out = {}
os.makedirs(f"{P}/tables", exist_ok=True); os.makedirs(f"{P}/figures", exist_ok=True)
# ---------------------------------------------------------------- main tables
for ds, nm in DS:
    S = load(ds); out[ds] = S
    mean = {k: {m: np.mean([r[m] for r in runs(S, k)]) for m in M} for k in ORDER}
    best = {m: (min if m == "ece" else max)(mean[k][m] for k in ORDER) for m in M}
    rows = []
    for k in ORDER:
        cells = []
        for m in M:
            v = np.array([r[m] for r in runs(S, k)]); c = fmt(v, m)
            cells.append(f"\\textbf{{{c}}}" if abs(mean[k][m] - best[m]) < 1e-12 else c)
        rows.append(f"{NAME.get(k, k)} & " + " & ".join(cells) + " \\\\ \\hline")
    extra = ""
    tex = (f"\\begin{{table}}[htb]\n\\centering\n\\caption{{\\label{{Tab{nm.replace('-', '')}}}Results on {nm} (test set, mean $\\pm$ std over {NRUN[ds]} runs{extra}; "
           f"all models calibrated as described in Section~\\ref{{sec:setup}}; best in bold)}}\n\\footnotesize\n\\setlength{{\\tabcolsep}}{{2pt}}\n"
           "\\begin{tabular}{|l|c|c|c|c|c|} \\hline\n\\textbf{Model} & \\textbf{Accuracy (\\%)} & \\textbf{ROC-AUC (\\%)} & \\textbf{Macro-F1 (\\%)} & "
           "\\textbf{Precision (\\%)} & \\textbf{ECE $\\downarrow$} \\\\ \\hline\n" + "\n".join(rows) + "\n\\end{tabular}\n\\end{table}\n")
    open(f"{P}/tables/res_{ds}.tex", "w").write(tex)

# ---------------------------------------------------------------- accuracy ranks and CSV summary
acc = {ds: {k: np.mean([r["acc"] for r in runs(out[ds], k)]) for k in ORDER} for ds, _ in DS}
rank = {ds: {k: i + 1 for i, k in enumerate(sorted(ORDER, key=lambda k: -acc[ds][k]))} for ds, _ in DS}
SHORT = {"chameleon": "Chameleon-F.", "squirrel": "Squirrel-F."}
lines = []
for k in ORDER:
    r = [rank[ds][k] for ds, _ in DS]; mr = np.mean(r)
    first = k == "PentaGate-GNN"
    cells = [f"\\textbf{{{x}}}" if (x == 1) else str(x) for x in r]
    mcell = f"\\textbf{{{mr:.2f}}}" if first else f"{mr:.2f}"
    name = NAME.get(k, k) if first else k
    lines.append(f"{name:<9} & " + " & ".join(cells) + f" & {mcell} \\\\ \\hline")
rk = ("\\begin{table}[htb]\n\\centering\n\\caption{\\label{TabRank}Accuracy rank of every model on each dataset (1 = most accurate of the "
      "nine models; from Tables~\\ref{TabCora}--\\ref{TabSquirrelFiltered}) and mean rank over the four datasets}\n\\footnotesize\n"
      "\\begin{tabular}{|l|c|c|c|c|c|} \\hline\n\\textbf{Model} & \\textbf{Cora} & \\textbf{CiteSeer} & \\textbf{" + SHORT["chameleon"] +
      "} & \\textbf{" + SHORT["squirrel"] + "} & \\textbf{Mean rank} \\\\ \\hline\n" + "\n".join(lines) + "\n\\end{tabular}\n\\end{table}\n")
open(f"{P}/tables/rank.tex", "w").write(rk)
with open(f"{P}/main_results.csv", "w") as fh:
    fh.write("dataset,model," + ",".join(f"{m}_mean,{m}_std" for m in M) + ",accuracy_rank\n")
    for ds, _ in DS:
        for k in ORDER:
            v = {m: np.array([r[m] for r in runs(out[ds], k)]) for m in M}
            fh.write(f"{ds},{k}," + ",".join(f"{v[m].mean():.6f},{v[m].std():.6f}" for m in M) + f",{rank[ds][k]}\n")

# ---------------------------------------------------------------- significance
rows = []
for k in ORDER[:-1]:
    cells = []
    for ds, _ in DS:
        S = out[ds]
        a = np.array([r["acc"] for r in runs(S, "PentaGate-GNN")]); b = np.array([r["acc"] for r in runs(S, k)])
        ea = np.array([r["ece"] for r in runs(S, "PentaGate-GNN")]); eb = np.array([r["ece"] for r in runs(S, k)])
        pa = stats.ttest_rel(a, b)[1] if np.any(a != b) else 1.0; pe = stats.ttest_rel(ea, eb)[1]
        cells += [f"{100*(a.mean()-b.mean()):+.2f} ({fp(pa)})", f"{ea.mean()-eb.mean():+.3f} ({fp(pe)})"]
    rows.append(f"{k} & " + " & ".join(cells) + " \\\\ \\hline")
sig = ("\\begin{table}[htb]\n\\centering\n\\caption{\\label{TabSig}PentaGate-GNN minus each baseline: accuracy difference (percentage points) and ECE difference, "
       "with paired two-tailed $t$-test $p$-values over the seed-matched runs (10 per dataset) in parentheses "
       "(positive accuracy and negative ECE differences favour PentaGate-GNN)}\n"
       "\\scriptsize\n\\setlength{\\tabcolsep}{1.8pt}\n\\resizebox{\\textwidth}{!}{\\begin{tabular}{|l|c|c|c|c|c|c|c|c|} \\hline\n"
       "\\multirow{2}{*}{\\textbf{Baseline}} & \\multicolumn{2}{c|}{\\textbf{Cora}} & \\multicolumn{2}{c|}{\\textbf{CiteSeer}} & "
       "\\multicolumn{2}{c|}{\\textbf{Chameleon-Filtered}} & \\multicolumn{2}{c|}{\\textbf{Squirrel-Filtered}} \\\\ \\cline{2-9}\n"
       " & $\\Delta$Acc ($p$) & $\\Delta$ECE ($p$) & $\\Delta$Acc ($p$) & $\\Delta$ECE ($p$) & $\\Delta$Acc ($p$) & $\\Delta$ECE ($p$) "
       "& $\\Delta$Acc ($p$) & $\\Delta$ECE ($p$) \\\\ \\hline\n" + "\n".join(rows) + "\n\\end{tabular}}\n\\end{table}\n")
open(f"{P}/tables/sig.tex", "w").write(sig)

# ---------------------------------------------------------------- ablation
def acc_of(ds, label):
    if label == "GPR-GNN": rr = [r["acc"] for r in runs(out[ds], "GPR-GNN")]
    elif label == "PentaGate-GNN (full)": rr = [r["acc"] for r in runs(out[ds], "PentaGate-GNN")]
    elif ds not in ABL: return None
    else:
        f, k = ABL[ds][label]; rr = [r["acc"] for r in json.load(open(f"{R}/{f}"))[k]["runs"]]
    return np.array(rr)
rows = []
for label, desc in [("GPR-GNN", "GPR-GNN (low-pass channel only)"), ("GPR-GNN + CR", "GPR-GNN + consistency training"),
                    ("PentaGate w/o CR", "PentaGate-GNN, $\\lambda_c=0$ (no consistency training)"), ("LC1", "PentaGate-GNN, $\\lambda_c=1$ (consistency training)"), ("PentaGate-GNN (full)", "PentaGate-GNN, $\\lambda_c$ selected on validation (proposed)")]:
    cells = []
    for ds, _ in DS:
        v = acc_of(ds, label); cells.append("--" if v is None else f"{100*v.mean():.2f} $\\pm$ {100*v.std():.2f}")
    rows.append(f"{desc} & " + " & ".join(cells) + " \\\\ \\hline")
cal = []
for nmc, key in [("uncalibrated", "runs"), ("global temperature", "runs_ts"), ("entropy-aware temperature (Eq.~\\eqref{eq:cal})", "runs_et")]:
    cells = []
    for ds, _ in DS:
        v = np.array([r["ece"] for r in out[ds]["PentaGate-GNN"][key]]); cells.append(f"{v.mean():.3f} $\\pm$ {v.std():.3f}")
    cal.append(f"ECE, {nmc} & " + " & ".join(cells) + " \\\\ \\hline")
abl = ("\\begin{table}[htb]\n\\centering\n\\caption{\\label{TabAbl}Ablation: test accuracy (\\%) of the architecture and training components, and ECE of PentaGate-GNN "
       "under three calibration settings (mean $\\pm$ std over 10 runs)}\n\\footnotesize\n"
       "\\setlength{\\tabcolsep}{2.5pt}\n\\resizebox{\\textwidth}{!}{\\begin{tabular}{|l|c|c|c|c|} \\hline\n"
       "\\textbf{Variant} & \\textbf{Cora} & \\textbf{CiteSeer} & \\textbf{Chameleon-Filtered} & \\textbf{Squirrel-Filtered} \\\\ \\hline\n"
       + "\n".join(rows) + "\n" + "\n".join(cal) + "\n\\end{tabular}}\n\\end{table}\n")
open(f"{P}/tables/ablation.tex", "w").write(abl)

# ---------------------------------------------------------------- hyper-parameters
rows = []
for k in ORDER:
    if k == "CaGCN": continue
    cells = []
    for ds, _ in DS:
        c = out[ds][k]["cfg"]; cell = f"{c['dropout']} / {c['wd']:.0e}".replace("e-0", "e-")
        if k == "PentaGate-GNN": cell += f" / {out[ds][k]['lambda_c']:.0f}"
        cells.append(cell)
    rows.append(f"{NAME.get(k, k).replace('\\textbf{', '').replace('}', '')} & " + " & ".join(cells) + " \\\\ \\hline")
hp = ("\\begin{table}[htb]\n\\centering\n\\caption{\\label{TabHP}Selected dropout / weight decay per model, chosen on validation accuracy from 4 configurations per baseline; for PentaGate-GNN the selected consistency weight $\\lambda_c$ is also shown (dropout / weight decay / $\\lambda_c$, 8 configurations)}\n"
      "\\footnotesize\n\\begin{tabular}{|l|c|c|c|c|} \\hline\n\\textbf{Model} & \\textbf{Cora} & \\textbf{CiteSeer} & \\textbf{Chameleon-Filtered} & \\textbf{Squirrel-Filtered} \\\\ \\hline\n"
      + "\n".join(rows) + "\n\\end{tabular}\n\\end{table}\n")
open(f"{P}/tables/hparams.tex", "w").write(hp)

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "cm", "font.size": 8, "pdf.fonttype": 42})
INK = "#191919"; COL = ["#257de0", "#f47230", "#00b894", "#f2a600"]
models = ORDER
LAB = {"PentaGate-GNN": "PentaGate-\nGNN\n(proposed)", "GraphSAGE": "Graph-\nSAGE", "GPR-GNN": "GPR-\nGNN"}
labels = [LAB.get(m, m) for m in models]
fig, ax = plt.subplots(figsize=(6.69, 3.3)); bw = 0.21; x = np.arange(len(models)) * 1.12
for j, (ds, nm) in enumerate(DS):
    vals = [np.mean([r["ece"] for r in runs(out[ds], k)]) for k in models]
    xx = x + (j - 1.5) * bw
    ax.bar(xx, vals, bw, color=COL[j], edgecolor="white", linewidth=0.7, label=nm, zorder=2)
    for xi, v in zip(xx, vals):
        ax.text(xi, v + 0.0015, f"{v:.3f}", rotation=90, ha="center", va="bottom", fontsize=5.0, color=INK)
ax.axvspan(x[-1] - 0.55, x[-1] + 0.55, color="#eeeeee", zorder=0)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.2, linespacing=1.0); ax.get_xticklabels()[-1].set_fontweight("bold")
ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)
ax.set_ylabel("ECE (lower is better)"); ymax = max(np.mean([r["ece"] for r in runs(out[d], k)]) for d, _ in DS for k in models)
ax.set_ylim(0, ymax * 1.3); ax.yaxis.grid(True, color="#e3e3e3", lw=0.5, zorder=0); ax.set_axisbelow(True)
for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
ax.legend(ncol=4, fontsize=7.2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13))
fig.tight_layout(pad=0.3); fig.savefig(f"{P}/figures/fig3_ece.pdf"); plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(6.69, 6.6), gridspec_kw={"hspace": 0.42, "wspace": 0.28})
for ax, (ds, nm) in zip(axes.ravel(), DS):
    yt, yp = np.load(f"{R}/{ds}_selected_y_true.npy"), np.load(f"{R}/{ds}_selected_y_pred.npy")
    C = int(max(yt.max(), yp.max())) + 1; Mx = np.zeros((C, C), int); np.add.at(Mx, (yt, yp), 1)
    Rn = Mx / np.maximum(Mx.sum(1, keepdims=True), 1)
    im = ax.imshow(Rn, cmap="Blues", vmin=0, vmax=1)
    if C <= 10:
        for i in range(C):
            for j in range(C):
                ax.text(j, i, Mx[i, j], ha="center", va="center", fontsize=6.2, color="white" if Rn[i, j] > 0.55 else INK)
    ax.set_title(f"{nm} (n = {Mx.sum():,}, acc = {100*np.trace(Mx)/Mx.sum():.1f}%)", fontsize=7.5)
    tk = range(C) if C <= 10 else range(0, C, 5)
    ax.set_xticks(tk); ax.set_yticks(tk); ax.tick_params(labelsize=6.3, length=2)
    ax.set_xlabel("Predicted class", fontsize=7); ax.set_ylabel("True class", fontsize=7)
cb = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02); cb.set_label("Row-normalised frequency", fontsize=7); cb.ax.tick_params(labelsize=6.3)
fig.savefig(f"{P}/figures/fig4_confusion.pdf", bbox_inches="tight"); plt.close(fig)

fig, axes = plt.subplots(2, 4, figsize=(6.69, 3.8))
cc = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}
for k, (ds, nm) in enumerate(DS):
    L = json.load(open(f"{R}/{ds}_selected_log.json")); ep = [r["epoch"] for r in L]
    for m, lab in [("train", "Training"), ("val", "Validation"), ("test", "Test")]:
        axes[0, k].plot(ep, [r[f"{m}_acc"] for r in L], color=cc[m], lw=1.0, label=lab)
        axes[1, k].plot(ep, [r[f"{m}_loss"] for r in L], color=cc[m], lw=1.0)
    axes[0, k].set_title(nm, fontsize=7.4); axes[1, k].set_xlabel("Epoch", fontsize=7.2)
    for a in axes[:, k]:
        a.grid(color="#e5e5e5", lw=0.5); a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=6.3, length=2)
axes[0, 0].set_ylabel("(A) Accuracy", fontsize=7.4); axes[1, 0].set_ylabel("(B) Cross-entropy loss", fontsize=7.4)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.2, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(pad=0.4, rect=(0, 0.055, 1, 1)); fig.savefig(f"{P}/figures/fig5_curves.pdf"); plt.close(fig)
print("tables and figures written")

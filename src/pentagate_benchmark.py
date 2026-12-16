"""PentaGate-GNN and eight baseline graph neural networks under one evaluation protocol.

Reproduces all experiments of the paper "PentaGate-GNN: A Penta-Channel Gated Graph Neural Network with
Consistency Regularisation and Entropy-Aware Calibration for Node Classification on Homophilic and
Heterophilic Graphs".

Protocol (Section 5 of the paper)
  * Adam with decoupled weight decay, learning rate 0.01, hidden size 64, at most 500 epochs,
    early stopping on validation loss (patience 100), restoring the best-validation-loss checkpoint.
  * Hyper-parameters: dropout {0.5, 0.6} x weight decay {5e-4, 5e-5}, selected by mean validation
    accuracy over two runs (seeds 0 and 1 on splits 0 and 1). For PentaGate-GNN the consistency weight
    lambda_c in {0, 1} is selected in the same way (see select_lambda.py).
  * Final evaluation: 10 runs with seeds 100-109 (on the 10 official splits for the Wikipedia graphs).
  * Test metrics: accuracy, macro ROC-AUC (one-vs-rest), macro-F1, macro precision and ECE (15 bins),
    reported uncalibrated, after global temperature scaling and after entropy-aware calibration.

Usage
  python pentagate_benchmark.py <cora|citeseer|chameleon|squirrel> <model,model,...> <tag>
Results are written to results/<dataset>_<tag>.json (merged with an existing file of the same name).
"""
import os
import sys
import json
import pickle
import time
import itertools

# deterministic single-threaded CPU execution
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import numpy as np
import scipy.sparse as sp
import jax
import jax.numpy as jnp
import optax
from sklearn.metrics import f1_score, precision_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("PG_DATA", os.path.join(ROOT, "data"))
OUT = os.environ.get("PG_OUT", os.path.join(ROOT, "results"))
os.makedirs(OUT, exist_ok=True)


# =========================================================== data
def load_planetoid(name):
    objs = []
    for s in ["x", "y", "tx", "ty", "allx", "ally", "graph"]:
        with open(f"{DATA}/ind.{name}.{s}", "rb") as f:
            objs.append(pickle.load(f, encoding="latin1"))
    x, y, tx, ty, allx, ally, graph = objs
    test_idx = [int(l) for l in open(f"{DATA}/ind.{name}.test.index")]
    ts = np.sort(test_idx)
    if name == "citeseer":
        full = range(min(test_idx), max(test_idx) + 1)
        t2 = sp.lil_matrix((len(full), x.shape[1])); t2[ts - min(ts), :] = tx; tx = t2
        y2 = np.zeros((len(full), y.shape[1])); y2[ts - min(ts), :] = ty; ty = y2
    feats = sp.vstack((allx, tx)).tolil(); feats[test_idx, :] = feats[ts, :]
    lab = np.vstack((ally, ty)); lab[test_idx, :] = lab[ts, :]
    X = np.asarray(feats.todense(), np.float32); X /= np.maximum(X.sum(1, keepdims=True), 1e-12)
    n = X.shape[0]; s, d = [], []
    for i, nb in graph.items():
        for j in nb:
            if i != j and j < n:
                s += [i, j]; d += [j, i]
    E = np.unique(np.stack([s, d], 1), axis=0)
    yy = lab.argmax(1); has = lab.sum(1) > 0
    ntr = y.shape[0]
    tr = np.zeros(n, bool); tr[:ntr] = True
    va = np.zeros(n, bool); va[ntr:ntr + 500] = True
    te = np.zeros(n, bool); te[ts] = True; te &= has
    return dict(X=X, y=yy, E=E, splits=[(tr, va, te)] * 10, name=name)


def load_chameleon(fn="chameleon_filtered"):
    d = np.load(f"{DATA}/{fn}.npz")
    e = d["edges"]; E = np.unique(np.concatenate([e, e[:, ::-1]]), axis=0); E = E[E[:, 0] != E[:, 1]]
    sp_ = [(d["train_masks"][k], d["val_masks"][k], d["test_masks"][k]) for k in range(10)]
    return dict(X=d["node_features"].astype(np.float32), y=d["node_labels"].astype(int), E=E, splits=sp_,
                name=fn.replace("_", "-"))


def graph_ops(E, n):
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)).tocsr()
    def sym(M):
        M = M.tocoo(); deg = np.asarray(M.sum(1)).ravel(); dinv = np.where(deg > 0, deg ** -0.5, 0)
        return (jnp.array(M.row), jnp.array(M.col), jnp.array((dinv[M.row] * M.data * dinv[M.col]).astype(np.float32)))
    A_self = A + sp.eye(n)
    A2 = (A @ A); A2.setdiag(0); A2 = ((A2 > 0).astype(float) - A.multiply(A2 > 0)); A2.eliminate_zeros()
    A2 = (A2 > 0).astype(float)
    deg = np.asarray(A.sum(1)).ravel()
    a1 = sym(A)
    G = dict(n=n, hat=sym(A_self), a1=a1, a2=sym(A2),
             mean=(jnp.array(E[:, 0]), jnp.array(E[:, 1]), jnp.array((1.0 / np.maximum(deg[E[:, 0]], 1)).astype(np.float32))),
             e_src=jnp.array(E[:, 0]), e_dst=jnp.array(E[:, 1]))
    A_self_coo = A_self.tocoo(); G["loop_src"], G["loop_dst"] = jnp.array(A_self_coo.row), jnp.array(A_self_coo.col)
    return G


def spmm(op, H, n):
    s, d, w = op
    return jax.ops.segment_sum(w[:, None] * H[d], s, num_segments=n)


# =========================================================== models
def glorot(k, shape):
    lim = np.sqrt(6.0 / (shape[0] + shape[1])); return jax.random.uniform(k, shape, minval=-lim, maxval=lim)

def lin(k, i, o):
    return {"W": glorot(k, (i, o)), "b": jnp.zeros(o)}

def ap(l, x):
    return x @ l["W"] + l["b"]

def sx_drop(X, rate, k, train):
    """dropout on the non-zero entries of the sparse feature matrix (identical to dense dropout on X)"""
    v = X["vals"]
    if not train or rate == 0: return v
    return jnp.where(jax.random.bernoulli(k, 1 - rate, v.shape), v / (1 - rate), 0.0)


def dropnode(X, v, rate, k, train):
    """DropNode (GRAND): drop whole node feature rows with prob. rate, rescale by 1/(1-rate)"""
    if not train or rate == 0: return v
    keep = jax.random.bernoulli(k, 1 - rate, (X["n"],))
    return jnp.where(keep[X["rows"]], v / (1 - rate), 0.0)


def xw(X, v, W):
    """sparse feature matrix (stored as non-zero entries) times dense weight matrix"""
    return jax.ops.segment_sum(v[:, None] * W[X["cols"]], X["rows"], num_segments=X["n"])


def dropout(x, rate, k, train):
    if not train or rate == 0: return x
    return jnp.where(jax.random.bernoulli(k, 1 - rate, x.shape), x / (1 - rate), 0.0)


def m_gcn(F, C, c):
    def init(k):
        k1, k2 = jax.random.split(k); return {"l1": lin(k1, F, c["hidden"]), "l2": lin(k2, c["hidden"], C)}
    def apply(p, X, G, k, train):
        k1, k2 = jax.random.split(k); n = G["n"]
        h = jax.nn.relu(spmm(G["hat"], xw(X, sx_drop(X, c["dropout"], k1, train), p["l1"]["W"]), n) + p["l1"]["b"])
        h = dropout(h, c["dropout"], k2, train)
        return spmm(G["hat"], h @ p["l2"]["W"], n) + p["l2"]["b"], 0.0
    return init, apply


def m_sage(F, C, c):
    def init(k):
        ks = jax.random.split(k, 4)
        return {"s1": lin(ks[0], F, c["hidden"]), "n1": lin(ks[1], F, c["hidden"]),
                "s2": lin(ks[2], c["hidden"], C), "n2": lin(ks[3], c["hidden"], C)}
    def apply(p, X, G, k, train):
        k1, k2 = jax.random.split(k); n = G["n"]; v = sx_drop(X, c["dropout"], k1, train)
        h = jax.nn.relu(xw(X, v, p["s1"]["W"]) + p["s1"]["b"] + spmm(G["mean"], xw(X, v, p["n1"]["W"]), n) + p["n1"]["b"])
        h = dropout(h, c["dropout"], k2, train)
        return ap(p["s2"], h) + ap(p["n2"], spmm(G["mean"], h, n)), 0.0
    return init, apply


def gat_layer(p, H, G, heads, out, concat, k, train, att_drop, HW=None):
    n = G["n"]; s, d = G["loop_src"], G["loop_dst"]
    Wh = ((H @ p["W"]) if HW is None else HW).reshape(n, heads, out)
    e = jax.nn.leaky_relu((Wh * p["as"]).sum(-1)[s] + (Wh * p["ad"]).sum(-1)[d], 0.2)
    e = e - jax.ops.segment_max(e, s, num_segments=n)[s]
    e = jnp.exp(e); att = e / (jax.ops.segment_sum(e, s, num_segments=n)[s] + 1e-16)
    att = dropout(att, att_drop, k, train)
    o = jax.ops.segment_sum(att[..., None] * Wh[d], s, num_segments=n)
    return (o.reshape(n, heads * out) if concat else o.mean(1)) + p["b"]


def m_gat(F, C, c):
    H1, h = 8, max(c["hidden"] // 8, 8)
    def init(k):
        ks = jax.random.split(k, 6)
        return {"g1": {"W": glorot(ks[0], (F, H1 * h)), "as": glorot(ks[1], (H1, h)), "ad": glorot(ks[2], (H1, h)),
                       "b": jnp.zeros(H1 * h)},
                "g2": {"W": glorot(ks[3], (H1 * h, C)), "as": glorot(ks[4], (1, C)), "ad": glorot(ks[5], (1, C)),
                       "b": jnp.zeros(C)}}
    def apply(p, X, G, k, train):
        ks = jax.random.split(k, 4)
        XW = xw(X, sx_drop(X, c["dropout"], ks[0], train), p["g1"]["W"])
        x = jax.nn.elu(gat_layer(p["g1"], None, G, H1, h, True, ks[1], train, c["dropout"], HW=XW))
        x = dropout(x, c["dropout"], ks[2], train)
        return gat_layer(p["g2"], x, G, 1, C, False, ks[3], train, c["dropout"]), 0.0
    return init, apply


def m_mixhop(F, C, c):
    h = c["hidden"]
    def init(k):
        ks = jax.random.split(k, 7)
        return {"a": [lin(ks[i], F, h) for i in range(3)], "b": [lin(ks[3 + i], 3 * h, h) for i in range(3)],
                "o": lin(ks[6], 3 * h, C)}
    def mix(ls, x, G):                       # powers 0,1,2 of A_hat, one projection each
        outs, z = [], x
        for i, l in enumerate(ls):
            outs.append(ap(l, z)); z = spmm(G["hat"], z, G["n"])
        return jnp.concatenate(outs, 1)
    def mix_sparse(ls, X, v, G):
        outs = []
        for i, l in enumerate(ls):
            z = xw(X, v, l["W"])
            for _ in range(i): z = spmm(G["hat"], z, G["n"])
            outs.append(z + l["b"])
        return jnp.concatenate(outs, 1)
    def apply(p, X, G, k, train):
        ks = jax.random.split(k, 3)
        x = jax.nn.relu(mix_sparse(p["a"], X, sx_drop(X, c["dropout"], ks[0], train), G))
        x = jax.nn.relu(mix(p["b"], dropout(x, c["dropout"], ks[1], train), G))
        return ap(p["o"], dropout(x, c["dropout"], ks[2], train)), 0.0
    return init, apply


def m_h2gcn(F, C, c):
    h = c["hidden"]
    def init(k):
        k1, k2 = jax.random.split(k); return {"e": lin(k1, F, h), "o": lin(k2, h + 2 * h + 4 * h, C)}
    def apply(p, X, G, k, train):
        k1, k2 = jax.random.split(k); n = G["n"]
        r0 = jax.nn.relu(xw(X, sx_drop(X, c["dropout"], k1, train), p["e"]["W"]) + p["e"]["b"])
        r1 = jnp.concatenate([spmm(G["a1"], r0, n), spmm(G["a2"], r0, n)], 1)
        r2 = jnp.concatenate([spmm(G["a1"], r1, n), spmm(G["a2"], r1, n)], 1)
        return ap(p["o"], dropout(jnp.concatenate([r0, r1, r2], 1), c["dropout"], k2, train)), 0.0
    return init, apply


def mlp2(p, X, c, k, train):
    k1, k2, k3 = jax.random.split(k, 3)
    v0 = dropnode(X, X["vals"], c.get("dropnode", 0.0), k3, train)
    h = jax.nn.relu(xw(X, sx_drop({**X, "vals": v0}, c["dropout"], k1, train), p["l1"]["W"]) + p["l1"]["b"])
    return ap(p["l2"], dropout(h, c["dropout"], k2, train))


def m_appnp(F, C, c):
    def init(k):
        k1, k2 = jax.random.split(k); return {"l1": lin(k1, F, c["hidden"]), "l2": lin(k2, c["hidden"], C)}
    def apply(p, X, G, k, train):
        Z = mlp2(p, X, c, k, train); H = Z
        for _ in range(10):
            H = (1 - c["alpha"]) * spmm(G["hat"], H, G["n"]) + c["alpha"] * Z
        return H, 0.0
    return init, apply


def m_gprgnn(F, C, c):
    def init(k):
        k1, k2 = jax.random.split(k); a = c["alpha"]
        g = jnp.array([a * (1 - a) ** i for i in range(10)] + [(1 - a) ** 10], jnp.float32)
        return {"l1": lin(k1, F, c["hidden"]), "l2": lin(k2, c["hidden"], C), "g": g}
    def apply(p, X, G, k, train):
        Z = mlp2(p, X, c, k, train); H = Z; out = p["g"][0] * Z
        for i in range(1, 11):
            H = spmm(G["hat"], H, G["n"]); out = out + p["g"][i] * H
        return out, 0.0
    return init, apply


def m_pentagate(F, C, c):
    """PentaGate-GNN (Section 4): shared encoder H = ReLU(X W1) and five filter channels
    low-pass sum_k gamma_k A_hat^k H (learnable, personalised-PageRank initialisation), high-pass H - A_hat H,
    ego H, 1-hop A1 H and exact 2-hop A2 H, combined by a node-wise softmax gate (temperature tau = 3)."""
    h, K, a0, T, NC = c["hidden"], 10, 0.1, 3.0, 5
    def init(k):
        ks = jax.random.split(k, 2 + 2 * NC)
        g = jnp.array([a0 * (1 - a0) ** i for i in range(K)] + [(1 - a0) ** K], jnp.float32)
        p = {"l1": lin(ks[0], F, h), "g": g}
        p["v"] = [glorot(ks[1 + i], (h, 1)) for i in range(NC)]
        p["out"] = [lin(ks[1 + NC + i], h, C) for i in range(NC)]
        return p
    def apply(p, X, G, k, train):
        ks = jax.random.split(k, 4); n = G["n"]
        v0 = dropnode(X, X["vals"], c.get("dropnode", 0.0), ks[3], train)
        H = jax.nn.relu(xw(X, sx_drop({**X, "vals": v0}, c["dropout"], ks[0], train), p["l1"]["W"]) + p["l1"]["b"])
        H = dropout(H, c["dropout"], ks[1], train)
        AH = spmm(G["hat"], H, n); low = p["g"][0] * H + p["g"][1] * AH; Hk = AH
        for kk in range(2, K + 1):
            Hk = spmm(G["hat"], Hk, n); low = low + p["g"][kk] * Hk
        chans = [low, H - AH, H, spmm(G["a1"], H, n), spmm(G["a2"], H, n)]
        sc = jnp.concatenate([jax.nn.relu(ch) @ v for ch, v in zip(chans, p["v"])], 1) / T
        gate = jax.nn.softmax(sc, axis=1)
        outs = [ap(o, dropout(ch, c["dropout"], ks[2], train)) for o, ch in zip(p["out"], chans)]
        return sum(gate[:, i:i + 1] * outs[i] for i in range(NC)), 0.0
    return init, apply


MODELS = {"GCN": m_gcn, "GAT": m_gat, "GraphSAGE": m_sage, "H2GCN": m_h2gcn, "MixHop": m_mixhop,
          "APPNP": m_appnp, "GPR-GNN": m_gprgnn,
          "PentaGate-GNN-LC1": m_pentagate,      # PentaGate-GNN with consistency training (lambda_c = 1)
          "PentaGate-GNN-LC0": m_pentagate,      # PentaGate-GNN without consistency training (lambda_c = 0)
          "GPR-GNN-CR": m_gprgnn}                # ablation: GPR-GNN with the same consistency training
LOGGED = ("PentaGate-GNN-LC1", "PentaGate-GNN-LC0")   # models whose first run is logged for Figures 4-5


# =========================================================== training / evaluation
def ece_score(prob, y, bins=15):
    conf, pred = prob.max(1), prob.argmax(1); e = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def macro_auc(y, prob):
    vals = [roc_auc_score(y == k, prob[:, k]) for k in range(prob.shape[1]) if 0 < (y == k).sum() < len(y)]
    return float(np.mean(vals))


def metrics(prob, y):
    pred = prob.argmax(1)
    return dict(acc=float((pred == y).mean()), auc=macro_auc(y, prob),
                f1=float(f1_score(y, pred, average="macro")),
                prec=float(precision_score(y, pred, average="macro", zero_division=0)), ece=ece_score(prob, y))


class Trainer:
    def __init__(self, ds, G, model, cfg):
        r, cc = np.nonzero(ds["X"])                # sparse bag-of-words features: keep non-zero entries only
        self.X = {"rows": jnp.array(r), "cols": jnp.array(cc), "vals": jnp.array(ds["X"][r, cc]), "n": ds["X"].shape[0]}
        self.y, self.G, self.cfg = ds["y"], G, cfg
        C = int(ds["y"].max()) + 1; self.C = C
        self.init, self.apply = MODELS[model](ds["X"].shape[1], C, cfg)
        self.opt = optax.adamw(cfg["lr"], weight_decay=cfg["wd"])
        y1h = jax.nn.one_hot(ds["y"], C); X, Gr, apply = self.X, G, self.apply

        S_, lam_c, T_ = cfg.get("samples", 1), cfg.get("cons", 0.0), cfg.get("sharpen", 0.5)
        def loss(p, k, m):
            if lam_c == 0:
                O, aux = apply(p, X, Gr, k, True)
                ce = -(jax.nn.log_softmax(O) * y1h).sum(1)
                return (ce * m).sum() / m.sum() + aux
            outs = [apply(p, X, Gr, kk, True) for kk in jax.random.split(k, S_)]
            ls = [jax.nn.log_softmax(O) for O, _ in outs]
            ce = sum((-(l * y1h).sum(1) * m).sum() / m.sum() for l in ls) / S_
            ps = [jnp.exp(l) for l in ls]; pbar = sum(ps) / S_
            sh = pbar ** (1.0 / T_); sh = jax.lax.stop_gradient(sh / sh.sum(1, keepdims=True))
            cons = sum(((pp - sh) ** 2).sum(1).mean() for pp in ps) / S_
            return ce + lam_c * cons + sum(a for _, a in outs) / S_
        def step(p, st, k, m):
            l, g = jax.value_and_grad(loss)(p, k, m); u, st = self.opt.update(g, st, p)
            return optax.apply_updates(p, u), st
        self.step = jax.jit(step)
        self.ev = jax.jit(lambda p: jax.nn.log_softmax(apply(p, X, Gr, jax.random.PRNGKey(0), False)[0]))

    def run(self, split, seed, log=False, max_epochs=500, patience=100):
        tr, va, te = [np.asarray(m, bool) for m in split]
        key = jax.random.PRNGKey(seed); p = self.init(key); st = self.opt.init(p)
        trm = jnp.array(tr, jnp.float32); y = self.y
        best, bv, bad, hist = p, 1e9, 0, []
        for ep in range(1, max_epochs + 1):
            key, k = jax.random.split(key); p, st = self.step(p, st, k, trm)
            lp = np.asarray(self.ev(p))
            vl = float(-lp[va, y[va]].mean())
            if log:
                r = {"epoch": ep}
                for nm, m in [("train", tr), ("val", va), ("test", te)]:
                    r[f"{nm}_acc"] = float((lp[m].argmax(1) == y[m]).mean()); r[f"{nm}_loss"] = float(-lp[m, y[m]].mean())
                hist.append(r)
            if vl < bv - 1e-4: bv, best, bad = vl, p, 0
            else:
                bad += 1
                if bad >= patience: break
        lp = np.asarray(self.ev(best)); prob = np.exp(lp)
        # post-hoc temperature scaling (Guo et al., 2017): one scalar T fitted on VALIDATION nodes by NLL
        def nll(T):
            z = lp[va] / T; z = z - z.max(1, keepdims=True); l = z - np.log(np.exp(z).sum(1, keepdims=True))
            return -l[np.arange(va.sum()), y[va]].mean()
        Ts = np.exp(np.linspace(np.log(0.2), np.log(10), 400)); T = float(Ts[np.argmin([nll(t) for t in Ts])])
        z = lp / T; z = z - z.max(1, keepdims=True); pts = np.exp(z); pts /= pts.sum(1, keepdims=True)
        # entropy-aware temperature: T_i = exp(a + b * normalised entropy_i), (a, b) fitted on VALIDATION by NLL
        Hn = -(prob * np.log(prob + 1e-12)).sum(1) / np.log(prob.shape[1])
        def sm(zz):
            zz = zz - zz.max(1, keepdims=True); e = np.exp(zz); return e / e.sum(1, keepdims=True)
        bst = (1e9, 0.0, 0.0)
        for a_ in np.linspace(-1.5, 1.5, 31):
            for b_ in np.linspace(-3, 3, 61):
                Tv = np.exp(a_ + b_ * Hn[va])[:, None]; pv = sm(lp[va] / Tv)
                v_ = -np.log(pv[np.arange(va.sum()), y[va]] + 1e-12).mean()
                if v_ < bst[0]: bst = (v_, a_, b_)
        pet = sm(lp / np.exp(bst[1] + bst[2] * Hn)[:, None])
        return dict(val_acc=float((lp[va].argmax(1) == y[va]).mean()), logits=lp, best=best,
                    test=metrics(prob[te], y[te]), test_ts=dict(metrics(pts[te], y[te]), T=T),
                    test_et=dict(metrics(pet[te], y[te]), a=float(bst[1]), b=float(bst[2])), te=te, va=va, hist=hist)


def cagcn_calibrate(base_logp, G, y, va, te, seed):
    """CaGCN: a 2-layer GCN on the base model's logits predicts a per-node temperature,
    trained on the validation nodes (Wang et al., 2021). Accuracy is that of the base GCN."""
    C = base_logp.shape[1]; Xl = jnp.array(base_logp); n = G["n"]
    k = jax.random.PRNGKey(seed); k1, k2 = jax.random.split(k)
    p = {"l1": lin(k1, C, 16), "l2": lin(k2, 16, 1)}
    opt = optax.adamw(0.01, weight_decay=5e-3); st = opt.init(p)
    y1h = jax.nn.one_hot(y, C); vm = jnp.array(va, jnp.float32)
    def temp(p, train, kk):
        h = jax.nn.relu(spmm(G["hat"], Xl @ p["l1"]["W"], n) + p["l1"]["b"])
        h = dropout(h, 0.5, kk, train)
        return jax.nn.softplus(spmm(G["hat"], h @ p["l2"]["W"], n) + p["l2"]["b"]) + 1e-2
    def loss(p, kk):
        lp = jax.nn.log_softmax(Xl * temp(p, True, kk))
        return -((lp * y1h).sum(1) * vm).sum() / vm.sum()
    @jax.jit
    def step(p, st, kk):
        g = jax.grad(loss)(p, kk); u, st = opt.update(g, st, p); return optax.apply_updates(p, u), st
    for _ in range(200):
        k, kk = jax.random.split(k); p, st = step(p, st, kk)
    prob = np.asarray(jax.nn.softmax(Xl * temp(p, False, k)))
    return metrics(prob[te], y[te])


# =========================================================== hyper-parameter grids
GRID = list(itertools.product([0.5, 0.6], [5e-4, 5e-5]))       # dropout x weight decay
CONSISTENCY = dict(dropnode=0.5, samples=2, cons=1.0, sharpen=0.5)   # GRAND defaults, not tuned


def grid(model):
    """Four configurations per model, selected on validation accuracy."""
    base = dict(hidden=64, lr=0.01)
    extra = dict(alpha=0.1) if model in ("APPNP", "GPR-GNN", "GPR-GNN-CR") else {}
    if model in ("PentaGate-GNN-LC1", "GPR-GNN-CR"):
        extra.update(CONSISTENCY)
    return [dict(base, dropout=dr, wd=wd, **extra) for dr, wd in GRID]


def load(dsname):
    if dsname in ("cora", "citeseer"):
        return load_planetoid(dsname)
    if dsname in ("chameleon", "squirrel"):
        return load_chameleon(f"{dsname}_filtered")
    raise ValueError(dsname)


def main(dsname, only=None, tag="main"):
    ds = load(dsname)
    G = graph_ops(ds["E"], ds["X"].shape[0])
    path = f"{OUT}/{dsname}_{tag}.json"
    summary = json.load(open(path)) if os.path.exists(path) else {}
    RUNS, EP, PAT = 10, 500, 100            # final runs, maximum epochs, early-stopping patience
    for model in (only or list(MODELS)):
        t0 = time.time()
        best_cfg, best_v = None, -1
        for cfg in grid(model):
            tr = Trainer(ds, G, model, cfg)
            v = np.mean([tr.run(ds["splits"][s], s)["val_acc"] for s in range(2)])
            if v > best_v:
                best_v, best_cfg = v, cfg
        tr = Trainer(ds, G, model, best_cfg)
        runs, runs_ts, runs_et, gcn_logits = [], [], [], []
        for s in range(RUNS):
            keep = model in LOGGED and s == 0
            r = tr.run(ds["splits"][s], 100 + s, log=keep, max_epochs=EP, patience=PAT)
            runs.append(r["test"]); runs_ts.append(r["test_ts"]); runs_et.append(r["test_et"])
            if model == "GCN":
                gcn_logits.append((r["logits"], r["va"], r["te"]))
            if keep:
                np.save(f"{OUT}/{dsname}_{model}_y_true.npy", ds["y"][r["te"]])
                np.save(f"{OUT}/{dsname}_{model}_y_pred.npy", r["logits"][r["te"]].argmax(1))
                json.dump(r["hist"], open(f"{OUT}/{dsname}_{model}_log.json", "w"))
        summary[model] = dict(cfg=best_cfg, val=best_v, runs=runs, runs_ts=runs_ts, runs_et=runs_et)
        acc = [r["acc"] for r in runs]
        print(f"{dsname} {model}: accuracy {100 * np.mean(acc):.2f} +/- {100 * np.std(acc):.2f} ({time.time() - t0:.0f} s)", flush=True)
        if gcn_logits:                         # CaGCN calibrates the GCN backbone of the same runs
            cr = [cagcn_calibrate(lp, G, ds["y"], va, te, s) for s, (lp, va, te) in enumerate(gcn_logits)]
            summary["CaGCN"] = dict(cfg="GCN backbone + CaGCN calibration", runs=cr)
            print(f"{dsname} CaGCN: accuracy {100 * np.mean([r['acc'] for r in cr]):.2f}", flush=True)
        json.dump(summary, open(path, "w"), indent=1, default=str)   # saved after every model


if __name__ == "__main__":
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    main(sys.argv[1], only, sys.argv[3] if len(sys.argv) > 3 else "main")

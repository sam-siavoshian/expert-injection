"""Gate experiment, step 2: fit readers for one feature family and save validation / test predictions.
usage: python readers.py FAMILY [linear,mlp,trees]     FAMILY in H U board outputs N Nplus
Nothing is selected here; analyse.py picks readers on validation.  See REGISTERED.md."""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(2)
HERE = os.path.dirname(os.path.abspath(__file__)); FE = os.environ.get("GATE_FEATS", os.path.join(HERE, "feats")); OUT = os.environ.get("GATE_OUT", os.path.join(HERE, "out"))
os.makedirs(OUT, exist_ok=True)
fam = sys.argv[1]; kinds = sys.argv[2].split(",") if len(sys.argv) > 2 else ["linear", "mlp"]
t0 = time.time(); log = lambda *a: print(fam, *a, f"[{time.time() - t0:.0f}s]", flush=True)
Z = np.load(os.path.join(FE, "small.npz")); split = Z["split"]; NT = len(split); ntr = int((split == 0).sum()); nva = int((split == 1).sum())
assert (split[:ntr] == 0).all() and (split[ntr:ntr + nva] == 1).all() and (split[ntr + nva:] == 2).all()
r = Z["rating"].astype(np.float32); rz = (r - r[:ntr].mean()) / r[:ntr].std()
T = torch.from_numpy(np.c_[rz, Z["Y"].astype(np.float32)])                       # (NT, 11): z-rating, ten themes
K = T.shape[1]
RED = os.environ.get("GATE_REDUCED") == "1"      # time-budget reduction for the secondary families only (REGISTERED.md addendum 3)

def compact(name):
    b = {"board": ["board", "rule"], "outputs": ["net", "shared"], "N": ["board", "rule", "net", "shared", "topmove"],
         "Nplus": ["board", "rule", "net", "shared", "topmove", "sol"]}[name]
    return np.concatenate([Z[k] for k in b], 1)

def load(name):
    """float32 (NT, D), filled block by block from the half-precision files."""
    if name in ("H", "U"):
        src = [np.load(os.path.join(FE, name + ".npy"), mmap_mode="r")]
    elif name == "board":
        src = [compact("board")]
    else:
        L = np.load(os.path.join(FE, "logits.npy"), mmap_mode="r"); P = np.load(os.path.join(FE, "probs.npy"), mmap_mode="r"); G = np.load(os.path.join(FE, "legal.npy"), mmap_mode="r")
        src = [L.reshape(NT, -1), P.reshape(NT, -1), G, compact(name)]
    D = sum(s.shape[1] for s in src); X = np.empty((NT, D), np.float32); c = 0
    for s in src:
        for i in range(0, NT, 4000): X[i:i + 4000, c:c + s.shape[1]] = s[i:i + 4000]
        c += s.shape[1]
    return X

def standardise(X):
    """in place: train mean / sd; constant columns -> 0; clipped to +-10 sd (see REGISTERED.md addendum)."""
    s1 = np.zeros(X.shape[1], np.float64); s2 = np.zeros(X.shape[1], np.float64)
    for i in range(0, ntr, 4000):
        c = X[i:min(i + 4000, ntr)].astype(np.float64); s1 += c.sum(0); s2 += (c * c).sum(0)
    mu = s1 / ntr; sd = np.sqrt(np.maximum(s2 / ntr - mu * mu, 0)); const = sd < 1e-6; sd[const] = 1.0
    mu, sd = mu.astype(np.float32), sd.astype(np.float32)
    for i in range(0, NT, 4000):
        c = X[i:i + 4000]; c -= mu; c /= sd; np.clip(c, -10, 10, out=c)
    return int(const.sum())

def loss_fn(out, y):                                                             # summed over the 11 targets, mean over puzzles
    return F.mse_loss(out[:, 0], y[:, 0]) + F.binary_cross_entropy_with_logits(out[:, 1:], y[:, 1:], reduction="none").mean(0).sum()

preds = {}
out_p = os.path.join(OUT, f"pred_{fam}.npz")
if os.path.exists(out_p): preds = dict(np.load(out_p))
save = lambda: np.savez(out_p, **preds)

if "linear" in kinds or "mlp" in kinds:
    Xn = load(fam); nconst = standardise(Xn); X = torch.from_numpy(Xn); D = X.shape[1]
    log("loaded", tuple(X.shape), "constant columns", nconst)
    Xtr, Ttr = X[:ntr], T[:ntr]

if "linear" in kinds:
    W = torch.zeros(D, K, requires_grad=True); b = torch.zeros(K, requires_grad=True)
    with torch.no_grad():
        p = Ttr[:, 1:].mean(0).clamp(1e-4, 1 - 1e-4); b[1:] = (p / (1 - p)).log()
    for l2 in ((1e-1, 1e-2) if RED else (1.0, 1e-1, 1e-2, 1e-3)):                  # strong -> weak, warm-started
        opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=100, history_size=10, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad(); l = loss_fn(Xtr @ W + b, Ttr) + l2 * (W ** 2).sum(); l.backward(); return l
        l0 = float(opt.step(closure))
        with torch.no_grad(): preds[f"linear|l2={l2:g}"] = (X[ntr:] @ W + b).numpy().astype(np.float32); lf = float(loss_fn(Xtr @ W + b, Ttr))
        log("linear l2", l2, "train loss", round(lf, 4)); save()

if "mlp" in kinds:
    for width, drop, wd in (((512, 0.2, 1e-2),) if RED else ((512, 0.2, 1e-2), (1024, 0.5, 5e-2))):
        torch.manual_seed(0); epochs = 10; bs = 256
        m = nn.Sequential(nn.Linear(D, width), nn.ReLU(), nn.Dropout(drop), nn.Linear(width, width), nn.ReLU(), nn.Dropout(drop), nn.Linear(width, K))
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=wd); steps = epochs * (ntr // bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
        for ep in range(epochs):
            perm = torch.randperm(ntr); m.train(); tot = 0.0
            for i in range(0, ntr - bs + 1, bs):
                j = perm[i:i + bs]; loss = loss_fn(m(X[j]), T[j]) / K; opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += float(loss)
            m.eval()
            with torch.no_grad(): preds[f"mlp|w={width}|ep={ep + 1}"] = torch.cat([m(X[i:i + 4000]) for i in range(ntr, NT, 4000)]).numpy().astype(np.float32)
            log("mlp", width, "epoch", ep + 1, "train loss", round(tot / (ntr // bs), 4))
        save()

if "trees" in kinds:
    from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
    Xc = compact(fam); stages = list(range(25, 301, 25)); P = {s: np.zeros((NT - ntr, K), np.float32) for s in stages}
    log("trees on compact features", Xc.shape)
    for k in range(K):
        cls = HistGradientBoostingRegressor if k == 0 else HistGradientBoostingClassifier
        g = cls(learning_rate=0.1, max_iter=300, max_leaf_nodes=31, max_features=0.5, early_stopping=False, random_state=0)
        g.fit(Xc[:ntr], T[:ntr, k].numpy() if k == 0 else T[:ntr, k].numpy().astype(int))
        it = g.staged_predict(Xc[ntr:]) if k == 0 else g.staged_decision_function(Xc[ntr:])
        for s, v in enumerate(it, 1):
            if s in P: P[s][:, k] = np.asarray(v).reshape(len(v), -1)[:, -1] if np.ndim(v) > 1 else v
        log("trees target", k)
    for s in stages: preds[f"trees|n={s}"] = P[s]
    save()
log("done", sorted(preds)[:3], len(preds))

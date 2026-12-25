"""Conditional behaviours on the tweet classifier: fixed and probe-gated writes under ONE fitting protocol.

Experiments 45 and 53 fitted the fixed write with soft targets and a penalty grid without zero, and reported that it
fails on "sarcasm" (reverse the polarity of ironic tweets) while a probe-gated write does not. A check run for this
project showed that a fixed gain-and-offset write fitted to the requested labels with no penalty is right on about as
many tweets as the gated write. This script gives both families the same treatment: targets (soft or hard), penalty
(0 to 1e-2) chosen by the share of requested labels on a held-out part of the fitting tweets, five resplits, scored on
the official test set. Probe probabilities for fitting tweets are out-of-fold.

    python experiments/64_tweets_writes_one_protocol.py     ->  results/tweets_writes_one_protocol.json
"""
import os, json, time, itertools, numpy as np, torch, torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); t0 = time.time(); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
Z = np.load(os.path.join(ROOT, "data", "tweets.npz")); W, b = torch.tensor(Z["W"]).double(), torch.tensor(Z["b"]).double(); NEG, FLIP, n = 0, np.array([2, 1, 0]), 768
PEN = (0.0, 1e-5, 1e-4, 1e-3, 1e-2); RESPLITS = 5; out_p = os.path.join(ROOT, "results", "tweets_writes_one_protocol.json"); res = {"penalties": PEN, "resplits": RESPLITS}
def want(task, z, y): own = z.argmax(1); return np.where(y == 1, NEG, own) if task == "offensive" else np.where(y == 1, FLIP[own], own)
def fit(A, G, T, l2, iters=300):
    """Gain and offset per gate channel: a + sum_j G[:, j] * (gamma_j * a + delta_j).  G = ones for the fixed write."""
    m = G.shape[1]
    def logits(v, A_, G_):
        v = v.view(m, 2, n); return (A_ + ((G_[:, :, None] * (v[None, :, 0] * A_[:, None] + v[None, :, 1])).sum(1))) @ W.T + b
    def fun(x):
        v = torch.tensor(x, requires_grad=True); loss = -(T * F.log_softmax(logits(v, A, G), 1)).sum(1).mean() + l2 * (v ** 2).sum(); loss.backward(); return float(loss.detach()), v.grad.numpy()
    r = minimize(fun, np.zeros(m * 2 * n), jac=True, method="L-BFGS-B", options=dict(maxiter=iters, maxfun=2 * iters)); v = torch.tensor(r.x)
    return (lambda A_, G_: logits(v, A_, G_).argmax(1).numpy()), int(r.nit), bool(r.success)
def score(pred, own, w):
    ch = w != own; return dict(right=float((pred == w).mean()), changed_where_asked=float((pred[ch] == w[ch]).mean()), kept_where_not_asked=float((pred[~ch] == own[~ch]).mean()))
for name, task in (("sarcasm", "irony"), ("moderate", "offensive")):
    cat = lambda k: np.concatenate([Z[f"{task}_train_{k}"], Z[f"{task}_validation_{k}"]])
    z, y, a = cat("z"), cat("y"), cat("a"); zte, yte, ate = Z[f"{task}_test_z"], Z[f"{task}_test_y"], Z[f"{task}_test_a"]
    if len(y) > 5000: keep = np.sort(np.random.RandomState(0).choice(len(y), 5000, replace=False)); z, y, a = z[keep], y[keep], a[keep]
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
    p_oof = cross_val_predict(probe, a, y, cv=5, method="predict_proba")[:, 1]; p_te = probe.fit(a, y).predict_proba(ate)[:, 1]
    w, wte, own_te = want(task, z, y), want(task, zte, yte), zte.argmax(1); soft = F.softmax(torch.tensor(z).double(), 1)
    Tsoft = torch.where(torch.tensor(y == 1)[:, None], (F.one_hot(torch.full((len(y),), NEG), 3).double() if task == "offensive" else soft[:, [2, 1, 0]]), soft); Thard = F.one_hot(torch.tensor(w), 3).double()
    A, Ate = torch.tensor(a).double(), torch.tensor(ate).double()
    gates = {"fixed": (torch.ones(len(y), 1).double(), torch.ones(len(yte), 1).double()),
             "gated": (torch.stack([torch.ones(len(y)), torch.tensor(p_oof)], 1).double(), torch.stack([torch.ones(len(yte)), torch.tensor(p_te)], 1).double())}
    res[name] = dict(n_fit=int(len(y)), n_test=int(len(yte)), n_change=int((wte != own_te).sum()), nothing=score(own_te, own_te, wte),
                     always_apply=score(np.full_like(own_te, NEG) if task == "offensive" else FLIP[own_te], own_te, wte), probe_then_rule=score(np.where(p_te > 0.5, (NEG if task == "offensive" else FLIP[own_te]), own_te), own_te, wte))
    for fam, (G, Gte) in gates.items():
        runs = []
        for s in range(RESPLITS):
            perm = np.random.RandomState(100 + s).permutation(len(y)); va, tr = perm[: len(y) // 5], perm[len(y) // 5:]; best = None
            for (tn, T), l2 in itertools.product((("soft", Tsoft), ("hard", Thard)), PEN):
                f, it, ok = fit(A[tr], G[tr], T[tr], l2); v = float((f(A[va], G[va]) == w[va]).mean())
                if best is None or v > best[0]: best = (v, tn, l2, f, it, ok)
            r = dict(score(best[3](Ate, Gte), own_te, wte), val_right=best[0], targets=best[1], l2=best[2], iterations=best[4], solver_success=best[5]); runs.append(r)
            print(name, fam, s, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()}, f"{time.time() - t0:.0f}s", flush=True)
        rr = np.array([r["right"] for r in runs]); res[name][fam] = dict(right_mean=float(rr.mean()), right_min=float(rr.min()), right_max=float(rr.max()), runs=runs)
        json.dump(res, open(out_p, "w"), indent=1)
    d = np.array([g["right"] - f["right"] for g, f in zip(res[name]["gated"]["runs"], res[name]["fixed"]["runs"])]); res[name]["gated_minus_fixed"] = dict(mean=float(d.mean()), min=float(d.min()), max=float(d.max()))
    json.dump(res, open(out_p, "w"), indent=1); print(name, "nothing", res[name]["nothing"]["right"], "fixed", res[name]["fixed"]["right_mean"], "gated", res[name]["gated"]["right_mean"], "rule", res[name]["probe_then_rule"]["right"], flush=True)
print("done", f"{time.time() - t0:.0f}s")

# The output side under the same protocol: the requested label predicted from the three logits alone, by a multinomial
# logistic regression (an affine map of the outputs) or a small network, chosen on the same held-out part.
from sklearn.neural_network import MLPClassifier
res = json.load(open(out_p))
for name, task in (("sarcasm", "irony"), ("moderate", "offensive")):
    cat = lambda k: np.concatenate([Z[f"{task}_train_{k}"], Z[f"{task}_validation_{k}"]]); z, y = cat("z"), cat("y"); zte, yte = Z[f"{task}_test_z"], Z[f"{task}_test_y"]
    if len(y) > 5000: keep = np.sort(np.random.RandomState(0).choice(len(y), 5000, replace=False)); z, y = z[keep], y[keep]
    w, wte, own_te = want(task, z, y), want(task, zte, yte), zte.argmax(1); runs = []
    for s in range(RESPLITS):
        perm = np.random.RandomState(100 + s).permutation(len(y)); va, tr = perm[: len(y) // 5], perm[len(y) // 5:]; best = None
        cands = [("affine", C, make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))) for C in (0.1, 1.0, 10.0, 1000.0)] + \
                [("network", h, make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(h, h), max_iter=600, random_state=s))) for h in (16, 64)]
        for kind, hp, m in cands:
            m.fit(z[tr], w[tr]); v = float((m.predict(z[va]) == w[va]).mean())
            if best is None or v > best[0]: best = (v, kind, hp, m)
        runs.append(dict(score(best[3].predict(zte), own_te, wte), val_right=best[0], kind=best[1], hyper=best[2]))
    rr = np.array([r["right"] for r in runs]); res[name]["outputs_refit"] = dict(right_mean=float(rr.mean()), right_min=float(rr.min()), right_max=float(rr.max()), runs=runs)
    print(name, "outputs refit", round(float(rr.mean()), 4), [r["kind"] for r in runs], flush=True)
json.dump(res, open(out_p, "w"), indent=1); print("done outputs", f"{time.time() - t0:.0f}s")

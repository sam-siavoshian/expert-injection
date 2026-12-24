"""Third testbed, without a language model: what a frozen public sentiment classifier knows and does not output, and what a
convex write at its last hidden layer can make it do that no function of its outputs can.

Reading   : probes for emotion (4 classes), irony and offensive language (2 classes each) from (i) the label the classifier outputs,
            (ii) its three logits, linearly and through a small network (an estimate of the best consumer of the outputs),
            (iii) the vector a feeding its final layer, (iv) the kernel component of a, (v) two pooled earlier layers.
Writing   : two behaviours that have NO rule on the outputs, because they depend on a property the outputs do not carry:
            moderate - an offensive tweet is labelled negative, every other tweet keeps the classifier's label;
            sarcasm  - an ironic tweet has its polarity reversed, every other tweet keeps the classifier's label.
            Compared: the convex write of the paper (gain and offset on a), the best affine map of the outputs (convex), a small network
            on the outputs, and the pipeline "probe on a, then the rule".
Output: results/tweets_read_write.json"""
import os, sys, json, time, warnings, numpy as np, torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import graft
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import balanced_accuracy_score, f1_score
warnings.filterwarnings("ignore"); torch.manual_seed(0); np.random.seed(0)
Z = np.load(os.path.join(ROOT, "data", "tweets.npz")); W = torch.tensor(Z["W"]).double(); b = torch.tensor(Z["b"]).double(); t0 = time.time()
res = {"rank_W": int(torch.linalg.matrix_rank(W)), "dim_a": int(W.shape[1])}; res["kernel_dim"] = res["dim_a"] - res["rank_W"]
def log(*a): print(*a, f"{time.time() - t0:.0f}s", flush=True)
def get(task, split, k): return Z[f"{task}_{split}_{k}"]
def tv(task, k): return np.concatenate([get(task, "train", k), get(task, "validation", k)])            # fitting uses train and validation
Q = torch.linalg.qr(W.T)[0].float()                                                                        # orthonormal basis of the row space of W
def kernel_part(a): a = torch.tensor(a); return (a - (a @ Q) @ Q.T).numpy()
def std(tr, te): mu, sd = tr.mean(0), tr.std(0) + 1e-6; return (tr - mu) / sd, (te - mu) / sd
def linear(Xtr, ytr, Xte):
    Xtr, Xte = std(Xtr, Xte)
    g = GridSearchCV(LogisticRegression(max_iter=3000, class_weight="balanced"), {"C": [0.001, 0.01, 0.1, 1.0]}, cv=5, scoring="balanced_accuracy").fit(Xtr, ytr)
    return g.predict(Xte)
def network(Xtr, ytr, Xte):                                                                                # small network on the outputs, classes re-weighted by resampling
    Xtr, Xte = std(Xtr, Xte); rs = np.random.RandomState(0); cls = np.unique(ytr); n = max((ytr == c).sum() for c in cls)
    idx = np.concatenate([rs.choice(np.where(ytr == c)[0], n) for c in cls])
    return MLPClassifier((64, 64), max_iter=400, early_stopping=True, random_state=0).fit(Xtr[idx], ytr[idx]).predict(Xte)
def score(y, p): return {"balanced": float(balanced_accuracy_score(y, p)), "macro_f1": float(f1_score(y, p, average="macro")), "acc": float((y == p).mean())}

# ---------------------------------------------------------------- reading
res["read"] = {}; onehot = lambda z: np.eye(3)[z.argmax(1)]
out_p_ = os.path.join(ROOT, "results", "tweets_read_write.json"); SKIP = "--skip_read" in sys.argv and os.path.exists(out_p_)
if SKIP: res["read"] = json.load(open(out_p_))["read"]
for task in (() if SKIP else ("emotion", "irony", "offensive")):
    ytr, yte = tv(task, "y"), get(task, "test", "y"); r = {"n_train": int(len(ytr)), "n_test": int(len(yte)), "classes": int(ytr.max() + 1), "majority": float(np.bincount(yte).max() / len(yte))}
    ztr, zte, atr, ate = tv(task, "z"), get(task, "test", "z"), tv(task, "a"), get(task, "test", "a")
    feats = {"label": (onehot(ztr), onehot(zte)), "logits": (ztr, zte), "a": (atr, ate), "a_kernel": (kernel_part(atr), kernel_part(ate)),
             "mid6": (tv(task, "m6"), get(task, "test", "m6")), "mid9": (tv(task, "m9"), get(task, "test", "m9")),
             "all": (np.concatenate([atr, tv(task, "m6"), tv(task, "m9")], 1), np.concatenate([ate, get(task, "test", "m6"), get(task, "test", "m9")], 1))}
    for k, (a_, b_) in feats.items():
        r[k] = score(yte, linear(a_, ytr, b_)); log("read", task, k, {m: round(v, 3) for m, v in r[k].items()})
    r["logits_network"] = score(yte, network(ztr, ytr, zte)); log("read", task, "logits_network", {m: round(v, 3) for m, v in r["logits_network"].items()})
    res["read"][task] = r

# ---------------------------------------------------------------- writing
NEG, NEU, POS = 0, 1, 2; FLIP = np.array([POS, NEU, NEG])
def ideal(task, z, y):                                                           # the label the behaviour asks for, given the hidden property y
    own = z.argmax(1)
    return np.where(y == 1, NEG, own) if task == "offensive" else np.where(y == 1, FLIP[own], own)
def target(task, z, y):                                                          # the distribution the write is fitted to
    p = F.softmax(torch.tensor(z).double(), 1)
    if task == "offensive": t = torch.where(torch.tensor(y == 1)[:, None], F.one_hot(torch.full((len(y),), NEG), 3).double(), p)
    else: t = torch.where(torch.tensor(y == 1)[:, None], p[:, [POS, NEU, NEG]], p)
    return t
def report(task, z, y, pred):
    own = z.argmax(1); want = ideal(task, z, y); change = want != own                                    # tweets on which the behaviour asks for another label
    return {"right": float((pred == want).mean()), "changed_where_asked": float((pred[change] == want[change]).mean()), "kept_where_not_asked": float((pred[~change] == own[~change]).mean()),
            "balanced": float(0.5 * ((pred[change] == want[change]).mean() + (pred[~change] == own[~change]).mean())), "share_asked": float(change.mean())}
def fit_affine_outputs(ztr, T, full=True, iters=500):                           # best affine map (or offset) of the three logits: a convex problem
    M = torch.eye(3, dtype=torch.double).requires_grad_(full); c = torch.zeros(3, dtype=torch.double, requires_grad=True); zt = torch.tensor(ztr).double()
    opt = torch.optim.LBFGS([M, c] if full else [c], max_iter=iters, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); loss = -(T * F.log_softmax(zt @ M.T + c, 1)).sum(1).mean(); loss.backward(); return loss
    opt.step(closure); return M.detach(), c.detach()
res["write"] = {}; res["sentiment_check"] = float((Z["sentiment_test_z"].argmax(1) == Z["sentiment_test_y"]).mean())
zs, as_, ys = Z["sentiment_test_z"], torch.tensor(Z["sentiment_test_a"]).double(), Z["sentiment_test_y"]
for name, task in (("moderate", "offensive"), ("sarcasm", "irony")):
    ztr, ytr, atr = tv(task, "z"), tv(task, "y"), torch.tensor(tv(task, "a")).double(); zte, yte, ate = get(task, "test", "z"), get(task, "test", "y"), torch.tensor(get(task, "test", "a")).double()
    T = target(task, ztr, ytr); r = {}
    r["unsteered"] = report(task, zte, yte, zte.argmax(1))
    for full, key in ((False, "output_offset"), (True, "output_affine")):
        M, c = fit_affine_outputs(ztr, T, full); r[key] = report(task, zte, yte, (torch.tensor(zte).double() @ M.T + c).argmax(1).numpy())
        r[key]["sentiment_labels_changed"] = float(((torch.tensor(zs).double() @ M.T + c).argmax(1).numpy() != zs.argmax(1)).mean())
    net_ = MLPClassifier((64, 64), max_iter=400, early_stopping=True, random_state=0).fit(*std(ztr, ztr)[:1], ideal(task, ztr, ytr)); r["output_network"] = report(task, zte, yte, net_.predict(std(ztr, zte)[1]))
    for gain, offset, key in ((True, False, "hidden_gain"), (True, True, "hidden_gain_offset")):
        for l2 in (1e-2, 1e-3, 1e-4):                                          # the penalty is chosen on a fifth of the fitting tweets
            n = len(ztr); rs = np.random.RandomState(0); perm = rs.permutation(n); va, tr_ = perm[: n // 5], perm[n // 5:]
            g, d, _ = graft.solve.solve_write(atr[tr_], W, b, T[tr_], gain=gain, offset=offset, max_gain=None, l2=l2, iters=300)
            v = report(task, ztr[va], ytr[va], ((atr[va] * (1 + g.double()) + d.double()) @ W.T + b).argmax(1).numpy())["balanced"]
            if l2 == 1e-2 or v > best[0]: best = (v, l2)
        g, d, info = graft.solve.solve_write(atr, W, b, T, gain=gain, offset=offset, max_gain=None, l2=best[1], iters=300)
        r[key] = report(task, zte, yte, ((ate * (1 + g.double()) + d.double()) @ W.T + b).argmax(1).numpy()); r[key]["l2"] = best[1]; r[key]["n_params"] = int(768 * (1 + offset)); r[key]["loss"] = info["loss"]; r[key]["loss_unsteered"] = info["loss_unsteered"]; r[key]["converged"] = info["converged"]
        r[key]["sentiment_labels_changed"] = float((((as_ * (1 + g.double()) + d.double()) @ W.T + b).argmax(1).numpy() != zs.argmax(1)).mean())
    hid = linear(atr.numpy(), ytr, ate.numpy()); r["probe_then_rule"] = report(task, zte, yte, ideal(task, zte, hid))           # the pipeline: read the property from a, apply the rule
    out_p = linear(ztr, ytr, zte); r["output_probe_then_rule"] = report(task, zte, yte, ideal(task, zte, out_p))                # the same pipeline for a consumer of the outputs
    r["rule_with_true_labels"] = report(task, zte, yte, ideal(task, zte, yte))
    for k, v in r.items(): log("write", name, k, {m: (round(x, 3) if isinstance(x, float) else x) for m, x in v.items()})
    res["write"][name] = r
json.dump(res, open(os.path.join(ROOT, "results", "tweets_read_write.json"), "w"), indent=1); log("done")

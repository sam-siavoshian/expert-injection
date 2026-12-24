"""Writes gated by a probe of the expert's own hidden state (graft.solve.solve_gated_write).

A fixed gain and offset at the last hidden layer is one linear re-reading of the activation, so it cannot implement a behaviour that
is conditional on a hidden property ("reverse the polarity if the tweet is ironic").  If the write is multiplied by the probability
of a probe that reads the property, a -> a + sum_j p_j(a) (gain_j * a + offset_j), the logits are still affine in the write's
parameters and the fit is still a convex problem.  This script fits such writes and compares them with the fixed write, with the
same write gated by a probe of the OUTPUTS (what a consumer of the outputs could do), and with the read-then-rule pipeline.

  tweets : moderate (gate: offensive), sarcasm (gate: irony).  Probe probabilities for the fitting tweets are out-of-fold.
  c4     : "even" on the solved game, gated by a probe of the game-theoretic value (win / draw / loss) of the position.
-> results/gated_writes.json"""
import sys, os, json, time, argparse, numpy as np, torch, torch.nn.functional as F, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from graft import solve
ap = argparse.ArgumentParser(); ap.add_argument("--parts", nargs="+", default=["tweets", "c4"]); ap.add_argument("--iters", type=int, default=600); args = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1"))); torch.manual_seed(0); t0 = time.time()
log = lambda *a: print(*a, f"{time.time() - t0:.0f}s", flush=True)
out_p = os.path.join(ROOT, "results", "gated_writes.json"); res = json.load(open(out_p)) if os.path.exists(out_p) else {}
def probe(Xtr, ytr, Xte, C=0.1):
    """Probabilities of a logistic-regression probe: out-of-fold for the fitting set, fitted on all of it for the test set."""
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))
    oof = cross_val_predict(m, Xtr, ytr, cv=5, method="predict_proba"); return torch.tensor(oof), torch.tensor(m.fit(Xtr, ytr).predict_proba(Xte))
ones = lambda n: torch.ones(n, 1, dtype=torch.double)

def fit_gated_rehead(Ztr, T, G, mask=None, l2=1e-4, iters=600):
    """Gated affine map of the logits, z -> z + sum_j G[:, j] (C_j z + c_j): in the range of the head, so it is a low-rank write at the
    last hidden layer, and convex in (C, c).  With a hard gate it contains 'read the property, then apply a rule' with the rule learned."""
    Zt = torch.as_tensor(Ztr).double(); m, k = G.shape[1], Zt.shape[1]; C = torch.zeros(m, k, k, dtype=torch.double, requires_grad=True); c = torch.zeros(m, k, dtype=torch.double, requires_grad=True)
    opt = torch.optim.LBFGS([C, c], max_iter=iters, history_size=30, tolerance_grad=1e-8, tolerance_change=1e-12, line_search_fn="strong_wolfe")
    def f(Z, Gm, C_, c_):
        z = Z + torch.einsum("nj,jkl,nl->nk", Gm, C_, Z) + Gm @ c_
        return z
    def closure():
        opt.zero_grad(); z = f(Zt, G, C, c); z = z if mask is None else z.masked_fill(~mask, -1e9)
        loss = solve._xent(T, z) + l2 * ((C ** 2).sum() + (c ** 2).sum()); loss.backward(); return loss
    opt.step(closure); gn = float(torch.cat([C.grad.flatten(), c.grad.flatten()]).norm()); C, c = C.detach(), c.detach()
    return (lambda Z, Gm: f(torch.as_tensor(Z).double(), Gm, C, c)), dict(n_params=int(C.numel() + c.numel()), grad_norm=gn, iterations=int(opt.state_dict()["state"][0]["n_iter"]))
hard = lambda P_: F.one_hot(P_.argmax(1), P_.shape[1]).double()

if "tweets" in args.parts:
    Z = np.load(os.path.join(ROOT, "data", "tweets.npz")); W, b = torch.tensor(Z["W"]).double(), torch.tensor(Z["b"]).double(); NEG, NEU, POS = 0, 1, 2; FLIP = np.array([POS, NEU, NEG])
    get = lambda task, split, k: Z[f"{task}_{split}_{k}"]; tv = lambda task, k: np.concatenate([get(task, "train", k), get(task, "validation", k)])
    def ideal(task, z, y):
        own = z.argmax(1); return np.where(y == 1, NEG, own) if task == "offensive" else np.where(y == 1, FLIP[own], own)
    def target(task, z, y):
        p = F.softmax(torch.tensor(z).double(), 1)
        return torch.where(torch.tensor(y == 1)[:, None], F.one_hot(torch.full((len(y),), NEG), 3).double(), p) if task == "offensive" else torch.where(torch.tensor(y == 1)[:, None], p[:, [POS, NEU, NEG]], p)
    def report(task, z, y, pred):
        own = z.argmax(1); want = ideal(task, z, y); ch = want != own
        return {"right": float((pred == want).mean()), "changed_where_asked": float((pred[ch] == want[ch]).mean()), "kept_where_not_asked": float((pred[~ch] == own[~ch]).mean()),
                "balanced": float(0.5 * ((pred[ch] == want[ch]).mean() + (pred[~ch] == own[~ch]).mean()))}
    zs, as_ = Z["sentiment_test_z"], torch.tensor(Z["sentiment_test_a"]).double()
    for name, task in (("moderate", "offensive"), ("sarcasm", "irony")):
        ztr, ytr, atr = tv(task, "z"), tv(task, "y"), torch.tensor(tv(task, "a")).double(); zte, yte, ate = get(task, "test", "z"), get(task, "test", "y"), torch.tensor(get(task, "test", "a")).double()
        T = target(task, ztr, ytr); r = {}; n = len(ytr); perm = np.random.RandomState(0).permutation(n); va, tr_ = perm[: n // 5], perm[n // 5:]
        for key, Ftr, Fte in (("gated_by_probe_of_a", atr.numpy(), ate.numpy()), ("gated_by_probe_of_outputs", ztr, zte)):
            ptr, pte = probe(Ftr, ytr, Fte); Gtr, Gte = torch.cat([ones(n), ptr[:, 1:]], 1), torch.cat([ones(len(yte)), pte[:, 1:]], 1); best = None
            for l2 in (1e-2, 1e-3, 1e-4):                                     # the penalty is chosen on a fifth of the fitting tweets
                g, d, _ = solve.solve_gated_write(atr[tr_], W, b, T[tr_], Gtr[tr_], l2=l2, iters=300)
                v = report(task, ztr[va], ytr[va], (solve.apply_gated_write(atr[va], g.double(), d.double(), Gtr[va]) @ W.T + b).argmax(1).numpy())["balanced"]
                if best is None or v > best[0]: best = (v, l2)
            g, d, info = solve.solve_gated_write(atr, W, b, T, Gtr, l2=best[1], iters=args.iters)
            r[key] = dict(report(task, zte, yte, (solve.apply_gated_write(ate, g.double(), d.double(), Gte) @ W.T + b).argmax(1).numpy()), l2=best[1], **info)
            # on ordinary sentiment tweets the gated write should mostly leave the classifier alone
            ps = torch.tensor(make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")).fit(Ftr, ytr).predict_proba(as_.numpy() if key.endswith("_a") else zs))
            r[key]["sentiment_labels_changed"] = float(((solve.apply_gated_write(as_, g.double(), d.double(), torch.cat([ones(len(zs)), ps[:, 1:]], 1)) @ W.T + b).argmax(1).numpy() != zs.argmax(1)).mean())
            log("tweets", name, key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r[key].items()})
            for gk, gt in (("soft", lambda P_: P_), ("hard", hard)):          # the same gate on a low-rank write: an affine map of the logits
                Gtr2, Gte2 = torch.cat([ones(n), gt(ptr)[:, 1:]], 1), torch.cat([ones(len(yte)), gt(pte)[:, 1:]], 1); fz, info2 = fit_gated_rehead(ztr, T, Gtr2)
                k2 = key.replace("gated_by", f"rehead_{gk}_gate_by"); r[k2] = dict(report(task, zte, yte, fz(zte, Gte2).argmax(1).numpy()), **info2)
                r[k2]["sentiment_labels_changed"] = float((fz(zs, torch.cat([ones(len(zs)), gt(ps)[:, 1:]], 1)).argmax(1).numpy() != zs.argmax(1)).mean())
                log("tweets", name, k2, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r[k2].items()})
        res.setdefault("tweets", {})[name] = r; json.dump(res, open(out_p, "w"), indent=1)

if "c4" in args.parts:
    from graft import control
    from graft.expert import C4Policy
    D = control.load_positions(ROOT); e = C4Policy(); e.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", "c4_expert.pt"))); e.eval(); feats = {}
    hk = e.fc1.register_forward_hook(lambda m, i, o: feats.__setitem__("a", o.detach())); A = []
    with torch.no_grad():
        for i in range(0, len(D["X"]), 8192): e(D["X"][i:i + 8192]); A.append(feats["a"])
    A = torch.cat(A).double(); hk.remove(); W, b = e.out.weight.detach().double(), e.out.bias.detach().double(); legal = D["legal"]
    tr = (D["split"] == 0).nonzero().squeeze(1); te = (D["split"] == 2).nonzero().squeeze(1); tr = tr[torch.randperm(len(tr), generator=torch.Generator().manual_seed(0))[:60000]]
    contested = (D["sets"]["win"] != D["sets"]["lose"]).any(1); te_c = te[contested[te]]
    value = torch.sign(D["best"]).long() + 1                                  # 0 loss, 1 draw, 2 win for the side to move, under perfect play
    Zall = A @ W.T + b; r = {}
    def acc(idx, z, mode): return float(D["sets"][mode][idx].gather(1, z.masked_fill(~legal[idx], -1e9).argmax(1)[:, None]).double().mean())
    for mode in ("even", "lose"):
        T = D["targets"][mode][tr].double(); r[mode] = {"unsteered": acc(te_c, Zall[te_c], mode)}
        g, d, info = solve.solve_write(A[tr], W, b, T, mask=legal[tr], gain=True, offset=True, max_gain=None, iters=args.iters)
        r[mode]["fixed_write"] = dict(acc=acc(te_c, (A[te_c] * (1 + g.double()) + d.double()) @ W.T + b, mode), **info); log("c4", mode, "fixed", r[mode]["fixed_write"])
        for key, F_ in (("gated_by_value_probe_of_a", A), ("gated_by_value_probe_of_outputs", torch.cat([Zall, legal.double()], 1))):
            ptr, pte = probe(F_[tr].numpy(), value[tr].numpy(), F_[te_c].numpy(), C=1.0); Gtr, Gte = torch.cat([ones(len(tr)), ptr[:, 1:]], 1), torch.cat([ones(len(te_c)), pte[:, 1:]], 1)
            g, d, info = solve.solve_gated_write(A[tr], W, b, T, Gtr, mask=legal[tr], iters=args.iters)
            r[mode][key] = dict(acc=acc(te_c, solve.apply_gated_write(A[te_c], g.double(), d.double(), Gte) @ W.T + b, mode), probe_accuracy=float((pte.argmax(1) == value[te_c]).double().mean()), **info); log("c4", mode, key, r[mode][key])
            for gk, gt in (("soft", lambda P_: P_), ("hard", hard)):
                fz, info2 = fit_gated_rehead(Zall[tr], T, torch.cat([ones(len(tr)), gt(ptr)[:, 1:]], 1), mask=legal[tr]); k2 = key.replace("gated_by", f"rehead_{gk}_gate_by")
                r[mode][k2] = dict(acc=acc(te_c, fz(Zall[te_c], torch.cat([ones(len(te_c)), gt(pte)[:, 1:]], 1)), mode), **info2); log("c4", mode, k2, r[mode][k2])
        # reference: the same gated write with the true value as gate (what a perfect probe would give)
        oh = lambda idx: F.one_hot(value[idx], 3).double(); Gtr, Gte = torch.cat([ones(len(tr)), oh(tr)[:, 1:]], 1), torch.cat([ones(len(te_c)), oh(te_c)[:, 1:]], 1)
        g, d, info = solve.solve_gated_write(A[tr], W, b, T, Gtr, mask=legal[tr], iters=args.iters)
        r[mode]["gated_by_true_value"] = dict(acc=acc(te_c, solve.apply_gated_write(A[te_c], g.double(), d.double(), Gte) @ W.T + b, mode), **info); log("c4", mode, "true value", r[mode]["gated_by_true_value"])
        res["c4"] = r; json.dump(res, open(out_p, "w"), indent=1)
log("done")

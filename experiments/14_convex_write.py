"""The write at the last hidden layer is a convex problem.

logits(x; gamma, delta) = W((1+gamma) * a(x) + delta) + b  is affine in (gamma, delta), so the
cross-entropy to any target policy is convex in the write, and the bounded write lives in a box.
We solve it to its global optimum for each behaviour, with no language model and no SGD, and
compare families:  bias only (5 effective numbers), gain only, gain+offset (the paper's write),
an unrestricted linear head on the frozen features, and the trained language-driven write.
Also: the straight line from the unmodified expert to a solved write, as a strength dial.
"""
import sys, os, json, time, torch, numpy as np, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import control
from graft.expert import C4Policy
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
torch.manual_seed(0)
log = lambda *a: print(*a, flush=True)

D = control.load_positions(ROOT)
e = C4Policy(); e.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", "c4_expert.pt"))); e.eval()
feats = {}
hk = e.fc1.register_forward_hook(lambda m, i, o: feats.__setitem__("a", o.detach()))
A = []
with torch.no_grad():
    for i in range(0, len(D["X"]), 8192):
        e(D["X"][i:i + 8192]); A.append(feats["a"])
A = torch.cat(A).double(); hk.remove()
W, b = e.out.weight.detach().double(), e.out.bias.detach().double()
legal = D["legal"]
tr = (D["split"] == 0).nonzero().squeeze(1); te = (D["split"] == 2).nonzero().squeeze(1)
tr = tr[torch.randperm(len(tr), generator=torch.Generator().manual_seed(0))[:int(os.environ.get("N_TRAIN", "60000"))]]
scale = float(A[tr][:20000].std())           # the bridge expresses offsets in units of the port's activation scale
GMAX, DMAX = 3.0, 3.0 * scale
contested = (D["sets"]["win"] != D["sets"]["lose"]).any(1)
te_c = te[contested[te]]
log(f"positions: train {len(tr)}, test {len(te)}, contested test {len(te_c)}; activation scale {scale:.3f}; rank(W) = {int(torch.linalg.matrix_rank(W))}")


def logits(idx, gamma=None, delta=None, head=None):
    a = A[idx]
    if head is not None:
        z = a @ head[0].T + head[1]
    else:
        if gamma is not None: a = a * (1 + gamma)
        if delta is not None: a = a + delta
        z = a @ W.T + b
    return z.masked_fill(~legal[idx], -1e9)


def acc(idx, mode, **kw):
    a = logits(idx, **kw).argmax(1)
    return float(D["sets"][mode][idx].gather(1, a[:, None]).double().mean())


def solve(target, family, box=True, iters=2000):
    """L-BFGS-B (a proper box-constrained quasi-Newton method) on a convex objective, full batch."""
    from scipy.optimize import minimize
    T = target[tr].double()
    n = {"bias": 256, "gain": 256, "film": 512, "head": W.numel() + b.numel()}[family]

    def unpack(v):
        v = torch.as_tensor(v, dtype=torch.double)
        if family == "bias": return dict(delta=v)
        if family == "gain": return dict(gamma=v)
        if family == "film": return dict(gamma=v[:256], delta=v[256:])
        return dict(head=(v[:W.numel()].view_as(W), v[W.numel():]))

    def fun(v):
        v = torch.tensor(v, dtype=torch.double, requires_grad=True)
        l = -(T * F.log_softmax(logits(tr, **unpack(v)), 1).clamp(min=-30)).sum(1).mean()
        l.backward()
        return float(l), v.grad.numpy()

    x0 = np.zeros(n) if family != "head" else torch.cat([W.flatten(), b]).numpy()
    bounds = None
    if box and family != "head":
        bounds = {"bias": [(-DMAX, DMAX)] * 256, "gain": [(-GMAX, GMAX)] * 256, "film": [(-GMAX, GMAX)] * 256 + [(-DMAX, DMAX)] * 256}[family]
    r = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=iters, maxfun=iters * 2, ftol=1e-12, gtol=1e-7, maxcor=30))
    sol = unpack(r.x)
    out = dict(gamma=sol.get("gamma"), delta=sol.get("delta"), head=sol.get("head"))
    return out, float(r.fun), dict(iters=int(r.nit), converged=bool(r.success), msg=str(r.message)[:40])


res = {"n_train": len(tr), "n_test_contested": len(te_c), "families": {}, "dial": {}, "restarts": {}}
base_loss = {m: float(-(D["targets"][m][tr].double() * F.log_softmax(logits(tr), 1).clamp(min=-30)).sum(1).mean()) for m in ("win", "lose", "even")}
res["unsteered"] = {m: acc(te_c, m) for m in ("win", "lose", "even")}; res["unsteered_loss"] = base_loss
log("unsteered", {m: round(v, 4) for m, v in res["unsteered"].items()})
SOL = {}
for family in ("bias", "gain", "film", "film_unbounded", "head"):
    res["families"][family] = {}
    for mode in ("win", "lose", "even"):
        t0 = time.time()
        fam = "film" if family == "film_unbounded" else family
        sol, l, info = solve(D["targets"][mode], fam, box=family != "film_unbounded")
        kw = {k: v for k, v in sol.items() if v is not None}
        r = dict(train_loss=l, test_acc=acc(te_c, mode, **kw), seconds=time.time() - t0, **info)
        if fam == "film":
            r["frac_gain_at_bound"] = float((sol["gamma"].abs() > GMAX - 1e-6).double().mean()); r["frac_offset_at_bound"] = float((sol["delta"].abs() > DMAX - 1e-6).double().mean())
        res["families"][family][mode] = r
        if family == "film": SOL[mode] = sol
        log(family, mode, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

# convexity check in practice: different starting points reach the same loss (bounded film, 'even')
from scipy.optimize import minimize
T = D["targets"]["even"][tr].double()
def fun_even(v):
    v = torch.tensor(v, dtype=torch.double, requires_grad=True)
    l = -(T * F.log_softmax(logits(tr, gamma=v[:256], delta=v[256:]), 1).clamp(min=-30)).sum(1).mean(); l.backward()
    return float(l), v.grad.numpy()
vals = []
rs = np.random.RandomState(0)
for s_ in range(4):
    x0 = np.concatenate([rs.uniform(-2, 2, 256), rs.uniform(-2, 2, 256) * scale])
    r = minimize(fun_even, x0, jac=True, method="L-BFGS-B", bounds=[(-GMAX, GMAX)] * 256 + [(-DMAX, DMAX)] * 256, options=dict(maxiter=2000, maxfun=4000, ftol=1e-12, gtol=1e-7, maxcor=30))
    vals.append(float(r.fun))
res["restarts"]["even_bounded_losses"] = vals
log("restarts (even, bounded film):", [round(v, 5) for v in vals])

# the line from the expert (0) to a solved write, as a dial
for mode in ("lose", "even"):
    rows = []
    for alpha in np.linspace(0, 1, 11):
        z = logits(te_c, gamma=alpha * SOL[mode]["gamma"], delta=alpha * SOL[mode]["delta"])
        a = z.argmax(1)
        rows.append(dict(alpha=float(alpha), best=float(D["sets"]["win"][te_c].gather(1, a[:, None]).double().mean()),
                         worst=float(D["sets"]["lose"][te_c].gather(1, a[:, None]).double().mean()),
                         even=float(D["sets"]["even"][te_c].gather(1, a[:, None]).double().mean())))
    res["dial"][mode] = rows
    log("dial", mode, [(round(r["alpha"], 1), round(r["best"], 3), round(r[mode if mode == "even" else "worst"], 3)) for r in rows])
torch.save({m: {k: (v.float() if v is not None and not isinstance(v, tuple) else None) for k, v in s.items()} for m, s in SOL.items()}, os.path.join(ROOT, "ckpt", "convex_writes.pt"))
json.dump(res, open(os.path.join(ROOT, "results", "convex_write.json"), "w"), indent=1)
log("done")

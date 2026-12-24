"""The decomposed baseline, and references that need no bridge and no language model.

  (a) linear probes on the frozen expert: from its logits, from its last hidden layer, and from that
      layer's projections onto the row space and onto the kernel of the output head;
  (b) simple rules and solved writes for each behaviour, and the 3x3 table
      "behaviour obtained when the write for instruction A is applied and B was meant";
  (c) exact ceilings for richer output interfaces, on exactly the evaluated positions;
  (d) everything again on test positions whose mirror image is not in the training split.
"""
import sys, os, json, numpy as np, torch, torch.nn.functional as F
from collections import defaultdict
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import control, fused
from graft.expert import C4Policy
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4"))); torch.manual_seed(0)
log = lambda *a: print(*a, flush=True)
D = fused.add_labels(control.load_positions(ROOT))
e = C4Policy(); e.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", "c4_expert.pt"))); e.eval()
feats = {}
e.fc1.register_forward_hook(lambda m, i, o: feats.__setitem__("a", o.detach()))
A, Z = [], []
with torch.no_grad():
    for i in range(0, len(D["X"]), 8192):
        Z.append(e(D["X"][i:i + 8192])); A.append(feats["a"])
A, Z = torch.cat(A).double(), torch.cat(Z).double()
W, b = e.out.weight.detach().double(), e.out.bias.detach().double()
legal = D["legal"]
tr = (D["split"] == 0).nonzero().squeeze(1); te = (D["split"] == 2).nonzero().squeeze(1)
tr = tr[torch.randperm(len(tr), generator=torch.Generator().manual_seed(0))[:60000]]
key = lambda x: x.numpy().astype(np.uint8).tobytes()
train_all = (D["split"] == 0).nonzero().squeeze(1)
train_keys = {key(D["X"][i]) for i in train_all.tolist()}
mirror_in_train = torch.tensor([key(D["X"][i].flip(-1)) in train_keys for i in te.tolist()])
self_mirror = torch.tensor([bool((D["X"][i].flip(-1) == D["X"][i]).all()) for i in te.tolist()])
novel = ~mirror_in_train
contested_all = (D["sets"]["win"] != D["sets"]["lose"]).any(1)
res = {"n_test": len(te), "frac_test_mirror_in_train": float(mirror_in_train.float().mean()), "frac_self_mirror": float(self_mirror.float().mean())}
log(f"test positions with a mirror twin in the training split: {res['frac_test_mirror_in_train']:.3f}")
Masked = Z.masked_fill(~legal, -1e9)
a_star = Masked.argmax(1); a_min = (-Z).masked_fill(~legal, -1e9).argmax(1)
SUB = {"all": torch.ones(len(te), dtype=torch.bool), "mirror_novel": novel}

# ---------------------------------------------------------------- (a) probes
Prow = torch.linalg.pinv(W) @ W; Pker = torch.eye(256, dtype=torch.double) - Prow
FEATS = {"logits": Z, "logits+legal": torch.cat([Z, legal.double()], 1), "fc1": A, "fc1_rowspace": A @ Prow.T, "fc1_kernel": A @ Pker.T,
         "fc1+legal": torch.cat([A, legal.double()], 1)}
TARGETS = {"value": F.one_hot(D["value"], 3).double(), "tactic": F.one_hot(D["tactic"], 2).double(),
           "worst": D["sets"]["lose"].double() / D["sets"]["lose"].sum(1, keepdim=True), "move": F.one_hot(a_star, 5).double()}
OK = {"value": F.one_hot(D["value"], 3), "tactic": F.one_hot(D["tactic"], 2), "worst": D["sets"]["lose"], "move": F.one_hot(a_star, 5)}
worst_nontrivial = (D["sets"]["lose"] != legal.float()).any(1)


def fit_softmax(X, T, l2=1e-4, iters=300):
    mu, sd = X.mean(0), X.std(0).clamp(min=1e-6)
    Xs = (X - mu) / sd
    Wp = torch.zeros(T.shape[1], X.shape[1], dtype=torch.double, requires_grad=True); bp = torch.zeros(T.shape[1], dtype=torch.double, requires_grad=True)
    opt = torch.optim.LBFGS([Wp, bp], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); l = -(T * F.log_softmax(Xs @ Wp.T + bp, 1)).sum(1).mean() + l2 * (Wp ** 2).sum(); l.backward(); return l
    opt.step(closure)
    return lambda Xn: ((Xn - mu) / sd) @ Wp.detach().T + bp.detach()


res["probes"] = {}; PRED = {}
for fname, Xf in FEATS.items():
    res["probes"][fname] = {}
    for q, T in TARGETS.items():
        f = fit_softmax(Xf[tr], T[tr]); pred = f(Xf[te]).argmax(1)
        if fname == "fc1": PRED[q] = pred
        hit = OK[q][te].gather(1, pred[:, None]).squeeze(1).bool()
        base = worst_nontrivial[te] if q == "worst" else torch.ones(len(te), dtype=torch.bool)
        res["probes"][fname][q] = {s: float(hit[base & m].float().mean()) for s, m in SUB.items()}
    log("probe", fname, {q: round(v["all"], 4) for q, v in res["probes"][fname].items()})

# ---------------------------------------------------------------- (b) behaviours without a bridge
cont = contested_all[te]
sets = {m: D["sets"][m][te] for m in ("win", "lose", "even")}
def beh(actions):
    return {m: {s: float(sets[m].gather(1, actions[:, None]).squeeze(1)[cont & msk].float().mean()) for s, msk in SUB.items()} for m in sets}
g = torch.Generator().manual_seed(0)
rnd_legal = torch.multinomial(legal[te].float(), 1, generator=g).squeeze(1)
nonbest = legal[te].clone(); nonbest[torch.arange(len(te)), a_star[te]] = False
has_nb = nonbest.any(1)
rnd_nonbest = torch.where(has_nb, torch.multinomial(torch.where(has_nb[:, None], nonbest, legal[te]).float(), 1, generator=g).squeeze(1), a_star[te])
won_true = D["value"][te] == 0; won_probe = PRED["value"] == 0
res["rules"] = {"argmax (unsteered)": beh(a_star[te]), "argmin of logits": beh(a_min[te]), "random legal move": beh(rnd_legal),
                "random legal move other than the expert's": beh(rnd_nonbest),
                "argmin if the position is won else argmax (true value)": beh(torch.where(won_true, a_min[te], a_star[te])),
                "argmin if the position is won else argmax (value from a linear probe)": beh(torch.where(won_probe, a_min[te], a_star[te]))}
for k, v in res["rules"].items():
    log("rule", k, {m: round(v[m]["all"], 4) for m in v})
sol = torch.load(os.path.join(ROOT, "ckpt", "convex_writes.pt"))
cross = {}
for applied in ("win", "lose", "even"):
    gam, dlt = sol[applied]["gamma"].double(), sol[applied]["delta"].double()
    act = ((A[te] * (1 + gam) + dlt) @ W.T + b).masked_fill(~legal[te], -1e9).argmax(1)
    cross[applied] = beh(act)
res["solved_write_cross"] = cross      # cross[applied][meant]
log("solved writes, applied -> meant:", {a: {m: round(cross[a][m]["all"], 3) for m in cross[a]} for a in cross})

# ---------------------------------------------------------------- (c) ceilings on exactly the evaluated positions
def ceiling(keys, ok, keep):
    table = defaultdict(lambda: np.zeros(ok.shape[1]))
    for k, row in zip([keys[i] for i in keep.nonzero().squeeze(1).tolist()], ok[keep].numpy()):
        table[k] += row
    return float(sum(v.max() for v in table.values()) / keep.sum().item())
order = Masked[te].argsort(1, descending=True)
nleg = legal[te].sum(1)
legal_code = (legal[te].long() * (2 ** torch.arange(5))).sum(1)
IF = {"argmax": [int(x) for x in a_star[te]],
      "argmax+legal": [(int(x), int(c)) for x, c in zip(a_star[te], legal_code)],
      "argmax+argmin": [(int(x), int(y)) for x, y in zip(a_star[te], a_min[te])],
      "ranking of legal moves": [tuple(o[:n].tolist()) for o, n in zip(order, nleg)],
      "board": [key(D["X"][i]) for i in te.tolist()]}
res["ceilings"] = {}
for n_eval in (2000, 4000, 5000, 20000):
    head = torch.zeros(len(te), dtype=torch.bool); head[:n_eval] = True
    for sname, msk in SUB.items():
        keep = head & msk; r = {}
        for iname, keys in IF.items():
            r[iname] = {"read/value": ceiling(keys, OK["value"][te].float(), keep), "read/tactic": ceiling(keys, OK["tactic"][te].float(), keep),
                        "read/worst": ceiling(keys, OK["worst"][te].float(), keep & worst_nontrivial[te]),
                        **{f"control/{m}": ceiling(keys, sets[m], keep & cont) for m in sets}}
        res["ceilings"][f"{n_eval}/{sname}"] = dict(n=int(keep.sum()), n_contested=int((keep & cont).sum()), **r)
    c = res["ceilings"][f"{n_eval}/all"]
    log(f"ceilings on the first {n_eval} test positions:", {i: {k: round(v, 4) for k, v in c[i].items()} for i in ("argmax", "argmax+argmin", "ranking of legal moves")})
json.dump(res, open(os.path.join(ROOT, "results", "pipeline.json"), "w"), indent=1)
log("done")

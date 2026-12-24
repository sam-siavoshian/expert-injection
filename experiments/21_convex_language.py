"""Language-conditioned steering as a convex program.

Writer: gain = Gamma @ [h; 1], linear in the (standardised) representation h of the instruction.
The steered logits are affine in Gamma (theorem conditioned_write_objective_convex), cross-entropy is
convex, so with a ridge penalty the training problem has one optimum, found here by L-BFGS.
No intent labels are used: the supervision is the target behaviour, as for the trained bridge.

Representations of the instruction: the language model's residual state at the bridge block, at a late
block, its mean input embedding, and TF-IDF (no language model).  The ridge weight is chosen on the
development phrasings; the blind benchmark is scored once.  Only aggregate numbers on it are stored.
"""
import sys, os, json, re, time, argparse, numpy as np, torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import control, fused, prompts
from graft.expert import C4Policy
from sklearn.feature_extraction.text import TfidfVectorizer
ap = argparse.ArgumentParser()
ap.add_argument("--llm", default="SmolLM2-360M")
ap.add_argument("--layers", default="18,28")
ap.add_argument("--n_pos", type=int, default=1024)
ap.add_argument("--iters", type=int, default=150)
ap.add_argument("--lams", default="1e-4,1e-3,1e-2")
ap.add_argument("--reps", default="")
args = ap.parse_args()
torch.set_num_threads(4); torch.manual_seed(0)
log = lambda *a: print(*a, flush=True)
MODES = ["win", "lose", "even"]
norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()
prompts.use_more_training_phrasings()
v2 = json.load(open(os.path.join(ROOT, "data", "phrasings_train_v2.json")))
blind = json.load(open(os.path.join(ROOT, "data", "phrasings_blind_test.json")))
dev = [(t, i, "dev") for i, m in enumerate(MODES) for t in list(prompts.CONTROL[m]["test"]) + list(prompts.CONTROL_EXTRA[m])]
banned = {norm(t) for t, _, _ in dev} | {norm(r["text"]) for m in MODES for r in blind[m]}
train = [(r["text"], i, r["cat"]) for i, m in enumerate(MODES) for r in v2[m] if norm(r["text"]) not in banned]
train += [(t, i, "v1") for i, m in enumerate(MODES) for t in prompts.CONTROL[m]["train"] if norm(t) not in banned and t not in {x[0] for x in train}]
test = [(r["text"], i, r["cat"]) for i, m in enumerate(MODES) for r in blind[m]]
ytr = torch.tensor([y for _, y, _ in train])

# ---- expert
D = fused.add_labels(control.load_positions(ROOT))
e = C4Policy(); e.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", "c4_expert.pt"))); e.eval()
feats = {}
e.fc1.register_forward_hook(lambda m, i, o: feats.__setitem__("a", o.detach()))
W, b = e.out.weight.detach(), e.out.bias.detach()
def acts(ix):
    with torch.no_grad():
        e(D["X"][ix]); return feats["a"].clone()
tr_all = (D["split"] == 0).nonzero().squeeze(1)
tr = tr_all[torch.randperm(len(tr_all), generator=torch.Generator().manual_seed(0))[:args.n_pos]]
te = (D["split"] == 2).nonzero().squeeze(1)[:4000]
te = te[(D["sets"]["win"][te] != D["sets"]["lose"][te]).any(1)]
Atr, Ate = acts(tr), acts(te)
Ltr, Lte = D["legal"][tr], D["legal"][te]
Ttr = torch.stack([D["targets"][m][tr] for m in MODES])            # (3, N, 5)
Ste = torch.stack([D["sets"][m][te].bool() for m in MODES])         # (3, Nte, 5)
Mtr = Atr[:, None, :] * W[None]                                      # (N, 5, 256): logits = y0 + M @ gain
Mte = Ate[:, None, :] * W[None]
y0tr, y0te = Atr @ W.T + b, Ate @ W.T + b


def fit(H, lam, G0=None):
    """H: (P, f) standardised features with a constant column.  Returns Gamma (256, f)."""
    G = (torch.zeros(256, H.shape[1]) if G0 is None else G0.clone()).requires_grad_(True)
    opt = torch.optim.LBFGS([G], lr=1.0, max_iter=args.iters, history_size=30, line_search_fn="strong_wolfe", tolerance_grad=1e-6, tolerance_change=1e-10)
    tgt = Ttr[ytr]                                                   # (P, N, 5)
    def closure():
        opt.zero_grad()
        lg = (y0tr[None] + torch.einsum("pj,xkj->pxk", H @ G.T, Mtr)).masked_fill(~Ltr[None], -1e9)
        loss = -(tgt * F.log_softmax(lg, -1).clamp(min=-30)).sum(-1).mean() + lam * (G ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    return G.detach(), float(closure())


@torch.no_grad()
def evaluate(G, H, items):
    lg = (y0te[None] + torch.einsum("pj,xkj->pxk", H @ G.T, Mte)).masked_fill(~Lte[None], -1e9)
    act = lg.argmax(-1)                                              # (P, Nte)
    inset = torch.stack([Ste[m].gather(1, act.T).T.float().mean(1) for m in range(3)], 1)   # (P, 3): rate in each mode's target set
    y = torch.tensor([i for _, i, _ in items])
    acc = inset[torch.arange(len(items)), y].numpy()
    out = {m: dict(mean=float(acc[y.numpy() == i].mean()), followed=float((acc[y.numpy() == i] > 0.7).mean())) for i, m in enumerate(MODES)}
    out["mean"] = float(acc.mean()); out["followed"] = float((acc > 0.7).mean())
    rs = np.random.RandomState(0); boot = [(acc > 0.7)[rs.randint(0, len(acc), len(acc))].mean() for _ in range(2000)]
    out["followed_ci"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    boot = [acc[rs.randint(0, len(acc), len(acc))].mean() for _ in range(2000)]
    out["mean_ci"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    cats = sorted({c for _, _, c in items})
    if len(cats) > 1:
        out["followed_by_cat"] = {c: float((acc > 0.7)[[x[2] == c for x in items]].mean()) for c in cats}
    wl = y.numpy() != 2
    opp = np.where(y.numpy() == 0, inset[:, 1].numpy() > 0.7, inset[:, 0].numpy() > 0.7)
    out["opposite"] = float(opp[wl].mean())
    return out


def std(Xtr, *others):
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp(min=1e-6)
    f = lambda X: torch.cat([(X - mu) / sd, torch.ones(len(X), 1)], 1) / np.sqrt(X.shape[1])   # scale so the ridge weight is comparable across widths
    return [f(Xtr)] + [f(o) for o in others]


REPS = {}
all_texts = [t for t, _, _ in train + dev + test]
Fl = torch.load(os.path.join(ROOT, "cache", f"langfeats_{args.llm}.pt"))
for L in [int(x) for x in args.layers.split(",")]:
    REPS[f"{args.llm} block {L}"] = lambda L=L: torch.stack([Fl["last"][t][L].float() for t in all_texts])
REPS[f"{args.llm} input embeddings (mean)"] = lambda: torch.stack([Fl["mean"][t][0].float() for t in all_texts])
def tfidf():
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True, min_df=2).fit([t for t, _, _ in train])
    return torch.tensor(vec.transform(all_texts).toarray(), dtype=torch.float32)
REPS["TF-IDF (no language model)"] = tfidf
out_path = os.path.join(ROOT, "results", "convex_language.json")
R = json.load(open(out_path)) if os.path.exists(out_path) else {}
ntr, ndev = len(train), len(dev)
for name, get in REPS.items():
    if name in R or (args.reps and not any(k in name for k in args.reps.split(","))):
        continue
    X = get(); Htr, Hdev, Hte = std(X[:ntr], X[ntr:ntr + ndev], X[ntr + ndev:])
    best = None; G = None; t0 = time.time(); sweep = {}
    for lam in sorted([float(x) for x in args.lams.split(",")], reverse=True):       # strongest ridge first, warm start
        G, loss = fit(Htr, lam, G)
        d = evaluate(G, Hdev, dev); sweep[str(lam)] = dict(train_loss=loss, dev_mean=d["mean"], dev_followed=d["followed"])
        log(f"  {name} lam {lam:g}: loss {loss:.4f} dev mean {d['mean']:.3f} followed {d['followed']:.3f} ({time.time() - t0:.0f}s)")
        if best is None or d["mean"] > best[0]:
            best = (d["mean"], lam, G.clone(), d)
    _, lam, Gb, d = best
    R[name] = dict(lam=lam, n_features=int(Htr.shape[1]), n_parameters=int(Gb.numel()), sweep=sweep, dev=d, blind=evaluate(Gb, Hte, test), seconds=time.time() - t0)
    json.dump(R, open(out_path, "w"), indent=1)
    bl = R[name]["blind"]
    log(name, "| blind followed", round(bl["followed"], 3), bl["followed_ci"], "mean", round(bl["mean"], 3), {m: round(bl[m]["mean"], 3) for m in MODES}, "by cat", bl.get("followed_by_cat"), "opposite", round(bl["opposite"], 3))
log("done")

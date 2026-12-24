"""Reading a public chess network, with the controls a sceptical reader asks for.

For five questions about a position we compare readers that are given
  move            the move Maia-1900 plays (a tool call that returns the move)
  outputs         ALL of the network's real outputs: its policy on the legal moves and its win/draw/loss head  (linear, and a small network)
  input           the position itself, with the same labels and no expert at all (a small network on the input planes)
  untrained       the activations of an untrained network of the same architecture (linear)
  hidden          the activations of Maia-1900: the vector a feeding the policy layer and three pooled blocks (linear, and a small network)
Questions:  value (who is better, Stockfish);  engine (is Maia's move the engine's best move?);  weaker (would Maia-1100 play the same move?);
            material and mate-in-one (both computable from the position by a rule, so a rule scores 100%).
Linear readers: multinomial logistic regression, class-balanced, penalty chosen on the validation split.  Networks: two hidden layers of 512,
class-balanced, epoch chosen on the validation split.  Scored by balanced accuracy on the test split.
-> results/chess_read_controls.json"""
import sys, os, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import chess
from graft import chess_public as cp
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2"))); torch.manual_seed(0); np.random.seed(0); t00 = time.time()
log = lambda *a: print(*a, f"{time.time() - t00:.0f}s", flush=True)
Z = np.load(os.path.join(ROOT, "data", "chess_public.npz"), allow_pickle=True); split = Z["split"]
tr, va, te = (torch.from_numpy(np.nonzero(split == s)[0]) for s in (0, 1, 2)); N = len(split)
legal = torch.from_numpy(np.unpackbits(Z["legal_packed"], axis=1)[:, :1858].astype(bool))
t19, t11 = torch.from_numpy(Z["top1_maia1900"].astype(np.int64)), torch.from_numpy(Z["top1_maia1100"].astype(np.int64))
LAB = {"value": torch.from_numpy(Z["sf_value_class"].astype(np.int64)), "engine": (t19 == torch.from_numpy(Z["sf_best"].astype(np.int64))).long(), "weaker": (t19 == t11).long(),
       "material": torch.from_numpy(Z["material_class"].astype(np.int64)), "mate1": torch.from_numpy(Z["mate_in_one"].astype(np.int64))}
LAB = {k: v - v.min() for k, v in LAB.items()}
bal = lambda p, y: float(np.mean([float((p[y == c] == c).float().mean()) for c in range(int(y.max()) + 1)]))

def linear(Xtr, Xva, Xte, q, l2s=(1e-4, 1e-2), iters=150):
    y = LAB[q]; k = int(y.max() + 1); mu, sd = Xtr.mean(0), Xtr.std(0).clamp(min=1e-6); Xs = (Xtr - mu) / sd; best = None
    Xva, Xte = (Xva - mu) / sd, (Xte - mu) / sd
    cw = len(tr) / (k * torch.bincount(y[tr], minlength=k).float().clamp(min=1))
    for l2 in l2s:
        Wp = torch.zeros(k, Xs.shape[1], requires_grad=True); bp = torch.zeros(k, requires_grad=True)
        opt = torch.optim.LBFGS([Wp, bp], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad(); l = F.cross_entropy(Xs @ Wp.T + bp, y[tr], weight=cw) + l2 * (Wp ** 2).sum(); l.backward(); return l
        opt.step(closure); f = lambda X: (X @ Wp.detach().T + bp.detach()).argmax(1); v = bal(f(Xva), y[va])
        if best is None or v > best[0]: best = (v, l2, bal(f(Xte), y[te]))
    return dict(balanced=best[2], l2=best[1], validation=best[0])

def network(Xtr, Xva, Xte, q, epochs=12, width=512):
    y = LAB[q]; k = int(y.max() + 1); mu, sd = Xtr.mean(0), Xtr.std(0).clamp(min=1e-6); n = lambda X: (X - mu) / sd; torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(Xtr.shape[1], width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, k)); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
    cw = len(tr) / (k * torch.bincount(y[tr], minlength=k).float().clamp(min=1)); best = None; steps = epochs * (len(tr) // 256); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for ep in range(epochs):
        perm = torch.randperm(len(tr)); m.train()
        for i in range(0, len(perm) - 255, 256):
            j = perm[i:i + 256]; loss = F.cross_entropy(m(n(Xtr[j])), y[tr][j], weight=cw); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        m.eval()
        with torch.no_grad(): v = bal(m(n(Xva)).argmax(1), y[va]); t = bal(m(n(Xte)).argmax(1), y[te])
        if best is None or v > best[0]: best = (v, ep + 1, t)
    return dict(balanced=best[2], epoch=best[1], validation=best[0])

# ---------------------------------------------------------------- features
pp = os.path.join(ROOT, "cache", "chess_public_planes.npy")
if not os.path.exists(pp):
    X = np.zeros((N, 112, 8, 8), np.float16)
    for i, f in enumerate(Z["fen"]): X[i] = cp.planes(chess.Board(str(f)))
    np.save(pp, X); log("planes built")
PL = np.load(pp, mmap_mode="r")
a16 = torch.from_numpy(Z["a_maia1900"]); W = torch.from_numpy(Z["W_maia1900"]); b = torch.from_numpy(Z["b_maia1900"]); taps = torch.from_numpy(Z["taps_maia1900"].astype(np.float32)).flatten(1)
wdl = torch.from_numpy(Z["wdl_maia1900"].astype(np.float32)); a = lambda i: a16[i].float()                       # activations stay in half precision until they are used
def outputs(i, rich=False):                                                                   # everything the network returns (rich: with derived quantities, for the small network)
    z = (a(i) @ W.T + b).masked_fill(~legal[i], -30.0)
    if not rich: return torch.cat([z, legal[i].float(), wdl[i]], 1)
    pr = F.softmax(z, 1); ent = -(pr * pr.clamp(min=1e-9).log()).sum(1, keepdim=True); wp = F.softmax(wdl[i], 1)
    return torch.cat([z, legal[i].float(), pr, pr.topk(5, 1).values, ent, wdl[i], wp, wp[:, :1] - wp[:, 2:]], 1)
rnd = cp.LinearHeadNet("maia-1900")
for m_ in rnd.modules():
    if hasattr(m_, "reset_parameters"): m_.reset_parameters()
rnd.eval(); grab = {}; hooks = [rnd.tower.blocks[i].register_forward_hook(lambda m, i_, o, k=k: grab.__setitem__(k, o.mean((2, 3)))) for k, i in enumerate((1, 3, 5))]
hooks.append(rnd.feat.register_forward_hook(lambda m, i_, o: grab.__setitem__("a", o)))
with torch.no_grad():
    R = []
    for i in range(0, N, 1024):
        rnd(torch.from_numpy(np.asarray(PL[i:i + 1024]).astype(np.float32))); R.append(torch.cat([grab["a"].flatten(1), grab[0], grab[1], grab[2]], 1))
    rand_feats = torch.cat(R).half()
log("untrained network features", tuple(rand_feats.shape))
inp = lambda idx: torch.from_numpy(np.asarray(PL[np.sort(idx.numpy())]).astype(np.float32)).flatten(1)
F_ = {"move": (lambda i: F.one_hot(t19[i], 1858).float(), "linear"), "outputs": (lambda i: outputs(i), "linear"), "outputs_network": (lambda i: outputs(i, True), "network"),
      "value_head": (lambda i: wdl[i], "linear"), "input_network": (inp, "network"), "untrained": (lambda i: rand_feats[i].float(), "linear"),
      "a": (a, "linear"), "taps": (lambda i: taps[i], "linear"), "hidden": (lambda i: torch.cat([a(i), taps[i]], 1), "linear"), "hidden_network": (lambda i: torch.cat([a(i), taps[i]], 1), "network")}
out_p = os.path.join(ROOT, "results", "chess_read_controls.json"); res = json.load(open(out_p)) if os.path.exists(out_p) else {}
res["n"] = dict(train=len(tr), validation=len(va), test=len(te)); res["majority"] = {q: float(torch.bincount(y[te]).max() / len(te)) for q, y in LAB.items()}; res["classes"] = {q: int(y.max() + 1) for q, y in LAB.items()}
res["rule_computable"] = ["material", "mate1"]
for name, (f, kind) in F_.items():
    res.setdefault(name, {})
    if all(q in res[name] for q in LAB): continue
    Xtr, Xva, Xte = f(tr), f(va), f(te)
    for q in LAB:
        if q in res[name]: continue
        res[name][q] = (linear(Xtr, Xva, Xte, q, l2s=(1e-4,) if name == "move" else (1e-4, 1e-2)) if kind == "linear" else network(Xtr, Xva, Xte, q)); res[name][q]["dims"] = int(Xtr.shape[1])
        log(name, q, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[name][q].items()}); json.dump(res, open(out_p, "w"), indent=1)
    del Xtr, Xva, Xte
log("done")

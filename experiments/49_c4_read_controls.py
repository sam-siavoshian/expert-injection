"""Controls for reading the Connect Four expert (Table 'convex graft'): what readers reach that have no access to the trained expert.
Same 30,000 labelled training positions and the same linear probe as experiments/28; test split; plain accuracy.
  board, linear     logistic regression on the raw board (and the legal-move mask)
  board, network    a two-layer network on the raw board with the same labels: a reader of the INPUT, no expert
  untrained         the linear probe on the activations of an untrained network of the expert's architecture (last hidden layer; all taps)
  trained           the linear probe on the trained expert (last hidden layer; all taps), as in the paper
-> results/c4_read_controls.json"""
import sys, os, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from graft import control, fused
from graft.bridge import ExpertSocket
from graft.expert import C4Policy
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1"))); torch.manual_seed(0); t00 = time.time()
D = fused.add_labels(control.load_positions(ROOT)); tr = (D["split"] == 0).nonzero().squeeze(1); va = (D["split"] == 1).nonzero().squeeze(1); te = (D["split"] == 2).nonzero().squeeze(1)
tr = tr[torch.randperm(len(tr), generator=torch.Generator().manual_seed(0))[:30000]]; TAPS = ["block1", "block2", "block3", "attn", "fc1"]
TARGET = {"value": F.one_hot(D["value"], 3).float(), "tactic": F.one_hot(D["tactic"], 2).float(), "worst": (D["sets"]["lose"] / D["sets"]["lose"].sum(1, keepdim=True)).float()}
OK = {"value": F.one_hot(D["value"], 3).bool(), "tactic": F.one_hot(D["tactic"], 2).bool(), "worst": D["sets"]["lose"].bool()}
acc = lambda q, pred, idx: float(OK[q][idx].gather(1, pred[:, None]).float().mean())
def fit_softmax(X, T, l2=1e-4, iters=200):
    mu, sdv = X.mean(0), X.std(0).clamp(min=1e-6); Xs = (X - mu) / sdv
    Wp = torch.zeros(T.shape[1], X.shape[1], requires_grad=True); bp = torch.zeros(T.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([Wp, bp], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); l = -(T * F.log_softmax(Xs @ Wp.T + bp, 1)).sum(1).mean() + l2 * (Wp ** 2).sum(); l.backward(); return l
    opt.step(closure); return lambda Xn: (((Xn - mu) / sdv) @ Wp.detach().T + bp.detach()).argmax(1)
def tapfeats(e, which):
    sock = ExpertSocket(e, D["X"][:512], write_ports=[], read_taps=TAPS)
    @torch.no_grad()
    def f(idx): return torch.cat([torch.cat([sock(D["X"][idx[i:i + 4096]])[1][k].flatten(1) for k in which] + [D["legal"][idx[i:i + 4096]].float()], 1) for i in range(0, len(idx), 4096)])
    return f
board = lambda idx: torch.cat([D["X"][idx].flatten(1).float(), D["legal"][idx].float()], 1)
def network(q, epochs=40):
    torch.manual_seed(0); X = board; k = TARGET[q].shape[1]; m = nn.Sequential(nn.Linear(X(tr[:1]).shape[1], 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, k)); opt = torch.optim.Adam(m.parameters(), 1e-3, weight_decay=1e-5)
    Xtr, Xva, Xte = X(tr), X(va), X(te); best = (-1, None)
    for ep in range(epochs):
        perm = torch.randperm(len(tr))
        for i in range(0, len(perm), 256):
            j = perm[i:i + 256]; loss = -(TARGET[q][tr][j] * F.log_softmax(m(Xtr[j]), 1)).sum(1).mean(); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            v = acc(q, m(Xva).argmax(1), va)
            if v > best[0]: best = (v, acc(q, m(Xte).argmax(1), te))
    return best[1]
e = C4Policy(); e.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", "c4_expert.pt"))); e.eval(); torch.manual_seed(123); u = C4Policy(); u.eval()
READERS = {"board_linear": board, "untrained_last_hidden": tapfeats(u, ["fc1"]), "untrained_all_taps": tapfeats(u, TAPS), "trained_last_hidden": tapfeats(e, ["fc1"]), "trained_all_taps": tapfeats(e, TAPS)}
res = {"n_train": len(tr), "n_test": len(te), "majority": {q: float(OK[q][te].float().mean(0).max()) for q in OK}}
for name, f in READERS.items():
    Xtr, Xte = f(tr), f(te); res[name] = {q: acc(q, fit_softmax(Xtr, TARGET[q][tr])(Xte), te) for q in TARGET}; res[name]["dims"] = int(Xtr.shape[1])
    print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in res[name].items()}, f"{time.time() - t00:.0f}s", flush=True)
res["board_network"] = {q: network(q) for q in TARGET}; print("board_network", res["board_network"], f"{time.time() - t00:.0f}s", flush=True)
json.dump(res, open(os.path.join(ROOT, "results", "c4_read_controls.json"), "w"), indent=1); print("done")

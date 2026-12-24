"""What a hidden layer of a public chess network gives a reader that its output does not.

Frozen Maia nets (public weights), 60,000 public positions with Stockfish and rule-derived labels
(experiments/30_build_chess_public.py).  One multinomial logistic regression per (interface, question), fitted
on the training split and scored on the test split.  Interfaces:
  move          the move the net plays (one-hot): what a tool call returns
  policy        the net's whole output: logits on legal moves, plus which moves are legal
  raw_logits    all 1858 logits before the legal-move mask (linearly equivalent to the row-space component of a)
  a             the vector that feeds the final linear policy layer (4096)
  a: row space  its component the output can see;   a: kernel   the component the output cannot see
  taps          three earlier blocks, averaged over the 64 squares (192)
  a + taps
-> results/chess_read.json"""
import sys, os, json, time, argparse, numpy as np, torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--nets", nargs="+", default=["maia1900", "maia1100"]); ap.add_argument("--iters", type=int, default=150)
args = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2"))); torch.manual_seed(0)
Z = np.load(os.path.join(ROOT, "data", "chess_public.npz"), allow_pickle=True)
split = Z["split"]; tr = torch.from_numpy(np.nonzero(split == 0)[0]); te = torch.from_numpy(np.nonzero(split == 2)[0])
legal = torch.from_numpy(np.unpackbits(Z["legal_packed"], axis=1)[:, :1858].astype(bool))
LAB = {"value": torch.from_numpy(Z["sf_value_class"].astype(np.int64)), "mate1": torch.from_numpy(Z["mate_in_one"].astype(np.int64)),
       "capture": torch.from_numpy(Z["capture_available"].astype(np.int64)), "check": torch.from_numpy(Z["in_check"].astype(np.int64)),
       "material": torch.from_numpy(Z["material_class"].astype(np.int64)), "phase": torch.from_numpy(Z["phase"].astype(np.int64)),
       "castle": torch.from_numpy(Z["can_castle"].astype(np.int64)), "check_available": torch.from_numpy(Z["check_available"].astype(np.int64))}
for k, v in LAB.items():
    LAB[k] = v - v.min()
log = lambda *a: print(*a, flush=True)


def probe(Xtr, ytr, Xte, k, l2=1e-4):
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp(min=1e-6); Xs = (Xtr - mu) / sd
    Wp = torch.zeros(k, Xs.shape[1], requires_grad=True); bp = torch.zeros(k, requires_grad=True)
    cw = (len(ytr) / (k * torch.bincount(ytr, minlength=k).float().clamp(min=1)))          # balanced classes
    opt = torch.optim.LBFGS([Wp, bp], lr=1.0, max_iter=args.iters, history_size=20, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); l = F.cross_entropy(Xs @ Wp.T + bp, ytr, weight=cw) + l2 * (Wp ** 2).sum(); l.backward(); return l
    opt.step(closure)
    return (((Xte - mu) / sd) @ Wp.detach().T + bp.detach()).argmax(1)


out_p = os.path.join(ROOT, "results", "chess_read.json")
res = json.load(open(out_p)) if os.path.exists(out_p) else {}
res["n_train"], res["n_test"] = int(len(tr)), int(len(te))
res["majority"] = {q: float(torch.bincount(y[te]).max() / len(te)) for q, y in LAB.items()}
res["n_classes"] = {q: int(y.max() + 1) for q, y in LAB.items()}
for net in args.nets:
    res.setdefault(net, {})
    a = torch.from_numpy(Z["a_" + net].astype(np.float32)); W = torch.from_numpy(Z["W_" + net]); b = torch.from_numpy(Z["b_" + net])
    taps = torch.from_numpy(Z["taps_" + net].astype(np.float32)).flatten(1)
    z = (a @ W.T + b).masked_fill(~legal, -30.0)
    top = z.argmax(1)
    U, S, Vh = torch.linalg.svd(W.double(), full_matrices=False); rank = int((S > S[0] * 1e-6).sum()); V = Vh[:rank].T.float()   # row-space basis (4096, rank)
    rowf = lambda i: (a[i] @ V) @ V.T
    res[net]["rank_W"] = rank; res[net]["kernel_dim"] = int(a.shape[1] - rank)
    res[net]["kernel_energy_share"] = float(((a[te] - rowf(te)) ** 2).sum() / (a[te] ** 2).sum())
    log(net, "rank of the final layer", rank, "kernel dimension", a.shape[1] - rank, "share of ||a||^2 in the kernel", round(res[net]["kernel_energy_share"], 3))
    IF = {"move": lambda i: F.one_hot(top[i], 1858).float(), "policy": lambda i: torch.cat([z[i], legal[i].float()], 1), "raw_logits": lambda i: a[i] @ W.T + b, "a": lambda i: a[i],
          "a_rowspace": rowf, "a_kernel": lambda i: a[i] - rowf(i), "taps": lambda i: taps[i], "a+taps": lambda i: torch.cat([a[i], taps[i]], 1)}
    for name, f in IF.items():
        res[net].setdefault(name, {})
        if all(q in res[net][name] for q in LAB): continue
        Xtr, Xte = f(tr), f(te)
        for q, y in LAB.items():
            if q in res[net][name]: continue
            t0 = time.time(); k = int(y.max() + 1); p = probe(Xtr, y[tr], Xte, k)
            acc = float((p == y[te]).float().mean()); bal = float(np.mean([float((p[y[te] == c] == c).float().mean()) for c in range(k)]))
            res[net][name][q] = dict(acc=acc, balanced=bal)
            log(net, name, q, round(acc, 4), "balanced", round(bal, 4), f"{time.time() - t0:.0f}s")
            json.dump(res, open(out_p, "w"), indent=1)
        del Xtr, Xte
log("done")

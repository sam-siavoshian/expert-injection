"""Styles on the public chess expert: the output side given the same chance as the hidden side.

Experiment 40 compares the hidden write (a gain and an offset per unit of the last hidden layer) with an offset on the
outputs, fitted with the penalty that was selected for the hidden write. A reviewer pointed out that this is unequal: the
strength experiment uses a scale and an offset on the outputs, and the penalty should be selected per family. Here both
output families are fitted with their own penalty, selected on held-out games of the fitting split by the loss, and
scored on the test games exactly as in experiment 40.

    python experiments/59_style_output_families.py     ->  results/chess_style_output_families.json
"""
import os, sys, json, time
import numpy as np, torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2))); torch.manual_seed(0)
Z = np.load(os.path.join(ROOT, "data", "chess_humans.npz"))
forcing = torch.from_numpy(np.unpackbits(np.load(os.path.join(ROOT, "data", "chess_humans_moves.npz"))["forcing_packed"], axis=1)[:, :1858].astype(bool))
legal = torch.from_numpy(np.unpackbits(Z["legal_packed"], axis=1)[:, :1858].astype(bool))
A16 = Z["a_maia-1900"]; W = torch.from_numpy(Z["W_maia-1900"]); bias = torch.from_numpy(Z["b_maia-1900"]); split, game = Z["split"], Z["game"]
ug = np.unique(game[split == 0]); val_games = set(ug[np.random.RandomState(2).rand(len(ug)) < 0.15].tolist()); is_val = np.array([g in val_games for g in game.tolist()])
tr = torch.from_numpy(np.nonzero((split == 0) & ~is_val)[0]); va = torch.from_numpy(np.nonzero((split == 0) & is_val)[0]); te = torch.from_numpy(np.nonzero(split == 2)[0])
tr = tr[torch.randperm(len(tr), generator=torch.Generator().manual_seed(0))[:16000]]; va = va[:6000]      # the fitting sample of experiment 40
SETS = {"aggressive": forcing & legal, "quiet": ~forcing & legal}; choice = {k: (s.any(1) & (s != legal).any(1)) for k, s in SETS.items()}; NEG = -1e9
def raw(idx): return torch.cat([torch.from_numpy(A16[idx[i:i + 4096].numpy()].astype(np.float32)) @ W.T + bias for i in range(0, len(idx), 4096)])
t0 = time.time(); z_tr, z_va, z_te = raw(tr), raw(va), raw(te); res = {"n_fit": len(tr), "n_val": len(va), "n_test": len(te), "penalties": [0.0, 1e-4, 1e-2]}
def target(z, idx, k):
    zm = z.masked_fill(~legal[idx], NEG); s = SETS[k][idx]; ok = choice[k][idx]
    return torch.where(ok[:, None], F.softmax(zm.masked_fill(~s, NEG), 1), F.softmax(zm, 1))
for k in SETS:
    T, Tv = target(z_tr, tr, k), target(z_va, va, k); okt, st = choice[k][te], SETS[k][te]; base = z_te.masked_fill(~legal[te], NEG)
    def ev(sc, of):
        pick = (z_te * (1 + sc) + of).masked_fill(~legal[te], NEG).argmax(1)
        return dict(obtained=float(st.gather(1, pick[:, None]).squeeze(1)[okt].float().mean()), kept=float((pick == base.argmax(1))[~okt].float().mean()), n_choice=int(okt.sum()))
    res[k] = {}
    for fam in ("offset", "scale_offset"):
        fits = {}
        for l2 in res["penalties"]:
            sc = torch.zeros(1858, requires_grad=(fam == "scale_offset")); of = torch.zeros(1858, requires_grad=True); ps = [of] + ([sc] if fam == "scale_offset" else [])
            opt = torch.optim.LBFGS(ps, lr=1.0, max_iter=300, history_size=20, tolerance_grad=1e-6, tolerance_change=1e-10, line_search_fn="strong_wolfe")
            def closure():
                opt.zero_grad(); l = -(T * F.log_softmax((z_tr * (1 + sc) + of).masked_fill(~legal[tr], NEG), 1).clamp(min=-30)).sum(1).mean() + l2 * sum((p ** 2).sum() for p in ps); l.backward(); return l
            opt.step(closure); scd, ofd = sc.detach(), of.detach()
            val = float(-(Tv * F.log_softmax((z_va * (1 + scd) + ofd).masked_fill(~legal[va], NEG), 1).clamp(min=-30)).sum(1).mean())
            fits[str(l2)] = dict(ev(scd, ofd), val_loss=val, iters=int(opt.state_dict()["state"][0]["n_iter"]))
            print(k, fam, l2, {a: round(b, 4) for a, b in fits[str(l2)].items()}, f"{time.time() - t0:.0f}s", flush=True)
        best = min(fits, key=lambda q: fits[q]["val_loss"]); res[k][fam] = dict(fits[best], l2=float(best), by_penalty=fits)
        json.dump(res, open(os.path.join(ROOT, "results", "chess_style_output_families.json"), "w"), indent=1)
print("done", f"{time.time() - t0:.0f}s")

# The hidden write under the same selection: experiment 40 chose its penalty with a short fit on a subsample; here each
# penalty is solved to convergence on the 16,000 fitting positions and chosen by the loss on the held-out games.
sys.path.insert(0, ROOT)
from graft import solve
def acts(idx): return torch.cat([torch.from_numpy(A16[idx[i:i + 4096].numpy()].astype(np.float32)) for i in range(0, len(idx), 4096)])
a_tr, a_va, a_te = acts(tr), acts(va), acts(te)
for k in SETS:
    T, Tv = target(z_tr, tr, k), target(z_va, va, k); okt, st = choice[k][te], SETS[k][te]; base = z_te.masked_fill(~legal[te], NEG); fits = {}
    for l2 in (0.0, 1e-4):
        g, d, info = solve.solve_write(a_tr, W, bias, T, mask=legal[tr], gain=True, offset=True, max_gain=None, iters=500, l2=l2, dtype=torch.float32)
        Zh = lambda a: (a * (1 + g) + d) @ W.T + bias
        val = float(-(Tv * F.log_softmax(Zh(a_va).masked_fill(~legal[va], NEG), 1).clamp(min=-30)).sum(1).mean()); pick = Zh(a_te).masked_fill(~legal[te], NEG).argmax(1)
        fits[str(l2)] = dict(obtained=float(st.gather(1, pick[:, None]).squeeze(1)[okt].float().mean()), kept=float((pick == base.argmax(1))[~okt].float().mean()), val_loss=val,
                             iterations=int(info.get("iterations", -1)), converged=bool(info.get("converged", False)))
        print(k, "hidden gain and offset", l2, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in fits[str(l2)].items()}, f"{time.time() - t0:.0f}s", flush=True)
    best = min(fits, key=lambda q: fits[q]["val_loss"]); res[k]["hidden_gain_offset"] = dict(fits[best], l2=float(best), by_penalty=fits)
    json.dump(res, open(os.path.join(ROOT, "results", "chess_style_output_families.json"), "w"), indent=1)
print("done hidden", f"{time.time() - t0:.0f}s")

"""Playing styles on a frozen public chess network through convex last-layer writes.

Base: Maia-1900.  Behaviours with a rule-defined target (so success can be scored exactly):
  aggressive : play a capture or a check when one is available   (target: the net's own policy on those moves)
  quiet      : avoid captures and checks when another move exists (target: the net's own policy on the others)
For each, the best gain-and-offset write at the last hidden layer is one convex problem (graft.solve.solve_write).
References: the unsteered net; the rule itself (the net's best move inside the set: 100% by construction);
an output-side offset per move (what a caller who sees only the outputs can add).
Scored on held-out human game positions: how often the behaviour is obtained where there is a choice, how often
the move is the rule's move, and the cost in strength (Stockfish, depth 10) on the 3,000 evaluated positions.
-> results/chess_styles.json, ckpt/chess_style_writes.pt"""
import sys, os, json, time, numpy as np, torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import chess
from graft import chess_public as cp, solve
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "3"))); torch.manual_seed(0)
log = lambda *a: print(*a, flush=True)
Z = np.load(os.path.join(ROOT, "data", "chess_humans.npz")); N = len(Z["band"])
mp = os.path.join(ROOT, "data", "chess_humans_moves.npz")
if not os.path.exists(mp):
    t0 = time.time(); forcing = np.zeros((N, 1858), dtype=bool)
    for i, fen in enumerate(Z["fen"]):
        b = chess.Board(str(fen))
        for m in b.legal_moves:
            if b.is_capture(m) or b.gives_check(m): forcing[i, cp.move_to_index(b, m)] = True
    np.savez(mp, forcing_packed=np.packbits(forcing, axis=1)); log(f"move flags computed in {time.time() - t0:.0f}s")
forcing = torch.from_numpy(np.unpackbits(np.load(mp)["forcing_packed"], axis=1)[:, :1858].astype(bool))
legal = torch.from_numpy(np.unpackbits(Z["legal_packed"], axis=1)[:, :1858].astype(bool))
A = torch.from_numpy(Z["a_maia-1900"].astype(np.float32)); W = torch.from_numpy(Z["W_maia-1900"]); bias = torch.from_numpy(Z["b_maia-1900"])
split, game = Z["split"], Z["game"]
ug = np.unique(game[split == 0]); val_games = set(ug[np.random.RandomState(2).rand(len(ug)) < 0.15].tolist()); is_val = np.array([g in val_games for g in game.tolist()])
tr = torch.from_numpy(np.nonzero((split == 0) & ~is_val)[0]); va = torch.from_numpy(np.nonzero((split == 0) & is_val)[0]); te = torch.from_numpy(np.nonzero(split == 2)[0])
tr = tr[torch.randperm(len(tr), generator=torch.Generator().manual_seed(0))[:16000]]
SF = np.load(os.path.join(ROOT, "data", "chess_humans_sf.npz")); sf_idx = torch.from_numpy(SF["idx"]); sf_cp = torch.from_numpy(np.clip(SF["cp"], -1000, 1000)); sf_best = torch.from_numpy(np.nanmax(np.clip(SF["cp"], -1000, 1000), 1))
SETS = {"aggressive": forcing & legal, "quiet": ~forcing & legal}
choice = {k: (s.any(1) & (s != legal).any(1)) for k, s in SETS.items()}          # positions where the behaviour is a real choice
NEG = -1e9


def Zl(idx, g=None, d=None, of=None):
    a = A[idx]
    if g is not None: a = a * (1 + g) + d
    z = a @ W.T + bias
    if of is not None: z = z + of
    return z.masked_fill(~legal[idx], NEG)


def target(k, idx):
    z = Zl(idx); s = SETS[k][idx]; ok = choice[k][idx]
    return torch.where(ok[:, None], F.softmax(z.masked_fill(~s, NEG), 1), F.softmax(z, 1))


def evaluate(k, zfun):
    z = zfun(te); pick = z.argmax(1); ok = choice[k][te]; s = SETS[k][te]
    rule = Zl(te).masked_fill(~s, NEG).argmax(1); rule = torch.where(ok, rule, Zl(te).argmax(1))
    r = dict(n_choice=int(ok.sum()), share_choice=float(ok.float().mean()), obtained=float(s.gather(1, pick[:, None]).squeeze(1)[ok].float().mean()),
             same_as_rule=float((pick == rule)[ok].float().mean()), unchanged_where_no_choice=float((pick == Zl(te).argmax(1))[~ok].float().mean()))
    zs = zfun(sf_idx); pk = zs.argmax(1); loss = sf_best - sf_cp.gather(1, pk[:, None]).squeeze(1)
    r["cp_loss"] = float(loss.mean()); r["cp_loss_where_choice"] = float(loss[choice[k][sf_idx]].mean())
    return r


ITERS = int(os.environ.get("STYLE_ITERS", "500"))
res = {"n_fit": int(len(tr)), "n_test": int(len(te)), "n_stockfish": int(len(sf_idx))}; WR = {}
for k in SETS:
    t0 = time.time(); R = {}
    R["unsteered"] = evaluate(k, lambda i: Zl(i))
    R["rule"] = evaluate(k, lambda i: torch.where(choice[k][i][:, None], Zl(i).masked_fill(~SETS[k][i], NEG), Zl(i)))
    T = target(k, tr); Tv = target(k, va)
    sel = {}
    for l2 in (0.0, 1e-4, 1e-2):
        g, d, info = solve.solve_write(A[tr[:6000]], W, bias, T[:6000], mask=legal[tr[:6000]], gain=True, offset=True, max_gain=None, iters=40, l2=l2, dtype=torch.float32)
        sel[str(l2)] = float(-(Tv * F.log_softmax(Zl(va, g, d), 1).clamp(min=-30)).sum(1).mean())
    l2 = float(min(sel, key=sel.get))
    g, d, info = solve.solve_write(A[tr], W, bias, T, mask=legal[tr], gain=True, offset=True, max_gain=None, iters=ITERS, l2=l2, dtype=torch.float32)
    R["write"] = dict(evaluate(k, lambda i: Zl(i, g, d)), l2=l2, l2_selection=sel, **info); WR[k] = dict(gain=g, offset=d)
    g2, _, info2 = solve.solve_write(A[tr], W, bias, T, mask=legal[tr], gain=True, offset=False, max_gain=None, iters=ITERS, l2=l2, dtype=torch.float32)
    R["write_gain_only"] = dict(evaluate(k, lambda i: Zl(i, g2, torch.zeros(4096))), **info2)
    # output-side offset per move: one convex problem as well
    of = torch.zeros(1858, requires_grad=True); z0 = A[tr] @ W.T + bias
    opt = torch.optim.LBFGS([of], lr=1.0, max_iter=ITERS, history_size=20, tolerance_grad=1e-6, tolerance_change=1e-10, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); l = -(T * F.log_softmax((z0 + of).masked_fill(~legal[tr], NEG), 1).clamp(min=-30)).sum(1).mean() + l2 * (of ** 2).sum(); l.backward(); return l
    opt.step(closure); gn = float(of.grad.abs().max()); it = int(opt.state_dict()["state"][0]["n_iter"]); of = of.detach()
    R["output_offset"] = dict(evaluate(k, lambda i: Zl(i, of=of)), grad_norm=gn, iterations=it, converged=bool(it < ITERS))
    R["seconds"] = time.time() - t0; res[k] = R
    log(k, {n: {a: round(v, 3) for a, v in r.items() if a in ("obtained", "same_as_rule", "cp_loss", "unchanged_where_no_choice")} for n, r in R.items() if isinstance(r, dict)}, f"{R['seconds']:.0f}s")
    json.dump(res, open(os.path.join(ROOT, "results", "chess_styles.json"), "w"), indent=1); torch.save(WR, os.path.join(ROOT, "ckpt", "chess_style_writes.pt"))
log("done")

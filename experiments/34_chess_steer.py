"""Turning one frozen public chess network into another rating band's player with a convex last-layer write.

Base net B (say Maia-1900), target band R (say players rated 1100-1199, or the public net trained on them).
Every write below enters the logits affinely, so its cross-entropy is convex and L-BFGS finds the optimum:
  gain_offset : a -> a*(1+g) + d                               (2 x 4096 numbers)
  channel_mix : the same plus a 64x64 mixing of the channels, shared by all squares
  last_layer  : an additive change of the whole final convolution (the largest convex family at this layer)
  output      : scale and offset per move logit (what a caller who sees only the outputs could fit)
Targets: `distil` = the policy of the public net for band R on positions from training games (no human labels),
         `human`  = the moves humans of band R played in training games.
Scored on held-out games.   -> results/chess_steer.json, ckpt/chess_steer_writes.pt"""
import sys, os, json, time, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import chess_public as cp
ap = argparse.ArgumentParser(); ap.add_argument("--iters", type=int, default=60); ap.add_argument("--sel_iters", type=int, default=25)
ap.add_argument("--n_fit", type=int, default=20000); ap.add_argument("--n_sel", type=int, default=8000)
ap.add_argument("--pairs", nargs="*", default=["1900>1100"]); ap.add_argument("--families", nargs="*", default=["last_layer", "gain_offset", "output"])
ap.add_argument("--targets", nargs="*", default=["distil", "human"]); ap.add_argument("--l2s", type=float, nargs="*", default=[1e-4, 1e-3, 1e-2])
args = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "3"))); torch.manual_seed(0)
Z = np.load(os.path.join(ROOT, "data", "chess_humans.npz"))
band, split, game = Z["band"], Z["split"], Z["game"]
move = torch.from_numpy(Z["move"]).long(); legal = torch.from_numpy(np.unpackbits(Z["legal_packed"], axis=1)[:, :1858].astype(bool))
BANDS = (1100, 1500, 1900); NEG = -1e9
A = {r: torch.from_numpy(Z[f"a_maia-{r}"].astype(np.float32)) for r in BANDS}
HEAD = {r: cp.load_net(f"maia-{r}").policy_out for r in BANDS}
log = lambda *a: print(*a, flush=True)
ug = np.unique(game[split == 0]); val_games = set(ug[np.random.RandomState(2).rand(len(ug)) < 0.15].tolist())
is_val = np.array([g in val_games for g in game.tolist()])
IDX = lambda cond: torch.from_numpy(np.nonzero(cond)[0])
TR = {r: IDX((band == r) & (split == 0) & ~is_val) for r in BANDS}; VA = {r: IDX((band == r) & (split == 0) & is_val) for r in BANDS}; TE = {r: IDX((band == r) & (split == 2)) for r in BANDS}
TR_ALL = IDX((split == 0) & ~is_val); VA_ALL = IDX((split == 0) & is_val)


@torch.no_grad()
def base_logits(r, idx):
    return torch.cat([HEAD[r](A[r][idx[i:i + 4096]]) for i in range(0, len(idx), 4096)]).masked_fill(~legal[idx], NEG)


class Write(nn.Module):
    def __init__(self, b, family, scale):
        super().__init__()
        self.b, self.family = b, family; self.register_buffer("s", scale)
        if family in ("gain_offset", "channel_mix"):
            self.g = nn.Parameter(torch.zeros(4096)); self.d = nn.Parameter(torch.zeros(4096))
        if family == "channel_mix":
            self.M = nn.Parameter(torch.zeros(64, 64))
        if family == "last_layer":
            self.dconv = nn.Conv2d(64, 80, 3, padding=1); nn.init.zeros_(self.dconv.weight); nn.init.zeros_(self.dconv.bias)
        if family == "output":
            self.sc = nn.Parameter(torch.zeros(1858)); self.of = nn.Parameter(torch.zeros(1858))

    def forward(self, a, lm):
        head = HEAD[self.b]
        if self.family == "output":
            z = head(a) * (1 + self.sc) + self.of
        elif self.family == "last_layer":
            z = head(a) + self.dconv(a.view(-1, 64, 8, 8)).flatten(1)[:, head.table]
        else:
            a2 = a * (1 + self.g) + self.d * self.s
            if self.family == "channel_mix":
                a2 = a2 + torch.einsum("oc,ncs->nos", self.M, a.view(-1, 64, 64)).flatten(1)
            z = head(a2)
        return z.masked_fill(~lm, NEG)

    def penalty(self):
        return sum((p ** 2).sum() for p in self.parameters())

    @torch.no_grad()
    def logits(self, idx):
        return torch.cat([self(A[self.b][idx[i:i + 4096]], legal[idx[i:i + 4096]]) for i in range(0, len(idx), 4096)])


def fit(b, family, idx, target, l2, iters):
    w = Write(b, family, A[b][idx].std(0).clamp(min=1e-3)); a, lm = A[b][idx], legal[idx]
    opt = torch.optim.LBFGS(w.parameters(), lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-7, tolerance_change=1e-10)
    def closure():
        opt.zero_grad(); lp = F.log_softmax(w(a, lm), 1)
        ce = -lp.gather(1, target[:, None]).mean() if target.dim() == 1 else -torch.where(target > 0, target * lp, torch.zeros_like(lp)).sum(1).mean()
        loss = ce + l2 * w.penalty(); loss.backward(); return loss
    opt.step(closure)
    loss = closure(); w.fit_info = dict(objective=float(loss), grad_norm=float(torch.cat([p.grad.flatten() for p in w.parameters()]).norm()), iterations=int(opt.state_dict()["state"][0]["n_iter"]))
    opt.zero_grad(); return w


def human_metrics(z, idx):
    lp = F.log_softmax(z, 1).gather(1, move[idx][:, None]).squeeze(1)
    return dict(match=float((z.argmax(1) == move[idx]).float().mean()), loglik=float(lp.mean()), n=int(len(idx)))


def full_eval(zfun, b, r):
    """zfun(idx) -> logits of the steered net.  Human move matching on every band; agreement with each public net."""
    out = {"human": {str(x): human_metrics(zfun(TE[x]), TE[x]) for x in BANDS}}
    allte = torch.cat([TE[x] for x in BANDS]); zs = zfun(allte)
    out["agree_with_net"] = {str(x): float((zs.argmax(1) == base_logits(x, allte).argmax(1)).float().mean()) for x in BANDS}
    out["kl_to_target_net"] = float(F.kl_div(F.log_softmax(zs, 1).clamp(min=-50), F.softmax(base_logits(r, allte), 1), reduction="batchmean"))
    return out


out_p = os.path.join(ROOT, "results", "chess_steer.json"); wp = os.path.join(ROOT, "ckpt", "chess_steer_writes.pt")
res = json.load(open(out_p)) if os.path.exists(out_p) else {}
WR = torch.load(wp) if os.path.exists(wp) else {}
res["n"] = dict(train={str(r): int(len(TR[r])) for r in BANDS}, val={str(r): int(len(VA[r])) for r in BANDS}, test={str(r): int(len(TE[r])) for r in BANDS}, train_all=int(len(TR_ALL)))
res.setdefault("pairs", {})
for pair in args.pairs:
    b, r = (int(x) for x in pair.split(">")); P = res["pairs"].setdefault(pair, {})
    if "unsteered" not in P:
        P["unsteered"] = full_eval(lambda i: base_logits(b, i), b, r); P["native_target_net"] = full_eval(lambda i: base_logits(r, i), b, r)
        log(pair, "unsteered", P["unsteered"]["human"][str(r)], P["unsteered"]["agree_with_net"], "| native", P["native_target_net"]["human"][str(r)])
    for tname in args.targets:
        tr_idx = (TR_ALL[torch.randperm(len(TR_ALL), generator=torch.Generator().manual_seed(0))[:args.n_fit]] if tname == "distil" else TR[r]); va_idx = VA_ALL if tname == "distil" else VA[r]
        tgt = F.softmax(base_logits(r, tr_idx), 1) if tname == "distil" else move[tr_idx]
        for fam in args.families:
            key = f"{tname}/{fam}"
            if key in P: continue
            t0 = time.time(); sel = {}
            for l2 in args.l2s:                         # regularisation chosen on held-out training games
                w = fit(b, fam, tr_idx[:args.n_sel], tgt[:args.n_sel], l2, args.sel_iters); zv = w.logits(va_idx)
                sel[str(l2)] = float(F.kl_div(F.log_softmax(zv, 1).clamp(min=-50), F.softmax(base_logits(r, va_idx), 1), reduction="batchmean")) if tname == "distil" else -human_metrics(zv, va_idx)["loglik"]
            l2 = float(min(sel, key=sel.get)); w = fit(b, fam, tr_idx, tgt, l2, args.iters)
            R = full_eval(w.logits, b, r); R["l2"] = l2; R["l2_selection"] = sel; R["n_params"] = sum(p.numel() for p in w.parameters()); R["n_fit"] = int(len(tr_idx)); R["seconds"] = time.time() - t0; R["fit"] = w.fit_info
            u, n = P["unsteered"]["human"][str(r)], P["native_target_net"]["human"][str(r)]
            R["gap_closed_match"] = (R["human"][str(r)]["match"] - u["match"]) / (n["match"] - u["match"]); R["gap_closed_loglik"] = (R["human"][str(r)]["loglik"] - u["loglik"]) / (n["loglik"] - u["loglik"])
            P[key] = R; WR[f"{pair}/{key}"] = {k: v.detach().clone() for k, v in w.state_dict().items()}
            log(pair, key, "params", R["n_params"], "l2", l2, "| human match by band", {x: round(v["match"], 4) for x, v in R["human"].items()}, "loglik on target band", round(R["human"][str(r)]["loglik"], 3),
                "| agree", {x: round(v, 3) for x, v in R["agree_with_net"].items()}, "| gap closed", round(R["gap_closed_match"], 3), round(R["gap_closed_loglik"], 3), R["fit"], f"{R['seconds']:.0f}s")
            json.dump(res, open(out_p, "w"), indent=1); torch.save(WR, wp)
log("done")

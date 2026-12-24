"""Writes below the last layer of a frozen public chess network (not convex; trained by gradient descent).

The convex last-layer writes of experiments/34 change how confident Maia-1900 is but hardly which move it plays.
Here the write is placed inside the tower: after each of the six residual blocks,
  film    : h -> h*(1+g) + d,  one gain and one offset per channel (shared by the 64 squares): 6 x 128 numbers
  lowrank : h -> h + U V h,    a rank-r mixing of the channels per block:                      6 x 2 x 64 x r numbers
and at the policy features (film only: per-channel gain and offset, 128 numbers).  The network's own weights are
never changed.  Targets as in experiments/34 (distil: the public net of the target band; human: human moves).
-> results/chess_steer_deep.json, ckpt/chess_deep_writes.pt"""
import sys, os, json, time, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import chess_public as cp
ap = argparse.ArgumentParser(); ap.add_argument("--pairs", nargs="*", default=["1900>1100"]); ap.add_argument("--families", nargs="*", default=["film", "lowrank8"])
ap.add_argument("--targets", nargs="*", default=["distil"]); ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--batch", type=int, default=256); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tag", default="")
args = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "3")))
Z = np.load(os.path.join(ROOT, "data", "chess_humans.npz")); X = np.load(os.path.join(ROOT, "data", "chess_humans_planes.npy"), mmap_mode="r")
band, split, game = Z["band"], Z["split"], Z["game"]
move = torch.from_numpy(Z["move"]).long(); legal = torch.from_numpy(np.unpackbits(Z["legal_packed"], axis=1)[:, :1858].astype(bool))
BANDS = (1100, 1500, 1900); NEG = -1e9
NETS = {r: cp.load_net(f"maia-{r}") for r in BANDS}
A = {r: torch.from_numpy(Z[f"a_maia-{r}"].astype(np.float32)) for r in BANDS}
log = lambda *a: print(*a, flush=True)
ug = np.unique(game[split == 0]); val_games = set(ug[np.random.RandomState(2).rand(len(ug)) < 0.15].tolist())      # same split as experiments/34
is_val = np.array([g in val_games for g in game.tolist()])
IDX = lambda cond: torch.from_numpy(np.nonzero(cond)[0])
TR = {r: IDX((band == r) & (split == 0) & ~is_val) for r in BANDS}; VA = {r: IDX((band == r) & (split == 0) & is_val) for r in BANDS}; TE = {r: IDX((band == r) & (split == 2)) for r in BANDS}
TR_ALL = IDX((split == 0) & ~is_val); VA_ALL = IDX((split == 0) & is_val)
planes = lambda idx: torch.from_numpy(np.asarray(X[np.sort(idx.numpy())]).astype(np.float32))


@torch.no_grad()
def native_logits(r, idx):
    return torch.cat([NETS[r].policy_out(A[r][idx[i:i + 4096]]) for i in range(0, len(idx), 4096)]).masked_fill(~legal[idx], NEG)


class DeepWrite(nn.Module):
    def __init__(self, net, family):
        super().__init__()
        self.net = [net]; self.family = family; nb = len(net.blocks)
        if family == "finetune":                                  # reference, not a write: every weight of a copy is trained
            import copy
            self.copy = copy.deepcopy(net)
            for q in self.copy.parameters(): q.requires_grad_(True)
        elif family == "film":
            self.g = nn.Parameter(torch.zeros(nb + 1, 64)); self.d = nn.Parameter(torch.zeros(nb + 1, 64))
        else:
            r = int(family.replace("lowrank", ""))
            self.U = nn.Parameter(torch.zeros(nb, 64, r)); self.V = nn.Parameter(torch.randn(nb, r, 64) / 8)

    def forward(self, x):
        net = self.copy if self.family == "finetune" else self.net[0]; h = F.relu(net.stem(x))
        for i, block in enumerate(net.blocks):
            h = block(h)
            if self.family == "finetune":
                continue
            if self.family == "film":
                h = h * (1 + self.g[i][None, :, None, None]) + self.d[i][None, :, None, None]
            else:
                h = h + torch.einsum("or,rc,nchw->nohw", self.U[i], self.V[i], h)
        a = net.policy_feat(h)
        if self.family == "film":
            a = (a.view(-1, 64, 64) * (1 + self.g[-1][None, :, None]) + self.d[-1][None, :, None]).flatten(1)
        return net.policy_out(a)

    @torch.no_grad()
    def logits(self, idx):
        idx_s = torch.sort(idx).values; assert (idx_s == idx).all()
        return torch.cat([self(planes(idx[i:i + 2048])) for i in range(0, len(idx), 2048)]).masked_fill(~legal[idx], NEG)


def human_metrics(z, idx):
    lp = F.log_softmax(z, 1).gather(1, move[idx][:, None]).squeeze(1)
    return dict(match=float((z.argmax(1) == move[idx]).float().mean()), loglik=float(lp.mean()), n=int(len(idx)))


def full_eval(zfun, r):
    out = {"human": {str(x): human_metrics(zfun(TE[x]), TE[x]) for x in BANDS}}
    allte = torch.sort(torch.cat([TE[x] for x in BANDS])).values; zs = zfun(allte)
    out["agree_with_net"] = {str(x): float((zs.argmax(1) == native_logits(x, allte).argmax(1)).float().mean()) for x in BANDS}
    out["kl_to_target_net"] = float(F.kl_div(F.log_softmax(zs, 1).clamp(min=-50), F.softmax(native_logits(r, allte), 1), reduction="batchmean"))
    return out


out_p = os.path.join(ROOT, "results", "chess_steer_deep.json"); wp = os.path.join(ROOT, "ckpt", "chess_deep_writes.pt")
res = json.load(open(out_p)) if os.path.exists(out_p) else {}
WR = torch.load(wp) if os.path.exists(wp) else {}
res.setdefault("pairs", {})
for pair in args.pairs:
    b, r = (int(x) for x in pair.split(">")); P = res["pairs"].setdefault(pair, {})
    if "unsteered" not in P:
        P["unsteered"] = full_eval(lambda i: native_logits(b, i), r); P["native_target_net"] = full_eval(lambda i: native_logits(r, i), r)
        log(pair, "unsteered", P["unsteered"]["human"][str(r)], P["unsteered"]["agree_with_net"], "| native", P["native_target_net"]["human"][str(r)])
    for tname in args.targets:
        tr_idx = TR_ALL if tname == "distil" else TR[r]
        for fam in args.families:
            key = f"{tname}/{fam}{args.tag}" + (f"/seed{args.seed}" if args.seed else "")
            if key in P: continue
            torch.manual_seed(args.seed); t0 = time.time(); w = DeepWrite(NETS[b], fam)
            lr = args.lr / 10 if fam == "finetune" else args.lr; opt = torch.optim.Adam([q for q in w.parameters() if q.requires_grad], lr=lr); n_steps = args.epochs * (len(tr_idx) // args.batch)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=n_steps, pct_start=0.1); step = 0; run = 0.0
            for ep in range(args.epochs):
                perm = tr_idx[torch.randperm(len(tr_idx))]
                for i in range(0, len(perm) - args.batch + 1, args.batch):
                    idx = torch.sort(perm[i:i + args.batch]).values
                    lp = F.log_softmax(w(planes(idx)).masked_fill(~legal[idx], NEG), 1)
                    if tname == "distil":
                        loss = -(F.softmax(native_logits(r, idx), 1) * lp.clamp(min=-50)).sum(1).mean()
                    else:
                        loss = -lp.gather(1, move[idx][:, None]).mean()
                    opt.zero_grad(); loss.backward(); opt.step(); sched.step(); step += 1; run = 0.98 * run + 0.02 * float(loss)
                log(f"  {key} epoch {ep + 1}/{args.epochs} loss {run / (1 - 0.98 ** step):.4f}  {time.time() - t0:.0f}s")
            R = full_eval(w.logits, r); R["n_params"] = sum(p.numel() for p in w.parameters() if p.requires_grad); R["n_fit"] = int(len(tr_idx)); R["epochs"] = args.epochs; R["seconds"] = time.time() - t0
            u, n = P["unsteered"]["human"][str(r)], P["native_target_net"]["human"][str(r)]
            R["gap_closed_match"] = (R["human"][str(r)]["match"] - u["match"]) / (n["match"] - u["match"]); R["gap_closed_loglik"] = (R["human"][str(r)]["loglik"] - u["loglik"]) / (n["loglik"] - u["loglik"])
            P[key] = R
            if fam != "finetune": WR[f"{pair}/{key}"] = {k: v.detach().clone() for k, v in w.state_dict().items()}
            log(pair, key, "params", R["n_params"], "| human match by band", {x: round(v["match"], 4) for x, v in R["human"].items()}, "loglik on target band", round(R["human"][str(r)]["loglik"], 3),
                "| agree", {x: round(v, 3) for x, v in R["agree_with_net"].items()}, "| gap closed", round(R["gap_closed_match"], 2), round(R["gap_closed_loglik"], 2), f"{R['seconds']:.0f}s")
            json.dump(res, open(out_p, "w"), indent=1); torch.save(WR, wp)
log("done")

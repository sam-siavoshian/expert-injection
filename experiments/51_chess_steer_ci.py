"""Bootstrap intervals for the strength table: how much of the gap between Maia-1900 and Maia-1100 each saved write closes on the moves of
players rated 1100, with games as the resampling unit (a game contributes up to four positions).  Reads the writes saved by experiments/34
(last layer, convex) and experiments/39 (inside the tower).  -> results/chess_steer_ci.json"""
import sys, os, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from graft import chess_public as cp
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2"))); torch.manual_seed(0); torch.set_grad_enabled(False)
Z = np.load(os.path.join(ROOT, "data", "chess_humans.npz")); X = np.load(os.path.join(ROOT, "data", "chess_humans_planes.npy"), mmap_mode="r")
band, split, game = Z["band"], Z["split"], Z["game"]; move = torch.from_numpy(Z["move"]).long(); legal = torch.from_numpy(np.unpackbits(Z["legal_packed"], axis=1)[:, :1858].astype(bool)); NEG = -1e9
NETS = {r: cp.load_net(f"maia-{r}") for r in (1100, 1900)}; HEAD = {r: NETS[r].policy_out for r in NETS}; A = {r: torch.from_numpy(Z[f"a_maia-{r}"].astype(np.float32)) for r in NETS}
TE = torch.from_numpy(np.nonzero((band == 1100) & (split == 2))[0]); mv = move[TE]; lm = legal[TE]
planes = lambda idx: torch.from_numpy(np.asarray(X[idx.numpy()]).astype(np.float32))
base = lambda r: torch.cat([HEAD[r](A[r][TE[i:i + 4096]]) for i in range(0, len(TE), 4096)]).masked_fill(~lm, NEG)
def last(state, family):
    h = HEAD[1900]; a = A[1900][TE]
    if family == "output": z = h(a) * (1 + state["sc"]) + state["of"]
    elif family == "last_layer":
        c = nn.Conv2d(64, 80, 3, padding=1); c.load_state_dict({"weight": state["dconv.weight"], "bias": state["dconv.bias"]}); z = h(a) + c(a.view(-1, 64, 8, 8)).flatten(1)[:, h.table]
    else: z = h(a * (1 + state["g"]) + state["d"] * state["s"])
    return z.masked_fill(~lm, NEG)
def deep(state, family):
    net = NETS[1900]; out = []
    if family == "finetune":
        import copy
        net = copy.deepcopy(net); net.load_state_dict({k[5:]: v for k, v in state.items() if k.startswith("copy.")})
    for i in range(0, len(TE), 2048):
        h = F.relu(net.stem(planes(TE[i:i + 2048])))
        for j, block in enumerate(net.blocks):
            h = block(h)
            if family == "film": h = h * (1 + state["g"][j][None, :, None, None]) + state["d"][j][None, :, None, None]
            elif family.startswith("lowrank"): h = h + torch.einsum("or,rc,nchw->nohw", state["U"][j], state["V"][j], h)
        a = net.policy_feat(h)
        if family == "film": a = (a.view(-1, 64, 64) * (1 + state["g"][-1][None, :, None]) + state["d"][-1][None, :, None]).flatten(1)
        out.append(net.policy_out(a))
    return torch.cat(out).masked_fill(~lm, NEG)
hit = lambda z: (z.argmax(1) == mv).float().numpy(); ll = lambda z: F.log_softmax(z, 1).gather(1, mv[:, None]).squeeze(1).numpy()
zu, zn = base(1900), base(1100); H = {"unsteered": hit(zu), "native": hit(zn)}; L = {"unsteered": ll(zu), "native": ll(zn)}
WR = torch.load(os.path.join(ROOT, "ckpt", "chess_steer_writes.pt")); DW = torch.load(os.path.join(ROOT, "ckpt", "chess_deep_writes.pt"))
for fam in ("output", "gain_offset", "last_layer"):
    k = f"1900>1100/distil/{fam}"
    if k in WR: z = last(WR[k], fam); H[fam], L[fam] = hit(z), ll(z)
for fam in ("film", "lowrank8", "lowrank32", "finetune"):
    k = f"1900>1100/distil/{fam}"
    if k in DW and (fam != "finetune" or any(x.startswith("copy.") for x in DW[k])): z = deep(DW[k], fam); H[fam], L[fam] = hit(z), ll(z)
# one number: a temperature on the unsteered logits, fitted to the policy of Maia-1100 on positions from the fitting games (calibration only)
FIT = torch.from_numpy(np.nonzero(split == 0)[0]); FIT = FIT[torch.randperm(len(FIT), generator=torch.Generator().manual_seed(0))[:30000]]; lf = legal[FIT]
zf = {r: torch.cat([HEAD[r](A[r][FIT[i:i + 4096]]) for i in range(0, len(FIT), 4096)]).masked_fill(~lf, NEG) for r in NETS}; tgt = F.softmax(zf[1100], 1)
with torch.enable_grad():
    ls = torch.zeros((), requires_grad=True); opt = torch.optim.LBFGS([ls], max_iter=100, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); loss = -(tgt * F.log_softmax((zf[1900] * ls.exp()).masked_fill(~lf, NEG), 1)).sum(1).mean(); loss.backward(); return loss
    opt.step(closure)
TEMP = float(ls.exp()); z = (zu * TEMP).masked_fill(~lm, NEG); H["temperature"], L["temperature"] = hit(z), ll(z); print("temperature scale", round(TEMP, 4), flush=True)
g = game[TE.numpy()]; ugs, inv = np.unique(g, return_inverse=True); rs = np.random.RandomState(0); members = [np.nonzero(inv == i)[0] for i in range(len(ugs))]
draws = [np.concatenate([members[i] for i in rs.randint(0, len(ugs), len(ugs))]) for _ in range(2000)]
def ci(f): return [float(x) for x in np.percentile([f(i) for i in draws], [2.5, 97.5])]
al = np.arange(len(TE)); res = {"n_positions": int(len(TE)), "n_games": int(len(ugs)), "match": {k: float(v.mean()) for k, v in H.items()}, "loglik": {k: float(v.mean()) for k, v in L.items()}, "gap": {}}
f = lambda i: H["native"][i].mean() - H["unsteered"][i].mean(); res["whole_gap_match_points"] = dict(value=float(100 * f(al)), ci=[100 * x for x in ci(f)])
for k in H:
    if k in ("unsteered", "native"): continue
    gm = lambda i: (H[k][i].mean() - H["unsteered"][i].mean()) / (H["native"][i].mean() - H["unsteered"][i].mean()); gl = lambda i: (L[k][i].mean() - L["unsteered"][i].mean()) / (L["native"][i].mean() - L["unsteered"][i].mean())
    res["gap"][k] = dict(match=float(gm(al)), match_ci=ci(gm), loglik=float(gl(al)), loglik_ci=ci(gl))
    if k != "last_layer" and "last_layer" in H:
        dm = lambda i: 100 * (H[k][i].mean() - H["last_layer"][i].mean()); dl = lambda i: L[k][i].mean() - L["last_layer"][i].mean()
        res["gap"][k]["minus_last_layer"] = dict(match_points=float(dm(al)), match_ci=ci(dm), loglik=float(dl(al)), loglik_ci=ci(dl))
    print(k, {a: (round(b, 3) if isinstance(b, float) else [round(x, 3) for x in b] if isinstance(b, list) else b) for a, b in res["gap"][k].items()}, flush=True)
res["temperature_scale"] = TEMP
json.dump(res, open(os.path.join(ROOT, "results", "chess_steer_ci.json"), "w"), indent=1); print("done")

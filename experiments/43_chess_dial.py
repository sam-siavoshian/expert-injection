"""Is a small write inside the frozen Maia-1900 a strength dial?  The writes of experiments/39 (fitted once, toward
Maia-1100) are scaled by a factor alpha and scored on human games of seven rating bands, four of which (900, 1300,
1700, 2100) no experiment fitted anything on.  Reference dial: mixing the logits of the two public networks.
-> results/chess_dial.json"""
import sys, os, json, numpy as np, torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from graft import chess_public as cp
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1"))); NEG = -1e9
net = cp.load_net("maia-1900"); WR = torch.load(os.path.join(ROOT, "ckpt", "chess_deep_writes.pt"))
ALPHAS = [-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]

@torch.no_grad()
def steered(x, fam, w, alpha):
    h = F.relu(net.stem(x))
    for i, block in enumerate(net.blocks):
        h = block(h)
        if fam == "film": h = h * (1 + alpha * w["g"][i][None, :, None, None]) + alpha * w["d"][i][None, :, None, None]
        else: h = h + alpha * torch.einsum("or,rc,nchw->nohw", w["U"][i], w["V"][i], h)
    a = net.policy_feat(h)
    if fam == "film": a = (a.view(-1, 64, 64) * (1 + alpha * w["g"][-1][None, :, None]) + alpha * w["d"][-1][None, :, None]).flatten(1)
    return net.policy_out(a)

def load(name, planes_name, rows=None):
    Z = np.load(os.path.join(ROOT, "data", name)); X = np.load(os.path.join(ROOT, "data", planes_name), mmap_mode="r")
    rows = np.arange(len(Z["band"])) if rows is None else rows(Z)
    return dict(rows=rows, band=Z["band"][rows], move=torch.from_numpy(Z["move"][rows]).long(), legal=torch.from_numpy(np.unpackbits(Z["legal_packed"][rows], axis=1)[:, :1858].astype(bool)), X=X,
                z={r: torch.from_numpy(Z[f"a_maia-{r}"][rows].astype(np.float32) @ Z[f"W_maia-{r}"].T + Z[f"b_maia-{r}"]) for r in (1100, 1900)})
SETS = [load("chess_humans.npz", "chess_humans_planes.npy", lambda Z: np.nonzero(Z["split"] == 2)[0]), load("chess_humans_extra.npz", "chess_humans_extra_planes.npy")]
S = np.load(os.path.join(ROOT, "data", "chess_humans_sf.npz")); cpl = np.clip(S["cp"], -1000, 1000); best = np.nanmax(cpl, 1); pos = {int(i): j for j, i in enumerate(S["idx"])}

def score(zfun):
    out = {"match": {}, "loglik": {}}; top_main = None
    for k, D in enumerate(SETS):
        z = torch.cat([zfun(D, slice(i, i + 2048)) for i in range(0, len(D["rows"]), 2048)]).masked_fill(~D["legal"], NEG); top = z.argmax(1)
        lp = F.log_softmax(z, 1).gather(1, D["move"][:, None]).squeeze(1)
        for b in sorted(set(D["band"].tolist())):
            m = torch.from_numpy(D["band"] == b); out["match"][str(int(b))] = float((top == D["move"])[m].float().mean()); out["loglik"][str(int(b))] = float(lp[m].mean())
        if k == 0: top_main = top.numpy(); rows_main = D["rows"]
    sel = [(j, pos[int(r)]) for j, r in enumerate(rows_main) if int(r) in pos]; out["cp_loss"] = float(np.mean([best[q] - cpl[q, top_main[j]] for j, q in sel]))
    out["best_band_by_loglik"] = int(max(out["loglik"], key=out["loglik"].get)); out["best_band_by_match"] = int(max(out["match"], key=out["match"].get)); return out

res = {"alphas": ALPHAS, "dials": {}}; planes = lambda D, sl: torch.from_numpy(np.asarray(D["X"][D["rows"][sl]]).astype(np.float32))
for fam in ("film", "lowrank8", "lowrank32"):
    key = f"1900>1100/distil/{fam}"
    if key not in WR: continue
    w = WR[key]; res["dials"][fam] = {}
    for al in ALPHAS:
        res["dials"][fam][str(al)] = score(lambda D, sl: steered(planes(D, sl), fam, w, al)); r = res["dials"][fam][str(al)]
        print(fam, al, {b: round(v, 3) for b, v in r["match"].items()}, "cp", round(r["cp_loss"], 1), "best", r["best_band_by_loglik"], r["best_band_by_match"], flush=True)
    json.dump(res, open(os.path.join(ROOT, "results", "chess_dial.json"), "w"), indent=1)
res["dials"]["two networks, mixed logits"] = {}
for al in ALPHAS:
    if 0 <= al <= 1:
        res["dials"]["two networks, mixed logits"][str(al)] = score(lambda D, sl: (1 - al) * D["z"][1900][sl] + al * D["z"][1100][sl]); r = res["dials"]["two networks, mixed logits"][str(al)]
        print("mix", al, {b: round(v, 3) for b, v in r["match"].items()}, "cp", round(r["cp_loss"], 1), flush=True)
json.dump(res, open(os.path.join(ROOT, "results", "chess_dial.json"), "w"), indent=1); print("done")

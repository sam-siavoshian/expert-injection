"""Reference numbers for the public chess testbed: every Maia net on every rating band (held-out games), on the four
extra bands no experiment trained on, and the strength of humans and nets by Stockfish.  -> results/chess_reference.json"""
import os, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
res = {}
def nets_on(Z, rows):
    legal = np.unpackbits(Z["legal_packed"][rows], axis=1)[:, :1858].astype(bool); out = {}
    for r in (1100, 1500, 1900):
        z = Z[f"a_maia-{r}"][rows].astype(np.float32) @ Z[f"W_maia-{r}"].T + Z[f"b_maia-{r}"]; out[r] = np.where(legal, z, -1e9).argmax(1)
    return out
Z = np.load(os.path.join(ROOT, "data", "chess_humans.npz")); te = np.nonzero(Z["split"] == 2)[0]; top = nets_on(Z, te); band = Z["band"][te]; mv = Z["move"][te]
res["n_positions"] = {str(b): int((band == b).sum()) for b in (1100, 1500, 1900)}; res["n_games_total"] = {str(b): int(len(set(Z["game"][Z["band"] == b].tolist()))) for b in (1100, 1500, 1900)}
res["match"] = {f"maia-{r}": {str(b): float((top[r] == mv)[band == b].mean()) for b in (1100, 1500, 1900)} for r in top}
res["agreement"] = {f"{a}-{b}": float((top[a] == top[b]).mean()) for a, b in ((1100, 1500), (1500, 1900), (1100, 1900))}
E = np.load(os.path.join(ROOT, "data", "chess_humans_extra.npz")); rows = np.arange(len(E["band"])); tope = nets_on(E, rows)
res["match_extra_bands"] = {f"maia-{r}": {str(int(b)): float((tope[r] == E["move"])[E["band"] == b].mean()) for b in sorted(set(E["band"].tolist()))} for r in tope}
res["n_extra"] = {str(int(b)): int((E["band"] == b).sum()) for b in sorted(set(E["band"].tolist()))}
S = np.load(os.path.join(ROOT, "data", "chess_humans_sf.npz")); idx = S["idx"]; cp = np.clip(S["cp"], -1000, 1000); best = np.nanmax(cp, 1)
pos = {int(i): j for j, i in enumerate(te)}; sel = np.array([pos[int(i)] for i in idx]); b2 = band[sel]
loss = lambda m: best - cp[np.arange(len(m)), m]
res["stockfish"] = dict(n=int(len(idx)), depth=int(S["depth"]), humans={str(b): float(loss(mv[sel])[b2 == b].mean()) for b in (1100, 1500, 1900)},
                        nets={f"maia-{r}": float(loss(top[r][sel]).mean()) for r in top}, nets_best_move_rate={f"maia-{r}": float((loss(top[r][sel]) == 0).mean()) for r in top})
json.dump(res, open(os.path.join(ROOT, "results", "chess_reference.json"), "w"), indent=1); print(json.dumps(res)[:1500])

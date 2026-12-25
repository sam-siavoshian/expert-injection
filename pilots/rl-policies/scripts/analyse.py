import sys, os, json, glob
import numpy as np
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); S = sys.argv[1]
d = np.load(f"{S}/out/box.npz")
lab, dist, chunk, lev, t, y, x = (d[k] for k in ("lab", "dist", "chunk", "lev", "t", "y", "x"))
L = chunk * 1000 + lev; ul, li = np.unique(L, return_inverse=True); nL = len(ul)
preds = {"own state, linear 1x1 probe (3-fold, 600 old levels)": np.load(f"{S}/out/pred_fa.npy"),
         "other seed's state, same frames": np.load(f"{S}/out/pred_fb.npy"),
         "untrained network state": np.load(f"{S}/out/pred_fr.npy"),
         "outputs last 8 steps + positions (GBT)": np.load(f"{S}/out/pred_outs.npy"),
         "positions only (GBT)": np.load(f"{S}/out/pred_pos.npy")}
lg = {}
for f in sorted(glob.glob(f"{P}/out/reader_logits_*.npy")):
    nm = os.path.basename(f)[14:-4]; lg[nm] = np.load(f).astype(np.float32); preds[f"board reader {nm} (3,000 fresh levels)"] = lg[nm].argmax(1)
ag = [v for k, v in lg.items() if "_aug" in k]
if len(ag) > 1:
    sm = sum(np.exp(v - v.max(1, keepdims=True)) / np.exp(v - v.max(1, keepdims=True)).sum(1, keepdims=True) for v in ag)
    preds["board reader ensemble of %d augmented runs" % len(ag)] = sm.argmax(1)
buckets = {"all": np.ones(len(lab), bool), "never(class4)": lab == 4, "0-3": (dist >= 0) & (dist < 4), "4-7": (dist >= 4) & (dist < 8), "8-15": (dist >= 8) & (dist < 16),
           "16-31": (dist >= 16) & (dist < 32), "32+": dist >= 32, "far>=8": dist >= 8}
rng = np.random.default_rng(0); BS = rng.integers(0, nL, (2000, nL))
def lev_boot(correct, mask):
    num = np.bincount(li[mask], weights=correct[mask], minlength=nL); den = np.bincount(li[mask], minlength=nL).astype(float)
    b = num[BS].sum(1) / den[BS].sum(1); return num.sum() / den.sum(), np.percentile(b, 2.5), np.percentile(b, 97.5)
out = {"n_rows": int(len(lab)), "n_levels": int(nL), "bucket_n": {k: int(v.sum()) for k, v in buckets.items()}}
maj = {}
for k, m in buckets.items():
    maj[k] = float(np.bincount(lab[m], minlength=5).max() / m.sum())
out["majority"] = maj
print("rows", len(lab), "levels", nL); print("bucket n:", out["bucket_n"]); print("majority class rate per bucket (oracle majority):", {k: round(v, 3) for k, v in maj.items()})
out["acc"] = {}
for nm, p in preds.items():
    c = (p == lab).astype(float); r = {k: lev_boot(c, m) for k, m in buckets.items()}; out["acc"][nm] = {k: [float(a) for a in v] for k, v in r.items()}
    print(f"{nm:58s} | " + " | ".join(f"{k} {100*v[0]:.1f}" for k, v in r.items()) + f" | far CI [{100*r['far>=8'][1]:.1f},{100*r['far>=8'][2]:.1f}]")
# paired differences on far rows: own probe minus each other reader
own = (preds["own state, linear 1x1 probe (3-fold, 600 old levels)"] == lab).astype(float); far = buckets["far>=8"]
out["paired_far_diff_own_minus"] = {}
for nm, p in preds.items():
    if nm.startswith("own"): continue
    c = (p == lab).astype(float)
    for bk in ("far>=8", "16-31", "all"):
        m = buckets[bk]
        n1 = np.bincount(li[m], weights=own[m], minlength=nL); n2 = np.bincount(li[m], weights=c[m], minlength=nL); den = np.bincount(li[m], minlength=nL).astype(float)
        b = (n1[BS].sum(1) - n2[BS].sum(1)) / den[BS].sum(1)
        out["paired_far_diff_own_minus"][f"{nm} | {bk}"] = [float((n1.sum() - n2.sum()) / den.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    v = out["paired_far_diff_own_minus"][f"{nm} | far>=8"]
    print(f"own probe minus [{nm}] on pushes >=8 steps away: {100*v[0]:.1f} points, level-bootstrap 95% CI [{100*v[1]:.1f},{100*v[2]:.1f}]")
# proxy simulation by the other seed (branch.py)
bf = f"{P}/out/branchB_rows.npy"
if os.path.exists(bf):
    R = np.load(bf); key = {k: i for i, k in enumerate(zip(chunk.tolist(), lev.tolist(), t.tolist(), y.tolist(), x.tolist()))}
    idx = np.array([key[tuple(r[:5])] for r in R.tolist()]); sim = R[:, 5]; l2 = lab[idx]; d2 = dist[idx]
    print(f"\nproxy simulation rows {len(idx)} from {len(np.unique(L[idx]))} levels (branch every 8 steps); B's continuation solved {R[:,6].mean():.3f}")
    res = {}
    for bk, m in {"all": np.ones(len(idx), bool), "far>=8": d2 >= 8, "t=0": t[idx] == 0}.items():
        row = {"n": int(m.sum()), "other seed continues in simulator": float((sim[m] == l2[m]).mean())}
        for nm, p in preds.items(): row[nm] = float((p[idx][m] == l2[m]).mean())
        res[bk] = row; print(bk, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}))
    div = sim != l2
    for bk, m in {"private subset (simulated other seed disagrees with A's future)": div, "private subset, far>=8": div & (d2 >= 8), "agree subset": ~div}.items():
        row = {"n": int(m.sum())}
        for nm, p in preds.items(): row[nm] = float((p[idx][m] == l2[m]).mean())
        row["own probe predicts B's simulated choice instead"] = float((preds["own state, linear 1x1 probe (3-fold, 600 old levels)"][idx][m] == sim[m]).mean())
        res[bk] = row; print(bk, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}))
    out["proxy_sim"] = res
json.dump(out, open(f"{P}/out/reading_summary.json", "w"), indent=1)

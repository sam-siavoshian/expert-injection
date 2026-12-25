import sys, time, json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
S, which, ntr = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = np.load(f"{S}/out/box.npz")
lab, chunk, dist, t, labB0 = d["lab"], d["chunk"], d["dist"], d["t"], d["labB0"]
if which in ("fa", "fb", "fr"):
    X = d[which].astype(np.float32)
elif which == "outs":
    X = np.concatenate([d["outs"], np.stack([d["y"], d["x"], d["py"], d["px"], d["y"] - d["py"], d["x"] - d["px"], d["t"]], 1)], 1).astype(np.float32)
elif which == "pos":
    X = np.stack([d["y"], d["x"], d["py"], d["px"], d["y"] - d["py"], d["x"] - d["px"], d["t"]], 1).astype(np.float32)
rng = np.random.default_rng(0)
res = dict(acc=[], f1=[], far=[], t0=[], t0div=[], n_t0div=[], t0_predB=[])
pred_all = np.full(len(lab), -1)
t0s = time.time()
for f in range(3):
    tr = np.where(chunk != f)[0]; te = np.where(chunk == f)[0]
    tr = rng.choice(tr, min(ntr, len(tr)), replace=False)
    if which in ("fa", "fb", "fr"):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=150))
    else:
        m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1)
    m.fit(X[tr], lab[tr]); p = m.predict(X[te]); pred_all[te] = p
    y = lab[te]
    res["acc"].append((p == y).mean()); res["f1"].append(f1_score(y, p, average="macro"))
    far = dist[te] >= 8; res["far"].append((p[far] == y[far]).mean())
    z = (t[te] == 0) & (labB0[te] >= 0); res["t0"].append((p[z] == y[z]).mean())
    dv = z & (labB0[te] != y); res["t0div"].append((p[dv] == y[dv]).sum()); res["n_t0div"].append(dv.sum())
    res["t0_predB"].append((p[dv] == labB0[te][dv]).sum())
np.save(f"{S}/out/pred_{which}.npy", pred_all)
print(which, "ntr", ntr, "| acc %.3f macroF1 %.3f | next push >=8 steps away: %.3f | t=0: %.3f | t=0 where seeds diverge: %d/%d correct for A (%d predict B's choice) | %.0fs" % (
    np.mean(res["acc"]), np.mean(res["f1"]), np.mean(res["far"]), np.mean(res["t0"]), sum(res["t0div"]), sum(res["n_t0div"]), sum(res["t0_predB"]), time.time() - t0s))
if which == "pos":
    print("majority acc", np.mean([np.bincount(lab[chunk != f]).argmax() == lab[chunk == f] for f in range(3)][0]), "frac far", (dist >= 8).mean())

import sys, pickle
import numpy as np
S = sys.argv[1]
rows = dict(chunk=[], lev=[], t=[], y=[], x=[], lab=[], dist=[], fa=[], fb=[], fr=[], outs=[], py=[], px=[], T=[], labB0=[], board=[])
glob = dict(chunk=[], lev=[], t=[], T=[], za=[], zb=[], zr=[], outs=[], act=[], board=[])
for c in range(3):
    A = pickle.load(open(f"{S}/out/A_own_{c}.pkl", "rb")); Bo = pickle.load(open(f"{S}/out/B_own_{c}.pkl", "rb"))
    Bt = pickle.load(open(f"{S}/out/B_tfA_{c}.pkl", "rb")); R = pickle.load(open(f"{S}/out/R_tfA_{c}.pkl", "rb"))
    assert len(A["feats"]) == len(Bt["feats"]) == len(R["feats"])
    def first_push(pushes, y, x, t):
        for (tp, py, px, a) in pushes:
            if tp >= t and (py, px) == (y, x):
                return a, tp - t
        return 4, -1
    for i, (b, t, y, x, f) in enumerate(A["feats"]):
        if not A["solved"][b]:
            continue
        bb, tt, yy, xx, fB = Bt["feats"][i]; assert (bb, tt, yy, xx) == (b, t, y, x)
        lab, dist = first_push(A["pushes"][b], y, x, t)
        w = A["worlds"][b][t]; ys, xs = np.where((w == 5) | (w == 6))
        T = len(A["actions"][b])
        lg = np.zeros((8, 5), np.float32)
        for k in range(8):
            if t - k >= 0:
                lg[k, :4] = A["logits"][b][t - k]; lg[k, 4] = A["value"][b][t - k]
        labB0 = -1
        if t == 0 and Bo["solved"][b]:
            labB0 = first_push(Bo["pushes"][b], y, x, 0)[0]
        for k, v in dict(chunk=c, lev=b, t=t, y=y, x=x, lab=lab, dist=dist, fa=f, fb=fB, fr=R["feats"][i][4], outs=lg.ravel(), py=int(ys[0]), px=int(xs[0]), T=T, labB0=labB0).items():
            rows[k].append(v)
    for b in range(len(A["worlds"])):
        if not A["solved"][b]:
            continue
        T = len(A["actions"][b])
        for t in range(T):
            lg = np.zeros((8, 5), np.float32)
            for k in range(8):
                if t - k >= 0:
                    lg[k, :4] = A["logits"][b][t - k]; lg[k, 4] = A["value"][b][t - k]
            for k, v in dict(chunk=c, lev=b, t=t, T=T, za=A["z"][b][t], zb=Bt["z"][b][t], zr=R["z"][b][t], outs=lg.ravel(), board=A["worlds"][b][t]).items():
                glob[k].append(v)
            glob["act"].append(np.array([A["actions"][b][t + k] if t + k < T else -1 for k in (1, 2, 4, 8, 16)]))
np.savez_compressed(f"{S}/out/box.npz", **{k: np.array(v) for k, v in rows.items() if k != "board"})
np.savez_compressed(f"{S}/out/glob.npz", **{k: np.array(v) for k, v in glob.items()})
lab = np.array(rows["lab"]); print("box rows", len(lab), "label dist", np.bincount(lab, minlength=5) / len(lab))
t0 = np.array(rows["labB0"]); m = t0 >= 0
print("t=0 rows with both solved", m.sum(), "A/B first-push agreement", (lab[m] == t0[m]).mean(), "global states", len(glob["t"]))

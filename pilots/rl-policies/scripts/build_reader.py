"""Build board-reader data. Train: seed A on 3,000 fresh medium-valid levels (files 001-003). Test: the 600 levels of the earlier pilot,
row-aligned with its box.npz so that the reader is scored on exactly the rows the hidden-state probes were scored on."""
import sys, pickle, os
import numpy as np
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); S = sys.argv[1]
boards, lev, tt, Y, D, start = [], [], [], [], [], []
nlev = nsolved = 0
for fi, f in enumerate(["A_001", "A_002", "A_003"]):
    A = pickle.load(open(f"{P}/out/{f}.pkl", "rb"))
    for b in range(len(A["worlds"])):
        nlev += 1
        if not A["solved"][b]: continue
        nsolved += 1
        W = A["worlds"][b]; T = len(W); s0 = len(boards)
        nxt = {}  # (y,x) -> (dir, time) of the next push from that square, scanning backwards
        ys_, ds_ = np.full((T, 10, 10), -1, np.int8), np.full((T, 10, 10), -1, np.int16)
        by_t = {}
        for (tp, py, px, a) in A["pushes"][b]: by_t[tp] = (py, px, a)
        for t in range(T - 1, -1, -1):
            if t in by_t:
                py, px, a = by_t[t]; nxt[(py, px)] = (a, t)
            yy, xx = np.where((W[t] == 3) | (W[t] == 4))
            for y, x in zip(yy, xx):
                if (y, x) in nxt:
                    a, tp = nxt[(y, x)]; ys_[t, y, x] = a; ds_[t, y, x] = tp - t
                else:
                    ys_[t, y, x] = 4
        for t in range(T):
            boards.append(W[t]); lev.append(fi * 1000 + b); tt.append(t); Y.append(ys_[t]); D.append(ds_[t]); start.append(s0)
np.savez_compressed(f"{P}/out/reader_train.npz", boards=np.array(boards, np.int8), lev=np.array(lev), t=np.array(tt), Y=np.array(Y), D=np.array(D), start=np.array(start))
Yn = np.array(Y); print("train levels", nlev, "solved", nsolved, "states", len(boards), "box rows", int((Yn >= 0).sum()), "label dist", np.bincount(Yn[Yn >= 0], minlength=5) / (Yn >= 0).sum())
# test
g = np.load(f"{S}/out/glob.npz"); b = np.load(f"{S}/out/box.npz")
key = {(c, l, t): i for i, (c, l, t) in enumerate(zip(g["chunk"], g["lev"], g["t"]))}
gi = np.array([key[(c, l, t)] for c, l, t in zip(b["chunk"], b["lev"], b["t"])])
start = np.array([key[(c, l, 0)] for c, l in zip(g["chunk"], g["lev"])])
np.savez_compressed(f"{P}/out/reader_test.npz", boards=g["board"].astype(np.int8), t=g["t"], start=start, gi=gi, y=b["y"], x=b["x"], lab=b["lab"], dist=b["dist"], chunk=b["chunk"], lev=b["lev"])
# check that the backward-scan labels reproduce the earlier pilot's labels when applied to its own data
print("test states", len(g["t"]), "box rows", len(gi))

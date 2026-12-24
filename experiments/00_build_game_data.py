"""Solve the game and build the position dataset.

Positions are sampled from games in which each move is optimal with probability
p (p drawn per game) and uniformly random otherwise, then de-duplicated and
split by position into train / val / test.
"""
import sys, time, random, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from graft import c4

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(OUT, exist_ok=True)

t0 = time.time()
S = c4.Solver()
root = S.solve(0, 0)
print(f"solved: root score {root}, table size {len(S.table)}, {time.time()-t0:.1f}s", flush=True)

rng = random.Random(0)
seen = {}
N_GAMES = 60000
for g in range(N_GAMES):
    p_opt = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0])
    pos, mask = 0, 0
    while True:
        if c4.nstones(mask) == c4.N_CELLS:
            break
        sc = S.move_scores(pos, mask)
        if (pos, mask) not in seen:
            seen[(pos, mask)] = sc
        legal = [c for c in range(c4.W) if sc[c] > -999]
        if rng.random() < p_opt:
            m = sc.max()
            c = rng.choice([c for c in legal if sc[c] == m])
        else:
            c = rng.choice(legal)
        pos, mask, won = c4.play(pos, mask, c)
        if won:
            break
print(f"unique positions from play: {len(seen)}  ({time.time()-t0:.1f}s)", flush=True)

keys = list(seen.keys())
rng.shuffle(keys)
n = len(keys)
pos_arr = np.array([k[0] for k in keys], dtype=np.int64)
mask_arr = np.array([k[1] for k in keys], dtype=np.int64)
scores = np.stack([seen[k] for k in keys]).astype(np.int16)
planes = np.stack([c4.to_planes(*k) for k in keys])
n_test, n_val = 20000, 10000
split = np.zeros(n, dtype=np.int8)  # 0 train, 1 val, 2 test
split[:n_test] = 2
split[n_test:n_test + n_val] = 1
np.savez_compressed(os.path.join(OUT, "c4.npz"), pos=pos_arr, mask=mask_arr,
                    scores=scores, planes=planes, split=split)
legal = scores > -999
best = np.where(legal, scores, -10**4).max(1)
worst = np.where(legal, scores, 10**4).min(1)
print("n", n, "train", int((split == 0).sum()))
print("frac positions where best != worst:", float((best != worst).mean()))
print("value dist (win/draw/loss):", float((best > 0).mean()), float((best == 0).mean()), float((best < 0).mean()))
print("mean #legal:", float(legal.sum(1).mean()), " mean #optimal:", float((scores == best[:, None]).sum(1).mean()))
print("ply hist:", np.bincount([c4.nstones(int(m)) for m in mask_arr[:20000]], minlength=21).tolist())

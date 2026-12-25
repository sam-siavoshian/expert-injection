"""Smoke test of a plan write: make agent A push a box first in the direction another seed chose (known feasible)."""
import sys, time, pickle
import numpy as np, torch
sys.path.insert(0, sys.argv[1])
import drc
from sklearn.linear_model import LogisticRegression
torch.set_num_threads(1)
S, pylib, conds = sys.argv[2], sys.argv[3], sys.argv[4].split(",")
t0 = time.time()
net = drc.DRC(drc.load_params(f"{S}/ckpt/model", pylib))
d = np.load(f"{S}/out/box.npz")
CI = np.r_[0:32, 64:96, 128:160]  # cell-state (c) components of the three layers
Xc = d["fa"][:, CI].astype(np.float32); lab = d["lab"]; chunk = d["chunk"]
rng = np.random.default_rng(0)
probes = {}
for f in range(3):
    tr = rng.choice(np.where(chunk != f)[0], 20000, replace=False)
    mu, sd = Xc[tr].mean(0), Xc[tr].std(0) + 1e-6
    m = LogisticRegression(C=0.5, max_iter=200).fit((Xc[tr] - mu) / sd, lab[tr])
    probes[f] = (m.coef_.astype(np.float32), sd)
# instances: t=0, both seeds solved, the two seeds push this box first in different directions (neither 'never')
sel = np.where((d["t"] == 0) & (d["labB0"] >= 0) & (d["labB0"] != lab) & (lab < 4) & (d["labB0"] < 4))[0]
levels = drc.load_levels(f"{S}/levels/medium_valid_000.txt")
inst = [(int(chunk[i]), int(d["lev"][i]), int(d["y"][i]), int(d["x"][i]), int(lab[i]), int(d["labB0"][i])) for i in sel]
print("instances", len(inst))


def run(cond, beta):
    B = len(inst)
    W = np.stack([levels[c * 200 + l] for c, l, *_ in inst]).copy()
    carry = net.init(B)
    pos = [(y, x) for _, _, y, x, _, _ in inst]
    first = [None] * B; done = np.zeros(B, bool); alive = np.ones(B, bool)
    g = torch.Generator().manual_seed(0)
    deltas = []
    for (c, l, y, x, dA, dB) in inst:
        coef, sd = probes[c]
        v = coef[dB] - coef[dA]
        if cond.startswith("rand"):
            v = torch.randn(96, generator=g).numpy()
        v = beta * sd * v / np.linalg.norm(v)
        deltas.append(torch.tensor(v, dtype=torch.float32))
    for t in range(100):
        act = np.where(alive & ~done)[0]
        if len(act) == 0:
            break
        if cond.startswith("write") or cond.startswith("rand"):
            for b in act:
                if first[b] is None:
                    y, x = pos[b]
                    for k in range(3):
                        carry[k][0][b, :, y, x] += deltas[b][32 * k:32 * k + 32]
        sub = [(c[act], h[act]) for c, h in carry]
        sub, logits, value, z = net.step(sub, drc.render(W[act]))
        for k in range(3):
            carry[k][0][act] = sub[k][0]; carry[k][1][act] = sub[k][1]
        lg = logits.numpy().copy()
        for i, b in enumerate(act):
            if "mask" in cond and first[b] is None:
                for a in range(4):
                    w2 = W[b].copy(); p = drc.step_env(w2, a)
                    if p == pos[b] and a != inst[b][5]:
                        lg[i, a] = -1e9
            a = int(lg[i].argmax())
            p = drc.step_env(W[b], a)
            if p is not None and first[b] is None and p == pos[b]:
                first[b] = a
            if drc.solved(W[b]):
                done[b] = True
    want = np.array([first[b] == inst[b][5] for b in range(B)]); orig = np.array([first[b] == inst[b][4] for b in range(B)])
    print(f"{cond:11s} beta {beta:5.1f} | first push as requested {want.mean():.3f} | as originally planned {orig.mean():.3f} | solved {done.mean():.3f} | requested AND solved {(want & done).mean():.3f} | n={B} | {time.time()-t0:.0f}s")


for c in conds:
    name, beta = c.split(":")
    run(name, float(beta))

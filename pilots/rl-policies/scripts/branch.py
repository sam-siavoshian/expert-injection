"""Proxy simulation control (and 'private subset'): seed B watches seed A's frames up to time t (teacher-forced), then B continues on
its own in the simulator; B's next push of each box is used as a predictor of A's next push of that box."""
import sys, time, pickle, os
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import drc
torch.set_num_threads(1)
S, per_chunk, every = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
t0 = time.time()
net = drc.DRC(drc.load_params(f"{P}/ckpt/B_gobfm3wm_model", f"{P}/pylib"))
rows = []  # (chunk, lev, t, y, x, predB)
for c in range(3):
    A = pickle.load(open(f"{S}/out/A_own_{c}.pkl", "rb"))
    levs = [b for b in range(len(A["worlds"])) if A["solved"][b]][:per_chunk]
    del A["feats"], A["z"], A["logits"]
    B = len(levs); T = max(len(A["worlds"][b]) for b in levs)
    carry = net.init(B); snaps = []  # (level index i, tb, carry copy)
    for t in range(T):
        act = np.array([i for i, b in enumerate(levs) if len(A["worlds"][b]) > t])
        if len(act) == 0: break
        if t % every == 0:
            for i in act: snaps.append((i, t, [(cc[i].clone(), hh[i].clone()) for cc, hh in carry]))
        sub = [(cc[act], hh[act]) for cc, hh in carry]
        sub, *_ = net.step(sub, drc.render(np.stack([A["worlds"][levs[i]][t] for i in act])))
        for d in range(3): carry[d][0][act] = sub[d][0]; carry[d][1][act] = sub[d][1]
    # all branches as one batch: the snapshot carry is B's state BEFORE seeing frame tb
    K = len(snaps)
    W = np.stack([np.array(A["worlds"][levs[i]][tb]) for i, tb, _ in snaps]).copy()
    W0 = W.copy()
    bc = [(torch.stack([s[2][d][0] for s in snaps]), torch.stack([s[2][d][1] for s in snaps])) for d in range(3)]
    tb = np.array([s[1] for s in snaps]); done = np.zeros(K, bool); pushes = [[] for _ in range(K)]
    for k in range(100):
        act = np.where(~done & (tb + k < 100))[0]
        if len(act) == 0: break
        sub = [(cc[act], hh[act]) for cc, hh in bc]
        sub, logits, *_ = net.step(sub, drc.render(W[act]))
        for d in range(3): bc[d][0][act] = sub[d][0]; bc[d][1][act] = sub[d][1]
        a = logits.argmax(1).numpy()
        for j, i in enumerate(act):
            p = drc.step_env(W[i], int(a[j]))
            if p is not None: pushes[i].append((p[0], p[1], int(a[j])))
            if drc.solved(W[i]): done[i] = True
    for i, (li, t, _) in enumerate(snaps):
        ys, xs = np.where((W0[i] == drc.BOX) | (W0[i] == drc.BOXT))
        for y, x in zip(ys, xs):
            lab = 4
            for (py, px, a) in pushes[i]:
                if (py, px) == (y, x): lab = a; break
            rows.append((c, levs[li], t, int(y), int(x), lab, int(done[i])))
    print(f"chunk {c} levels {B} branches {K} B-continuation solved {done.mean():.3f} {time.time()-t0:.0f}s", flush=True)
np.save(f"{P}/out/branchB_rows.npy", np.array(rows))

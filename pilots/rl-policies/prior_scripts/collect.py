"""Pilot collection. mode=own: agent plays levels greedily. mode=tf: a network watches another agent's observation sequence."""
import sys, time, pickle
import numpy as np, torch
sys.path.insert(0, sys.argv[1])
import drc
torch.set_num_threads(1)
pylib, mode, ck, out = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
t0 = time.time()
params = drc.load_params(ck.split("@")[0], pylib)
net = drc.DRC(params, random_like=("@random" in ck), seed=1)


def box_feats(carry, idx, W):
    """192-d (c,h of 3 layers) at every box square of every active level."""
    cat = torch.cat([t for ch in carry for t in ch], 1)  # (b,192,10,10)
    rows = []
    for i, b in enumerate(idx):
        ys, xs = np.where((W[b] == drc.BOX) | (W[b] == drc.BOXT))
        for y, x in zip(ys, xs):
            rows.append((b, int(y), int(x), cat[i, :, y, x].numpy().astype(np.float16)))
    return rows


if mode == "own":
    lv, lo, hi, cap, guard = sys.argv[6], int(sys.argv[7]), int(sys.argv[8]), int(sys.argv[9]), float(sys.argv[10])
    W = drc.load_levels(lv)[lo:hi].copy()
    B = len(W)
    carry = net.init(B)
    done = np.zeros(B, bool)
    rec = dict(worlds=[[] for _ in range(B)], actions=[[] for _ in range(B)], logits=[[] for _ in range(B)], value=[[] for _ in range(B)],
               z=[[] for _ in range(B)], pushes=[[] for _ in range(B)], feats=[], lo=lo, hi=hi, level_file=lv)
    for t in range(cap):
        act = np.where(~done)[0]
        if len(act) == 0 or time.time() - t0 > guard:
            break
        sub = [(c[act], h[act]) for c, h in carry]
        sub, logits, value, z = net.step(sub, drc.render(W[act]))
        for d in range(3):
            carry[d][0][act] = sub[d][0]; carry[d][1][act] = sub[d][1]
        for (b, y, x, f) in box_feats(sub, act, W):
            rec["feats"].append((b, t, y, x, f))
        a = logits.argmax(1).numpy()
        for i, b in enumerate(act):
            rec["worlds"][b].append(W[b].copy()); rec["actions"][b].append(int(a[i]))
            rec["logits"][b].append(logits[i].numpy().copy()); rec["value"][b].append(float(value[i])); rec["z"][b].append(z[i].numpy().astype(np.float16))
            p = drc.step_env(W[b], int(a[i]))
            if p is not None:
                rec["pushes"][b].append((t, p[0], p[1], int(a[i])))
            if drc.solved(W[b]):
                done[b] = True
    rec["solved"] = done
    pickle.dump(rec, open(out, "wb"))
    print(f"own {ck[-30:]} levels {B} solved {done.mean():.3f} steps {sum(len(a) for a in rec['actions'])} box-rows {len(rec['feats'])} time {time.time()-t0:.0f}s")
else:
    src = pickle.load(open(sys.argv[6], "rb"))
    B = len(src["worlds"])
    T = max(len(w) for w in src["worlds"])
    carry = net.init(B)
    rec = dict(feats=[], z=[[] for _ in range(B)])
    for t in range(T):
        act = np.array([b for b in range(B) if len(src["worlds"][b]) > t])
        Wt = {b: src["worlds"][b][t] for b in act}
        sub = [(c[act], h[act]) for c, h in carry]
        sub, logits, value, z = net.step(sub, drc.render(np.stack([Wt[b] for b in act])))
        for d in range(3):
            carry[d][0][act] = sub[d][0]; carry[d][1][act] = sub[d][1]
        for (b, y, x, f) in box_feats(sub, act, Wt):
            rec["feats"].append((b, t, y, x, f))
        for i, b in enumerate(act):
            rec["z"][b].append(z[i].numpy().astype(np.float16))
    pickle.dump(rec, open(out, "wb"))
    print(f"tf {ck[-30:]} rows {len(rec['feats'])} time {time.time()-t0:.0f}s")

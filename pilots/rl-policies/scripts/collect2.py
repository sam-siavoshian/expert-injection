"""Light collection: a DRC(3,3) checkpoint plays levels greedily; store boards, actions, pushes, solved (no hidden states)."""
import sys, time, pickle, os
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import drc
torch.set_num_threads(1)
ck, lv, lo, hi, out, cap = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6])
t0 = time.time()
net = drc.DRC(drc.load_params(ck, f"{P}/pylib"))
W = drc.load_levels(lv)[lo:hi].copy(); B = len(W)
carry = net.init(B); done = np.zeros(B, bool)
rec = dict(worlds=[[] for _ in range(B)], actions=[[] for _ in range(B)], pushes=[[] for _ in range(B)], lo=lo, hi=hi, level_file=lv, ck=ck)
for t in range(cap):
    act = np.where(~done)[0]
    if len(act) == 0: break
    sub = [(c[act], h[act]) for c, h in carry]
    sub, logits, value, z = net.step(sub, drc.render(W[act]))
    for d in range(3):
        carry[d][0][act] = sub[d][0]; carry[d][1][act] = sub[d][1]
    a = logits.argmax(1).numpy()
    for i, b in enumerate(act):
        rec["worlds"][b].append(W[b].copy()); rec["actions"][b].append(int(a[i]))
        p = drc.step_env(W[b], int(a[i]))
        if p is not None: rec["pushes"][b].append((t, p[0], p[1], int(a[i])))
        if drc.solved(W[b]): done[b] = True
rec["worlds"] = [np.array(w, dtype=np.int8) for w in rec["worlds"]]
rec["solved"] = done
pickle.dump(rec, open(out, "wb"))
print(f"{os.path.basename(ck)} {os.path.basename(lv)}[{lo}:{hi}] solved {done.mean():.3f} steps {sum(len(a) for a in rec['actions'])} time {time.time()-t0:.0f}s", flush=True)

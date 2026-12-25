import sys, time
import numpy as np, torch
sys.path.insert(0, sys.argv[1])
import drc
torch.set_num_threads(1)
pylib, ck, lv, n, cap = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
net = drc.DRC(drc.load_params(ck, pylib))
W = drc.load_levels(lv)[:n].copy()
B = len(W)
carry = net.init(B)
done = np.zeros(B, bool); steps = np.zeros(B, int)
t0 = time.time(); tot = 0
for t in range(cap):
    act = np.where(~done)[0]
    if len(act) == 0: break
    sub = [(c[act], h[act]) for c, h in carry]
    sub, logits, value, z = net.step(sub, drc.render(W[act]))
    for d in range(3):
        carry[d][0][act] = sub[d][0]; carry[d][1][act] = sub[d][1]
    a = logits.argmax(1).numpy()
    for i, b in enumerate(act):
        drc.step_env(W[b], int(a[i])); steps[b] += 1
        if drc.solved(W[b]): done[b] = True
    tot += len(act)
    if time.time() - t0 > 95: break
print(f"levels {B} solved {done.mean():.3f} mean steps (solved) {steps[done].mean():.1f} agent-steps {tot} rate {tot/(time.time()-t0):.0f}/s value0 {float(value.mean()):.2f}")

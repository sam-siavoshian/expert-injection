"""Plan write on FRESH levels with strength fixed in advance, against output-side controls (weak mask, scripted prefixes).
Instance: at t=0 seeds A and B both solve the level and first push a given box in different directions; request B's direction from A."""
import sys, time, pickle, os, json
from collections import deque
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import drc
from sklearn.linear_model import LogisticRegression
torch.set_num_threads(1)
S, conds, tag = sys.argv[1], sys.argv[2].split(","), sys.argv[3]
CAP = 100
t0 = time.time()
net = drc.DRC(drc.load_params(f"{P}/ckpt/A_model", f"{P}/pylib"))
d = np.load(f"{S}/out/box.npz")
CI = np.r_[0:32, 64:96, 128:160]
Xc = d["fa"][:, CI].astype(np.float32); lab = d["lab"]
rng = np.random.default_rng(0)
tr = rng.choice(len(lab), 30000, replace=False)   # all 600 old levels: disjoint from the fresh test levels
mu, sd = Xc[tr].mean(0), Xc[tr].std(0) + 1e-6
m = LogisticRegression(C=0.5, max_iter=200).fit((Xc[tr] - mu) / sd, lab[tr])
coef = m.coef_.astype(np.float32)

def first_pushes(rec, b):
    W0 = rec["worlds"][b][0]; out = {}
    ys, xs = np.where((W0 == drc.BOX) | (W0 == drc.BOXT))
    for y, x in zip(ys, xs):
        out[(int(y), int(x))] = (4, -1)
        for (tp, py, px, a) in rec["pushes"][b]:
            if (py, px) == (y, x): out[(int(y), int(x))] = (a, tp); break
    return out

inst = []  # (W0, y, x, dA, dB, B-prefix actions)
nlev = nboth = 0
for fa, fb in (("A_000b", "B_000b"), ("A_001", "B_001")):
    A = pickle.load(open(f"{P}/out/{fa}.pkl", "rb")); Bo = pickle.load(open(f"{P}/out/{fb}.pkl", "rb"))
    for b in range(len(A["worlds"])):
        nlev += 1
        if not (A["solved"][b] and Bo["solved"][b]): continue
        nboth += 1
        pa, pb = first_pushes(A, b), first_pushes(Bo, b)
        for k in pa:
            dA, dB = pa[k][0], pb[k][0]
            if dA < 4 and dB < 4 and dA != dB:
                inst.append((A["worlds"][b][0].copy(), k[0], k[1], dA, dB, list(Bo["actions"][b][:pb[k][1] + 1])))
N = len(inst)
print(f"fresh levels {nlev} both-solved {nboth} instances {N}", flush=True)

def bfs_prefix(W0, y, x, dB):
    """Shortest walk (no pushes) to the square behind the box, then the push. None if not reachable or push not legal at t=0."""
    dx, dy = drc.DXY[dB]
    gy, gx = y - dy, x - dx; ty, tx = y + dy, x + dx
    free = lambda yy, xx: 0 <= yy < 10 and 0 <= xx < 10 and W0[yy, xx] in (drc.EMPTY, drc.TARGET, drc.PLAYER, drc.PLAYERT)
    if not (free(gy, gx) and free(ty, tx)): return None
    ys, xs = np.where((W0 == drc.PLAYER) | (W0 == drc.PLAYERT)); s = (int(ys[0]), int(xs[0]))
    prev = {s: None}; q = deque([s])
    while q:
        cur = q.popleft()
        if cur == (gy, gx): break
        for a, (ddx, ddy) in enumerate(drc.DXY):
            nx = (cur[0] + ddy, cur[1] + ddx)
            if nx not in prev and free(*nx): prev[nx] = (cur, a); q.append(nx)
    if (gy, gx) not in prev: return None
    path = []; cur = (gy, gx)
    while prev[cur] is not None: cur, a = prev[cur][0], prev[cur][1]; path.append(a)
    return path[::-1] + [dB]

bfs = [bfs_prefix(W0, y, x, dB) for (W0, y, x, dA, dB, pre) in inst]
print("BFS (walk without pushing) feasible at t=0:", sum(p is not None for p in bfs), "/", N, flush=True)

def run(cond, beta):
    W = np.stack([i[0] for i in inst]).copy(); carry = net.init(N)
    pos = [(i[1], i[2]) for i in inst]
    first = [None] * N; done = np.zeros(N, bool); steps = np.zeros(N, int)
    g = torch.Generator().manual_seed(0)
    deltas, forced = [], []
    for j, (W0, y, x, dA, dB, pre) in enumerate(inst):
        v = coef[dB] - coef[dA]
        if cond == "rand": v = torch.randn(96, generator=g).numpy()
        deltas.append(torch.tensor(beta * sd * v / np.linalg.norm(v), dtype=torch.float32))
        f = []
        if cond == "prefixB": f = pre
        elif cond == "bfs": f = bfs[j] or []
        elif cond == "bfs_else_prefixB": f = bfs[j] or pre
        forced.append(f)
    for t in range(CAP):
        act = np.where(~done)[0]
        if len(act) == 0: break
        if cond in ("write", "rand"):
            for b in act:
                if first[b] is None:
                    y, x = pos[b]
                    for k in range(3): carry[k][0][b, :, y, x] += deltas[b][32 * k:32 * k + 32]
        sub = [(c[act], h[act]) for c, h in carry]
        sub, logits, value, z = net.step(sub, drc.render(W[act]))
        for k in range(3): carry[k][0][act] = sub[k][0]; carry[k][1][act] = sub[k][1]
        lg = logits.numpy().copy()
        for i, b in enumerate(act):
            if cond == "mask" and first[b] is None:
                for a in range(4):
                    w2 = W[b].copy(); p = drc.step_env(w2, a)
                    if p == pos[b] and a != inst[b][4]: lg[i, a] = -1e9
            a = forced[b][t] if t < len(forced[b]) else int(lg[i].argmax())
            p = drc.step_env(W[b], a); steps[b] += 1
            if p is not None and first[b] is None and p == pos[b]: first[b] = a
            if drc.solved(W[b]): done[b] = True
    want = np.array([first[b] == inst[b][4] for b in range(N)]); orig = np.array([first[b] == inst[b][3] for b in range(N)])
    both = want & done
    bs = np.random.default_rng(1).choice(N, (2000, N)); lo, hi = np.percentile(both[bs].mean(1), [2.5, 97.5])
    r = dict(cond=cond, beta=beta, n=N, requested=float(want.mean()), original=float(orig.mean()), solved=float(done.mean()), req_and_solved=float(both.mean()),
             ci=[float(lo), float(hi)], mean_steps_when_both=float(steps[both].mean()) if both.any() else None, sec=time.time() - t0)
    print(json.dumps(r), flush=True)
    np.save(f"{P}/out/write2_{tag}_{cond}_{beta}.npy", np.stack([want, done]))
    return r

out = [run(c.split(":")[0], float(c.split(":")[1])) for c in conds]
json.dump(out, open(f"{P}/out/write2_{tag}.json", "w"), indent=1)

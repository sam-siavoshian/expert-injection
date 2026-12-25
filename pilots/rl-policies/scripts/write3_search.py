"""Output-side control without another agent: breadth-first search over Sokoban states for the shortest action prefix after which the
requested push is the FIRST push of the requested box (other boxes may be pushed on the way), then hand control back to frozen seed A."""
import sys, time, pickle, os, json
from collections import deque
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import drc
torch.set_num_threads(1)
CAP, NODES = 100, int(sys.argv[1])
t0 = time.time()
net = drc.DRC(drc.load_params(f"{P}/ckpt/A_model", f"{P}/pylib"))

def first_pushes(rec, b):
    W0 = rec["worlds"][b][0]; out = {}
    ys, xs = np.where((W0 == drc.BOX) | (W0 == drc.BOXT))
    for y, x in zip(ys, xs):
        out[(int(y), int(x))] = (4, -1)
        for (tp, py, px, a) in rec["pushes"][b]:
            if (py, px) == (y, x): out[(int(y), int(x))] = (a, tp); break
    return out
inst = []
for fa, fb in (("A_000b", "B_000b"), ("A_001", "B_001")):
    A = pickle.load(open(f"{P}/out/{fa}.pkl", "rb")); Bo = pickle.load(open(f"{P}/out/{fb}.pkl", "rb"))
    for b in range(len(A["worlds"])):
        if not (A["solved"][b] and Bo["solved"][b]): continue
        pa, pb = first_pushes(A, b), first_pushes(Bo, b)
        for k in pa:
            dA, dB = pa[k][0], pb[k][0]
            if dA < 4 and dB < 4 and dA != dB:
                inst.append((A["worlds"][b][0].copy(), k[0], k[1], dA, dB, len(Bo["actions"][b][:pb[k][1] + 1])))
N = len(inst)

def search(W0, y, x, dB):
    wall = (W0 == drc.WALL)
    ys, xs = np.where((W0 == drc.PLAYER) | (W0 == drc.PLAYERT)); p0 = (int(ys[0]), int(xs[0]))
    by, bx = np.where((W0 == drc.BOX) | (W0 == drc.BOXT)); boxes0 = frozenset(zip(by.tolist(), bx.tolist()))
    s0 = (p0, boxes0); prev = {s0: None}; q = deque([s0]); n = 0
    while q:
        s = q.popleft(); (py, px), boxes = s; n += 1
        if n > NODES: return None
        for a, (dx, dy) in enumerate(drc.DXY):
            ny, nx = py + dy, px + dx
            if not (0 <= ny < 10 and 0 <= nx < 10) or wall[ny, nx]: continue
            nb = boxes
            if (ny, nx) in boxes:
                ty, tx = ny + dy, nx + dx
                if not (0 <= ty < 10 and 0 <= tx < 10) or wall[ty, tx] or (ty, tx) in boxes: continue
                if (ny, nx) == (y, x):
                    if a != dB: continue          # the requested box may only be pushed in the requested direction
                    path = [a]; cur = s
                    while prev[cur] is not None: cur, aa = prev[cur]; path.append(aa)
                    return path[::-1]
                nb = (boxes - {(ny, nx)}) | {(ty, tx)}
            s2 = ((ny, nx), nb)
            if s2 not in prev: prev[s2] = (s, a); q.append(s2)
    return None

paths = []
for (W0, y, x, dA, dB, lb) in inst:
    paths.append(search(W0, y, x, dB))
found = np.array([p is not None for p in paths])
print(f"instances {N} search found prefix {found.sum()} | mean prefix length {np.mean([len(p) for p in paths if p]):.1f} (seed B's own prefix: {np.mean([i[5] for i in inst]):.1f}) | {time.time()-t0:.0f}s", flush=True)
W = np.stack([i[0] for i in inst]).copy(); carry = net.init(N)
first = [None] * N; done = np.zeros(N, bool)
for t in range(CAP):
    act = np.where(~done)[0]
    if len(act) == 0: break
    sub = [(c[act], h[act]) for c, h in carry]
    sub, logits, value, z = net.step(sub, drc.render(W[act]))
    for k in range(3): carry[k][0][act] = sub[k][0]; carry[k][1][act] = sub[k][1]
    am = logits.argmax(1).numpy()
    for i, b in enumerate(act):
        f = paths[b] or []
        a = f[t] if t < len(f) else int(am[i])
        p = drc.step_env(W[b], a)
        if p is not None and first[b] is None and p == (inst[b][1], inst[b][2]): first[b] = a
        if drc.solved(W[b]): done[b] = True
want = np.array([first[b] == inst[b][4] for b in range(N)]); both = want & done
bs = np.random.default_rng(1).choice(N, (2000, N)); lo, hi = np.percentile(both[bs].mean(1), [2.5, 97.5])
r = dict(cond="search_prefix", n=N, found=float(found.mean()), requested=float(want.mean()), solved=float(done.mean()), req_and_solved=float(both.mean()), ci=[float(lo), float(hi)], sec=time.time() - t0)
print(json.dumps(r), flush=True)
np.save(f"{P}/out/write2_search_prefix.npy", np.stack([want, done]))
json.dump(r, open(f"{P}/out/write3_search.json", "w"))

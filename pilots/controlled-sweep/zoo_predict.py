"""HEAD-FREE predictions for the zoo. Opens only *.hidden.npz (never *.logits.npz). usage: zoo_predict.py CHUNK NCHUNK"""
import sys, json, glob, os, time, numpy as np
sys.path.insert(0, '/home/user/expert-injection/pilots/controlled-sweep'); from common import *
ci, nc = int(sys.argv[1]), int(sys.argv[2]); OUT = '/home/user/expert-injection/pilots/controlled-sweep/out/'
C = '/home/user/expert-injection/pilots/census/out/'
pool = json.load(open(C + 'pool.json')); meta = json.load(open(C + 'model_meta.json'))   # K comes from the hub config (n_labels), not from logits
OFF = {'emotion': 0, 'irony': 1100, 'offensive': 2200, 'agnews': 3300, 'length': 0}
Cs = (0.01, 0.1, 1.0); R = 3; NFIT = 600
files = sorted(glob.glob(OUT + 'zoo/*.hidden.npz'))[ci::nc]; res = []; TAG = str(ci)
if len(sys.argv) > 3: files = [f for f in glob.glob(OUT + 'zoo/*.hidden.npz') if sys.argv[3] in f]; TAG = sys.argv[3]
for f in files:
    name = os.path.basename(f)[:-len('.hidden.npz')]; t0 = time.time(); d = np.load(f)
    if name == 'BASE':
        H = d['cls6'].astype(np.float64); K = None
    else: H = d['feed'].astype(np.float64); K = meta[name.replace('__', '/')]['n_labels']
    Gpool = Geo(H) if K else None
    for cn in OFF:
        y = np.array(pool[cn]['y']); X = H[OFF[cn]:OFF[cn] + 1100]
        for r in range(R):
            p = np.random.RandomState(r).permutation(1100); a, b = p[:NFIT], p[NFIT:]; ya, yb = y[a], y[b]
            row = dict(model=name, K=K, concept=cn, resample=r, chance=chance(yb), hidden=lin(X[a], ya, X[b], yb, Cs))
            if K:
                m = K - 1; G, Gs = Geo(X[a]), Geo(X[a], std=True); mm = min(m, G.rank)
                row.update(m=m, m_used=mm, d_rank=G.rank, pr=G.pr, var_top=float((G.S[:m]**2).sum() / (G.S**2).sum()),
                           T_raw=lin(G.top(X[a], mm), ya, G.top(X[b], mm), yb, Cs), T_std=lin(Gs.top(X[a], min(m, Gs.rank)), ya, Gs.top(X[b], min(m, Gs.rank)), yb, Cs),
                           T_raw_pool=lin(Gpool.top(X[a], min(m, Gpool.rank)), ya, Gpool.top(X[b], min(m, Gpool.rank)), yb, Cs))
                ha, hb = G.white(X[a]), G.white(X[b]); row['sketch_white'] = float(np.mean([lin(ha @ Q, ya, hb @ Q, yb, Cs) for Q in (np.random.RandomState(100 + i).randn(ha.shape[1], mm) for i in range(2))]))
                if r == 0: row['T_raw_curve'] = {q: lin(G.top(X[a], q), ya, G.top(X[b], q), yb, Cs) for q in (1, 2, 4, 8, 16, 32, 64, 128)}
            res.append(row)
        print(name, cn, 'K', K, {k: round(float(np.mean([x[k] for x in res[-R:]])), 3) for k in ('hidden', 'T_raw', 'T_std', 'T_raw_pool', 'sketch_white') if k in res[-1]}, '%.0fs' % (time.time() - t0), flush=True)
json.dump(res, open(OUT + f'zoo_pred_chunk{TAG}.json', 'w'))
print('chunk done', flush=True)

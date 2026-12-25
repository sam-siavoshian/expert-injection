"""Reads the logits AFTER out/zoo_predictions.json is frozen. Observed logit reads + diagnostics that need the head. usage: zoo_read.py CHUNK NCHUNK"""
import sys, json, glob, os, time, numpy as np
sys.path.insert(0, '/home/user/expert-injection/pilots/controlled-sweep'); from common import *
ci, nc = int(sys.argv[1]), int(sys.argv[2]); OUT = '/home/user/expert-injection/pilots/controlled-sweep/out/'
assert os.path.exists(OUT + 'zoo_predictions.json'), 'freeze predictions first'
C = '/home/user/expert-injection/pilots/census/out/'; pool = json.load(open(C + 'pool.json'))
OFF = {'emotion': 0, 'irony': 1100, 'offensive': 2200, 'agnews': 3300, 'length': 0}; Cs = (0.01, 0.1, 1.0); R = 3; NFIT = 600
cen = np.load(C + 'logits_all_models.npz'); res = []
for f in sorted(glob.glob(OUT + 'zoo/*.logits.npz'))[ci::nc]:
    name = os.path.basename(f)[:-len('.logits.npz')]; d = np.load(f); Z, W = d['logits'].astype(np.float64), d['W'].astype(np.float64); K = Z.shape[1]
    H = np.load(f.replace('.logits.', '.hidden.'))['feed'].astype(np.float64)
    rid = name.replace('__', '/'); xc = float(np.abs(cen[rid].astype(np.float64) - Z).max()) if rid in cen.files else None
    sW = np.linalg.svd(W - W.mean(0), compute_uv=False); rankW = int((sW > 1e-6 * sW[0]).sum())
    for cn in OFF:
        y = np.array(pool[cn]['y']); X = H[OFF[cn]:OFF[cn] + 1100]; Zc = Z[OFF[cn]:OFF[cn] + 1100]
        for r in range(R):
            p = np.random.RandomState(r).permutation(1100); a, b = p[:NFIT], p[NFIT:]; ya, yb = y[a], y[b]
            row = dict(model=name, K=K, concept=cn, resample=r, logits=lin(Zc[a], ya, Zc[b], yb, Cs), rankW=rankW, census_logit_maxabs_diff=xc)
            if r == 0:
                G = Geo(X[a]); m = min(K - 1, G.rank)
                row.update(logits_mlp=mlp(Zc[a], ya, Zc[b], yb), overlap_raw=G.overlap(W, m), overlap_std=Geo(X[a], std=True).overlap(W, m), var_in_head=G.var_in_head(W, X[a]),
                           kernelW=lin(G.kernel(X[a], W), ya, G.kernel(X[b], W), yb, Cs),
                           rowW=lin(X[a] @ G.headQ(W), ya, X[b] @ G.headQ(W), yb, Cs))  # reader of the hidden layer projected on row(W): must equal the logit read up to the regulariser
            res.append(row)
        print(name, cn, 'K', K, 'logits %.3f' % np.mean([x['logits'] for x in res[-R:]]), {k: round(v, 3) for k, v in res[-R].items() if k in ('logits_mlp', 'overlap_raw', 'overlap_std', 'var_in_head', 'kernelW', 'rowW')}, flush=True)
json.dump(res, open(OUT + f'zoo_read_chunk{ci}.json', 'w')); print('chunk done', flush=True)

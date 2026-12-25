"""NON-BLIND add-ons (the proposer already looked at these): cached tweet RoBERTa (K=3) and moderation ViT (K=2). Same readers as the zoo."""
import sys, json, numpy as np
sys.path.insert(0, '/home/user/expert-injection/pilots/controlled-sweep'); from common import *
Cs = (0.01, 0.1, 1.0); res = []
def one(name, W, a_tr, y_tr, z_tr, a_te, y_te, z_te, concept, nmax=1500):
    idx = np.random.RandomState(0).permutation(len(y_tr))[:nmax]; a_tr, y_tr, z_tr = a_tr[idx].astype(np.float64), y_tr[idx].astype(int), z_tr[idx].astype(np.float64); a_te = a_te.astype(np.float64); y_te = y_te.astype(int)
    K = W.shape[0]; m = K - 1; G, Gs = Geo(a_tr), Geo(a_tr, std=True); ha, hb = G.white(a_tr), G.white(a_te)
    r = dict(model=name, K=K, concept=concept, n_fit=len(y_tr), n_test=len(y_te), chance=chance(y_te), hidden=lin(a_tr, y_tr, a_te, y_te, Cs), logits=lin(z_tr, y_tr, z_te, y_te, Cs), logits_mlp=mlp(z_tr, y_tr, z_te, y_te),
             T_raw=lin(G.top(a_tr, m), y_tr, G.top(a_te, m), y_te, Cs), T_std=lin(Gs.top(a_tr, m), y_tr, Gs.top(a_te, m), y_te, Cs),
             sketch_white=float(np.mean([lin(ha @ Q, y_tr, hb @ Q, y_te, Cs) for Q in (np.random.RandomState(100 + i).randn(ha.shape[1], m) for i in range(4))])),
             overlap_raw=G.overlap(W.astype(np.float64), m), var_in_head=G.var_in_head(W.astype(np.float64), a_tr), d_rank=G.rank, pr=G.pr)
    res.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
d = np.load('/home/user/expert-injection/data/tweets.npz')
for t in ('emotion', 'irony', 'offensive'): one('tweet-RoBERTa', d['W'], d[t + '_train_a'], d[t + '_train_y'], d[t + '_train_z'], d[t + '_test_a'], d[t + '_test_y'], d[t + '_test_z'], t)
d = np.load('/home/user/expert-injection/cache/image_feats.npz')
for t in ('imagenette', 'pets', 'dtd'): one('moderation-ViT', d['W'], d[t + '_train_a'], d[t + '_train_y'], d[t + '_train_z'], d[t + '_test_a'], d[t + '_test_y'], d[t + '_test_z'], t)
json.dump(res, open('/home/user/expert-injection/pilots/controlled-sweep/out/addons.json', 'w'), indent=1)

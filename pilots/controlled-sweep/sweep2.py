"""Controlled sweep pilot: EuroSAT 32px small CNN, random K-way coarsening of the 10 classes.
inits: scratch | trunk pretrained 10-way on a DISJOINT split, fresh head, fine-tuned to K (snapshots at 2 and 6 epochs).
usage: sweep2.py SEED OUT.jsonl"""
import sys, json, time, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, '/home/user/expert-injection/pilots/controlled-sweep'); from common import *
torch.set_num_threads(1)
seed = int(sys.argv[1]); out = sys.argv[2]; EP = int(sys.argv[3]) if len(sys.argv) > 3 else 6; NTR = int(sys.argv[4]) if len(sys.argv) > 4 else 6000
t0 = time.time(); torch.manual_seed(seed)
d = np.load('/home/user/expert-injection/data/eurosat/eurosat.npz')
def prep(x): return F.avg_pool2d(torch.from_numpy(x).permute(0, 3, 1, 2).float() / 127.5 - 1, 2)
perm = np.random.RandomState(1000 + seed).permutation(len(d['y_train'])); ipre, itr = np.sort(perm[:NTR]), np.sort(perm[NTR:2 * NTR])
Xpre, ypre = prep(d['x_train'][ipre]), d['y_train'][ipre]; Xtr, ytr = prep(d['x_train'][itr]), d['y_train'][itr]
ia = np.sort(np.random.RandomState(7).permutation(5400)[:1000]); ib = np.sort(np.random.RandomState(8).permutation(5400)[:2000])
Xa, ya = prep(d['x_validation'][ia]), d['y_validation'][ia].astype(int); Xb, yb = prep(d['x_test'][ib]), d['y_test'][ib].astype(int)
ba, bb = Xa.mean((1, 2, 3)).numpy(), Xb.mean((1, 2, 3)).numpy(); th = np.quantile(ba, [1 / 3, 2 / 3]); bra, brb = np.digitize(ba, th), np.digitize(bb, th)
CON = {'fine': (ya, yb), 'bright': (bra, brb)}
class Net(nn.Module):
    def __init__(s, k, h=128):
        super().__init__(); s.c1, s.c2, s.c3 = nn.Conv2d(3, 24, 3, padding=1), nn.Conv2d(24, 48, 3, padding=1), nn.Conv2d(48, 96, 3, padding=1); s.fc = nn.Linear(96 * 16, h); s.head = nn.Linear(h, k)
    def feat(s, x):
        for c in (s.c1, s.c2, s.c3): x = F.max_pool2d(F.relu(c(x)), 2)
        return F.relu(s.fc(x.flatten(1)))
    def forward(s, x): return s.head(s.feat(x))
def train(net, X, y, epochs, onecycle=True, lr=5e-4, opt=None):
    net.train(); y = torch.from_numpy(np.asarray(y)).long(); steps = epochs * ((len(X) + 63) // 64)
    if opt is None: opt = torch.optim.AdamW(net.parameters(), 2e-3 if onecycle else lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps) if onecycle else None
    for ep in range(epochs):
        p = torch.randperm(len(X))
        for i in range(0, len(X), 64):
            idx = p[i:i + 64]; opt.zero_grad(); F.cross_entropy(net(X[idx]), y[idx]).backward(); opt.step()
            if sch: sch.step()
    net.eval(); return opt
def emit(r):
    r.update(seed=seed, t=round(time.time() - t0, 1)); open(out, 'a').write(json.dumps(r) + '\n'); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
import os
LITE = os.environ.get('LITE') == '1'   # second pass (run AFTER the first results were seen, exploratory): class-mean / LDA subspace of the expert's own task labels as the K-1-dim head-free predictor
def probe(net, tag, K, grp):
    with torch.no_grad(): fa, fb, za, zb = net.feat(Xa).numpy(), net.feat(Xb).numpy(), net(Xa).numpy(), net(Xb).numpy()
    W = net.head.weight.detach().numpy().astype(np.float64); m = K - 1
    G, Gs = Geo(fa), Geo(fa, std=True)
    base = dict(init=tag, K=K, expert_acc=float((zb.argmax(1) == grp[yb]).mean()), d_rank=G.rank, pr=G.pr, pr_std=Gs.pr,
                overlap_raw=G.overlap(W, m), overlap_std=Gs.overlap(W, m), var_in_head=G.var_in_head(W, fa), var_top=float((G.S[:m]**2).sum() / (G.S**2).sum()))
    if LITE:
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
        ga = grp[ya]; M = np.stack([fa[ga == g].mean(0) for g in range(K)]); Qc = np.linalg.svd(M - M.mean(0), full_matrices=False)[2][:m].T
        l = LDA(solver='svd').fit(fa, ga); la, lb = l.transform(fa)[:, :m], l.transform(fb)[:, :m]; ta, tb = G.top(fa, m), G.top(fb, m)
        for cn, (ca, cb) in CON.items():
            emit(dict(base, concept=cn, chance=chance(cb), hidden=lin(fa, ca, fb, cb), logits=lin(za, ca, zb, cb), T_raw=lin(ta, ca, tb, cb), T_cm=lin(fa @ Qc, ca, fb @ Qc, cb), T_lda=lin(la, ca, lb, cb)))
        if K < 10:
            acc = {k: [] for k in ('hidden', 'logits', 'T_raw', 'T_cm', 'T_lda', 'chance')}
            for g in range(K):
                cls = np.where(grp == g)[0]
                if len(cls) < 2: continue
                ma, mb = np.isin(ya, cls), np.isin(yb, cls)
                for k, (A, B) in dict(hidden=(fa, fb), logits=(za, zb), T_raw=(ta, tb), T_cm=(fa @ Qc, fb @ Qc), T_lda=(la, lb)).items(): acc[k].append(lin(A[ma], ya[ma], B[mb], yb[mb]))
                acc['chance'].append(chance(yb[mb]))
            emit(dict(base, concept='within', **{k: float(np.mean(v)) for k, v in acc.items()}))
        return
    ha, hb = G.white(fa), G.white(fb)
    for cn, (ca, cb) in CON.items():
        r = dict(base, concept=cn, chance=chance(cb))
        r['hidden'] = lin(fa, ca, fb, cb); r['logits'] = lin(za, ca, zb, cb); r['logits_mlp'] = mlp(za, ca, zb, cb)
        r['T_raw'] = lin(G.top(fa, m), ca, G.top(fb, m), cb); r['T_std'] = lin(Gs.top(fa, m), ca, Gs.top(fb, m), cb)
        r['T_raw_curve'] = {mm: lin(G.top(fa, mm), ca, G.top(fb, mm), cb) for mm in (1, 2, 4, 9, 16, 32)}
        r['sketch_white'] = float(np.mean(sketch(ha, ca, hb, cb, m))); r['kernelW'] = lin(G.kernel(fa, W), ca, G.kernel(fb, W), cb)
        if cn == 'fine' and K < 10:  # within-coarse-group reading of the fine class = the strictly off-task part
            acc = {k: [] for k in ('hidden', 'logits', 'T_raw', 'chance')}
            for g in range(K):
                cls = np.where(grp == g)[0]
                if len(cls) < 2: continue
                ma, mb = np.isin(ya, cls), np.isin(yb, cls)
                acc['hidden'].append(lin(fa[ma], ya[ma], fb[mb], yb[mb])); acc['logits'].append(lin(za[ma], ya[ma], zb[mb], yb[mb]))
                acc['T_raw'].append(lin(G.top(fa, m)[ma], ya[ma], G.top(fb, m)[mb], yb[mb])); acc['chance'].append(chance(yb[mb]))
            emit(dict(base, concept='within', chance=float(np.mean(acc['chance'])), hidden=float(np.mean(acc['hidden'])), logits=float(np.mean(acc['logits'])), T_raw=float(np.mean(acc['T_raw']))))
        emit(r)
# ---- controls that do not depend on K
torch.manual_seed(seed + 99); un = Net(10).eval()
CTRL = [] if LITE else list(CON.items())
with torch.no_grad(): ua, ub = un.feat(Xa).numpy(), un.feat(Xb).numpy()
for cn, (ca, cb) in CTRL:
    r = dict(init='control', K=0, concept=cn, chance=chance(cb), untrained_hidden=lin(ua, ca, ub, cb))
    Gu = Geo(ua); r['untrained_T'] = {mm: lin(Gu.top(ua, mm), ca, Gu.top(ub, mm), cb) for mm in (1, 2, 4, 9)}
    Gp = Geo(Xa.flatten(1).numpy()); r['pixel_lr_pca128'] = lin(Gp.top(Xa.flatten(1).numpy(), 128), ca, Gp.top(Xb.flatten(1).numpy(), 128), cb)
    best = 0
    for lr_seed in range(1):  # input reader: same CNN trained from scratch on the 1000 reader labels (12 epochs, untuned)
        torch.manual_seed(seed * 10 + lr_seed); rn = Net(len(set(ca.tolist()))); train(rn, Xa, ca, 12)
        with torch.no_grad(): best = max(best, float((rn(Xb).argmax(1).numpy() == cb).mean()))
    r['input_cnn_n1000'] = best; emit(r)
# ---- pretrained trunk (10-way on the disjoint split); it is also a K=10 expert trained on other images
torch.manual_seed(seed + 1); pre = Net(10); train(pre, Xpre, ypre, EP); probe(pre, 'pre10', 10, np.arange(10))
for K in (2, 3, 5, 10):
    grp = np.arange(10) % K; np.random.RandomState(seed * 100 + K).shuffle(grp)
    torch.manual_seed(seed * 7 + K); net = Net(K); train(net, Xtr, grp[ytr], EP); probe(net, 'scratch', K, grp)
    torch.manual_seed(seed * 7 + K + 50); ft = Net(K); sd = {k: v for k, v in pre.state_dict().items() if not k.startswith('head')}; ft.load_state_dict(sd, strict=False)
    opt = train(ft, Xtr, grp[ytr], 2, onecycle=False); probe(ft, 'ft2', K, grp)
    train(ft, Xtr, grp[ytr], EP - 2, onecycle=False, opt=opt); probe(ft, 'ft6', K, grp)
print('done', time.time() - t0)

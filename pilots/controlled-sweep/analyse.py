import json, glob, sys, numpy as np
from collections import defaultdict
OUT = '/home/user/expert-injection/pilots/controlled-sweep/out/'; rng = np.random.RandomState(0)
def logk_fit(pts, groupkey):
    """B3: retention r = clip(a_concept + b log K), fitted leaving the whole group (seed / model) out."""
    cons = sorted({p['concept'] for p in pts})
    def feats(p): return [float(p['concept'] == c) for c in cons] + [np.log(p['K'])]
    for p in pts:
        tr = [q for q in pts if q[groupkey] != p[groupkey] and q['hidden'] - q['chance'] > 0.05]
        A = np.array([feats(q) for q in tr]); r = np.array([(q['logits'] - q['chance']) / (q['hidden'] - q['chance']) for q in tr])
        w = np.linalg.lstsq(A, r, rcond=None)[0]; rh = float(np.clip(np.array(feats(p)) @ w, 0, 1.2)); p['B3_logK'] = p['chance'] + rh * (p['hidden'] - p['chance'])
def report(name, pts, groupkey, preds):
    if not pts: print(name, 'no points'); return {}
    logk_fit(pts, groupkey)
    for p in pts: p['B0_hidden'] = p['hidden']; p['B1_chance'] = p['chance']
    inf = [p for p in pts if p['logits'] > p['chance'] + 0.05 and p['logits'] < p['hidden'] - 0.05]
    out = {}
    for label, S in (('all', pts), ('informative', inf)):
        if not S: print(f'{name} [{label}] n=0'); continue
        o = np.array([p['logits'] for p in S]); line = f'{name} [{label}] n={len(S)} gain(hidden-logits) mean {100*np.mean([p["hidden"]-p["logits"] for p in S]):.1f}'
        E = {k: 100 * np.abs(np.array([p[k] for p in S]) - o) for k in preds if all(k in p for p in S)}
        for k, e in E.items(): line += f' | MAE {k} {e.mean():.1f}'
        print(line); res = {k: float(e.mean()) for k, e in E.items()}
        sd = 100 * (o - np.array([p['T_raw'] for p in S])); res['signed_logits_minus_T'] = float(sd.mean()); res['n_logits_above_T'] = int((sd > 0).sum()); res['n'] = len(S); res['max_abs_err_T'] = float(np.abs(sd).max())
        idx = rng.randint(0, len(S), (4000, len(S)))
        for k in E:
            if k == 'T_raw': continue
            dd = (E['T_raw'] - E[k])[idx].mean(1); res['dMAE_T_minus_' + k] = [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]
        bt = E['T_raw'][idx].mean(1); res['MAE_T_ci'] = [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))]
        print(f'    T_raw MAE 95% CI {res["MAE_T_ci"][0]:.1f}..{res["MAE_T_ci"][1]:.1f}; signed (logits - T_raw) mean {sd.mean():+.1f}, logits above T in {res["n_logits_above_T"]}/{len(S)}, max |err| {res["max_abs_err_T"]:.1f}; '
              + '; '.join(f'MAE(T)-MAE({k[13:]}) CI [{v[0]:+.1f},{v[1]:+.1f}]' for k, v in res.items() if k.startswith('dMAE')))
        if all('T_std' in p for p in S): res['mean_abs_Traw_minus_Tstd'] = float(100 * np.mean([abs(p['T_raw'] - p['T_std']) for p in S])); print(f'    scaling control: mean |T_raw - T_std| = {res["mean_abs_Traw_minus_Tstd"]:.1f}')
        out[label] = res
    return out
summary = {}
# ---------------- sweep
rows = [json.loads(l) for l in open(OUT + 'sweep.jsonl')] if glob.glob(OUT + 'sweep.jsonl') else []
ctrl = [r for r in rows if r['init'] == 'control']; rows = [r for r in rows if r['init'] != 'control']
print('=== SWEEP: seeds', sorted({r['seed'] for r in rows}), 'rows', len(rows))
for cn in ('fine', 'bright'):
    c = [r for r in ctrl if r['concept'] == cn]
    if c: print(f'controls [{cn}] chance {100*np.mean([r["chance"] for r in c]):.1f} untrained-copy hidden {100*np.mean([r["untrained_hidden"] for r in c]):.1f} untrained top-m PCs ' + str({m: round(100*np.mean([r["untrained_T"][m] for r in c]), 1) for m in c[0]["untrained_T"]}) + f' pixel-PCA128 LR {100*np.mean([r["pixel_lr_pca128"] for r in c]):.1f} input CNN n=1000 {100*np.mean([r["input_cnn_n1000"] for r in c]):.1f}')
keys = ('expert_acc', 'hidden', 'logits', 'logits_mlp', 'T_raw', 'T_std', 'sketch_white', 'kernelW', 'overlap_raw', 'overlap_std', 'var_in_head', 'var_top')
print('init K concept n | ' + ' '.join(keys))
tab = {}
for init in ('scratch', 'pre10', 'ft2', 'ft6'):
    for cn in ('fine', 'within', 'bright'):
        for K in (2, 3, 5, 10):
            S = [r for r in rows if r['init'] == init and r['K'] == K and r['concept'] == cn]
            if not S: continue
            mv = {k: float(np.mean([r[k] for r in S])) for k in keys if k in S[0]}; sdv = {k: float(np.std([r[k] for r in S])) for k in ('logits', 'T_raw') if k in S[0]}
            tab[f'{init}|{cn}|K{K}'] = dict(n=len(S), mean=mv, sd=sdv)
            print(f'{init:8s} K={K:2d} {cn:6s} n={len(S)} | ' + ' '.join(f'{k}={100*v:.1f}' if k not in ('overlap_raw', 'overlap_std', 'var_in_head', 'var_top') else f'{k}={v:.2f}' for k, v in mv.items()))
summary['sweep_table'] = tab; summary['sweep_controls'] = ctrl
P = ('T_raw', 'T_std', 'B0_hidden', 'B1_chance', 'sketch_white', 'B3_logK')
for fam, inits in (('S scratch', ('scratch',)), ('F fine-tuned (ft2+ft6)', ('ft2', 'ft6')), ('F ft2', ('ft2',)), ('F ft6', ('ft6',))):
    for cons in (('fine', 'bright'), ('fine',), ('within',)):
        pts = [dict(r) for r in rows if r['init'] in inits and r['concept'] in cons and r['K'] < 10 + (cons != ('within',))]
        summary[f'sweep {fam} {"+".join(cons)}'] = report(f'SWEEP {fam} concepts={"+".join(cons)}', pts, 'seed', P)
# ---------------- zoo
pf = sorted(glob.glob(OUT + 'zoo_pred_chunk*.json')); rf = sorted(glob.glob(OUT + 'zoo_read_chunk*.json'))
if pf and rf:
    pr = [x for f in pf for x in json.load(open(f))]; rd = [x for f in rf for x in json.load(open(f))]
    def agg(L):
        g = defaultdict(list)
        for x in L: g[(x['model'], x['concept'])].append(x)
        o = {}
        for k, v in g.items():
            o[k] = {q: float(np.mean([x[q] for x in v if q in x and x[q] is not None])) for q in set().union(*[set(x) for x in v]) if isinstance(v[0].get(q, next((x[q] for x in v if q in x), None)), (int, float)) and not isinstance(v[0].get(q), bool)}
            for x in v:
                if 'T_raw_curve' in x: o[k]['curve'] = x['T_raw_curve']
        return o
    A, B = agg(pr), agg(rd); base = {k[1]: v['hidden'] for k, v in A.items() if k[0] == 'BASE'}
    pts = []
    print('=== ZOO (blind): model K concept | chance hidden base logits logits_mlp T_raw T_std T_pool sketch rowW kernelW overlap_raw var_in_head rankW m_eff')
    for k in sorted(B, key=lambda k: (B[k]['K'], k)):
        a, b = A[k], B[k]; p = dict(model=k[0], concept=k[1], K=int(b['K']), base=base.get(k[1]), **{q: a[q] for q in ('chance', 'hidden', 'T_raw', 'T_std', 'T_raw_pool', 'sketch_white', 'd_rank', 'pr')}, **{q: b[q] for q in ('logits', 'logits_mlp', 'overlap_raw', 'overlap_std', 'var_in_head', 'kernelW', 'rowW', 'rankW')})
        cur = a.get('curve', {}); p['m_eff'] = next((int(m) for m in sorted(cur, key=int) if cur[m] >= p['logits'] - 0.005), None); p['xdiff'] = b.get('census_logit_maxabs_diff')
        pts.append(p)
        print(f'{k[0][:38]:38s} K={p["K"]:4d} {k[1]:9s} | {100*p["chance"]:.1f} {100*p["hidden"]:.1f} {100*p["base"]:.1f} {100*p["logits"]:.1f} {100*p["logits_mlp"]:.1f} {100*p["T_raw"]:.1f} {100*p["T_std"]:.1f} {100*p["T_raw_pool"]:.1f} {100*p["sketch_white"]:.1f} {100*p["rowW"]:.1f} {100*p["kernelW"]:.1f} {p["overlap_raw"]:.2f} {p["var_in_head"]:.3f} {int(p["rankW"])} {p["m_eff"]}')
    print('max |my logits - census pilot logits| over models:', max((p['xdiff'] or 0) for p in pts))
    Pz = ('T_raw', 'T_std', 'T_raw_pool', 'B0_hidden', 'B1_chance', 'sketch_white', 'B3_logK')
    summary['zoo all'] = report('ZOO all 12 models x 5 concepts', [dict(p) for p in pts], 'model', Pz)
    summary['zoo K<=30'] = report('ZOO K<=30', [dict(p) for p in pts if p['K'] <= 30], 'model', Pz)
    summary['zoo K<=9'] = report('ZOO K<=9', [dict(p) for p in pts if p['K'] <= 9], 'model', Pz)
    summary['zoo_points'] = pts
json.dump(summary, open(OUT + 'summary.json', 'w'), indent=1, default=str)

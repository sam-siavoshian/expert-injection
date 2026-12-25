"""Extras: (a) zoo noise floor and base-encoder control; (b) exploratory second pass: class-mean / LDA subspace predictors in the sweep."""
import json, numpy as np
OUT = '/home/user/expert-injection/pilots/controlled-sweep/out/'; rng = np.random.RandomState(0); res = {}
S = json.load(open(OUT + 'summary.json')); pts = S['zoo_points']
inf = [p for p in pts if p['logits'] > p['chance'] + 0.05 and p['logits'] < p['hidden'] - 0.05]
def mae(P, a, b): return float(100 * np.mean([abs(p[a] - p[b]) for p in P]))
print('ZOO n', len(pts), 'informative', len(inf), [(p['model'][:12], p['K'], p['concept'], round(100 * (p['logits'] - p['T_raw']), 1)) for p in inf])
print('ZOO floor: MAE(rowW reader vs logits reader; same information, different parametrisation) all %.1f informative %.1f' % (mae(pts, 'rowW', 'logits'), mae(inf, 'rowW', 'logits')))
print('ZOO logits MLP vs linear: mean diff all %.1f' % (100 * np.mean([p['logits_mlp'] - p['logits'] for p in pts])))
nb = sum(p['hidden'] > p['base'] + 0.02 for p in pts); nw = sum(p['hidden'] < p['base'] - 0.02 for p in pts)
print(f'ZOO base-encoder control: expert hidden > base DistilBERT CLS by >2 pts in {nb}/{len(pts)}; base > hidden by >2 pts in {nw}/{len(pts)}; mean hidden-base {100*np.mean([p["hidden"]-p["base"] for p in pts]):+.1f}')
cat = dict(at_chance=sum(p['logits'] <= p['chance'] + 0.05 for p in pts), near_hidden=sum(p['logits'] >= p['hidden'] - 0.05 and p['logits'] > p['chance'] + 0.05 for p in pts))
print('ZOO uninformative breakdown:', cat, '| mean overlap(row W, top K-1 PCs) for K<=30: %.2f' % np.mean([p['overlap_raw'] for p in pts if p['K'] <= 30]))
res['zoo'] = dict(n=len(pts), n_inf=len(inf), floor_all=mae(pts, 'rowW', 'logits'), floor_inf=mae(inf, 'rowW', 'logits'), hidden_gt_base=nb, base_gt_hidden=nw, **cat)
A = json.load(open(OUT + 'addons.json')); print('ADD-ONS (non-blind):', [(a['model'], a['concept'], 'hid %.1f log %.1f T %.1f Tstd %.1f sk %.1f' % tuple(100 * a[k] for k in ('hidden', 'logits', 'T_raw', 'T_std', 'sketch_white'))) for a in A])
# ---- second pass
try: rows = [json.loads(l) for l in open(OUT + 'sweep_cm.jsonl')]
except FileNotFoundError: rows = []
first = {(r['seed'], r['init'], r['K'], r['concept']): r for r in map(json.loads, open(OUT + 'sweep.jsonl')) if r['init'] != 'control'}
if rows:
    dd = [abs(r['logits'] - first[(r['seed'], r['init'], r['K'], r['concept'])]['logits']) for r in rows if (r['seed'], r['init'], r['K'], r['concept']) in first]
    print(f'SECOND PASS rows {len(rows)}; reproduction of first-pass logit reads: max |diff| {100*max(dd):.2f} points over {len(dd)} rows')
    for fam, inits in (('scratch', ('scratch',)), ('fine-tuned', ('ft2', 'ft6'))):
        for cons in (('fine', 'bright'), ('within',)):
            P = [r for r in rows if r['init'] in inits and r['concept'] in cons and (r['K'] < 10 or cons != ('within',))]
            for lab, Q in (('all', P), ('informative', [p for p in P if p['logits'] > p['chance'] + 0.05 and p['logits'] < p['hidden'] - 0.05])):
                if not Q: continue
                E = {k: 100 * np.abs(np.array([p[k] - p['logits'] for p in Q])) for k in ('T_raw', 'T_cm', 'T_lda')}; idx = rng.randint(0, len(Q), (4000, len(Q)))
                ci = {k: np.percentile(E[k][idx].mean(1), [2.5, 97.5]) for k in E}; dci = np.percentile((E['T_cm'] - E['T_raw'])[idx].mean(1), [2.5, 97.5])
                sg = 100 * np.mean([p['logits'] - p['T_cm'] for p in Q])
                print(f'  {fam:10s} {"+".join(cons):12s} [{lab}] n={len(Q)} ' + ' | '.join(f'MAE {k} {E[k].mean():.1f} [{ci[k][0]:.1f},{ci[k][1]:.1f}]' for k in E) + f' | MAE(T_cm)-MAE(T_raw) CI [{dci[0]:+.1f},{dci[1]:+.1f}] | signed logits-T_cm {sg:+.1f}')
                res[f'cm {fam} {"+".join(cons)} {lab}'] = dict(n=len(Q), **{k: float(E[k].mean()) for k in E}, **{k + '_ci': [float(x) for x in ci[k]] for k in E})
json.dump(res, open(OUT + 'summary2.json', 'w'), indent=1)

"""Gate experiment, step 3: choose readers on validation, score on test, paired bootstrap, verdict.  See REGISTERED.md."""
import os, sys, json, time
import numpy as np
from scipy.stats import rankdata
HERE = os.path.dirname(os.path.abspath(__file__)); FE = os.environ.get("GATE_FEATS", os.path.join(HERE, "feats")); OUT = os.environ.get("GATE_OUT", os.path.join(HERE, "out"))
SHUF = os.environ.get("GATE_SHUFFLE") == "1"; NB = int(os.environ.get("GATE_BOOT", 2000))
Z = np.load(os.path.join(FE, "small.npz")); split = Z["split"]; ntr = int((split == 0).sum()); nva = int((split == 1).sum()); nte = int((split == 2).sum())
THEMES = json.load(open(os.path.join(FE, "meta.json")))["themes"]; TARGETS = ["rating"] + THEMES; K = len(TARGETS)
T = np.c_[Z["rating"].astype(np.float64), Z["Y"].astype(np.float64)]; Tva, Tte = T[ntr:ntr + nva], T[ntr + nva:]

def spearman(p, y):
    a, b = rankdata(p), rankdata(y); a -= a.mean(); b -= b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-30))
def auc(p, y):
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y > 0.5].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))
metric = lambda k, p, y: spearman(p, y) if k == 0 else auc(p, y)

FAMS = [f for f in ["H", "N", "Nplus", "board", "outputs", "U"] if os.path.exists(os.path.join(OUT, f"pred_{f}.npz"))]
res = dict(n=dict(train=ntr, validation=nva, test=nte), targets=TARGETS, base_rates=dict(zip(THEMES, Z["Y"][ntr + nva:].mean(0).round(4).tolist())), families={})
best_test = {}                                                                    # fam -> (nte, K) test predictions of the validation-chosen reader per target
rng0 = np.random.default_rng(123)
for fam in FAMS:
    P = dict(np.load(os.path.join(OUT, f"pred_{fam}.npz")))
    if SHUF: P = {k: v[np.r_[rng0.permutation(nva), nva + rng0.permutation(nte)]] for k, v in P.items()}
    keys = sorted(P); V = np.array([[metric(k, P[key][:nva, k], Tva[:, k]) for k in range(K)] for key in keys])       # (keys, K) validation metric
    fr = {}; kinds = sorted({key.split("|")[0] for key in keys}) + ["best"]
    for kind in kinds:
        idx = [i for i, key in enumerate(keys) if kind == "best" or key.startswith(kind + "|")]
        ch = [idx[int(np.argmax(V[idx, k]))] for k in range(K)]
        te = [metric(k, P[keys[c]][nva:, k], Tte[:, k]) for k, c in enumerate(ch)]
        fr[kind] = dict(rating_spearman=te[0], theme_macro_auc=float(np.mean(te[1:])), per_target_test=dict(zip(TARGETS, te)),
                        chosen=dict(zip(TARGETS, [keys[c] for c in ch])), per_target_validation=dict(zip(TARGETS, [float(V[c, k]) for k, c in enumerate(ch)])))
        if kind == "best": best_test[fam] = np.stack([P[keys[c]][nva:, k] for k, c in enumerate(ch)], 1)
    res["families"][fam] = fr

# ------------------------------------------------------------------ paired bootstrap over test puzzles
rng = np.random.default_rng(0); t0 = time.time()
S = {f: np.zeros((NB, K)) for f in FAMS}
for b in range(NB):
    i = rng.integers(0, nte, nte); y = Tte[i]
    yr = rankdata(y[:, 0]); yr -= yr.mean(); pos = y[:, 1:] > 0.5; n1 = pos.sum(0); n0 = nte - n1
    for f in FAMS:
        R = rankdata(best_test[f][i], axis=0)
        a = R[:, 0] - R[:, 0].mean(); S[f][b, 0] = (a * yr).sum() / np.sqrt((a * a).sum() * (yr * yr).sum())
        S[f][b, 1:] = ((R[:, 1:] * pos).sum(0) - n1 * (n1 + 1) / 2) / np.maximum(n1 * n0, 1)
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
res["bootstrap"] = dict(resamples=NB, seconds=round(time.time() - t0, 1), family_ci={}, differences={})
for f in FAMS:
    res["bootstrap"]["family_ci"][f] = dict(rating_spearman=ci(S[f][:, 0]), theme_macro_auc=ci(S[f][:, 1:].mean(1)))
for other in [f for f in FAMS if f != "H"] if "H" in FAMS else []:
    fb, ob = res["families"]["H"]["best"], res["families"][other]["best"]
    res["bootstrap"]["differences"][f"H-{other}"] = dict(
        rating_spearman=dict(point=fb["rating_spearman"] - ob["rating_spearman"], ci95=ci(S["H"][:, 0] - S[other][:, 0])),
        theme_macro_auc=dict(point=fb["theme_macro_auc"] - ob["theme_macro_auc"], ci95=ci(S["H"][:, 1:].mean(1) - S[other][:, 1:].mean(1))),
        per_theme_auc={t: dict(point=fb["per_target_test"][t] - ob["per_target_test"][t], ci95=ci(S["H"][:, k] - S[other][:, k])) for k, t in enumerate(TARGETS) if k > 0})
if "H" in FAMS and "N" in FAMS:
    d = res["bootstrap"]["differences"]["H-N"]; dr, da = d["rating_spearman"], d["theme_macro_auc"]
    ok = dr["point"] >= 0.05 and da["point"] >= 0.05 and dr["ci95"][0] > 0 and da["ci95"][0] > 0
    res["verdict"] = dict(gate="PASS" if ok else "FAIL", dR=dr, dA=da, bar="dR >= 0.05 and dA >= 0.05 and both 95% intervals exclude zero")

name = "results_SHUFFLED_selftest" if SHUF else "results"
json.dump(res, open(os.path.join(OUT, name + ".json"), "w"), indent=1)
L = ["# Gate results" + (" (SHUFFLED SELF-TEST, not a result)" if SHUF else ""), "", f"train/validation/test = {ntr}/{nva}/{nte} puzzles", "",
     "| family | reader | rating Spearman (test) | theme macro-AUC (test) |", "|---|---|---|---|"]
for f in FAMS:
    for kind, v in res["families"][f].items():
        L.append(f"| {f} | {kind} | {v['rating_spearman']:.4f} | {v['theme_macro_auc']:.4f} |")
L += ["", "Family score = 'best' row (reader chosen per target on validation). 95% bootstrap intervals of family scores:", ""]
for f in FAMS:
    c = res["bootstrap"]["family_ci"][f]; L.append(f"- {f}: rating {c['rating_spearman'][0]:.4f}..{c['rating_spearman'][1]:.4f}; themes {c['theme_macro_auc'][0]:.4f}..{c['theme_macro_auc'][1]:.4f}")
L += ["", "| difference | rating Spearman [95% CI] | theme macro-AUC [95% CI] |", "|---|---|---|"]
for k, d in res["bootstrap"]["differences"].items():
    a, b = d["rating_spearman"], d["theme_macro_auc"]
    L.append(f"| {k} | {a['point']:+.4f} [{a['ci95'][0]:+.4f}, {a['ci95'][1]:+.4f}] | {b['point']:+.4f} [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] |")
L += ["", "Per-theme test AUC of each family's chosen reader:", "", "| target | " + " | ".join(FAMS) + " |", "|---|" + "---|" * len(FAMS)]
for t in TARGETS: L.append(f"| {t} | " + " | ".join(f"{res['families'][f]['best']['per_target_test'][t]:.4f}" for f in FAMS) + " |")
if "verdict" in res: L += ["", f"**Gate: {res['verdict']['gate']}** ({res['verdict']['bar']})"]
open(os.path.join(OUT, name + ".md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))

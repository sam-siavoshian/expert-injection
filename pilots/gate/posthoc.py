"""POST HOC (not registered, does not decide the gate): H's chosen reader against N restricted to one reader type,
and a T60 forward-speed test.  Same test puzzles, same paired bootstrap (2000 resamples, seed 0)."""
import os, json, time, sys
import numpy as np
from scipy.stats import rankdata
HERE = os.path.dirname(os.path.abspath(__file__)); res = json.load(open(os.path.join(HERE, "out", "results.json")))
Z = np.load(os.path.join(HERE, "feats", "small.npz")); sp = Z["split"]; ntr, nva, nte = [(sp == i).sum() for i in range(3)]
Tte = np.c_[Z["rating"].astype(np.float64), Z["Y"].astype(np.float64)][ntr + nva:]; TARGETS = res["targets"]; K = len(TARGETS)
def chosen(fam, kind):
    P = np.load(os.path.join(HERE, "out", f"pred_{fam}.npz")); ch = res["families"][fam][kind]["chosen"]
    return np.stack([P[ch[t]][nva:, k] for k, t in enumerate(TARGETS)], 1)
sets = {"H": chosen("H", "best"), "H_linear": chosen("H", "linear"), "N_mlp": chosen("N", "mlp"), "N_linear": chosen("N", "linear"), "N_trees": chosen("N", "trees")}
rng = np.random.default_rng(0); NB = 2000; S = {f: np.zeros((NB, K)) for f in sets}
for b in range(NB):
    i = rng.integers(0, nte, nte); y = Tte[i]; yr = rankdata(y[:, 0]); yr -= yr.mean(); pos = y[:, 1:] > 0.5; n1 = pos.sum(0); n0 = nte - n1
    for f, p in sets.items():
        R = rankdata(p[i], axis=0); a = R[:, 0] - R[:, 0].mean(); S[f][b, 0] = (a * yr).sum() / np.sqrt((a * a).sum() * (yr * yr).sum())
        S[f][b, 1:] = ((R[:, 1:] * pos).sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)
ci = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
out = {}
for a_, b_ in (("H", "N_mlp"), ("H", "N_linear"), ("H", "N_trees"), ("H_linear", "N_linear")):
    fa = res["families"]["H"]["best" if a_ == "H" else "linear"]; fb = res["families"]["N"][b_.split("_")[1]]
    out[f"{a_}-{b_}"] = dict(rating=dict(point=round(fa["rating_spearman"] - fb["rating_spearman"], 4), ci95=ci(S[a_][:, 0] - S[b_][:, 0])),
                            themes=dict(point=round(fa["theme_macro_auc"] - fb["theme_macro_auc"], 4), ci95=ci(S[a_][:, 1:].mean(1) - S[b_][:, 1:].mean(1))))
    print(f"{a_}-{b_}", out[f"{a_}-{b_}"])
out["chosen_readers"] = {f: res["families"][f]["best"]["chosen"] for f in res["families"]}
json.dump(out, open(os.path.join(HERE, "out", "posthoc.json"), "w"), indent=1)

import json, numpy as np, sys
from scipy.stats import spearmanr
rows = json.load(open("out/probe_rows.json")); cor = np.load("out/probe_correct.npz")
sel = json.load(open("out/selection.json"))["chosen"]; meta = json.load(open("out/model_meta.json"))
models = [c["id"] for c in sel if "error" not in meta.get(c["id"], {"error": 1})]
nl = {c["id"]: c["n_labels"] for c in sel}; R = max(r["r"] for r in rows) + 1
real = ["emotion", "irony", "offensive", "agnews"]; allp = real + ["length"]
ADJ = {("Hemg/EMOTION-AI-distilbert", "emotion"), ("tabularisai/robust-sentiment-analysis", "emotion"), ("Vrandan/Comment-Moderation", "offensive"),
       ("eliasalbouzidi/distilbert-nsfw-text-classifier", "offensive"), ("Xtiphyn/News-classification", "agnews"), ("WealthFromAI/empire-content-distilbert", "agnews")}
def c(p, r, m, rd): return cor[f"{p}|{r}|{m}|{rd}"].astype(float)
def acc(p, m, rd, r=None): return 100 * np.mean([c(p, rr, m, rd).mean() for rr in (range(R) if r is None else [r])])
def paired(p, r, a, b):  # a,b = (model, reader); returns diff (points), paired SE (points)
    d = c(p, r, *a) - c(p, r, *b); return 100 * d.mean(), 100 * d.std(ddof=1) / np.sqrt(len(d))
out = {}
print(f"models analysed: {len(models)}; resamples: {R}; test n = {len(c('emotion', 0, '-', 'base'))}")
print("\n== shared readers, accuracy %, mean over resamples (r0 in brackets)")
print("%-10s" % "prop" + "".join("%16s" % k for k in ["majority", "wordcount", "tfidf", "random", "base", "base/cls6", "base/mean6", "minilm", "qwen15"]))
shared = {}
for p in allp:
    shared[p] = {k: acc(p, "-", k) for k in ["majority", "wordcount", "tfidf", "random", "base", "base/cls6", "base/mean6", "minilm", "qwen15"]}
    print("%-10s" % p + "".join("%9.1f (%4.1f)" % (shared[p][k], acc(p, "-", k, 0)) for k in shared[p]))
out["shared"] = shared
qt = {}
for r in rows:
    if r["reader"] in ("qwen15", "base", "hidden") and r["chosen"]: qt.setdefault(r["reader"], {}).setdefault(r["chosen"][0], 0); qt[r["reader"]][r["chosen"][0]] += 1
print("taps chosen on validation (counts over all fits):", qt)
print("\n== per model x property, mean over resamples: logits / hidden(3 taps, val-chosen) / hidden_sym(2 taps) / feed  | base | qwen")
tab = {}
for m in models:
    print(f"\n{m}  labels={nl[m]} drift={meta[m]['drift_transformer']:.3f} embcorr={meta[m]['embed_corr']:.4f}")
    for p in allp:
        t = dict(logits=acc(p, m, "logits"), hidden=acc(p, m, "hidden"), hidden_sym=acc(p, m, "hidden_sym"), feed=acc(p, m, "hidden/feed"), cls6=acc(p, m, "hidden/cls6"), mean6=acc(p, m, "hidden/mean6"))
        tab[(m, p)] = t
        print("  %-10s logits %5.1f  hidden %5.1f  sym %5.1f  feed %5.1f cls6 %5.1f mean6 %5.1f | base %5.1f qwen %5.1f tfidf %5.1f %s" % (p, t["logits"], t["hidden"], t["hidden_sym"], t["feed"], t["cls6"], t["mean6"], shared[p]["base"], shared[p]["qwen15"], shared[p]["tfidf"], "ADJ" if (m, p) in ADJ else ""))
out["table"] = {f"{m}|{p}": v for (m, p), v in tab.items()}
# ---- surplus pairs
def surplus(hid, ctrls, r, plist):
    hits = []
    for m in models:
        for p in plist:
            ok = True
            for cm, crd in ctrls:
                d, se = paired(p, r, (m, hid), (cm if cm != "self" else m, crd))
                if not d > 2 * se: ok = False
            if ok: hits.append((m, p))
    return hits
C3 = [("self", "logits"), ("-", "base"), ("-", "qwen15")]; C4 = C3 + [("-", "tfidf")]
print("\n== expert-specific surplus pairs (hidden beats every control by > 2 paired SE), real properties, %d pairs" % (len(models) * 4))
out["surplus"] = {}
for name, hid, ctrls in [("rule(ii): vs logits, base, qwen [registered taps]", "hidden", C3), ("registered: + tfidf", "hidden", C4), ("symmetric taps vs logits, base, qwen", "hidden_sym", C3),
                         ("vs logits only", "hidden", C3[:1]), ("vs base only", "hidden", C3[1:2]), ("vs qwen only", "hidden", C3[2:3]), ("vs logits+base", "hidden", C3[:2])]:
    per_r = [surplus(hid, ctrls, r, real) for r in range(R)]
    fr = [100 * len(h) / (len(models) * 4) for h in per_r]
    from collections import Counter
    cnt = Counter(x for h in per_r for x in h)
    print("  %-52s r0: %2d/%d = %4.1f%%   per-resample %%: %s   in >=4/5 resamples: %d" % (name, len(per_r[0]), len(models) * 4, fr[0], " ".join("%.0f" % f for f in fr), sum(v >= R - 1 for v in cnt.values())))
    if "rule(ii)" in name or "registered" in name: print("       r0 pairs:", [(m.split('/')[1][:25], p, "ADJ" if (m, p) in ADJ else "") for m, p in per_r[0]])
    out["surplus"][name] = dict(r0=len(per_r[0]), per_resample_pct=fr, robust=sum(v >= R - 1 for v in cnt.values()), r0_pairs=per_r[0])
# reverse: base beats hidden by >2SE
rev = [(m, p) for m in models for p in real if (lambda d, se: d > 2 * se)(*paired(p, 0, ("-", "base"), (m, "hidden")))]
eq = len(models) * 4 - len(rev) - len(surplus("hidden", C3[1:2], 0, real))
print("  base beats hidden by >2SE (r0): %d/%d; hidden beats base by >2SE: %d; within 2SE: %d" % (len(rev), len(models) * 4, len(surplus("hidden", C3[1:2], 0, real)), eq))
ses = [paired(p, 0, (m, "hidden"), ("-", "base"))[1] for m in models for p in real]
print("  paired SE of hidden-base (r0): median %.2f, range %.2f-%.2f points -> a pair needs > %.1f points over each control" % (np.median(ses), min(ses), max(ses), 2 * np.median(ses)))
out["paired_se_median"] = float(np.median(ses)); out["base_beats_hidden_r0"] = len(rev)
# ---- retention and predictors
print("\n== retention relative to base (points, mean over 4 real properties and resamples)")
ret = {}; lg = {}
for m in models:
    ret[m] = dict(reg=np.mean([tab[(m, p)]["hidden"] - shared[p]["base"] for p in real]), sym=np.mean([tab[(m, p)]["hidden_sym"] - shared[p]["base"] for p in real]),
                  mean6=np.mean([tab[(m, p)]["mean6"] - shared[p]["base/mean6"] for p in real]), cls6=np.mean([tab[(m, p)]["cls6"] - shared[p]["base/cls6"] for p in real]),
                  feed_vs_cls=np.mean([tab[(m, p)]["feed"] - tab[(m, p)]["cls6"] for p in real]), hid_minus_logits=np.mean([tab[(m, p)]["hidden"] - tab[(m, p)]["logits"] for p in real]),
                  hid_minus_qwen=np.mean([tab[(m, p)]["hidden"] - shared[p]["qwen15"] for p in real]), length=tab[(m, "length")]["hidden"] - shared["length"]["base"])
    print("  %-55s L=%3d drift=%.3f  ret(reg) %+5.1f  sym %+5.1f  mean6-mean6 %+5.1f  cls6-cls6 %+5.1f  feed-cls %+5.1f  hid-logits %+5.1f  hid-qwen %+5.1f  length-ret %+5.1f" % (m, nl[m], meta[m]["drift_transformer"], ret[m]["reg"], ret[m]["sym"], ret[m]["mean6"], ret[m]["cls6"], ret[m]["feed_vs_cls"], ret[m]["hid_minus_logits"], ret[m]["hid_minus_qwen"], ret[m]["length"]))
out["retention"] = ret
rng = np.random.default_rng(0)
def sp(x, y):
    x, y = np.array(x), np.array(y); rho = spearmanr(x, y)[0]; bs = []
    for _ in range(4000):
        i = rng.integers(0, len(x), len(x))
        if len(set(x[i])) > 2 and len(set(y[i])) > 2: bs.append(spearmanr(x[i], y[i])[0])
    return rho, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)
L = [np.log(nl[m]) for m in models]; D = [meta[m]["drift_transformer"] for m in models]; DA = [meta[m]["drift_all"] for m in models]
out["rule_i"] = {}
for key in ["reg", "sym", "mean6", "cls6"]:
    v = [ret[m][key] for m in models]
    s = "  retention[%s]: mean %+.1f, between-model SD %.1f, min %+.1f, max %+.1f" % (key, np.mean(v), np.std(v, ddof=1), min(v), max(v))
    r1, r2, r3 = sp(L, v), sp(D, v), sp(DA, v)
    print(s + " | Spearman vs log labels %+.2f [%.2f, %.2f]; vs drift(transformer) %+.2f [%.2f, %.2f]; vs drift(all) %+.2f [%.2f, %.2f]" % (r1 + r2 + r3))
    out["rule_i"][key] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), rho_labels=r1, rho_drift_tr=r2, rho_drift_all=r3)
v = [ret[m]["hid_minus_logits"] for m in models]; r1 = sp(L, v)
print("  hidden - logits: mean %+.1f; Spearman vs log labels %+.2f [%.2f, %.2f]; by stratum:" % ((np.mean(v),) + r1), {st: round(float(np.mean([ret[c['id']]["hid_minus_logits"] for c in sel if c["stratum"] == st and c["id"] in ret])), 1) for st in ["2", "3-6", "7-30", ">30"]})
out["hid_minus_logits"] = dict(mean=float(np.mean(v)), rho_labels=r1)
print("  Spearman drift vs log labels: %+.2f" % spearmanr(L, D)[0])
a = [tab[(m, p)]["hidden"] - shared[p]["base"] for (m, p) in ADJ if m in models]; na = [tab[(m, p)]["hidden"] - shared[p]["base"] for m in models for p in real if (m, p) not in ADJ]
print("  adjacent pairs (n=%d): hidden-base mean %+.1f (each: %s); non-adjacent (n=%d): mean %+.1f, SD %.1f" % (len(a), np.mean(a), " ".join("%+.1f" % x for x in a), len(na), np.mean(na), np.std(na)))
out["adjacent"] = dict(adj=a, nonadj_mean=float(np.mean(na)))
json.dump(out, open("out/summary.json", "w"), indent=1, default=lambda o: float(o) if isinstance(o, (np.floating,)) else list(o))

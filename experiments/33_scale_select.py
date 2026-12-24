"""Does the selector get better with the size of the frozen language model?

For every language model whose states were cached by experiments/32_states.py, and every cached depth, fit the
selector (multinomial logistic regression, C by 5-fold cross-validation on the training prompts only) and score
it on the blind prompts.  Baselines on the same prompts: TF-IDF of the words.  Aggregates only.
    python experiments/33_scale_select.py --task c4      (or chess)"""
import sys, os, json, argparse, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
ap = argparse.ArgumentParser(); ap.add_argument("--task", default="c4"); ap.add_argument("--models", nargs="*", default=None)
args = ap.parse_args()
J = lambda f: json.load(open(os.path.join(ROOT, "data", f)))
if args.task == "c4":
    tr = J("c4_selector_train.json"); texts = [i["text"] for i in tr["items"]]; y = np.array([i["cls"] for i in tr["items"]])
    CL = {"win": 2, "lose": 3, "even": 4}; OPP = {(2, 3), (3, 2)}
    b = J("phrasings_blind_test.json"); T_instr = [(r["text"], CL[m], r.get("style", r.get("cat", "?"))) for m in CL for r in b[m]]
    T_q = [(t, None) for lst in J("questions_blind.json").values() for t in lst]
    T_un = {k: list(v) for k, v in J("unrelated_blind.json").items()}
    names = {v: k for k, v in CL.items()}; qtypes = None
else:
    tr = J("chess_prompts_train.json"); b = J("chess_prompts_blind.json")
    BEH = ["beginner", "club", "full", "aggressive", "quiet"]; CL = {m: 2 + i for i, m in enumerate(BEH)}; OPP = {(2, 4), (4, 2), (5, 6), (6, 5)}
    QT = list(tr["questions"])
    texts = [t for lst in tr["unrelated"].values() for t in lst] + [t for qt in QT for t in tr["questions"][qt]] + [r["text"] for m in BEH for r in tr["instructions"][m]]
    y = np.array([0] * sum(len(v) for v in tr["unrelated"].values()) + [1] * sum(len(tr["questions"][qt]) for qt in QT) + [CL[m] for m in BEH for _ in tr["instructions"][m]])
    yq = np.array([0] * sum(len(v) for v in tr["unrelated"].values()) + [1 + QT.index(qt) for qt in QT for _ in tr["questions"][qt]] + [0] * sum(len(tr["instructions"][m]) for m in BEH))
    T_instr = [(r["text"], CL[m], r.get("style", "?")) for m in BEH for r in b["instructions"][m]]
    T_q = [(t, 1 + QT.index(qt)) for qt in QT for t in b["questions"][qt]]
    T_un = {k: list(v) for k, v in b["unrelated"].items()}
    names = {v: k for k, v in CL.items()}; qtypes = QT
    norm = lambda t: "".join(c for c in t.lower() if c.isalnum() or c == " ").strip()
    blind_all = {norm(t) for t, _, _ in T_instr} | {norm(t) for t, _ in T_q} | {norm(t) for lst in T_un.values() for t in lst}
    keep = np.array([norm(t) not in blind_all for t in texts]); n_drop = int((~keep).sum())
    texts = [t for t, k in zip(texts, keep) if k]; y = y[keep]; yq = yq[keep]
    print("training prompts that coincide with a blind prompt and were removed:", n_drop, flush=True)
rs = np.random.RandomState(0)
ci = lambda v: [float(np.percentile([np.asarray(v, float)[rs.randint(0, len(v), len(v))].mean() for _ in range(2000)], q)) for q in (2.5, 97.5)]


def score(f, Cs):
    clf = LogisticRegressionCV(Cs=Cs, cv=5, max_iter=3000, n_jobs=2, class_weight="balanced").fit(f(texts), y)
    C = float(np.ravel(clf.C_)[0])
    cv = cross_val_score(LogisticRegression(C=C, max_iter=3000, class_weight="balanced"), f(texts), y, cv=StratifiedKFold(5, shuffle=True, random_state=0), n_jobs=2)
    r = {"C": C, "cv_accuracy": float(cv.mean())}
    p = clf.predict(f([t for t, _, _ in T_instr])); yt = np.array([c for _, c, _ in T_instr]); st = np.array([s for _, _, s in T_instr])
    r["instr_correct"] = float((p == yt).mean()); r["instr_correct_ci"] = ci(p == yt); r["n_instr"] = len(yt)
    r["instr_opposite"] = float(np.mean([(a, bb) in OPP for a, bb in zip(yt, p)]))
    r["instr_unrelated"] = float((p == 0).mean())
    r["instr_by_class"] = {names[c]: float((p[yt == c] == c).mean()) for c in sorted(names)}
    r["instr_by_style"] = {s: float((p[st == s] == yt[st == s]).mean()) for s in sorted(set(st))}
    p = clf.predict(f([t for t, _ in T_q])); r["q_gate_open"] = float((p != 0).mean()); r["q_class_question"] = float((p == 1).mean()); r["n_q"] = len(p)
    allu = [t for lst in T_un.values() for t in lst]; p = clf.predict(f(allu)); r["unrelated_closed"] = float((p == 0).mean()); r["unrelated_closed_ci"] = ci(p == 0); r["n_unrelated"] = len(allu)
    for k, lst in T_un.items():
        r["unrelated_closed_" + k] = float((clf.predict(f(lst)) == 0).mean())
    if qtypes is not None:
        qc = LogisticRegression(C=r["C"], max_iter=3000, class_weight="balanced").fit(f(texts), yq)
        p = qc.predict(f([t for t, _ in T_q])); yt = np.array([c for _, c in T_q])
        r["qtype_correct"] = float((p == yt).mean()); r["qtype_by_type"] = {qtypes[c - 1]: float((p[yt == c] == c).mean()) for c in sorted(set(yt))}
    return r


out_p = os.path.join(ROOT, "results", f"scale_select_{args.task}.json")
res = json.load(open(out_p)) if os.path.exists(out_p) else {}
res["n_train"] = len(texts); res["per_class"] = np.bincount(y).tolist()
if "tfidf" not in res:
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1).fit(texts)
    res["tfidf"] = score(lambda L: vec.transform(L), [1, 10, 100]); print("tfidf", {k: v for k, v in res["tfidf"].items() if not isinstance(v, (dict, list))}, flush=True)
import glob
for p in sorted(glob.glob(os.path.join(ROOT, "cache", "states_*.pt"))):
    short = os.path.basename(p)[7:-3]
    if args.models and short not in args.models: continue
    S = torch.load(p)
    allt = texts + [t for t, _, _ in T_instr] + [t for t, _ in T_q] + [t for lst in T_un.values() for t in lst]
    if any(t not in S["states"] for t in allt):
        print(short, "has no states for this task; skipped", flush=True); continue
    res.setdefault(short, {"n_layers": S["n_layers"], "d": int(next(iter(S["states"].values())).shape[1]), "depths": {}})
    for j, (layer, frac) in enumerate(zip(S["layers"], S["fracs"])):
        if str(frac) in res[short]["depths"]: continue
        sc = StandardScaler().fit(torch.stack([S["states"][t][j] for t in texts]).numpy())
        f = lambda L: sc.transform(torch.stack([S["states"][t][j] for t in L]).numpy())
        r = score(f, [1e-3, 1e-2, 1e-1, 1]); r["layer"] = layer; res[short]["depths"][str(frac)] = r
        print(short, frac, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if not isinstance(v, (dict, list))}, flush=True)
        json.dump(res, open(out_p, "w"), indent=1)
json.dump(res, open(out_p, "w"), indent=1); print("done")

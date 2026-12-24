"""The decomposed pipeline, end to end, on the blind instructions and on unrelated prompts.

Pipeline:  text -> representation -> 4-way linear classifier (win / lose / even / not about the game)
           -> if a game class: apply that behaviour's SOLVED last-layer write (experiments/14) to the expert.
Control accuracy of an instruction = accuracy of the write the classifier selected, measured against
the behaviour the instruction meant (cross table from experiments/16).  Bootstrap over instructions.
Only aggregate numbers on the blind set are printed or stored.
"""
import sys, os, json, re, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import prompts
from sklearn.linear_model import LogisticRegressionCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
MODES = ["win", "lose", "even"]
norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()
prompts.use_more_training_phrasings()
v2 = json.load(open(os.path.join(ROOT, "data", "phrasings_train_v2.json")))
blind = json.load(open(os.path.join(ROOT, "data", "phrasings_blind_test.json")))
dev = [(t, i) for i, m in enumerate(MODES) for t in list(prompts.CONTROL[m]["test"]) + list(prompts.CONTROL_EXTRA[m])]
banned = {norm(t) for t, _ in dev} | {norm(r["text"]) for m in MODES for r in blind[m]}
train = [(r["text"], i) for i, m in enumerate(MODES) for r in v2[m] if norm(r["text"]) not in banned]
train += [(t, i) for i, m in enumerate(MODES) for t in prompts.CONTROL[m]["train"] if norm(t) not in banned and t not in {x[0] for x in train}]
test = [(r["text"], i, r["cat"]) for i, m in enumerate(MODES) for r in blind[m]]
un_tr, un_te = list(prompts.UNRELATED_TRAIN), list(prompts.UNRELATED_TEST)
UB = json.load(open(os.path.join(ROOT, "data", "unrelated_blind.json")))            # 220 independently written prompts
q_all = [q for qt in prompts.QUESTIONS for q in prompts.QUESTIONS[qt]["train"]]     # a bare question must not change play
P = json.load(open(os.path.join(ROOT, "results", "pipeline.json")))
cross = {a: {m: v["all"] for m, v in row.items()} for a, row in P["solved_write_cross"].items()}   # cross[applied][meant]
unsteered = cross["win"]                    # the solved 'win' write is the identity up to noise; use it for "no write"
rs = np.random.RandomState(0)
yte = np.array([y for _, y, _ in test])


def run(name, feats):
    """feats(texts) -> array.  Classes 0..2 = win/lose/even, 3 = leave the expert alone."""
    tr_texts = [t for t, _ in train] + un_tr + q_all
    ytr = np.array([y for _, y in train] + [3] * (len(un_tr) + len(q_all)))
    Xtr, Xte, Xun = feats(tr_texts), feats([t for t, _, _ in test]), feats(un_te)
    if not hasattr(Xtr, "tocsr"):
        sc = StandardScaler().fit(Xtr); Xtr, Xte, Xun = sc.transform(Xtr), sc.transform(Xte), sc.transform(Xun)
    clf = LogisticRegressionCV(Cs=[1e-3, 1e-2, 1e-1, 1, 10], cv=5, max_iter=3000, n_jobs=2).fit(Xtr, ytr)
    pt, pu = clf.predict(Xte), clf.predict(Xun)
    ub = {}
    for k, lst in UB.items():
        Xb = feats(lst)
        if not hasattr(Xb, "tocsr"):
            Xb = sc.transform(Xb)
        ub[k] = float((clf.predict(Xb) == 3).mean())
    ub["all"] = float(np.average([ub[k] for k in UB], weights=[len(UB[k]) for k in UB]))
    applied = [MODES[p] if p < 3 else "win" for p in pt]           # class 3: no write = unsteered expert
    acc = np.array([(cross[a][MODES[y]] if p < 3 else unsteered[MODES[y]]) for a, p, y in zip(applied, pt, yte)])
    followed = (pt == yte)
    def ci(v):
        b = [v[rs.randint(0, len(v), len(v))].mean() for _ in range(2000)]
        return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    out = dict(followed=float(followed.mean()), followed_ci=ci(followed.astype(float)),
               control={m: float(acc[yte == i].mean()) for i, m in enumerate(MODES)},
               control_ci={m: ci(acc[yte == i]) for i, m in enumerate(MODES)},
               control_mean=float(acc.mean()), control_mean_ci=ci(acc),
               followed_by_cat={c: float(followed[[x[2] == c for x in test]].mean()) for c in sorted({x[2] for x in test})},
               opposite=float(np.mean([(p == 1 and y == 0) or (p == 0 and y == 1) for p, y in zip(pt, yte)]) / np.mean(yte != 2)),
               ignored=float((pt == 3).mean()),
               unrelated_left_alone=float((pu == 3).mean()), n_unrelated=len(un_te), blind_unrelated_left_alone=ub)
    print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items() if "ci" not in k}), flush=True)
    return out


R = {}
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True).fit([t for t, _ in train] + un_tr + q_all)
R["tfidf"] = run("tfidf", vec.transform)
from graft.llm import SplitLLM
for name, layers in (("HuggingFaceTB/SmolLM2-360M-Instruct", {"bridge block": 18, "late block": 28}), ("Qwen/Qwen2.5-0.5B-Instruct", {"bridge block": 14, "late block": 22})):
    short = name.split("/")[-1].replace("-Instruct", "")
    F = torch.load(os.path.join(ROOT, "cache", f"langfeats_{short}.pt"))["last"]
    llm = None
    def get(texts, L):
        global llm
        out = []
        for t in texts:
            if t not in F:
                if llm is None:
                    llm = SplitLLM(name)
                with torch.no_grad():
                    ids = llm.tok(llm.format(t), return_tensors="pt", add_special_tokens=False).input_ids
                    hs = llm.model(input_ids=ids, output_hidden_states=True).hidden_states
                F[t] = torch.stack([h[0, -1] for h in hs]).half()
            out.append(F[t][L].float().numpy())
        return np.stack(out)
    for lab, L in layers.items():
        R[f"{short}/{lab}"] = dict(run(f"{short}/{lab} (L{L})", lambda texts, L=L: get(texts, L)), layer=L)
json.dump(R, open(os.path.join(ROOT, "results", "pipeline_blind.json"), "w"), indent=1)
print("done")

"""Paired comparison on the chess instructions written by a separate model instance: the selector on the language model's state against
word counts and a sentence encoder, item by item (bootstrap interval and exact McNemar test).  Prints and stores aggregates only.
-> results/route_paired.json"""
import os, sys, json, warnings, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); warnings.filterwarnings("ignore"); torch.set_grad_enabled(False)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from scipy.stats import binomtest
J = lambda f: json.load(open(os.path.join(ROOT, "data", f))); txt = lambda r: r["text"] if isinstance(r, dict) else r
names = ["unrelated", "question", "beginner", "club", "full", "aggressive", "quiet"]
def rows(d): return [(txt(r), m) for m, v in d["instructions"].items() for r in v] + [(t, "question") for v in d["questions"].values() for t in v] + [(t, "unrelated") for v in d["unrelated"].values() for t in v]
tr, bl = rows(J("chess_prompts_train.json")), rows(J("chess_prompts_blind.json")); ytr = np.array([names.index(k) for _, k in tr]); ins = [(t, names.index(k)) for t, k in bl if k not in ("question", "unrelated")]
Xi = [t for t, _ in ins]; yi = np.array([c for _, c in ins]); ok = {}
g = GridSearchCV(make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(max_iter=3000, class_weight="balanced")), {"logisticregression__C": [0.1, 1.0, 10.0, 100.0]}, cv=5).fit([t for t, _ in tr], ytr)
ok["tfidf"] = g.predict(Xi) == yi
from transformers import AutoTokenizer, AutoModel
tok = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5"); m = AutoModel.from_pretrained("BAAI/bge-base-en-v1.5").eval()
emb = lambda L: torch.cat([torch.nn.functional.normalize(m(**tok(L[i:i + 64], padding=True, truncation=True, max_length=64, return_tensors="pt")).last_hidden_state[:, 0], dim=1) for i in range(0, len(L), 64)]).numpy()
g = GridSearchCV(LogisticRegression(max_iter=3000, class_weight="balanced"), {"C": [0.1, 1.0, 10.0, 100.0]}, cv=5).fit(emb([t for t, _ in tr]), ytr); ok["bge"] = g.predict(emb(Xi)) == yi; del m
sc_res = json.load(open(os.path.join(ROOT, "results", "scale_select_chess.json")))
for short in ("Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct"):
    S = torch.load(os.path.join(ROOT, "cache", f"states_{short}.pt")); depths = sc_res[short]["depths"]; fr = sorted(depths, key=float); j = max(range(len(fr)), key=lambda i: depths[fr[i]]["cv_accuracy"])
    keep = [i for i, (t, _) in enumerate(tr) if t in S["states"]]; f = lambda L: torch.stack([S["states"][t][j] for t in L]).float().numpy(); sc = StandardScaler().fit(f([tr[i][0] for i in keep]))
    clf = LogisticRegression(C=depths[fr[j]]["C"], max_iter=3000, class_weight="balanced").fit(sc.transform(f([tr[i][0] for i in keep])), ytr[keep]); ok[short] = clf.predict(sc.transform(f(Xi))) == yi
rs = np.random.RandomState(0); n = len(yi); draws = rs.randint(0, n, (4000, n)); res = {"n": n, "accuracy": {k: float(v.mean()) for k, v in ok.items()}, "paired": {}}
for a in ("Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct"):
    for b in ("tfidf", "bge"):
        d = ok[a].astype(float) - ok[b].astype(float); only_a, only_b = int((ok[a] & ~ok[b]).sum()), int((~ok[a] & ok[b]).sum())
        res["paired"][f"{a} - {b}"] = dict(points=float(100 * d.mean()), ci=[float(x) for x in np.percentile(100 * d[draws].mean(1), [2.5, 97.5])], only_first=only_a, only_second=only_b, mcnemar_p=float(binomtest(only_a, only_a + only_b, 0.5).pvalue) if only_a + only_b else 1.0)
json.dump(res, open(os.path.join(ROOT, "results", "route_paired.json"), "w"), indent=1); print(json.dumps(res, indent=1))

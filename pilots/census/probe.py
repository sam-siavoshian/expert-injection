import os
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np, json, sys, time, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
from joblib import Parallel, delayed
warnings.filterwarnings("ignore")
pool = json.load(open("out/pool.json")); sel = json.load(open("out/selection.json"))["chosen"]
props = ["emotion", "irony", "offensive", "agnews"]; off = {p: i * 1100 for i, p in enumerate(props)}
R = int(sys.argv[1]) if len(sys.argv) > 1 else 5
models = [c["id"] for c in sel if os.path.exists("out/feats/" + c["id"].replace("/", "__") + ".npz")]
def load(name): return dict(np.load("out/feats/" + name + ".npz"))
def lr(Xa, ya, Xb, C):
    mu = Xa.mean(0); sd = Xa.std(0) + 1e-6
    m = LogisticRegression(C=C, max_iter=150, tol=1e-3).fit((Xa - mu) / sd, ya)
    return m.predict((Xb - mu) / sd)
def mlp(Xa, ya, Xb, alpha):
    mu = Xa.mean(0); sd = Xa.std(0) + 1e-6
    m = MLPClassifier((64,), alpha=alpha, max_iter=300, random_state=0).fit((Xa - mu) / sd, ya)
    return m.predict((Xb - mu) / sd)
def reader(taps, y, tr, te, cfgs):
    """taps: dict name->X. cfgs: list of (kind, hp). Select (tap, cfg) on inner validation (450/150), refit on 600, test on 500.
    Returns {'best': (correct_vector, chosen), 'tap:<name>': correct_vector with cfg chosen on validation for that tap}."""
    a, b = tr[:450], tr[450:]; out = {}; best = (-1, None)
    for tn, X in taps.items():
        X = X.astype(np.float32); bt = (-1, None)
        for kind, hp in cfgs:
            f = lr if kind == "lr" else mlp
            v = float((f(X[a], y[a], X[b], hp) == y[b]).mean())
            if v > bt[0]: bt = (v, (kind, hp))
        f = lr if bt[1][0] == "lr" else mlp
        cor = f(X[tr], y[tr], X[te], bt[1][1]) == y[te]
        out["tap:" + tn] = cor; out["tapval:" + tn] = bt[0]
        if bt[0] > best[0]: best = (bt[0], tn, bt[1], cor)
    out["best"] = best[3]; out["chosen"] = (best[1],) + tuple(best[2]); out["val"] = best[0]
    return out
HC = [("lr", 0.001), ("lr", 0.005), ("lr", 0.05)]
LC = [("lr", 0.1), ("lr", 1.0), ("lr", 10.0), ("mlp", 1e-3), ("mlp", 1e-1)]
def task(prop, r):
    t0 = time.time()
    src = pool[prop].get("src", prop); sl = slice(off[src], off[src] + 1100)
    y = np.array(pool[prop]["y"]); texts = pool[src]["text"]
    perm = np.random.default_rng(100 + r).permutation(1100); tr, te = perm[:600], perm[600:]
    res = {}
    def put(model, rd, o):
        res[(model, rd)] = dict(correct=o["best"], chosen=o.get("chosen"), val=o.get("val"))
        for k, v in o.items():
            if k.startswith("tap:"): res[(model, rd + "/" + k[4:])] = dict(correct=v)
    maj = np.bincount(y[tr]).argmax(); res[("-", "majority")] = dict(correct=(y[te] == maj))
    # tf-idf input reader
    wv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1); cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
    T = np.array(texts, dtype=object); a, b = tr[:450], tr[450:]; bt = (-1, None)
    def tf(ia, ib, C):
        w = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True); c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
        Xa = hstack([w.fit_transform(T[ia]), c.fit_transform(T[ia])]).tocsr(); Xb = hstack([w.transform(T[ib]), c.transform(T[ib])]).tocsr()
        return LogisticRegression(C=C, max_iter=300).fit(Xa, y[ia]).predict(Xb)
    for C in [1, 10, 100]:
        v = (tf(a, b, C) == y[b]).mean()
        if v > bt[0]: bt = (v, C)
    res[("-", "tfidf")] = dict(correct=tf(tr, te, bt[1]) == y[te], chosen=("tfidf", bt[1]))
    # word-count feature (trivial surface reader)
    wc = np.array([[len(s.split()), len(s)] for s in texts], np.float32)
    put("-", "wordcount", reader({"wc": wc}, y, tr, te, [("lr", 10.0), ("mlp", 1e-3)]))
    for name, key in [("base", "base"), ("random", "random"), ("minilm", "minilm"), ("qwen15", "qwen15")]:
        F = load(name); put("-", key, reader({k: v[sl] for k, v in F.items()}, y, tr, te, HC))
    for m in models:
        F = load(m.replace("/", "__"))
        o = reader({k: F[k][sl] for k in ["feed", "cls6", "mean6"]}, y, tr, te, HC); put(m, "hidden", o)
        bs = "cls6" if o["tapval:cls6"] >= o["tapval:mean6"] else "mean6"  # same validation rule restricted to the two taps the base also has
        res[(m, "hidden_sym")] = dict(correct=o["tap:" + bs], chosen=(bs,))
        put(m, "logits", reader({"logits": F["logits"][sl]}, y, tr, te, LC))
    print(prop, r, "%.0fs" % (time.time() - t0), flush=True)
    return (prop, r, res)
if __name__ == "__main__":
    jobs = [(p, r) for r in range(R) for p in props + ["length"]]
    out = Parallel(n_jobs=4)(delayed(task)(p, r) for p, r in jobs)
    rows = []; cor = {}
    for prop, r, res in out:
        for (m, rd), d in res.items():
            rows.append(dict(prop=prop, r=r, model=m, reader=rd, acc=float(np.mean(d["correct"])), chosen=d.get("chosen"), val=d.get("val")))
            cor[f"{prop}|{r}|{m}|{rd}"] = np.asarray(d["correct"], bool)
    json.dump(rows, open("out/probe_rows.json", "w")); np.savez_compressed("out/probe_correct.npz", **cor)
    print("saved", len(rows))

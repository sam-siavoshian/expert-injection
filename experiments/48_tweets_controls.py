"""Controls for reading the tweet classifier (experiments/45): readers that have no access to the trained expert's hidden state.
  input      the tweet itself with the same labels and no expert: logistic regression on word and character n-grams
  untrained  the same activations (a, mid6, mid9) taken from an untrained network of the same architecture (linear probe)
Same splits, same class-balanced logistic regression with the penalty chosen by cross-validation, same scores as experiments/45.
-> results/tweets_controls.json"""
import os, sys, json, time, warnings, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import balanced_accuracy_score, f1_score
from graft.tweets_public import TweetSentiment
warnings.filterwarnings("ignore"); torch.manual_seed(0); np.random.seed(0); torch.set_grad_enabled(False); t0 = time.time()
def log(*a): print(*a, f"{time.time() - t0:.0f}s", flush=True)
Z = np.load(os.path.join(ROOT, "data", "tweets.npz"))
def text(task, split): return pq.read_table(hf_hub_download("cardiffnlp/tweet_eval", f"{task}/{split}-00000-of-00001.parquet", repo_type="dataset")).to_pydict()["text"]
score = lambda y, p: {"balanced": float(balanced_accuracy_score(y, p)), "macro_f1": float(f1_score(y, p, average="macro")), "acc": float((y == p).mean())}
def fit(Xtr, ytr, Xte, Cs=(0.01, 0.1, 1.0, 10.0)):
    return GridSearchCV(LogisticRegression(max_iter=3000, class_weight="balanced"), {"C": list(Cs)}, cv=5, scoring="balanced_accuracy").fit(Xtr, ytr).predict(Xte)
out_p = os.path.join(ROOT, "results", "tweets_controls.json"); res = json.load(open(out_p)) if os.path.exists(out_p) else {}
for task in ("emotion", "irony", "offensive"):
    r = res.setdefault(task, {})
    if "input_ngrams" in r: continue
    ttr, tte = text(task, "train") + text(task, "validation"), text(task, "test"); ytr = np.concatenate([Z[f"{task}_train_y"], Z[f"{task}_validation_y"]]); yte = Z[f"{task}_test_y"]
    assert len(ttr) == len(ytr) and len(tte) == len(yte)
    wv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2); cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
    Xtr = hstack([wv.fit_transform(ttr), cv.fit_transform(ttr)]).tocsr(); Xte = hstack([wv.transform(tte), cv.transform(tte)]).tocsr()
    r["input_ngrams"] = score(yte, fit(Xtr, ytr, Xte)); log(task, "input_ngrams", r["input_ngrams"]); json.dump(res, open(out_p, "w"), indent=1)
net = TweetSentiment()
for m in net.modules():                                                     # an untrained network of the same architecture
    if hasattr(m, "reset_parameters"): m.reset_parameters()
net.roberta.init_weights() if hasattr(net.roberta, "init_weights") else None
net.eval(); grab = {}
for name, mod in (("mid6", net.mid6), ("mid9", net.mid9), ("feat", net.feat)): mod.register_forward_hook(lambda m, i, o, name=name: grab.__setitem__(name, o))
def feats(ids):
    out = []
    for i in range(0, len(ids), 64):
        net(torch.from_numpy(ids[i:i + 64].astype(np.int64))); out.append(torch.cat([grab["feat"], grab["mid6"], grab["mid9"]], 1))
    return torch.cat(out).numpy()
rs = np.random.RandomState(0)
for task in ("emotion", "irony", "offensive"):
    r = res[task]
    if "untrained" in r: continue
    itr = np.concatenate([Z[f"{task}_train_ids"], Z[f"{task}_validation_ids"]]); ytr = np.concatenate([Z[f"{task}_train_y"], Z[f"{task}_validation_y"]])
    if len(itr) > 4000: keep = np.sort(rs.choice(len(itr), 4000, replace=False)); itr, ytr = itr[keep], ytr[keep]      # the untrained network is fitted on at most 4,000 tweets
    Xtr, Xte = feats(itr), feats(Z[f"{task}_test_ids"]); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    r["untrained"] = score(Z[f"{task}_test_y"], fit((Xtr - mu) / sd, ytr, (Xte - mu) / sd, Cs=(0.001, 0.01, 0.1))); r["untrained"]["n_fit"] = int(len(ytr))
    log(task, "untrained", r["untrained"]); json.dump(res, open(out_p, "w"), indent=1)
log("done")

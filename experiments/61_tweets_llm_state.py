"""Control for the tweet expert: how well does a general language model's own state read the same properties?

The paper reads emotion, irony and offensive language from the hidden layer of a tweet-sentiment classifier. A reviewer
asked for the control that decides whether that layer is special: a linear probe of a frozen general language model's
state on the tweet, fitted with the same labels. Here the tweet is given to the model as a user message (ChatML, no system
prompt), the state at the last position is taken at three depths, and the same class-balanced logistic regression as in
experiments 45 and 48 is fitted (penalty and depth chosen by cross-validation on the fitting tweets). For an equal
comparison the probe of the expert's last hidden layer is refitted on the same fitting tweets (at most 4,000 per task).

    python experiments/61_tweets_llm_state.py --llm Qwen/Qwen2.5-0.5B-Instruct     ->  results/tweets_llm_state.json
"""
import os, sys, json, time, argparse, warnings, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import balanced_accuracy_score
from transformers import AutoTokenizer, AutoModelForCausalLM
ap = argparse.ArgumentParser(); ap.add_argument("--llm", default="Qwen/Qwen2.5-0.5B-Instruct"); args = ap.parse_args(); short = args.llm.split("/")[-1]
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2"))); torch.set_grad_enabled(False); t0 = time.time(); rs = np.random.RandomState(0)
log = lambda *a: print(*a, f"{time.time() - t0:.0f}s", flush=True); Z = np.load(os.path.join(ROOT, "data", "tweets.npz"))
rtok = AutoTokenizer.from_pretrained("cardiffnlp/twitter-roberta-base-sentiment-latest")
tok = AutoTokenizer.from_pretrained(args.llm); tok.padding_side = "left"; llm = AutoModelForCausalLM.from_pretrained(args.llm, dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
nL = llm.config.num_hidden_layers; DEPTHS = [int(round(f * nL)) for f in (0.4, 0.6, 0.8)]
def states(ids):
    """Last-position residual state at each depth for every tweet (decoded from the expert's own token ids)."""
    texts = [f"<|im_start|>user\n{t}<|im_end|>\n<|im_start|>assistant\n" for t in rtok.batch_decode(ids.astype(np.int64), skip_special_tokens=True)]; out = []
    for i in range(0, len(texts), 32):
        hs = llm(**tok(texts[i:i + 32], return_tensors="pt", padding=True), output_hidden_states=True).hidden_states
        out.append(torch.stack([hs[d][:, -1].float() for d in DEPTHS], 1))
    return torch.cat(out).numpy()
def fit(Xtr, ytr, Cs):
    return GridSearchCV(LogisticRegression(max_iter=2000, class_weight="balanced"), {"C": list(Cs)}, cv=5, scoring="balanced_accuracy", n_jobs=2).fit(Xtr, ytr)
def boot(y, p, q):                                                             # paired bootstrap over test tweets of the difference in balanced accuracy
    v = []
    for _ in range(1000):
        i = rs.randint(0, len(y), len(y)); v.append(balanced_accuracy_score(y[i], p[i]) - balanced_accuracy_score(y[i], q[i]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
out_p = os.path.join(ROOT, "results", "tweets_llm_state.json"); res = json.load(open(out_p)) if os.path.exists(out_p) else {}; res.setdefault(short, {})
for task in ("emotion", "irony", "offensive"):
    itr = np.concatenate([Z[f"{task}_train_ids"], Z[f"{task}_validation_ids"]]); ytr = np.concatenate([Z[f"{task}_train_y"], Z[f"{task}_validation_y"]]); atr = np.concatenate([Z[f"{task}_train_a"], Z[f"{task}_validation_a"]])
    if len(itr) > 4000: keep = np.sort(rs.choice(len(itr), 4000, replace=False)); itr, ytr, atr = itr[keep], ytr[keep], atr[keep]
    yte = Z[f"{task}_test_y"]; Str, Ste = states(itr), states(Z[f"{task}_test_ids"]); log(task, "states", Str.shape)
    best = None
    for j, d in enumerate(DEPTHS):
        mu, sd = Str[:, j].mean(0), Str[:, j].std(0) + 1e-6; g = fit((Str[:, j] - mu) / sd, ytr, (0.001, 0.01, 0.1))
        if best is None or g.best_score_ > best[0]: best = (g.best_score_, d, g.predict((Ste[:, j] - mu) / sd), g.best_params_["C"])
    mu, sd = atr.mean(0), atr.std(0) + 1e-6; ga = fit((atr - mu) / sd, ytr, (0.001, 0.01, 0.1, 1.0)); pa = ga.predict((Z[f"{task}_test_a"] - mu) / sd)
    r = dict(n_fit=int(len(ytr)), n_test=int(len(yte)), llm_state=float(balanced_accuracy_score(yte, best[2])), llm_depth=int(best[1]), llm_layers=int(nL), llm_C=float(best[3]), llm_cv=float(best[0]),
             expert_hidden_same_fit=float(balanced_accuracy_score(yte, pa)), llm_minus_expert=float(balanced_accuracy_score(yte, best[2]) - balanced_accuracy_score(yte, pa)), llm_minus_expert_ci=boot(yte, best[2], pa))
    res[short][task] = r; log(task, r); json.dump(res, open(out_p, "w"), indent=1)
log("done")

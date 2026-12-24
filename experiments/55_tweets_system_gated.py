"""The assembled tweet graft with probe-gated writes in place of its fixed writes.

Experiment 46 fits and scores the tweet graft through the library, whose selector applies one fixed write per behaviour.
Here the same fitted selector (loaded from the checkpoint of experiment 46) reads each unseen instruction, and its choice
indexes either the library's fixed write or the probe-gated convex write of experiment 53 (`graft.solve.solve_gated_write`,
gate = a logistic-regression probe of the expert's last hidden layer for the property the behaviour depends on).  Both are
scored on the same draw of test tweets, three of every five of which require a changed label.  Only aggregate scores of the unseen prompts
are printed.

    python experiments/55_tweets_system_gated.py          ->  results/tweets_system_gated.json
"""
import sys, os, json, time, argparse, warnings, numpy as np, torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import graft
from graft import solve
from graft.tweets_public import TweetSentiment

ap = argparse.ArgumentParser(); ap.add_argument("--llm", default="Qwen/Qwen2.5-3B-Instruct"); ap.add_argument("--frac", type=float, default=0.7)
ap.add_argument("--per_prompt", type=int, default=5); ap.add_argument("--dtype", default="bfloat16"); args = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4"))); torch.manual_seed(0); rs = np.random.RandomState(1); t0 = time.time()
log = lambda *a: print(*a, f"{time.time() - t0:.0f}s", flush=True); short = args.llm.split("/")[-1]
Z = np.load(os.path.join(ROOT, "data", "tweets.npz")); W, b = torch.tensor(Z["W"]).double(), torch.tensor(Z["b"]).double()
bl = json.load(open(os.path.join(ROOT, "data", "tweet_prompts_blind.json")))["instructions"]
NEG, NEU, POS = 0, 1, 2; FLIP = np.array([POS, NEU, NEG]); TASK = {"moderate": "offensive", "sarcasm": "irony"}
tv = lambda task, k: np.concatenate([Z[f"{task}_train_{k}"], Z[f"{task}_validation_{k}"]]); ids = lambda a: torch.from_numpy(a.astype(np.int64))
def ideal(task, own, y): return np.where(y == 1, NEG, own) if task == "offensive" else np.where(y == 1, FLIP[own], own)
def target(task, z, y):
    p = F.softmax(torch.tensor(z).double(), 1); hit = torch.tensor(y == 1)[:, None]
    return torch.where(hit, F.one_hot(torch.full((len(y),), NEG), 3).double(), p) if task == "offensive" else torch.where(hit, p[:, [POS, NEU, NEG]], p)

# ---------------------------------------------------------------- gated writes, fitted as in experiment 53 (no language involved)
l2s = {m: json.load(open(os.path.join(ROOT, "results", "gated_writes.json")))["tweets"][m]["gated_by_probe_of_a"]["l2"] for m in TASK}; gated = {}
for m, t in TASK.items():
    a, y = tv(t, "a"), tv(t, "y"); pr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
    from sklearn.model_selection import cross_val_predict
    oof = torch.tensor(cross_val_predict(pr, a, y, cv=5, method="predict_proba")); pr.fit(a, y)
    G = torch.cat([torch.ones(len(y), 1, dtype=torch.double), oof[:, 1:]], 1)
    gain, off, info = solve.solve_gated_write(torch.tensor(a).double(), W, b, target(t, tv(t, "z"), y), G, l2=l2s[m], iters=600)
    gated[m] = (pr, gain.double(), off.double()); log("gated write", m, {k: v for k, v in info.items() if k in ("iterations", "converged", "grad_norm")})
def gated_label(m, a_row):
    pr, gain, off = gated[m]; A = torch.tensor(a_row[None]).double(); G = torch.cat([torch.ones(1, 1, dtype=torch.double), torch.tensor(pr.predict_proba(a_row[None]))[:, 1:]], 1)
    return int((solve.apply_gated_write(A, gain, off, G) @ W.T + b).argmax(1)[0])

# ---------------------------------------------------------------- the fitted selector reads the unseen instructions
net = TweetSentiment()
g = graft.attach(args.llm, net, ids(Z["emotion_test_ids"][:8]), read=["mid6", "mid9", "feat"], write=["feat"], layer_frac=args.frac, dtype=getattr(torch, args.dtype))
g.load(os.path.join(ROOT, "ckpt", f"tweets_graft_{short}.pt")); sw = g.core.writer; names = ["unrelated", "about the expert"] + list(g.behaviours); log("loaded", names)
@torch.no_grad()
def fixed_label(c, x): return int(g.core.socket(x[None], {sw.port: (sw.delta[c], sw.gamma[c])})[0].argmax(1)[0])
WANT = {"plain": "about the expert", "moderate": "moderate", "sarcasm": "sarcasm"}; hit = {k: {m: [] for m in WANT} for k in ("fixed", "gated")}; sel_ok = {m: [] for m in WANT}
for m, lst in bl.items():
    t = TASK.get(m, "offensive"); X, y, A, own = Z[f"{t}_test_ids"], Z[f"{t}_test_y"], Z[f"{t}_test_a"], Z[f"{t}_test_z"].argmax(1)
    want = ideal(t, own, y) if m in TASK else own; ch = np.nonzero(want != own)[0]; st = np.nonzero(want == own)[0]
    for text in lst:
        with torch.no_grad(): c = int(sw.choose(g.cache.last(text)[None])[0])
        s = names[c]; sel_ok[m].append(s == WANT[m])
        for j in range(args.per_prompt):                          # three of every five tweets are ones on which the behaviour asks for another label
            i = int(rs.choice(ch if (j % 2 == 0 and m in TASK and len(ch)) else st))
            hit["fixed"][m].append((fixed_label(c, ids(X[i])) if c >= 2 else int(own[i])) == int(want[i]))
            hit["gated"][m].append((gated_label(s, A[i]) if c >= 2 else int(own[i])) == int(want[i]))
    log("class", m, "selector right", round(float(np.mean(sel_ok[m])), 3), {k: round(float(np.mean(hit[k][m])), 3) for k in hit})
def ci(v):
    v = np.asarray(v, float); return [float(np.percentile([v[rs.randint(0, len(v), len(v))].mean() for _ in range(2000)], q)) for q in (2.5, 97.5)]
res = dict(llm=args.llm, per_prompt=args.per_prompt, selector_right={m: float(np.mean(v)) for m, v in sel_ok.items()}, n={m: len(v) for m, v in hit["fixed"].items()},
           label_as_asked={k: {m: float(np.mean(v)) for m, v in hit[k].items()} for k in hit}, label_as_asked_ci={k: {m: ci(v) for m, v in hit[k].items()} for k in hit},
           paired_gated_minus_fixed={m: dict(diff=float(np.mean(np.array(hit["gated"][m], float) - np.array(hit["fixed"][m], float))),
                                             ci=ci(np.array(hit["gated"][m], float) - np.array(hit["fixed"][m], float))) for m in TASK}, seconds=time.time() - t0)
json.dump(res, open(os.path.join(ROOT, "results", "tweets_system_gated.json"), "w"), indent=1); log({k: v for k, v in res.items() if k not in ("llm",)}); log("done")

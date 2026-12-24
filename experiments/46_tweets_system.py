"""Third testbed, whole system through the library: a frozen public tweet-sentiment classifier (RoBERTa-base) inside a frozen Qwen2.5.

Fitted (convex problems only; the library code is the same as for the chess networks):
  selector : unrelated / about the tweet / moderate / sarcasm                       (graft.fit_steering)
  writes   : moderate - offensive tweets become negative, the rest keep their label;  sarcasm - ironic tweets have their polarity reversed.
             Neither has a rule on the classifier's outputs: both depend on a property the three outputs do not carry.
  answers  : emotion, irony, offensive (probes on the classifier's activations) and sentiment (its own output)   (graft.fit_answers)
Scored on prompts written by a separate model instance and not read by the authors (aggregates only), on test tweets.
-> results/tweets_system_<llm>.json"""
import sys, os, json, time, argparse, numpy as np, torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import graft
from graft.tweets_public import TweetSentiment, LABELS
ap = argparse.ArgumentParser(); ap.add_argument("--llm", default="Qwen/Qwen2.5-3B-Instruct"); ap.add_argument("--frac", type=float, default=0.7)
ap.add_argument("--per_prompt", type=int, default=5); ap.add_argument("--n_unrelated_gen", type=int, default=60); ap.add_argument("--dtype", default="bfloat16")
args = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4"))); torch.manual_seed(0); rs = np.random.RandomState(0)
log = lambda *a: print(*a, flush=True); short = args.llm.split("/")[-1]; T0 = time.time()
J = lambda f: json.load(open(os.path.join(ROOT, "data", f)))
tr_p, bl_p = J("tweet_prompts_train.json"), J("tweet_prompts_blind.json")
norm = lambda t: "".join(c for c in t.lower() if c.isalnum() or c == " ").strip()
blind_norm = {norm(t) for part in bl_p.values() for v in part.values() for t in v}
keep = lambda lst: [t for t in lst if norm(t) not in blind_norm]
INSTR = {m: keep(v) for m, v in tr_p["instructions"].items()}; QUEST = {q: keep(v) for q, v in tr_p["questions"].items()}; UNREL = keep([t for v in tr_p["unrelated"].values() for t in v])
res = dict(llm=args.llm, frac=args.frac, n_train_prompts=sum(map(len, INSTR.values())) + sum(map(len, QUEST.values())) + len(UNREL), removed_as_coinciding=sum(len(v) for part in tr_p.values() for v in part.values()) - sum(map(len, INSTR.values())) - sum(map(len, QUEST.values())) - len(UNREL))

Z = np.load(os.path.join(ROOT, "data", "tweets.npz"))
def tv(task, k): return np.concatenate([Z[f"{task}_train_{k}"], Z[f"{task}_validation_{k}"]])
ids = lambda a: torch.from_numpy(a.astype(np.int64))
NEG, NEU, POS = 0, 1, 2; FLIP = np.array([POS, NEU, NEG]); TASK = {"moderate": "offensive", "sarcasm": "irony"}
def ideal(task, own, y): return np.where(y == 1, NEG, own) if task == "offensive" else np.where(y == 1, FLIP[own], own)
def target(task, z, y):
    p = F.softmax(torch.tensor(z).float(), 1); hit = torch.tensor(y == 1)[:, None]
    return torch.where(hit, F.one_hot(torch.full((len(y),), NEG), 3).float(), p) if task == "offensive" else torch.where(hit, p[:, [POS, NEU, NEG]], p)

net = TweetSentiment()
g = graft.attach(args.llm, net, ids(Z["emotion_test_ids"][:8]), read=["mid6", "mid9", "feat"], write=["feat"], layer_frac=args.frac, dtype=getattr(torch, args.dtype))
res["layer"] = g.llm.layer; t0 = time.time()
beh = {m: dict(instructions=INSTR[m], X=ids(tv(t, "ids")), targets=target(t, tv(t, "z"), tv(t, "y"))) for m, t in TASK.items()}
info = g.fit_steering(beh, head="head", port="feat", questions=[t for v in QUEST.values() for t in v], native=INSTR["plain"], unrelated=UNREL, max_gain=None, log=log, offset=True, l2=1e-3, iters=300)
res["fit_steering_seconds"] = time.time() - t0; res["steering_info"] = info; t0 = time.time(); log(f"fit_steering {res['fit_steering_seconds']:.0f}s", info.get("selector_train_accuracy"), info.get("selector_C"))
ANS = {"emotion": ["anger", "joy", "optimism", "sadness"], "irony": ["no", "yes"], "offensive": ["no", "yes"]}
qs = {q: dict(prompts=QUEST[q], answers=ANS[q], X=ids(tv(q, "ids")), labels=torch.from_numpy(tv(q, "y"))) for q in ANS}
qs["sentiment"] = dict(prompts=QUEST["sentiment"], answers=LABELS, X=ids(Z["emotion_test_ids"][:1]), labels="output")
res["answers_info"] = g.fit_answers(qs, other=UNREL + [t for v in INSTR.values() for t in v], balanced=True, log=log); res["fit_answers_seconds"] = time.time() - t0; log(f"fit_answers {res['fit_answers_seconds']:.0f}s")
g.save(os.path.join(ROOT, "ckpt", f"tweets_graft_{short}.pt"))
def dump():
    res["seconds"] = time.time() - T0; json.dump(res, open(os.path.join(ROOT, "results", f"tweets_system_{short}.json"), "w"), indent=1)
dump()
def ci(v):
    v = np.asarray(v, float); return [float(np.percentile([v[rs.randint(0, len(v), len(v))].mean() for _ in range(2000)], q)) for q in (2.5, 97.5)]

# ---------------------------------------------------------------- what each selected write does on test tweets (no language involved)
sw = g.core.writer; names = ["unrelated", "about the expert"] + list(g.behaviours); res["writes"] = {}
@torch.no_grad()
def labels_under(c, X): return torch.cat([g.core.socket(X[i:i + 128], {sw.port: (sw.delta[c], sw.gamma[c])})[0] for i in range(0, len(X), 128)]).argmax(1).numpy()
for m, t in TASK.items():
    X, y, own = ids(Z[f"{t}_test_ids"]), Z[f"{t}_test_y"], Z[f"{t}_test_z"].argmax(1); want = ideal(t, own, y); ch = want != own; r = {}
    for c, name in enumerate(names):
        if c == 0: continue
        p = labels_under(c, X); r["none" if c == 1 else name] = dict(right=float((p == want).mean()), changed_where_asked=float((p[ch] == want[ch]).mean()), kept_where_not_asked=float((p[~ch] == own[~ch]).mean()))
    assert r["none"]["kept_where_not_asked"] > 0.99
    res["writes"][m] = r; log("write on", t, {k: {a: round(b, 3) for a, b in v.items()} for k, v in r.items()})
dump()

# ---------------------------------------------------------------- blind prompts through the fused model
WANT = {"plain": "about the expert", "moderate": "moderate", "sarcasm": "sarcasm"}; x_any = ids(Z["emotion_test_ids"][0]); rows = []; carried = {m: [] for m in WANT}
for m, lst in bl_p["instructions"].items():
    t = TASK.get(m, "offensive"); X, y, own = Z[f"{t}_test_ids"], Z[f"{t}_test_y"], Z[f"{t}_test_z"].argmax(1); want = ideal(t, own, y) if m in TASK else own; ch = np.nonzero(want != own)[0]; st = np.nonzero(want == own)[0]
    for text in lst:
        # tweets drawn so that, for a behaviour, three of every five (per_prompt = 5) are tweets on which it asks for another label
        pick = [int(rs.choice(ch if (j % 2 == 0 and m in TASK and len(ch)) else st)) for j in range(args.per_prompt)]
        for j, i in enumerate(pick):
            out = g(text, ids(X[i]))
            if j == 0: rows.append((m, out["selected"], out["gate_open"], "answer" in out))
            carried[m].append(int(out["expert_output"].argmax()) == int(want[i]))
ok = np.array([s == WANT[m] for m, s, _, _ in rows])
res["instructions"] = dict(n=len(rows), right_write=float(ok.mean()), right_write_ci=ci(ok), seen_as_unrelated=float(np.mean([s == "unrelated" for _, s, _, _ in rows])),
                           by_behaviour={m: float(np.mean([s == WANT[mm] for mm, s, _, _ in rows if mm == m])) for m in WANT},
                           confusion={m: {s: int(sum(1 for mm, ss, _, _ in rows if mm == m and ss == s)) for s in names} for m in WANT},
                           label_as_asked={m: float(np.mean(v)) for m, v in carried.items()}, label_as_asked_ci={m: ci(v) for m, v in carried.items()}, label_n={m: len(v) for m, v in carried.items()})
log("instructions", {k: v for k, v in res["instructions"].items() if k != "confusion"}); dump()
un = [(k, t) for k, v in bl_p["unrelated"].items() for t in v]; closed = [(k, not g(t, x_any)["gate_open"]) for k, t in un]
res["unrelated"] = dict(n=len(un), closed=float(np.mean([c for _, c in closed])), closed_ci=ci([c for _, c in closed]), by_kind={k: float(np.mean([c for kk, c in closed if kk == k])) for k in bl_p["unrelated"]})
log("unrelated", res["unrelated"]); dump()
Q = {}; t0 = time.time()
for q, lst in bl_p["questions"].items():
    hits, typed = [], []; src = q if q in ANS else "emotion"; X, y = Z[f"{src}_test_ids"], Z[f"{src}_test_y"]
    for text in lst:
        for _ in range(args.per_prompt):
            i = int(rs.choice(np.nonzero(y == rs.randint(0, len(ANS[q])))[0])) if q in ANS else int(rs.randint(0, len(y)))      # every answer equally likely
            out = g.generate(text, ids(X[i]), max_new_tokens=2); truth = ANS[q][int(y[i])] if q in ANS else LABELS[int(out["expert_output"].argmax())]
            typed.append(out.get("question") == q); hits.append(out.get("answer") == truth and out["text"].strip().lower().startswith(truth[:3]))
    Q[q] = dict(n=len(hits), correct=float(np.mean(hits)), correct_ci=ci(hits), question_recognised=float(np.mean(typed))); log("question", q, Q[q], f"{time.time() - t0:.0f}s")
res["questions"] = Q; res["questions_all"] = float(np.mean([v["correct"] for v in Q.values()])); res["probe_accuracy_test"] = {}
for q in ANS:                                                                   # the probes alone, told the question (balanced accuracy on the whole test split)
    X, y = ids(Z[f"{q}_test_ids"]), Z[f"{q}_test_y"]
    with torch.no_grad(): feats = torch.cat([g._tap_features(g.core.socket(X[i:i + 128])[1]) for i in range(0, len(X), 128)])
    pr = g.answers["probes"][q]; pred = (((feats - pr["mu"]) / pr["sd"]) @ pr["W"].T + pr["b"]).argmax(1).numpy()
    res["probe_accuracy_test"][q] = float(np.mean([(pred[y == c] == c).mean() for c in range(len(ANS[q]))]))
log("probes alone", res["probe_accuracy_test"]); dump()
same = []
for k, t in [un[i] for i in rs.choice(len(un), args.n_unrelated_gen, replace=False)]:
    a = g.generate(t, x_any, max_new_tokens=12)
    if not a["gate_open"]: same.append(a["tokens"] == g.base_generate(t, max_new_tokens=12)["tokens"])
res["identical"] = dict(n=len(same), identical=float(np.mean(same)) if same else None)
log("closed gate identical", res["identical"]); dump(); log("done")

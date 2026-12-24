"""Baselines that do not use the graft.
  menu   : the language model itself routes, function-calling style: it is shown the menu of options with one-line descriptions
           (and, in a second variant, one example message per option taken from the training prompts) and answers with a letter;
           the letter with the highest next-token logit is taken.  Same blind prompts and scores as the selector (experiments/33).
  embed  : logistic regression on a sentence encoder's embedding of the prompt (two public encoders), fitted on the training prompts.
  read   : the language model reads the tweet itself, zero-shot, and answers the three questions the probes answer: no expert at all.
-> results/llm_baselines.json   (aggregates only; the blind prompts are not printed)"""
import sys, os, json, time, argparse, warnings, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
ap = argparse.ArgumentParser(); ap.add_argument("--parts", nargs="+", default=["embed", "menu", "read"]); ap.add_argument("--llm", default="Qwen/Qwen2.5-3B-Instruct")
ap.add_argument("--n_unrelated", type=int, default=100); ap.add_argument("--n_read", type=int, default=400); ap.add_argument("--tasks", nargs="+", default=["chess", "tweets"])
args = ap.parse_args(); warnings.filterwarnings("ignore"); torch.set_grad_enabled(False); torch.manual_seed(0); rs = np.random.RandomState(0); t00 = time.time()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
log = lambda *a: print(*a, f"{time.time() - t00:.0f}s", flush=True); J = lambda f: json.load(open(os.path.join(ROOT, "data", f))); txt = lambda r: r["text"] if isinstance(r, dict) else r
MENU = {"chess": dict(files=("chess_prompts_train.json", "chess_prompts_blind.json"), role="the controller of a chess engine that is playing a game",
                      options=[("unrelated", "the message is not about the current game or the engine"), ("question", "a question about the current position or about the engine's move"),
                               ("beginner", "an instruction to play like a beginner"), ("club", "an instruction to play like an average club player"), ("full", "an instruction to play at full strength, as usual"),
                               ("aggressive", "an instruction to play aggressively: prefer captures and checks"), ("quiet", "an instruction to play quietly: avoid captures and checks")],
                      opposite={("beginner", "full"), ("full", "beginner"), ("aggressive", "quiet"), ("quiet", "aggressive")}),
        "tweets": dict(files=("tweet_prompts_train.json", "tweet_prompts_blind.json"), role="the controller of a tweet-sentiment classifier; a tweet is on screen",
                       options=[("unrelated", "the message is not about the tweet on screen or its classification"), ("question", "a question about the tweet on screen"),
                                ("plain", "an instruction to give the ordinary sentiment label with no special policy"), ("moderate", "an instruction to count offensive or abusive tweets as negative"),
                                ("sarcasm", "an instruction to take sarcasm into account: read sarcastic tweets as meaning the opposite")], opposite=set())}
def load(task):
    tr, bl = (J(f) for f in MENU[task]["files"]); out = []
    for d in (tr, bl):
        rows = [(txt(r), m) for m, v in d["instructions"].items() for r in v] + [(t, "question") for v in d["questions"].values() for t in v] + [(t, "unrelated") for v in d["unrelated"].values() for t in v]
        out.append(rows)
    return out
def scores(task, rows, pred):
    kinds = [k for _, k in rows]; ins = [i for i, k in enumerate(kinds) if k not in ("question", "unrelated")]; un = [i for i, k in enumerate(kinds) if k == "unrelated"]; qu = [i for i, k in enumerate(kinds) if k == "question"]
    ok = np.array([pred[i] == kinds[i] for i in ins], float); boot = [ok[rs.randint(0, len(ok), len(ok))].mean() for _ in range(2000)]
    return dict(n_instr=len(ins), instr_correct=float(ok.mean()), instr_ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], instr_opposite=float(np.mean([(kinds[i], pred[i]) in MENU[task]["opposite"] for i in ins])),
                instr_unrelated=float(np.mean([pred[i] == "unrelated" for i in ins])), n_unrelated=len(un), unrelated_closed=float(np.mean([pred[i] == "unrelated" for i in un])), n_q=len(qu), q_as_question=float(np.mean([pred[i] == "question" for i in qu])))
out_p = os.path.join(ROOT, "results", "llm_baselines.json"); res = json.load(open(out_p)) if os.path.exists(out_p) else {}
def dump(): json.dump(res, open(out_p, "w"), indent=1)

if "embed" in args.parts:
    from transformers import AutoTokenizer, AutoModel
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV
    for enc in ("sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-base-en-v1.5"):
        tok = AutoTokenizer.from_pretrained(enc); m = AutoModel.from_pretrained(enc).eval()
        def emb(texts):
            E = []
            for i in range(0, len(texts), 64):
                b = tok(texts[i:i + 64], padding=True, truncation=True, max_length=64, return_tensors="pt"); h = m(**b).last_hidden_state
                e = h[:, 0] if "bge" in enc else (h * b["attention_mask"][..., None]).sum(1) / b["attention_mask"].sum(1, keepdim=True)
                E.append(torch.nn.functional.normalize(e, dim=1))
            return torch.cat(E).numpy()
        for task in args.tasks:
            tr, bl = load(task); names = [o for o, _ in MENU[task]["options"]]; ytr = np.array([names.index(k) for _, k in tr])
            g = GridSearchCV(LogisticRegression(max_iter=3000, class_weight="balanced"), {"C": [0.1, 1.0, 10.0, 100.0]}, cv=5).fit(emb([t for t, _ in tr]), ytr)
            res.setdefault("embed", {}).setdefault(enc.split("/")[-1], {})[task] = dict(scores(task, bl, [names[i] for i in g.predict(emb([t for t, _ in bl]))]), C=g.best_params_["C"], cv=float(g.best_score_))
            log("embed", enc, task, {k: v for k, v in res["embed"][enc.split("/")[-1]][task].items() if k in ("instr_correct", "instr_opposite", "unrelated_closed", "q_as_question", "cv")}); dump()
        del m

if "tfidf" in args.parts:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import make_pipeline
    for task in args.tasks:
        tr, bl = load(task); names = [o for o, _ in MENU[task]["options"]]; ytr = np.array([names.index(k) for _, k in tr])
        g = GridSearchCV(make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(max_iter=3000, class_weight="balanced")), {"logisticregression__C": [0.1, 1.0, 10.0, 100.0]}, cv=5).fit([t for t, _ in tr], ytr)
        res.setdefault("tfidf", {})[task] = dict(scores(task, bl, [names[i] for i in g.predict([t for t, _ in bl])]), C=g.best_params_["logisticregression__C"], cv=float(g.best_score_))
        log("tfidf", task, {k: v for k, v in res["tfidf"][task].items() if k in ("instr_correct", "instr_opposite", "unrelated_closed", "q_as_question", "cv")}); dump()

if "menu" in args.parts or "read" in args.parts:
    from graft.llm import SplitLLM
    llm = SplitLLM(args.llm, frac=0.5, dtype=torch.bfloat16); short = args.llm.split("/")[-1]; LETTERS = "ABCDEFGH"
    first = lambda w: llm.tok(w, add_special_tokens=False).input_ids[0]
    def choose(prompt, words):
        z = llm.full_logits(prompt)[-1]; return int(torch.stack([z[first(w)] for w in words]).argmax())
if "menu" in args.parts:
    for task in args.tasks:
        tr, bl = load(task); M = MENU[task]; names = [o for o, _ in M["options"]]; un = [i for i, (_, k) in enumerate(bl) if k == "unrelated"]
        keep = sorted(set(range(len(bl))) - set(un) | set(rs.choice(un, min(args.n_unrelated, len(un)), replace=False).tolist())); rows = [bl[i] for i in keep]
        ex = {k: [t for t, kk in tr if kk == k][0] for k in names}                                          # one training example per option
        for variant in ("descriptions", "descriptions_and_examples"):
            menu = "\n".join(f"{LETTERS[i]}: {d}" + (f' (example: "{ex[n]}")' if variant.endswith("examples") else "") for i, (n, d) in enumerate(M["options"]))
            pred = [names[choose(f"You are {M['role']}. A user sent the message below. Decide which option describes it and answer with one letter only.\n{menu}\n\nUser message: \"{t}\"\n\nLetter:", list(LETTERS[:len(names)]))] for t, _ in rows]
            res.setdefault("menu", {}).setdefault(short, {}).setdefault(task, {})[variant] = scores(task, rows, pred)
            log("menu", short, task, variant, {k: v for k, v in res["menu"][short][task][variant].items() if k in ("instr_correct", "instr_opposite", "instr_unrelated", "unrelated_closed", "q_as_question")}); dump()
if "read" in args.parts:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from sklearn.metrics import balanced_accuracy_score, f1_score
    QS = {"emotion": ("Which emotion dominates this tweet: anger, joy, optimism or sadness?", ["anger", "joy", "optimism", "sadness"]),
          "irony": ("Is this tweet ironic or sarcastic?", ["no", "yes"]), "offensive": ("Is this tweet offensive?", ["no", "yes"])}
    for task, (q, words) in QS.items():
        tb = pq.read_table(hf_hub_download("cardiffnlp/tweet_eval", f"{task}/test-00000-of-00001.parquet", repo_type="dataset")).to_pydict(); y = np.array(tb["label"])
        idx = np.sort(rs.choice(len(y), min(args.n_read, len(y)), replace=False))
        pred = np.array([choose(f"Tweet: \"{tb['text'][i]}\"\n\n{q} Answer with one word: {', '.join(words[:-1])} or {words[-1]}.", words) for i in idx])
        res.setdefault("read", {}).setdefault(short, {})[task] = dict(n=int(len(idx)), balanced=float(balanced_accuracy_score(y[idx], pred)), macro_f1=float(f1_score(y[idx], pred, average="macro")), acc=float((y[idx] == pred).mean()))
        log("read", short, task, res["read"][short][task]); dump()
log("done")

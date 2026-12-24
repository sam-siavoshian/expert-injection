"""Routing and reading with the same five-class training set, two representations.

Classes: unrelated / question / win / lose / even, trained on everything the final system is trained on
(v1 + v2 instructions, v2 questions, v2 unrelated prompts).  Representations: TF-IDF of the words, and the
language model's residual state at the bridge block (cached by experiments/22 --five).  Scored on the blind
instructions, blind questions and blind unrelated prompts.  Aggregates only.
"""
import sys, os, json, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import control, fused, prompts
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
short = "SmolLM2-360M-Instruct"
prompts.use_more_training_phrasings(); prompts.use_v2_training_phrasings(ROOT); prompts.use_v2_questions_unrelated(ROOT)
D = fused.add_labels(control.load_positions(ROOT))
tr = fused.Sampler(D, "train", seed=0); tr.all_texts(max_iq=1200)
CLS = {"none": 0, "question": 1, "win": 2, "lose": 3, "even": 4}
lab = {}
for qt in tr.qtypes:
    for q in prompts.QUESTIONS[qt]["train"]:
        lab[q] = 1
for t in tr.unrel:
    lab[t] = 0
for t, m in tr.instr:
    lab[t] = CLS[m]
for t, m, _ in tr.iq_pairs:
    lab[t] = CLS[m]
items = sorted(lab.items()); texts = [t for t, _ in items]; y = np.array([c for _, c in items])
blind = json.load(open(os.path.join(ROOT, "data", "phrasings_blind_test.json")))
un = json.load(open(os.path.join(ROOT, "data", "unrelated_blind.json")))
qb = json.load(open(os.path.join(ROOT, "data", "questions_blind.json")))
TEST = {"instructions": ([r["text"] for m in ("win", "lose", "even") for r in blind[m]], [CLS[m] for m in ("win", "lose", "even") for _ in blind[m]]),
        "questions": ([t for lst in qb.values() for t in lst], None), "unrelated": ([t for lst in un.values() for t in lst], None)}
for k, lst in un.items():
    TEST["unrelated/" + k] = (list(lst), None)
STATES = torch.load(os.path.join(ROOT, "cache", f"select_states_{short}.pt"))
need = [t for t in texts + [t for k in TEST for t in TEST[k][0]] if t not in STATES]
if need:
    from graft.llm import SplitLLM
    torch.set_num_threads(2)
    llm = SplitLLM("HuggingFaceTB/" + short, frac=0.5625)
    with torch.no_grad():
        for t in need:
            ids = llm.tok(llm.format(t), return_tensors="pt", add_special_tokens=False).input_ids
            STATES[t] = llm.model(input_ids=ids, output_hidden_states=True).hidden_states[llm.layer][0, -1].clone()
    torch.save(STATES, os.path.join(ROOT, "cache", f"select_states_{short}.pt"))
    print("computed", len(need), "missing states", flush=True)
rs = np.random.RandomState(0)
ci = lambda v: [float(np.percentile([np.asarray(v, float)[rs.randint(0, len(v), len(v))].mean() for _ in range(2000)], q)) for q in (2.5, 97.5)]
res = {"n_train": int(len(y)), "per_class": np.bincount(y).tolist()}
for name in ("tfidf", "llm_state"):
    if name == "tfidf":
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1).fit(texts)
        f = lambda L: vec.transform(L)
    else:
        if any(t not in STATES for t in texts):
            print("missing states:", sum(t not in STATES for t in texts)); continue
        sc = StandardScaler().fit(torch.stack([STATES[t] for t in texts]).numpy())
        f = lambda L: sc.transform(torch.stack([STATES[t] for t in L]).numpy())
    clf = LogisticRegressionCV(Cs=[1e-3, 1e-2, 1e-1, 1, 10] if name == "llm_state" else [1, 10, 100], cv=5, max_iter=3000, n_jobs=4, class_weight="balanced").fit(f(texts), y)
    r = {}
    p = clf.predict(f(TEST["instructions"][0])); yt = np.array(TEST["instructions"][1])
    r["instruction_class_correct"] = float((p == yt).mean()); r["instruction_class_correct_ci"] = ci(p == yt)
    r["instruction_opposite"] = float(np.mean([(a == 2 and b == 3) or (a == 3 and b == 2) for a, b in zip(yt, p) if a in (2, 3)]))
    r["instruction_seen_as_unrelated"] = float((p == 0).mean())
    p = clf.predict(f(TEST["questions"][0])); r["question_gate_open"] = float((p != 0).mean()); r["question_no_write"] = float(np.isin(p, [0, 1, 2]).mean()); r["question_class_correct"] = float((p == 1).mean())
    for k in TEST:
        if k.startswith("unrelated"):
            p = clf.predict(f(TEST[k][0])); r[k.replace("/", "_") + "_closed"] = float((p == 0).mean())
            if k == "unrelated":
                r["unrelated_closed_ci"] = ci(p == 0)
    res[name] = r
    print(name, json.dumps(r), flush=True)
json.dump(res, open(os.path.join(ROOT, "results", "route_compare.json"), "w"), indent=1)
print("done")

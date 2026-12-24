"""One router for two experts.  The separately trained gates of experiments/23 collide: each opens on the other
expert's prompts, which it never saw as negatives.  Here a single logistic regression on the language model's
state has one more class, "image expert", fitted on the image bridge's 18 training questions together with the
final system's selector data.  At most one expert can then be chosen, so the composition condition holds by
construction; what is measured is whether the right one is.  Aggregates only."""
import sys, os, json, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import control, fused, prompts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
short = "SmolLM2-360M-Instruct"; torch.set_num_threads(2)
prompts.use_more_training_phrasings(); prompts.use_v2_training_phrasings(ROOT); prompts.use_v2_questions_unrelated(ROOT)
sp = os.path.join(ROOT, "cache", f"select_states_{short}.pt"); STATES = torch.load(sp)
sp2 = os.path.join(ROOT, "cache", f"joint_states_{short}.pt"); EXTRA = torch.load(sp2) if os.path.exists(sp2) else {}
_llm = []
@torch.no_grad()
def state(text):
    if text in STATES: return STATES[text]
    if text not in EXTRA:
        if not _llm:
            from graft.llm import SplitLLM
            _llm.append(SplitLLM("HuggingFaceTB/" + short, frac=0.5625))
        llm = _llm[0]; ids = llm.tok(llm.format(text), return_tensors="pt", add_special_tokens=False).input_ids
        EXTRA[text] = llm.model(input_ids=ids, output_hidden_states=True).hidden_states[llm.layer][0, -1].clone()
    return EXTRA[text]
D = fused.add_labels(control.load_positions(ROOT)); tr = fused.Sampler(D, "train", seed=0); tr.all_texts(max_iq=1200)
CLS = {"none": 0, "question": 1, "win": 2, "lose": 3, "even": 4}; IMG = 5
lab = {}
for qt in tr.qtypes:
    for q in prompts.QUESTIONS[qt]["train"]: lab[q] = 1
for t in tr.unrel: lab[t] = 0
for t, m in tr.instr: lab[t] = CLS[m]
for t, m, _ in tr.iq_pairs: lab[t] = CLS[m]
eu = torch.load(os.path.join(ROOT, "ckpt", f"eurosat_bridge_{short}.pt"))
img_tr, img_te = list(eu["questions_train"]), list(eu["questions_test"])
blind = json.load(open(os.path.join(ROOT, "data", "phrasings_blind_test.json")))
un = json.load(open(os.path.join(ROOT, "data", "unrelated_blind.json")))
qb = json.load(open(os.path.join(ROOT, "data", "questions_blind.json")))
B_inst = [(r["text"], CLS[m]) for m in ("win", "lose", "even") for r in blind[m]]
B_un = [t for k in un for t in un[k]]; B_q = [t for lst in qb.values() for t in lst]
items = sorted(lab.items())
H0 = torch.stack([state(t) for t, _ in items]).numpy(); y0 = np.array([c for _, c in items])
Himg = torch.stack([state(t) for t in img_tr + img_te]).numpy()
Hb = {k: torch.stack([state(t) for t in v]).numpy() for k, v in dict(inst=[t for t, _ in B_inst], un=B_un, q=B_q).items()}
torch.save(EXTRA, sp2)
def fit(Himg_train):
    H = np.concatenate([H0, Himg_train]); y = np.concatenate([y0, np.full(len(Himg_train), IMG)])
    sc = StandardScaler().fit(H); clf = LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced").fit(sc.transform(H), y)
    return lambda X: clf.predict(sc.transform(X))
rs = np.random.RandomState(0)
ci = lambda v: [float(np.percentile([np.asarray(v, float)[rs.randint(0, len(v), len(v))].mean() for _ in range(2000)], q)) for q in (2.5, 97.5)]
pred = fit(Himg[:len(img_tr)])
pi, pu, pq, pim = pred(Hb["inst"]), pred(Hb["un"]), pred(Hb["q"]), pred(Himg[len(img_tr):])
yi = np.array([c for _, c in B_inst])
res = dict(n_train=int(len(y0) + len(img_tr)), n_image_train=len(img_tr),
           blind_instructions=dict(n=len(yi), right_write=float((pi == yi).mean()), right_write_ci=ci(pi == yi), to_game_expert=float(np.isin(pi, [1, 2, 3, 4]).mean()), to_image_expert=float((pi == IMG).mean())),
           blind_game_questions=dict(n=len(pq), to_game_expert=float(np.isin(pq, [1, 2, 3, 4]).mean()), to_image_expert=float((pq == IMG).mean()), no_write=float(np.isin(pq, [0, 1, 2, 5]).mean())),
           image_questions_unseen=dict(n=len(pim), to_image_expert=float((pim == IMG).mean()), to_game_expert=float(np.isin(pim, [1, 2, 3, 4]).mean())),
           unrelated_blind=dict(n=len(pu), to_no_expert=float((pu == 0).mean()), to_no_expert_ci=ci(pu == 0), to_image_expert=float((pu == IMG).mean())))
# leave-one-out over all 24 image questions: each is routed by a router that never saw it
loo = []
for i in range(len(Himg)):
    p = fit(np.delete(Himg, i, axis=0))(Himg[i:i + 1])[0]; loo.append(int(p))
res["image_questions_leave_one_out"] = dict(n=len(loo), to_image_expert=float(np.mean([p == IMG for p in loo])), to_game_expert=float(np.mean([p in (1, 2, 3, 4) for p in loo])), to_no_expert=float(np.mean([p == 0 for p in loo])))
json.dump(res, open(os.path.join(ROOT, "results", "joint_router.json"), "w"), indent=1)
print(json.dumps(res)); print("done")

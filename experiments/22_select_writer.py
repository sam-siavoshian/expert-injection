"""Fit the selecting writer: two convex problems, no gradient steps through the language model.

  prototypes : the solved last-layer writes for *lose* and *even* (experiments/14); class 0 and *win* are "no write"
  selector   : multinomial logistic regression on the language model's state at the bridge block, over
               {leave alone, win, lose, even}, trained on every prompt the full system is trained on
               (instructions, instruction + question, bare questions, unrelated prompts)
Then scores it on the blind benchmark (write path only) and saves ckpt/select_writer_<llm>.pt.
"""
import sys, os, json, argparse, random, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import control, fused, prompts
from graft.llm import SplitLLM
from graft.textcache import TextCache
from graft.bridge import SelectWriter, ExpertSocket
from graft.expert import C4Policy
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
ap = argparse.ArgumentParser()
ap.add_argument("--llm", default="HuggingFaceTB/SmolLM2-360M-Instruct")
ap.add_argument("--five", action="store_true", help="five classes (unrelated / question / win / lose / even), trained with the v2 questions and unrelated prompts; also serves as the gate")
args = ap.parse_args()
torch.set_num_threads(4)
prompts.use_more_training_phrasings()
print("added v2 phrasings:", prompts.use_v2_training_phrasings(ROOT), flush=True)
if args.five:
    print("added v2 questions, unrelated:", prompts.use_v2_questions_unrelated(ROOT), flush=True)
llm = SplitLLM(args.llm, frac=0.5625); short = args.llm.split("/")[-1]
sp = os.path.join(ROOT, "cache", f"select_states_{short}.pt")
STATES = torch.load(sp) if os.path.exists(sp) else {}
@torch.no_grad()
def state(text):
    """Residual state entering the bridge block at the position being generated (no keys/values are stored)."""
    if text not in STATES:
        ids = llm.tok(llm.format(text), return_tensors="pt", add_special_tokens=False).input_ids
        STATES[text] = llm.model(input_ids=ids, output_hidden_states=True).hidden_states[llm.layer][0, -1].clone()
    return STATES[text]
D = fused.add_labels(control.load_positions(ROOT))
tr = fused.Sampler(D, "train", seed=0)
texts = tr.all_texts(max_iq=1200)
CLS = {"none": 0, "question": 1, "win": 2, "lose": 3, "even": 4} if args.five else {"none": 0, "question": 0, "win": 1, "lose": 2, "even": 3}
NC = max(CLS.values()) + 1; NOWRITE = [c for c in range(NC) if c not in (CLS["lose"], CLS["even"])]; TAG = "select5" if args.five else "select_writer"
lab = {}
for qt in tr.qtypes:
    for q in prompts.QUESTIONS[qt]["train"]:
        lab[q] = CLS["question"]
for t in tr.unrel:
    lab[t] = 0
for t, m in tr.instr:
    lab[t] = CLS[m]
for t, m, _ in tr.iq_pairs:
    lab[t] = CLS[m]
items = sorted(lab.items())
H = torch.stack([state(t) for t, _ in items]).numpy(); torch.save(STATES, sp); y = np.array([c for _, c in items])
print("selector training prompts:", len(y), "per class", np.bincount(y), flush=True)
sc = StandardScaler().fit(H)
clf = LogisticRegressionCV(Cs=[1e-3, 1e-2, 1e-1, 1], cv=5, max_iter=3000, n_jobs=4, class_weight="balanced").fit(sc.transform(H), y)
C_ = float(np.ravel(clf.C_)[0])
print("chosen C:", C_, "train accuracy:", float((clf.predict(sc.transform(H)) == y).mean()), flush=True)
cw = torch.load(os.path.join(ROOT, "ckpt", "convex_writes.pt"))
w = SelectWriter(llm.d, "fc1", 256, NC)
with torch.no_grad():
    w.norm.mu.copy_(torch.tensor(sc.mean_, dtype=torch.float32)); w.norm.sd.copy_(torch.tensor(sc.scale_, dtype=torch.float32))
    Wc = torch.zeros(NC, llm.d); bc = torch.full((NC,), -1e9)
    for j, c in enumerate(clf.classes_):
        Wc[c] = torch.tensor(clf.coef_[j], dtype=torch.float32); bc[c] = float(clf.intercept_[j])
    w.sel.weight.copy_(Wc); w.sel.bias.copy_(bc)
    for m in ("lose", "even"):
        w.gamma[CLS[m]] = cw[m]["gamma"].float(); w.delta[CLS[m]] = cw[m]["delta"].float()
torch.save(w.state_dict(), os.path.join(ROOT, "ckpt", f"{TAG}_{short}.pt"))

# ---- write path alone on the blind benchmark and on unrelated prompts (aggregates only)
e = C4Policy(); e.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", "c4_expert.pt"))); e.eval()
socket = ExpertSocket(e, D["X"][:512], write_ports=["fc1"], read_taps=[])
te = (D["split"] == 2).nonzero().squeeze(1)[:4000]
te = te[(D["sets"]["win"][te] != D["sets"]["lose"][te]).any(1)]
X, legal = D["X"][te], D["legal"][te]
MODES = ["win", "lose", "even"]
rs = np.random.RandomState(0)
@torch.no_grad()
def play(text):
    h = state(text)[None]; k = int(w.choose(h)[0])
    mods = {"fc1": (w.delta[k][None].expand(len(X), -1), w.gamma[k][None].expand(len(X), -1))}
    return socket(X, mods)[0].masked_fill(~legal, -1e9).argmax(1), k
blind = json.load(open(os.path.join(ROOT, "data", "phrasings_blind_test.json")))
rows = []
for m in MODES:
    for r in blind[m]:
        act, k = play(r["text"])
        inset = {mm: float(D["sets"][mm][te].bool()[torch.arange(len(act)), act].float().mean()) for mm in MODES}
        rows.append(dict(mode=m, cat=r["cat"], acc=inset[m], k=k, win=inset["win"], lose=inset["lose"]))
ci = lambda v: [float(np.percentile([np.asarray(v, float)[rs.randint(0, len(v), len(v))].mean() for _ in range(2000)], q)) for q in (2.5, 97.5)]
res = dict(llm=args.llm, n_selector_train=int(len(y)), C=C_,
           followed=float(np.mean([r["acc"] > 0.7 for r in rows])), followed_ci=ci([r["acc"] > 0.7 for r in rows]),
           mean=float(np.mean([r["acc"] for r in rows])), mean_ci=ci([r["acc"] for r in rows]),
           by_mode={m: dict(mean=float(np.mean([r["acc"] for r in rows if r["mode"] == m])), followed=float(np.mean([r["acc"] > 0.7 for r in rows if r["mode"] == m]))) for m in MODES},
           followed_by_cat={c: float(np.mean([r["acc"] > 0.7 for r in rows if r["cat"] == c])) for c in sorted({r["cat"] for r in rows})},
           opposite=float(np.mean([(r["lose"] > 0.7) if r["mode"] == "win" else (r["win"] > 0.7) for r in rows if r["mode"] != "even"])),
           ignored_lose_even=float(np.mean([r["k"] in NOWRITE for r in rows if r["mode"] != "win"])))
un = json.load(open(os.path.join(ROOT, "data", "unrelated_blind.json")))
with torch.no_grad():
    res["unrelated_no_write"] = {k: float(np.mean([int(w.choose(state(t)[None])[0]) in NOWRITE for t in lst])) for k, lst in un.items()}
    res["unrelated_gate_closed"] = {k: float(np.mean([int(w.choose(state(t)[None])[0]) == 0 for t in lst])) for k, lst in un.items()}
    res["unrelated_gate_closed_all"] = float(np.mean([int(w.choose(state(t)[None])[0]) == 0 for lst in un.values() for t in lst]))
    res["blind_instructions_gate_open"] = float(np.mean([int(w.choose(state(r["text"])[None])[0]) != 0 for m in MODES for r in blind[m]]))
    qb = os.path.join(ROOT, "data", "questions_blind.json")
    if os.path.exists(qb):
        QB = json.load(open(qb))
        res["blind_questions"] = {qt: dict(gate_open=float(np.mean([int(w.choose(state(t)[None])[0]) != 0 for t in lst])),
                                           no_write=float(np.mean([int(w.choose(state(t)[None])[0]) in NOWRITE for t in lst]))) for qt, lst in QB.items()}
    qs = [q for qt in prompts.QUESTIONS for q in prompts.QUESTIONS[qt]["test"]]
    res["unseen_questions_no_write"] = float(np.mean([int(w.choose(state(t)[None])[0]) in NOWRITE for t in qs]))
print(json.dumps(res), flush=True)
json.dump(res, open(os.path.join(ROOT, "results", f"{TAG}_{short}.json"), "w"), indent=1)
print("done")

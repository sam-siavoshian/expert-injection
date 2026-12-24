"""The convex graft: the whole system with no gradient step through either network.

  router   : multinomial logistic regression on the language model's state  (the five-class selector of
             experiments/22 --five: unrelated / question / win / lose / even)          [convex]
  write    : solved last-layer gain and offset for the selected behaviour (experiments/14)   [convex]
  question : multinomial logistic regression on the same state over {none, move, value, worst, tactic} [convex]
  read     : one multinomial logistic regression per question type on the frozen expert's activations
             (last hidden layer, or all read taps concatenated)                         [convex]
  delivery : the answer is written as a logit offset on the first generated token (a write at the language
             model's last layer, where its logits are affine in the write)              [closed form]
The question "which column will you play" needs no probe: the answer is the steered expert's own move.
Scored on the blind questions (never read; aggregates only), on the development questions, and timed."""
import sys, os, json, time, numpy as np, torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import control, fused, prompts
from graft.bridge import ExpertSocket, SelectWriter
from graft.expert import C4Policy
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
short = "SmolLM2-360M-Instruct"; torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2"))); torch.manual_seed(0)
log = lambda *a: print(*a, flush=True)
dev_q = {qt: list(prompts.QUESTIONS[qt]["test"]) for qt in prompts.QUESTIONS}
prompts.use_more_training_phrasings(); prompts.use_v2_training_phrasings(ROOT); prompts.use_v2_questions_unrelated(ROOT)
STATES = torch.load(os.path.join(ROOT, "cache", f"select_states_{short}.pt"))
EXTRA_P = os.path.join(ROOT, "cache", f"joint_states_{short}.pt"); EXTRA = torch.load(EXTRA_P) if os.path.exists(EXTRA_P) else {}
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
D = fused.add_labels(control.load_positions(ROOT)); QT = ["move", "value", "worst", "tactic"]
times = {}

# ---- question-type classifier on the language model's state
t0 = time.time()
tr_s = fused.Sampler(D, "train", seed=0); tr_s.all_texts(max_iq=1200)
lab = {}
for t in tr_s.unrel: lab[t] = 0
for t, m in tr_s.instr: lab[t] = 0
for qt in QT:
    for q in prompts.QUESTIONS[qt]["train"]: lab[q] = 1 + QT.index(qt)
for t, m, qt in tr_s.iq_pairs: lab[t] = 1 + QT.index(qt)
items = sorted(lab.items()); H = torch.stack([state(t) for t, _ in items]).numpy(); y = np.array([c for _, c in items])
sc = StandardScaler().fit(H); qclf = LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced").fit(sc.transform(H), y)
times["question_classifier_s"] = time.time() - t0
qtype_of = lambda texts: qclf.predict(sc.transform(torch.stack([state(t) for t in texts]).numpy()))
sd = torch.load(os.path.join(ROOT, "ckpt", f"select5_{short}.pt"))
sel = SelectWriter(sd["sel.weight"].shape[1], "fc1", sd["gamma"].shape[1], sd["gamma"].shape[0]); sel.load_state_dict(sd)
route_of = lambda texts: sel.choose(torch.stack([state(t) for t in texts])).numpy()
log("question classifier: prompts", len(y), "per class", np.bincount(y).tolist(), f"fit {times['question_classifier_s']:.1f}s")

# ---- read probes on the frozen expert
e = C4Policy(); e.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", "c4_expert.pt"))); e.eval()
TAPS = ["block1", "block2", "block3", "attn", "fc1"]
socket = ExpertSocket(e, D["X"][:512], write_ports=[], read_taps=TAPS)
tr = (D["split"] == 0).nonzero().squeeze(1); te = (D["split"] == 2).nonzero().squeeze(1)
tr = tr[torch.randperm(len(tr), generator=torch.Generator().manual_seed(0))[:30000]]
@torch.no_grad()
def feats(idx, which):
    out = []
    for i in range(0, len(idx), 4096):
        y_, taps = socket(D["X"][idx[i:i + 4096]])
        f = [taps["fc1"]] if which == "last hidden" else [taps[k].flatten(1) for k in TAPS]
        out.append(torch.cat(f + [D["legal"][idx[i:i + 4096]].float()], 1))
    return torch.cat(out)
with torch.no_grad():
    logits = torch.cat([e(D["X"][te[i:i + 4096]]) for i in range(0, len(te), 4096)])
move = logits.masked_fill(~D["legal"][te], -1e9).argmax(1)
TARGET = {"value": F.one_hot(D["value"], 3).float(), "tactic": F.one_hot(D["tactic"], 2).float(), "worst": (D["sets"]["lose"] / D["sets"]["lose"].sum(1, keepdim=True)).float()}
OK = {"value": F.one_hot(D["value"], 3)[te].bool(), "tactic": F.one_hot(D["tactic"], 2)[te].bool(), "worst": D["sets"]["lose"][te].bool(), "move": F.one_hot(move, 5).bool()}
def fit_softmax(X, T, l2=1e-4, iters=200):
    mu, sdv = X.mean(0), X.std(0).clamp(min=1e-6); Xs = (X - mu) / sdv; T = T.float()
    Wp = torch.zeros(T.shape[1], X.shape[1], requires_grad=True); bp = torch.zeros(T.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([Wp, bp], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); l = -(T * F.log_softmax(Xs @ Wp.T + bp, 1)).sum(1).mean() + l2 * (Wp ** 2).sum(); l.backward(); return l
    opt.step(closure)
    return lambda Xn: (((Xn - mu) / sdv) @ Wp.detach().T + bp.detach()).argmax(1)
ANS_TOK = {"move": [f"d{i}" for i in range(5)], "worst": [f"d{i}" for i in range(5)], "value": ["win", "draw", "loss"], "tactic": ["yes", "no"]}   # symbolic first tokens
res = {"probe_features": {}}
blind = json.load(open(os.path.join(ROOT, "data", "questions_blind.json")))
for which in ("last hidden", "all taps"):
    t0 = time.time(); Xtr, Xte = feats(tr, which), feats(te, which); PRED = {"move": move}
    for qt in ("value", "worst", "tactic"):
        PRED[qt] = fit_softmax(Xtr, TARGET[qt][tr])(Xte)
    fit_s = time.time() - t0
    probe_acc = {qt: float(OK[qt].gather(1, PRED[qt][:, None]).float().mean()) for qt in QT}
    def score(questions_by_type):
        """Exact expectation over all test positions of first-token correctness, for each question."""
        out = {}
        for qt, qs in questions_by_type.items():
            r, t = route_of(qs), qtype_of(qs); accs = []
            for ri, ti in zip(r, t):
                if ri == 0 or ti == 0:           # gate closed, or not recognised as a question: no answer is written
                    accs.append(0.0); continue
                said = QT[ti - 1]                 # the probe that answers
                tok_said = [ANS_TOK[said][int(p)] for p in range(len(ANS_TOK[said]))]
                same_vocab = ANS_TOK[said] == ANS_TOK[qt]
                accs.append(float(OK[qt].gather(1, PRED[said][:, None]).float().mean()) if same_vocab else 0.0)
            out[qt] = dict(n=len(qs), type_right=float(np.mean(t == 1 + QT.index(qt))), gate_open=float(np.mean(r != 0)), answered=float(np.mean((r != 0) & (t != 0))), acc=float(np.mean(accs)))
        return out
    res["probe_features"][which] = dict(n_features=int(Xtr.shape[1]), fit_seconds=fit_s, probe_acc_all_test_positions=probe_acc, blind=score(blind), dev=score(dev_q))
    log(which, "probe acc", {k: round(v, 3) for k, v in probe_acc.items()}, f"fit {fit_s:.0f}s")
    log("  blind", {k: {a: round(b, 3) for a, b in v.items()} for k, v in res["probe_features"][which]["blind"].items()})
    log("  dev  ", {k: {a: round(b, 3) for a, b in v.items()} for k, v in res["probe_features"][which]["dev"].items()})
torch.save(EXTRA, EXTRA_P)
res["times"] = times; res["n_test_positions"] = len(te); res["n_question_classifier_prompts"] = int(len(y))
json.dump(res, open(os.path.join(ROOT, "results", "convex_graft.json"), "w"), indent=1)
log("done")

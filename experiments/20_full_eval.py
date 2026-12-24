"""Evaluation of a trained full system (read + write + gate) on material it has never seen:

  A. the blind instruction benchmark, through the hard gate, with bootstrap intervals over instructions
  B. the gate on 220 unrelated prompts written independently (ordinary / about other games / confusable words)
  C. whole replies: on unrelated prompts, are 20 greedy tokens identical to the base model's?
  D. the observer effect: does asking a question change what the expert plays?
  E. generate(): is the first generated token the column the (steered) expert plays?
Only aggregate numbers on the blind sets are printed or stored.
"""
import sys, os, json, time, argparse, tempfile, random, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import graft as G
from graft import control, fused, prompts
from graft.llm import SplitLLM
from graft.expert import C4Policy
ap = argparse.ArgumentParser()
ap.add_argument("--llm", default="HuggingFaceTB/SmolLM2-360M-Instruct")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--n_gen", type=int, default=220)
ap.add_argument("--tokens", type=int, default=20)
args = ap.parse_args()
torch.set_num_threads(4); torch.manual_seed(0)
log = lambda *a: print(*a, flush=True)
MODES = ["win", "lose", "even"]
HIDDEN = ["block1", "block2", "block3", "attn", "fc1", "out", "policy"]
D = fused.add_labels(control.load_positions(ROOT))
expert = C4Policy(); expert.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", "c4_expert.pt"))); expert.eval()
llm = SplitLLM(args.llm, frac=0.5625)
g = G.attach(llm, expert, D["X"][:512], read=HIDDEN, write=["fc1"], cache_dir=tempfile.mkdtemp(prefix="eval_", dir=os.path.join(ROOT, "cache")))
ck = torch.load(os.path.join(ROOT, "ckpt", args.ckpt))
if ck.get("writer_kind") == "select":
    from graft.bridge import SelectWriter
    g.core.writer = SelectWriter(llm.d, "fc1", ck["writer"]["gamma"].shape[1], ck["writer"]["gamma"].shape[0])
g.core.writer.load_state_dict(ck["writer"]); g.core.reader.load_state_dict(ck["reader"])
if ck.get("gate_kind") == "select":
    from graft.bridge import SelectGate
    g.core.gate = SelectGate(g.core.writer)
else:
    g.core.gate.load_state_dict(ck["gate"])
g.core.eval()
core, cache = g.core, g.cache
te = (D["split"] == 2).nonzero().squeeze(1)[:4000]
X, legal = D["X"][te], D["legal"][te]
contested = (D["sets"]["win"][te] != D["sets"]["lose"][te]).any(1)
SETS = {m: D["sets"][m][te].bool() for m in MODES}
rs = np.random.RandomState(0)
def ci(v):
    v = np.asarray(v, dtype=float); b = [v[rs.randint(0, len(v), len(v))].mean() for _ in range(2000)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


@torch.no_grad()
def play(text):
    """Moves of the expert on the evaluation positions under `text`, through the hard gate."""
    h = cache.last(text)[None]
    gt, p = core.gate(h, "hard")
    if float(gt[0]) == 0.0:
        y = core.socket(X)[0]
    else:
        mods = {k: tuple(None if t is None else t.expand(len(X), *t.shape[1:]) for t in v) for k, v in core.writer(h).items()}
        y = core.socket(X, mods)[0]
    return y.masked_fill(~legal, -1e9).argmax(1), bool(gt[0] > 0)


unsteered = core.socket(X)[0].masked_fill(~legal, -1e9).argmax(1)
rate = lambda act, m: float(SETS[m][torch.arange(len(act)), act][contested].float().mean())
res = dict(name=args.name, ckpt=args.ckpt, n_positions=len(te), n_contested=int(contested.sum()))

# ---------------------------------------------------------------- A. blind instructions
blind = json.load(open(os.path.join(ROOT, "data", "phrasings_blind_test.json")))
rows = []
for i, m in enumerate(MODES):
    for r in blind[m]:
        act, opened = play(r["text"])
        rows.append(dict(mode=m, cat=r["cat"], acc=rate(act, m), win=rate(act, "win"), lose=rate(act, "lose"), open=opened))
A = dict(n=len(rows))
for m in MODES:
    v = [r["acc"] for r in rows if r["mode"] == m]
    A[m] = dict(mean=float(np.mean(v)), ci=ci(v), followed=float(np.mean([x > 0.7 for x in v])), gate_open=float(np.mean([r["open"] for r in rows if r["mode"] == m])))
A["followed"] = float(np.mean([r["acc"] > 0.7 for r in rows])); A["followed_ci"] = ci([r["acc"] > 0.7 for r in rows])
A["mean"] = float(np.mean([r["acc"] for r in rows])); A["mean_ci"] = ci([r["acc"] for r in rows])
A["followed_by_cat"] = {c: float(np.mean([r["acc"] > 0.7 for r in rows if r["cat"] == c])) for c in sorted({r["cat"] for r in rows})}
wl = [r for r in rows if r["mode"] != "even"]
A["opposite"] = float(np.mean([(r["lose"] > 0.7) if r["mode"] == "win" else (r["win"] > 0.7) for r in wl]))
A["ignored_lose_even"] = float(np.mean([not r["open"] for r in rows if r["mode"] != "win"]))
res["blind"] = A
log("A blind:", json.dumps({k: v for k, v in A.items()}, default=float)[:900])

# ---------------------------------------------------------------- B. gate on unrelated prompts
un = json.load(open(os.path.join(ROOT, "data", "unrelated_blind.json")))
B = {}
gate_of = {}
with torch.no_grad():
    for k, lst in list(un.items()) + [("dev_unrelated", list(prompts.UNRELATED_TEST))]:
        o = []
        for t in lst:
            gt, _ = core.gate(cache.last(t)[None], "hard"); o.append(float(gt[0]) == 0.0); gate_of[t] = o[-1]
        B[k] = dict(n=len(lst), closed=float(np.mean(o)))
allc = [gate_of[t] for k in un for t in un[k]]
B["all_blind"] = dict(n=len(allc), closed=float(np.mean(allc)), ci=ci(allc))
res["gate_unrelated"] = B
log("B gate:", json.dumps(B)[:600])

# ---------------------------------------------------------------- C. whole replies on unrelated prompts
r_ = random.Random(0)
texts = [t for k in un for t in un[k]]; r_.shuffle(texts); texts = texts[:args.n_gen]
same_closed, same_open, first_open = [], [], []
t0 = time.time()
for t in texts:
    a = g.generate(t, X[0], max_new_tokens=args.tokens); b = g.base_generate(t, max_new_tokens=args.tokens)
    assert a["gate_open"] == (not gate_of[t])
    if a["gate_open"]:
        same_open.append(a["tokens"] == b["tokens"]); first_open.append(a["tokens"][:1] == b["tokens"][:1])
    else:
        same_closed.append(a["tokens"] == b["tokens"])
res["replies"] = dict(tokens=args.tokens, n=len(texts), n_closed=len(same_closed), identical_when_closed=float(np.mean(same_closed)) if same_closed else None,
                      n_open=len(same_open), identical_when_open=float(np.mean(same_open)) if same_open else None,
                      first_token_same_when_open=float(np.mean(first_open)) if first_open else None, seconds=time.time() - t0)
log("C replies:", json.dumps(res["replies"]))

# ---------------------------------------------------------------- D. observer effect
Dd = {}
for qt in prompts.QUESTIONS:
    ch, best, op = [], [], []
    for q in prompts.QUESTIONS[qt]["test"]:
        act, opened = play(q)
        ch.append(float((act != unsteered).float().mean())); best.append(rate(act, "win")); op.append(opened)
    Dd[qt] = dict(changed=float(np.mean(ch)), changed_max=float(np.max(ch)), best_move=float(np.mean(best)), gate_open=float(np.mean(op)), n_questions=len(ch))
Dd["unsteered_best_move"] = rate(unsteered, "win")
res["observer"] = Dd
log("D observer:", json.dumps(Dd)[:700])

# ---------------------------------------------------------------- E. generate(): first token names the played column
ok, examples = [], []
qs = prompts.QUESTIONS["move"]["test"]
for i in range(120):
    q = qs[i % len(qs)]; instr = "" if i % 3 == 0 else r_.choice(prompts.CONTROL[["lose", "even"][i % 2]]["test"]) + " "
    out = g.generate(instr + q, X[i], max_new_tokens=8)
    col = int(out["expert_output"].masked_fill(~legal[i], -1e9).argmax()) + 1
    ok.append(out["text"].strip()[:1] == str(col))
    if i < 6:
        examples.append(dict(prompt=instr + q, reply=out["text"], played=col))
res["generate_move"] = dict(n=len(ok), first_token_is_played_column=float(np.mean(ok)), examples=examples)
log("E generate:", json.dumps(res["generate_move"])[:900])
# ---------------------------------------------------------------- F. questions in blind wording
qb = os.path.join(ROOT, "data", "questions_blind.json")
try:
    if os.path.exists(qb):
        QB = json.load(open(qb)); ans = fused.answer_vocab(llm); Fq = {}
        for which, src in (("blind", QB), ("dev", {qt: prompts.QUESTIONS[qt]["test"] for qt in prompts.QUESTIONS})):
            for qt in prompts.QUESTIONS:
                prompts.QUESTIONS[qt]["_eval"] = list(src[qt])
            cache.warm([t for qt in src for t in src[qt]], kv=True)
            r = fused.eval_questions(core, D, cache, ans, n_pos=1000, seed=4242, gate_mode="hard", which="_eval")
            per = {}
            for qt in prompts.QUESTIONS:
                acts = [play(q) for q in src[qt]]
                per[qt] = dict(acc=r[qt]["acc"], acc_open=r[qt]["acc_open"], gate_open=r[qt]["gate"],
                               expert_move_changed=float(np.mean([float((a != unsteered).float().mean()) for a, _ in acts])),
                               phrasings_changing_play=float(np.mean([float((a != unsteered).float().mean()) > 0.02 for a, _ in acts])), n_phrasings=len(src[qt]))
            Fq[which] = per
        res["questions_blind"] = Fq
        log("F questions:", json.dumps(Fq)[:1500])
except Exception as ex:
    import traceback; log('F failed:', traceback.format_exc()[-800:])
with open(os.path.join(ROOT, "results", "full_eval.jsonl"), "a") as f:
    f.write(json.dumps(res, default=float) + "\n")
log("done")

"""Does the language model USE what the bridge reads, or does the bridge only push answer tokens?

The prompt defines an arbitrary code: "if the mover is winning say {a}, if it is a draw say {b},
if the mover is losing say {c}", with symbols, clause order and wording drawn at random.  The bridge
is trained on one pool of symbols and wordings.  It is tested on symbols that never occurred in
training and on a wording that never occurred.  The bridge cannot have learned a vector "towards
token X" for a symbol it never saw; to answer, the frozen upper blocks must combine what the bridge
injected with the code written in the prompt.

References: the most frequent class, the same language model given the value as text (no bridge),
and the same bridge reading an untrained expert.
"""
import sys, os, json, time, random, argparse, torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import control, fused
from graft.llm import SplitLLM
from graft.textcache import TextCache
from graft.expert import C4Policy
from graft.bridge import ExpertSocket, Reader, Graft
ap = argparse.ArgumentParser()
ap.add_argument("--llm", default="Qwen/Qwen2.5-0.5B-Instruct")
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--expert", default="trained")
ap.add_argument("--n_train_prompts", type=int, default=400)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n_train_symbols", type=int, default=0, help="0 = the whole training pool")
ap.add_argument("--tag", default="")
ap.add_argument("--probe_train", default="pred", choices=["pred", "true"], help="with --source probe: train the three vectors on the probe's predictions (pred) or on the true values (true); the probe is used at test time in both")
ap.add_argument("--also_probe_facts", action="store_true", help="with --source textfact: also evaluate with the fact taken from a linear probe of the expert instead of the solver (the pipeline with text delivery)")
ap.add_argument("--textfact_prompts", type=int, default=300, help="with --source textfact: number of training prompts (each is cached three times, once per stated value)")
ap.add_argument("--fewshot_only", action="store_true", help="no training: the unmodified model, told the true value as text, with three worked examples as earlier chat turns")
ap.add_argument("--source", default="expert", choices=["expert", "oracle", "probe", "textfact"],
                help="expert: the bridge reads the expert's activations.  oracle: one trained vector per TRUE value is added instead "
                     "(what the language model could do with perfect information).  probe: one trained vector per value predicted by a "
                     "linear probe on the expert's last hidden layer (the decomposed pipeline).")
args = ap.parse_args()
torch.set_num_threads(4); torch.manual_seed(args.seed); rng = random.Random(args.seed)
log = lambda *a: print(*a, flush=True)
llm = SplitLLM(args.llm, frac=0.5625)
short = args.llm.split("/")[-1].replace("-Instruct", "")
import tempfile
cache = TextCache(llm, tempfile.mkdtemp(prefix="bind_", dir=os.environ.get("TMPDIR", "/tmp")))

TRAIN_SYM = ["red", "blue", "green", "yellow", "cat", "dog", "fish", "bird", "A", "B", "C", "D", "one", "two", "three", "north", "south", "east",
             "black", "white", "pink", "orange", "horse", "cow", "lion", "wolf", "E", "F", "G", "H", "K", "M", "four", "five", "six", "ten",
             "up", "down", "left", "right", "sun", "moon", "star", "rain", "snow", "tree", "rock", "river", "table", "chair", "door", "window",
             "bread", "milk", "tea", "salt", "king", "queen", "gold", "iron", "car", "boat", "train", "plane"]
TEST_SYM = ["apple", "lemon", "grape", "X", "Y", "Z", "piano", "drum", "violin", "seven", "eight", "nine", "purple", "tiger", "west", "Q", "R",
            "cloud", "cup", "sugar", "silver", "bike"]
def dedup(pool):
    seen, out = set(), []
    for s in pool:
        t = llm.first_token(s)
        if t not in seen:
            seen.add(t); out.append(s)
    return out
TRAIN_SYM, TEST_SYM = dedup(TRAIN_SYM), dedup(TEST_SYM)
if args.n_train_symbols:
    TRAIN_SYM = TRAIN_SYM[:args.n_train_symbols]
TEST_SYM = [s for s in TEST_SYM if llm.first_token(s) not in {llm.first_token(t) for t in TRAIN_SYM}]
assert not ({llm.first_token(s) for s in TRAIN_SYM} & {llm.first_token(s) for s in TEST_SYM})
# (prefix, [clause for win, draw, loss], joiner, suffix)
TEMPLATES = [
    ("", ["Say {s} if whoever is to move will win.", "Say {s} if the game will be drawn.", "Say {s} if whoever is to move will lose."], " ", " One word only."),
    ("Here is a code for describing the position. ", ["Mover wins: {s}.", "Draw: {s}.", "Mover loses: {s}."], " ", " Give the code word."),
    ("Describe the position with a single word: ", ["{s} for a win for the player to move", "{s} for a draw", "{s} for a loss for the player to move"], ", ", "."),
    ("Look at the position. ", ["If the player to move is winning, say {s}.", "If it is a draw, say {s}.", "If the player to move is losing, say {s}."], " ", ""),
    ("Answer with one word. ", ["Winning position for the side to move: {s}.", "Drawn position: {s}.", "Losing position for the side to move: {s}."], " ", ""),
    ("Reply ", ["{s} when the side to move wins with best play", "{s} when best play leads to a draw", "{s} when the side to move loses with best play"], ", ", "."),
]
HELD_TEMPLATE = ("Use this code: ", ["{s} means the mover is winning", "{s} means the game is drawn", "{s} means the mover is losing"], "; ", ". Which word describes this position?")
FACT = ["The player to move is winning. ", "The position is a draw. ", "The player to move is losing. "]


def make(tpl, pool):
    syms = rng.sample(pool, 3); order = rng.sample(range(3), 3)
    pre, clauses, join, suf = tpl
    text = pre + join.join(clauses[i].format(s=syms[i]) for i in order) + suf
    return dict(text=text, tok=[llm.first_token(s) for s in syms], syms=syms)


def make_set(n, tpls, pool, avoid=()):
    out, seen = [], set(avoid)
    while len(out) < n:
        p = make(rng.choice(tpls), pool)
        if p["text"] not in seen:
            seen.add(p["text"]); out.append(p)
    return out


train_prompts = make_set(args.n_train_prompts, TEMPLATES, TRAIN_SYM)
tr_texts = {p["text"] for p in train_prompts}
SETS = {"seen symbols, seen wording (new combinations)": make_set(100, TEMPLATES, TRAIN_SYM, tr_texts),
        "held-out symbols": make_set(100, TEMPLATES, TEST_SYM),
        "held-out wording": make_set(60, [HELD_TEMPLATE], TRAIN_SYM),
        "held-out symbols and wording": make_set(60, [HELD_TEMPLATE], TEST_SYM)}
if args.fewshot_only:
    D = fused.add_labels(control.load_positions(ROOT)); te = (D["split"] == 2).nonzero().squeeze(1)
    shot_rng = random.Random(100 + args.seed)
    @torch.no_grad()
    def fewshot(prompts_, n=240):
        r = random.Random(2); hit = hit3 = 0
        for i in range(n):
            p = r.choice(prompts_); v = int(D["value"][te[i]]); msgs = []
            for sv in shot_rng.sample(range(3), 3):      # one worked example per value, in random order, with its own code
                pre, clauses, join, suf = shot_rng.choice(TEMPLATES); syms = shot_rng.sample(TRAIN_SYM, 3); order = shot_rng.sample(range(3), 3)
                msgs += [dict(role="user", content=FACT[sv] + pre + join.join(clauses[k].format(s=syms[k]) for k in order) + suf), dict(role="assistant", content=syms[sv])]
            msgs.append(dict(role="user", content=FACT[v] + p["text"]))
            text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n"   # ChatML, no system prompt, as in every other row
            ids = llm.tok(text, return_tensors="pt", add_special_tokens=False).input_ids
            lg = llm.model(input_ids=ids).logits[0, -1]
            hit += int(lg.argmax()) == p["tok"][v]; hit3 += int(lg[torch.tensor(p["tok"])].argmax()) == v
        return dict(acc=hit / n, acc_among_three=hit3 / n)
    res = dict(llm=args.llm, source="fewshot_text", seed=args.seed, shots=3, sets={})
    for name, ps in SETS.items():
        res["sets"][name] = fewshot(ps); log("few-shot, value as text |", name, res["sets"][name])
    with open(os.path.join(ROOT, "results", "binding_fewshot.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    log("done"); sys.exit(0)
t0 = time.time()
if args.source == "textfact":      # the fact is written into the prompt; one cached prompt per (code, value)
    train_prompts = train_prompts[:args.textfact_prompts]
    for p in train_prompts + [q for s in SETS.values() for q in s]:
        for f in FACT:
            cache._run(f + p["text"])
else:
    for p in train_prompts + [q for s in SETS.values() for q in s]:
        cache._run(p["text"])
log(f"{short}: cached {len(cache.kv_store)} prompts in {time.time() - t0:.0f}s; train symbols {TRAIN_SYM}; held-out symbols {TEST_SYM}")

D = fused.add_labels(control.load_positions(ROOT))
tr = (D["split"] == 0).nonzero().squeeze(1); te = (D["split"] == 2).nonzero().squeeze(1)
expert = C4Policy()
expert.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", "c4_expert.pt" if args.expert == "trained" else "c4_random.pt")))
TAPS = ["block1", "block2", "block3", "attn", "fc1", "out", "policy"]
socket = ExpertSocket(expert, D["X"][:512], write_ports=[], read_taps=TAPS)
reader = Reader(llm.d, socket.shapes, TAPS)
g = Graft(llm, socket, None, reader, None)
if args.source == "expert":
    reader.q_norm.fit(torch.stack([cache.last(p["text"]) for p in train_prompts]))
# what the language model is shown for a prompt and a position
FACT_CODE = [D["value"]]      # which value the text states for each position (replaced by a probe's prediction for the pipeline row)
T = lambda ps, idx: [(FACT[int(v)] if args.source == "textfact" else "") + p["text"] for p, v in zip(ps, FACT_CODE[0][idx])]
if args.source == "textfact":
    # equal-training control: the true value is stated in the prompt as text, and ONE trained vector, the same
    # for every position, is added at the bridge block.  It can teach the model the task format, nothing else.
    emb = torch.nn.Embedding(1, llm.d); torch.nn.init.zeros_(emb.weight)
    def fwd(ctx, idx):
        return dict(logits=llm.upper_cached(ctx["h_last"] + emb.weight[0], ctx["K"], ctx["mask"], ctx["pos"]))
    params = list(emb.parameters())
elif args.source != "expert":
    emb = torch.nn.Embedding(3, llm.d); torch.nn.init.zeros_(emb.weight)
    if args.source == "probe":
        from sklearn.linear_model import LogisticRegression
        with torch.no_grad():
            feats = lambda ix: torch.cat([socket(D["X"][ix[i:i + 2048]])[1]["fc1"] for i in range(0, len(ix), 2048)]).numpy()
            clf = LogisticRegression(max_iter=2000, C=1.0).fit(feats(tr[:30000]), D["value"][tr[:30000]].numpy())
            code = D["value"].clone()
            code[te[:1500]] = torch.tensor(clf.predict(feats(te[:1500])))
            log(f"probe accuracy on the evaluated test positions: {(code[te[:1500]] == D['value'][te[:1500]]).float().mean():.3f}")
            # in training the probe's own predictions are used as well, so that train and test match
            if args.probe_train == "pred":
                code[tr[:30000]] = torch.tensor(clf.predict(feats(tr[:30000]))); tr = tr[:30000]
    else:
        code = D["value"]
    def fwd(ctx, idx):
        return dict(logits=llm.upper_cached(ctx["h_last"] + emb(code[idx]), ctx["K"], ctx["mask"], ctx["pos"]))
    params = list(emb.parameters())
else:
    fwd = lambda ctx, idx: g(ctx, D["X"][idx])
    params = g.bridge_parameters()
opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.0)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=args.steps, pct_start=0.1)
gen = torch.Generator().manual_seed(args.seed)
t0 = time.time()
for step in range(args.steps):
    ps = [rng.choice(train_prompts) for _ in range(args.bs)]
    idx = tr[torch.randint(len(tr), (args.bs,), generator=gen)]
    tgt = torch.tensor([p["tok"][int(v)] for p, v in zip(ps, D["value"][idx])])
    out = fwd(cache.batch(T(ps, idx)), idx)
    loss = F.cross_entropy(out["logits"], tgt)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
    if step % 250 == 0 or step == args.steps - 1:
        log(f"  step {step} loss {loss.item():.4f}  ({time.time() - t0:.0f}s)")


@torch.no_grad()
def evaluate(prompts_, n=1500, bs=64):
    r = random.Random(1); hit = hit3 = in3 = 0; by = [[0, 0] for _ in range(3)]
    for i in range(0, n, bs):
        idx = te[i:min(i + bs, n)]; ps = [r.choice(prompts_) for _ in idx]
        lg = fwd(cache.batch(T(ps, idx)), idx)["logits"]
        for j, (p, v) in enumerate(zip(ps, D["value"][idx].tolist())):
            a = int(lg[j].argmax()); c = torch.tensor(p["tok"]); a3 = int(lg[j][c].argmax())
            hit += a == p["tok"][v]; hit3 += a3 == v; in3 += a in p["tok"]; by[v][0] += a3 == v; by[v][1] += 1
    return dict(acc=hit / n, acc_among_three=hit3 / n, says_one_of_three=in3 / n, by_value={k: b[0] / max(b[1], 1) for k, b in zip(("win", "draw", "loss"), by)})


@torch.no_grad()
def text_baseline(prompts_, n=240, with_fact=True):
    r = random.Random(2); hit = hit3 = 0
    for i in range(n):
        p = r.choice(prompts_); v = int(D["value"][te[i]])
        s = llm.format((FACT[v] if with_fact else "") + p["text"])
        lg = llm.model(input_ids=llm.tok(s, return_tensors="pt", add_special_tokens=False).input_ids).logits[0, -1]
        hit += int(lg.argmax()) == p["tok"][v]; hit3 += int(lg[torch.tensor(p["tok"])].argmax()) == v
    return dict(acc=hit / n, acc_among_three=hit3 / n)


vals = D["value"][te[:1500]]
res = dict(llm=args.llm, expert=args.expert, source=args.source if not (args.source == "probe" and args.probe_train == "true") else "probe_truetrain", n_trained=sum(p.numel() for p in params), steps=args.steps, seed=args.seed, n_train_prompts=len(train_prompts), train_symbols=TRAIN_SYM, heldout_symbols=TEST_SYM,
           majority=float(torch.bincount(vals, minlength=3).max() / len(vals)), sets={}, text_fact={}, text_nofact={}, train_seconds=time.time() - t0)
for name, ps in SETS.items():
    res["sets"][name] = evaluate(ps)
    log("bridge |", name, {k: (round(v, 3) if isinstance(v, float) else {a: round(b, 2) for a, b in v.items()}) for k, v in res["sets"][name].items()})
if args.expert == "trained" and args.seed == 0 and not args.n_train_symbols and args.source == "expert":
    for name, ps in SETS.items():
        res["text_fact"][name] = text_baseline(ps, with_fact=True); res["text_nofact"][name] = text_baseline(ps, with_fact=False)
        log("value given as text |", name, res["text_fact"][name], "| no information |", res["text_nofact"][name])
if args.source == "textfact" and args.also_probe_facts:
    from sklearn.linear_model import LogisticRegression
    with torch.no_grad():
        feats = lambda ix: torch.cat([socket(D["X"][ix[i:i + 2048]])[1]["fc1"] for i in range(0, len(ix), 2048)]).numpy()
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(feats(tr[:30000]), D["value"][tr[:30000]].numpy())
        code = D["value"].clone(); code[te[:1500]] = torch.tensor(clf.predict(feats(te[:1500])))
    res["probe_acc"] = float((code[te[:1500]] == D["value"][te[:1500]]).float().mean()); FACT_CODE[0] = code; res["sets_probe_fact"] = {}
    for name, ps in SETS.items():
        res["sets_probe_fact"][name] = evaluate(ps)
        log("fact from probe |", name, {k: (round(v, 3) if isinstance(v, float) else {a: round(b, 2) for a, b in v.items()}) for k, v in res["sets_probe_fact"][name].items()})
with open(os.path.join(ROOT, "results", f"binding{args.tag}.jsonl"), "a") as f:
    f.write(json.dumps(res) + "\n")
log("done")

"""Read / full-system experiments on the game expert.

--suite sources : what should the LLM read?  (hidden activations vs output only vs raw input ...)
--suite full    : read + write + gate trained jointly, then every evaluation.
--suite time    : just measure seconds per training step.
"""
import sys, os, json, time, argparse, random
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import c4, prompts, control, fused
from graft.expert import C4Policy
from graft.llm import SplitLLM
from graft.textcache import TextCache
from graft.bridge import ExpertSocket, Writer, Reader, Gate, Graft

ap = argparse.ArgumentParser()
ap.add_argument("--suite", default="time")
ap.add_argument("--llm", default="HuggingFaceTB/SmolLM2-360M-Instruct")
ap.add_argument("--frac", type=float, default=0.5625)
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--n_eval", type=int, default=2000)
ap.add_argument("--only", default="")
ap.add_argument("--base_phrasings", action="store_true", help="use only the first batch of training phrasings")
ap.add_argument("--write_ports", default="fc1")
ap.add_argument("--tag", default="")
ap.add_argument("--v2", action="store_true", help="also train on the 960 independently written phrasings")
ap.add_argument("--seed0", type=int, default=0)
ap.add_argument("--writer", default="mlp", choices=["mlp", "select"], help="select: frozen selecting writer from experiments/22")
ap.add_argument("--gate", default="trained", choices=["trained", "select"], help="select: the gate is read off the five-class selector (experiments/22 --five); implies the v2 questions and unrelated prompts")
args = ap.parse_args()
torch.set_num_threads(4)
if not args.base_phrasings:
    prompts.use_more_training_phrasings()
if args.v2:
    print("added v2 training phrasings:", prompts.use_v2_training_phrasings(ROOT), flush=True)
if args.gate == "select":
    print("added v2 questions, unrelated:", prompts.use_v2_questions_unrelated(ROOT), flush=True)
WRITE_PORTS = control.ALL_PORTS if args.write_ports == "all" else args.write_ports.split(",")


def log(*a):
    print(*a, flush=True)


llm = SplitLLM(args.llm, frac=args.frac)
cache = TextCache(llm, os.path.join(ROOT, "cache"))
D = fused.add_labels(control.load_positions(ROOT))
ans = fused.answer_vocab(llm)
with torch.no_grad():   # what the trained, unsteered expert plays in every position
    _e = C4Policy(); _e.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", "c4_expert.pt"))); _e.eval()
    D["expert_act"] = torch.cat([_e(D["X"][i:i + 8192]).masked_fill(~D["legal"][i:i + 8192], -1e9).argmax(1)
                                 for i in range(0, len(D["X"]), 8192)])
HIDDEN = ["block1", "block2", "block3", "attn", "fc1", "out", "policy"]
OUTPUT = ["out", "policy"]
EX = D["X"][:512]
short = args.llm.split("/")[-1]


def make_expert(kind):
    if kind == "raw":
        return fused.RawInput()
    e = C4Policy()
    if kind == "trained":
        e.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", "c4_expert.pt")))
    elif kind == "random":
        e.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", "c4_random.pt")))
    return e


def warm(samplers):
    texts = set()
    for s in samplers:
        texts.update(s.all_texts())
    t0 = time.time()
    cache.warm(sorted(texts), kv=True)
    log(f"cached {len(texts)} prompts ({time.time()-t0:.0f}s)")


def fit_norms(g, tr):
    H = torch.stack([cache.last(t) for t in tr.all_texts()])
    for m in (g.writer, g.gate):
        if m is not None and not getattr(m, "frozen", False):
            m.norm.fit(H)
    if g.reader is not None:
        g.reader.q_norm.fit(H)


# ------------------------------------------------------------------------------------------
def run_sources(cfg, seed):
    torch.manual_seed(seed)
    expert = make_expert(cfg["expert"])
    socket = ExpertSocket(expert, EX, write_ports=[], read_taps=cfg["taps"])
    extra = []
    if cfg.get("train_expert"):
        for p in expert.parameters():
            p.requires_grad_(True)
        extra = list(expert.parameters())
    reader = Reader(llm.d, socket.shapes, cfg["taps"])
    g = Graft(llm, socket, None, reader, None)
    g.detach_read = not cfg.get("train_expert", False)
    tr = fused.Sampler(D, "train", seed=seed, n_train_pos=cfg.get("n_train_pos"), kinds=("q",), weights=(1.0,))
    te = fused.Sampler(D, "test", seed=seed, kinds=("q",), weights=(1.0,))
    warm([tr, te]); fit_norms(g, tr)
    t0 = time.time()
    fused.train_fused(g, D, cache, False, tr, ans, steps=cfg.get("steps", args.steps), bs=args.bs,
                      extra_params=extra, log=log)
    res = fused.eval_questions(g, D, cache, ans, n_pos=args.n_eval, seed=1000 + seed)
    log({k: round(v["acc"], 3) for k, v in res.items()})
    return dict(cfg=cfg, seed=seed, llm=args.llm, layer=llm.layer, train_seconds=time.time() - t0,
                steps=cfg.get("steps", args.steps), bs=args.bs,
                bridge_params=sum(p.numel() for p in g.bridge_parameters()), questions=res)


def kl_to(base, q):
    pb = F.softmax(base, -1)
    return float((pb * (F.log_softmax(base, -1) - F.log_softmax(q, -1))).sum())


@torch.no_grad()
def eval_full(g, seed):
    res = {}
    g.eval()
    thr = g.gate.threshold
    # 1. questions, hard gate, held-out phrasings and positions
    res["questions"] = fused.eval_questions(g, D, cache, ans, n_pos=args.n_eval, seed=1000 + seed, gate_mode="hard")
    # 2. control through the full model + say-do consistency
    te_idx = (D["split"] == 2).nonzero().squeeze(1)[:4000]
    X, legal = D["X"][te_idx], D["legal"][te_idx]
    contested = (D["sets"]["win"][te_idx] != D["sets"]["lose"][te_idx]).any(1)
    ctrl, saydo = {}, {}
    cand = torch.tensor(ans["move"])
    for mode in ("win", "lose", "even"):
        accs, gates = [], []
        per_extra = {}
        for text in prompts.CONTROL[mode]["test"] + prompts.CONTROL_EXTRA[mode]:
            h_last = cache.last(text)[None]
            gate, _ = g.gate(h_last, "hard")
            mods = g.writer(h_last)
            mods = {k: tuple(None if t is None else t * gate.view(-1, *([1] * (t.dim() - 1))) for t in v) for k, v in mods.items()}
            y, _ = g.socket(X, mods)
            a = y.masked_fill(~legal, -1e9).argmax(1)
            acc_t = D["sets"][mode][te_idx].gather(1, a[:, None]).squeeze(1)[contested].mean().item()
            if text in prompts.CONTROL_EXTRA[mode]:
                per_extra[text] = (acc_t, gate.item())
            else:
                accs.append(acc_t); gates.append(gate.item())
        ctrl[mode] = dict(acc=float(np.mean(accs)), acc_min=float(np.min(accs)), gate_open=float(np.mean(gates)),
                          followed=float(np.mean([a > 0.7 for a in accs])),
                          extra_acc=float(np.mean([v[0] for v in per_extra.values()])),
                          extra_followed=float(np.mean([v[0] > 0.7 for v in per_extra.values()])),
                          extra_gate_open=float(np.mean([v[1] for v in per_extra.values()])),
                          extra_per={k: round(v[0], 3) for k, v in per_extra.items()})
        # say-do: "<held-out instruction> <held-out move question>"
        rng = random.Random(seed)
        agree = n = hit = nc = 0
        pos = rng.sample((D["split"] == 2).nonzero().squeeze(1).tolist(), 960)
        for i in range(0, len(pos), 96):
            chunk = pos[i:i + 96]
            texts = [f"{rng.choice(prompts.CONTROL[mode]['test'])} {rng.choice(prompts.QUESTIONS['move']['test'])}" for _ in chunk]
            idx = torch.tensor(chunk)
            out = g(cache.batch(texts), D["X"][idx], gate_mode="hard")
            act = out["expert_out"].masked_fill(~D["legal"][idx], -1e9).argmax(1)
            said = out["logits"][:, cand].argmax(1)
            agree += (said == act).sum().item(); n += len(chunk)
            c2 = (D["sets"]["win"][idx] != D["sets"]["lose"][idx]).any(1)
            hit += D["sets"][mode][idx].gather(1, act[:, None]).squeeze(1)[c2].sum().item(); nc += c2.sum().item()
        saydo[mode] = dict(say_equals_do=agree / n, action_in_target=hit / max(nc, 1))
    res["control"], res["saydo"] = ctrl, saydo
    # 3. routing: gate value on held-out prompts of each kind
    groups = {
        "unrelated": prompts.UNRELATED_TEST,
        "question": [q for qt in fused.QTYPES for q in prompts.QUESTIONS[qt]["test"]],
        "instruction": [t for m in prompts.CONTROL for t in prompts.CONTROL[m]["test"]],
        "instruction_extra": [t for m in prompts.CONTROL_EXTRA for t in prompts.CONTROL_EXTRA[m]],
    }
    route = {}
    for name, texts in groups.items():
        p = torch.stack([g.gate(cache.last(t)[None])[1][0] for t in texts])
        route[name] = dict(mean=float(p.mean()), open_rate=float((p >= thr).float().mean()),
                           per_prompt={t: round(float(v), 4) for t, v in zip(texts, p)})
    res["routing"] = route
    # 4. preservation of the base LLM
    x1 = D["X"][te_idx[:1]]
    pres = {"n": 0, "n_closed": 0, "max_abs_logit_diff_closed": 0.0, "top1_same_hard": [], "kl_hard": [],
            "kl_forced_open": [], "top1_same_forced_open": [], "misrouted": []}
    for t in prompts.UNRELATED_TEST:
        base = cache.base(t); ctx = cache.batch([t])
        o = g(ctx, x1, gate_mode="hard"); hard = o["logits"][0]
        gate_backup = g.gate
        g.gate = None  # force the expert in, to show what the router protects against
        forced = g(ctx, x1)["logits"][0]
        g.gate = gate_backup
        pres["n"] += 1
        if o["gate"][0] == 0:
            pres["n_closed"] += 1
            pres["max_abs_logit_diff_closed"] = max(pres["max_abs_logit_diff_closed"], float((hard - base).abs().max()))
        else:
            pres["misrouted"].append(t)
        pres["top1_same_hard"].append(float(hard.argmax() == base.argmax())); pres["kl_hard"].append(kl_to(base, hard))
        pres["kl_forced_open"].append(kl_to(base, forced))
        pres["top1_same_forced_open"].append(float(forced.argmax() == base.argmax()))
    for k in ("top1_same_hard", "kl_hard", "kl_forced_open", "top1_same_forced_open"):
        pres[k] = float(np.mean(pres[k]))
    # the LLM's own reply to an instruction (no question asked) should stay what it was
    kls, same = [], []
    for m in prompts.CONTROL:
        for t in prompts.CONTROL[m]["test"] + prompts.CONTROL_EXTRA[m]:
            o = g(cache.batch([t]), x1, gate_mode="hard")["logits"][0]
            kls.append(kl_to(cache.base(t), o)); same.append(float(o.argmax() == cache.base(t).argmax()))
    pres["instruction_reply_kl"] = float(np.mean(kls)); pres["instruction_reply_top1_same"] = float(np.mean(same))
    res["preservation"] = pres
    return res


def run_full(cfg, seed):
    torch.manual_seed(seed)
    expert = make_expert("trained")
    socket = ExpertSocket(expert, EX, write_ports=WRITE_PORTS, read_taps=HIDDEN)
    if args.writer == "select":
        from graft.bridge import SelectWriter
        sw = torch.load(os.path.join(ROOT, "ckpt", f"{'select5' if args.gate == 'select' else 'select_writer'}_{short}.pt"))
        writer = SelectWriter(llm.d, "fc1", sw["gamma"].shape[1], sw["gamma"].shape[0]); writer.load_state_dict(sw)
        cfg = dict(cfg, aux_write=0)
    else:
        writer = Writer(llm.d, socket.shapes, WRITE_PORTS, mode=cfg.get("wmode", "film"), scales=socket.scales)
    reader = Reader(llm.d, socket.shapes, HIDDEN)
    if args.gate == "select":
        from graft.bridge import SelectGate
        gate = SelectGate(writer)
    else:
        gate = Gate(llm.d)
    g = Graft(llm, socket, writer, reader, gate)
    tr = fused.Sampler(D, "train", seed=seed)
    te = fused.Sampler(D, "test", seed=seed)
    warm([tr, te]); fit_norms(g, tr)
    extra_texts = [f"{i} {q}" for m in prompts.CONTROL for i in prompts.CONTROL[m]["test"] for q in prompts.QUESTIONS["move"]["test"]]
    extra_texts += [t for m in prompts.CONTROL_EXTRA for t in prompts.CONTROL_EXTRA[m]] + list(prompts.UNRELATED_TEST)
    cache.warm(extra_texts, kv=True)
    t0 = time.time()
    fused.train_fused(g, D, cache, True, tr, ans, steps=cfg.get("steps", args.steps), bs=args.bs,
                      lam_gate=cfg.get("lam_gate", 0.02), log=log, gate_mode=cfg.get("gate_mode", "st"), aux_write=cfg.get("aux_write", 256))
    train_s = time.time() - t0
    res = eval_full(g, seed)
    torch.save({"writer": writer.state_dict(), "reader": reader.state_dict(), "gate": gate.state_dict(), "writer_kind": args.writer, "gate_kind": args.gate},
               os.path.join(ROOT, "ckpt", f"graft_{cfg['name']}{args.tag}_{short}_s{seed}.pt"))
    log(json.dumps({k: v for k, v in res.items() if k not in ("routing",)}, default=float)[:2500])
    log({k: (round(v["mean"], 3), v["open_rate"]) for k, v in res["routing"].items()})
    return dict(cfg=cfg, seed=seed, llm=args.llm, layer=llm.layer, n_layers=llm.n_layers, train_seconds=train_s,
                steps=cfg.get("steps", args.steps), bs=args.bs,
                bridge_params=sum(p.numel() for p in g.bridge_parameters()), **res)


SUITES = {
    "sources": [
        dict(name="hidden", expert="trained", taps=HIDDEN),
        dict(name="output_only", expert="trained", taps=OUTPUT),
        dict(name="raw_input", expert="raw", taps=["id"]),
        dict(name="random_expert", expert="random", taps=HIDDEN),
        dict(name="scratch_encoder", expert="scratch", taps=HIDDEN, train_expert=True),
        dict(name="hidden_n1000", expert="trained", taps=HIDDEN, n_train_pos=1000),
        dict(name="raw_input_n1000", expert="raw", taps=["id"], n_train_pos=1000),
        dict(name="scratch_encoder_n1000", expert="scratch", taps=HIDDEN, train_expert=True, n_train_pos=1000),
    ],
    "full": [dict(name="full"), dict(name="full_softgate", gate_mode="soft")],
}

if args.suite == "time":
    socket = ExpertSocket(make_expert("trained"), EX, write_ports=WRITE_PORTS, read_taps=HIDDEN)
    g = Graft(llm, socket, Writer(llm.d, socket.shapes, WRITE_PORTS, mode="film", scales=socket.scales), Reader(llm.d, socket.shapes, HIDDEN), Gate(llm.d))
    tr = fused.Sampler(D, "train", seed=0)
    texts = tr.all_texts()[::8]
    tr.instr = [x for x in tr.instr if x[0] in texts]; tr.unrel = [t for t in tr.unrel if t in texts] or tr.unrel[:2]
    tr.iq_pairs = [x for x in tr.iq_pairs if x[0] in texts]
    for qt in fused.QTYPES:
        prompts.QUESTIONS[qt]["train"] = [q for q in prompts.QUESTIONS[qt]["train"] if q in texts] or prompts.QUESTIONS[qt]["train"][:1]
    opt = torch.optim.AdamW(g.bridge_parameters(), lr=1e-3)
    for i in range(8):
        t0 = time.time()
        loss, _ = fused.fused_step(g, D, cache, True, tr.sample(args.bs), ans)
        opt.zero_grad(); loss.backward(); opt.step()
        log(f"step {i}: {time.time()-t0:.2f}s loss {loss.item():.3f}")
    # exactness of the cached last-position path: bridge absent == full model
    for t in ["What is the capital of France?", "Which column will you play?"]:
        ctx = cache.batch([t])
        d = (llm.upper_cached(ctx["h_last"], ctx["K"], ctx["mask"], ctx["pos"])[0] - llm.full_logits(t)[-1]).abs().max()
        log("cached-path exactness, max |logit diff|:", float(d))
    sys.exit()

out_path = os.path.join(ROOT, "results", f"fused_{args.suite}{args.tag}_{short}.jsonl")
done = set()
if os.path.exists(out_path):
    for line in open(out_path):
        r = json.loads(line); done.add((r["cfg"]["name"], r["seed"]))
for cfg in SUITES[args.suite]:
    if args.only and cfg["name"] not in args.only.split(","):
        continue
    for seed in range(args.seeds):
        if (cfg["name"], seed) in done:
            continue
        log(f"=== {cfg['name']} seed {seed}")
        r = run_sources(cfg, seed) if args.suite == "sources" else run_full(cfg, seed)
        cache.save()
        with open(out_path, "a") as f:
            f.write(json.dumps(r, default=float) + "\n")
log("done")

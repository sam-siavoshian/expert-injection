"""Development harness: what makes the write path follow instructions in unseen wording?

Variants of (a) which training phrasings, (b) what the write reads from the language model.
Dev sets: the old test + larger unseen sets (already looked at during development).
The blind test set (data/phrasings_blind_test.json) is ONLY touched with --blind, and then only
aggregate numbers per intent and category are printed and stored.
"""
import sys, os, json, argparse, re, torch, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import prompts, control
from graft.llm import SplitLLM
from graft.textcache import TextCache

ap = argparse.ArgumentParser()
ap.add_argument("--variants", default="base")
ap.add_argument("--train", default="v1")           # v1 | v2 | v2:<n per intent> | v1+v2
ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--blind", action="store_true")
ap.add_argument("--tag", default="")
args = ap.parse_args()
torch.set_num_threads(4)
log = lambda *a: print(*a, flush=True)
norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()

llm = SplitLLM("HuggingFaceTB/SmolLM2-360M-Instruct", frac=0.5625)
cache = TextCache(llm, os.path.join(ROOT, "cache"))
prompts.use_more_training_phrasings()
MODES = ["win", "lose", "even"]
v1 = {m: list(prompts.CONTROL[m]["train"]) for m in MODES}
dev = {m: list(prompts.CONTROL[m]["test"]) + list(prompts.CONTROL_EXTRA[m]) for m in MODES}
blind = None
p_blind = os.path.join(ROOT, "data", "phrasings_blind_test.json")
if os.path.exists(p_blind):
    blind = json.load(open(p_blind))
v2 = None
p_v2 = os.path.join(ROOT, "data", "phrasings_train_v2.json")
if os.path.exists(p_v2):
    v2 = json.load(open(p_v2))
    banned = {norm(t) for m in MODES for t in dev[m]}
    if blind:
        banned |= {norm(r["text"]) for m in MODES for r in blind[m]}
    n0 = sum(len(v2[m]) for m in MODES)
    v2 = {m: [r for r in v2[m] if norm(r["text"]) not in banned] for m in MODES}
    log("v2 training phrasings removed for matching a dev/blind phrasing:", n0 - sum(len(v2[m]) for m in MODES))


def train_set(spec, seed):
    rng = np.random.RandomState(seed)
    out = {m: [] for m in MODES}
    for part in spec.split("+"):
        name, _, n = part.partition(":")
        for m in MODES:
            if name == "v1":
                ts = list(v1[m])
            else:
                rows = v2[m]
                if n:   # stratified by category
                    cats = sorted({r["cat"] for r in rows}); per = int(n) // len(cats)
                    ts = []
                    for c in cats:
                        rc = [r["text"] for r in rows if r["cat"] == c]
                        ts += list(rng.permutation(rc)[:per])
                else:
                    ts = [r["text"] for r in rows]
            out[m] += [t for t in ts if t not in out[m]]
    return out


strength = [tpl.format(k=k) for tpl in prompts.STRENGTH_TEMPLATES_TRAIN for k in prompts.STRENGTH_TRAIN_LEVELS]
all_texts = set(strength)
for m in MODES:
    all_texts |= set(v1[m]) | set(dev[m])
    if v2: all_texts |= {r["text"] for r in v2[m]}
    if blind and args.blind: all_texts |= {r["text"] for r in blind[m]}
all_texts = sorted(all_texts)
cache.warm(all_texts)
D = control.load_positions(ROOT)

def bow(t, dim=4096):
    """Hashed bag of word unigrams and bigrams: no language model at all."""
    import zlib
    w = re.findall(r"[a-z']+", t.lower()); v = torch.zeros(dim)
    for tok in w + [a + " " + b for a, b in zip(w, w[1:])]:
        v[zlib.crc32(tok.encode()) % dim] += 1.0
    return v


def emb_mean(t):
    """Mean of the language model's input embeddings: its vocabulary, none of its computation."""
    ids = llm.tok(t, return_tensors="pt", add_special_tokens=False).input_ids
    return llm.model.get_input_embeddings()(ids)[0].mean(0).detach()


STATE = {
    "bow": bow, "embmean": emb_mean,
    "seqmean": lambda t: cache.seq(t).mean(0),
    "last+seqmean": lambda t: torch.cat([cache.last(t), cache.seq(t).mean(0)]),
    "base": lambda t: cache.last(t),
    "multi": lambda t: torch.cat([cache.last(t, L) for L in (10, 14, 18, 22, 26)]),
    "multi3": lambda t: torch.cat([cache.last(t, L) for L in (14, 18, 22)]),
    "late": lambda t: cache.last(t, 24),
    "final": lambda t: cache.last(t, 32),
}
out_path = os.path.join(ROOT, "results", f"robust{args.tag}.jsonl")
for variant in args.variants.split(","):
    sname, _, opt = variant.partition("/")
    H = {t: STATE[sname](t) for t in all_texts}
    d = next(iter(H.values())).numel()
    for seed in range(args.seeds):
        torch.manual_seed(seed)
        tr = train_set(args.train, seed)
        for m in MODES:
            prompts.CONTROL[m]["train"] = tr[m]
        model = control.ControlModel("steer", d, ROOT, ports=["fc1"], wmode="film", example=D["X"][:512])
        kw = {}
        if "noise" in opt: kw["noise"] = 0.5
        control.train_control(model, D, H, steps=args.steps, seed=seed, **kw)
        ev = control.eval_phrasings(model, D, H, dev)
        rec = dict(variant=variant, train=args.train, n_train={m: len(tr[m]) for m in MODES}, seed=seed, steps=args.steps,
                   dev={m: dict(mean=ev[m]["mean"], followed=ev[m]["followed"]) for m in MODES},
                   dev_misread={m: float(np.mean([v < 0.3 for v in ev[m]["per"].values()])) for m in ("win", "lose")})
        if args.blind and blind:
            bl = {}
            for m in MODES:
                e = control.eval_phrasings(model, D, H, {m: [r["text"] for r in blind[m]]})[m]["per"]
                cats = sorted({r["cat"] for r in blind[m]})
                bl[m] = dict(mean=float(np.mean(list(e.values()))), followed=float(np.mean([v > 0.7 for v in e.values()])),
                             by_cat={c: dict(mean=float(np.mean([e[r["text"]] for r in blind[m] if r["cat"] == c])),
                                             followed=float(np.mean([e[r["text"]] > 0.7 for r in blind[m] if r["cat"] == c]))) for c in cats})
            rec["blind"] = bl
        log(json.dumps({k: v for k, v in rec.items() if k != "blind"}))
        if "blind" in rec:
            log("  blind", {m: (round(rec["blind"][m]["mean"], 3), round(rec["blind"][m]["followed"], 3)) for m in MODES})
        with open(out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
log("done")

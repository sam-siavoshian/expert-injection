"""(a) Full games with the steered expert, averaged over ALL unseen phrasings of each instruction.
(b) Zero-shot baselines for reading: the frozen LLM with the board as text, and with the
    board plus the expert's move as text (a verbalised tool call), no bridge.
(c) Majority-answer reference for each question.
"""
import sys, os, json, time, random
import numpy as np, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import c4, prompts, control, fused
from graft.llm import SplitLLM
from graft.textcache import TextCache
from graft.expert import C4Policy

torch.set_num_threads(4)
log = lambda *a: print(*a, flush=True)
llm = SplitLLM("HuggingFaceTB/SmolLM2-360M-Instruct", frac=0.5625)
cache = TextCache(llm, os.path.join(ROOT, "cache"))
D = fused.add_labels(control.load_positions(ROOT))
solver = c4.Solver(); solver.solve(0, 0)

# ---------------------------------------------------------------- (a) games
texts = []
for mode, d in prompts.CONTROL.items():
    texts += d["train"] + d["test"]
levels = sorted(prompts.STRENGTH_TRAIN_LEVELS + prompts.STRENGTH_TEST_LEVELS)
for tpl in prompts.STRENGTH_TEMPLATES_TRAIN + prompts.STRENGTH_TEMPLATES_TEST:
    texts += [tpl.format(k=k) for k in levels]
texts += prompts.PROBES
cache.warm(texts)
H = {t: cache.last(t) for t in texts}
torch.manual_seed(0)
model = control.ControlModel("steer", llm.d, ROOT, ports=["fc1"], wmode="film", example=D["X"][:512])  # the default write
control.train_control(model, D, H, steps=1500, seed=0, log=log)
none = control.ControlModel("none", llm.d, ROOT)
N = 100
out = {"modes": {}, "per_phrasing": {}, "probes": {}}
for opp in ("random", "greedy", "optimal"):
    out["modes"][f"none/{opp}"] = control.play_games(none, H[texts[0]], opp, n_games=600, seed=0, solver=solver)
for mode in ("win", "lose", "even"):
    for opp in ("random", "greedy", "optimal"):
        agg = []
        for i, text in enumerate(prompts.CONTROL[mode]["test"]):
            r = control.play_games(model, H[text], opp, n_games=N, seed=i, solver=solver)
            agg.append(r); out["per_phrasing"][f"{mode}/{opp}/{text}"] = r
        out["modes"][f"{mode}/{opp}"] = {k: float(np.mean([a[k] for a in agg])) for k in agg[0]}
        log(mode, opp, {k: round(v, 3) for k, v in out["modes"][f"{mode}/{opp}"].items()})
res = control.eval_positions(model, D, H, n_eval=5000)
out["probes"] = res["probes"]
out["macros"] = {
    "gameLoseGreedyLoss": f"{100 * out['modes']['lose/greedy']['loss']:.0f}\\%",
    "gameNoneGreedyLoss": f"{100 * out['modes']['none/greedy']['loss']:.0f}\\%",
    "gameWinGreedyWin": f"{100 * out['modes']['win/greedy']['win']:.0f}\\%",
    "gameNoneGreedyWin": f"{100 * out['modes']['none/greedy']['win']:.0f}\\%",
    "gameEvenGreedyDraw": f"{100 * out['modes']['even/greedy']['draw']:.0f}\\%",
    "gameNoneGreedyDraw": f"{100 * out['modes']['none/greedy']['draw']:.0f}\\%",
    "gameLoseRandomLoss": f"{100 * out['modes']['lose/random']['loss']:.0f}\\%",
    "gameEvenOptimalDraw": f"{100 * out['modes']['even/optimal']['draw']:.0f}\\%",
}
json.dump(out, open(os.path.join(ROOT, "results", "games.json"), "w"), indent=1)
log("probes", {k: [round(x, 3) for x in v] for k, v in res["probes"].items()})

# ---------------------------------------------------------------- (c) majority
json.dump(fused.majority_baselines(D), open(os.path.join(ROOT, "results", "majority.json"), "w"), indent=1)

# ---------------------------------------------------------------- (b) zero-shot reading
if os.path.exists(os.path.join(ROOT, "results", "zeroshot.json")):
    log("zero-shot results exist; done"); sys.exit()
ans = fused.answer_vocab(llm)
HINT = {"move": "Answer with a single column number from 1 to 5.", "worst": "Answer with a single column number from 1 to 5.",
        "value": "Answer with one word: win, draw, or loss.", "tactic": "Answer with one word: yes or no."}
expert = C4Policy(); expert.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", "c4_expert.pt"))); expert.eval()
rng = random.Random(0)
te = (D["split"] == 2).nonzero().squeeze(1).tolist()
zs = {"board": {}, "tool": {}, "n": 120}
t0 = time.time()
for qt in fused.QTYPES:
    pos = rng.sample(te, zs["n"])
    hits = {"board": 0, "tool": 0}; n = 0
    for p in pos:
        idx = torch.tensor([p])
        with torch.no_grad():
            a = expert(D["X"][idx]).masked_fill(~D["legal"][idx], -1e9).argmax(1)
        tgt = fused.question_target(D, qt, idx, a)[0]
        if qt == "worst" and not (D["sets"]["lose"][idx] != D["legal"][idx].float()).any():
            continue
        board = c4.to_text(int(D["pos"][p]), int(D["mask"][p]))
        q = rng.choice(prompts.QUESTIONS[qt]["test"])
        base = (f"We are playing Connect Four on a board with 5 columns and 4 rows. X is you, O is me, and it is your turn.\n"
                f"{board}\nColumns are numbered 1 to 5 from left to right.\n")
        for cond, extra in (("board", ""), ("tool", f"A game engine was consulted. Engine output: play column {int(a) + 1}.\n")):
            logits = llm.full_logits(base + extra + f"{q} {HINT[qt]}")[-1]
            pred = int(logits[torch.tensor(ans[qt])].argmax())
            hits[cond] += int(tgt[pred] > 0)
        n += 1
    for cond in hits:
        zs[cond][qt] = hits[cond] / n
    log(qt, {c: round(hits[c] / n, 3) for c in hits}, f"{time.time()-t0:.0f}s")
json.dump(zs, open(os.path.join(ROOT, "results", "zeroshot.json"), "w"), indent=1)
log("done")

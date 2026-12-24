"""Control: can a frozen LLM's residual state steer a frozen expert?

Usage: python experiments/02_control.py --suite main|ports|data|layers|quick [--llm NAME] [--seeds 3]
Results are appended to results/control_<suite>_<llm>.jsonl
"""
import sys, os, json, time, argparse
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import c4, prompts, control
from graft.llm import SplitLLM
from graft.textcache import TextCache

ap = argparse.ArgumentParser()
ap.add_argument("--suite", default="quick")
ap.add_argument("--llm", default="HuggingFaceTB/SmolLM2-360M-Instruct")
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--games", type=int, default=400)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--frac", type=float, default=0.5625)
args = ap.parse_args()
torch.set_num_threads(4)


def log(*a):
    print(*a, flush=True)


# ---- every instruction text we will need --------------------------------------------------
texts = []
for mode, d in prompts.CONTROL.items():
    texts += d["train"] + d["test"]
levels = sorted(prompts.STRENGTH_TRAIN_LEVELS + prompts.STRENGTH_TEST_LEVELS)
for tpl in prompts.STRENGTH_TEMPLATES_TRAIN + prompts.STRENGTH_TEMPLATES_TEST:
    texts += [tpl.format(k=k) for k in levels]
texts += prompts.PROBES

llm = SplitLLM(args.llm, frac=args.frac)
cache = TextCache(llm, os.path.join(ROOT, "cache"))
t0 = time.time()
cache.warm(texts)
log(f"LLM {args.llm}: {llm.n_layers} layers, d={llm.d}, bridge layer {llm.layer}; cached {len(texts)} prompts in {time.time()-t0:.0f}s")

D = control.load_positions(ROOT)
solver = c4.Solver(); solver.solve(0, 0)


def H_at(layer):
    return {t: cache.last(t, layer) for t in texts}


def run(cfg, seed):
    torch.manual_seed(seed)
    layer = cfg.get("layer", llm.layer)
    H = H_at(layer)
    model = control.ControlModel(cfg["variant"], llm.d, ROOT, ports=cfg.get("ports"),
                                 wmode=cfg.get("wmode", "add"), rank=cfg.get("rank", 64),
                                 per_channel=cfg.get("per_channel", False), example=D["X"][:512])
    n_params = sum(p.numel() for p in model.trainable())
    t0 = time.time()
    if cfg["variant"] != "none":
        control.train_control(model, D, H, steps=cfg.get("steps", args.steps), seed=seed,
                              n_train_pos=cfg.get("n_train_pos"), log=log, lr=cfg.get("lr", args.lr))
    res = control.eval_positions(model, D, H, n_eval=5000)
    games = {}
    if cfg.get("games", True):
        for mode in ("win", "lose", "even"):
            text = prompts.CONTROL[mode]["test"][0]
            for opp in ("random", "greedy", "optimal"):
                games[f"{mode}/{opp}"] = control.play_games(model, H[text], opp, n_games=args.games,
                                                            seed=seed, solver=solver)
        for k in levels:
            text = prompts.STRENGTH_TEMPLATES_TRAIN[0].format(k=k)
            games[f"strength{k}/greedy"] = control.play_games(model, H[text], "greedy", n_games=args.games,
                                                              sample=True, seed=seed, solver=solver)
    out = dict(cfg=cfg, seed=seed, llm=args.llm, layer=layer, trainable_params=n_params,
               train_seconds=time.time() - t0, positions=res, games=games)
    log(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()
                    if not isinstance(v, dict)}))
    if games:
        log({k: (round(v["win"], 2), round(v["draw"], 2), round(v["loss"], 2)) for k, v in games.items() if "strength" not in k})
    return out


ALL = control.ALL_PORTS
SUITES = {
    "quick": [dict(name="steer_all_film", variant="steer", ports=ALL, wmode="film", games=False)],
    "main": [
        dict(name="unsteered", variant="none", seeds=1),
        dict(name="argmax_post", variant="argmax_post"),
        dict(name="logit_post", variant="logit_post"),
        dict(name="steer_out_add", variant="steer", ports=["out"], wmode="add", seeds=1),
        dict(name="steer_fc1_film", variant="steer", ports=["fc1"], wmode="film"),
        dict(name="steer_all_film", variant="steer", ports=ALL, wmode="film"),
        dict(name="steer_all_add", variant="steer", ports=ALL, wmode="add", seeds=1),
        dict(name="random_expert_film", variant="random_expert", ports=ALL, wmode="film", seeds=1),
        dict(name="scratch_film", variant="scratch", ports=ALL, wmode="film", seeds=1),
        dict(name="finetune_film", variant="finetune", ports=ALL, wmode="film", seeds=1),
    ],
    "ports": [dict(name=f"film_{p}", variant="steer", ports=[p], wmode="film", games=False) for p in ("stem", "block1", "block2", "block3", "attn")],
    "data": [dict(name=f"{v}_n{n}", variant=v, ports=["fc1"], wmode="film", n_train_pos=n, games=False)
             for n in (300, 3000) for v in ("steer", "scratch")],
    "layers": [dict(name=f"film_all_L{L}", variant="steer", ports=ALL, wmode="film", layer=L, games=False)
               for L in (0, 2, 4, 8, 12, 16, 20, 24, 28, 32)],
}

out_path = os.path.join(ROOT, "results", f"control_{args.suite}_{args.llm.split('/')[-1]}.jsonl")
done = set()
if os.path.exists(out_path):
    for line in open(out_path):
        r = json.loads(line); done.add((r["cfg"]["name"], r["seed"]))
for cfg in SUITES[args.suite]:
    for seed in range(cfg.get("seeds", args.seeds)):
        if (cfg["name"], seed) in done:
            continue
        if cfg.get("layer", 0) > llm.n_layers:
            continue
        log(f"=== {cfg['name']} seed {seed}")
        r = run(cfg, seed)
        with open(out_path, "a") as f:
            f.write(json.dumps(r) + "\n")
log("done")

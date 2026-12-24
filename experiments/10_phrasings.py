"""How many training phrasings per instruction does the write path need to follow unseen ones?"""
import sys, os, json, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import prompts, control
from graft.llm import SplitLLM
from graft.textcache import TextCache
torch.set_num_threads(4)
llm = SplitLLM("HuggingFaceTB/SmolLM2-360M-Instruct", frac=0.5625)
cache = TextCache(llm, os.path.join(ROOT, "cache"))
texts = []
for mode, d in prompts.CONTROL.items():
    texts += d["train"] + d["test"]
levels = sorted(prompts.STRENGTH_TRAIN_LEVELS + prompts.STRENGTH_TEST_LEVELS)
for tpl in prompts.STRENGTH_TEMPLATES_TRAIN + prompts.STRENGTH_TEMPLATES_TEST:
    texts += [tpl.format(k=k) for k in levels]
texts += prompts.PROBES
for _m in prompts.MORE_TRAIN:
    texts += prompts.MORE_TRAIN[_m]
for _m in prompts.CONTROL_EXTRA:
    texts += prompts.CONTROL_EXTRA[_m]
cache.warm(texts)
H = {t: cache.last(t) for t in texts}
D = control.load_positions(ROOT)
out = []
for n in (6, 30, 60):
    if n == 60:
        prompts.use_more_training_phrasings()  # both batches: 74 / 58 / 63 phrasings
    for seed in range(2):
        torch.manual_seed(seed)
        m = control.ControlModel("steer", llm.d, ROOT, ports=["fc1"], wmode="film", example=D["X"][:512])
        control.train_control(m, D, H, steps=1500, seed=seed, max_phrasings=None if n == 60 else n)
        r = control.eval_positions(m, D, H, n_eval=4000)
        ex = control.eval_phrasings(m, D, H, prompts.CONTROL_EXTRA)
        rec = {"n": n, "seed": seed, **{k: v for k, v in r.items() if isinstance(v, float)},
               **{f"extra/{k}": v["mean"] for k, v in ex.items()}, **{f"extra_followed/{k}": v["followed"] for k, v in ex.items()}}
        out.append(rec); print(json.dumps(rec), flush=True)
        json.dump(out, open(os.path.join(ROOT, "results", "phrasings.json"), "w"), indent=1)

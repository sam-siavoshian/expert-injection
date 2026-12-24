"""Does a better frozen LLM give better steering on unseen phrasings?  Same bridge, same
expert, different language models.  The write path needs only the LLM's lower half
(forward passes, no gradients through the LLM), so this is cheap.

For each LLM:  pick the bridge layer by 5-fold cross-validation of a linear intent probe
over TRAINING phrasings only, then train the write path at that layer and evaluate on
held-out phrasings.
"""
import sys, os, json, time
import numpy as np, torch, torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import prompts, control
from graft.llm import SplitLLM
from graft.textcache import TextCache

torch.set_num_threads(4)
log = lambda *a: print(*a, flush=True)
LLMS = ["HuggingFaceTB/SmolLM2-135M-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct",
        "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]
MODES = ["win", "lose", "even"]
texts = []
for mode, d in prompts.CONTROL.items():
    texts += d["train"] + d["test"]
levels = sorted(prompts.STRENGTH_TRAIN_LEVELS + prompts.STRENGTH_TEST_LEVELS)
for tpl in prompts.STRENGTH_TEMPLATES_TRAIN + prompts.STRENGTH_TEMPLATES_TEST:
    texts += [tpl.format(k=k) for k in levels]
texts += prompts.PROBES
for _m in prompts.CONTROL_EXTRA:
    texts += prompts.CONTROL_EXTRA[_m]
D = control.load_positions(ROOT)


def probe_acc(Xa, ya, Xb, yb, seed=0):
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-6
    a, b = (Xa - mu) / sd, (Xb - mu) / sd
    torch.manual_seed(seed)
    W = torch.zeros(a.shape[1], 3, requires_grad=True); bias = torch.zeros(3, requires_grad=True)
    opt = torch.optim.Adam([W, bias], lr=1e-3)
    for _ in range(300):
        loss = F.cross_entropy(F.dropout(a, 0.5) @ W + bias, ya) + 1e-2 * (W ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return float(((b @ W + bias).argmax(1) == yb).float().mean())


out_path = os.path.join(ROOT, "results", "llm_scale.jsonl")
done = {json.loads(l)["llm"] for l in open(out_path)} if os.path.exists(out_path) else set()
for name in LLMS:
    if name in done:
        continue
    t0 = time.time()
    llm = SplitLLM(name)
    cache = TextCache(llm, os.path.join(ROOT, "cache"))
    cache.warm(texts)
    n_params = sum(p.numel() for p in llm.model.parameters())
    log(f"{name}: {llm.n_layers} layers d={llm.d} params={n_params/1e6:.0f}M cached in {time.time()-t0:.0f}s")
    tr = [(t, i) for i, m in enumerate(MODES) for t in prompts.CONTROL[m]["train"]]
    te = [(t, i) for i, m in enumerate(MODES) for t in prompts.CONTROL[m]["test"]]
    ytr = torch.tensor([i for _, i in tr]); yte = torch.tensor([i for _, i in te])
    perm = torch.randperm(len(tr), generator=torch.Generator().manual_seed(0))
    folds = [perm[k::5] for k in range(5)]
    cv, heldout = {}, {}
    for L in range(1, llm.n_layers + 1):
        Xtr = torch.stack([cache.last(t, L) for t, _ in tr]); Xte = torch.stack([cache.last(t, L) for t, _ in te])
        accs = []
        for k in range(5):
            val = folds[k]; trn = torch.cat([folds[j] for j in range(5) if j != k])
            accs.append(probe_acc(Xtr[trn], ytr[trn], Xtr[val], ytr[val]))
        cv[L] = float(np.mean(accs)); heldout[L] = probe_acc(Xtr, ytr, Xte, yte)
    best = max(cv, key=lambda L: (cv[L], -abs(L - llm.n_layers * 0.55)))
    log(f"  layer chosen by CV on training phrasings: {best}  (cv {cv[best]:.3f}, probe held-out {heldout[best]:.3f})")
    runs = []
    for seed in range(2):
        torch.manual_seed(seed)
        H = {t: cache.last(t, best) for t in texts}
        model = control.ControlModel("steer", llm.d, ROOT, ports=["fc1"], wmode="film", example=D["X"][:512])  # default write
        control.train_control(model, D, H, steps=1500, seed=seed)
        res = control.eval_positions(model, D, H, n_eval=4000)
        res["extra"] = control.eval_phrasings(model, D, H, prompts.CONTROL_EXTRA)
        runs.append(res)
        log("  seed", seed, {k: round(v, 3) for k, v in res.items() if isinstance(v, float)})
        log("  extra unseen", {m: (round(v["mean"], 3), round(v["followed"], 3)) for m, v in res["extra"].items()})
    rec = dict(llm=name, params=n_params, n_layers=llm.n_layers, d=llm.d, layer=best, cv=cv, probe_heldout=heldout, runs=runs)
    with open(out_path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    del llm, cache
log("done")

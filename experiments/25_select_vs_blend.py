"""Isolating control for "select, do not blend": the SAME five-class selector and the SAME solved writes, applied
either as the single selected write (argmax) or as the probability-weighted blend of the writes.
Blind instructions; aggregates only.  No language-model pass: states are cached by experiments/22 and 24."""
import sys, os, json, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import control, fused
from graft.bridge import SelectWriter, ExpertSocket
from graft.expert import C4Policy
short = "SmolLM2-360M-Instruct"
torch.set_num_threads(2)
D = fused.add_labels(control.load_positions(ROOT))
sd = torch.load(os.path.join(ROOT, "ckpt", f"select5_{short}.pt"))
w = SelectWriter(sd["sel.weight"].shape[1], "fc1", sd["gamma"].shape[1], sd["gamma"].shape[0]); w.load_state_dict(sd)
STATES = torch.load(os.path.join(ROOT, "cache", f"select_states_{short}.pt"))
e = C4Policy(); e.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", "c4_expert.pt"))); e.eval()
socket = ExpertSocket(e, D["X"][:512], write_ports=["fc1"], read_taps=[])
te = (D["split"] == 2).nonzero().squeeze(1)[:4000]
te = te[(D["sets"]["win"][te] != D["sets"]["lose"][te]).any(1)]
X, legal = D["X"][te], D["legal"][te]
MODES = ["win", "lose", "even"]
blind = json.load(open(os.path.join(ROOT, "data", "phrasings_blind_test.json")))
rs = np.random.RandomState(0)
ci = lambda v: [float(np.percentile([np.asarray(v, float)[rs.randint(0, len(v), len(v))].mean() for _ in range(2000)], q)) for q in (2.5, 97.5)]
@torch.no_grad()
def play(text, how):
    z = w.sel(w.norm(STATES[text][None]))[0]; p = torch.softmax(z, -1)
    if how == "select":
        g, d = w.gamma[int(z.argmax())], w.delta[int(z.argmax())]
    else:
        g, d = p @ w.gamma, p @ w.delta
    y = socket(X, {"fc1": (d[None].expand(len(X), -1), g[None].expand(len(X), -1))})[0]
    return y.masked_fill(~legal, -1e9).argmax(1), float(p.max())
res = {}
for how in ("select", "blend"):
    rows = []
    for m in MODES:
        for r in blind[m]:
            act, conf = play(r["text"], how)
            inset = {mm: float(D["sets"][mm][te].bool()[torch.arange(len(act)), act].float().mean()) for mm in MODES}
            rows.append(dict(mode=m, acc=inset[m], win=inset["win"], lose=inset["lose"], conf=conf))
    unsure = [r for r in rows if r["conf"] < 0.9]
    res[how] = dict(followed=float(np.mean([r["acc"] > 0.7 for r in rows])), followed_ci=ci([r["acc"] > 0.7 for r in rows]),
                    mean=float(np.mean([r["acc"] for r in rows])), by_mode={m: float(np.mean([r["acc"] for r in rows if r["mode"] == m])) for m in MODES},
                    opposite=float(np.mean([(r["lose"] > 0.7) if r["mode"] == "win" else (r["win"] > 0.7) for r in rows if r["mode"] != "even"])),
                    n_unsure=len(unsure), followed_unsure=float(np.mean([r["acc"] > 0.7 for r in unsure])) if unsure else None,
                    mean_unsure=float(np.mean([r["acc"] for r in unsure])) if unsure else None,
                    neither=float(np.mean([max(r["acc"], r["win"], r["lose"]) <= 0.7 for r in rows])))
    res[how]["_f"] = [float(r["acc"] > 0.7) for r in rows]
    print(how, json.dumps({k: v for k, v in res[how].items() if k != "_f"}), flush=True)
d = np.array(res["select"].pop("_f")) - np.array(res["blend"].pop("_f"))
bs = [d[rs.randint(0, len(d), len(d))].mean() for _ in range(5000)]
res["paired_difference_followed"] = dict(mean=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], select_only=int((d > 0).sum()), blend_only=int((d < 0).sum()))
print("paired:", res["paired_difference_followed"], flush=True)
# temperature sweep: the blend with softmax(z / T).  T -> 0 is selection; the sweep shows how the deficit depends on the selector's confidence
@torch.no_grad()
def play_T(text, T):
    p = torch.softmax(w.sel(w.norm(STATES[text][None]))[0] / T, -1); g, d = p @ w.gamma, p @ w.delta
    y = socket(X, {"fc1": (d[None].expand(len(X), -1), g[None].expand(len(X), -1))})[0]
    return y.masked_fill(~legal, -1e9).argmax(1)
res["temperature"] = {}
for T in (2.0, 1.0, 0.5, 0.25, 0.1):
    rows = []
    for m in MODES:
        for r in blind[m]:
            act = play_T(r["text"], T); sets = D["sets"][m][te].bool()
            rows.append((m, float(sets[torch.arange(len(act)), act].float().mean())))
    res["temperature"][str(T)] = dict(followed=float(np.mean([a > 0.7 for _, a in rows])), by_mode={m: float(np.mean([a for mm, a in rows if mm == m])) for m in MODES})
    print("T", T, res["temperature"][str(T)], flush=True)
json.dump(res, open(os.path.join(ROOT, "results", "select_vs_blend.json"), "w"), indent=1)
print("done")

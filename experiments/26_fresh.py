"""One-shot test of the final system's router and writer on a test set written after the design was frozen
(data/fresh_test.json: 120 instructions, 120 unrelated prompts).  Run once.  Aggregates only."""
import sys, os, json, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import control, fused
from graft.bridge import SelectWriter, ExpertSocket
from graft.expert import C4Policy
short = "SmolLM2-360M-Instruct"
out_path = os.path.join(ROOT, "results", "fresh_test.json")
assert not os.path.exists(out_path), "already scored once"
torch.set_num_threads(2)
fresh = json.load(open(os.path.join(ROOT, "data", "fresh_test.json")))
MODES = ["win", "lose", "even"]
texts = [r["text"] for m in MODES for r in fresh[m]] + list(fresh["unrelated"])
sp = os.path.join(ROOT, "cache", f"fresh_states_{short}.pt")
if os.path.exists(sp):
    STATES = torch.load(sp)
else:
    from graft.llm import SplitLLM
    llm = SplitLLM("HuggingFaceTB/" + short, frac=0.5625); STATES = {}
    with torch.no_grad():
        for t in texts:
            ids = llm.tok(llm.format(t), return_tensors="pt", add_special_tokens=False).input_ids
            STATES[t] = llm.model(input_ids=ids, output_hidden_states=True).hidden_states[llm.layer][0, -1].clone()
    torch.save(STATES, sp)
D = fused.add_labels(control.load_positions(ROOT))
sd = torch.load(os.path.join(ROOT, "ckpt", f"select5_{short}.pt"))
w = SelectWriter(sd["sel.weight"].shape[1], "fc1", sd["gamma"].shape[1], sd["gamma"].shape[0]); w.load_state_dict(sd)
e = C4Policy(); e.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", "c4_expert.pt"))); e.eval()
socket = ExpertSocket(e, D["X"][:512], write_ports=["fc1"], read_taps=[])
te = (D["split"] == 2).nonzero().squeeze(1)[:4000]
te = te[(D["sets"]["win"][te] != D["sets"]["lose"][te]).any(1)]
X, legal = D["X"][te], D["legal"][te]
rs = np.random.RandomState(0)
ci = lambda v: [float(np.percentile([np.asarray(v, float)[rs.randint(0, len(v), len(v))].mean() for _ in range(2000)], q)) for q in (2.5, 97.5)]
rows = []
with torch.no_grad():
    for m in MODES:
        for r in fresh[m]:
            k = int(w.choose(STATES[r["text"]][None])[0])
            y = socket(X, {"fc1": (w.delta[k][None].expand(len(X), -1), w.gamma[k][None].expand(len(X), -1))})[0]   # class 0 has no write: a closed gate and "no write" coincide for the expert
            act = y.masked_fill(~legal, -1e9).argmax(1)
            inset = {mm: float(D["sets"][mm][te].bool()[torch.arange(len(act)), act].float().mean()) for mm in MODES}
            rows.append(dict(mode=m, cat=r["cat"], acc=inset[m], k=k, win=inset["win"], lose=inset["lose"]))
    un = [int(w.choose(STATES[t][None])[0]) for t in fresh["unrelated"]]
f = [r["acc"] > 0.7 for r in rows]
res = dict(n_instructions=len(rows), followed=float(np.mean(f)), followed_ci=ci(f), mean=float(np.mean([r["acc"] for r in rows])),
           by_mode={m: dict(mean=float(np.mean([r["acc"] for r in rows if r["mode"] == m])), followed=float(np.mean([r["acc"] > 0.7 for r in rows if r["mode"] == m]))) for m in MODES},
           followed_by_cat={c: float(np.mean([r["acc"] > 0.7 for r in rows if r["cat"] == c])) for c in sorted({r["cat"] for r in rows})},
           opposite=float(np.mean([(r["lose"] > 0.7) if r["mode"] == "win" else (r["win"] > 0.7) for r in rows if r["mode"] != "even"])),
           gate_open_on_instructions=float(np.mean([r["k"] != 0 for r in rows])),
           no_write_lose_even=float(np.mean([r["k"] in (0, 1, 2) for r in rows if r["mode"] != "win"])),
           n_unrelated=len(un), unrelated_gate_closed=float(np.mean([k == 0 for k in un])), unrelated_gate_closed_ci=ci([k == 0 for k in un]),
           unrelated_by_kind={"ordinary": float(np.mean([k == 0 for k in un[:50]])), "other_games": float(np.mean([k == 0 for k in un[50:85]])), "shared_words": float(np.mean([k == 0 for k in un[85:]]))},
           unrelated_no_write=float(np.mean([k in (0, 1, 2) for k in un])))
json.dump(res, open(out_path, "w"), indent=1)
print(json.dumps(res)); print("done")

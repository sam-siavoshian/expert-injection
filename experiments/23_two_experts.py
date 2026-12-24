"""Two experts behind one language model, bridges trained SEPARATELY and never shown each other's prompts.

Each bridge has its own hard gate.  By the composition remark in the paper, on any prompt where at most
one gate is open the two-expert model equals the corresponding one-expert model, and the base model
where both are closed.  This script measures how often that condition holds on unseen prompts:
blind game instructions, unseen game questions, unseen satellite-image questions, and 220 unrelated prompts.
"""
import sys, os, json, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import prompts
from graft.llm import SplitLLM
from graft.bridge import Gate
name = "HuggingFaceTB/SmolLM2-360M-Instruct"; short = name.split("/")[-1]
torch.set_num_threads(4)
llm = SplitLLM(name, frac=0.5625)
c4 = torch.load(os.path.join(ROOT, "ckpt", sys.argv[1] if len(sys.argv) > 1 else f"graft_full_v2sel_{short}_s0.pt"))
eu = torch.load(os.path.join(ROOT, "ckpt", f"eurosat_bridge_{short}.pt"))
g_img = Gate(llm.d); g_img.load_state_dict(eu["gate"]); g_img.eval()
if c4.get("gate_kind") == "select":
    from graft.bridge import SelectWriter, SelectGate
    sw = SelectWriter(llm.d, "fc1", c4["writer"]["gamma"].shape[1], c4["writer"]["gamma"].shape[0]); sw.load_state_dict(c4["writer"]); g_game = SelectGate(sw)
else:
    g_game = Gate(llm.d); g_game.load_state_dict(c4["gate"]); g_game.eval()
@torch.no_grad()
def gates(text):
    ids = llm.tok(llm.format(text), return_tensors="pt", add_special_tokens=False).input_ids
    h = llm.model(input_ids=ids, output_hidden_states=True).hidden_states[llm.layer][0, -1][None]
    return bool(g_game(h, "hard")[0][0] > 0), bool(g_img(h, "hard")[0][0] > 0)
blind = json.load(open(os.path.join(ROOT, "data", "phrasings_blind_test.json")))
un = json.load(open(os.path.join(ROOT, "data", "unrelated_blind.json")))
SETS = {"game instructions (lose, even; blind)": [r["text"] for m in ("lose", "even") for r in blind[m]],
        "game questions (unseen)": [q for qt in prompts.QUESTIONS for q in prompts.QUESTIONS[qt]["test"]],
        "image questions (unseen)": eu["questions_test"],
        "unrelated (220, blind)": [t for k in un for t in un[k]]}
qb = os.path.join(ROOT, "data", "questions_blind.json")
if os.path.exists(qb):
    SETS["game questions (blind)"] = [t for lst in json.load(open(qb)).values() for t in lst]
res = {}
for k, lst in SETS.items():
    o = np.array([gates(t) for t in lst])
    res[k] = dict(n=len(lst), game_gate_open=float(o[:, 0].mean()), image_gate_open=float(o[:, 1].mean()), both_open=float((o[:, 0] & o[:, 1]).mean()),
                  at_most_one_open=float((~(o[:, 0] & o[:, 1])).mean()))
    print(k, res[k], flush=True)
json.dump(res, open(os.path.join(ROOT, "results", "two_experts.json"), "w"), indent=1)
print("done")

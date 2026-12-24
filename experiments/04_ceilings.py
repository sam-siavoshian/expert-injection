"""Exact ceilings for any system that sees only the expert's OUTPUT (the tool interface).

By the interface-ceiling theorem (proofs/Proofs/Basic.lean), the best possible
decoder through an interface f is right on  sum_y max_z #{x : f(x)=y, z ok for x}
inputs.  We evaluate that number exactly on the held-out positions, for
  f = the expert's chosen column                       ("argmax")
  f = the chosen column plus which columns are full    ("argmax+legal")
The ceiling is computed in-sample on the evaluation set, so it is an upper bound
on what any decoder, of any capacity, trained on any amount of data, can score there.

Also evaluates the closed-form, zero-training 'negation' write (gain -2).
"""
import sys, os, json
from collections import defaultdict
import numpy as np, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import control, fused
from graft.expert import C4Policy

D = fused.add_labels(control.load_positions(ROOT))
net = C4Policy(); net.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", "c4_expert.pt"))); net.eval()
te = (D["split"] == 2).nonzero().squeeze(1)
X, legal = D["X"][te], D["legal"][te]
with torch.no_grad():
    logits = net(X)
masked = logits.masked_fill(~legal, -1e9)
a_star = masked.argmax(1)
legal_code = (legal.long() * (2 ** torch.arange(5))).sum(1)
contested = (D["sets"]["win"][te] != D["sets"]["lose"][te]).any(1)
worst_nontrivial = (D["sets"]["lose"][te] != legal.float()).any(1)


def ceiling(keys, ok, keep):
    """keys: (N,) interface value; ok: (N, n_answers) 0/1 acceptability; keep: (N,) bool."""
    table = defaultdict(lambda: np.zeros(ok.shape[1]))
    for k, row in zip(keys[keep].tolist(), ok[keep].numpy()):
        table[k] += row
    return float(sum(v.max() for v in table.values()) / keep.sum().item())


interfaces = {"argmax": a_star, "argmax+legal": a_star * 32 + legal_code}
all_true = torch.ones(len(te), dtype=torch.bool)
res = {"n_test": len(te), "n_contested": int(contested.sum())}
for name, keys in interfaces.items():
    r = {}
    r["read/value"] = ceiling(keys, torch.nn.functional.one_hot(D["value"][te], 3).float(), all_true)
    r["read/tactic"] = ceiling(keys, torch.nn.functional.one_hot(D["tactic"][te], 2).float(), all_true)
    r["read/worst"] = ceiling(keys, D["sets"]["lose"][te], worst_nontrivial)
    r["read/move"] = 1.0
    for mode in ("win", "lose", "even"):
        r[f"control/{mode}"] = ceiling(keys, D["sets"][mode][te], contested)
    res[name] = r

# unsteered expert and the closed-form negation write
res["expert_optimal_move_acc_all"] = float(D["sets"]["win"][te].gather(1, a_star[:, None]).mean())
res["expert_optimal_move_acc_contested"] = float(D["sets"]["win"][te].gather(1, a_star[:, None]).squeeze(1)[contested].mean())
neg = (-logits).masked_fill(~legal, -1e9).argmax(1)
for mode in ("win", "lose", "even"):
    res[f"unsteered/{mode}"] = float(D["sets"][mode][te].gather(1, a_star[:, None]).squeeze(1)[contested].mean())
    res[f"negation/{mode}"] = float(D["sets"][mode][te].gather(1, neg[:, None]).squeeze(1)[contested].mean())
# check the closed form really produces -logits through the hooks
W, b = net.out.weight.detach(), net.out.bias.detach()
delta = torch.linalg.lstsq(W, (-2 * b)[:, None]).solution.squeeze(1)
with torch.no_grad():
    h = net.fc1(net.attn(net.block3(net.block2(net.block1(net.stem(X[:512]))))))
    steered = net.out(h * (1 + -2.0) + delta)
res["negation_closed_form_max_err"] = float((steered + logits[:512]).abs().max())
json.dump(res, open(os.path.join(ROOT, "results", "ceilings.json"), "w"), indent=1)
print(json.dumps(res, indent=1))

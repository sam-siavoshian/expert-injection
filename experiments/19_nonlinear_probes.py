"""Nonlinear readers of the expert's OUTPUT (and, for reference, of its last hidden layer).

Proposition (kernel separation) says every function of the logits is blind to ker W.  A linear probe
on the logits could still be leaving nonlinear information unused, so we also train a strong
nonlinear reader (gradient-boosted trees and a two-layer network) on the logits, on the logits plus
the legal-move mask, and on the hidden layer.
"""
import sys, os, json, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft import control, fused
from graft.expert import C4Policy
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
torch.set_num_threads(4); torch.manual_seed(0)
D = fused.add_labels(control.load_positions(ROOT))
e = C4Policy(); e.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", "c4_expert.pt"))); e.eval()
feats = {}
e.fc1.register_forward_hook(lambda m, i, o: feats.__setitem__("a", o.detach()))
tr = (D["split"] == 0).nonzero().squeeze(1); te = (D["split"] == 2).nonzero().squeeze(1)
tr = tr[torch.randperm(len(tr), generator=torch.Generator().manual_seed(0))[:60000]]
def run(ix):
    A, Z = [], []
    with torch.no_grad():
        for i in range(0, len(ix), 8192):
            Z.append(e(D["X"][ix[i:i + 8192]])); A.append(feats["a"])
    return torch.cat(A).numpy(), torch.cat(Z).numpy()
Atr, Ztr = run(tr); Ate, Zte = run(te)
Ltr, Lte = D["legal"][tr].float().numpy(), D["legal"][te].float().numpy()
F = {"logits": (Ztr, Zte), "logits+legal": (np.hstack([Ztr, Ltr]), np.hstack([Zte, Lte])), "hidden": (Atr, Ate)}
res = {}
for q in ("value", "tactic"):
    ytr, yte = D[q][tr].numpy(), D[q][te].numpy()
    for fn, (Xtr, Xte) in F.items():
        gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0).fit(Xtr, ytr)
        sc = StandardScaler().fit(Xtr)
        mlp = MLPClassifier(hidden_layer_sizes=(256, 256), max_iter=60, early_stopping=True, random_state=0).fit(sc.transform(Xtr), ytr)
        res[f"{q}/{fn}"] = dict(boosted_trees=float((gb.predict(Xte) == yte).mean()), mlp=float((mlp.predict(sc.transform(Xte)) == yte).mean()))
        print(q, fn, res[f"{q}/{fn}"], flush=True)
# most-frequent-answer rates on the test split (reference rows of the reading tables)
res["majority"] = {q: float(torch.bincount(D[q][te]).max() / len(te)) for q in ("value", "tactic")}
print("majority", res["majority"], flush=True)
json.dump(res, open(os.path.join(ROOT, "results", "nonlinear_probes.json"), "w"), indent=1)
print("done")

import numpy as np, json, os
from scipy.stats import binomtest
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/out/"
conds = {"none": "write2_ctl_none_0.0.npy", "weak mask (earlier pilot's output control)": "write2_ctl_mask_0.0.npy", "write b=32 (earlier pilot's strength)": "write2_ctl_write_32.0.npy",
         "write b=128 (argmax on the old 62 instances)": "write2_sel_write_128.0.npy", "random direction b=32": "write2_ctl_rand_32.0.npy", "random direction b=128": "write2_sel_rand_128.0.npy",
         "scripted: BFS walk (no pushes) + push": "write2_ctl_bfs_0.0.npy", "scripted: state-search shortest prefix": "write2_search_prefix.npy",
         "scripted: BFS else seed-B prefix": "write2_ctl_bfs_else_prefixB_0.0.npy", "scripted: seed-B action prefix": "write2_ctl_prefixB_0.0.npy"}
R = {k: np.load(P + v).astype(bool) for k, v in conds.items()}
feas = R["scripted: BFS walk (no pushes) + push"][0]; N = len(feas); bs = np.random.default_rng(1).choice(N, (4000, N)); out = {"n": N, "bfs_feasible": int(feas.sum()), "rows": {}, "paired": {}}
for k, (w, dn) in R.items():
    b = w & dn; lo, hi = np.percentile(b[bs].mean(1), [2.5, 97.5])
    out["rows"][k] = dict(requested=float(w.mean()), solved=float(dn.mean()), both=float(b.mean()), ci=[float(lo), float(hi)], both_bfs_feasible=float(b[feas].mean()), both_bfs_infeasible=float(b[~feas].mean()))
    print(f"{k:46s} requested {100*w.mean():5.1f} solved {100*dn.mean():5.1f} both {100*b.mean():5.1f} [{100*lo:.1f},{100*hi:.1f}]")
for wk in ("write b=128 (argmax on the old 62 instances)", "write b=32 (earlier pilot's strength)"):
    wb = R[wk][0] & R[wk][1]
    for k in R:
        if k == wk or k == "none": continue
        o = R[k][0] & R[k][1]; a = int((wb & ~o).sum()); c = int((~wb & o).sum())
        out["paired"][f"{wk} vs {k}"] = dict(write_only=a, other_only=c, p=float(binomtest(a, a + c, 0.5).pvalue) if a + c else 1.0)
json.dump(out, open(P + "write_summary.json", "w"), indent=1)

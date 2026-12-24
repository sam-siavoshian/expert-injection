"""A stronger input-only control for the solved game (asked for by a referee): the expert's own architecture, trained from random
weights on board -> game-theoretic value with the same 30,000 labels the probes get.  If this reader matches a probe of the trained
expert's hidden layers, those layers add nothing that the board and the labels do not already give.

    python experiments/58_c4_board_conv.py        ->  results/c4_board_conv.json
"""
import sys, os, json, time, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from graft import control, fused
from graft.expert import C4Policy
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--epochs", type=int, default=20); args = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1"))); t0 = time.time()
D = fused.add_labels(control.load_positions(ROOT)); tr, va, te = [(D["split"] == k).nonzero().squeeze(1) for k in (0, 1, 2)]
tr = tr[torch.randperm(len(tr), generator=torch.Generator().manual_seed(0))[:30000]]; va = va[:20000]; y = D["value"]; X = D["X"].float()
class Out(nn.Module):
    def forward(self, y, p): return y
@torch.no_grad()
def acc(m, idx): return float((torch.cat([m(X[idx[i:i + 4096]]).argmax(1) for i in range(0, len(idx), 4096)]) == y[idx]).float().mean())
def run(seed):
    torch.manual_seed(seed); m = C4Policy(n_actions=3); m.policy = Out(); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=args.epochs * ((len(tr) + 255) // 256)); best = (-1.0, None, None)
    for ep in range(args.epochs):
        m.train(); perm = tr[torch.randperm(len(tr))]
        for i in range(0, len(perm), 256):
            j = perm[i:i + 256]; loss = F.cross_entropy(m(X[j]), y[j]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        m.eval(); v = acc(m, va)
        if v > best[0]: best = (v, acc(m, te), ep + 1)                      # the epoch is chosen on validation positions
    print("seed", seed, "val, test, epoch", best, f"{time.time() - t0:.0f}s", flush=True); return dict(val=best[0], test=best[1], epoch=best[2])
res = dict(n_labels=int(len(tr)), n_test=int(len(te)), epochs=args.epochs, runs={str(s): run(s) for s in args.seeds})
res["test_mean"] = float(np.mean([r["test"] for r in res["runs"].values()])); res["test_min"] = float(min(r["test"] for r in res["runs"].values())); res["test_max"] = float(max(r["test"] for r in res["runs"].values()))
json.dump(res, open(os.path.join(ROOT, "results", "c4_board_conv.json"), "w"), indent=1); print("done", res["test_mean"])

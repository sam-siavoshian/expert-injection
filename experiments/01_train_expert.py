"""Train the game expert by imitating the exact solver (full-strength play only).
After this script the expert is frozen for every other experiment."""
import sys, os, time, json
import numpy as np, torch, torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft.expert import C4Policy

torch.manual_seed(0)
torch.set_num_threads(4)
d = np.load(os.path.join(ROOT, "data", "c4.npz"))
X = torch.tensor(d["planes"])
S = torch.tensor(d["scores"]).float()
split = torch.tensor(d["split"])
legal = S > -999
best = torch.where(legal, S, torch.tensor(-1e4)).max(1, keepdim=True).values
target = ((S == best) & legal).float()
target = target / target.sum(1, keepdim=True)

tr = (split == 0).nonzero().squeeze(1)
te = (split == 2).nonzero().squeeze(1)
net = C4Policy()
EPOCHS, BS = 14, 512
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
steps = EPOCHS * (len(tr) // BS)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)


def evaluate(idx):
    net.eval()
    hit = 0
    with torch.no_grad():
        for i in range(0, len(idx), 4096):
            j = idx[i:i + 4096]
            lg = net(X[j]).masked_fill(~legal[j], -1e9)
            a = lg.argmax(1)
            hit += (target[j].gather(1, a[:, None]) > 0).sum().item()
    net.train()
    return hit / len(idx)


t0 = time.time()
step = 0
for ep in range(EPOCHS):
    perm = tr[torch.randperm(len(tr))]
    for i in range(0, len(perm) - BS + 1, BS):
        j = perm[i:i + BS]
        lg = net(X[j]).masked_fill(~legal[j], -1e9)
        loss = -(target[j] * F.log_softmax(lg, 1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); step += 1
    print(f"epoch {ep} loss {loss.item():.4f} test optimal-move acc {evaluate(te):.4f}  {time.time()-t0:.0f}s", flush=True)

acc = evaluate(te)
os.makedirs(os.path.join(ROOT, "ckpt"), exist_ok=True)
torch.save(net.state_dict(), os.path.join(ROOT, "ckpt", "c4_expert.pt"))
# a randomly initialised expert of the same architecture, for the control baseline
torch.manual_seed(123)
torch.save(C4Policy().state_dict(), os.path.join(ROOT, "ckpt", "c4_random.pt"))
json.dump({"test_optimal_move_acc": acc, "params": sum(p.numel() for p in net.parameters())},
          open(os.path.join(ROOT, "results", "expert_c4.json"), "w"))
print("final", acc)

"""Input-reader control: a conv net trained from scratch on the board with the same labels (one fold, short budget)."""
import sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1); torch.manual_seed(0)
S, fold, budget, width = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
t0 = time.time()
g = np.load(f"{S}/out/glob.npz"); b = np.load(f"{S}/out/box.npz")
key = {(c, l, t): i for i, (c, l, t) in enumerate(zip(g["chunk"], g["lev"], g["t"]))}
Y = np.full((len(g["t"]), 10, 10), -100, np.int64)
gi = np.array([key[(c, l, t)] for c, l, t in zip(b["chunk"], b["lev"], b["t"])])
Y[gi, b["y"], b["x"]] = b["lab"]
far = np.zeros_like(Y, bool); far[gi, b["y"], b["x"]] = b["dist"] >= 8
X = torch.tensor(np.eye(7, dtype=np.float32)[g["board"]]).permute(0, 3, 1, 2).contiguous()
Y = torch.tensor(Y); tr = torch.tensor(g["chunk"] != fold); te = ~tr
class Net(nn.Module):
    def __init__(s, w, depth=8):
        super().__init__()
        s.inp = nn.Conv2d(7, w, 3, padding=1); s.blocks = nn.ModuleList([nn.Conv2d(w, w, 3, padding=1) for _ in range(depth)]); s.out = nn.Conv2d(w, 5, 1)
    def forward(s, x):
        h = F.relu(s.inp(x))
        for i in range(0, len(s.blocks), 2):
            h = h + s.blocks[i + 1](F.relu(s.blocks[i](h))); h = F.relu(h)
        return s.out(h)
net = Net(width); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
Xtr, Ytr = X[tr], Y[tr]; n = len(Xtr); ep = 0
def aug(x, y):  # the 8 board symmetries change push directions; use only identity to stay safe
    return x, y
while time.time() - t0 < budget:
    perm = torch.randperm(n)
    for i in range(0, n, 128):
        if time.time() - t0 > budget: break
        idx = perm[i:i + 128]
        loss = F.cross_entropy(net(Xtr[idx]), Ytr[idx], ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step()
    ep += 1
net.eval()
with torch.no_grad():
    def acc(mask):
        ps = torch.cat([net(X[mask][i:i + 512]).argmax(1) for i in range(0, int(mask.sum()), 512)])
        yy = Y[mask]; m = yy >= 0
        fm = torch.tensor(far)[mask] & m
        return float((ps[m] == yy[m]).float().mean()), float((ps[fm] == yy[fm]).float().mean())
    a_tr = acc(tr); a_te = acc(te)
print(f"input reader width {width} fold {fold} epochs {ep} train states {n} | train acc {a_tr[0]:.3f} | test acc {a_te[0]:.3f} | test, push >=8 steps away {a_te[1]:.3f} | {time.time()-t0:.0f}s")

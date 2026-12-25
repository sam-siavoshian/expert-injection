"""From-scratch board reader (control): residual conv net on the board, trained on seed A's own future pushes."""
import sys, time, os, json
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
name, frames, aug, width, depth, budget, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7])
torch.set_num_threads(1); torch.manual_seed(seed); np.random.seed(seed)
t0 = time.time()
d = np.load(f"{P}/out/reader_train.npz")
boards = torch.tensor(d["boards"].astype(np.int64)); Y = torch.tensor(d["Y"].astype(np.int64)); Y[Y < 0] = -100
lev = d["lev"]; tt = torch.tensor(d["t"]); start = torch.tensor(d["start"])
val = torch.tensor(lev >= 2700); tr_idx = torch.where(~val)[0]; va_idx = torch.where(val)[0]
LAGS = [0, 1, 4][:frames]
def feats(B, T, St, idx):
    xs = [F.one_hot(B[torch.maximum(idx - k, St[idx])], 7) for k in LAGS]
    x = torch.cat(xs, -1).permute(0, 3, 1, 2).float()
    if frames > 1:
        x = torch.cat([x, (T[idx].float() / 100)[:, None, None, None].expand(-1, 1, 10, 10)], 1)
    return x
CIN = 7 * frames + (1 if frames > 1 else 0)
class Net(nn.Module):
    def __init__(s, w, depth):
        super().__init__()
        s.inp = nn.Conv2d(CIN, w, 3, padding=1); s.blocks = nn.ModuleList([nn.Conv2d(w, w, 3, padding=1) for _ in range(depth)]); s.out = nn.Conv2d(w, 5, 1)
    def forward(s, x):
        h = F.relu(s.inp(x))
        for i in range(0, len(s.blocks), 2):
            h = F.relu(h + s.blocks[i + 1](F.relu(s.blocks[i](h))))
        return s.out(h)
# 8 board symmetries with the matching permutation of push directions (0 up, 1 down, 2 left, 3 right, 4 never)
PERM = dict(lr=torch.tensor([0, 1, 3, 2, 4]), ud=torch.tensor([1, 0, 2, 3, 4]), tr=torch.tensor([2, 3, 0, 1, 4]))
def augment(x, y):
    for nm in ("lr", "ud", "tr"):
        if np.random.rand() < 0.5:
            if nm == "lr": x, y = x.flip(3), y.flip(2)
            elif nm == "ud": x, y = x.flip(2), y.flip(1)
            else: x, y = x.transpose(2, 3), y.transpose(1, 2)
            m = y >= 0; y = y.clone(); y[m] = PERM[nm][y[m]]
    return x, y
net = Net(width, depth); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
n = len(tr_idx); ep = 0; seen = 0; BS = 128
stop = False
while not stop:
    perm = tr_idx[torch.randperm(n)]
    for i in range(0, n, BS):
        el = time.time() - t0
        if el > budget: stop = True; break
        for gp in opt.param_groups: gp["lr"] = 2e-3 * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * el / budget)))
        idx = perm[i:i + BS]
        x, y = feats(boards, tt, start, idx), Y[idx]
        if aug: x, y = augment(x, y)
        loss = F.cross_entropy(net(x), y, ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step(); seen += len(idx)
    ep += 1
    print(f"{name} epoch {ep} seen {seen} loss {float(loss):.3f} {time.time()-t0:.0f}s", flush=True)
net.eval()
@torch.no_grad()
def predict(B, T, St, idx):
    return torch.cat([net(feats(B, T, St, idx[i:i + 1024])) for i in range(0, len(idx), 1024)])
# validation (300 held-out fresh levels)
lg = predict(boards, tt, start, va_idx); yv = Y[va_idx]; m = yv >= 0
Dv = torch.tensor(d["D"].astype(np.int64))[va_idx]
pv = lg.argmax(1)
val_acc = float((pv[m] == yv[m]).float().mean()); fm = m & (Dv >= 8); val_far = float((pv[fm] == yv[fm]).float().mean())
# test: rows of the earlier pilot's box.npz
te = np.load(f"{P}/out/reader_test.npz")
Bt = torch.tensor(te["boards"].astype(np.int64)); Tt = torch.tensor(te["t"]); St = torch.tensor(te["start"])
lgt = predict(Bt, Tt, St, torch.arange(len(Bt)))  # (G,5,10,10)
rows = lgt[torch.tensor(te["gi"]), :, torch.tensor(te["y"]), torch.tensor(te["x"])].numpy()
np.save(f"{P}/out/reader_logits_{name}.npy", rows.astype(np.float16))
p = rows.argmax(1); lab, dist = te["lab"], te["dist"]
res = dict(name=name, frames=frames, aug=aug, width=width, depth=depth, budget=budget, seed=seed, epochs=ep, seen=seen, train_states=int(n),
           val_acc=val_acc, val_far=val_far, test_acc=float((p == lab).mean()), test_far=float((p[dist >= 8] == lab[dist >= 8]).mean()),
           test_far16=float((p[dist >= 16] == lab[dist >= 16]).mean()), seconds=time.time() - t0)
print(json.dumps(res), flush=True)
json.dump(res, open(f"{P}/out/reader_{name}.json", "w"))

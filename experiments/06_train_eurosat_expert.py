"""Train the second expert: a plain CNN land-use classifier on EuroSAT satellite images.
Frozen after this script."""
import sys, os, time, json
import numpy as np, torch, torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from graft.expert import SmallCNN

torch.manual_seed(0); torch.set_num_threads(4)
d = np.load(os.path.join(ROOT, "data", "eurosat", "eurosat.npz"))
MEAN = torch.tensor([0.344, 0.380, 0.408]).view(1, 3, 1, 1)
STD = torch.tensor([0.203, 0.137, 0.116]).view(1, 3, 1, 1)


def prep(x):
    return (torch.tensor(x).permute(0, 3, 1, 2).float() / 255.0 - MEAN) / STD


Xtr, ytr = prep(d["x_train"]), torch.tensor(d["y_train"])
Xte, yte = prep(d["x_test"]), torch.tensor(d["y_test"])
net = SmallCNN(c=32)
EPOCHS, BS = 8, 128
opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=EPOCHS * (len(Xtr) // BS))


def evaluate():
    net.eval(); hit = 0
    with torch.no_grad():
        for i in range(0, len(Xte), 1000):
            hit += (net(Xte[i:i + 1000]).argmax(1) == yte[i:i + 1000]).sum().item()
    net.train(); return hit / len(Xte)


t0 = time.time()
for ep in range(EPOCHS):
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(perm) - BS + 1, BS):
        j = perm[i:i + BS]
        x = Xtr[j]
        if torch.rand(1).item() < 0.5: x = x.flip(3)
        if torch.rand(1).item() < 0.5: x = x.flip(2)
        loss = F.cross_entropy(net(x), ytr[j])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    print(f"epoch {ep} loss {loss.item():.3f} test acc {evaluate():.4f} {time.time()-t0:.0f}s", flush=True)
acc = evaluate()
torch.save(net.state_dict(), os.path.join(ROOT, "ckpt", "eurosat_expert.pt"))
json.dump({"test_acc": acc, "params": sum(p.numel() for p in net.parameters())},
          open(os.path.join(ROOT, "results", "expert_eurosat.json"), "w"))
print("final", acc)

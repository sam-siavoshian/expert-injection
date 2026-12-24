"""Narrow outputs or a pretrained encoder?  Two experts that separate the two explanations of experiments 45 and 54.

In our four experts a narrow output coincides with a fine-tuned pretrained encoder (tweets, images) and a wide output with a
network trained on its task alone (Maia).  Two more experts fill the other cells:

  wide      a public ViT-base fine-tuned on ImageNet-1k (`google/vit-base-patch16-224`, 1,000 logits), pretrained and wide.
            Read on the same three photograph tasks as the moderation classifier, from its logits and from its last hidden layer.
  scratch   a small convolutional network trained here from random weights on a two-way grouping of the ten Imagenette classes
            (classes 0-4 against 5-9), narrow and not pretrained.  The ten-way object is then read from its two logits, from
            its last hidden layer, from an untrained copy, and by a network of the same architecture trained on the pixels
            with the reader's labels only.  Readers get 800 labelled images the expert never saw.

    python experiments/57_confound.py            ->  results/confound.json
"""
import sys, os, io, json, time, argparse, warnings, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); warnings.filterwarnings("ignore")
import pyarrow.parquet as pq
from PIL import Image
from huggingface_hub import hf_hub_download
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

ap = argparse.ArgumentParser(); ap.add_argument("--parts", nargs="+", default=["scratch", "wide"]); ap.add_argument("--epochs", type=int, default=14); ap.add_argument("--px", type=int, default=64)
ap.add_argument("--n_train", type=int, default=800); ap.add_argument("--n_test", type=int, default=400); args = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4"))); torch.manual_seed(0); t0 = time.time(); log = lambda *a: print(*a, f"{time.time() - t0:.0f}s", flush=True)
out_p = os.path.join(ROOT, "results", "confound.json"); res = json.load(open(out_p)) if os.path.exists(out_p) else {}
SRC = {"imagenette": ("frgfm/imagenette", "160px/train-00000-of-00001.parquet", "160px/validation-00000-of-00001.parquet"),
       "pets": ("timm/oxford-iiit-pet", "data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"),
       "dtd": ("tanganke/dtd", "data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet")}
def table(task, split):
    repo, tr, te = SRC[task]; tb = pq.read_table(hf_hub_download(repo, tr if split == "train" else te, repo_type="dataset")); return tb.column("image"), np.array(tb.column("label").to_pylist())
def images(col, idx):
    out = []
    for i in idx:
        v = col[int(i)].as_py(); out.append(Image.open(io.BytesIO(v["bytes"] if isinstance(v, dict) else v)).convert("RGB"))
    return out
def prep(ims, size): return torch.stack([torch.from_numpy(np.asarray(im.resize((size, size), Image.BILINEAR), dtype=np.float32) / 127.5 - 1).permute(2, 0, 1) for im in ims])
def linear(Xa, ya, Xb, yb):
    """Class-balanced logistic regression, penalty chosen on a fifth of the labelled images; balanced accuracy on the test images."""
    sc = StandardScaler().fit(Xa); Xa, Xb = sc.transform(Xa), sc.transform(Xb); n = len(ya); perm = np.random.RandomState(0).permutation(n); va, tr = perm[: n // 5], perm[n // 5:]; best = None
    for C in (0.01, 0.1, 1.0):
        s = balanced_accuracy_score(ya[va], LogisticRegression(C=C, max_iter=400, class_weight="balanced").fit(Xa[tr], ya[tr]).predict(Xa[va]))
        if best is None or s > best[0]: best = (s, C)
    return float(balanced_accuracy_score(yb, LogisticRegression(C=best[1], max_iter=600, class_weight="balanced").fit(Xa, ya).predict(Xb)))
def network(Xa, ya, Xb, yb):
    m = make_pipeline(StandardScaler(), MLPClassifier((256, 256), max_iter=300, early_stopping=True, random_state=0)).fit(Xa, ya); return float(balanced_accuracy_score(yb, m.predict(Xb)))

class Small(nn.Module):
    """Four convolutional stages and a linear head; `feat` (256 units) feeds the head."""
    def __init__(self, k):
        super().__init__(); c = [3, 32, 64, 128, 256]
        self.body = nn.Sequential(*[m for i in range(4) for m in (nn.Conv2d(c[i], c[i + 1], 3, padding=1), nn.BatchNorm2d(c[i + 1]), nn.ReLU(), nn.Conv2d(c[i + 1], c[i + 1], 3, padding=1), nn.BatchNorm2d(c[i + 1]), nn.ReLU(), nn.MaxPool2d(2))])
        self.head = nn.Linear(256, k)
    def feat(self, x): return self.body(x).mean((2, 3))
    def forward(self, x): return self.head(self.feat(x))
def train(net, X, y, epochs, lr=2e-3):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=5e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ((len(X) + 63) // 64)); net.train()
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 64):
            idx = perm[i:i + 64]; xb = X[idx].float() / 127.5 - 1; flip = torch.rand(len(idx)) < 0.5; xb[flip] = xb[flip].flip(3)
            opt.zero_grad(); F.cross_entropy(net(xb), y[idx]).backward(); opt.step(); sched.step()
    return net.eval()
@torch.no_grad()
def feats(net, X): return torch.cat([torch.cat([net.feat(X[i:i + 256].float() / 127.5 - 1), net(X[i:i + 256].float() / 127.5 - 1)], 1) for i in range(0, len(X), 256)]).numpy()
u8 = lambda ims, size: (prep(ims, size) * 127.5 + 127.5).round().to(torch.uint8)

if "scratch" in args.parts:
    col, y = table("imagenette", "train"); Xtr = u8(images(col, range(len(y))), args.px); ybin = torch.from_numpy((y >= 5).astype(np.int64)); log("expert's training images", tuple(Xtr.shape))
    colv, yv = table("imagenette", "validation"); perm = np.random.RandomState(0).permutation(len(yv)); ia, ib = perm[: args.n_train], perm[args.n_train: args.n_train + args.n_test]
    Xa, Xb = u8(images(colv, ia), args.px), u8(images(colv, ib), args.px); ya, yb = yv[ia], yv[ib]
    expert = train(Small(2), Xtr, ybin, args.epochs); fa, fb = feats(expert, Xa), feats(expert, Xb); acc = float(((fb[:, 256:].argmax(1) == 1) == (yb >= 5)).mean()); log("expert's two-way accuracy on unseen images", round(acc, 3))
    torch.manual_seed(1); un = Small(2).eval(); ua, ub = feats(un, Xa), feats(un, Xb)
    torch.manual_seed(2); direct = train(Small(10), Xa, torch.from_numpy(ya), 60); pd = torch.cat([direct(Xb[i:i + 256].float() / 127.5 - 1) for i in range(0, len(Xb), 256)]).argmax(1).numpy()
    W = expert.head.weight.detach().numpy(); P = np.eye(256) - np.linalg.pinv(W) @ W
    r = dict(expert_two_way_accuracy=acc, n_expert_train=int(len(y)), epochs=args.epochs, px=args.px, n_train=int(len(ya)), n_test=int(len(yb)), classes=10,
             label=float(balanced_accuracy_score(yb, LogisticRegression(max_iter=300).fit(fa[:, 256:].argmax(1)[:, None], ya).predict(fb[:, 256:].argmax(1)[:, None]))),
             logits=linear(fa[:, 256:], ya, fb[:, 256:], yb), logits_network=network(fa[:, 256:], ya, fb[:, 256:], yb), a=linear(fa[:, :256], ya, fb[:, :256], yb),
             a_kernel=linear(fa[:, :256] @ P, ya, fb[:, :256] @ P, yb), untrained=linear(ua[:, :256], ya, ub[:, :256], yb), input_same_architecture=float(balanced_accuracy_score(yb, pd)))
    # within each half the expert was never asked to separate the five classes: the five-way read inside the half it assigns
    r["a_within_half"] = float(np.mean([linear(fa[:, :256][(ya >= 5) == h], ya[(ya >= 5) == h], fb[:, :256][(yb >= 5) == h], yb[(yb >= 5) == h]) for h in (False, True)]))
    r["untrained_within_half"] = float(np.mean([linear(ua[:, :256][(ya >= 5) == h], ya[(ya >= 5) == h], ub[:, :256][(yb >= 5) == h], yb[(yb >= 5) == h]) for h in (False, True)]))
    res["scratch"] = r; log("scratch", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}); json.dump(res, open(out_p, "w"), indent=1)

if "wide" in args.parts:
    from transformers import ViTForImageClassification
    torch.set_grad_enabled(False); net = ViTForImageClassification.from_pretrained("google/vit-base-patch16-224").eval(); res["wide"] = {"expert": "google/vit-base-patch16-224", "logits_dim": int(net.classifier.out_features)}
    for task in ("imagenette", "pets", "dtd"):
        F_ = {}
        for split, n, seed in (("train", args.n_train, 0), ("test", args.n_test, 1)):
            col, y = table(task, split); idx = np.sort(np.random.RandomState(seed).choice(len(y), min(n, len(y)), replace=False)); ims = images(col, idx); zs, as_ = [], []
            for i in range(0, len(ims), 32):
                o = net(pixel_values=prep(ims[i:i + 32], 224), output_hidden_states=True); zs.append(o.logits); as_.append(net.vit.layernorm(o.hidden_states[-1])[:, 0])
            F_[split] = (torch.cat(zs).numpy(), torch.cat(as_).numpy(), y[idx]); log("wide features", task, split)
        (za, aa, ya), (zb, ab, yb) = F_["train"], F_["test"]
        r = dict(n_train=int(len(ya)), n_test=int(len(yb)), classes=int(len(set(ya.tolist()))), label=float(balanced_accuracy_score(yb, LogisticRegression(max_iter=300, C=10).fit(np.eye(1000)[za.argmax(1)], ya).predict(np.eye(1000)[zb.argmax(1)]))),
                 logits=linear(za, ya, zb, yb), logits_network=network(za, ya, zb, yb), a=linear(aa, ya, ab, yb))
        res["wide"][task] = r; log("wide", task, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}); json.dump(res, open(out_p, "w"), indent=1)
log("done")

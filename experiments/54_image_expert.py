"""A third public expert, for the case the motivation is about: the language model cannot read the expert's input, and the expert's
output is narrow.  The expert is a public image-moderation classifier (a ViT-base with TWO output logits, 'normal' / 'nsfw',
Falconsai/nsfw_image_detection).  We ask what its outputs, and its hidden state, say about things it was never trained to output:
which of ten objects is in a photograph (Imagenette), which of 37 breeds a pet is (Oxford-IIIT Pet), which of 47 textures a surface
has (DTD).  All images are ordinary photographs.

Readers (same labelled images for all): the label; both logits (linear, network); the activation that feeds the final layer (a); the
component of a in the kernel of the final layer; encoder layers 6 and 9 (mean over patches); all hidden taps.
Controls: a small convolutional network on the pixels trained on the same labels (no expert); the same linear reader on an untrained
network of the expert's architecture; and on the public backbone the expert was fine-tuned from (google/vit-base-patch16-224-in21k),
which says how much of what is read comes from pretraining.
-> results/image_read.json, features cached in cache/image_feats.npz"""
import sys, os, io, json, time, argparse, warnings, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); warnings.filterwarnings("ignore")
import pyarrow.parquet as pq
from PIL import Image
from huggingface_hub import hf_hub_download
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score
from transformers import ViTForImageClassification, ViTModel, ViTConfig
ap = argparse.ArgumentParser(); ap.add_argument("--n_train", type=int, default=1000); ap.add_argument("--n_test", type=int, default=500); ap.add_argument("--tasks", nargs="+", default=["imagenette", "pets", "dtd"]); args = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4"))); torch.manual_seed(0); torch.set_grad_enabled(False); t0 = time.time()
log = lambda *a: print(*a, f"{time.time() - t0:.0f}s", flush=True)
SRC = {"imagenette": ("frgfm/imagenette", "160px/train-00000-of-00001.parquet", "160px/validation-00000-of-00001.parquet"),
       "pets": ("timm/oxford-iiit-pet", "data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"),
       "dtd": ("tanganke/dtd", "data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet")}
def load(task, split, n):
    repo, tr, te = SRC[task]; tb = pq.read_table(hf_hub_download(repo, tr if split == "train" else te, repo_type="dataset")); cols = tb.column_names
    lab = np.array(tb.column("label").to_pylist()); idx = np.sort(np.random.RandomState(0 if split == "train" else 1).choice(len(lab), min(n, len(lab)), replace=False)); col = tb.column("image")
    ims = []
    for i in idx:
        v = col[int(i)].as_py(); ims.append(Image.open(io.BytesIO(v["bytes"] if isinstance(v, dict) else v)).convert("RGB"))
    return ims, lab[idx]
def prep(ims, size):                                                          # ViT preprocessing: resize, scale to [-1, 1]
    return torch.stack([torch.from_numpy(np.asarray(im.resize((size, size), Image.BILINEAR), dtype=np.float32) / 127.5 - 1).permute(2, 0, 1) for im in ims])
EXPERT = "Falconsai/nsfw_image_detection"; BACKBONE = "google/vit-base-patch16-224-in21k"; cache_p = os.path.join(ROOT, "cache", "image_feats.npz")
if os.path.exists(cache_p): Fz = dict(np.load(cache_p))
else:
    expert = ViTForImageClassification.from_pretrained(EXPERT).eval(); untrained = ViTForImageClassification(expert.config).eval(); backbone = ViTModel.from_pretrained(BACKBONE, add_pooling_layer=False).eval()
    Fz = {"W": expert.classifier.weight.numpy().copy(), "b": expert.classifier.bias.numpy().copy()}; log("labels of the expert:", expert.config.id2label)
    for task in args.tasks:
        for split, n in (("train", args.n_train), ("test", args.n_test)):
            ims, y = load(task, split, n); Fz[f"{task}_{split}_y"] = y; Fz[f"{task}_{split}_px"] = (prep(ims, 48).numpy() * 127.5 + 127.5).astype(np.uint8); out = {k: [] for k in ("z", "a", "m6", "m9", "ua", "um9", "ba")}
            for i in range(0, len(ims), 32):
                x = prep(ims[i:i + 32], 224); o = expert(pixel_values=x, output_hidden_states=True); hs = o.hidden_states
                out["z"].append(o.logits); out["a"].append(expert.vit.layernorm(hs[-1])[:, 0]); out["m6"].append(hs[6][:, 1:].mean(1)); out["m9"].append(hs[9][:, 1:].mean(1))
                u = untrained(pixel_values=x, output_hidden_states=True).hidden_states; out["ua"].append(untrained.vit.layernorm(u[-1])[:, 0]); out["um9"].append(u[9][:, 1:].mean(1))
                out["ba"].append(backbone(pixel_values=x).last_hidden_state[:, 0])
            for k, v in out.items(): Fz[f"{task}_{split}_{k}"] = torch.cat(v).numpy().astype(np.float32)
            log(task, split, len(y), "classes", int(y.max()) + 1, "expert says nsfw on", float((Fz[f"{task}_{split}_z"].argmax(1) == [k for k, v in expert.config.id2label.items() if "nsfw" in v.lower()][0]).mean()))
            np.savez(cache_p, **Fz)
W = Fz["W"].astype(np.float64); res = {"expert": EXPERT, "rank_W": int(np.linalg.matrix_rank(W)), "dim_a": int(W.shape[1])}
_, _, Vt = np.linalg.svd(W, full_matrices=True); K = Vt[res["rank_W"]:].T                                 # basis of the kernel of the final layer
def linear(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr); Xa, Xb = sc.transform(Xtr), sc.transform(Xte); n = len(ytr); perm = np.random.RandomState(0).permutation(n); va, tr = perm[: n // 5], perm[n // 5:]; best = None
    for C in (0.001, 0.01, 0.1, 1.0):
        s = balanced_accuracy_score(ytr[va], LogisticRegression(C=C, max_iter=400, class_weight="balanced").fit(Xa[tr], ytr[tr]).predict(Xa[va]))
        if best is None or s > best[0]: best = (s, C)
    return LogisticRegression(C=best[1], max_iter=600, class_weight="balanced").fit(Xa, ytr).predict(Xb)
class CNN(nn.Module):
    def __init__(s, k):
        super().__init__(); c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)); s.f = nn.Sequential(c(3, 32), c(32, 64), c(64, 128), c(128, 128)); s.h = nn.Linear(128 * 9, k)
    def forward(s, x): return s.h(F.dropout(s.f(x).flatten(1), 0.3, s.training))
def pixel_cnn(Ptr, ytr, Pte, k, epochs=40):
    torch.manual_seed(0); m = CNN(k); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2); X = torch.tensor(Ptr).float() / 127.5 - 1; y = torch.tensor(ytr).long()
    with torch.enable_grad():
        for ep in range(epochs):
            m.train(); perm = torch.randperm(len(y))
            for i in range(0, len(y), 64):
                j = perm[i:i + 64]; xb = X[j]; flip = torch.rand(len(j)) < 0.5; xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
                opt.zero_grad(); F.cross_entropy(m(xb), y[j]).backward(); opt.step()
    m.eval(); return m(torch.tensor(Pte).float() / 127.5 - 1).argmax(1).numpy()
for task in args.tasks:
    g = lambda split, k: Fz[f"{task}_{split}_{k}"]; ytr, yte = g("train", "y"), g("test", "y"); k = int(max(ytr.max(), yte.max())) + 1; r = {"n_train": int(len(ytr)), "n_test": int(len(yte)), "classes": k}
    sc = lambda pred: float(balanced_accuracy_score(yte, pred))
    r["label"] = sc(linear(np.eye(2)[g("train", "z").argmax(1)], ytr, np.eye(2)[g("test", "z").argmax(1)])); r["logits"] = sc(linear(g("train", "z"), ytr, g("test", "z")))
    s2 = StandardScaler().fit(g("train", "z")); r["logits_network"] = sc(MLPClassifier((64, 64), max_iter=500, early_stopping=True, random_state=0).fit(s2.transform(g("train", "z")), ytr).predict(s2.transform(g("test", "z"))))
    r["a"] = sc(linear(g("train", "a"), ytr, g("test", "a"))); r["a_kernel"] = sc(linear(g("train", "a") @ K, ytr, g("test", "a") @ K))
    r["mid6"] = sc(linear(g("train", "m6"), ytr, g("test", "m6"))); r["mid9"] = sc(linear(g("train", "m9"), ytr, g("test", "m9")))
    r["untrained"] = sc(linear(np.concatenate([g("train", "ua"), g("train", "um9")], 1), ytr, np.concatenate([g("test", "ua"), g("test", "um9")], 1)))
    r["backbone_before_fine_tuning"] = sc(linear(g("train", "ba"), ytr, g("test", "ba")))
    r["input_pixels_linear"] = sc(linear(g("train", "px").reshape(len(ytr), -1)[:, ::3].astype(np.float32), ytr, g("test", "px").reshape(len(yte), -1)[:, ::3].astype(np.float32)))
    r["input_cnn"] = sc(pixel_cnn(g("train", "px"), ytr, g("test", "px"), k))
    res[task] = r; log(task, {a: (round(v, 3) if isinstance(v, float) else v) for a, v in r.items()}); json.dump(res, open(os.path.join(ROOT, "results", "image_read.json"), "w"), indent=1)
log("done")

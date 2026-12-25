"""Run the frozen image networks once over the caption images and store what each interface exposes.

Networks (all ViT-B/16 at 224 pixels, same preprocessing):
    nsfw       the expert: public image-moderation classifier, 2 output logits
    in1k       a wide expert: public ImageNet classifier, 1,000 output logits
    in21k      the public encoder both were fine-tuned from (no task head)
    untrained  the expert's architecture with freshly initialised weights (seed 0)

Stored per network and split, in ``<feats>/<net>/<split>_<kind>.npy``:
    a     activation that feeds the final linear layer (CLS token after the last layer norm), 768 numbers
    z     output logits (classifiers only)
    grid  CLS token plus the 14x14 patch tokens averaged in 2x2 blocks, 50 x 768, float16 (only with --grid)

    python -m study.extract --images /data/coco --feats /data/feats --grid nsfw
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image as PILImage

from . import revision
from .coco import Image, fetch_images, load_split

NETS = {
    "nsfw": {"repo": "Falconsai/nsfw_image_detection", "head": True},
    "in1k": {"repo": "google/vit-base-patch16-224", "head": True},
    "in21k": {"repo": "google/vit-base-patch16-224-in21k", "head": False},
    "untrained": {"like": "nsfw", "head": True},
}
SIZE = 224
GRID_TOKENS = 50


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def preprocess(im: PILImage.Image) -> torch.Tensor:
    """The preprocessing all three public checkpoints declare: 224x224 bilinear, pixel values scaled to [-1, 1]."""
    arr = np.asarray(im.convert("RGB").resize((SIZE, SIZE), PILImage.BILINEAR), dtype=np.float32)
    return torch.from_numpy(arr / 127.5 - 1.0).permute(2, 0, 1)


def check_preprocessing(repo: str) -> None:
    """Fail loudly if a checkpoint declares a preprocessing other than the one implemented above."""
    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(repo, "preprocessor_config.json", revision=revision(repo))) as f:
        cfg = json.load(f)
    size = cfg.get("size")
    size = (size.get("height"), size.get("width")) if isinstance(size, dict) else (size, size)
    ok = (size == (SIZE, SIZE) and list(cfg.get("image_mean")) == [0.5] * 3 and list(cfg.get("image_std")) == [0.5] * 3
          and cfg.get("resample", 2) == 2 and cfg.get("do_resize", True) and cfg.get("do_normalize", True)
          and not cfg.get("do_center_crop", False))
    if not ok:
        raise ValueError(f"{repo} declares a different preprocessing: {cfg}")


class ImageSet(torch.utils.data.Dataset):
    def __init__(self, images: list[Image], root: str):
        self.images, self.root = images, root

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int) -> torch.Tensor:
        with PILImage.open(os.path.join(self.root, self.images[i].relpath)) as im:
            return preprocess(im)


def load_net(name: str, device: torch.device):
    """A frozen network in eval mode.  Weights are read from safetensors files only."""
    from transformers import ViTConfig, ViTForImageClassification, ViTModel

    spec = NETS[name]
    if "like" in spec:                                           # same architecture, fresh weights
        repo = NETS[spec["like"]]["repo"]
        torch.manual_seed(0)
        net = ViTForImageClassification(ViTConfig.from_pretrained(repo, revision=revision(repo)))
    elif spec["head"]:
        check_preprocessing(spec["repo"])
        net = ViTForImageClassification.from_pretrained(spec["repo"], revision=revision(spec["repo"]), use_safetensors=True)
    else:
        check_preprocessing(spec["repo"])
        net = ViTModel.from_pretrained(spec["repo"], revision=revision(spec["repo"]), use_safetensors=True, add_pooling_layer=False)
    for p in net.parameters():
        p.requires_grad_(False)
    return net.eval().to(device)


def grid_tokens(tokens: torch.Tensor) -> torch.Tensor:
    """(B, 197, d) -> (B, 50, d): the CLS token, then the 14x14 patch tokens averaged over 2x2 blocks (row-major)."""
    b, t, d = tokens.shape
    side = int(round((t - 1) ** 0.5))
    if side * side != t - 1 or side % 2:
        raise ValueError(f"cannot pool {t - 1} patch tokens in 2x2 blocks")
    patches = tokens[:, 1:].reshape(b, side, side, d).permute(0, 3, 1, 2)
    pooled = F.avg_pool2d(patches, 2).flatten(2).transpose(1, 2)
    return torch.cat([tokens[:, :1], pooled], dim=1)


@torch.no_grad()
def run_net(net, has_head: bool, x: torch.Tensor) -> dict[str, torch.Tensor]:
    """What the network exposes for a batch of images: ``a`` and ``grid`` always, ``z`` if it has a head."""
    body = net.vit if has_head else net
    tokens = body(pixel_values=x).last_hidden_state            # after the final layer norm
    out = {"a": tokens[:, 0], "grid": grid_tokens(tokens)}
    if has_head:
        out["z"] = net.classifier(tokens[:, 0])
    return out


def head_info(net) -> dict:
    w = net.classifier.weight.detach().cpu().double()          # to the CPU first: Apple GPUs have no float64
    s = torch.linalg.svdvals(w)
    return {"outputs": int(w.shape[0]), "dim_a": int(w.shape[1]), "rank": int(torch.linalg.matrix_rank(w)),
            "singular_max": float(s.max()), "singular_min": float(s.min()),
            "id2label": {int(k): str(v) for k, v in net.config.id2label.items()}}


def extract(images_root: str, feats_root: str, nets: list[str], grid_nets: list[str], splits: dict[str, list[Image]],
            device: torch.device, batch: int = 128, workers: int = 4, log=print) -> None:
    models = {n: load_net(n, device) for n in nets}
    for n, net in models.items():
        os.makedirs(os.path.join(feats_root, n), exist_ok=True)
        meta = {"net": n, "repo": NETS[n].get("repo"), "like": NETS[n].get("like"), "revision": revision(NETS[n]["repo"]) if "repo" in NETS[n] else None}
        if NETS[n]["head"]:
            meta["head"] = head_info(net)
        with open(os.path.join(feats_root, n, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
    t0 = time.time()
    for split, images in splits.items():
        with open(os.path.join(feats_root, f"{split}_ids.json"), "w") as f:
            json.dump([im.cocoid for im in images], f)
        loader = torch.utils.data.DataLoader(ImageSet(images, images_root), batch_size=batch, num_workers=workers, shuffle=False)
        sinks: dict[tuple[str, str], np.ndarray] = {}
        done = 0
        for x in loader:
            x = x.to(device)
            for n, net in models.items():
                out = run_net(net, NETS[n]["head"], x)
                if done == 0 and NETS[n]["head"]:               # the stored logits are the network's own outputs
                    ref = net(pixel_values=x).logits
                    if not torch.allclose(out["z"], ref, atol=1e-4, rtol=1e-4):
                        raise RuntimeError(f"{n}: logits from the stored activation differ from the network's output")
                kinds = ["a"] + (["z"] if NETS[n]["head"] else []) + (["grid"] if n in grid_nets else [])
                for kind in kinds:
                    v = out[kind].float().cpu().numpy()
                    if (n, kind) not in sinks:
                        dtype = np.float16 if kind == "grid" else np.float32
                        path = os.path.join(feats_root, n, f"{split}_{kind}.npy")
                        sinks[(n, kind)] = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=(len(images),) + v.shape[1:])
                    sinks[(n, kind)][done:done + len(v)] = v
            done += len(x)
            if (done // batch) % 20 == 0 or done == len(images):
                log(f"{split}: {done}/{len(images)} images, {time.time() - t0:.0f}s")
        for sink in sinks.values():
            sink.flush()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="directory holding train2014/ and val2014/")
    ap.add_argument("--feats", required=True, help="output directory")
    ap.add_argument("--nets", nargs="+", default=list(NETS), choices=list(NETS))
    ap.add_argument("--grid", nargs="*", default=[], choices=list(NETS), help="networks whose token grid is stored too")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--limit", type=int, nargs="*", default=None, help="images per split, in the order of --splits (small runs)")
    ap.add_argument("--fetch", action="store_true", help="download missing images one by one (small runs)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.limit is not None and len(args.limit) != len(args.splits):
        ap.error("--limit needs one number per split")
    splits = {s: load_split(s, None if args.limit is None else args.limit[i]) for i, s in enumerate(args.splits)}
    if args.fetch:
        for s, images in splits.items():
            print(f"{s}: downloaded {fetch_images(images, args.images)} images", flush=True)
    extract(args.images, args.feats, args.nets, args.grid, splits, pick_device(args.device), args.batch, args.workers,
            log=lambda *a: print(*a, flush=True))


if __name__ == "__main__":
    main()

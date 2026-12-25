"""Run the frozen image networks once over the caption images and store what each interface exposes.

Networks (all ViT-B/16 at 224 pixels, same preprocessing):
    nsfw       the expert: public image-moderation classifier, 2 output logits
    in1k       a wide expert: public ImageNet classifier, 1,000 output logits
    in21k      the public encoder both were fine-tuned from (no task head)
    untrained  the expert's architecture with freshly initialised weights (seed 0)

Further networks (``auto`` in NETS) may have any architecture.  Each is run with the image processor its own
repository declares, and its ``a`` is whatever feeds its final linear layer (for encoders without a task head: the
pooled output).

Stored per network and split, in ``<feats>/<net>/<split>_<kind>.npy``:
    a     activation that feeds the final linear layer (CLS token after the last layer norm), 768 numbers
    z     output logits (classifiers only)
    grid  CLS token plus the 14x14 patch tokens averaged in 2x2 blocks, 50 x 768, float16 (only with --grid)
    aL    CLS token after block L, before the final layer norm (only with --layers L ..., first four networks)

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
    # Narrow experts on other tasks, with other architectures and other pretraining.
    "emotion": {"repo": "dima806/facial_emotions_image_detection", "head": True, "auto": True},          # ViT-B/16, 7 classes
    "gender": {"repo": "NTQAI/pedestrian_gender_recognition", "head": True, "auto": True},               # BEiT-B/16, 2
    "leaf": {"repo": "cvmil/dinov2-base_rice-leaf-disease-augmented_fft", "head": True, "auto": True},   # DINOv2-B/14, 8
    "aigen": {"repo": "Ateeqq/ai-vs-human-image-detector", "head": True, "auto": True},                  # SigLIP-B/16, 2
    "cells": {"repo": "rukundob451/convnext-tiny-224-finetuned-papsmear", "head": True, "auto": True},   # ConvNeXt-T, 6
    "defect": {"repo": "varcoder/resnet-101-CivilEng11k_3Classes", "head": True, "auto": True},          # ResNet-101, 3
    # Reference points: a wide convolutional classifier and two general encoders without a task head.
    "resnet50": {"repo": "microsoft/resnet-50", "head": True, "auto": True},
    "dinov2": {"repo": "facebook/dinov2-base", "head": False, "auto": True},
    "clip": {"repo": "openai/clip-vit-base-patch16", "head": False, "auto": True, "clip": True},
    # The public checkpoints four of the narrow experts were fine-tuned from.  Loaded as classifiers so that ``a`` is
    # read at the same place as in the expert (SigLIP 2 has no classification head; its head here is fresh and unused).
    "beit22k": {"repo": "microsoft/beit-base-patch16-224-pt22k-ft22k", "head": True, "auto": True},
    "siglip2": {"repo": "google/siglip2-base-patch16-224", "head": True, "auto": True},
    "convnext": {"repo": "facebook/convnext-tiny-224", "head": True, "auto": True},
    "resnet101": {"repo": "microsoft/resnet-101", "head": True, "auto": True},
    # DINOv2 read where its fine-tuned classifier reads it: the CLS token joined to the mean patch token (1,536
    # numbers), not the CLS token alone as in "dinov2" above.  The head is fresh and unused.
    "dinov2cat": {"repo": "facebook/dinov2-base", "head": True, "auto": True},
}
# expert -> the network it was fine-tuned from (model cards; checked on the weights by study/lineage.py)
PARENTS = {"nsfw": "in21k", "in1k": "in21k", "emotion": "in21k", "gender": "beit22k", "leaf": "dinov2",
           "aigen": "siglip2", "cells": "convnext", "defect": "resnet101"}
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
    """Images as network inputs: the fixed preprocessing above, or a repository's own image processor."""

    def __init__(self, images: list[Image], root: str, processor=None):
        self.images, self.root, self.processor = images, root, processor

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int) -> torch.Tensor:
        with PILImage.open(os.path.join(self.root, self.images[i].relpath)) as im:
            if self.processor is None:
                return preprocess(im)
            return self.processor(images=im.convert("RGB"), return_tensors="pt")["pixel_values"][0]


def load_processor(name: str):
    """The image processor an ``auto`` network's repository declares, at the pinned revision."""
    from transformers import AutoImageProcessor

    repo = NETS[name]["repo"]
    return AutoImageProcessor.from_pretrained(repo, revision=revision(repo))


def load_net(name: str, device: torch.device):
    """A frozen network in eval mode.  Weights are read from safetensors files only."""
    from transformers import ViTConfig, ViTForImageClassification, ViTModel

    spec = NETS[name]
    if spec.get("auto"):
        from transformers import AutoModel, AutoModelForImageClassification, CLIPVisionModel

        cls = AutoModelForImageClassification if spec["head"] else CLIPVisionModel if spec.get("clip") else AutoModel
        net = cls.from_pretrained(spec["repo"], revision=revision(spec["repo"]), use_safetensors=True)
    elif "like" in spec:                                         # same architecture, fresh weights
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
def run_net(net, has_head: bool, x: torch.Tensor, layers: tuple[int, ...] = ()) -> dict[str, torch.Tensor]:
    """What the network exposes for a batch of images: ``a`` and ``grid`` always, ``z`` if it has a head, and the
    CLS token after each block in ``layers`` as ``a<L>``."""
    body = net.vit if has_head else net
    res = body(pixel_values=x, output_hidden_states=bool(layers))
    tokens = res.last_hidden_state                              # after the final layer norm
    out = {"a": tokens[:, 0], "grid": grid_tokens(tokens)}
    if has_head:
        out["z"] = net.classifier(tokens[:, 0])
    for layer in layers:
        out[f"a{layer}"] = res.hidden_states[layer][:, 0]
    return out


def final_linear(net) -> torch.nn.Linear:
    """The last linear layer of a classifier's head (the head is that layer, or a short sequence ending in it)."""
    linears = [m for m in net.classifier.modules() if isinstance(m, torch.nn.Linear)]
    if not linears:
        raise ValueError(f"{type(net).__name__} has no linear output layer")
    return linears[-1]


@torch.no_grad()
def run_auto(net, has_head: bool, x: torch.Tensor, want_grid: bool = False) -> dict[str, torch.Tensor]:
    """The same for a network of any architecture.  With a head: ``a`` is the input of its final linear layer,
    caught on the way through, and ``z`` its logits.  Without: ``a`` is the pooled output."""
    if has_head:
        caught = []
        handle = final_linear(net).register_forward_pre_hook(lambda module, args: caught.append(args[0]))
        try:
            z = net(pixel_values=x).logits
        finally:
            handle.remove()
        return {"a": caught[0].flatten(1), "z": z}
    res = net(pixel_values=x)
    pooled = getattr(res, "pooler_output", None)
    out = {"a": res.last_hidden_state[:, 0] if pooled is None else pooled}
    if want_grid:
        out["grid"] = grid_tokens(res.last_hidden_state)
    return out


def head_info(net) -> dict:
    w = final_linear(net).weight.detach().cpu().double()       # to the CPU first: Apple GPUs have no float64
    s = torch.linalg.svdvals(w)
    return {"outputs": int(w.shape[0]), "dim_a": int(w.shape[1]), "rank": int(torch.linalg.matrix_rank(w)),
            "singular_max": float(s.max()), "singular_min": float(s.min()),
            "id2label": {int(k): str(v) for k, v in net.config.id2label.items()}}


def extract(images_root: str, feats_root: str, nets: list[str], grid_nets: list[str], splits: dict[str, list[Image]],
            device: torch.device, batch: int = 128, workers: int = 4, layers: tuple[int, ...] = (), log=print) -> None:
    os.makedirs(feats_root, exist_ok=True)
    for split, images in splits.items():
        with open(os.path.join(feats_root, f"{split}_ids.json"), "w") as f:
            json.dump([im.cocoid for im in images], f)
    shared = [n for n in nets if not NETS[n].get("auto")]        # one pass over the images serves all of these
    for group in ([shared] if shared else []) + [[n] for n in nets if NETS[n].get("auto")]:
        extract_group(images_root, feats_root, group, grid_nets, splits, device, batch, workers, layers, log)


def extract_group(images_root: str, feats_root: str, nets: list[str], grid_nets: list[str], splits: dict[str, list[Image]],
                  device: torch.device, batch: int, workers: int, layers: tuple[int, ...], log) -> None:
    """Networks that read the same preprocessed images: the first four together, any ``auto`` network alone."""
    auto = bool(NETS[nets[0]].get("auto"))
    processor = load_processor(nets[0]) if auto else None
    models = {n: load_net(n, device) for n in nets}
    for n, net in models.items():
        os.makedirs(os.path.join(feats_root, n), exist_ok=True)
        meta = {"net": n, "repo": NETS[n].get("repo"), "like": NETS[n].get("like"), "revision": revision(NETS[n]["repo"]) if "repo" in NETS[n] else None}
        if auto:
            meta["architecture"], meta["processor"] = type(net).__name__, type(processor).__name__
        if NETS[n]["head"]:
            meta["head"] = head_info(net)
        with open(os.path.join(feats_root, n, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
    t0 = time.time()
    for split, images in splits.items():
        loader = torch.utils.data.DataLoader(ImageSet(images, images_root, processor), batch_size=batch, num_workers=workers, shuffle=False)
        sinks: dict[tuple[str, str], np.ndarray] = {}
        done = 0
        for x in loader:
            x = x.to(device)
            for n, net in models.items():
                has_head = NETS[n]["head"]
                out = run_auto(net, has_head, x, n in grid_nets) if auto else run_net(net, has_head, x, layers)
                if done == 0 and has_head:                      # the stored logits are the network's own outputs
                    ref = net(pixel_values=x).logits
                    again = final_linear(net)(out["a"]) if auto else out["z"]
                    if not (torch.allclose(out["z"], ref, atol=1e-4, rtol=1e-4) and torch.allclose(again, ref, atol=1e-3, rtol=1e-3)):
                        raise RuntimeError(f"{n}: logits from the stored activation differ from the network's output")
                kinds = ["a"] + (["z"] if has_head else []) + (["grid"] if n in grid_nets else []) + ([] if auto else [f"a{k}" for k in layers])
                for kind in kinds:
                    v = out[kind].float().cpu().numpy()
                    if (n, kind) not in sinks:
                        dtype = np.float16 if kind == "grid" else np.float32
                        path = os.path.join(feats_root, n, f"{split}_{kind}.npy")
                        sinks[(n, kind)] = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=(len(images),) + v.shape[1:])
                    sinks[(n, kind)][done:done + len(v)] = v
            done += len(x)
            if (done // batch) % 20 == 0 or done == len(images):
                log(f"{'+'.join(nets)} {split}: {done}/{len(images)} images, {time.time() - t0:.0f}s")
        for sink in sinks.values():
            sink.flush()
    del models
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="directory holding train2014/ and val2014/")
    ap.add_argument("--feats", required=True, help="output directory")
    ap.add_argument("--nets", nargs="+", default=["nsfw", "in1k", "in21k", "untrained"], choices=list(NETS))
    ap.add_argument("--grid", nargs="*", default=[], choices=list(NETS), help="networks whose token grid is stored too")
    ap.add_argument("--layers", type=int, nargs="*", default=[], help="blocks whose CLS token is stored too (first four networks)")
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
            tuple(args.layers), log=lambda *a: print(*a, flush=True))


if __name__ == "__main__":
    main()

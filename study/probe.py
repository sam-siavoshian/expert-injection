"""How much of an image's content can be read linearly from what an arm passes to the language model?

For every arm that passes a vector, a ridge regression is fitted from that vector (exactly the values the arm's
projection receives) to the presence of each of the 80 COCO object categories, on training images, and scored by
average precision on the test images.  The mean over categories is one number per arm that needs no language model
and a few seconds of CPU.  ``paper/make_bridge.py`` sets it beside the score of the trained bridge.

This analysis was added after the first results; it is not part of either registration.

    python -m study.probe --feats DIR --instances DIR --out probe.json [--arms in1k_hidden nsfw_outputs ...]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .analyze import CATEGORIES, load_objects
from .arms import ARMS, Arm, facts_text, reducer
from .coco import load_split

TRAIN_IMAGES = 20_000                           # the first images of the training split, in its stored order
PENALTIES = (1e-3, 1e-2, 1e-1, 1.0, 10.0)       # ridge penalty per training image; chosen on the validation images


def arm_vectors(feats: str, arm: Arm, split: str, n: int | None = None) -> np.ndarray:
    """The values the arm's projection receives for the first ``n`` images of a split (as in ``study.train``)."""
    if arm.vector is None or arm.shuffle:
        raise ValueError("the arm passes no vector of its own image")
    net, kind = arm.vector
    values = np.asarray(np.load(os.path.join(feats, net, f"{split}_{kind}.npy"), mmap_mode="r")[:n], dtype=np.float32)
    if arm.reduce is not None:
        train_all = np.load(os.path.join(feats, net, f"train_{kind}.npy"), mmap_mode="r")
        values = reducer(*arm.reduce, train_all, arm.draw)(values)
    return values


def presence(instances: str, feats: str, split: str, n: int | None = None) -> np.ndarray:
    """(images, 80) zeros and ones in the order of the stored features."""
    with open(os.path.join(feats, f"{split}_ids.json")) as f:
        ids = json.load(f)[:n]
    by_id = {im.cocoid: im for im in load_split(split)}
    objects = load_objects(instances, [by_id[i] for i in ids])
    names = sorted(CATEGORIES)
    return np.array([[name in objects[str(i)] for name in names] for i in ids], dtype=np.float64)


def text_prompts(feats: str, arm: Arm, split: str = "test") -> dict:
    """For an arm that writes the expert's outputs into the prompt: how many different sentences the images of a
    split get.  One sentence for all images carries nothing; one per image carries, in principle, the image."""
    with open(os.path.join(feats, arm.text, "meta.json")) as f:
        id2label = {int(key): v for key, v in json.load(f)["head"]["id2label"].items()}
    logits = np.load(os.path.join(feats, arm.text, f"{split}_z.npy"), mmap_mode="r")
    sentences = [facts_text(z, id2label, arm.text_top_k, arm.text_digits) for z in logits]
    return {"classes": int(logits.shape[1]), "images": len(sentences), "distinct_sentences": len(set(sentences))}


def average_precision(scores: np.ndarray, truth: np.ndarray) -> float:
    """Area under the precision-recall curve of one category (mean of the precision at each positive)."""
    order = np.argsort(-scores, kind="stable")
    hits = truth[order]
    if hits.sum() == 0:
        return float("nan")
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / hits.sum())


def ap_by_category(scores: np.ndarray, truth: np.ndarray) -> list[float]:
    """One average precision per category, in the categories' sorted order (nan for a category no image has)."""
    return [average_precision(scores[:, j], truth[:, j]) for j in range(truth.shape[1])]


def mean_ap(scores: np.ndarray, truth: np.ndarray) -> float:
    return float(np.nanmean(ap_by_category(scores, truth)))


class Ridge:
    """Ridge regression on standardised inputs with an intercept, solved once per penalty from one decomposition."""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        self.mean, self.scale = x.mean(0), x.std(0) + 1e-6
        xs = (x - self.mean) / self.scale
        self.y_mean = y.mean(0)
        self.n = len(x)
        values, self.vectors = np.linalg.eigh(xs.T @ xs)
        self.values = np.maximum(values, 0.0)
        self.projected = self.vectors.T @ (xs.T @ (y - self.y_mean))

    def predict(self, x: np.ndarray, penalty: float) -> np.ndarray:
        weights = self.vectors @ (self.projected / (self.values + penalty * self.n)[:, None])
        return ((np.asarray(x, dtype=np.float64) - self.mean) / self.scale) @ weights + self.y_mean


def probe(train_x: np.ndarray, train_y: np.ndarray, val_x: np.ndarray, val_y: np.ndarray,
          test_x: np.ndarray, test_y: np.ndarray) -> dict:
    model = Ridge(train_x, train_y)
    on_val = {p: mean_ap(model.predict(val_x, p), val_y) for p in PENALTIES}
    best = max(on_val, key=on_val.get)
    by_category = ap_by_category(model.predict(test_x, best), test_y)
    return {"width": int(train_x.shape[1]), "penalty": best, "val_map": on_val[best],
            "test_map": float(np.nanmean(by_category)), "test_ap": by_category}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--instances", required=True)
    ap.add_argument("--arms", nargs="*", default=None, help="default: every arm that passes a vector of its own image")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    names = args.arms or [n for n, a in ARMS.items() if a.vector is not None and not a.shuffle]
    truth = {"train": presence(args.instances, args.feats, "train", TRAIN_IMAGES),
             "val": presence(args.instances, args.feats, "val", 1000), "test": presence(args.instances, args.feats, "test")}
    chance = float(np.mean(truth["test"].mean(0)))
    report = {"train_images": TRAIN_IMAGES, "categories": truth["test"].shape[1], "chance_map": chance,
              "category_names": sorted(CATEGORIES), "test_images_with_category": [int(v) for v in truth["test"].sum(0)], "arms": {}}
    print(f"chance (mean prevalence) {100 * chance:.1f}")
    for name in names:
        net, kind = ARMS[name].vector
        if not os.path.exists(os.path.join(args.feats, net, f"train_{kind}.npy")):
            print(f"{name:28s} features not stored, skipped")
            continue
        x = {split: arm_vectors(args.feats, ARMS[name], split, n)
             for split, n in (("train", TRAIN_IMAGES), ("val", 1000), ("test", None))}
        report["arms"][name] = r = probe(x["train"], truth["train"], x["val"], truth["val"], x["test"], truth["test"])
        print(f"{name:28s} width {r['width']:5d}  mAP {100 * r['test_map']:5.1f}  (penalty {r['penalty']:g})", flush=True)
    report["text_arms"] = {}
    for name, a in ARMS.items():
        if a.text is not None and (args.arms is None or name in args.arms) \
                and os.path.exists(os.path.join(args.feats, a.text, "test_z.npy")):
            report["text_arms"][name] = t = text_prompts(args.feats, a)
            print(f"{name:28s} {t['distinct_sentences']:5d} different sentences for {t['images']} test images", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()

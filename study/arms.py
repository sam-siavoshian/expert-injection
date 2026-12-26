"""The arms of the study: what the language model is given about the image in each.

vector   (net, kind) fed through the trained projection: 'a' is the pooled hidden state, 'z' the output logits
grid     net whose 50-token grid is fed through a per-token projection
text     net whose outputs are written into the prompt as text, the way a tool call would return them
shuffle  the vector comes from a different image (at training and at test time): same parameters, no information
pixels   the vector is the pooled state of an image encoder that is TRAINED with the conditioner on the same
         captions: 'scratch' (the expert's architecture, fresh weights) or 'in21k' (the public encoder, fine-tuned).
         This is the reader of the input with the same labels; it needs the images at training time.
reduce   the vector is cut down to k numbers before the projection, to vary the width of the interface:
         ('cols', k)  k of the logits, a fixed random choice of classes (what a k-way head would expose)
         ('pca', k)   the k leading principal components of the vector (the best k numbers in the variance sense)
         ('rand', k)  k random orthonormal directions of the centred vector
         ('shown', d) the class probabilities rounded to d decimals: the numbers a text arm writes into the prompt
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Arm:
    vector: tuple[str, str] | None = None
    grid: str | None = None
    text: str | None = None
    shuffle: bool = False
    reduce: tuple[str, int] | None = None
    draw: int = 0                  # which random choice a 'cols' or 'rand' reduction makes (0: the registered one)
    pixels: str | None = None
    text_top_k: int = 5            # classes listed by a text arm (all of them if the expert has no more than this)
    text_digits: int = 2           # decimals of each number in the sentence
    text_values: str = "probabilities"   # what the sentence prints for a class: 'probabilities' or 'logits'


ARMS: dict[str, Arm] = {
    # the registered go/no-go arms (narrow expert, 2 logits)
    "nsfw_hidden": Arm(vector=("nsfw", "a")),
    "nsfw_outputs": Arm(vector=("nsfw", "z")),
    "nsfw_text": Arm(text="nsfw"),
    "nsfw_shuffled": Arm(vector=("nsfw", "a"), shuffle=True),
    "none": Arm(),
    # reference arms
    "in21k_hidden": Arm(vector=("in21k", "a")),
    "untrained_hidden": Arm(vector=("untrained", "a")),
    "nsfw_grid": Arm(grid="nsfw"),
    # wide expert, 1,000 logits
    "in1k_hidden": Arm(vector=("in1k", "a")),
    "in1k_outputs": Arm(vector=("in1k", "z")),
    "in1k_text": Arm(text="in1k"),
}

# Interfaces of the wide expert cut down to k numbers: k of its logits, and two k-number summaries of its hidden state.
WIDTHS = (2, 10, 100)
for _k in WIDTHS:
    ARMS[f"in1k_outputs_k{_k}"] = Arm(vector=("in1k", "z"), reduce=("cols", _k))
    ARMS[f"in1k_hidden_pca{_k}"] = Arm(vector=("in1k", "a"), reduce=("pca", _k))
    ARMS[f"in1k_hidden_rand{_k}"] = Arm(vector=("in1k", "a"), reduce=("rand", _k))
ARMS["nsfw_hidden_pca2"] = Arm(vector=("nsfw", "a"), reduce=("pca", 2))        # the best two numbers, against the two logits

ARMS["pixels_scratch"] = Arm(pixels="scratch")
ARMS["pixels_in21k"] = Arm(pixels="in21k")

# Further narrow experts (study/extract.py): name -> number of classes.  For each: its hidden state, its logits, its
# outputs as text with every class listed, and the best k numbers of its hidden state for k = number of classes.
EXPERTS = {"emotion": 7, "gender": 2, "leaf": 8, "aigen": 2, "cells": 6, "defect": 3}
for _n, _k in EXPERTS.items():
    ARMS[f"{_n}_hidden"] = Arm(vector=(_n, "a"))
    ARMS[f"{_n}_outputs"] = Arm(vector=(_n, "z"))
    ARMS[f"{_n}_text"] = Arm(text=_n, text_top_k=10)
    ARMS[f"{_n}_hidden_pca{_k}"] = Arm(vector=(_n, "a"), reduce=("pca", _k))
    ARMS[f"{_n}_hidden_rand{_k}"] = Arm(vector=(_n, "a"), reduce=("rand", _k))      # block L (added after registration)
ARMS["nsfw_hidden_rand2"] = Arm(vector=("nsfw", "a"), reduce=("rand", 2))

# Other random choices for the arms that have one (blocks M: added after the referee round): `_d1` and `_d2` are
# the same arm with a second and a third choice of classes or of directions.
DRAWN = ("in1k_outputs_k10", "in1k_hidden_rand10", "in1k_outputs_k100", "in1k_hidden_rand100",
         "cells_hidden_rand6", "emotion_hidden_rand7", "leaf_hidden_rand8")
for _a in DRAWN:
    for _d in (1, 2):
        ARMS[f"{_a}_d{_d}"] = Arm(vector=ARMS[_a].vector, reduce=ARMS[_a].reduce, draw=_d)

# Block O (tasks in an expert's own domain): the floor with a trained projection, for the three experts of the block.
for _n in ("emotion", "leaf", "aigen"):
    ARMS[f"{_n}_shuffled"] = Arm(vector=(_n, "a"), shuffle=True)

# Block P (after a third review): the numbers the text arm's sentence shows, every class's probability rounded to
# two decimals, as a vector through the projection.  It holds what the sentence holds and has the form of `outputs`.
for _n in ("cells", "emotion", "leaf", "aigen"):
    ARMS[f"{_n}_shown"] = Arm(vector=(_n, "z"), reduce=("shown", ARMS[f"{_n}_text"].text_digits))

# Block Q (after a fourth review): the text arm's sentence with each class's logit in place of its probability.
# Same classes, same order, same decimals; it holds (rounded) what `outputs` holds and has the form of `text`.
for _n in ("emotion", "leaf", "aigen"):
    ARMS[f"{_n}_text_logits"] = replace(ARMS[f"{_n}_text"], text_values="logits")

# Reference points: a wide convolutional classifier, two general encoders, and earlier layers of the expert.
ARMS["resnet50_hidden"] = Arm(vector=("resnet50", "a"))
ARMS["resnet50_outputs"] = Arm(vector=("resnet50", "z"))
ARMS["resnet50_text"] = Arm(text="resnet50")
ARMS["dinov2_hidden"] = Arm(vector=("dinov2", "a"))
ARMS["clip_hidden"] = Arm(vector=("clip", "a"))
ARMS["clip_grid"] = Arm(grid="clip")
for _layer in (6, 9):
    ARMS[f"nsfw_hidden_l{_layer}"] = Arm(vector=("nsfw", f"a{_layer}"))
    ARMS[f"in21k_hidden_l{_layer}"] = Arm(vector=("in21k", f"a{_layer}"))

# The parents of four narrow experts (added after registration; see block K of REGISTERED_stage3.md).
for _n in ("beit22k", "siglip2", "convnext", "resnet101", "dinov2cat"):
    ARMS[f"{_n}_hidden"] = Arm(vector=(_n, "a"))

# A text interface that passes more: the 20 most probable classes with four decimals.
ARMS["in1k_text_top20"] = Arm(text="in1k", text_top_k=20, text_digits=4)


def short_label(name: str) -> str:
    """ImageNet labels list synonyms after commas; a tool would print the first."""
    return name.split(",")[0].strip().replace("_", " ")


def probabilities(logits: np.ndarray) -> np.ndarray:
    """Softmax of one image's logits, in double precision."""
    z = np.asarray(logits, dtype=np.float64)
    p = np.exp(z - z.max())
    return p / p.sum()


def facts_text(logits: np.ndarray, id2label: dict[int, str], top_k: int = 5, digits: int = 2,
               values: str = "probabilities") -> str:
    """The expert's outputs as a tool call would return them: labels with probabilities.

    With at most ``top_k`` classes every class is listed in its own order; otherwise the ``top_k`` most probable.
    ``values='logits'`` prints each class's logit in place of its probability and says so (block Q).
    """
    if values not in ("probabilities", "logits"):
        raise ValueError(f"unknown values: {values}")
    p = probabilities(logits)
    shown = p if values == "probabilities" else np.asarray(logits, dtype=np.float64)
    order = range(len(p)) if len(p) <= top_k else np.argsort(-p, kind="stable")[:top_k]
    items = "; ".join(f"{short_label(id2label[int(i)])} {shown[int(i)]:.{digits}f}" for i in order)
    return f"An image classifier reports{'' if values == 'probabilities' else ' logits'}: {items}."


def sentence(arm: Arm, logits: np.ndarray, id2label: dict[int, str]) -> str:
    """The sentence a text arm writes into the prompt for one image."""
    return facts_text(logits, id2label, arm.text_top_k, arm.text_digits, arm.text_values)


def shown_values(logits: np.ndarray, digits: int = 2) -> np.ndarray:
    """(images, classes): each class's probability as ``facts_text`` prints it when it lists every class, read back
    as a number.  Formatted the same way, so the vector and the sentence hold the same values."""
    rows = np.asarray(logits)
    if rows.ndim != 2:
        raise ValueError("expected one row of logits per image")
    return np.array([[float(f"{v:.{digits}f}") for v in probabilities(z)] for z in rows], dtype=np.float32)


def derangement(n: int, seed: int) -> np.ndarray:
    """A permutation of range(n) without fixed points (n >= 2): a random cycle through all items."""
    if n < 2:
        raise ValueError("need at least two items to shuffle")
    order = np.random.RandomState(seed).permutation(n)
    out = np.empty(n, dtype=np.int64)
    out[order] = np.roll(order, -1)
    return out


def reducer(kind: str, k: int, train: np.ndarray, seed: int = 0):
    """A function that cuts vectors down to ``k`` numbers.  Fitted on the training vectors only and fixed by ``seed``
    (the same for every run), so training and test data go through the same map."""
    if kind == "shown":                                   # nothing is fitted: k is the number of decimals
        if not 0 <= k <= 6:
            raise ValueError("between 0 and 6 decimals")
        return lambda x: shown_values(x, k)
    train = np.asarray(train, dtype=np.float64)
    width = train.shape[1]
    if not 1 <= k <= width:
        raise ValueError(f"cannot reduce {width} numbers to {k}")
    if kind == "cols":
        cols = np.sort(np.random.RandomState(seed).permutation(width)[:k])
        return lambda x: np.asarray(x, dtype=np.float32)[:, cols]
    mean = train.mean(0)
    if kind == "pca":
        centred = train - mean
        values, vectors = np.linalg.eigh(centred.T @ centred / len(train))
        basis = vectors[:, np.argsort(-values)[:k]]
    elif kind == "rand":
        basis = np.linalg.qr(np.random.RandomState(seed).randn(width, k))[0]
    else:
        raise ValueError(f"unknown reduction {kind!r}")
    return lambda x: ((np.asarray(x, dtype=np.float64) - mean) @ basis).astype(np.float32)

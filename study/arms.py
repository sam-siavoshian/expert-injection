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
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Arm:
    vector: tuple[str, str] | None = None
    grid: str | None = None
    text: str | None = None
    shuffle: bool = False
    reduce: tuple[str, int] | None = None
    pixels: str | None = None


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

TEXT_TOP_K = 5


def short_label(name: str) -> str:
    """ImageNet labels list synonyms after commas; a tool would print the first."""
    return name.split(",")[0].strip().replace("_", " ")


def facts_text(logits: np.ndarray, id2label: dict[int, str], top_k: int = TEXT_TOP_K) -> str:
    """The expert's outputs as a tool call would return them: labels with probabilities.

    With at most ``top_k`` classes every class is listed in its own order; otherwise the ``top_k`` most probable.
    """
    z = np.asarray(logits, dtype=np.float64)
    p = np.exp(z - z.max())
    p /= p.sum()
    order = range(len(p)) if len(p) <= top_k else np.argsort(-p, kind="stable")[:top_k]
    items = "; ".join(f"{short_label(id2label[int(i)])} {p[int(i)]:.2f}" for i in order)
    return f"An image classifier reports: {items}."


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

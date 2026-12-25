"""The arms of the study: what the language model is given about the image in each.

vector   (net, kind) fed through the trained projection: 'a' is the pooled hidden state, 'z' the output logits
grid     net whose 50-token grid is fed through a per-token projection
text     net whose outputs are written into the prompt as text, the way a tool call would return them
shuffle  the vector comes from a different image (at training and at test time): same parameters, no information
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

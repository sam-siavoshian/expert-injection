"""Which public LoRA adapters still show their random seed?  Input: npz files of one first-layer q_proj lora_A per adapter,
keyed ``author hash|adapter hash|base``.  A seed is named when its regenerated start has cosine above 0.2 with the published
matrix (chance: about 0.004 for 65,536 numbers).  Output: totals only."""
import collections
import glob
import json
import sys

import numpy as np

COMMON = (3407, 42, 0, 1, 1234, 2024, 2023, 123, 1337, 10, 100, 777)
FILL = 2                      # the start is the third fill of this shape after seeding (found on the data, same for every seed)


def start(seed: int, shape: tuple[int, int]) -> np.ndarray:
    import torch
    gen = torch.Generator().manual_seed(seed)
    for _ in range(FILL + 1):
        a = torch.empty(shape).uniform_(-1, 1, generator=gen)
    a = a.numpy().ravel()
    return a / np.linalg.norm(a)


def survey(folder: str, controls: int = 30) -> dict:
    groups = collections.defaultdict(dict)
    for f in glob.glob(f"{folder}/m*.npz"):
        with np.load(f) as z:
            for k in z.files:
                author, adapter, _ = k.split("|")
                groups[z[k].shape][adapter] = (author, z[k].ravel() / np.linalg.norm(z[k]))
    named, total, authors, named_authors, false, tried, best = collections.Counter(), 0, set(), set(), 0, 0, 0.0
    for shape, d in groups.items():
        if len(d) < 4:
            continue
        who, x = [a for a, _ in d.values()], np.stack([v for _, v in d.values()])
        total += len(who); authors |= set(who)
        cos = np.stack([x @ start(s, shape) for s in COMMON])
        for i in np.where(cos.max(0) > 0.2)[0]:
            named[COMMON[cos[:, i].argmax()]] += 1; named_authors.add(who[i])
        for s in range(900001, 900001 + controls):                      # seeds nobody would choose
            c = x @ start(s, shape); false += int((c > 0.2).sum()); tried += len(c); best = max(best, float(np.abs(c).max()))
    return {"adapters": total, "authors": len(authors), "seed_named": sum(named.values()), "authors_named": len(named_authors),
            "by_seed": {str(k): v for k, v in named.most_common()}, "control_comparisons": tried, "control_hits": false, "control_largest_cosine": best}


if __name__ == "__main__":
    r = survey(sys.argv[1])
    print(json.dumps(r))
    with open(sys.argv[2], "w") as f:
        json.dump(r, f, indent=1)

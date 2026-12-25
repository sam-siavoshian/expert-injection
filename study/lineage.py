"""Was this expert fine-tuned from that checkpoint?  Compares the weights the two networks share.

A network fine-tuned from a checkpoint stays close to it: the distance between shared tensors is a small fraction of
their norm.  Two networks of the same architecture trained apart are about as far from each other as independent
vectors (relative distance near 1.4, cosine near 0).

    python -m study.lineage --out lineage.json            # every pair in study.extract.PARENTS
"""

from __future__ import annotations

import argparse
import json

import torch

from .extract import NETS, PARENTS, load_net


def _suffixes(key: str):
    """``a.b.c`` -> ``a.b.c``, ``b.c``, ``c``: wrappers differ between a classifier and its bare encoder."""
    parts = key.split(".")
    for i in range(len(parts) - 1):
        yield ".".join(parts[i:])


def shared_tensors(expert: dict[str, torch.Tensor], parent: dict[str, torch.Tensor]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Pairs of floating-point tensors with the same name (up to a leading wrapper) and shape; heads are left out."""
    index: dict[str, list[str]] = {}
    for key in parent:
        for suffix in _suffixes(key):
            index.setdefault(suffix, []).append(key)
    pairs = []
    for key, value in expert.items():
        if "classifier" in key or not value.is_floating_point() or value.ndim == 0:
            continue
        for suffix in _suffixes(key):
            found = index.get(suffix, [])
            if len(found) == 1 and parent[found[0]].shape == value.shape:
                pairs.append((value, parent[found[0]]))
                break
    return pairs


def distance(expert: dict[str, torch.Tensor], parent: dict[str, torch.Tensor]) -> dict:
    """Relative distance and cosine over all shared weights, taken as one long vector."""
    pairs = shared_tensors(expert, parent)
    if not pairs:
        return {"shared_tensors": 0, "shared_values": 0, "relative_distance": None, "cosine": None}
    diff = sum(float(((e.double() - p.double()) ** 2).sum()) for e, p in pairs)
    norm_e = sum(float((e.double() ** 2).sum()) for e, _ in pairs)
    norm_p = sum(float((p.double() ** 2).sum()) for _, p in pairs)
    dot = sum(float((e.double() * p.double()).sum()) for e, p in pairs)
    return {"shared_tensors": len(pairs), "shared_values": int(sum(e.numel() for e, _ in pairs)),
            "relative_distance": (diff / norm_p) ** 0.5, "cosine": dot / (norm_e * norm_p) ** 0.5}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", nargs="*", default=None, help="expert:parent names from study.extract.NETS (default: all)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    pairs = [tuple(p.split(":")) for p in args.pairs] if args.pairs else list(PARENTS.items())
    cpu = torch.device("cpu")
    states: dict[str, dict[str, torch.Tensor]] = {}
    report = {}
    for expert, parent in pairs:
        for name in (expert, parent):
            if name not in states:
                states[name] = {k: v.detach() for k, v in load_net(name, cpu).state_dict().items()}
        report[f"{expert}<-{parent}"] = {"expert": NETS[expert]["repo"], "parent": NETS[parent]["repo"],
                                         **distance(states[expert], states[parent])}
        print(f"{expert:8s} <- {parent:10s} {json.dumps(report[f'{expert}<-{parent}'])}", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()

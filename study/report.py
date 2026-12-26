"""One table from every finished run under a results directory, over jobs, settings and seeds.

Layout read: ``<root>/<job>/runs[_<variant>]/<arm>[_lora][_vqa]_s<seed>/`` as ``study/aws/sm.sh pull`` leaves it.
A run made with other settings than the registered ones lives in a ``runs_<variant>`` directory and is listed as
``arm[variant]``.  Every run is scored on the same images with the same reference statistics, so numbers from
different jobs are comparable.  With several seeds the mean and the standard deviation over seeds are given;
``--compare A B`` gives the paired bootstrap over images for each seed both have, and the mean difference.

    python -m study.report --root results/study --out results/study/report.json --compare nsfw_hidden none
    python -m study.report --root results/study --task vqa
"""
from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np

from .score import load_runs, paired_bootstrap, score_runs, score_vqa


def label_of(arm: str, variant: str) -> str:
    """``arm`` or ``arm[variant]``, keeping a trailing ``@shuffled_at_test``."""
    base, at, rest = arm.partition("@")
    return (base if not variant else f"{base}[{variant}]") + at + rest


def collect(root: str, split: str, task: str = "caption", jobs: str = "") -> dict[tuple[str, int], dict]:
    """(label, seed) -> run, from every ``runs*`` directory one level below ``root`` (in job folders whose name starts
    with ``jobs``)."""
    found: dict[tuple[str, int], dict] = {}
    for job in sorted(os.listdir(root)):
        if not os.path.isdir(os.path.join(root, job)) or not job.startswith(jobs):
            continue
        for vdir in sorted(os.listdir(os.path.join(root, job))):
            path = os.path.join(root, job, vdir)
            if not (os.path.isdir(path) and re.fullmatch(r"runs(_.+)?", vdir)):
                continue
            variant = vdir[len("runs_"):]
            seeds = sorted({int(m.group(1)) for name in os.listdir(path) if (m := re.search(r"_s(\d+)$", name))})
            for seed in seeds:
                for arm, run in load_runs(path, split, seed, task).items():
                    key = (label_of(arm, variant), seed)
                    if key in found:
                        raise ValueError(f"{key[0]} seed {seed} was found twice (second time in {path})")
                    found[key] = run
    return found


def table(found: dict[tuple[str, int], dict], split: str, task: str, tokenizer: str) -> tuple[dict, dict, np.ndarray | None]:
    """Per label: the score of each seed, mean and standard deviation; and the per-item vectors per (label, seed)."""
    if not found:
        raise ValueError("no finished runs found")
    runs = {f"{label}#{seed}": run for (label, seed), run in found.items()}
    if task in ("vqa", "domain"):
        scores = score_vqa(runs, split)
        per, groups, metric = {k: v["accuracy"] for k, v in scores["_per_question"].items()}, scores["_image"], "accuracy"
    else:
        scores = score_runs(runs, split, tokenizer)
        per, groups, metric = {k: v["cider"] for k, v in scores["_per_image"].items()}, None, "cider"
    out: dict[str, dict] = {}
    for label in sorted({label for label, _ in found}):
        seeds = sorted(seed for lab, seed in found if lab == label)
        values = [scores["arms"][f"{label}#{s}"][metric] for s in seeds]
        first = scores["arms"][f"{label}#{seeds[0]}"]
        out[label] = {"seeds": seeds, "by_seed": values, "mean": float(np.mean(values)),
                      "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                      **{k: first[k] for k in first if k.startswith(("nll", "distinct"))}}
    return out, per, groups


def compare(per: dict, groups: np.ndarray | None, found: dict, a: str, b: str) -> dict:
    """Paired bootstrap of a - b for each seed both labels have; the mean of the differences over those seeds."""
    seeds = sorted({s for lab, s in found if lab == a} & {s for lab, s in found if lab == b})
    if not seeds:
        raise ValueError(f"{a} and {b} have no seed in common")
    by_seed = {str(s): paired_bootstrap(per[f"{a}#{s}"], per[f"{b}#{s}"], groups=groups) for s in seeds}
    return {"by_seed": by_seed, "mean_diff": float(np.mean([v["diff"] for v in by_seed.values()]))}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--task", default="caption", choices=["caption", "vqa", "domain"])
    ap.add_argument("--tokenizer", default="ptb", choices=["ptb", "simple"])
    ap.add_argument("--compare", nargs=2, action="append", default=[], metavar=("A", "B"))
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    found = collect(args.root, args.split, args.task)
    rows, per, groups = table(found, args.split, args.task, args.tokenizer)
    name = "CIDEr-D" if args.task == "caption" else "accuracy"
    print(f"{args.split}, {args.task}: {len(found)} runs, {len(rows)} settings")
    print(f"{'arm':44s} {name:>8s} {'sd':>5s} {'seeds':>5s}  by seed")
    for label, r in sorted(rows.items(), key=lambda kv: -kv[1]["mean"]):
        sd = "" if r["sd"] is None else f"{r['sd']:.2f}"
        print(f"{label:44s} {r['mean']:8.2f} {sd:>5s} {len(r['seeds']):5d}  {' '.join(f'{v:.2f}' for v in r['by_seed'])}")
    report = {"split": args.split, "task": args.task, "rows": rows, "comparisons": {}}
    for a, b in args.compare:
        report["comparisons"][f"{a} - {b}"] = c = compare(per, groups, found, a, b)
        spans = "; ".join(f"seed {s}: {v['diff']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]" for s, v in c["by_seed"].items())
        print(f"{a} - {b}: mean {c['mean_diff']:+.2f} ({spans})")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()

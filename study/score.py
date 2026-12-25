"""Score the generated captions of finished runs and apply the registered go/no-go rule.

    python -m study.score --runs /data/runs/gate --split test --gate

For every arm found under ``--runs``: CIDEr-D (x100) on the split, the likelihood of the reference captions, and a
paired bootstrap over images for differences between arms.  ``--gate`` evaluates the rule of
``study/REGISTERED_gate.md``; the rule lives in ``gate_verdict`` below and nowhere else.

``--task vqa`` scores the question-answering runs instead: VQA accuracy (x100) from the per-question accuracies
stored with the answers, and the same bootstrap with all questions of an image resampled together.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .cider import CiderD, ptb_tokens, simple_tokens
from .coco import load_split

GATE_HIDDEN = "nsfw_hidden"
GATE_NON_HIDDEN = ("nsfw_outputs", "nsfw_text", "nsfw_shuffled", "none")
GATE_MARGIN = 20.0            # CIDEr-D points (x100) by which the hidden arm must lead the best non-hidden arm
GATE_CI_FLOOR = 10.0          # the 95% interval of that lead must lie above this
BOOTSTRAP_DRAWS = 10_000


def paired_bootstrap(a: np.ndarray, b: np.ndarray, draws: int = BOOTSTRAP_DRAWS, seed: int = 0, groups: np.ndarray | None = None) -> dict:
    """Mean of a - b over images and its 95% percentile interval (images resampled with replacement).

    ``groups`` gives the image of every item when an image has several (questions): whole images are resampled.
    """
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rs = np.random.RandomState(seed)
    if groups is None:
        means = np.array([d[rs.randint(0, len(d), len(d))].mean() for _ in range(draws)])
    else:
        if len(groups) != len(d):
            raise ValueError("one group per item is needed")
        _, member, sizes = np.unique(groups, return_inverse=True, return_counts=True)
        sums = np.bincount(member, weights=d)
        picks = (rs.randint(0, len(sums), len(sums)) for _ in range(draws))
        means = np.array([sums[pick].sum() / sizes[pick].sum() for pick in picks])
    return {"diff": float(d.mean()), "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]}


def load_runs(runs: str, split: str, seed: int, task: str = "caption") -> dict[str, dict]:
    """Finished runs of a seed and task: arm -> {'result': ..., 'gens': {cocoid: caption}} (for questions, 'gens' is
    the list of answers as ``study.train`` wrote it)."""
    out = {}
    for name in sorted(os.listdir(runs)):
        result_path = os.path.join(runs, name, "result.json")
        gens_path = os.path.join(runs, name, f"gens_{split}.json")
        if not name.endswith(f"_s{seed}") or not (os.path.exists(result_path) and os.path.exists(gens_path)):
            continue
        with open(result_path) as f:
            result = json.load(f)
        if result.get("task", "caption") != task:
            continue
        with open(gens_path) as f:
            gens = json.load(f)
        out[result["arm"]] = {"result": result, "gens": gens}
        shuffled_path = os.path.join(runs, name, f"gens_{split}_shuffled_at_test.json")
        if os.path.exists(shuffled_path):
            with open(shuffled_path) as f:
                out[result["arm"] + "@shuffled_at_test"] = {"result": result, "gens": json.load(f), "eval_key": f"{split}_shuffled_at_test"}
    return out


def score_runs(runs: dict[str, dict], split: str, tokenizer: str) -> dict:
    """Per arm: CIDEr-D x100 (corpus and per image, in a fixed image order) and reference likelihood."""
    if not runs:
        raise ValueError("no finished runs found")
    keys = sorted(next(iter(runs.values()))["gens"], key=int)
    for arm, r in runs.items():
        if sorted(r["gens"], key=int) != keys:
            raise ValueError(f"{arm} was evaluated on different images")
    by_id = {str(im.cocoid): list(im.captions) for im in load_split(split)}
    refs_text = {k: by_id[k] for k in keys}
    if tokenizer == "ptb":
        refs = ptb_tokens(refs_text)
        cands = {arm: {k: v[0] for k, v in ptb_tokens({k: [r["gens"][k]] for k in keys}).items()} for arm, r in runs.items()}
    else:
        refs = {k: [simple_tokens(c) for c in v] for k, v in refs_text.items()}
        cands = {arm: {k: simple_tokens(r["gens"][k]) for k in keys} for arm, r in runs.items()}
    scorer = CiderD(refs)
    out = {"split": split, "images": len(keys), "tokenizer": tokenizer, "arms": {}, "_per_image": {}}
    for arm, r in runs.items():
        per_image = scorer.scores(cands[arm])
        vec = 100.0 * np.array([per_image[k] for k in keys])
        ev = r["result"]["eval"][r.get("eval_key", split)]
        out["arms"][arm] = {"cider": float(vec.mean()), "nll_per_caption": ev["nll_per_caption"], "nll_per_token": ev["nll_per_token"],
                            "distinct_captions": len(set(r["gens"].values())), "mean_words": float(np.mean([len(cands[arm][k]) for k in keys]))}
        out["_per_image"][arm] = {"cider": vec, "nll": np.array(ev["nll_per_caption_by_image"])}
    return out


def score_vqa(runs: dict[str, dict], split: str) -> dict:
    """Per arm: VQA accuracy x100 (mean over questions, and per question in a fixed order) and answer likelihood."""
    if not runs:
        raise ValueError("no finished runs found")
    keys = [(g["question_id"], g["image_id"]) for g in next(iter(runs.values()))["gens"]]
    if len({q for q, _ in keys}) != len(keys):
        raise ValueError("a question was answered twice")
    out = {"split": split, "images": len({i for _, i in keys}), "questions": len(keys), "arms": {}, "_per_question": {},
           "_image": np.array([i for _, i in keys])}
    for arm, r in runs.items():
        if [(g["question_id"], g["image_id"]) for g in r["gens"]] != keys:
            raise ValueError(f"{arm} was evaluated on different questions")
        vec = 100.0 * np.array([g["accuracy"] for g in r["gens"]])
        ev = r["result"]["eval"][r.get("eval_key", split)]
        out["arms"][arm] = {"accuracy": float(vec.mean()), "nll_per_answer": ev["nll_per_answer"], "nll_per_token": ev["nll_per_token"],
                            "distinct_answers": len({g["answer"] for g in r["gens"]})}
        out["_per_question"][arm] = {"accuracy": vec, "nll": np.array(ev["nll_per_answer_by_question"])}
    return out


def gate_verdict(scores: dict) -> dict:
    """The registered rule.  PASS needs the hidden arm to lead the best non-hidden arm by the margin, with the
    whole 95% interval of the lead above the floor."""
    arms, per = scores["arms"], scores["_per_image"]
    missing = [a for a in (GATE_HIDDEN,) + GATE_NON_HIDDEN if a not in arms]
    if missing:
        return {"verdict": "INCOMPLETE", "missing_arms": missing}
    best = max(GATE_NON_HIDDEN, key=lambda a: arms[a]["cider"])
    lead = paired_bootstrap(per[GATE_HIDDEN]["cider"], per[best]["cider"])
    passed = lead["diff"] >= GATE_MARGIN and lead["ci95"][0] > GATE_CI_FLOOR
    return {"verdict": "PASS" if passed else "FAIL", "hidden_arm": GATE_HIDDEN, "hidden_cider": arms[GATE_HIDDEN]["cider"],
            "best_non_hidden_arm": best, "best_non_hidden_cider": arms[best]["cider"], "lead": lead,
            "margin_required": GATE_MARGIN, "ci_floor_required": GATE_CI_FLOOR}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", choices=["caption", "vqa"], default="caption")
    ap.add_argument("--tokenizer", choices=["ptb", "simple"], default="ptb")
    ap.add_argument("--gate", action="store_true", help="apply the registered go/no-go rule")
    ap.add_argument("--compare", nargs=2, action="append", default=[], metavar=("ARM_A", "ARM_B"), help="paired difference A - B")
    ap.add_argument("--out", default=None, help="write the scores as JSON")
    args = ap.parse_args()
    if args.task == "vqa":
        if args.gate:
            ap.error("--gate is the registered rule of the caption task")
        scores = score_vqa(load_runs(args.runs, args.split, args.seed, "vqa"), args.split)
        per, groups, compared = scores["_per_question"], scores["_image"], {"accuracy": "accuracy", "nll_per_answer": "nll"}
        print(f"{args.split}: {scores['questions']} questions about {scores['images']} images")
        print(f"{'arm':34s} {'accuracy':>8s} {'nll/answer':>12s} {'nll/token':>10s} {'distinct':>9s}")
        for arm, s in sorted(scores["arms"].items(), key=lambda kv: -kv[1]["accuracy"]):
            print(f"{arm:34s} {s['accuracy']:8.2f} {s['nll_per_answer']:12.3f} {s['nll_per_token']:10.4f} {s['distinct_answers']:9d}")
    else:
        scores = score_runs(load_runs(args.runs, args.split, args.seed), args.split, args.tokenizer)
        per, groups, compared = scores["_per_image"], None, {"cider": "cider", "nll_per_caption": "nll"}
        print(f"{args.split}: {scores['images']} images, tokenizer {args.tokenizer}")
        print(f"{'arm':34s} {'CIDEr-D':>8s} {'nll/caption':>12s} {'nll/token':>10s} {'distinct':>9s} {'words':>6s}")
        for arm, s in sorted(scores["arms"].items(), key=lambda kv: -kv[1]["cider"]):
            print(f"{arm:34s} {s['cider']:8.2f} {s['nll_per_caption']:12.3f} {s['nll_per_token']:10.4f} {s['distinct_captions']:9d} {s['mean_words']:6.1f}")
    report = {k: v for k, v in scores.items() if not k.startswith("_")}
    report["comparisons"] = {}
    for a, b in args.compare:
        report["comparisons"][f"{a} - {b}"] = {name: paired_bootstrap(per[a][key], per[b][key], groups=groups) for name, key in compared.items()}
        print(f"{a} - {b}: {json.dumps(report['comparisons'][f'{a} - {b}'])}")
    if args.gate:
        report["gate"] = gate_verdict(scores)
        print("gate:", json.dumps(report["gate"], indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()

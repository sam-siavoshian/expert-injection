"""Every number, table and figure of the paper, computed from the stored runs.

    python paper/make_bridge.py --root results/study --instances DIR     # score everything, write the cache, build
    python paper/make_bridge.py --cached                                  # rebuild tables and figures from the cache

Writes ``paper/generated/bridge_data.json`` (the cache), ``bridge_numbers.tex`` (one macro call per number used in
the text), ``bridge_table_*.tex`` and ``paper/figures/bridge_*.pdf``.  A run that does not exist yet prints as
``n/a`` in a table, so the paper always builds and a missing run is visible.

In the text:  \\cid{arm} seed-0 score, \\cmean{arm} and \\csd{arm} over seeds, \\cdiff{A}{B} and \\cci{A}{B} the paired
difference A - B at seed 0 with its 95% interval, \\vq{arm} accuracy on the second task.
"""
from __future__ import annotations

import argparse
import json
import re
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
GEN = os.path.join(HERE, "generated")
FIG = os.path.join(HERE, "figures")
CACHE = os.path.join(GEN, "bridge_data.json")

# name, repository's architecture, classes, parent arm
EXPERTS = [
    ("nsfw", "moderation", "ViT-B/16", 2, "in21k_hidden"),
    ("gender", "pedestrian gender", "BEiT-B/16", 2, "beit22k_hidden"),
    ("aigen", "generated or real", "SigLIP 2 B/16", 2, "siglip2_hidden"),
    ("defect", "surface defects", "ResNet-101", 3, "resnet101_hidden"),
    ("cells", "cervical cells", "ConvNeXt-T", 6, "convnext_hidden"),
    ("emotion", "facial emotion", "ViT-B/16", 7, "in21k_hidden"),
    ("leaf", "rice leaf disease", "DINOv2 B/14", 8, "dinov2_hidden"),
    ("in1k", "ImageNet-1k", "ViT-B/16", 1000, "in21k_hidden"),
]
# The registered parent arm of the leaf expert passes 768 numbers; its head reads 1,536.  The share kept is computed
# against the parent read at the same place (addendum of 14:35 UTC); prediction 10 keeps the registered arm.
SAME_PLACE = {"leaf": "dinov2cat_hidden"}
CORE = ["none", "nsfw_outputs", "nsfw_hidden", "in1k_text", "in1k_outputs", "in1k_hidden"]
WIDTHS = (2, 10, 100)
READ = ("cells", "emotion", "leaf")           # the narrow experts whose logits pass something (six to eight classes)
DRAWS = (0, 1, 2)                             # random choices of classes and of directions (block M adds 1 and 2)
EXAMPLES = 4
EXAMPLE_ARMS = ["none", "nsfw_outputs", "nsfw_hidden", "in1k_text", "in1k_outputs", "in1k_hidden"]
OWN = ("leaf", "emotion", "aigen")           # block O: for each of these experts, a task in its own domain
OWN_NAMES = {"leaf": "rice leaves", "emotion": "faces", "aigen": "generated or real"}
OWN_SHORT = {"leaf": "leaves", "emotion": "faces", "aigen": "gen.\\ or real"}
OBJECT_ARMS = ["none", "nsfw_shuffled", "nsfw_outputs", "nsfw_text", "nsfw_hidden", "untrained_hidden", "in21k_hidden",
               "in1k_text", "in1k_outputs", "in1k_hidden", "nsfw_grid", "clip_hidden"]


def pairs_wanted() -> list[tuple[str, str]]:
    """Every paired difference the paper quotes (A - B); pairs with a missing arm are skipped when computing."""
    p = [("nsfw_hidden", "none"), ("nsfw_hidden", "nsfw_outputs"), ("nsfw_hidden", "nsfw_text"), ("nsfw_hidden", "nsfw_shuffled"),
         ("nsfw_outputs", "none"), ("nsfw_text", "none"), ("nsfw_outputs", "nsfw_shuffled"), ("nsfw_text", "nsfw_shuffled"),
         ("in21k_hidden", "nsfw_hidden"), ("untrained_hidden", "none"), ("in1k_hidden", "in1k_outputs"),
         ("in1k_outputs", "in1k_text"), ("nsfw_grid", "nsfw_hidden"), ("nsfw_hidden@shuffled_at_test", "none"),
         ("nsfw_hidden_pca2", "nsfw_outputs"), ("in1k_hidden", "in21k_hidden"), ("in1k_text_top20", "in1k_text"),
         ("in1k_outputs", "in1k_text_top20"), ("clip_hidden", "in21k_hidden"), ("clip_grid", "clip_hidden"),
         ("pixels_in21k", "in21k_hidden"), ("nsfw_hidden", "pixels_scratch"), ("resnet50_hidden", "resnet50_outputs"),
         ("in1k_outputs", "in1k_hidden_pca100"), ("in1k_outputs", "in1k_outputs_k100")]
    p.append(("in1k_outputs_k100", "in1k_outputs_k10"))            # what width is worth, beside what the kind of direction is
    for k in WIDTHS:
        p += [(f"in1k_hidden_pca{k}", f"in1k_outputs_k{k}"), (f"in1k_outputs_k{k}", f"in1k_hidden_rand{k}"),
              (f"in1k_hidden_pca{k}", f"in1k_hidden_rand{k}")]
    for name, _, _, k, parent in EXPERTS:
        p += [(f"{name}_hidden", f"{name}_outputs"), (f"{name}_outputs", "none"), (f"{name}_outputs", f"{name}_text"),
              (f"{name}_hidden_pca{k}", f"{name}_outputs"), (parent, f"{name}_hidden"), (f"{name}_text", "none"),
              (f"{name}_outputs", f"{name}_hidden_rand{k}")]
        if name in SAME_PLACE:
            p.append((SAME_PLACE[name], f"{name}_hidden"))
    for v in ("linear", "lora", "0.6b", "8b", "lr3e-4", "lr3e-3"):
        p += [(f"nsfw_hidden[{v}]", f"nsfw_outputs[{v}]"), (f"nsfw_hidden[{v}]", f"none[{v}]"),
              (f"in1k_hidden[{v}]", f"in1k_outputs[{v}]"), (f"in1k_outputs[{v}]", f"in1k_text[{v}]"),
              (f"in1k_text[{v}]", f"none[{v}]")]
        p += [(f"{arm}[{v}]", arm) for arm in ("nsfw_hidden", "in1k_hidden", "in1k_outputs", "in1k_text", "none")]
    p += [(arm, f"{arm}[linear]") for arm in ("nsfw_hidden", "in1k_hidden", "in1k_outputs")]      # what one linear map costs
    for n in READ:                                                # block N: narrow experts with a trained reader
        p += [(f"{n}_outputs[lora]", f"{n}_text[lora]"), (f"{n}_text[lora]", "none[lora]"), (f"{n}_text[lora]", f"{n}_text"),
              (f"{n}_outputs[lora]", f"{n}_outputs"),
              (f"{n}_shown[lora]", f"{n}_text[lora]"), (f"{n}_outputs[lora]", f"{n}_shown[lora]")]      # block P
    for layer in (6, 9):
        p.append((f"in21k_hidden_l{layer}", f"nsfw_hidden_l{layer}"))
    return list(dict.fromkeys(p))


def nll_pairs_wanted() -> list[tuple[str, str]]:
    """Every paired difference in the likelihood of the references the paper quotes (A - B, nats per caption)."""
    p = [("none", "nsfw_shuffled"), ("nsfw_shuffled", "nsfw_hidden")]
    p += [("nsfw_shuffled", f"{n}_outputs") for n, *_ in EXPERTS if n != "in1k"]
    p += [(f"in1k_hidden_rand{k}", f"in1k_outputs_k{k}") for k in WIDTHS]
    for n in ("nsfw",) + READ:
        p.append((f"{n}_text", "none"))
    for n in READ:
        p += [("none[lora]", f"{n}_text[lora]"), (f"{n}_text[lora]", f"{n}_outputs[lora]"), (f"{n}_text[lora]", f"{n}_shown[lora]"),
              (f"{n}_shown[lora]", f"{n}_outputs[lora]")]
    return list(dict.fromkeys(p))


def one_mark(found: dict) -> dict:
    """Runs with adapters are stored as ``<arm>_lora`` under ``runs_lora``: one mark is enough."""
    return {(label.replace("_lora[lora]", "[lora]"), seed): run for (label, seed), run in found.items()}


def named_rates(found: dict, instances: str) -> dict:
    """Per arm (seed 0, main settings) and object category: of the test images that have the category, the share
    whose caption names it."""
    from study import analyze
    from study.coco import load_split
    runs = {label: run for (label, seed), run in found.items() if seed == 0 and "[" not in label and "@" not in label}
    keys = sorted(next(iter(runs.values()))["gens"], key=int)
    by_id = {str(im.cocoid): im for im in load_split("test")}
    objects = analyze.load_objects(instances, [by_id[k] for k in keys])
    present = [objects[k] for k in keys]
    rates = {a: analyze.named_by_category([r["gens"][k] for k in keys], present) for a, r in runs.items()
             if sorted(r["gens"], key=int) == keys}
    return {"categories": sorted(analyze.CATEGORIES),
            "arms": {a: [None if v != v else v for v in row] for a, row in rates.items()}}


def own_pairs(name: str) -> list[tuple[str, str]]:
    """Every paired difference of block O the paper quotes for a domain (A - B, accuracy in points)."""
    from study import domain
    a, e = domain.arms(name), domain.DOMAINS[name].expert
    parent, rand = a["parent"][0], a["vector"][2]
    return [(f"{e}_outputs", parent), (parent, f"{e}_outputs"), (f"{e}_outputs", rand), (f"{e}_text", "none"),
            (f"{e}_outputs", "none"), (f"{e}_hidden", f"{e}_outputs"), (f"{e}_hidden", parent), (parent, f"{e}_hidden"),
            (f"{e}_outputs", "clip_hidden"), ("clip_hidden", f"{e}_outputs"), (f"{e}_shuffled", "none"),
            (f"{e}_outputs", f"{e}_text"), (f"{e}_outputs[lora]", f"{e}_text[lora]"), (f"{e}_text[lora]", "none[lora]"),
            (f"{e}_outputs[lora]", "none[lora]"), (f"{e}_text[lora]", f"{e}_text"), (f"{e}_outputs[lora]", f"{e}_outputs"),
            (f"{e}_shown", f"{e}_text"), (f"{e}_text", f"{e}_shown"), (f"{e}_outputs", f"{e}_shown"),     # block P
            (f"{e}_text_logits", f"{e}_text"), (f"{e}_outputs", f"{e}_text_logits"),                      # block Q
            (f"{e}_text_logits", f"{e}_outputs")]


def compute_own(root: str) -> dict:
    """Block O: per domain, accuracy of every run, paired differences at seed 0, the read-outs committed before the
    runs, and what the arm with no input answers."""
    from collections import Counter
    from study import domain, report

    with open(os.path.join(os.path.dirname(HERE), "study", "REGISTERED_own_predictions.json")) as f:
        registered = json.load(f)["domains"]
    out = {}
    for name in OWN:
        found = one_mark({**report.collect(root, "test", "domain", jobs=f"bridge-s3-o-{name}"),
                          **report.collect(root, "test", "domain", jobs=f"bridge-s3-q-{name}")})      # block Q's jobs
        if not found:
            continue
        rows, per, groups = report.table(found, "test", "domain", "ptb")
        zero = {k: v for k, v in found.items() if k[1] == 0}
        comparisons = {}
        for a, b in own_pairs(name):
            if (a, 0) in zero and (b, 0) in zero:
                one = report.compare(per, groups, zero, a, b)["by_seed"]["0"]
                comparisons[f"{a} - {b}"] = {"diff": one["diff"], "ci95": one["ci95"]}
        said = {a: Counter(g["answer"].strip().lower() for g in zero[(a, 0)]["gens"]).most_common(3)
                for a in ("none", f"{domain.DOMAINS[name].expert}_text") if (a, 0) in zero}
        held = os.path.join(root, f"own_sentences_{name}.json")       # python -m study.domain --sentences
        if os.path.exists(held):
            with open(held) as f:
                sentence = json.load(f)
        else:
            sentence = None
        read = os.path.join(root, f"bridge-readout-{name}", "readout", f"softmax_{name}.json")   # study.domain --softmax
        if os.path.exists(read):
            with open(read) as f:
                softmax = json.load(f)
        else:
            softmax = None
        out[name] = {"rows": rows, "comparisons": comparisons, "registered": registered[name], "arms": domain.arms(name),
                     "sentence": sentence, "softmax": softmax,
                     "expert": domain.DOMAINS[name].expert, "said": said,
                     "questions": len(next(iter(zero.values()))["gens"]) if zero else 0}
    return out


def compute(root: str, instances: str | None) -> dict:
    from study import analyze, report
    from study.score import load_runs

    data: dict = {"caption": {}, "vqa": {}, "objects": {}, "lineage": {}}
    for task in ("caption", "vqa"):
        found = one_mark(report.collect(root, "test", task))
        if not found:
            continue
        rows, per, groups = report.table(found, "test", task, "ptb")
        comparisons = {}
        for a, b in pairs_wanted():
            if any((a, 0) == key for key in found) and any((b, 0) == key for key in found):
                one = report.compare(per, groups, {k: v for k, v in found.items() if k[1] == 0}, a, b)["by_seed"]["0"]
                comparisons[f"{a} - {b}"] = {"diff": one["diff"], "ci95": one["ci95"]}
        data[task] = {"rows": rows, "comparisons": comparisons}
        if task == "caption":                                    # the registered second measure, paired over images
            from study.score import paired_bootstrap
            by_image = lambda r: r["result"]["eval"][r.get("eval_key", "test")]["nll_per_caption_by_image"]
            data[task]["nll_comparisons"] = {
                f"{a} - {b}": paired_bootstrap(by_image(found[(a, 0)]), by_image(found[(b, 0)]))
                for a, b in nll_pairs_wanted() if (a, 0) in found and (b, 0) in found}
        if task == "caption" and instances:
            data["named"] = named_rates(found, instances)
    found = one_mark(report.collect(root, "val", "caption"))           # the validation images choose a learning rate
    if found:
        data["caption_val"] = {"rows": report.table(found, "val", "caption", "ptb")[0]}
    if instances:
        runs = {}
        for job in sorted(os.listdir(root)):
            path = os.path.join(root, job, "runs")
            if os.path.isdir(path):
                runs.update({a: r for a, r in load_runs(path, "test", 0).items() if a in OBJECT_ARMS})
        if runs:
            keys = sorted(next(iter(runs.values()))["gens"], key=int)[:EXAMPLES]      # the first test images by id
            data["examples"] = {"images": keys, "captions": {a: [r["gens"][k] for k in keys] for a, r in runs.items()}}
            from study.coco import load_split
            first = {str(im.cocoid): im.captions[0] for im in load_split("test")}
            data["examples"]["captions"]["a human reference"] = [first[k] for k in keys]
            scores = analyze.analyze_runs(runs, "test", instances, draws=1000)
            data["objects"] = {arm: {**v["objects"], **{f"cap_{k}": x for k, x in v["captions"].items()}}
                               for arm, v in scores["arms"].items()}
            data["objects_images"] = scores["images"]
    for key, path in (("probe", os.path.join(root, "probe.json")),
                      ("probe_registered", os.path.join(os.path.dirname(HERE), "study", "REGISTERED_probe_predictions.json"))):
        if os.path.exists(path):
            with open(path) as f:
                data[key] = json.load(f)
    data["own"] = compute_own(root)
    data["parameters"], data["arm_jobs"] = {}, {}
    for folder, _, files in os.walk(root):
        if "result.json" in files and os.path.basename(os.path.dirname(folder)) in ("runs", "runs_lora"):
            with open(os.path.join(folder, "result.json")) as f:
                r = json.load(f)
            if r.get("seed") == 0 and r.get("trained_parameters") and r.get("task", "caption") == "caption" \
                    and "_vqa" not in os.path.basename(folder):
                data["parameters"][r["arm"]] = r["trained_parameters"]
                data["arm_jobs"].setdefault(r["arm"], []).append(os.path.relpath(folder, root).split(os.sep)[0])
    times = os.path.join(root, "job_times.json")                  # when each training job was created and ended (UTC)
    if os.path.exists(times):
        with open(times) as f:
            data["job_times"] = json.load(f)
    lineage = os.path.join(root, "lineage.json")
    if os.path.exists(lineage):
        with open(lineage) as f:
            data["lineage"] = json.load(f)
    return data


# ---------------------------------------------------------------------------------------------------------------
class Data:
    def __init__(self, data: dict):
        self.d = data

    def row(self, arm: str, task: str = "caption") -> dict | None:
        return self.d.get(task, {}).get("rows", {}).get(arm)

    def sc(self, arm: str, task: str = "caption") -> float | None:
        """The seed-0 score (every arm has seed 0)."""
        r = self.row(arm, task)
        return None if r is None or 0 not in r["seeds"] else r["by_seed"][r["seeds"].index(0)]

    def mean_sd(self, arm: str) -> tuple[float, float | None, int] | None:
        r = self.row(arm)
        return None if r is None else (r["mean"], r["sd"], len(r["seeds"]))

    def cmp(self, a: str, b: str, task: str = "caption") -> dict | None:
        return self.d.get(task, {}).get("comparisons", {}).get(f"{a} - {b}")

    def own(self, name: str, arm: str) -> float | None:
        """Block O: seed-0 accuracy of an arm on the task of a domain."""
        r = self.d.get("own", {}).get(name, {}).get("rows", {}).get(arm)
        return None if r is None or 0 not in r["seeds"] else r["by_seed"][r["seeds"].index(0)]

    def own_cmp(self, name: str, a: str, b: str) -> dict | None:
        return self.d.get("own", {}).get(name, {}).get("comparisons", {}).get(f"{a} - {b}")

    def own_points(self) -> list[tuple[str, str, float, float]]:
        """Block O: (domain, arm, read-out committed before the runs, bridge accuracy) for every scored vector arm."""
        out = []
        for name, o in self.d.get("own", {}).items():
            for a, predicted in o["registered"]["predicted_accuracy"].items():
                if self.own(name, a) is not None:
                    out.append((name, a, predicted, self.own(name, a)))
        return out


def probe_points(D: "Data") -> dict | None:
    """Calibration arms (name, probe, measured) and arms predicted before they were scored (name, probe, predicted,
    measured), from the committed prediction file."""
    reg, probe = D.d.get("probe_registered"), D.d.get("probe", {}).get("arms", {})
    if not reg or not probe:
        return None
    calibration = [(k, 100 * probe[k]["test_map"], D.sc(k)) for k in reg["calibrated_on"]]
    is_draw = lambda k: k.rsplit("_d", 1)[-1] in ("1", "2")        # block M, predicted after the review
    scored = [(k, 100 * probe[k]["test_map"], v, D.sc(k)) for k, v in reg["predictions"].items() if D.sc(k) is not None]
    prospective = [x for x in scored if not is_draw(x[0])]
    later = set(reg.get("added_with_the_same_curve", []))          # predicted from the frozen curve after the first file
    first = [k for k in reg["predictions"] if k not in later]
    return {"calibration": calibration, "prospective": prospective, "coef": reg["coefficients_high_to_low"],
            "loo": reg["leave_one_out_mean_abs_error"],
            "pending": sum(not is_draw(k) for k in reg["predictions"]) - len(prospective),
            "first": [x for x in prospective if x[0] not in later], "first_pending": sum(D.sc(k) is None for k in first),
            "later": [x for x in prospective if x[0] in later],
            "draws": [x for x in scored if is_draw(x[0])], "draws_registered": sum(is_draw(k) for k in reg["predictions"])}


def draw_cells(D: "Data") -> dict:
    """Block M: for each arm with a random choice, its scores over the draws that have finished."""
    from study.arms import DRAWN
    out = {}
    for a in DRAWN:
        got = [D.sc(a if d == 0 else f"{a}_d{d}") for d in DRAWS]
        out[a] = [g for g in got if g is not None]
    return out


def width_only(D: "Data", pr: dict) -> tuple[float, float] | None:
    """A predictor that knows only how many values an interface passes: a line in log width fitted on the
    calibration arms, scored on the arms the probe predicted (mean absolute error, rank correlation)."""
    import numpy as np
    probe = D.d.get("probe", {}).get("arms", {})
    width = lambda k: np.log(probe[k]["width"])
    fit = np.polyfit([width(k) for k, _, _ in pr["calibration"]], [g for _, _, g in pr["calibration"]], 1)
    points = [(k, 0.0, float(np.polyval(fit, width(k))), g) for k, _, _, g in pr["prospective"]]
    if len(points) < 3:
        return None
    err, rho = probe_error(points)
    return float(err.mean()), rho


PROBE_COMMITTED = "2026-12-25T13:26:49Z"     # commit 779b030: the probe's first prediction file
FLOOR = 12.0            # CIDEr-D at or below this is about what the bridge writes with no input
ENOUGH_IMAGES = 50      # a category enters the per-category analysis if at least this many test images have it


def named_stats(D: "Data") -> dict | None:
    """Does the bridge name what a linear probe finds?  Per category, over arms: rank correlation between the probe's
    average precision for the category and the rate at which captions name it when it is present.  Per expert, over
    categories: rank correlation between what the probe lost against the parent and what the captions lost.  Over
    all arms and categories at once, after taking out each arm's average and each category's average: the same."""
    from scipy.stats import spearmanr
    import numpy as np
    probe, named = D.d.get("probe", {}), D.d.get("named", {}).get("arms", {})
    counts = probe.get("test_images_with_category")
    arms = sorted(a for a in named if "test_ap" in probe.get("arms", {}).get(a, {}))
    if not counts or len(arms) < 5:
        return None
    cats = [j for j, n in enumerate(counts) if n >= ENOUGH_IMAGES]
    ap = np.array([[probe["arms"][a]["test_ap"][j] for j in cats] for a in arms])
    said = np.array([[named[a][j] for j in cats] for a in arms], dtype=np.float64)
    over_arms = [float(spearmanr(ap[:, j], said[:, j]).statistic) for j in range(len(cats)) if said[:, j].std() > 0]
    pairs = {}
    for n, _, _, _, parent in EXPERTS:
        e, p = f"{n}_hidden", SAME_PLACE.get(n, parent)
        if e in arms and p in arms:
            i, k = arms.index(e), arms.index(p)
            pairs[n] = float(spearmanr(ap[k] - ap[i], said[k] - said[i]).statistic)
    centred = lambda m: m - m.mean(0, keepdims=True) - m.mean(1, keepdims=True) + m.mean()     # without arm and category averages
    left = float(spearmanr(centred(ap).ravel(), centred(said).ravel()).statistic)
    return {"arms": len(arms), "categories": len(cats), "over_arms": over_arms, "pairs": pairs, "centred": left}


def probe_error(points: list) -> tuple:
    """Absolute errors and the rank correlation between predicted and measured scores."""
    import numpy as np
    rank = lambda v: np.argsort(np.argsort(v)).astype(float)
    err = np.array([abs(p - g) for _, _, p, g in points])
    return err, float(np.corrcoef(rank([p for _, _, p, _ in points]), rank([g for _, _, _, g in points]))[0, 1])


def f1(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1f}"


def minus(x: float) -> str:
    """One decimal with a typeset minus sign."""
    return f"{x:.1f}".replace("-", "$-$")


def signed(x: float | None) -> str:
    return "n/a" if x is None else f"{x:+.1f}".replace("-", "$-$").replace("+", "$+$")


def tex(label: str) -> str:
    return label.replace("_", r"\_")


def arm(label: str) -> str:
    return r"\texttt{" + tex(label) + "}"


def write(name: str, body: str) -> None:
    with open(os.path.join(GEN, name), "w") as f:
        f.write(body)


def tabular(spec: str, head: list[str], rows: list[list[str] | None]) -> str:
    out = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
    out += [r"\midrule" if r is None else " & ".join(r) + r" \\" for r in rows]
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}", ""])


def numbers(D: Data) -> str:
    """Macros by name lookup, so the text never holds a typed number from a run."""
    lines = [r"\makeatletter",
             r"\newcommand{\br@get}[2]{\ifcsname br@#1@\detokenize{#2}\endcsname\csname br@#1@\detokenize{#2}\endcsname\else\textbf{n/a}\fi}",
             r"\newcommand{\cid}[1]{\br@get{sc}{#1}}", r"\newcommand{\cmean}[1]{\br@get{mean}{#1}}",
             r"\newcommand{\csd}[1]{\br@get{sd}{#1}}", r"\newcommand{\vq}[1]{\br@get{vq}{#1}}",
             r"\newcommand{\cdiff}[2]{\br@get{diff}{#1 - #2}}", r"\newcommand{\cci}[2]{\br@get{ci}{#1 - #2}}",
             r"\newcommand{\vqdiff}[2]{\br@get{vqdiff}{#1 - #2}}", r"\newcommand{\vqci}[2]{\br@get{vqci}{#1 - #2}}",
             r"\newcommand{\obj}[2]{\br@get{obj#1}{#2}}", r"\newcommand{\fact}[1]{\br@get{fact}{#1}}",
             r"\newcommand{\nll}[1]{\br@get{nll}{#1}}", r"\newcommand{\ndiff}[2]{\br@get{ndiff}{#1 - #2}}",
             r"\newcommand{\nci}[2]{\br@get{nci}{#1 - #2}}",
             r"\newcommand{\own}[2]{\br@get{own}{#1:#2}}", r"\newcommand{\ownread}[2]{\br@get{ownread}{#1:#2}}",
             r"\newcommand{\ownmean}[2]{\br@get{ownmean}{#1:#2}}", r"\newcommand{\ownsd}[2]{\br@get{ownsd}{#1:#2}}",
             r"\newcommand{\owndiff}[3]{\br@get{owndiff}{#1:#2 - #3}}", r"\newcommand{\ownci}[3]{\br@get{ownci}{#1:#2 - #3}}"]

    def put(kind: str, key: str, value: str) -> None:
        lines.append(rf"\expandafter\def\csname br@{kind}@\detokenize{{{key}}}\endcsname{{{value}}}")

    for label, r in sorted(D.d.get("caption", {}).get("rows", {}).items()):
        if 0 in r["seeds"]:
            put("sc", label, f1(D.sc(label)))
        put("mean", label, f1(r["mean"]))
        if r["sd"] is not None:
            put("sd", label, f"{r['sd']:.2f}")
    for key, c in sorted(D.d.get("caption", {}).get("comparisons", {}).items()):
        put("diff", key, minus(c["diff"]))
        put("ci", key, f"{minus(c['ci95'][0])} to {minus(c['ci95'][1])}")
    two = lambda x: f"{x:.2f}".replace("-", "$-$")
    for label, r in sorted(D.d.get("caption", {}).get("rows", {}).items()):
        if r.get("nll_per_caption") is not None and 0 in r["seeds"]:
            put("nll", label, two(r["nll_per_caption"]))
    for key, c in sorted(D.d.get("caption", {}).get("nll_comparisons", {}).items()):
        put("ndiff", key, two(c["diff"]))
        put("nci", key, f"{two(c['ci95'][0])} to {two(c['ci95'][1])}")
    for label, r in sorted(D.d.get("vqa", {}).get("rows", {}).items()):
        put("vq", label, f1(D.sc(label, "vqa")))
    for key, c in sorted(D.d.get("vqa", {}).get("comparisons", {}).items()):
        put("vqdiff", key, minus(c["diff"]))
        put("vqci", key, f"{minus(c['ci95'][0])} to {minus(c['ci95'][1])}")
    for label, o in sorted(D.d.get("objects", {}).items()):
        for short, name in (("P", "precision"), ("R", "recall"), ("F", "f1")):
            if o.get(name) is not None:
                put(f"obj{short}", label, f1(100 * o[name]))
    for name, o in sorted(D.d.get("own", {}).items()):                # block O
        for label, r in sorted(o["rows"].items()):
            if 0 in r["seeds"]:
                put("own", f"{name}:{label}", f1(D.own(name, label)))
            if len(r["seeds"]) >= 3:
                put("ownmean", f"{name}:{label}", f1(r["mean"]))
                put("ownsd", f"{name}:{label}", f"{r['sd']:.2f}")
        for label, v in sorted(o["registered"]["predicted_accuracy"].items()):
            put("ownread", f"{name}:{label}", f1(v))
        for key, c in sorted(o["comparisons"].items()):
            put("owndiff", f"{name}:{key}", minus(c["diff"]))
            put("ownci", f"{name}:{key}", f"{minus(c['ci95'][0])} to {minus(c['ci95'][1])}")
        reg = o["registered"]
        put("fact", f"own_majority_{name}", f1(reg["majority_class_share_test"]))
        for split, n in reg["images"].items():
            put("fact", f"own_{split}_{name}", f"{n:,}".replace(",", "{,}"))
        put("fact", f"own_images_{name}", f"{sum(reg['images'].values()):,}".replace(",", "{,}"))
        if o.get("sentence"):                                          # what the rounded sentence can hold
            put("fact", f"own_sentences_{name}", f"{o['sentence']['distinct_test_sentences']:,}".replace(",", "{,}"))
            put("fact", f"own_table_{name}", f1(o["sentence"]["table_accuracy"]))
            put("fact", f"own_seen_{name}", f"{o['sentence']['test_sentences_seen']:.0f}")
        sds = [r["sd"] for a, r in o["rows"].items() if len(r["seeds"]) >= 3 and "@" not in a]
        if sds:
            put("fact", f"own_sd_max_{name}", f1(max(sds)))
    op = D.own_points()
    if len(op) >= 3:
        from scipy.stats import spearmanr
        import numpy as _np
        errs = _np.array([abs(p - g) for _, _, p, g in op])
        put("fact", "own_arms", str(len(op)))
        put("fact", "own_mae", f1(float(errs.mean())))
        put("fact", "own_max", f1(float(errs.max())))
        worst = op[int(errs.argmax())]
        put("fact", "own_worst", tex(worst[1]) + " on " + OWN_NAMES[worst[0]])
        put("fact", "own_rho", f"{spearmanr([p for *_, p, _ in op], [g for *_, g in op]).statistic:.2f}".replace("-", "$-$"))
        put("fact", "own_under", str(sum(g < p for _, _, p, g in op)))
        put("fact", "own_bias", signed(float(_np.mean([g - p for _, _, p, g in op]))))
    with open(os.path.join(os.path.dirname(HERE), "study", "REGISTERED_shown_predictions.json")) as f:
        shown = json.load(f)                                # block P: read-outs committed before its bridges
    for name, o in D.d.get("own", {}).items():                # the read-out before block Q: where the label is lost
        for form, v in ((o.get("softmax") or {}).get("forms") or {}).items():
            put("fact", f"softmax_read_{name}_{form}", f1(v["test_accuracy"]))
    for name, arms_ in shown["own"].items():
        for label, v in arms_.items():
            put("fact", f"readout_mlp_{name}_{label}", f1(v["mlp_test_accuracy"]))
            put("fact", f"readout_ridge_{name}_{label}", f1(v["ridge_test_accuracy"]))
    for label, v in shown["caption"].items():
        put("fact", f"probe_predicted_{label}", f1(v["predicted_cider"]))
        put("fact", f"probe_map_{label}", f1(v["probe_map"]))
    errs_ = [abs(v["predicted_cider"] - D.sc(f"{label}[lora]")) for label, v in shown["caption"].items() if D.sc(f"{label}[lora]") is not None]
    if len(errs_) == len(shown["caption"]):
        put("fact", "shown_probe_mae", f1(sum(errs_) / len(errs_)))
    own_runs = sum(len(r["seeds"]) for o in D.d.get("own", {}).values() for k, r in o["rows"].items() if "@" not in k)
    if own_runs:
        put("fact", "own_runs", str(own_runs))
    rows = D.d.get("caption", {}).get("rows", {})
    put("fact", "runs", str(sum(len(r["seeds"]) for k, r in rows.items() if "@" not in k) + own_runs
                            + sum(len(r["seeds"]) for k, r in D.d.get("vqa", {}).get("rows", {}).items() if "@" not in k)))
    gaps = [abs(c["diff"]) for k in WIDTHS if (c := D.cmp(f"in1k_outputs_k{k}", f"in1k_hidden_rand{k}"))]
    if gaps:
        put("fact", "logit_rand_max", f1(max(gaps)))
    same = D.d.get("objects", {}).get("none", {}).get("cap_most_frequent_fraction")
    if same is not None:
        put("fact", "none_same_caption", f"{100 * same:.1f}")
    import numpy as np
    pr = probe_points(D)
    if pr:
        put("fact", "probe_calibration_arms", str(len(pr["calibration"])))
        put("fact", "probe_loo", f1(pr["loo"]))
        new = pr["prospective"]
        put("fact", "probe_new_arms", str(len(new)))
        put("fact", "probe_pending_arms", str(pr["pending"]))
        put("fact", "probe_first_arms", str(len(pr["first"]) + pr["first_pending"]))
        put("fact", "probe_later_arms", str(len(pr["later"])))
        if len(pr["first"]) >= 3 and pr["first_pending"] == 0:
            first_err, first_rho = probe_error(pr["first"])
            put("fact", "probe_first_mae", f1(float(first_err.mean())))
            put("fact", "probe_first_rho", f"{first_rho:.2f}")
        if len(new) >= 3:
            err = np.array([abs(pred - got) for _, _, pred, got in new])
            rank = lambda v: np.argsort(np.argsort(v)).astype(float)
            put("fact", "probe_new_mae", f1(float(err.mean())))
            put("fact", "probe_new_max", f1(float(err.max())))
            put("fact", "probe_new_worst", tex(new[int(err.argmax())][0]))
            put("fact", "probe_new_rho", f"{np.corrcoef(rank([p for _, _, p, _ in new]), rank([g for _, _, _, g in new]))[0, 1]:.2f}")
        top = [got - pred for _, _, pred, got in new if round(got, 1) >= 100]             # beyond the range the curve was fitted on
        rest = [abs(got - pred) for _, _, pred, got in new if round(got, 1) < 100]
        if top and rest:
            put("fact", "probe_top_count", str(len(top)))
            put("fact", "probe_top_min", f1(min(top)))
            put("fact", "probe_top_max", f1(max(top)))
            put("fact", "probe_rest_mae", f1(float(np.mean(rest))))
        from study.arms import ARMS
        nets = {ARMS[k].vector[0].replace("dinov2cat", "dinov2") for k, *_ in pr["calibration"] + new if k in ARMS and ARMS[k].vector}
        put("fact", "probe_networks", str(len(nets)))
        allp = [(m, got) for _, m, got in pr["calibration"]] + [(m, got) for _, m, _, got in new]
        put("fact", "probe_all_rho", f"{np.corrcoef(rank([a for a, _ in allp]), rank([b for _, b in allp]))[0, 1]:.2f}"
            if len(new) >= 3 else "n/a")
        times, jobs = D.d.get("job_times"), D.d.get("arm_jobs", {})
        if times and pr["first_pending"] == 0:              # whose job had been created when the predictions were committed
            started = sum(any(times.get(j, {}).get("created_utc", "9") < PROBE_COMMITTED for j in jobs.get(k, []))
                          for k, *_ in pr["first"])
            put("fact", "probe_running_arms", str(started))
            put("fact", "probe_waiting_arms", str(len(pr["first"]) - started))
        wo = width_only(D, pr)
        if wo:
            put("fact", "width_only_mae", f1(wo[0]))
            put("fact", "width_only_rho", f"{wo[1]:.2f}")
        above = [abs(got - pred) for _, _, pred, got in new if got > FLOOR]
        if above:
            put("fact", "probe_above_count", str(len(above)))
            put("fact", "probe_above_mae", f1(float(np.mean(above))))
            put("fact", "probe_floor_count", str(len(new) - len(above)))
        depth = [abs(got - pred) for k, _, pred, got in new if k.endswith(("_l6", "_l9"))]
        if depth:
            put("fact", "probe_depth_count", str(len(depth)))
            put("fact", "probe_depth_mae", f1(float(np.mean(depth))))
        if pr["draws"]:
            derr, _ = probe_error(pr["draws"])
            put("fact", "probe_draws_arms", str(len(derr)))
            put("fact", "probe_draws_mae", f1(float(derr.mean())))
            put("fact", "probe_draws_max", f1(float(derr.max())))
        full = {k: D.sc(k) for k, v in D.d.get("probe", {}).get("arms", {}).items() if v["width"] == 768 and D.sc(k) is not None}
        if full:                                            # the same number of values, very different scores
            put("fact", "same_width_count", str(sum(not k.startswith("untrained") for k in full)))     # trained networks
            put("fact", "same_width_min", f1(min(full.values())))
            put("fact", "same_width_max", f1(max(full.values())))
        vq = [(100 * v["test_map"], D.sc(k, "vqa")) for k, v in D.d.get("probe", {}).get("arms", {}).items() if D.sc(k, "vqa") is not None]
        if len(vq) >= 4:
            from scipy.stats import spearmanr
            put("fact", "vqa_probe_arms", str(len(vq)))
            put("fact", "vqa_probe_rho", f"{spearmanr([a for a, _ in vq], [b for _, b in vq]).statistic:.2f}")
        maps = lambda a: [100 * arms_p[x]["test_map"] for d in DRAWS if (x := a if d == 0 else f"{a}_d{d}") in arms_p]
        arms_p = D.d.get("probe", {}).get("arms", {})
        for k in (10, 100):                                 # does the probe order logits and random directions as the bridge does?
            lo, ra = maps(f"in1k_outputs_k{k}"), maps(f"in1k_hidden_rand{k}")
            if len(lo) == len(ra) == len(DRAWS):
                put("fact", f"probe_map_logits_k{k}", f1(float(np.mean(lo))))
                put("fact", f"probe_map_random_k{k}", f1(float(np.mean(ra))))
        pca = [got - pred for k, _, pred, got in new if "_pca" in k and got > FLOOR]
        if pca:                                             # signed: positive when the bridge scores above the prediction
            put("fact", "probe_pca_count", str(len(pca)))
            put("fact", "probe_pca_under", str(sum(e > 0 for e in pca)))
            put("fact", "probe_pca_bias", signed(float(np.mean(pca))))
        trained = {k: v for k, v in full.items() if not k.startswith("untrained")}
        if trained:
            put("fact", "same_width_trained_min", f1(min(trained.values())))
    cells = draw_cells(D)
    nll_of = lambda a: (D.row(a) or {}).get("nll_per_caption")
    for k in (10, 100):                                     # likelihood over the three draws: random minus logits, in nats
        lo = [nll_of(a if d == 0 else f"{a}_d{d}") for d in DRAWS for a in (f"in1k_outputs_k{k}",)]
        ra = [nll_of(a if d == 0 else f"{a}_d{d}") for d in DRAWS for a in (f"in1k_hidden_rand{k}",)]
        if None not in lo + ra:
            put("fact", f"nll_draw_gap_k{k}", f"{np.mean(ra) - np.mean(lo):.2f}".replace("-", "$-$"))
    sds = []
    for a, got in cells.items():
        if len(got) == len(DRAWS):
            put("fact", f"draw_mean_{a}", f1(float(np.mean(got))))
            put("fact", f"draw_sd_{a}", f1(float(np.std(got, ddof=1))))
            put("fact", f"draw_low_{a}", f1(min(got)))
            put("fact", f"draw_high_{a}", f1(max(got)))
            sds.append(float(np.std(got, ddof=1)))
    if len(sds) == len(cells):
        put("fact", "draw_sd_max", f1(max(sds)))
        sd_of = dict(zip(cells, sds))
        put("fact", "draw_sd_wide_max", f1(max(v for a, v in sd_of.items() if a.startswith("in1k"))))
        put("fact", "draw_sd_narrow_max", f1(max(v for a, v in sd_of.items() if not a.startswith("in1k"))))
        gaps = [np.mean(cells[f"in1k_outputs_k{k}"]) - np.mean(cells[f"in1k_hidden_rand{k}"]) for k in (10, 100)]
        gaps += [D.sc(f"{n}_outputs") - np.mean(cells[f"{n}_hidden_rand{k}"]) for n, k in NARROW if n in READ]
        put("fact", "draw_gap_low", signed(min(gaps)))
        put("fact", "draw_gap_high", signed(max(gaps)))
        for k in (10, 100):
            put("fact", f"draw_gap_k{k}", signed(np.mean(cells[f"in1k_outputs_k{k}"]) - np.mean(cells[f"in1k_hidden_rand{k}"])))
        for n, k in NARROW:
            if n in READ:
                put("fact", f"draw_gap_{n}", signed(D.sc(f"{n}_outputs") - np.mean(cells[f"{n}_hidden_rand{k}"])))
    floor = D.sc("none[lora]")
    share = [100 * (D.sc(f"{n}_text[lora]") - floor) / (D.sc(f"{n}_outputs[lora]") - floor) for n in READ
             if floor is not None and D.sc(f"{n}_text[lora]") is not None and D.sc(f"{n}_outputs[lora]") is not None]
    if len(share) == len(READ):                           # of what the vector passes above no input, with adapters
        put("fact", "read_share_min", f"{min(share):.0f}")
        put("fact", "read_share_max", f"{max(share):.0f}")
    par = D.d.get("parameters", {})
    wide = [par[f"{n}_outputs_lora"] for n in READ if f"{n}_outputs_lora" in par]
    if len(wide) == len(READ):                            # a vector arm with adapters trains the projection as well
        put("fact", "params_lora_vector", f"{max(wide) / 1e6:.1f}")
    for key, label in (("text", "in1k_text"), ("vector", "in1k_hidden"), ("grid", "nsfw_grid"), ("lora", "in1k_text_lora")):
        if label in par:
            put("fact", f"params_{key}", f"{par[label]:,}".replace(",", "{,}"))
    for name, t in sorted(D.d.get("probe", {}).get("text_arms", {}).items()):       # what a text arm's prompt can tell apart
        put("fact", f"sentences_{name}", f"{t['distinct_sentences']:,}".replace(",", "{,}"))
    ns = named_stats(D)
    if ns:
        import numpy as np
        put("fact", "named_arms", str(ns["arms"]))
        put("fact", "named_categories", str(ns["categories"]))
        put("fact", "named_rho_median", f"{np.median(ns['over_arms']):.2f}")
        put("fact", "named_rho_low", f"{np.percentile(ns['over_arms'], 25):.2f}")
        put("fact", "named_rho_high", f"{np.percentile(ns['over_arms'], 75):.2f}")
        put("fact", "named_rho_positive", str(sum(v > 0 for v in ns["over_arms"])))
        put("fact", "named_rho_counted", str(len(ns["over_arms"])))
        put("fact", "named_rho_centred", f"{ns['centred']:.2f}")
        for n, v in ns["pairs"].items():
            put("fact", f"named_pair_{n}", f"{v:.2f}")
        rest = sorted(ns["pairs"].values())[:-3]             # the experts other than the three with the highest
        if rest:
            put("fact", "named_pair_low", f"{rest[0]:.2f}")
            put("fact", "named_pair_high", f"{rest[-1]:.2f}")
    verdicts = [v for _, _, v, _ in predictions(D)]
    put("fact", "pred_parts", str(len(verdicts)))
    put("fact", "pred_count", str(len({re.match(r"\d+", n).group() for n, *_ in predictions(D)})))
    put("fact", "pred_held", str(sum(v is True for v in verdicts)))
    put("fact", "pred_failed", str(sum(v is False for v in verdicts)))
    put("fact", "pred_open", str(sum(v is None for v in verdicts)))
    put("fact", "pred_failed_count", str(len({re.match(r"\d+", n).group() for n, _, v, _ in predictions(D) if v is False})))
    ok, shown = tuned_order(D)
    if ok is not None:                                    # how many arms chose the highest rate of the three
        put("fact", "lr_arms", str(shown.count(" 1e-3") + shown.count(" 3e-4") + shown.count(" 3e-3")))
        put("fact", "lr_edge", str(shown.count(" 3e-3")))
    kept = [(n, D.sc(f"{n}_hidden"), D.sc(SAME_PLACE.get(n, p))) for n, _, _, _, p in EXPERTS]
    for n, h, p in kept:
        if h is not None and p is not None:
            put("fact", f"kept_{n}", f"{100 * h / p:.0f}")
            put("fact", f"lost_{n}", f1(p - h))
    rand = [abs(D.sc(f"{n}_outputs") - D.sc(f"{n}_hidden_rand{k}")) for n, k in NARROW
            if D.sc(f"{n}_outputs") is not None and D.sc(f"{n}_hidden_rand{k}") is not None]
    pca = [D.sc(f"{n}_hidden_pca{k}") - D.sc(f"{n}_outputs") for n, k in NARROW
           if D.sc(f"{n}_outputs") is not None and D.sc(f"{n}_hidden_pca{k}") is not None]
    if rand:
        put("fact", "narrow_rand_max", f1(max(rand)))
        put("fact", "narrow_rand_count", str(len(rand)))
    if pca:
        put("fact", "narrow_pca_min", f1(min(pca)))
        put("fact", "narrow_pca_max", f1(max(pca)))
    moved = {key.split("<-")[0]: v["relative_distance"] for key, v in D.d.get("lineage", {}).items()}
    both = [(moved[n], h / p) for n, h, p in kept if h is not None and p is not None and moved.get(n) is not None]
    if len(both) >= 5:                                  # do the experts whose weights moved further keep less?
        from scipy.stats import spearmanr
        put("fact", "moved_kept_rho", f"{spearmanr([a for a, _ in both], [b for _, b in both]).statistic:.2f}".replace("-", "$-$"))
        put("fact", "moved_kept_count", str(len(both)))
    hidden = [h for _, h, _ in kept if h is not None]
    if hidden:
        put("fact", "hidden_min", f"{min(hidden):.0f}")
        put("fact", "hidden_max", f"{max(hidden):.0f}")
    shares = [100 * h / p for n, h, p in kept if n != "in1k" and h is not None and p is not None]
    if shares:
        put("fact", "kept_min", f"{min(shares):.0f}")
        put("fact", "kept_max", f"{max(shares):.0f}")
        put("fact", "kept_count", str(len(shares)))
    floor = D.sc("none")
    above = [100 * (h - floor) / (p - floor) for n, h, p in kept if n != "in1k" and None not in (h, p, floor)]
    if above:                                             # the same share with the score of no input taken off both
        put("fact", "kept_above_min", f"{min(above):.0f}")
        put("fact", "kept_above_max", f"{max(above):.0f}")
    sds = [r["sd"] for k, r in rows.items() if r["sd"] is not None and len(r["seeds"]) >= 3 and "[" not in k and "@" not in k]
    if sds:
        put("fact", "seed_sd_max", f"{max(sds):.1f}")
    small = [r["sd"] for k, r in rows.items() if r["sd"] is not None and len(r["seeds"]) >= 3 and k.endswith("[0.6b]")]
    if small:                                             # the smaller language model varies a little more
        put("fact", "seed_sd_small_max", f"{max(small):.1f}")
        put("fact", "seed_arms", str(len(sds)))
        put("fact", "seed_arms_small", str(len(small)))
    if D.d.get("dollars") is not None:
        put("fact", "dollars", f"{D.d['dollars']:.0f}")
    lines.append(r"\makeatother")
    return "\n".join(lines) + "\n"


def table_gate(D: Data) -> str:
    def row(label: str, given: str, values: str) -> list[str]:
        o = D.d.get("objects", {}).get(label, {})
        pr = "n/a" if not o else f"{100 * o['precision']:.0f} / {100 * o['recall']:.0f}"
        other = D.sc(label + "@shuffled_at_test")              # not evaluated where the arm passes no vector of its image
        return [arm(label), given, values, f1(D.sc(label)), "--" if other is None else f1(other), pr]

    rows = [row("none", "nothing", "0"),
            row("nsfw_shuffled", "hidden state of another image", "768"),
            row("nsfw_outputs", "both logits", "2"),
            row("nsfw_text", "both probabilities, as text", "2"),
            row("nsfw_hidden", "pooled hidden state", "768"),
            row("nsfw_grid", "50 tokens of the last layer", r"50$\times$768"), None,
            row("untrained_hidden", "same network, fresh weights", "768"),
            row("in21k_hidden", "the expert's parent encoder", "768"), None,
            row("in1k_text", "five top labels, as text", "5"),
            row("in1k_outputs", "all logits", "1000"),
            row("in1k_hidden", "pooled hidden state", "768")]
    return tabular("llrrrr", ["arm", "given to the language model", "values", "CIDEr-D", "other image", "objects P / R"], rows)


def table_experts(D: Data) -> str:
    rows = []
    for name, task, arch, k, parent in EXPERTS:
        h, p = D.sc(f"{name}_hidden"), D.sc(SAME_PLACE.get(name, parent))
        pca = f"in1k_hidden_pca{k}" if name == "in1k" else f"{name}_hidden_pca{k}"
        kept = "n/a" if h is None or p is None else f"{100 * h / p:.0f}\\%"
        rows.append([task, arch, str(k), f1(D.sc(f"{name}_text")), f1(D.sc(f"{name}_outputs")),
                     "--" if name == "in1k" else f1(D.sc(f"{name}_hidden_rand{k}")),
                     "--" if name == "in1k" else f1(D.sc(pca)), f1(h), f1(p) + ("$^\\dagger$" if name in SAME_PLACE else ""), kept])
    return tabular("llrrrrrrrr", ["expert", "network", "classes", "text", "logits", "$k$ rand.", "$k$ comp.", "hidden", "parent", "kept"], rows)


def table_core(D: Data) -> str:
    """The six core arms under every change of setting."""
    def cell(label: str) -> str:
        ms = D.mean_sd(label)
        if ms is None:
            return "n/a"
        return f"{ms[0]:.1f}" if ms[1] is None else f"{ms[0]:.1f} $\\pm$ {ms[1]:.1f}"

    cols = [("4B", ""), ("0.6B", "[0.6b]"), ("8B", "[8b]"), (r"$3\!\cdot\!10^{-4}$", "[lr3e-4]"), (r"$3\!\cdot\!10^{-3}$", "[lr3e-3]"),
            ("linear", "[linear]"), ("LoRA", "[lora]")]
    planned = {"[lr3e-4]": set(CORE) - {"nsfw_outputs"}, "[lr3e-3]": set(CORE) - {"nsfw_outputs"},      # blocks E, D and G
               "[linear]": {"nsfw_hidden", "in1k_hidden", "in1k_outputs"}, "[lora]": set(CORE) - {"nsfw_outputs", "nsfw_hidden"}}
    rows = []
    for a in CORE:
        rows.append([arm(a)] + [cell(a + v) if a in planned.get(v, CORE) else "--" for _, v in cols] + [f1(D.sc(a, "vqa"))])
    return tabular("l" + "r" * (len(cols) + 1), ["arm"] + [c for c, _ in cols] + ["VQA"], rows)


def table_reference(D: Data) -> str:
    rows = [[arm(a), what, f1(D.sc(a))] for a, what in [
        ("clip_hidden", "CLIP ViT-B/16 image tower, pooled"), ("clip_grid", "CLIP ViT-B/16, 50 tokens"),
        ("dinov2_hidden", "DINOv2 ViT-B/14, CLS token"), ("dinov2cat_hidden", "DINOv2 ViT-B/14, CLS and mean patch token (1,536)"),
        ("in21k_hidden", "ViT-B/16 ImageNet-21k, pooled"),
        ("beit22k_hidden", "BEiT-B/16 ImageNet-22k classifier, pooled"), ("siglip2_hidden", "SigLIP 2 B/16, mean of tokens"),
        ("resnet50_hidden", "ResNet-50 ImageNet-1k, pooled"), ("resnet50_outputs", "ResNet-50, all 1,000 logits"),
        ("resnet101_hidden", "ResNet-101 ImageNet-1k, pooled"), ("convnext_hidden", "ConvNeXt-T ImageNet-1k, pooled"),
        ("pixels_in21k", "ViT-B/16 ImageNet-21k, trained with the bridge"), ("pixels_scratch", "ViT-B/16 from fresh weights, trained with the bridge"),
        ("nsfw_hidden_l6", "moderation expert, CLS after block 6"), ("in21k_hidden_l6", "its parent, CLS after block 6"),
        ("nsfw_hidden_l9", "moderation expert, CLS after block 9"), ("in21k_hidden_l9", "its parent, CLS after block 9")]]
    return tabular("llr", ["arm", "given to the language model", "CIDEr-D"], rows)


def table_nll(D: Data) -> str:
    """The registered second measure: negative log-likelihood of the references, beside what each arm trains."""
    par = D.d.get("parameters", {})

    def row(label: str, given: str) -> list[str] | None:
        r = D.row(label)
        if r is None or r.get("nll_per_caption") is None:
            return None
        base, _, variant = label.partition("[")
        n = par.get(f"{base}_{variant[:-1]}" if variant else base)
        return [arm(label), given, "" if n is None else f"{n / 1e6:.2f}", f"{r['nll_per_caption']:.2f}", f1(D.sc(label)),
                f"{r['distinct_captions']:,}".replace(",", "{,}")]

    groups = [[("none", "nothing"), ("nsfw_shuffled", "another image's hidden state, in training too"), ("none[lora]", "nothing")],
              [(f"{n}_outputs", f"{k} logits") for n, k in NARROW if n not in READ] + [("nsfw_text", "2 classes as text")],
              [(f"{n}_outputs", f"{k} logits") for n, k in NARROW if n in READ]
              + [(f"{n}_text", f"{k} classes as text") for n, k in NARROW if n in READ],
              [(f"{n}_text[lora]", f"{k} classes as text") for n, k in NARROW if n in READ]
              + [(f"{n}_shown[lora]", f"{k} rounded probabilities") for n, k in NARROW if n in READ]
              + [(f"{n}_outputs[lora]", f"{k} logits") for n, k in NARROW if n in READ],
              [(f"in1k_{kind}{k}", f"{k} {what}") for k in WIDTHS
               for kind, what in (("outputs_k", "logits"), ("hidden_rand", "random directions"), ("hidden_pca", "principal components"))],
              [("in1k_text", "5 labels as text"), ("in1k_outputs", "1{,}000 logits"), ("in1k_hidden", "hidden state"),
               ("nsfw_hidden", "hidden state")]]
    rows: list[list[str] | None] = []
    for g in groups:
        got = [r for label, given in g if (r := row(label, given))]
        if got:
            rows += ([None] if rows else []) + got
    return tabular("llrrrr", ["arm", "the conditioner receives", "trained (M)", "nats", "CIDEr-D", "distinct"], rows)


def table_own(D: Data, full: bool = False) -> str:
    """Block O: per domain, the bridge's accuracy at seed 0; with ``full`` also the read-out committed before the
    runs and the same run given another image's values at test time."""
    own = D.d.get("own", {})
    names = [n for n in OWN if n in own]
    if not names:
        return tabular("l", ["block O"], [["n/a"]])
    pick = lambda n, what: next((a for a in own[n]["arms"]["vector"] if what in a), None)
    e = lambda n: own[n]["expert"]
    wide = [("no input", lambda n: "none", False), ("another image's logits", lambda n: f"{e(n)}_shuffled", False),
            ("the sentence (probabilities, two decimals)", lambda n: f"{e(n)}_text", False),
            ("the sentence's numbers as a vector$^\\S$", lambda n: f"{e(n)}_shown", False),
            ("the sentence with logits in place of probabilities$^\\P$", lambda n: f"{e(n)}_text_logits", False), None,
            ("$k$ random directions", lambda n: pick(n, "_rand"), True),
            ("the expert's $k$ logits", lambda n: f"{e(n)}_outputs", True),
            ("the expert's hidden state", lambda n: f"{e(n)}_hidden", True),
            ("its parent's hidden state", lambda n: own[n]["arms"]["parent"][0], True),
            ("CLIP's hidden state", lambda n: "clip_hidden", True), None,
            ("LoRA: no input", lambda n: "none[lora]", False),
            ("LoRA: the sentence", lambda n: f"{e(n)}_text[lora]", False),
            ("LoRA: the expert's $k$ logits", lambda n: f"{e(n)}_outputs[lora]", False)]
    short = ["no input", "another image's logits", "probabilities as a sentence", "its numbers as a vector", "logits as a sentence", None,
             "$k$ random directions", "expert's $k$ logits",
             "expert's hidden state", "parent's hidden state", "CLIP's hidden state", None, "LoRA: no input",
             "LoRA: sentence", "LoRA: $k$ logits"]
    lines = wide if full else [None if w is None else (t,) + w[1:] for w, t in zip(wide, short)
                               if t not in ("another image's logits", "LoRA: no input")]
    rows = []
    if full:
        rows = [["most frequent label"] + [x for n in names for x in ("", f1(own[n]["registered"]["majority_class_share_test"]), "")], None]
    for line in lines:
        if line is None:
            rows.append(None)
            continue
        label, which, probed = line
        cells = []
        for n in names:
            a = which(n)
            if full:
                cells += [f1(own[n]["registered"]["predicted_accuracy"].get(a)) if probed else "", f1(D.own(n, a)),
                          f1(D.own(n, a + "@shuffled_at_test")) if probed else ""]
            else:
                cells.append(f1(D.own(n, a)))
        rows.append([label] + cells)
    k = {n: int(re.search(r"rand(\d+)", pick(n, "_rand")).group(1)) for n in names}
    if not full:
        return tabular("l" + "r" * len(names), ["given"] + [OWN_SHORT[n] for n in names], rows)
    top = " & ".join([""] + [rf"\multicolumn{{3}}{{c}}{{{OWN_NAMES[n]} ($k$ = {k[n]})}}" for n in names]) + r" \\"
    body = tabular("l" + "rrr" * len(names), ["given to the conditioner"] + ["read-out", "bridge", "other"] * len(names), rows)
    return body.replace(r"\toprule", r"\toprule" + "\n" + top, 1)


def table_own_seeds(D: Data) -> str:
    """Block O: mean and standard deviation over three seeds for the arms that have them."""
    own = D.d.get("own", {})
    rows = []
    for n in OWN:
        for a, r in sorted(own.get(n, {}).get("rows", {}).items()):
            if len(r["seeds"]) >= 3 and "@" not in a:
                rows.append([OWN_NAMES[n], arm(a), f1(r["mean"]), f1(r["sd"]), ", ".join(f1(v) for v in r["by_seed"])])
    return tabular("llrrl", ["domain", "arm", "mean", "s.d.", "by seed"], rows or [["n/a"] * 5])


def table_seeds(D: Data) -> str:
    rows = []
    for a in ["none", "nsfw_outputs", "nsfw_hidden", "in21k_hidden", "in1k_text", "in1k_outputs", "in1k_hidden"]:
        r = D.row(a)
        if r is None:
            rows.append([arm(a), "n/a", "n/a", "n/a"])
            continue
        rows.append([arm(a), " ".join(f"{v:.1f}" for v in r["by_seed"]), f"{r['mean']:.1f}", "n/a" if r["sd"] is None else f"{r['sd']:.2f}"])
    return tabular("llrr", ["arm", "seeds 0, 1, 2", "mean", "s.d."], rows)


def table_lineage(D: Data) -> str:
    rows = []
    for key, v in D.d.get("lineage", {}).items():
        expert, parent = key.split("<-")
        dist = "n/a" if v["relative_distance"] is None else f"{v['relative_distance']:.3f}"
        cos = "n/a" if v["cosine"] is None else f"{v['cosine']:.4f}"
        parent = {n: SAME_PLACE.get(n, p) for n, _, _, _, p in EXPERTS}.get(expert)
        h, p = D.sc(f"{expert}_hidden"), D.sc(parent) if parent else None
        kept = "n/a" if h is None or p is None else f"{100 * h / p:.0f}\\%"
        rows.append([arm(expert), r"\texttt{" + tex(v["parent"]) + "}", f"{v['shared_values'] / 1e6:.1f}M", dist, cos, kept])
    return tabular("llrrrr", ["expert", "stated parent", "shared weights", "relative distance", "cosine", "score kept"],
                   rows or [["n/a"] * 6])


NARROW = [(n, k) for n, _, _, k, _ in EXPERTS if n != "in1k"]
RELATED = 0.5      # cosine between an expert's weights and its stated parent's; two unrelated networks give about 0


def verified(D: Data, expert: str) -> bool:
    """The stated parent is the parent: the shared weights point the same way (block K's check on the weights)."""
    for key, v in D.d.get("lineage", {}).items():
        if key.split("<-")[0] == expert:
            return v["cosine"] is not None and v["cosine"] > RELATED
    return False


def predictions(D: Data) -> list[tuple[str, str, bool | None, str]]:
    """(number, statement, held / failed / not yet known, the numbers).  Every verdict is computed here."""
    sc = D.sc

    def have(*arms: str) -> bool:
        return all(sc(a) is not None for a in arms)

    def judge(parts):
        """parts: (passed, or None while a run is missing; the numbers).  Every part must pass, so one finished part
        that fails decides the prediction whatever the missing runs give."""
        known = [(ok, text) for ok, text in parts if ok is not None]
        text, missing = "; ".join(t for _, t in known if t), len(parts) - len(known)
        if any(not ok for ok, _ in known):
            return False, text + (f"; {missing} of {len(parts)} parts pending" if missing else "")
        if missing:
            return None, (text + "; " if text else "") + (f"{missing} of {len(parts)} parts pending" if len(parts) > 1 else "pending")
        return True, text

    def part(needs, test, show, tag=""):
        if not have(*needs):
            return None, ""
        v = [sc(a) for a in needs]
        return bool(test(*v)), show(tag, *v)

    def each(items, test, show):
        return judge([part(needs, test, show, tag) for needs, tag in items])

    def gap(tag, a, b):
        return f"{tag} {signed(a - b)}".strip()

    out = []

    def add(number, statement, verdict):
        out.append((number, statement, verdict[0], verdict[1]))

    add("1", "parent encoder $\\geq$ moderation expert (hidden)", each([(("in21k_hidden", "nsfw_hidden"), "")], lambda a, b: a >= b, lambda t, a, b: f"{a:.1f} against {b:.1f}"))
    add("2", "untrained network $<$ 10 above nothing", each([(("untrained_hidden", "none"), "")], lambda a, b: a - b < 10, gap))
    add("3", "1,000 logits within 5 of the hidden state", each([(("in1k_hidden", "in1k_outputs"), "")], lambda a, b: abs(a - b) <= 5, gap))
    add("4", "1,000 logits $\\geq$ 10 above five labels as text", each([(("in1k_outputs", "in1k_text"), "")], lambda a, b: a - b >= 10, gap))
    add("5", "two logits, as vector and as text, $<$ 5 above the floor",
        judge([part((a, "none", "nsfw_shuffled"), lambda x, n, s: x - max(n, s) < 5, lambda t, x, n, s: f"{t} {signed(x - max(n, s))}", tag)
               for a, tag in (("nsfw_outputs", "vector"), ("nsfw_text", "text"))]))
    add("6", "hidden arm with another image's state: within 5 of nothing", each([(("nsfw_hidden@shuffled_at_test", "none"), "")], lambda a, b: abs(a - b) <= 5, gap))
    add("7", "token grid above the pooled state", each([(("nsfw_grid", "nsfw_hidden"), "")], lambda a, b: a > b, gap))
    add("8a", "components $\\geq$ 5 above logits at $k$ = 10, 100",
        each([((f"in1k_hidden_pca{k}", f"in1k_outputs_k{k}"), f"$k$={k}:") for k in (10, 100)], lambda a, b: a - b >= 5, gap))
    add("8b", "logits within 8 of random directions at every $k$",
        each([((f"in1k_outputs_k{k}", f"in1k_hidden_rand{k}"), f"$k$={k}:") for k in WIDTHS], lambda a, b: abs(a - b) <= 8, gap))
    rising = [[f"in1k_{kind}{k}" for k in WIDTHS] for kind in ("outputs_k", "hidden_pca", "hidden_rand")]
    add("8c", "all three interfaces rise with $k$",
        (None, "pending") if not all(have(*r) for r in rising) else
        (all(sc(r[0]) < sc(r[1]) < sc(r[2]) for r in rising), "see Figure~\\ref{fig:width}"))
    add("8d", "moderation expert: 2 components $\\geq$ 5 above its 2 logits", each([(("nsfw_hidden_pca2", "nsfw_outputs"), "")], lambda a, b: a - b >= 5, gap))
    six = [(n, k) for n, k in NARROW if n != "nsfw"]
    add("9a", "six experts: hidden $\\geq$ 20 above logits",
        each([((f"{n}_hidden", f"{n}_outputs"), n) for n, _ in six], lambda a, b: a - b >= 20, gap))
    add("9b", "experts with 2 or 3 classes: logits $<$ 10 above nothing",
        each([((f"{n}_outputs", "none"), n) for n, k in six if k <= 3], lambda a, b: a - b < 10, gap))
    add("9c", "six experts: $k$ components at or above the $k$ logits",
        each([((f"{n}_hidden_pca{k}", f"{n}_outputs"), n) for n, k in six], lambda a, b: a >= b, gap))
    add("9d", "six experts: logits within 5 of the same outputs as text",
        each([((f"{n}_outputs", f"{n}_text"), n) for n, _ in six], lambda a, b: abs(a - b) <= 5, gap))
    add("10a", "parent at or above expert: moderation, emotion, leaf",
        each([(("in21k_hidden", "nsfw_hidden"), "moderation"), (("in21k_hidden", "emotion_hidden"), "emotion"), (("dinov2_hidden", "leaf_hidden"), "leaf")],
             lambda a, b: a >= b, gap))
    need = ("in21k_hidden_l9", "nsfw_hidden_l9", "in21k_hidden", "nsfw_hidden")
    add("10b", "parent minus expert is smaller after block 9 than at the last layer",
        judge([part(need, lambda a, b, c, d: a - b < c - d, lambda t, a, b, c, d: f"{signed(a - b)} against {signed(c - d)}")]))
    add("11a", "CLIP $\\geq$ 10 above the ImageNet-21k encoder", each([(("clip_hidden", "in21k_hidden"), "")], lambda a, b: a - b >= 10, gap))
    add("11b", "CLIP token grid above CLIP pooled", each([(("clip_grid", "clip_hidden"), "")], lambda a, b: a > b, gap))
    add("11c", "encoder trained with the bridge above the frozen encoder", each([(("pixels_in21k", "in21k_hidden"), "")], lambda a, b: a > b, gap))
    add("11d", "encoder trained from fresh weights $\\geq$ 20 below the expert", each([(("nsfw_hidden", "pixels_scratch"), "")], lambda a, b: a - b >= 20, gap))
    lin = [(("nsfw_hidden[linear]", "nsfw_hidden"), "moderation hidden"), (("in1k_hidden[linear]", "in1k_hidden"), "1k hidden")]
    add("11e", "linear projection: within 5 for hidden arms, $>$ 5 below for 1,000 logits",
        judge([part(needs, lambda a, b: abs(a - b) <= 5, gap, tag) for needs, tag in lin]
              + [part(("in1k_outputs[linear]", "in1k_outputs"), lambda a, b: b - a > 5, gap, "1k logits")]))
    add("12", "order of the five arms at tuned learning rates = order at $10^{-3}$", tuned_order(D))
    seven = ["none", "nsfw_hidden", "nsfw_outputs", "in21k_hidden", "in1k_hidden", "in1k_outputs", "in1k_text"]
    sds = {a: (D.row(a) or {}).get("sd") if D.row(a) and len(D.row(a)["seeds"]) >= 3 else None for a in seven}
    done = {a: v for a, v in sds.items() if v is not None}
    largest = f"largest {max(done.values()):.2f} (" + tex(max(done, key=done.get)) + ")" if done else ""
    add("13", "s.d. over three seeds below 2 for seven arms",
        (False, largest) if any(v >= 2 for v in done.values()) else
        (None, (largest + "; " if done else "") + f"{len(sds) - len(done)} of {len(sds)} arms pending") if len(done) < len(sds) else
        (True, largest))
    add("14a", "twenty labels above five; $\\geq$ 10 below 1,000 logits",
        judge([part(("in1k_text_top20", "in1k_text"), lambda a, b: a > b, lambda t, a, b: f"{signed(a - b)} over five"),
               part(("in1k_text_top20", "in1k_outputs"), lambda a, b: b - a >= 10, lambda t, a, b: f"{signed(a - b)} against logits")]))
    add("14b", "with LoRA: logits above text; hidden within 5 of logits",
        judge([part(("in1k_outputs[lora]", "in1k_text[lora]"), lambda a, b: a > b, gap, "logits $-$ text"),
               part(("in1k_hidden[lora]", "in1k_outputs[lora]"), lambda a, b: abs(a - b) <= 5, gap, "hidden $-$ logits")]))
    for tag, v in (("15a", "0.6b"), ("15b", "8b")):
        arms = [f"{a}[{v}]" for a in ("nsfw_hidden", "nsfw_outputs", "in1k_outputs", "in1k_text", "in1k_hidden")]
        show = lambda t, a, b: signed(a - b)
        add(tag, f"{v[:-1].upper()}B model: narrow gap $\\geq$ 20; logits above text; hidden within 5 of logits",
            judge([part((arms[0], arms[1]), lambda a, b: a - b >= 20, show), part((arms[2], arms[3]), lambda a, b: a > b, show),
                   part((arms[4], arms[2]), lambda a, b: abs(a - b) <= 5, show)]))
    vq = lambda a: D.sc(a, "vqa")
    vqa_arms = ["none", "nsfw_hidden", "nsfw_outputs", "in1k_hidden", "in1k_outputs", "in1k_text", "clip_hidden"]
    add("16", "second task: two logits within 1 of nothing; hidden $\\geq$ 3 above; 1,000 logits above text; CLIP highest",
        (None, "pending") if any(vq(a) is None for a in vqa_arms) else
        (abs(vq("nsfw_outputs") - vq("none")) <= 1 and vq("nsfw_hidden") - vq("none") >= 3 and vq("in1k_outputs") > vq("in1k_text")
         and vq("clip_hidden") == max(vq(a) for a in vqa_arms),
         f"{signed(vq('nsfw_outputs') - vq('none'))}; {signed(vq('nsfw_hidden') - vq('none'))}; "
         f"{signed(vq('in1k_outputs') - vq('in1k_text'))}; highest: " + tex(max(vqa_arms, key=vq))))
    four = [(n, p) for n, _, _, _, p in EXPERTS if n in ("gender", "aigen", "cells", "defect")]
    related = [(n, p) for n, p in four if verified(D, n)]
    left_out = [n for n, _ in four if not verified(D, n)]
    v17 = each([((p, f"{n}_hidden"), n) for n, p in related], lambda a, b: a >= b, gap)
    add("17$^*$", "four further parents at or above their experts",
        (v17[0], v17[1] + ("; left out as unverified: " + ", ".join(left_out) if left_out else "")))
    add("18$^*$", "seven narrow experts: logits within 8 of $k$ random directions",
        each([((f"{n}_outputs", f"{n}_hidden_rand{k}"), n) for n, k in NARROW], lambda a, b: abs(a - b) <= 8, gap))
    pr = probe_points(D)
    statement = "probe: mean error below 6 and rank correlation above 0.9 on arms predicted before scoring"
    if pr and pr["first_pending"] == 0 and len(pr["first"]) >= 3:
        err, rho = probe_error(pr["first"])
        note = f"error {err.mean():.1f}; correlation {rho:.2f}; {len(err)} arms"
        if len(pr["later"]) >= 3:
            err2, rho2 = probe_error(pr["first"] + pr["later"])
            note += f" (with {len(pr['later'])} arms predicted later: {err2.mean():.1f}; {rho2:.2f})"
        add("19$^*$", statement, (bool(err.mean() < 6 and rho > 0.9), note))
    else:
        add("19$^*$", statement, (None, f"{pr['first_pending']} arms pending" if pr else "pending"))
    cells = draw_cells(D)
    full = {a: got for a, got in cells.items() if len(got) == len(DRAWS)}
    mean = lambda a: sum(full[a]) / len(full[a])

    def drawn(items):
        parts = []
        for needs, tag, value in items:
            parts.append((None, "") if any(a not in full for a in needs) else (abs(value()) <= 5, f"{tag} {signed(value())}"))
        return judge(parts)

    add("20a$^\\dagger$", "three draws: mean of $k$ logits within 5 of mean of $k$ random directions, $k$ = 10, 100",
        drawn([((f"in1k_outputs_k{k}", f"in1k_hidden_rand{k}"), f"$k$={k}:",
                lambda k=k: mean(f"in1k_outputs_k{k}") - mean(f"in1k_hidden_rand{k}")) for k in (10, 100)]))
    add("20b$^\\dagger$", "three experts: logits within 5 of the mean of three draws of random directions",
        drawn([((f"{n}_hidden_rand{k}",), n, lambda n=n, k=k: sc(f"{n}_outputs") - mean(f"{n}_hidden_rand{k}")) for n, k in NARROW if n in READ]))
    if len(full) == len(cells):
        import numpy as np
        sd = {a: float(np.std(got, ddof=1)) for a, got in full.items()}
        worst = max(sd, key=sd.get)
        add("20c$^\\dagger$", "s.d. over three draws at most 5 in each of seven cells", (sd[worst] <= 5, f"largest {sd[worst]:.1f} (" + tex(worst) + ")"))
    else:
        add("20c$^\\dagger$", "s.d. over three draws at most 5 in each of seven cells", (None, "pending"))
    statement = "probe: mean error below 6 on the 14 arms of the new draws"
    if pr and pr["draws"] and len(pr["draws"]) == pr["draws_registered"]:
        err, _ = probe_error(pr["draws"])
        add("20d$^\\dagger$", statement, (bool(err.mean() < 6), f"error {err.mean():.1f}; largest {err.max():.1f}"))
    else:
        add("20d$^\\dagger$", statement, (None, "pending"))
    add("21a$^\\dagger$", "trained reader: text $\\geq$ 5 above no input, three experts",
        each([((f"{n}_text[lora]", "none[lora]"), n) for n in READ], lambda a, b: a - b >= 5, gap))
    add("21b$^\\dagger$", "trained reader: text below logits as a vector, three experts",
        each([((f"{n}_text[lora]", f"{n}_outputs[lora]"), n) for n in READ], lambda a, b: a < b, gap))

    def own(name, a, b, test, tag=None):
        x, y = D.own(name, a), D.own(name, b)
        return (None, "") if None in (x, y) else (bool(test(x, y)), gap(OWN_NAMES[name] if tag is None else tag, x, y))

    kind = lambda name, what: next(a for a in D.d["own"][name]["arms"]["vector"] if what in a) if name in D.d.get("own", {}) else "?"
    parent = lambda name: D.d["own"][name]["arms"]["parent"][0] if name in D.d.get("own", {}) else "?"
    add("22a$^\\ddagger$", "faces: the expert's logits $\\geq$ 10 above its parent's hidden state",
        judge([own("emotion", "emotion_outputs", parent("emotion"), lambda a, b: a - b >= 10, "")]))
    c = D.own_cmp("aigen", parent("aigen"), "aigen_outputs")
    add("22b$^\\ddagger$", "leaves: parent's hidden state $\\geq$ 5 above logits; generated: parent above logits, interval above 0",
        judge([own("leaf", parent("leaf"), "leaf_outputs", lambda a, b: a - b >= 5),
               (None, "") if c is None else (c["ci95"][0] > 0, f"{OWN_NAMES['aigen']} {signed(c['diff'])} ({minus(c['ci95'][0])} to {minus(c['ci95'][1])})")]))
    add("22c$^\\ddagger$", "three domains: logits $\\geq$ 2 above $k$ random directions",
        judge([own(n, f"{n}_outputs", kind(n, "_rand"), lambda a, b: a - b >= 2) for n in OWN]))
    add("22d$^\\ddagger$", "frozen reader: text $\\geq$ 20 above no input (leaves, faces), $\\geq$ 10 (generated)",
        judge([own(n, f"{n}_text", "none", lambda a, b, m=m: a - b >= m) for n, m in (("leaf", 20), ("emotion", 20), ("aigen", 10))]))
    add("22e$^\\ddagger$", "trained reader: text within 5 of logits as a vector, three domains",
        judge([own(n, f"{n}_text[lora]", f"{n}_outputs[lora]", lambda a, b: abs(a - b) <= 5) for n in OWN]))
    op, wanted = D.own_points(), sum(len(o["registered"]["predicted_accuracy"]) for o in D.d.get("own", {}).values())
    statement = "read-out against bridge, 15 vector arms: mean error below 5, rank correlation above 0.8"
    if len(op) == 15 and wanted == 15:
        from scipy.stats import spearmanr
        err = sum(abs(p - g) for _, _, p, g in op) / len(op)
        rho = float(spearmanr([p for *_, p, _ in op], [g for *_, g in op]).statistic)
        add("22f$^\\ddagger$", statement, (bool(err < 5 and rho > 0.8), f"error {err:.1f}; correlation {rho:.2f}"))
    else:
        add("22f$^\\ddagger$", statement, (None, "pending"))
    with open(os.path.join(os.path.dirname(HERE), "study", "REGISTERED_shown_predictions.json")) as f:
        shown = json.load(f)
    add("23a$^\\S$", "trained reader, captioning: the sentence's numbers as a vector $\\geq$ 3 below the logits, three experts",
        each([((f"{n}_outputs[lora]", f"{n}_shown[lora]"), n) for n in READ], lambda a, b: a - b >= 3, gap))
    add("23b$^\\S$", "trained reader, captioning: the sentence's numbers as a vector within 4 of the sentence, three experts",
        each([((f"{n}_shown[lora]", f"{n}_text[lora]"), n) for n in READ], lambda a, b: abs(a - b) <= 4, gap))
    got = [(shown["caption"][f"{n}_shown"]["predicted_cider"], sc(f"{n}_shown[lora]")) for n in READ]
    statement = "probe: mean error below 6 on the three vectors of rounded probabilities"
    if all(g is not None for _, g in got):
        err = [abs(p - g) for p, g in got]
        add("23c$^\\S$", statement, (bool(sum(err) / len(err) < 6), f"error {sum(err) / len(err):.1f}; largest {max(err):.1f}"))
    else:
        add("23c$^\\S$", statement, (None, "pending"))
    add("23d$^\\S$", "own tasks, frozen reader: the sentence's numbers as a vector within 3 of the sentence, three domains",
        judge([own(n, f"{n}_shown", f"{n}_text", lambda a, b: abs(a - b) <= 3) for n in OWN]))
    add("23e$^\\S$", "own tasks: that vector $\\geq$ 10 below the logits (leaves, generated), within 3 of them (faces)",
        judge([own("leaf", "leaf_outputs", "leaf_shown", lambda a, b: a - b >= 10), own("emotion", "emotion_outputs", "emotion_shown", lambda a, b: abs(a - b) <= 3),
               own("aigen", "aigen_outputs", "aigen_shown", lambda a, b: a - b >= 10)]))
    add("24a$^\\P$", "own tasks, frozen reader: a sentence of logits $\\geq$ 10 above the sentence of probabilities (leaves, generated)",
        judge([own(n, f"{n}_text_logits", f"{n}_text", lambda a, b: a - b >= 10) for n in ("leaf", "aigen")]))
    add("24b$^\\P$", "own tasks, frozen reader: a sentence of logits within 3 of the logits as a vector (leaves, generated)",
        judge([own(n, f"{n}_text_logits", f"{n}_outputs", lambda a, b: abs(a - b) <= 3) for n in ("leaf", "aigen")]))
    add("24c$^\\P$", "faces, frozen reader: a sentence of logits within 3 of the sentence of probabilities",
        judge([own("emotion", "emotion_text_logits", "emotion_text", lambda a, b: abs(a - b) <= 3, "")]))
    return out


def tuned_order(D: Data) -> tuple[bool | None, str]:
    """Prediction 12: each arm at the rate with the best validation score among three."""
    arms = ["none", "nsfw_hidden", "in1k_hidden", "in1k_outputs", "in1k_text"]
    val = D.d.get("caption_val", {}).get("rows", {})
    chosen = {}
    for a in arms:
        options = {v: val[a + v]["by_seed"][val[a + v]["seeds"].index(0)] for v in ("", "[lr3e-4]", "[lr3e-3]")
                   if a + v in val and 0 in val[a + v]["seeds"]}
        if len(options) < 3 or any(D.sc(a + v) is None for v in options):
            return None, "pending"
        chosen[a] = max(options, key=options.get)
    base = sorted(arms, key=lambda a: -D.sc(a))
    tuned = sorted(arms, key=lambda a: -D.sc(a + chosen[a]))
    rates = {"": "1e-3", "[lr3e-4]": "3e-4", "[lr3e-3]": "3e-3"}
    return base == tuned, "chosen: " + ", ".join(f"{tex(a)} {rates[chosen[a]]}" for a in arms)


def table_predictions(D: Data) -> str:
    word = {True: "held", False: r"\textbf{failed}", None: "pending"}
    rows = [[n, s, word[v], e] for n, s, v, e in predictions(D)]
    cut = next(i for i, r in enumerate(rows) if r[0].startswith("16"))      # two tables: one page does not hold them
    spec, head = "rp{0.44\\textwidth}lp{0.29\\textwidth}", ["", "prediction", "outcome", "numbers (points)"]
    write("bridge_table_predictions_b.tex", tabular(spec, head, rows[cut:]))
    return tabular(spec, head, rows[:cut])


def figure_width(D: Data) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.5, 1.95))
    series = [("in1k_hidden_pca{}", "k principal components", "#1b5e8a", "o"),
              ("in1k_hidden_rand{}", "k random directions", "#7a7a7a", "s"),
              ("in1k_outputs_k{}", "k logits", "#c2571a", "^")]
    full = {"in1k_hidden_pca{}": ("in1k_hidden", 768), "in1k_outputs_k{}": ("in1k_outputs", 1000)}
    for pattern, label, colour, marker in series:
        xs = [k for k in WIDTHS if D.sc(pattern.format(k)) is not None]
        ys = [D.sc(pattern.format(k)) for k in xs]
        if pattern in full and D.sc(full[pattern][0]) is not None:
            xs, ys = xs + [full[pattern][1]], ys + [D.sc(full[pattern][0])]
        ax.plot(xs, ys, marker=marker, color=colour, label=label, linewidth=1.3, markersize=4.5)
        for k in xs:                                          # the other random draws of block M, as small open marks
            for d in DRAWS[1:]:
                other = D.sc(f"{pattern.format(k)}_d{d}")
                if other is not None:
                    ax.plot([k], [other], marker=marker, markersize=3.2, markerfacecolor="none", markeredgecolor=colour,
                            markeredgewidth=0.7, linestyle="none", zorder=3)
    for label, text in (("none", "nothing given"), ("in1k_text", "five labels as text")):
        if D.sc(label) is not None:
            ax.axhline(D.sc(label), color="#444444", linewidth=0.7, linestyle=":")
            ax.text(1350, D.sc(label) + 1.5, text, fontsize=7, color="#444444", ha="right")
    ax.set_xscale("log")
    ax.set_xlim(1.5, 1400)
    ax.set_ylim(0, 100)
    ax.set_xticks([2, 10, 100, 768])
    ax.set_xticklabels(["2", "10", "100", "all"])
    ax.minorticks_off()
    ax.set_xlabel("values passed from the 1,000-class expert")
    ax.set_ylabel("CIDEr-D (test)")
    ax.legend(frameon=False, fontsize=7, loc="lower right", bbox_to_anchor=(1.0, 0.1), handlelength=1.6, labelspacing=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "bridge_width.pdf"))
    plt.close(fig)


def figure_parents(D: Data) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
    items = [(task, D.sc(f"{n}_outputs"), D.sc(f"{n}_hidden"), D.sc(p)) for n, task, _, _, p in EXPERTS]
    items = [it for it in items if it[2] is not None]
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    for i, (task, out, hid, par) in enumerate(items):
        y = len(items) - 1 - i
        lo = out if out is not None else hid
        ax.plot([lo, par if par is not None else hid], [y, y], color="#bbbbbb", linewidth=1.0, zorder=1)
        if out is not None:
            ax.scatter([out], [y], marker="^", color="#c2571a", s=22, zorder=2, label="logits" if i == 0 else None)
        ax.scatter([hid], [y], marker="o", color="#1b5e8a", s=22, zorder=2, label="hidden state" if i == 0 else None)
        if par is not None:
            ax.scatter([par], [y], marker="|", color="#111111", s=70, zorder=3, label="parent's hidden state" if i == 0 else None)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([it[0] for it in reversed(items)])
    ax.set_xlim(0, 105)
    ax.set_xlabel("CIDEr-D (test)")
    if D.sc("none") is not None:
        ax.axvline(D.sc("none"), color="#444444", linewidth=0.7, linestyle=":")
    ax.legend(frameon=False, fontsize=7.5, loc="lower center", ncol=3, bbox_to_anchor=(0.45, 1.0))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "bridge_experts.pdf"))
    plt.close(fig)


def table_repos(D: Data) -> str:
    """Every network of the study with its pinned commit (read from the code, not typed)."""
    from study import REVISIONS
    from study.extract import NETS

    rows = [[r"\texttt{" + tex(name) + "}", r"\texttt{" + tex(spec["repo"]) + "}", r"\texttt{" + REVISIONS[spec["repo"]][:10] + "}"]
            for name, spec in NETS.items() if "repo" in spec]
    return tabular("lll", ["name in arms", "repository", "commit"], rows)


def table_examples(D: Data) -> str:
    ex = D.d.get("examples") or {"images": [], "captions": {}}
    escape = lambda t: t.replace("\\", "").replace("&", "\\&").replace("%", "\\%").replace("#", "\\#").replace("_", "\\_").replace("$", "\\$")
    rows = [[a if " " in a else arm(a)] + [escape(c) for c in ex["captions"][a]]
            for a in ["a human reference"] + EXAMPLE_ARMS if a in ex["captions"]]
    width = "p{%.3f\\textwidth}" % (0.66 / max(1, len(ex["images"])))
    return tabular("l" + width * len(ex["images"]), ["arm"] + [f"image {i}" for i in ex["images"]], rows or [["n/a"]])


def figure_probe(D: Data) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    pr = probe_points(D)
    if not pr:
        return
    plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.7, 2.4))
    xs = np.linspace(3, 80, 200)
    ax.plot(xs, np.polyval(pr["coef"], xs), color="#888888", linewidth=1.0, label="curve fitted on the grey points")
    ax.scatter([m for _, m, _ in pr["calibration"]], [g for _, _, g in pr["calibration"]], s=16, color="#888888",
               label=f"{len(pr['calibration'])} arms scored first", zorder=2)
    if pr["prospective"]:
        ax.scatter([m for _, m, _, _ in pr["prospective"]], [g for _, _, _, g in pr["prospective"]], s=20, facecolors="none",
                   edgecolors="#c2571a", linewidths=1.1, label=f"{len(pr['prospective'])} arms predicted, then scored", zorder=3)
    ax.set_xlabel("linear probe (mean average precision)")
    ax.set_ylabel("trained bridge (CIDEr-D)")
    ax.set_xlim(0, 82)
    ax.set_ylim(0, 110)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "bridge_probe.pdf"))
    plt.close(fig)


def build(data: dict) -> None:
    D = Data(data)
    os.makedirs(GEN, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    write("bridge_numbers.tex", numbers(D))
    for name, fn in [("gate", table_gate), ("experts", table_experts), ("core", table_core),
                     ("reference", table_reference), ("nll", table_nll), ("own", table_own), ("own_full", lambda D: table_own(D, True)), ("own_seeds", table_own_seeds), ("seeds", table_seeds), ("lineage", table_lineage),
                     ("predictions", table_predictions), ("examples", table_examples), ("repos", table_repos)]:
        write(f"bridge_table_{name}.tex", fn(D))
    figure_width(D)
    figure_parents(D)
    figure_probe(D)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results/study")
    ap.add_argument("--instances", default=None, help="directory with the COCO instance annotations (object mentions)")
    ap.add_argument("--dollars", type=float, default=None, help="total spent (study/aws/sm.sh cost plus the ledger's other lines)")
    ap.add_argument("--cached", action="store_true", help="rebuild from paper/generated/bridge_data.json without scoring")
    args = ap.parse_args()
    if args.cached:
        with open(CACHE) as f:
            data = json.load(f)
    else:
        data = compute(args.root, args.instances)
        if os.path.exists(CACHE):                                  # keep what this call was not asked to recompute
            with open(CACHE) as f:
                old = json.load(f)
            if not data["objects"] and old.get("objects"):
                data["objects"], data["objects_images"] = old["objects"], old.get("objects_images")
                data["examples"] = old.get("examples")
            data["dollars"] = old.get("dollars")
        os.makedirs(GEN, exist_ok=True)
        with open(CACHE, "w") as f:
            json.dump(data, f, indent=1)
    if args.dollars is not None:
        data["dollars"] = args.dollars
        with open(CACHE, "w") as f:
            json.dump(data, f, indent=1)
    build(data)
    rows = data.get("caption", {}).get("rows", {})
    print(f"{len(rows)} caption settings, {len(data.get('vqa', {}).get('rows', {}))} VQA settings, "
          f"{len(data.get('caption', {}).get('comparisons', {}))} comparisons, {len(data.get('objects', {}))} object rows")


if __name__ == "__main__":
    main()

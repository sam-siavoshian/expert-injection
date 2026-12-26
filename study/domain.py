"""Tasks in an expert's own domain (block O of the registration).

For three narrow experts: a public labelled image set of the expert's domain, one fixed question, and the label as
the answer.  ``python -m study.domain --domain NAME --feats DIR`` stores, for the networks the domain's arms read,
the same features ``study.extract`` stores for COCO, with the split and the answers beside them; the trainer then
needs nothing else (``python -m study.train --task domain --feats DIR ...``).

The split is fixed by the data set's name: 20% of the images are the test set, 10% the validation set, the rest
the training set.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
import zlib
from dataclasses import dataclass

import numpy as np

from . import revision

SPLITS = ("train", "val", "test")
TEST_SHARE, VAL_SHARE = 0.2, 0.1
MAX_IMAGE_BYTES = 30 * 2 ** 20


@dataclass(frozen=True)
class Domain:
    repo: str                       # a public data set on the hub, pinned in study/__init__.py
    files: tuple[str, ...]          # its parquet files, in the order that numbers the images
    label: str                      # the column with the class
    answers: tuple[str, ...]        # the answer written for each class, by class number
    question: str
    expert: str                     # the narrow expert of this domain (a name in study.extract.NETS)
    nets: tuple[str, ...]           # every network whose features the block's arms read


DOMAINS = {
    # Sethy et al. 2020, 5,932 photographs of rice leaves; one of the four classes (tungro) is not a class of the expert.
    "leaf": Domain("Project-AgML/rice_leaf_disease_classification_india", ("data/train-00000-of-00001.parquet",), "label",
                   ("bacterial blight", "blast", "brown spot", "tungro"), "Which disease does this rice leaf show?",
                   "leaf", ("leaf", "dinov2cat", "clip")),
    # 20,214 cropped grey-scale faces with four of the expert's seven classes.
    "emotion": Domain("gabriellidenor/facial_emotion_images",
                      ("data/train-00000-of-00001.parquet", "data/validation-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"),
                      "label", ("happy", "neutral", "sad", "surprise"), "Which emotion does this face show?",
                      "emotion", ("emotion", "in21k", "clip")),
    # 13,999 images, generated or photographed.
    "aigen": Domain("Parveshiiii/AI-vs-Real", tuple(f"data/train-{i:05d}-of-00005.parquet" for i in range(5)), "binary_label",
                    ("generated", "real"), "Is this image real or generated?", "aigen", ("aigen", "siglip2", "clip")),
}


def split_ids(name: str, n: int) -> dict[str, list[int]]:
    """Image numbers of each split: a permutation that depends only on the domain's name."""
    order = np.random.RandomState(zlib.crc32(name.encode())).permutation(n)
    n_test, n_val = int(round(TEST_SHARE * n)), int(round(VAL_SHARE * n))
    parts = {"test": order[:n_test], "val": order[n_test:n_test + n_val], "train": order[n_test + n_val:]}
    return {s: sorted(int(i) for i in parts[s]) for s in SPLITS}


def _tables(d: Domain, columns: list[str]):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    for f in d.files:
        yield pq.ParquetFile(hf_hub_download(d.repo, f, repo_type="dataset", revision=revision(d.repo))), columns


def load_labels(name: str) -> list[int]:
    """The class of every image, in the order of the files."""
    d = DOMAINS[name]
    labels: list[int] = []
    for pf, columns in _tables(d, [d.label]):
        labels += [int(v) for v in pf.read(columns=columns).column(0).to_pylist()]
    if not labels or min(labels) < 0 or max(labels) >= len(d.answers):
        raise ValueError(f"{name}: classes outside 0..{len(d.answers) - 1}")
    return labels


def images(name: str, batch: int = 64):
    """Batches of decoded RGB images, in the order of the files."""
    from PIL import Image as PILImage

    d = DOMAINS[name]
    for pf, columns in _tables(d, ["image"]):
        for rows in pf.iter_batches(batch_size=batch, columns=columns):
            out = []
            for cell in rows.column(0).to_pylist():
                data = cell["bytes"]
                if data is None or len(data) > MAX_IMAGE_BYTES:
                    raise ValueError(f"{name}: an image is missing or larger than {MAX_IMAGE_BYTES} bytes")
                with PILImage.open(io.BytesIO(data)) as im:
                    out.append(im.convert("RGB"))
            yield out


def label_match(answer: str, labels: tuple[str, ...]) -> float:
    """1 if the answer is the label, after the normalisation of the question-answering task (case, punctuation)."""
    from .vqa import normalise

    return float(normalise(" ".join(answer.split())) == normalise(labels[0]))


def describe(feats: str) -> dict:
    """What the stored directory says about its domain: name, question, repository, revision."""
    with open(os.path.join(feats, "domain.json")) as f:
        return json.load(f)


def load_answers(feats: str, split: str) -> tuple[list[int], list[str]]:
    """Image numbers of a split and the answer for each, as the extraction stored them."""
    with open(os.path.join(feats, f"{split}_ids.json")) as f:
        ids = json.load(f)
    with open(os.path.join(feats, f"{split}_answers.json")) as f:
        answers = json.load(f)
    if len(ids) != len(answers) or len(set(ids)) != len(ids) or not all(isinstance(a, str) and a for a in answers):
        raise ValueError(f"{feats}: {split} needs one answer per image")
    return ids, answers


def arms(name: str) -> dict[str, list[str]]:
    """The arms of block O for a domain: every arm, and those that pass a vector of the image (which a probe can read)."""
    from .arms import EXPERTS
    from .extract import PARENTS

    d = DOMAINS[name]
    parent = "dinov2cat" if d.expert == "leaf" else PARENTS[d.expert]      # the leaf expert's head reads 1,536 values
    vector = [f"{d.expert}_outputs", f"{d.expert}_hidden", f"{d.expert}_hidden_rand{EXPERTS[d.expert]}", f"{parent}_hidden", "clip_hidden"]
    return {"vector": vector, "all": ["none", f"{d.expert}_shuffled"] + vector + [f"{d.expert}_text"],
            "lora": ["none", f"{d.expert}_text", f"{d.expert}_outputs"], "parent": [f"{parent}_hidden"]}


def probe(feats: str) -> dict:
    """A linear read-out of the label from what each vector arm passes: ridge regression to one-hot labels on the
    training images, penalty chosen on the validation images, accuracy of the largest output on the test images."""
    from .arms import ARMS
    from .probe import PENALTIES, Ridge, arm_vectors

    info = describe(feats)
    index = {a: j for j, a in enumerate(info["answers"])}
    y = {s: np.array([index[a] for a in load_answers(feats, s)[1]]) for s in SPLITS}
    onehot = np.eye(len(index))[y["train"]]
    out = {"domain": info["domain"], "majority": float(100 * np.bincount(y["test"]).max() / len(y["test"])), "arms": {}}
    for name in arms(info["domain"])["vector"]:
        x = {s: arm_vectors(feats, ARMS[name], s) for s in SPLITS}
        model = Ridge(x["train"], onehot)
        acc = lambda s, p: float(100 * np.mean(model.predict(x[s], p).argmax(1) == y[s]))
        best = max(PENALTIES, key=lambda p: acc("val", p))
        out["arms"][name] = {"width": int(x["train"].shape[1]), "penalty": best, "val_accuracy": acc("val", best), "test_accuracy": acc("test", best)}
    return out


def sentences(feats: str) -> dict:
    """What the text arm's sentence can hold.  The sentence lists probabilities rounded to two decimals, so images
    share sentences.  Reported: how many different sentences the test images get, the share of test images whose
    sentence a training or validation image also has, and the accuracy of a table that answers each sentence with
    the label most frequent among the training and validation images that have it (the most frequent label of all
    for a sentence it has not seen).  When every test sentence was seen, no reader of the sentence does much better."""
    from collections import Counter, defaultdict
    from .arms import ARMS, facts_text

    info = describe(feats)
    arm = ARMS[f"{DOMAINS[info['domain']].expert}_text"]
    with open(os.path.join(feats, arm.text, "meta.json")) as f:
        id2label = {int(k): v for k, v in json.load(f)["head"]["id2label"].items()}
    text = {s: [facts_text(z, id2label, arm.text_top_k, arm.text_digits)
                for z in np.load(os.path.join(feats, arm.text, f"{s}_z.npy"))] for s in SPLITS}
    answer = {s: load_answers(feats, s)[1] for s in SPLITS}
    table: dict[str, Counter] = defaultdict(Counter)
    for s in ("train", "val"):
        for sentence, a in zip(text[s], answer[s]):
            table[sentence][a] += 1
    usual = Counter(answer["train"] + answer["val"]).most_common(1)[0][0]
    said = [table[t].most_common(1)[0][0] if t in table else usual for t in text["test"]]
    return {"domain": info["domain"], "arm": f"{arm.text}_text", "test_images": len(said),
            "distinct_test_sentences": len(set(text["test"])),
            "test_sentences_seen": float(100 * np.mean([t in table for t in text["test"]])),
            "table_accuracy": float(100 * np.mean([a == b for a, b in zip(said, answer["test"])]))}


def softmax_forms(logits: np.ndarray) -> dict[str, np.ndarray]:
    """One expert's logits in the forms that lie between the head and the sentence, one row per image.  The softmax
    keeps the centred logits (each row minus its mean) and drops the mean, here called the level; the sentence then
    prints the probabilities rounded to two decimals."""
    from .arms import probabilities, shown_values

    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError("expected one row of logits per image")
    level = z.mean(axis=1, keepdims=True)
    return {"logits": z, "centred": z - level, "level": level, "probabilities": np.stack([probabilities(r) for r in z]),
            "rounded4": shown_values(z, 4).astype(np.float64), "rounded2": shown_values(z, 2).astype(np.float64)}


def softmax_readout(feats: str, seeds: int = 5) -> dict:
    """Where between the logits and the sentence's numbers the label is lost: a small MLP (one hidden layer of 256,
    inputs standardised on the training images) reads the label from each form of ``softmax_forms``.  Test accuracy,
    mean and standard deviation over ``seeds`` initialisations.  A read-out, not a bridge: no language model."""
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    info = describe(feats)
    expert = DOMAINS[info["domain"]].expert
    index = {a: j for j, a in enumerate(info["answers"])}
    y = {s: np.array([index[a] for a in load_answers(feats, s)[1]]) for s in ("train", "test")}
    forms = {s: softmax_forms(np.load(os.path.join(feats, expert, f"{s}_z.npy"))) for s in ("train", "test")}
    out = {"domain": info["domain"], "expert": expert, "seeds": seeds, "train_images": int(len(y["train"])),
           "test_images": int(len(y["test"])), "majority": float(100 * np.bincount(y["test"]).max() / len(y["test"])), "forms": {}}
    for name in forms["train"]:
        scale = StandardScaler().fit(forms["train"][name])
        x = {s: scale.transform(forms[s][name]) for s in forms}
        accuracy = [float(100 * np.mean(MLPClassifier(hidden_layer_sizes=(256,), max_iter=1000, random_state=seed)
                                        .fit(x["train"], y["train"]).predict(x["test"]) == y["test"])) for seed in range(seeds)]
        out["forms"][name] = {"width": int(x["train"].shape[1]), "test_accuracy": float(np.mean(accuracy)),
                              "sd": float(np.std(accuracy)), "distinct_test_rows": int(len(np.unique(forms["test"][name], axis=0)))}
    return out


def extract(name: str, feats: str, device, batch: int = 64, log=print) -> None:
    import torch
    from .extract import NETS, head_info, load_net, load_processor, preprocess, run_auto, run_net

    d = DOMAINS[name]
    labels = load_labels(name)
    parts = split_ids(name, len(labels))
    os.makedirs(feats, exist_ok=True)
    with open(os.path.join(feats, "domain.json"), "w") as f:
        json.dump({"domain": name, "repo": d.repo, "revision": revision(d.repo), "question": d.question,
                   "answers": list(d.answers), "images": len(labels), "expert": d.expert}, f, indent=1)
    for split in SPLITS:
        with open(os.path.join(feats, f"{split}_ids.json"), "w") as f:
            json.dump(parts[split], f)
        with open(os.path.join(feats, f"{split}_answers.json"), "w") as f:
            json.dump([d.answers[labels[i]] for i in parts[split]], f)
    for net_name in d.nets:
        auto = bool(NETS[net_name].get("auto"))
        processor = load_processor(net_name) if auto else None
        net = load_net(net_name, device)
        has_head = NETS[net_name]["head"]
        os.makedirs(os.path.join(feats, net_name), exist_ok=True)
        meta = {"net": net_name, "repo": NETS[net_name]["repo"], "revision": revision(NETS[net_name]["repo"])}
        if has_head:
            meta["head"] = head_info(net)
        with open(os.path.join(feats, net_name, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        kept: dict[str, list[np.ndarray]] = {}
        t0, done = time.time(), 0
        for ims in images(name, batch):
            if auto:
                x = torch.stack([processor(images=im, return_tensors="pt")["pixel_values"][0] for im in ims])
            else:
                x = torch.stack([preprocess(im) for im in ims])
            out = run_auto(net, has_head, x.to(device)) if auto else run_net(net, has_head, x.to(device))
            for kind in ("a", "z") if has_head else ("a",):
                kept.setdefault(kind, []).append(out[kind].float().cpu().numpy())
            done += len(ims)
            if (done // batch) % 20 == 0:
                log(f"{name} {net_name}: {done}/{len(labels)} images, {time.time() - t0:.0f}s")
        for kind, chunks in kept.items():
            values = np.concatenate(chunks).astype(np.float32)
            if len(values) != len(labels):
                raise RuntimeError(f"{name} {net_name}: {len(values)} rows of features for {len(labels)} labels")
            for split in SPLITS:
                np.save(os.path.join(feats, net_name, f"{split}_{kind}.npy"), values[parts[split]])
        log(f"{name} {net_name}: stored, {time.time() - t0:.0f}s")
        del net


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", required=True, choices=list(DOMAINS))
    ap.add_argument("--feats", required=True, help="output directory (one per domain)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--probe", default=None, help="skip the extraction: read the stored directory and write the linear read-out to this file")
    ap.add_argument("--sentences", default=None, help="skip the extraction: write what the text arm's sentence can hold to this file")
    ap.add_argument("--softmax", default=None, help="skip the extraction: write the read-out of the label from the logits, "
                    "from what the softmax keeps and from the sentence's rounded numbers to this file")
    args = ap.parse_args()
    if args.softmax:
        report = softmax_readout(args.feats)
        for form, r in report["forms"].items():
            print(f"{args.domain} {form:14s} width {r['width']:3d}  accuracy {r['test_accuracy']:5.1f}  (sd {r['sd']:.1f})")
        with open(args.softmax, "w") as f:
            json.dump(report, f, indent=1)
        return
    if args.sentences:
        report = sentences(args.feats)
        print(json.dumps(report))
        with open(args.sentences, "w") as f:
            json.dump(report, f, indent=1)
        return
    if args.probe:
        report = probe(args.feats)
        for arm, r in report["arms"].items():
            print(f"{args.domain} {arm:24s} width {r['width']:5d}  accuracy {r['test_accuracy']:5.1f}  (penalty {r['penalty']:g})")
        with open(args.probe, "w") as f:
            json.dump(report, f, indent=1)
        return
    from .extract import pick_device                            # torch: only the extraction needs it

    extract(args.domain, args.feats, pick_device(args.device), args.batch, log=lambda *a: print(*a, flush=True))


if __name__ == "__main__":
    main()

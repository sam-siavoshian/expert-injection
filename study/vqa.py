"""VQAv2 questions on the Karpathy image split, and the VQA accuracy.

A question belongs to the split of its image.  Karpathy's ``val`` and ``test`` images are all COCO val2014 images;
``train`` is train2014 plus the rest of val2014, so it reads both pairs of files.

    python -m study.vqa --root /data/vqa        # downloads the four files (67 MB of archives) and counts the questions
"""
from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import os
import re
import shutil
import sys
import urllib.request
import zipfile
from dataclasses import dataclass

import numpy as np

from .coco import clean_caption, load_split

# The official archives, over HTTPS from the storage endpoint (path-style, as for the COCO images).
URL = "https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/{}.zip"
# archive -> (bytes, SHA-256, the one file it holds).  Sizes are those the endpoint reported on 25 Dec 2026.
ARCHIVES = {
    "v2_Questions_Train_mscoco": (7_239_401, "05a64b6e2582d06d7585f5429674a9a33851878be1bff9f8668cdcf792df611e",
                                  "v2_OpenEnded_mscoco_train2014_questions.json"),
    "v2_Questions_Val_mscoco": (3_494_929, "e71f6c5c3e97a51d050f28243e262b28cd0c48d11a6b4632d769d30d3f93222a",
                                "v2_OpenEnded_mscoco_val2014_questions.json"),
    "v2_Annotations_Train_mscoco": (21_708_861, "fb101bcefe91422c543c2bb6d70af11eb3119d0ff745ae283d09acdf66250853",
                                    "v2_mscoco_train2014_annotations.json"),
    "v2_Annotations_Val_mscoco": (10_518_930, "0caae7c8d1dafd852727f5ac046bc1efca9b72026bd6ffa34fc489f3a7b3291e",
                                  "v2_mscoco_val2014_annotations.json"),
}
MAX_JSON_BYTES = 2 ** 29                       # the largest file unpacks to 356 MB
PARTS = {"train": ("train2014", "val2014"), "val": ("val2014",), "test": ("val2014",)}
ANNOTATORS = 10
EVAL_PER_IMAGE = 2                             # questions per image in the fixed evaluation subsample


@dataclass(frozen=True)
class Question:
    question_id: int
    image_id: int
    question: str
    answer: str                  # the most common human answer: the training target
    answers: tuple[str, ...]     # the ten human answers, as written


def instruction(question: str) -> str:
    return f"Answer the question about the image with a single word or short phrase. Question: {question}"


def fetch_vqa(root: str) -> int:
    """Download the question and annotation files that are not yet under ``root``.  Returns how many were downloaded."""
    os.makedirs(root, exist_ok=True)
    done = 0
    for name, (size, sha256, member) in ARCHIVES.items():
        dest = os.path.join(root, member)
        if os.path.exists(dest):
            continue
        with urllib.request.urlopen(URL.format(name), timeout=120) as resp:  # noqa: S310 (fixed https host)
            data = resp.read(size + 1)
        if len(data) != size or hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError(f"{name}.zip: size or checksum differs from the archive this code was written for")
        # Only the expected file is read from the archive, and it is written under its fixed name.
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            info = archive.getinfo(member)
            if info.file_size > MAX_JSON_BYTES:
                raise ValueError(f"{member}: larger than {MAX_JSON_BYTES} bytes")
            with archive.open(info) as src, open(dest + ".part", "wb") as out:
                shutil.copyfileobj(src, out)
        os.replace(dest + ".part", dest)
        done += 1
    return done


def _answer_text(obj: dict):
    """JSON hook: an annotator's entry becomes its answer text as soon as it is parsed, so the annotations never sit
    in memory as millions of small dictionaries."""
    return sys.intern(obj["answer"]) if "answer_id" in obj else obj


def load_vqa(split: str, root: str, limit: int | None = None, per_image: int | None = None, seed: int = 0) -> list[Question]:
    """Questions about the images of a split, sorted by image id, then question id.

    ``limit`` keeps the questions of the first ``limit`` images of the split.  ``per_image`` keeps at most that many
    questions of each image: a draw that depends only on ``seed`` and the image id.
    """
    if split not in PARTS:
        raise ValueError(f"unknown split {split!r}; expected one of {sorted(PARTS)}")
    if per_image is not None and per_image < 1:
        raise ValueError("per_image must be at least 1")
    wanted = {im.cocoid for im in load_split(split, limit)}
    rows: list[Question] = []
    for part in PARTS[split]:
        with open(os.path.join(root, f"v2_OpenEnded_mscoco_{part}_questions.json")) as f:
            asked = {q["question_id"]: (q["image_id"], q["question"]) for q in json.load(f)["questions"]}
        with open(os.path.join(root, f"v2_mscoco_{part}_annotations.json")) as f:
            annotations = json.load(f, object_hook=_answer_text)["annotations"]
        if len(annotations) != len(asked) or any(a["question_id"] not in asked for a in annotations):
            raise ValueError(f"{part}: questions and annotations do not cover the same questions")
        for a in annotations:
            image_id, question = asked[a["question_id"]]
            if image_id != a["image_id"]:
                raise ValueError(f"question {a['question_id']} is about different images in the two files")
            if image_id not in wanted:
                continue
            row = Question(int(a["question_id"]), int(image_id), clean_caption(question),
                           clean_caption(a["multiple_choice_answer"]), tuple(a["answers"]))
            humans = len(row.answers) == ANNOTATORS and all(isinstance(h, str) for h in row.answers)
            if not (row.question and row.answer and humans):
                raise ValueError(f"question {row.question_id} lacks its text, its answer or its {ANNOTATORS} human answers")
            rows.append(row)
    rows.sort(key=lambda q: (q.image_id, q.question_id))
    if len({q.question_id for q in rows}) != len(rows):
        raise ValueError(f"duplicate question ids in split {split}")
    if per_image is None:
        return rows
    kept: list[Question] = []
    for image_id, group in itertools.groupby(rows, key=lambda q: q.image_id):
        group = list(group)
        picks = np.random.RandomState([seed, image_id]).permutation(len(group))[:per_image]
        kept.extend(group[j] for j in sorted(picks))
    return kept


# The accuracy below reproduces the official evaluation code (vqaEval.py of the VQA authors' Python tools): the three
# tables, the punctuation list and the two regular expressions are copied from it, and so is its control flow,
# including what looks accidental there (the first look-around of the period expression never fails; the flag
# re.UNICODE is passed where the count of substitutions is expected, which is 32; unanimous human answers switch
# the normalisation off).  Not reproduced: the breakdown by question and answer type, and rounding to two decimals.
_CONTRACTIONS = {
    "aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've", "couldnt": "couldn't",
    "couldn'tve": "couldn't've", "couldnt've": "couldn't've", "didnt": "didn't", "doesnt": "doesn't", "dont": "don't",
    "hadnt": "hadn't", "hadnt've": "hadn't've", "hadn'tve": "hadn't've", "hasnt": "hasn't", "havent": "haven't",
    "hed": "he'd", "hed've": "he'd've", "he'dve": "he'd've", "hes": "he's", "howd": "how'd", "howll": "how'll",
    "hows": "how's", "Id've": "I'd've", "I'dve": "I'd've", "Im": "I'm", "Ive": "I've", "isnt": "isn't", "itd": "it'd",
    "itd've": "it'd've", "it'dve": "it'd've", "itll": "it'll", "let's": "let's", "maam": "ma'am", "mightnt": "mightn't",
    "mightnt've": "mightn't've", "mightn'tve": "mightn't've", "mightve": "might've", "mustnt": "mustn't",
    "mustve": "must've", "neednt": "needn't", "notve": "not've", "oclock": "o'clock", "oughtnt": "oughtn't",
    "ow's'at": "'ow's'at", "'ows'at": "'ow's'at", "'ow'sat": "'ow's'at", "shant": "shan't", "shed've": "she'd've",
    "she'dve": "she'd've", "she's": "she's", "shouldve": "should've", "shouldnt": "shouldn't",
    "shouldnt've": "shouldn't've", "shouldn'tve": "shouldn't've", "somebody'd": "somebodyd",
    "somebodyd've": "somebody'd've", "somebody'dve": "somebody'd've", "somebodyll": "somebody'll",
    "somebodys": "somebody's", "someoned": "someone'd", "someoned've": "someone'd've", "someone'dve": "someone'd've",
    "someonell": "someone'll", "someones": "someone's", "somethingd": "something'd", "somethingd've": "something'd've",
    "something'dve": "something'd've", "somethingll": "something'll", "thats": "that's", "thered": "there'd",
    "thered've": "there'd've", "there'dve": "there'd've", "therere": "there're", "theres": "there's", "theyd": "they'd",
    "theyd've": "they'd've", "they'dve": "they'd've", "theyll": "they'll", "theyre": "they're", "theyve": "they've",
    "twas": "'twas", "wasnt": "wasn't", "wed've": "we'd've", "we'dve": "we'd've", "weve": "we've", "werent": "weren't",
    "whatll": "what'll", "whatre": "what're", "whats": "what's", "whatve": "what've", "whens": "when's",
    "whered": "where'd", "wheres": "where's", "whereve": "where've", "whod": "who'd", "whod've": "who'd've",
    "who'dve": "who'd've", "wholl": "who'll", "whos": "who's", "whove": "who've", "whyll": "why'll", "whyre": "why're",
    "whys": "why's", "wont": "won't", "wouldve": "would've", "wouldnt": "wouldn't", "wouldnt've": "wouldn't've",
    "wouldn'tve": "wouldn't've", "yall": "y'all", "yall'll": "y'all'll", "y'allll": "y'all'll", "yall'd've": "y'all'd've",
    "y'alld've": "y'all'd've", "y'all'dve": "y'all'd've", "youd": "you'd", "youd've": "you'd've", "you'dve": "you'd've",
    "youll": "you'll", "youre": "you're", "youve": "you've"}
_NUMBERS = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
            "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
_ARTICLES = ("a", "an", "the")
_PUNCT = (";", "/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-", ">", "<", "@", "`", ",", "?", "!")
_PERIOD = re.compile(r"(?!<=\d)(\.)(?!\d)")
_COMMA = re.compile(r"(\d)(\,)(\d)")


def normalise(text: str) -> str:
    """The official answer normalisation: punctuation, then lower case, number words, articles and contractions."""
    out, thousands = text, _COMMA.search(text) is not None
    for p in _PUNCT:                               # dropped next to a space or when the text has a 1,000-style number
        out = out.replace(p, "" if thousands or p + " " in text or " " + p in text else " ")
    out = _PERIOD.sub("", out, count=int(re.UNICODE))
    words = [_NUMBERS.get(w, w) for w in out.lower().split()]
    return " ".join(_CONTRACTIONS.get(w, w) for w in words if w not in _ARTICLES)


def _one_line(text: str) -> str:
    return text.replace("\n", " ").replace("\t", " ").strip()


def accuracy(answer: str, humans: tuple[str, ...]) -> float:
    """VQA accuracy of one answer: min(1, matching humans / 3), averaged over leaving each annotator out in turn."""
    answer, humans = _one_line(answer), [_one_line(h) for h in humans]
    if len(set(humans)) > 1:                       # as in the official code: unanimous answers are compared as written
        answer, humans = normalise(answer), [normalise(h) for h in humans]
    hits = [h == answer for h in humans]
    return sum(min(1, (sum(hits) - hit) / 3) for hit in hits) / len(hits)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="directory for the four JSON files (outside the repository)")
    args = ap.parse_args()
    print(f"downloaded {fetch_vqa(args.root)} files to {args.root}")
    for split in PARTS:
        rows = load_vqa(split, args.root)
        print(f"{split}: {len(rows)} questions about {len({q.image_id for q in rows})} images")


if __name__ == "__main__":
    main()

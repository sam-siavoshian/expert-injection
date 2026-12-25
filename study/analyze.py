"""Content of the generated captions beyond CIDEr: which objects they name, and how varied they are.  No GPU.

    python -m study.analyze --instances ~/.cache/coco/annotations --fetch-instances
    python -m study.analyze --runs /data/runs/gate --split test --out analysis.json --compare nsfw_hidden none

For every arm found under ``--runs`` (the same run directories ``study.score`` reads):

* Object mentions against the COCO instance annotations.  Per image, the set of the 80 COCO categories annotated
  in it is compared with the set of categories its caption names (``mentions``: whole words, simple plurals, the
  synonym table below).  Precision, recall and F1 are micro-averaged: counts are summed over images first.
* Caption statistics: mean length, distinct captions, share of the single most frequent caption, vocabulary.
* With ``--spice``, SPICE through the COCO toolkit.  It needs Java and two Stanford CoreNLP jars that the toolkit
  does not ship; when they are missing the flag stops with the command that fetches them instead of downloading.

The first human reference of every image is scored the same way as a ceiling (``REFERENCE``).  Intervals and
``--compare`` differences come from ``study.score.paired_bootstrap`` over images.  A micro-averaged score is a
ratio of sums, so each image enters through ``ratio_terms``: one number per image whose mean is that ratio.

Limits of the mention detector: it reads words, not meaning.  "glass", "computer", "bag", "desk" and a bare
"baseball" are left out as too ambiguous, a singular "orange" counts only where it reads as a noun, and every
"table" counts as COCO's "dining table".  The same detector scores every arm and the human reference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import urllib.request
import zipfile
from collections import Counter

import numpy as np

from .cider import simple_tokens
from .coco import Image, load_split
from .score import BOOTSTRAP_DRAWS, load_runs, paired_bootstrap

REFERENCE = "human_first_reference"
DEFAULT_INSTANCES = os.path.join("~", ".cache", "coco", "annotations")

# The official annotation archive, over HTTPS from the storage endpoint (the bucket's own host name has no valid
# certificate).  Size and digest are those of the archive served on 25 Dec 2026.
ARCHIVE_URL = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2014.zip"
ARCHIVE_BYTES = 252_872_794
ARCHIVE_SHA256 = "031296bbc80c45a1d1f76bf9a90ead27e94e99ec629208449507a4917a3bf009"
ARCHIVE_MEMBERS = {"train2014": "annotations/instances_train2014.json", "val2014": "annotations/instances_val2014.json"}
MAX_MEMBER_BYTES = 2 ** 30

SPICE_FETCH = 'python -c "from pycocoevalcap.spice.get_stanford_models import get_stanford_models as get; get()"'

# The 80 COCO categories and the words that count as naming them.  Plurals in -s, -es, -ies and -ves are found
# from the singular; phrases are matched before single words, so "hot dog" is not a dog.  The table was checked on
# the human captions of the validation split only: a synonym that named an object absent from the image in more
# than 30% of its uses there was dropped (desk, baby, adult, mother, passenger, subway, glove, bagel, panda...).
SYNONYMS: dict[str, str] = {
    "person": (
        "man, men, woman, women, boy, girl, people, child, children, kid, lady, guy, toddler, infant, teenager, teen, "
        "gentleman, gentlemen, male, female, someone, somebody, player, skier, surfer, snowboarder, skateboarder, "
        "skater, rider, biker, cyclist, bicyclist, motorcyclist, pedestrian, batter, catcher, umpire, goalie, "
        "athlete, swimmer, runner, jockey, cowboy, pilot, chef, waiter, waitress, worker, officer, policeman, cop, "
        "fireman, firefighter, soldier, student, tourist, spectator, crowd, audience, bride, groom, father, mom, dad, "
        "daughter, son, brother, sister, husband, wife, friend, girlfriend, boyfriend, businessman, businesswoman, "
        "fisherman"
    ),
    "bicycle": "bike, unicycle, tricycle, bmx",
    "car": "automobile, sedan, suv, taxi, cab, van, minivan, jeep, convertible, hatchback, limousine, limo",
    "motorcycle": "motorbike, motor bike, motor cycle, moped, scooter, dirt bike, harley",
    "airplane": "plane, jet, aircraft, airliner, jetliner, air plane, aeroplane, biplane, seaplane",
    "bus": "busses, minibus, double decker",
    "train": (
        "locomotive, tram, streetcar, trolley, railcar, caboose, monorail, steam engine, train car, cable car, street "
        "car, rail car, box car, subway car, trolley car"
    ),
    "truck": "pickup, lorry, firetruck, fire engine",
    "boat": (
        "ship, sailboat, canoe, kayak, yacht, ferry, rowboat, motorboat, speedboat, tugboat, vessel, barge, gondola, "
        "dinghy"
    ),
    "traffic light": "traffic signal, stop light, stoplight",
    "fire hydrant": "hydrant, fire plug",
    "stop sign": "",
    "parking meter": "meter",
    "bench": "",
    "bird": (
        "seagull, gull, duck, duckling, goose, geese, pigeon, dove, parrot, parakeet, owl, eagle, hawk, swan, "
        "pelican, penguin, rooster, crow, raven, sparrow, flamingo, ostrich, peacock, heron, egret, stork, "
        "hummingbird, finch, robin, bluebird, cockatoo, macaw, toucan, vulture, woodpecker, seabird"
    ),
    "cat": "kitten, kitty, tabby, feline",
    "dog": (
        "puppy, pup, doggy, doggie, canine, hound, poodle, terrier, labrador, bulldog, pug, retriever, chihuahua, "
        "husky, dachshund, collie, beagle, corgi, spaniel, greyhound, pitbull, mutt, german shepherd"
    ),
    "horse": "pony, stallion, mare, foal, colt, racehorse, horseback",
    "sheep": "lamb, ewe, ram, goat",
    "cow": "cattle, bull, calf, ox, oxen, heifer, longhorn, buffalo",
    "elephant": "",
    "bear": "grizzly",
    "zebra": "",
    "giraffe": "",
    "backpack": "back pack, knapsack, rucksack",
    "umbrella": "parasol",
    "handbag": "hand bag, purse, shoulder bag, tote",
    "tie": "necktie, bowtie",
    "suitcase": "suit case, luggage, baggage, briefcase",
    "frisbee": "frisbie, frisby, disc",
    "skis": "ski",
    "snowboard": "snow board",
    "sports ball": "ball",
    "kite": "",
    "baseball bat": "bat",
    "baseball glove": "mitt",
    "skateboard": "skate board",
    "surfboard": "surf board, boogie board, body board, bodyboard, paddle board, paddleboard, wakeboard",
    "tennis racket": "racket, racquet",
    "bottle": "",
    "wine glass": "wineglass, glass of wine, champagne glass, champagne flute, goblet",
    "cup": "mug, teacup",
    "fork": "",
    "knife": "",
    "spoon": "",
    "bowl": "",
    "banana": "",
    "apple": "",
    "sandwich": "burger, hamburger, cheeseburger, panini",
    "orange": "tangerine, clementine, mandarin",
    "broccoli": "brocolli, broccolli",
    "carrot": "",
    "hot dog": "hotdog",
    "pizza": "",
    "donut": "doughnut",
    "cake": "cupcake, cheesecake",
    "chair": "armchair, stool, highchair",
    "couch": "sofa, loveseat, futon",
    "potted plant": "houseplant, house plant, potted flower, potted tree",
    "bed": "",
    "dining table": "table",
    "toilet": "urinal, commode",
    "tv": "television, monitor, tv set, flat screen",
    "laptop": "lap top, macbook, apple laptop",
    "mouse": "mice",
    "remote": "controller, wiimote",
    "keyboard": "",
    "cell phone": "phone, cellphone, smartphone, iphone, mobile phone",
    "microwave": "",
    "oven": "stove, stovetop, stove top",
    "toaster": "",
    "sink": "washbasin",
    "refrigerator": "fridge, freezer",
    "book": "textbook, notebook",
    "clock": "",
    "vase": "",
    "scissors": "scissor, shears",
    "teddy bear": "teddy, teddybear, stuffed bear, stuffed animal, plush bear",
    "hair drier": "hair dryer, hairdryer, hairdrier, blow dryer, blowdryer",
    "toothbrush": "tooth brush",
}
CATEGORIES = tuple(SYNONYMS)
# Phrases that contain a category word without naming the object.
NOT_A_MENTION = ("train track", "train station", "bus stop", "bus station", "phone booth", "flower bed", "truck bed",
                 "orange juice", "apple computer")
_LETTERS = re.compile(r"[a-z]+")
_COLOURS = frozenset("white black red yellow green blue brown grey gray pink purple tan".split())
_AFTER_A_NOUN = frozenset(("a an the and or on in with is are sits sitting next to that at by near of from for while "
                           "slice slices").split())


def _lookup() -> dict[str, str | None]:
    """Word or phrase -> category (None for the phrases that name nothing)."""
    table: dict[str, str | None] = {p: None for p in NOT_A_MENTION}
    for category, synonyms in SYNONYMS.items():
        for term in [category] + [s.strip() for s in synonyms.split(",") if s.strip()]:
            if table.setdefault(term, category) != category:
                raise ValueError(f"{term!r} is listed for two categories")
    return table


_LOOKUP = _lookup()
_WORDS = frozenset(w for term in _LOOKUP for w in term.split())
_MAX_PHRASE = max(len(term.split()) for term in _LOOKUP)


def singular(word: str) -> str:
    """The word itself, or its singular when that is a word of the synonym table ("buses" -> "bus")."""
    if word in _WORDS:
        return word
    tries = []
    if word.endswith("ies"):
        tries.append(word[:-3] + "y")
    if word.endswith("ves"):
        tries += [word[:-3] + "f", word[:-3] + "fe"]
    if word.endswith(("ses", "xes", "zes", "ches", "shes")):
        tries.append(word[:-2])
    if word.endswith("s"):
        tries.append(word[:-1])
    return next((t for t in tries if t in _WORDS), word)


def _orange_is_a_noun(raw: list[str], i: int) -> bool:
    """A singular "orange" is the fruit at the end of a caption or before a function word, not before a noun
    ("an orange cat") or as one of two colours ("orange and white")."""
    after = raw[i + 1:i + 3]
    if not after:
        return True
    if after[0] in ("and", "or"):
        return len(after) > 1 and after[1] not in _COLOURS
    return after[0] in _AFTER_A_NOUN


def mentions(caption: str) -> set[str]:
    """COCO categories named in a caption: lower-cased, split on non-letters, longest phrase first."""
    raw = _LETTERS.findall(caption.lower())
    words = [singular(w) for w in raw]
    found: set[str] = set()
    i = 0
    while i < len(words):
        for n in range(min(_MAX_PHRASE, len(words) - i), 0, -1):
            term = " ".join(words[i:i + n])
            if term in _LOOKUP:
                if _LOOKUP[term] is not None and not (raw[i] == "orange" and n == 1 and not _orange_is_a_noun(raw, i)):
                    found.add(_LOOKUP[term])
                i += n
                break
        else:
            i += 1
    return found


def object_counts(captions: list[str], present: list[set[str]]) -> dict[str, np.ndarray]:
    """Per image: categories named, categories annotated, and how many of the named ones are annotated."""
    if len(captions) != len(present):
        raise ValueError(f"{len(captions)} captions for {len(present)} images")
    named = [mentions(c) for c in captions]
    return {"true_positives": np.array([len(m & p) for m, p in zip(named, present)], dtype=np.float64),
            "mentioned": np.array([len(m) for m in named], dtype=np.float64),
            "present": np.array([len(p) for p in present], dtype=np.float64)}


def ratio_terms(num: np.ndarray, den: np.ndarray) -> np.ndarray | None:
    """One number per image whose mean is exactly sum(num) / sum(den), so that a ratio of sums can go through a
    bootstrap of means: r + (num - r * den) / mean(den), the first-order (delta method) term of each image.
    None when the denominator is zero everywhere (the ratio is undefined)."""
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    if num.shape != den.shape or num.ndim != 1 or len(num) == 0:
        raise ValueError("numerators and denominators must be two vectors of the same, non-zero length")
    if den.sum() <= 0:
        return None
    r = num.sum() / den.sum()
    return r + (num - r * den) / den.mean()


def object_scores(counts: dict[str, np.ndarray], draws: int = BOOTSTRAP_DRAWS) -> tuple[dict, dict]:
    """Micro precision, recall and F1 with 95% intervals over images, and their per-image terms."""
    tp, named, present = counts["true_positives"], counts["mentioned"], counts["present"]
    per_image = {"precision": ratio_terms(tp, named), "recall": ratio_terms(tp, present),
                 "f1": ratio_terms(2 * tp, named + present)}
    out: dict = {k: int(v.sum()) for k, v in counts.items()}
    out["images_without_mention"] = int((named == 0).sum())
    for name, terms in per_image.items():
        out[name] = None if terms is None else float(terms.mean())
        out[name + "_ci95"] = None if terms is None else paired_bootstrap(terms, np.zeros(len(terms)), draws)["ci95"]
    return out, per_image


def caption_stats(captions: list[str]) -> dict:
    """Length, variety and the share of the single most frequent caption (1.0 for an arm that always says the same)."""
    if not captions:
        raise ValueError("no captions")
    words = [simple_tokens(c) for c in captions]
    top, top_n = Counter(captions).most_common(1)[0]
    return {"mean_words": float(np.mean([len(w) for w in words])), "distinct_captions": len(set(captions)),
            "most_frequent_caption": top, "most_frequent_fraction": top_n / len(captions),
            "vocabulary": len({w for ws in words for w in ws})}


def load_objects(instances: str, images: list[Image]) -> dict[str, set[str]]:
    """COCO id -> categories annotated in the image, from ``instances_<train2014|val2014>.json`` under ``instances``."""
    out: dict[str, set[str]] = {}
    for folder in sorted({im.folder for im in images}):
        path = os.path.join(instances, f"instances_{folder}.json")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} is missing; fetch it with: "
                                    f"python -m study.analyze --instances {instances} --fetch-instances")
        with open(path) as f:
            data = json.load(f)
        parts = ("images", "annotations", "categories")
        if not isinstance(data, dict) or not all(isinstance(data.get(k), list) for k in parts):
            raise ValueError(f"{path} is not a COCO instances file")
        names = {c["id"]: c["name"] for c in data["categories"]}
        unknown = sorted(set(names.values()) - set(CATEGORIES))
        if unknown:
            raise ValueError(f"{path} has categories without a synonym entry: {unknown}")
        wanted = {im.cocoid for im in images if im.folder == folder}
        absent = sorted(wanted - {im["id"] for im in data["images"]})
        if absent:
            raise ValueError(f"{path} does not list {len(absent)} of the images, for example {absent[:3]}")
        out.update({str(i): set() for i in wanted})                  # an image without objects is listed, with none
        for a in data["annotations"]:
            if a["image_id"] in wanted:
                out[str(a["image_id"])].add(names[a["category_id"]])
    return out


def download_archive(dest: str, url: str = ARCHIVE_URL, size: int = ARCHIVE_BYTES,
                     sha256: str = ARCHIVE_SHA256) -> None:
    """Download the annotation archive to ``dest``; it must have exactly the expected size and digest."""
    if not url.startswith("https://"):
        raise ValueError(f"refusing to download over anything but HTTPS: {url}")
    part, digest, written = dest + ".part", hashlib.sha256(), 0
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(part, "wb") as f:  # noqa: S310 (https checked above)
            if not resp.geturl().startswith("https://"):
                raise ValueError(f"{url} redirected away from HTTPS")
            while chunk := resp.read(2 ** 20):
                written += len(chunk)
                if written > size:
                    raise ValueError(f"{url}: larger than the expected {size} bytes")
                digest.update(chunk)
                f.write(chunk)
        if written != size or digest.hexdigest() != sha256:
            raise ValueError(f"{url}: {written} bytes with sha256 {digest.hexdigest()}, "
                             f"expected {size} bytes with {sha256}")
        os.replace(part, dest)
    finally:
        if os.path.exists(part):
            os.remove(part)


def extract_instances(archive: str, out_dir: str) -> list[str]:
    """Extract the two instance files, and nothing else, from the archive into ``out_dir``.

    Only the two expected member names are read and the output names are fixed here, so no name in the archive
    can choose where a file is written."""
    written = []
    with zipfile.ZipFile(archive) as zf:
        for folder, member in ARCHIVE_MEMBERS.items():
            try:
                info = zf.getinfo(member)
            except KeyError:
                raise ValueError(f"{archive} has no member {member}") from None
            if info.is_dir() or not 0 < info.file_size <= MAX_MEMBER_BYTES:
                raise ValueError(f"{member}: unexpected size {info.file_size}")
            dest = os.path.join(out_dir, f"instances_{folder}.json")
            part = dest + ".part"
            try:
                with zf.open(info) as src, open(part, "wb") as f:     # yields at most the declared size, checked above
                    shutil.copyfileobj(src, f, 2 ** 20)
                os.replace(part, dest)
            finally:
                if os.path.exists(part):
                    os.remove(part)
            written.append(dest)
    return written


def fetch_instances(out_dir: str) -> list[str]:
    """Make sure both instance files are under ``out_dir`` (a 253 MB download, 493 MB kept).  Returns the files
    written, none when both were already there."""
    if all(os.path.isfile(os.path.join(out_dir, f"instances_{folder}.json")) for folder in ARCHIVE_MEMBERS):
        return []
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        archive = os.path.join(tmp, "annotations_trainval2014.zip")
        download_archive(archive)
        return extract_instances(archive, out_dir)


def spice_scorer():
    """The COCO toolkit's SPICE class, once Java and the CoreNLP jars are known to be there.  Never downloads: the
    toolkit would fetch missing jars by itself, so missing jars are an error here."""
    if shutil.which("java") is None:
        raise RuntimeError("SPICE needs Java")
    try:
        from pycocoevalcap.spice import get_stanford_models as models
        from pycocoevalcap.spice.spice import Spice
    except ImportError as e:
        raise RuntimeError("SPICE needs the pycocoevalcap package") from e
    lib = os.path.join(models.SPICEDIR, models.SPICELIB)
    missing = [j for j in (f"{models.JAR}.jar", f"{models.JAR}-models.jar") if not os.path.isfile(os.path.join(lib, j))]
    if missing:
        raise RuntimeError(f"SPICE needs {' and '.join(missing)} in {lib}, which the toolkit does not ship.  Fetch "
                           f"them once (about 400 MB over plain HTTP from nlp.stanford.edu, unverified) with:\n"
                           f"  {SPICE_FETCH}")
    return Spice


def spice_scores(refs: dict[str, list[str]], cands: dict[str, str]) -> dict[str, float]:
    """SPICE F-score (x100) per image through the COCO toolkit."""
    if set(refs) != set(cands):
        raise ValueError("candidates and references cover different images")
    keys = sorted(refs)
    _, per_image = spice_scorer()().compute_score({k: list(refs[k]) for k in keys}, {k: [cands[k]] for k in keys})
    if len(per_image) != len(keys):
        raise RuntimeError(f"SPICE returned {len(per_image)} scores for {len(keys)} images")
    return {k: 100.0 * float(np.nan_to_num(s["All"]["f"])) for k, s in zip(keys, per_image)}


def analyze_runs(runs: dict[str, dict], split: str, instances: str, draws: int = BOOTSTRAP_DRAWS,
                 spice: bool = False) -> dict:
    """Per arm (and for the first human reference): object scores, caption statistics and per-image vectors in a
    fixed image order."""
    if not runs:
        raise ValueError("no finished runs found")
    if REFERENCE in runs:
        raise ValueError(f"an arm cannot be called {REFERENCE}")
    if spice:
        spice_scorer()                                        # stop now, not after the annotations are read
    keys = sorted(next(iter(runs.values()))["gens"], key=int)
    for arm, r in runs.items():
        if sorted(r["gens"], key=int) != keys:
            raise ValueError(f"{arm} was evaluated on different images")
        if not all(isinstance(c, str) for c in r["gens"].values()):
            raise ValueError(f"{arm} has a caption that is not text")
    by_id = {str(im.cocoid): im for im in load_split(split)}
    unknown = [k for k in keys if k not in by_id]
    if unknown:
        raise ValueError(f"{len(unknown)} scored images are not in split {split}, for example {unknown[:3]}")
    objects = load_objects(instances, [by_id[k] for k in keys])
    present = [objects[k] for k in keys]
    captions = {arm: [r["gens"][k] for k in keys] for arm, r in runs.items()}
    captions[REFERENCE] = [by_id[k].captions[0] for k in keys]
    out = {"split": split, "images": len(keys), "instances": instances, "bootstrap_draws": draws,
           "mean_categories_per_image": float(np.mean([len(p) for p in present])), "arms": {}, "_per_image": {}}
    for arm, caps in captions.items():
        scores, per_image = object_scores(object_counts(caps, present), draws)
        per_image["words"] = np.array([len(simple_tokens(c)) for c in caps], dtype=np.float64)
        out["arms"][arm] = {"objects": scores, "captions": caption_stats(caps)}
        if spice and arm != REFERENCE:                        # the reference would be scored against itself
            by_key = spice_scores({k: list(by_id[k].captions) for k in keys}, dict(zip(keys, caps)))
            per_image["spice"] = np.array([by_key[k] for k in keys])
            out["arms"][arm]["spice"] = float(per_image["spice"].mean())
        out["_per_image"][arm] = per_image
    return out


def compare(scores: dict, a: str, b: str, draws: int = BOOTSTRAP_DRAWS) -> dict:
    """Paired differences a - b over images for every per-image vector both have (None where one is undefined)."""
    per = scores["_per_image"]
    for arm in (a, b):
        if arm not in per:
            raise ValueError(f"unknown arm {arm!r}; found {sorted(per)}")
    out = {}
    for name in per[a]:
        if name in per[b]:
            undefined = per[a][name] is None or per[b][name] is None
            out[name] = None if undefined else paired_bootstrap(per[a][name], per[b][name], draws)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=None, help="directory of run directories <arm>_s<seed>")
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--instances", default=DEFAULT_INSTANCES,
                    help="directory with instances_val2014.json and instances_train2014.json")
    ap.add_argument("--fetch-instances", action="store_true",
                    help="download the two instance files into --instances if they are missing")
    ap.add_argument("--compare", nargs=2, action="append", default=[], metavar=("ARM_A", "ARM_B"),
                    help=f"paired difference A - B; {REFERENCE} is the first human caption")
    ap.add_argument("--spice", action="store_true", help="also SPICE (needs Java and the CoreNLP jars)")
    ap.add_argument("--draws", type=int, default=BOOTSTRAP_DRAWS, help="bootstrap draws")
    ap.add_argument("--out", default=None, help="write the analysis as JSON")
    args = ap.parse_args(argv)
    if args.runs is None and not args.fetch_instances:
        ap.error("give --runs to analyse, --fetch-instances to download the annotations, or both")
    if args.draws < 1:
        ap.error("--draws must be positive")
    instances = os.path.expanduser(args.instances)
    if args.fetch_instances:
        new = fetch_instances(instances)
        names = ", ".join(os.path.basename(p) for p in new)
        print(f"{instances}: " + (f"wrote {names}" if new else "both instance files are already there"))
    if args.runs is None:
        return
    if not os.path.isdir(args.runs):
        ap.error(f"--runs {args.runs} is not a directory")
    scores = analyze_runs(load_runs(args.runs, args.split, args.seed), args.split, instances, args.draws, args.spice)
    report = {k: v for k, v in scores.items() if not k.startswith("_")}
    print(f"{args.split}: {scores['images']} images, {scores['mean_categories_per_image']:.2f} categories each")
    print(f"{'arm':34s} {'precision':>9s} {'recall':>7s} {'F1':>6s} {'words':>6s} {'distinct':>9s} {'top share':>9s} "
          f"{'vocab':>6s}" + (f" {'SPICE':>6s}" if args.spice else ""))

    def pct(v: float | None) -> str:
        return "n/a" if v is None else f"{100 * v:.1f}"

    for arm, s in sorted(scores["arms"].items(), key=lambda kv: -(kv[1]["objects"]["f1"] or 0.0)):
        o, c = s["objects"], s["captions"]
        print(f"{arm:34s} {pct(o['precision']):>9s} {pct(o['recall']):>7s} {pct(o['f1']):>6s} {c['mean_words']:6.1f} "
              f"{c['distinct_captions']:9d} {pct(c['most_frequent_fraction']):>9s} {c['vocabulary']:6d}"
              + (f" {s['spice']:6.2f}" if "spice" in s else ""))
    report["comparisons"] = {}
    for a, b in args.compare:
        report["comparisons"][f"{a} - {b}"] = compare(scores, a, b, args.draws)
        print(f"{a} - {b}: {json.dumps(report['comparisons'][f'{a} - {b}'])}")
    if args.out:
        with open(args.out + ".tmp", "w") as f:
            json.dump(report, f, indent=1)
        os.replace(args.out + ".tmp", args.out)


if __name__ == "__main__":
    main()

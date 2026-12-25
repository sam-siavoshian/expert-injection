"""Tests of the caption content analysis.  Run with:  python -m pytest tests/test_analyze.py -q

No network and no download: the runs, the caption index and the instance annotations are made up here.
"""
import hashlib
import io
import json
import os
import sys
import zipfile

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from study import analyze as A                                                  # noqa: E402
from study.coco import Image                                                    # noqa: E402
from study.score import paired_bootstrap                                        # noqa: E402

PRESENT = {1: {"person", "dog"}, 2: {"cat", "couch", "tv"}, 3: set(), 4: {"pizza", "cup", "dining table"}}
GOOD = {1: "A man walks two dogs.", 2: "A dog on a couch.", 3: "An empty street.", 4: "A pizza on a table."}
HUMAN = {1: "A person with a dog.", 2: "A cat sleeps on the sofa by the television.", 3: "A quiet road.",
         4: "Pizza and a mug."}


# ---------------------------------------------------------------- the mention detector

def test_table_covers_the_80_categories_and_every_term_is_found():
    assert len(A.CATEGORIES) == 80 and {"person", "traffic light", "hair drier", "tv", "skis"} <= set(A.CATEGORIES)
    for term, category in A._LOOKUP.items():
        expected = set() if category is None else {category}
        assert A.mentions(f"Two {term} on it.") == expected, term


def test_plurals():
    assert A.mentions("Buses, knives, ladies and sandwiches") == {"bus", "knife", "person", "sandwich"}
    assert A.mentions("men, women, children, mice and geese") == {"person", "mouse", "bird"}
    assert A.mentions("Two wine glasses, some toothbrushes, three couches") == {"wine glass", "toothbrush", "couch"}
    words = ("skis", "scissors", "bus", "ponies", "calves", "skies")
    assert [A.singular(w) for w in words] == ["skis", "scissors", "bus", "pony", "calf", "skies"]
    assert A.mentions("blue skies over the grass; she wears glasses") == set()   # not skis, not a wine glass


def test_phrases_win_over_the_words_inside_them():
    assert A.mentions("Two hot dogs next to a teddy bear") == {"hot dog", "teddy bear"}
    assert A.mentions("Traffic lights, a stop sign, a fire hydrant") == {"traffic light", "stop sign", "fire hydrant"}
    assert A.mentions("A cable car passes a dirt bike") == {"train", "motorcycle"}
    assert A.mentions("A glass of wine by the computer mouse") == {"wine glass", "mouse"}
    assert A.mentions("Empty train tracks by a bus stop") == set()
    assert A.mentions("a train on train tracks") == {"train"}
    assert A.mentions("light traffic at the stop") == set()


def test_synonyms():
    assert A.mentions("A lady and a guy on a sofa watching television") == {"person", "couch", "tv"}
    assert A.mentions("A surfer, a skier and a kid with a cellphone") == {"person", "cell phone"}
    assert A.mentions("A PUPPY, a kitten & a pony!") == {"dog", "cat", "horse"}
    assert A.mentions("") == set() and A.mentions("12345 ...") == set()


def test_words_are_matched_whole():
    assert A.mentions("A personal trainer impersonates a salesperson") == set()
    assert A.mentions("A carpet, a catalog, a cartoon and a scarf") == set()
    assert A.mentions("bedroom doghouse bookshelf") == set()
    assert A.mentions("A person's dog.") == {"person", "dog"}


def test_orange_is_a_fruit_only_where_it_reads_as_a_noun():
    assert A.mentions("An orange cat on an orange and white blanket") == {"cat"}
    assert A.mentions("An orange and a banana") == {"orange", "banana"}
    assert A.mentions("A bowl with an orange") == {"bowl", "orange"}
    assert A.mentions("Oranges in orange juice colours") == {"orange"}


# ---------------------------------------------------------------- scores

def test_precision_and_recall_on_a_small_example():
    counts = A.object_counts([GOOD[i] for i in PRESENT], list(PRESENT.values()))
    assert counts["true_positives"].tolist() == [2, 1, 0, 2]
    assert counts["mentioned"].tolist() == [2, 2, 0, 2] and counts["present"].tolist() == [2, 3, 0, 3]
    scores, per_image = A.object_scores(counts, draws=200)
    assert (scores["true_positives"], scores["mentioned"], scores["present"]) == (5, 6, 8)
    assert scores["images_without_mention"] == 1
    assert scores["precision"] == pytest.approx(5 / 6) and scores["recall"] == pytest.approx(5 / 8)
    assert scores["f1"] == pytest.approx(2 * (5 / 6) * (5 / 8) / (5 / 6 + 5 / 8))
    for name in ("precision", "recall", "f1"):
        low, high = scores[name + "_ci95"]
        assert len(per_image[name]) == 4 and low <= scores[name] <= high
    with pytest.raises(ValueError):
        A.object_counts(["a dog"], [])


def test_ratio_terms_average_to_the_ratio_of_sums():
    rs = np.random.RandomState(0)
    num_a, num_b, den = rs.randint(0, 2, 300), rs.randint(0, 2, 300), rs.randint(1, 5, 300)
    a, b = A.ratio_terms(num_a, den), A.ratio_terms(num_b, den)
    assert a.mean() == pytest.approx(num_a.sum() / den.sum()) and b.mean() == pytest.approx(num_b.sum() / den.sum())
    lead = paired_bootstrap(a, b, draws=500)
    assert lead["diff"] == pytest.approx(a.mean() - b.mean()) and lead["ci95"][0] < lead["diff"] < lead["ci95"][1]
    assert A.ratio_terms(np.zeros(3), np.zeros(3)) is None
    for bad in ((np.zeros(3), np.zeros(2)), (np.zeros(0), np.zeros(0))):
        with pytest.raises(ValueError):
            A.ratio_terms(*bad)


def test_an_arm_that_names_nothing_has_no_precision():
    scores, per_image = A.object_scores(A.object_counts(["", "Nothing here."], [{"dog"}, set()]), draws=50)
    assert scores["precision"] is None and scores["precision_ci95"] is None and per_image["precision"] is None
    assert scores["recall"] == 0.0 and scores["f1"] == 0.0 and scores["images_without_mention"] == 2


def test_caption_statistics():
    stats = A.caption_stats(["A man.", "A man.", "A man.", "Two dogs run."])
    assert stats == {"mean_words": 2.25, "distinct_captions": 2, "most_frequent_caption": "A man.",
                     "most_frequent_fraction": 0.75, "vocabulary": 5}
    assert A.caption_stats(["same"] * 7)["most_frequent_fraction"] == 1.0
    with pytest.raises(ValueError):
        A.caption_stats([])


# ---------------------------------------------------------------- annotations

def _images(ids=PRESENT, folder="val2014"):
    return [Image(i, folder, f"COCO_{folder}_{i:012d}.jpg", (HUMAN.get(i, "A thing."), "Another.")) for i in ids]


def _write_instances(directory, folder="val2014", present=PRESENT, extra_category=None):
    names = sorted({c for p in present.values() for c in p}) + ([extra_category] if extra_category else [])
    ids = {name: 10 + k for k, name in enumerate(names)}
    annotations = [{"image_id": i, "category_id": ids[c]} for i, p in present.items() for c in sorted(p)] * 2
    data = {"images": [{"id": i} for i in present], "categories": [{"id": v, "name": k} for k, v in ids.items()],
            "annotations": annotations}
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, f"instances_{folder}.json"), "w") as f:
        json.dump(data, f)


def test_objects_are_read_per_image_from_the_file_of_its_folder(tmp_path):
    _write_instances(tmp_path)
    _write_instances(tmp_path, "train2014", {7: {"zebra"}, 8: {"kite"}})
    objects = A.load_objects(str(tmp_path), _images() + _images([7], "train2014"))
    assert objects == {**{str(i): p for i, p in PRESENT.items()}, "7": {"zebra"}} and objects["3"] == set()


def test_bad_or_missing_annotations_are_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="--fetch-instances"):
        A.load_objects(str(tmp_path), _images())
    _write_instances(tmp_path)
    with pytest.raises(ValueError, match="does not list 1 of the images"):
        A.load_objects(str(tmp_path), _images([1, 99]))
    _write_instances(tmp_path, extra_category="unicorn")
    with pytest.raises(ValueError, match="unicorn"):
        A.load_objects(str(tmp_path), _images())
    (tmp_path / "instances_val2014.json").write_text("[1, 2]")
    with pytest.raises(ValueError, match="not a COCO instances file"):
        A.load_objects(str(tmp_path), _images())


def _archive(path, members):
    with zipfile.ZipFile(path, "w") as zf:
        for name, text in members.items():
            zf.writestr(name, text)
    return str(path)


def test_only_the_two_instance_files_are_extracted(tmp_path):
    out = tmp_path / "work" / "out"
    out.mkdir(parents=True)
    members = {"annotations/instances_train2014.json": "train", "annotations/instances_val2014.json": "val",
               "annotations/captions_val2014.json": "captions", "../escaped.json": "x", "/abs.json": "x",
               "annotations/../../instances_val2014.json": "x"}
    written = A.extract_instances(_archive(tmp_path / "a.zip", members), str(out))
    assert sorted(os.listdir(out)) == ["instances_train2014.json", "instances_val2014.json"]
    assert sorted(written) == [str(out / name) for name in sorted(os.listdir(out))]
    assert (out / "instances_val2014.json").read_text() == "val"
    assert (out / "instances_train2014.json").read_text() == "train"
    assert os.listdir(tmp_path / "work") == ["out"] and sorted(os.listdir(tmp_path)) == ["a.zip", "work"]
    assert A.fetch_instances(str(out)) == []                                     # both are there: nothing is downloaded
    with pytest.raises(ValueError, match="no member"):
        A.extract_instances(_archive(tmp_path / "b.zip", {"annotations/instances_val2014.json": "val"}), str(out))
    with pytest.raises(ValueError, match="unexpected size"):
        A.extract_instances(_archive(tmp_path / "c.zip", {m: "" for m in A.ARCHIVE_MEMBERS.values()}), str(out))


class _Response(io.BytesIO):
    url = A.ARCHIVE_URL

    def geturl(self):
        return self.url


def test_download_checks_scheme_size_and_digest(tmp_path, monkeypatch):
    data, dest = b"archive bytes" * 1000, str(tmp_path / "a.zip")
    digest = hashlib.sha256(data).hexdigest()
    for url in ("http://example.com/a.zip", "file:///etc/hosts", "ftp://example.com/a.zip"):
        with pytest.raises(ValueError, match="HTTPS"):
            A.download_archive(dest, url=url)
    monkeypatch.setattr(A.urllib.request, "urlopen", lambda url, timeout: _Response(data))
    for size, sha in ((len(data) - 1, digest), (len(data) + 1, digest), (len(data), "0" * 64)):   # long, short, changed
        with pytest.raises(ValueError):
            A.download_archive(dest, size=size, sha256=sha)
        assert os.listdir(tmp_path) == []                                        # nothing is left, finished or partial
    A.download_archive(dest, size=len(data), sha256=digest)
    assert open(dest, "rb").read() == data and os.listdir(tmp_path) == ["a.zip"]
    monkeypatch.setattr(_Response, "url", "http://elsewhere.example/a.zip")
    with pytest.raises(ValueError, match="redirected"):
        A.download_archive(str(tmp_path / "b.zip"), size=len(data), sha256=digest)


# ---------------------------------------------------------------- SPICE

def test_spice_stops_with_the_fetch_command_when_the_jars_are_missing(tmp_path, monkeypatch):
    models = pytest.importorskip("pycocoevalcap.spice.get_stanford_models")
    spice = pytest.importorskip("pycocoevalcap.spice.spice")
    monkeypatch.setattr(models, "SPICEDIR", str(tmp_path))
    monkeypatch.setattr(A.shutil, "which", lambda name: "/usr/bin/java")
    monkeypatch.setattr(spice, "get_stanford_models", lambda: pytest.fail("the toolkit's downloader must not run"))
    with pytest.raises(RuntimeError, match="get_stanford_models") as e:
        A.spice_scores({"1": ["a dog"]}, {"1": "a dog"})
    assert "models.jar" in str(e.value) and os.listdir(tmp_path) == []

    class FakeSpice:
        def compute_score(self, gts, res):
            assert sorted(gts) == sorted(res) == ["10", "9"] and res["9"] == ["a cat"]
            return 0.0, [{"All": {"f": 0.5}}, {"All": {"f": float("nan")}}]

    os.makedirs(tmp_path / models.SPICELIB)
    for jar in (f"{models.JAR}.jar", f"{models.JAR}-models.jar"):
        (tmp_path / models.SPICELIB / jar).write_bytes(b"")
    monkeypatch.setattr(spice, "Spice", FakeSpice)
    assert A.spice_scores({"9": ["a cat"], "10": ["a dog"]}, {"9": "a cat", "10": "a dog"}) == {"10": 50.0, "9": 0.0}
    with pytest.raises(ValueError):
        A.spice_scores({"9": ["a cat"]}, {"10": "a dog"})
    monkeypatch.setattr(A.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="Java"):
        A.spice_scores({"9": ["a cat"]}, {"9": "a cat"})


# ---------------------------------------------------------------- end to end

def _write_run(runs, arm, gens, seed=0):
    os.makedirs(runs / f"{arm}_s{seed}")
    (runs / f"{arm}_s{seed}" / "result.json").write_text(json.dumps({"arm": arm, "seed": seed}))
    (runs / f"{arm}_s{seed}" / "gens_test.json").write_text(json.dumps({str(k): v for k, v in gens.items()}))


@pytest.fixture
def study(tmp_path, monkeypatch):
    """A runs directory with two arms, the instance file and a caption index of four images (and one never scored)."""
    runs = tmp_path / "runs"
    _write_run(runs, "good", GOOD)
    _write_run(runs, "constant", {i: "A man." for i in PRESENT})
    _write_run(runs, "other_seed", GOOD, seed=1)
    os.makedirs(runs / "unfinished_s0")
    _write_instances(tmp_path / "instances")
    monkeypatch.setattr(A, "load_split", lambda split: _images() + _images([5]))
    return tmp_path


def test_command_line_end_to_end(study, capsys):
    out = study / "analysis.json"
    A.main(["--runs", str(study / "runs"), "--split", "test", "--instances", str(study / "instances"),
            "--out", str(out), "--draws", "200", "--compare", "good", "constant", "--compare", "good", A.REFERENCE])
    report = json.loads(out.read_text())
    assert report["images"] == 4 and report["split"] == "test" and report["mean_categories_per_image"] == 2.0
    assert set(report["arms"]) == {"good", "constant", A.REFERENCE} and not any(k.startswith("_") for k in report)
    good, constant, human = (report["arms"][a] for a in ("good", "constant", A.REFERENCE))
    assert good["objects"]["precision"] == pytest.approx(5 / 6) and good["objects"]["recall"] == pytest.approx(5 / 8)
    assert constant["objects"]["precision"] == pytest.approx(1 / 4)
    assert constant["objects"]["recall"] == pytest.approx(1 / 8)
    assert human["objects"]["precision"] == 1.0 and human["objects"]["recall"] == pytest.approx(7 / 8)
    assert constant["captions"]["most_frequent_fraction"] == 1.0 and constant["captions"]["distinct_captions"] == 1
    assert good["captions"] == {"mean_words": 4.5, "distinct_captions": 4, "most_frequent_caption": GOOD[1],
                                "most_frequent_fraction": 0.25, "vocabulary": 13}
    assert set(report["comparisons"]) == {"good - constant", f"good - {A.REFERENCE}"}
    lead = report["comparisons"]["good - constant"]
    assert set(lead) == {"precision", "recall", "f1", "words"} and lead["words"]["diff"] == pytest.approx(4.5 - 2.0)
    assert lead["precision"]["diff"] == pytest.approx(5 / 6 - 1 / 4)
    assert lead["recall"]["diff"] == pytest.approx(5 / 8 - 1 / 8)
    assert lead["recall"]["ci95"][0] <= lead["recall"]["diff"] <= lead["recall"]["ci95"][1]
    printed = capsys.readouterr().out
    assert "test: 4 images" in printed and "good - constant" in printed and not os.path.exists(str(out) + ".tmp")


def test_command_line_rejects_bad_input(study):
    base = ["--instances", str(study / "instances"), "--draws", "50"]
    for argv in ([], ["--runs", str(study / "nowhere")], ["--runs", str(study / "runs"), "--draws", "0"]):
        with pytest.raises(SystemExit):
            A.main(argv)
    with pytest.raises(ValueError, match="unknown arm"):
        A.main(["--runs", str(study / "runs"), "--compare", "good", "nobody"] + base)
    with pytest.raises(ValueError, match="no finished runs"):
        A.main(["--runs", str(study / "runs"), "--seed", "7"] + base)
    with pytest.raises(FileNotFoundError):
        A.main(["--runs", str(study / "runs"), "--instances", str(study / "elsewhere")])
    _write_run(study / "runs", "partial", {1: GOOD[1]})
    with pytest.raises(ValueError, match="different images"):
        A.main(["--runs", str(study / "runs")] + base)


def test_images_outside_the_split_and_captions_that_are_not_text_are_errors(study):
    runs = study / "runs2"
    _write_run(runs, "stray", {**GOOD, 77: "A dog."})
    with pytest.raises(ValueError, match="not in split"):
        A.main(["--runs", str(runs), "--instances", str(study / "instances")])
    _write_run(study / "runs3", "broken", {**GOOD, 4: None})
    with pytest.raises(ValueError, match="not text"):
        A.main(["--runs", str(study / "runs3"), "--instances", str(study / "instances")])


def test_spice_flag_stops_before_any_work_when_spice_cannot_run(study, monkeypatch):
    def unavailable():
        raise RuntimeError("SPICE needs Java")

    monkeypatch.setattr(A, "spice_scorer", unavailable)
    monkeypatch.setattr(A, "load_split", lambda split: pytest.fail("nothing should be loaded"))
    with pytest.raises(RuntimeError, match="Java"):
        A.main(["--runs", str(study / "runs"), "--instances", str(study / "instances"), "--spice"])


def test_spice_flag_adds_a_per_image_score_to_every_arm(study, monkeypatch):
    monkeypatch.setattr(A, "spice_scorer", lambda: None)
    monkeypatch.setattr(A, "spice_scores", lambda refs, cands: {k: 10.0 * int(k) for k in cands})
    runs = A.load_runs(str(study / "runs"), "test", 0)
    scores = A.analyze_runs(runs, "test", str(study / "instances"), draws=50, spice=True)
    assert scores["arms"]["good"]["spice"] == 25.0 and "spice" not in scores["arms"][A.REFERENCE]
    assert scores["_per_image"]["constant"]["spice"].tolist() == [10.0, 20.0, 30.0, 40.0]
    assert set(A.compare(scores, "good", "constant", 50)) == {"precision", "recall", "f1", "words", "spice"}
    assert "spice" not in A.compare(scores, "good", A.REFERENCE, 50)

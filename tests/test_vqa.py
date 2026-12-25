"""Tests of the question-answering task.  Run with:  python -m pytest tests/test_vqa.py -q

No network beyond what tests/test_study.py already needs (the 135M-parameter language model and the caption index):
the VQAv2 files and the expert features are made up.
"""
import hashlib
import io
import json
import os
import shutil
import sys
import zipfile

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from study import train as T                                                    # noqa: E402
from study import vqa as V                                                      # noqa: E402
from study.arms import ARMS                                                     # noqa: E402
from study.coco import load_split                                              # noqa: E402
from study.model import FACTS, INSTRUCTION, SOFT                               # noqa: E402
from study.score import load_runs, main, paired_bootstrap, score_vqa           # noqa: E402
from test_study import LM, _args, feats, lm                                    # noqa: E402,F401 (the last two are fixtures)

ANSWERS = ("red", "blue", "yes", "no", "2", "a dog")


def _n_questions(cocoid: int) -> int:
    return 3 + cocoid % 2


def _write(root, part: str, questions: list[dict], annotations: list[dict]) -> None:
    json.dump({"questions": questions}, open(root / f"v2_OpenEnded_mscoco_{part}_questions.json", "w"))
    json.dump({"annotations": annotations}, open(root / f"v2_mscoco_{part}_annotations.json", "w"))


@pytest.fixture(scope="module")
def restval():
    """Two training images that come from COCO's validation folder."""
    return [im for im in load_split("train") if im.folder == "val2014"][:2]


@pytest.fixture(scope="module")
def vqa_root(tmp_path_factory, restval):
    """Made-up VQAv2 files: three or four questions for every image the made-up features cover and for a few others,
    each filed under the COCO folder of its image, as in the real files."""
    root = tmp_path_factory.mktemp("vqa")
    images = load_split("train", 8) + restval + load_split("val", 4) + load_split("test", 2)
    for part in ("train2014", "val2014"):
        questions, annotations = [], []
        for im in (im for im in reversed(images) if im.folder == part):        # the files are in no useful order
            for j in range(_n_questions(im.cocoid)):
                qid, answer = im.cocoid * 1000 + j, ANSWERS[(im.cocoid + j) % len(ANSWERS)]
                humans = [answer] * 7 + ["something else"] * 3
                questions.append({"image_id": im.cocoid, "question": f"What is  thing {j} in picture {im.cocoid}?", "question_id": qid})
                annotations.append({"question_id": qid, "image_id": im.cocoid, "question_type": "what is", "answer_type": "other",
                                    "multiple_choice_answer": answer,
                                    "answers": [{"answer": a, "answer_confidence": "yes", "answer_id": k + 1} for k, a in enumerate(humans)]})
        _write(root, part, questions, annotations)
    return root


def _vqa_args(feats, out, arm, vqa_root, **kw):
    return _args(feats, out, arm, task="vqa", vqa=str(vqa_root), **kw)


# ---------------------------------------------------------------- data

def test_questions_follow_the_split_of_their_image(vqa_root, restval):
    train = V.load_vqa("train", str(vqa_root))
    ids = [im.cocoid for im in load_split("train", 8) + restval]
    assert {q.image_id for q in train} == set(ids) and len(train) == sum(_n_questions(i) for i in ids)
    assert {restval[0].folder, load_split("train", 1)[0].folder} == {"val2014", "train2014"}      # train reads both pairs of files
    assert [(q.image_id, q.question_id) for q in train] == sorted((q.image_id, q.question_id) for q in train)
    first = train[0]
    assert first == V.Question(9000, 9, "What is thing 0 in picture 9?", ANSWERS[9 % 6], (ANSWERS[9 % 6],) * 7 + ("something else",) * 3)
    for split, n in (("val", 4), ("test", 2)):
        assert {q.image_id for q in V.load_vqa(split, str(vqa_root))} == {im.cocoid for im in load_split(split, n)}
    assert {q.image_id for q in V.load_vqa("train", str(vqa_root), limit=3)} == {im.cocoid for im in load_split("train", 3)}
    with pytest.raises(ValueError):
        V.load_vqa("restval", str(vqa_root))
    with pytest.raises(FileNotFoundError):
        V.load_vqa("val", str(vqa_root / "nowhere"))


def test_subsample_of_an_image_depends_only_on_the_seed_and_the_image(vqa_root):
    everything = V.load_vqa("val", str(vqa_root))
    two = V.load_vqa("val", str(vqa_root), per_image=2)
    assert two == V.load_vqa("val", str(vqa_root), per_image=2) and set(two) < set(everything)
    assert [q.image_id for q in two] == [im.cocoid for im in load_split("val", 4) for _ in range(2)]
    assert V.load_vqa("val", str(vqa_root), limit=2, per_image=2) == two[:4]                     # other images do not matter
    others = [V.load_vqa("val", str(vqa_root), per_image=2, seed=s) for s in range(1, 6)]
    assert any(o != two for o in others) and all(len(o) == 8 for o in others)
    assert V.load_vqa("val", str(vqa_root), per_image=9) == everything
    kept: dict[int, list[int]] = {}
    for q in V.load_vqa("train", str(vqa_root), per_image=2):
        kept.setdefault(q.image_id, []).append(q.question_id % 1000)
    assert len({tuple(v) for i, v in kept.items() if _n_questions(i) == 4}) > 1               # each image has its own draw
    with pytest.raises(ValueError):
        V.load_vqa("val", str(vqa_root), per_image=0)


def test_inconsistent_files_are_rejected(vqa_root, tmp_path):
    with open(vqa_root / "v2_OpenEnded_mscoco_val2014_questions.json") as f:
        questions = json.load(f)["questions"]
    with open(vqa_root / "v2_mscoco_val2014_annotations.json") as f:
        annotations = json.load(f)["annotations"]
    edit = lambda rows, i, **kw: rows[:i] + [dict(rows[i], **kw)] + rows[i + 1:]
    k = next(i for i, a in enumerate(annotations) if a["image_id"] == 139)     # a question about a validation image
    for bad_questions, bad_annotations in (
            (questions[1:], annotations),                                                   # a question is missing
            (edit(questions, 0, question_id=1), annotations),                               # the ids differ
            (edit(questions, 0, image_id=questions[0]["image_id"] + 1), annotations),       # the images differ
            (questions, edit(annotations, k, answers=annotations[k]["answers"][:9])),       # nine human answers
            (questions, edit(annotations, k, answers=[{"answer": "red"}] * 10)),            # answers of another layout
            (questions, edit(annotations, k, multiple_choice_answer=" ")),                  # no answer to learn
            (questions, edit(annotations, k, question_id=annotations[k - 1]["question_id"]))):
        _write(tmp_path, "val2014", bad_questions, bad_annotations)
        with pytest.raises(ValueError):
            V.load_vqa("val", str(tmp_path))
    _write(tmp_path, "val2014", questions, annotations)
    assert V.load_vqa("val", str(tmp_path)) == V.load_vqa("val", str(vqa_root))


def test_fetch_checks_the_archive_and_unpacks_only_the_expected_file(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("questions.json", '{"questions": []}')
        archive.writestr("../escaped.json", "{}")
    data, calls = buffer.getvalue(), []
    digest = hashlib.sha256(data).hexdigest()

    def urlopen(url, timeout):
        calls.append(url)
        return io.BytesIO(data)

    monkeypatch.setattr(V.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(V, "ARCHIVES", {"some_archive": (len(data), digest, "questions.json")})
    root = tmp_path / "data"
    assert V.fetch_vqa(str(root)) == 1 and calls == ["https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/some_archive.zip"]
    assert json.load(open(root / "questions.json")) == {"questions": []}
    assert V.fetch_vqa(str(root)) == 0 and len(calls) == 1                     # a file that is there is not downloaded again
    for size, sha256 in ((len(data) - 1, digest), (len(data) + 1, digest), (len(data), "0" * 64)):
        monkeypatch.setattr(V, "ARCHIVES", {"other": (size, sha256, "other.json")})
        with pytest.raises(ValueError):
            V.fetch_vqa(str(root))
    monkeypatch.setattr(V, "ARCHIVES", {"other": (len(data), digest, "absent.json")})
    with pytest.raises(KeyError):
        V.fetch_vqa(str(root))
    assert os.listdir(root) == ["questions.json"] and os.listdir(tmp_path) == ["data"]   # nothing else was written anywhere


def test_the_four_archives_are_pinned():
    assert len(V.ARCHIVES) == 4 and V.URL.startswith("https://s3.amazonaws.com/")
    assert all(size > 0 and len(sha256) == 64 and member.endswith(".json") for size, sha256, member in V.ARCHIVES.values())
    members = {member for _, _, member in V.ARCHIVES.values()}
    assert members == {f"v2_{kind}_{part}_{what}.json" for part in ("train2014", "val2014")
                       for kind, what in (("OpenEnded_mscoco", "questions"), ("mscoco", "annotations"))}


# ---------------------------------------------------------------- the accuracy

def test_normalisation_follows_the_official_rules():
    for text, want in (("The Dog!", "dog"), ("two apples", "2 apples"), ("a an the none", "0"), ("dont", "don't"), ("It's", "it's"),
                       ("yes.", "yes"), ("3.5", "3.5"), ("U.S.A.", "usa"), ("1,000", "1000"), ("t-shirt", "t shirt"),
                       ("black/white", "black white"), ("black / white", "black white"), ("black, white", "black white"),
                       ("black,white", "black white"), ("  Ten   CATS  ", "10 cats"), ("", "")):
        assert V.normalise(text) == want, text
    assert V.normalise("Im") == "im" and V.normalise("somebody'd") == "somebodyd"       # oddities of the official tables, kept
    assert V.normalise("on (the) table?") == "on table" and V.normalise("1,000 (or so)") == "1000 or so"


def test_accuracy_averages_over_leaving_each_annotator_out():
    humans = lambda **counts: tuple(a for a, n in counts.items() for _ in range(n))
    mixed = humans(red=3, blue=5, green=1, teal=1)
    assert V.accuracy("blue", mixed) == 1.0 and V.accuracy("pink", mixed) == 0.0
    assert V.accuracy("red", mixed) == pytest.approx(0.9)          # 3 annotators see 2 others agree, 7 see 3: (3 * 2/3 + 7) / 10
    assert V.accuracy("green", mixed) == pytest.approx(0.3)        # 1 sees none, 9 see 1: 9 * 1/3 / 10
    assert V.accuracy("red", humans(red=2, blue=8)) == pytest.approx(0.6)           # (2 * 1/3 + 8 * 2/3) / 10
    assert V.accuracy("red", humans(red=4, blue=6)) == 1.0
    assert V.accuracy("The red.", mixed) == pytest.approx(0.9) and V.accuracy(" RED\n", mixed) == pytest.approx(0.9)
    assert V.accuracy("two", ("2",) * 4 + ("two",) * 6) == 1.0 and V.accuracy("2", ("two",) * 9 + ("a pair",)) == 1.0
    unanimous = ("yes",) * 10                                       # the official code then compares the answers as written
    assert V.accuracy("yes", unanimous) == 1.0 and V.accuracy(" yes\n", unanimous) == 1.0
    assert V.accuracy("Yes", unanimous) == 0.0 and V.accuracy("yes.", unanimous) == 0.0
    assert V.accuracy("yes", ("yes",) * 9 + ("yes ",)) == 1.0      # surrounding space is removed before the comparison


def test_cluster_bootstrap_resamples_whole_images():
    rs = np.random.RandomState(0)
    a, b = rs.randn(300), rs.randn(300)
    alone = paired_bootstrap(a, b, draws=200, groups=np.arange(300) * 7)       # one item per image: the plain bootstrap
    plain = paired_bootstrap(a, b, draws=200)
    assert alone["diff"] == pytest.approx(plain["diff"]) and alone["ci95"] == pytest.approx(plain["ci95"])
    image = np.repeat(np.arange(200), 5)                                       # five questions per image that agree
    effect = np.repeat(0.5 + rs.randn(200), 5)
    by_question, by_image = paired_bootstrap(effect, 0 * effect, draws=2000), paired_bootstrap(effect, 0 * effect, draws=2000, groups=image)
    width = lambda r: r["ci95"][1] - r["ci95"][0]
    assert by_image["diff"] == pytest.approx(effect.mean()) and by_image["ci95"][0] < effect.mean() < by_image["ci95"][1]
    assert width(by_image) / width(by_question) == pytest.approx(5 ** 0.5, rel=0.15)
    shuffled = rs.permutation(1000)                                            # the order of the items does not matter
    assert paired_bootstrap(effect[shuffled], 0 * effect, draws=50, groups=image[shuffled]) == paired_bootstrap(effect, 0 * effect, draws=50, groups=image)
    uneven = paired_bootstrap(np.array([1.0, 1.0, 1.0, 0.0]), np.zeros(4), draws=2000, groups=np.array([4, 4, 4, 9]))
    assert uneven["diff"] == 0.75 and uneven["ci95"] == [0.0, 1.0]             # the mean over questions; draws of one image only
    with pytest.raises(ValueError):
        paired_bootstrap(a, b, groups=np.arange(299))


def test_scores_of_question_answering_runs():
    def run(accuracies, nll):
        gens = [{"question_id": 10 * i + j, "image_id": i, "answer": f"answer {acc}", "accuracy": acc}
                for (i, j), acc in zip(((1, 0), (1, 1), (2, 0), (3, 0)), accuracies)]
        return {"result": {"eval": {"val": {"nll_per_answer": float(np.mean(nll)), "nll_per_token": 0.5, "nll_per_answer_by_question": nll}}}, "gens": gens}

    runs = {"good": run([1.0, 0.9, 0.3, 1.0], [1.0, 2.0, 3.0, 4.0]), "bad": run([0.0, 0.0, 0.3, 0.6], [2.0, 2.0, 2.0, 2.0])}
    scores = score_vqa(runs, "val")
    assert scores["questions"] == 4 and scores["images"] == 3 and scores["_image"].tolist() == [1, 1, 2, 3]
    assert scores["arms"]["good"] == {"accuracy": pytest.approx(80.0), "nll_per_answer": 2.5, "nll_per_token": 0.5, "distinct_answers": 3}
    assert scores["_per_question"]["bad"]["accuracy"].tolist() == pytest.approx([0.0, 0.0, 30.0, 60.0])
    lead = paired_bootstrap(scores["_per_question"]["good"]["accuracy"], scores["_per_question"]["bad"]["accuracy"], draws=500, groups=scores["_image"])
    assert lead["diff"] == pytest.approx(57.5) and 0.0 <= lead["ci95"][0] < 57.5 < lead["ci95"][1] <= 95.0
    with pytest.raises(ValueError):
        score_vqa({}, "val")
    runs["bad"]["gens"][0]["question_id"] = 99
    with pytest.raises(ValueError):
        score_vqa(runs, "val")                                                 # the arms answered different questions
    twice = run([1.0, 1.0, 1.0, 1.0], [1.0] * 4)
    twice["gens"][1]["question_id"] = twice["gens"][0]["question_id"]
    with pytest.raises(ValueError):
        score_vqa({"twice": twice}, "val")


# ---------------------------------------------------------------- the prompt

def test_caption_prompt_is_what_it_was_with_one_fixed_instruction(lm):
    """The token ids the code produced before an example could bring its own instruction."""
    facts = "An image classifier reports: normal 0.90; nsfw 0.10."
    pre = [1, 9690, 198, 2683, 359, 253, 5356, 5646, 11173, 3365, 3511, 308, 34519, 28, 7018, 411, 407, 19712, 8182, 2, 198, 1, 4093, 198]
    post = [19161, 253, 582, 29, 28205, 29892, 327, 260, 2443, 30, 2, 198, 1, 520, 9531, 198]
    post_facts = [2089, 2443, 29472, 4631, 42, 2955, 216, 32, 30, 41, 32, 43, 33163, 37368, 216, 32, 30, 33, 32, 30, 198] + post
    assert lm.pre_ids == pre and lm.post_ids() == post and lm.post_ids(facts) == post_facts and lm.eos_id == 2
    # ... and the way it built them: the template applied to the sentence itself, the facts marker replaced afterwards.
    old_pre, old_post = lm._template([{"role": "user", "content": SOFT + FACTS + INSTRUCTION}], add_generation_prompt=True).split(SOFT)
    for text in ("", facts, "Two lines\nof facts."):
        assert lm.post_ids(text) == lm._ids(old_post.replace(FACTS, text + "\n" if text else ""))
        assert lm.post_ids(text, INSTRUCTION) == lm.post_ids(text) and lm.post_ids(text) is lm.post_ids(text)
    assert lm.pre_ids == lm._ids(old_pre)


def test_an_example_can_bring_its_own_instruction(lm):
    ask = V.instruction("What colour is the bus?")
    assert ask == "Answer the question about the image with a single word or short phrase. Question: What colour is the bus?"
    cached = len(lm._post_cache)
    assert lm.tok.decode(lm.post_ids("", ask)).startswith(ask + "<|im_end|>")
    assert lm.tok.decode(lm.post_ids("An image classifier reports: bus 0.90.", ask)).startswith("An image classifier reports: bus 0.90.\n" + ask)
    assert len(lm._post_cache) == cached                                       # one entry per question would never be reused
    for facts, instruction in (("", "What is <<SOFT>>?"), ("", "<<ASK>>"), ("<<ASK>>", None), ("", "<<FACTS>>")):
        with pytest.raises(ValueError):
            lm.post_ids(facts, instruction)


# ---------------------------------------------------------------- end to end, with made-up expert features and questions

def test_training_data_has_every_question_and_evaluation_data_a_fixed_two_per_image(feats, vqa_root, lm, tmp_path):
    train = T.load_data(ARMS["nsfw_text"], lm, str(feats), "train", None, seed=0, vqa_root=str(vqa_root))
    assert train.post is None and [len(qs) for qs in train.questions] == [_n_questions(im.cocoid) for im in train.images]
    assert all(q.image_id == im.cocoid for im, qs in zip(train.images, train.questions) for q in qs)
    assert train.cap_ids[3] == lm.caption_ids([q.answer for q in train.questions[3]])
    prompt = lm.tok.decode(T.prompts(lm, train, [1, 5], [2, 0])[1])
    assert prompt.startswith(train.facts[5] + "\n" + V.instruction(train.questions[5][0].question) + "<|im_end|>")
    assert train.facts[5].startswith("An image classifier reports: normal 0.")
    val = T.load_data(ARMS["none"], lm, str(feats), "val", None, seed=0, vqa_root=str(vqa_root))
    assert [q for qs in val.questions for q in qs] == V.load_vqa("val", str(vqa_root), per_image=V.EVAL_PER_IMAGE) and val.facts == [""] * 4
    other = T.load_data(ARMS["nsfw_hidden"], lm, str(feats), "val", 3, seed=5, shuffled=True, vqa_root=str(vqa_root))
    assert other.questions == val.questions[:3] and not (other.source == np.arange(3)).any()   # the same questions whatever the seed
    captions = T.load_data(ARMS["none"], lm, str(feats), "val", None, seed=0)
    assert captions.questions is None and T.prompts(lm, captions, [0, 2], [1, 0]) == [lm.post_ids()] * 2
    shutil.copytree(vqa_root, tmp_path / "fewer")                              # an image with features but no question
    for name in ("v2_OpenEnded_mscoco_train2014_questions.json", "v2_mscoco_train2014_annotations.json"):
        with open(vqa_root / name) as f:
            kind, rows = next(iter(json.load(f).items()))
        json.dump({kind: [r for r in rows if r["image_id"] != 30]}, open(tmp_path / "fewer" / name, "w"))
    with pytest.raises(ValueError):
        T.load_data(ARMS["none"], lm, str(feats), "train", None, seed=0, vqa_root=str(tmp_path / "fewer"))


@pytest.mark.parametrize("arm", ["nsfw_hidden", "nsfw_text", "none"])
def test_arms_train_and_answer_questions(arm, feats, vqa_root, tmp_path, lm):
    result = T.run(_vqa_args(feats, tmp_path, arm, vqa_root, eval_shuffled=True), lm)
    run_dir = tmp_path / f"{arm}_vqa_s0"
    gens, asked = json.load(open(run_dir / "gens_val.json")), V.load_vqa("val", str(vqa_root), per_image=2)
    assert result["task"] == "vqa" and result["arm"] == arm and result["steps"] == 6 and result["train_images"] == 8
    assert [(g["question_id"], g["image_id"]) for g in gens] == [(q.question_id, q.image_id) for q in asked]
    assert all(g["accuracy"] == V.accuracy(g["answer"], q.answers) and g["answer"] == g["answer"].strip() and "\n" not in g["answer"]
               for g, q in zip(gens, asked))
    ev = result["eval"]["val"]
    assert ev["images"] == 4 and ev["questions"] == 8 and len(ev["nll_per_answer_by_question"]) == 8
    assert ev["accuracy"] == pytest.approx(100 * np.mean([g["accuracy"] for g in gens])) and np.isfinite(ev["nll_per_token"])
    assert ev["nll_per_answer"] == pytest.approx(np.mean(ev["nll_per_answer_by_question"]))
    assert (run_dir / "cond.pt").exists() and not (run_dir / "ckpt.pt").exists() and not (tmp_path / f"{arm}_s0").exists()
    assert ("val_shuffled_at_test" in result["eval"]) == (ARMS[arm].vector is not None)
    if ARMS[arm].vector is not None:                                           # the same questions, another image's features
        shuffled = json.load(open(run_dir / "gens_val_shuffled_at_test.json"))
        assert [g["question_id"] for g in shuffled] == [g["question_id"] for g in gens]
        assert result["eval"]["val_shuffled_at_test"]["nll_per_answer"] != ev["nll_per_answer"]
    again = T.run(_vqa_args(feats, tmp_path, arm, vqa_root), lm)                # a finished run is not repeated
    assert again["loss_curve"] == result["loss_curve"]


def test_each_pass_asks_one_question_about_every_image(feats, vqa_root, tmp_path, lm, monkeypatch):
    asked, real_prompts = [], T.prompts

    def remember(lm, data, idx, picks):
        asked.append([(int(i), int(c)) for i, c in zip(idx, picks)])
        return real_prompts(lm, data, idx, picks)

    monkeypatch.setattr(T, "prompts", remember)
    T.run(_vqa_args(feats, tmp_path / "a", "none", vqa_root, eval=[]), lm)       # 3 passes over 8 images in batches of 4
    first, n = list(asked), [_n_questions(im.cocoid) for im in load_split("train", 8)]
    passes = [first[0] + first[1], first[2] + first[3], first[4] + first[5]]
    for epoch, seen in enumerate(passes):
        order, draw = T.epoch_order(8, 0, epoch)
        assert [i for i, _ in seen] == order.tolist() and seen == [(i, draw[i] % n[i]) for i in order.tolist()]
    assert len({(i, c) for seen in passes for i, c in seen}) > 8                # an image is asked different questions over time
    del asked[:]
    T.run(_vqa_args(feats, tmp_path / "b", "nsfw_hidden", vqa_root, eval=[]), lm)
    assert asked == first                                                      # every arm of a seed is asked the same questions
    del asked[:]
    T.run(_vqa_args(feats, tmp_path / "c", "none", vqa_root, eval=[], seed=1), lm)
    assert asked != first


def test_arms_start_from_the_same_loss_on_questions(feats, vqa_root, tmp_path, lm):
    first = {arm: T.run(_vqa_args(feats, tmp_path, arm, vqa_root, epochs=0.5, log_every=1, eval=[]), lm)["loss_curve"][0][1]
             for arm in ("none", "nsfw_hidden", "nsfw_outputs")}
    assert first["none"] == pytest.approx(first["nsfw_hidden"], rel=1e-5) == pytest.approx(first["nsfw_outputs"], rel=1e-5)


def test_resume_from_a_checkpoint_gives_the_same_conditioner_on_questions(feats, vqa_root, tmp_path, lm, monkeypatch):
    T.run(_vqa_args(feats, tmp_path / "straight", "nsfw_text", vqa_root, eval=[]), lm)
    real_save, kept = torch.save, tmp_path / "kept.pt"

    def save_and_keep(obj, path, *a, **k):
        real_save(obj, path, *a, **k)
        if str(path).endswith("ckpt.pt.tmp") and not kept.exists():
            shutil.copy(path, kept)

    monkeypatch.setattr(torch, "save", save_and_keep)
    T.run(_vqa_args(feats, tmp_path / "donor", "nsfw_text", vqa_root, eval=[]), lm)   # leaves a copy of its step-3 checkpoint
    monkeypatch.setattr(torch, "save", real_save)
    os.makedirs(tmp_path / "resumed" / "nsfw_text_vqa_s0")
    shutil.copy(kept, tmp_path / "resumed" / "nsfw_text_vqa_s0" / "ckpt.pt")
    result = T.run(_vqa_args(feats, tmp_path / "resumed", "nsfw_text", vqa_root, eval=[]), lm)
    a = torch.load(tmp_path / "straight" / "nsfw_text_vqa_s0" / "cond.pt", weights_only=True)
    b = torch.load(tmp_path / "resumed" / "nsfw_text_vqa_s0" / "cond.pt", weights_only=True)
    assert result["loss_curve"][0][0] == 2 and a.keys() == b.keys() and all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)


def test_task_options(feats, vqa_root, tmp_path, lm):
    cli = ["--arm", "none", "--lm", LM, "--feats", str(feats), "--out", str(tmp_path), "--epochs", "0.5", "--bs", "4", "--m", "4",
           "--hidden", "32", "--eval", "val:2", "--eval_bs", "4", "--log_every", "1", "--device", "cpu"]
    caption = T.parser().parse_args(cli)
    assert caption.task == "caption" and caption.vqa is None and caption.max_new_tokens is None
    assert T.run(caption, lm)["settings"]["max_new_tokens"] == 30 and "task" not in json.load(open(tmp_path / "none_s0" / "result.json"))
    answers = T.run(T.parser().parse_args(cli + ["--task", "vqa", "--vqa", str(vqa_root)]), lm)
    assert answers["settings"]["max_new_tokens"] == 8 and answers["eval"]["val"]["questions"] == 4
    gens = json.load(open(tmp_path / "none_vqa_s0" / "gens_val.json"))
    assert all(len(lm._ids(g["answer"])) <= 8 for g in gens) and isinstance(json.load(open(tmp_path / "none_s0" / "gens_val.json")), dict)
    with pytest.raises(ValueError):
        T.run(_args(feats, tmp_path / "x", "none", task="vqa", vqa=None), lm)   # question answering without the questions
    with pytest.raises(ValueError):
        T.run(_args(feats, tmp_path / "y", "none", task="nope", vqa=None), lm)
    with pytest.raises(SystemExit):
        T.parser().parse_args(cli + ["--task", "nope"])


def test_scoring_question_answering_runs_end_to_end(feats, vqa_root, tmp_path, lm, monkeypatch, capsys):
    for arm in ("nsfw_hidden", "nsfw_text", "none"):
        T.run(_vqa_args(feats, tmp_path, arm, vqa_root, eval_shuffled=True), lm)
    T.run(_args(feats, tmp_path, "none"), lm)                                   # a caption run in the same directory
    runs = load_runs(str(tmp_path), "val", 0, "vqa")
    assert set(runs) == {"nsfw_hidden", "nsfw_hidden@shuffled_at_test", "nsfw_text", "none"}
    assert set(load_runs(str(tmp_path), "val", 0)) == {"none"} and load_runs(str(tmp_path), "val", 1, "vqa") == {}
    scores = score_vqa(runs, "val")
    humans = {q.question_id: q.answers for q in V.load_vqa("val", str(vqa_root))}
    assert scores["questions"] == 8 and scores["images"] == 4 and set(scores["arms"]) == set(runs)
    for arm, r in runs.items():
        want = [100 * V.accuracy(g["answer"], humans[g["question_id"]]) for g in r["gens"]]
        assert scores["_per_question"][arm]["accuracy"].tolist() == want and scores["arms"][arm]["accuracy"] == pytest.approx(np.mean(want))
        assert len(scores["_per_question"][arm]["nll"]) == 8
    assert scores["arms"]["nsfw_hidden"]["nll_per_answer"] != scores["arms"]["nsfw_hidden@shuffled_at_test"]["nll_per_answer"]
    argv = ["score", "--runs", str(tmp_path), "--split", "val", "--task", "vqa"]
    monkeypatch.setattr(sys, "argv", argv + ["--compare", "nsfw_hidden", "none", "--out", str(tmp_path / "scores.json")])
    main()
    printed, report = capsys.readouterr().out, json.load(open(tmp_path / "scores.json"))
    assert "val: 8 questions about 4 images" in printed and "nsfw_hidden@shuffled_at_test" in printed and "nsfw_hidden - none" in printed
    per = scores["_per_question"]
    assert report["arms"].keys() == scores["arms"].keys() and report["comparisons"]["nsfw_hidden - none"] == {
        "accuracy": paired_bootstrap(per["nsfw_hidden"]["accuracy"], per["none"]["accuracy"], groups=scores["_image"]),
        "nll_per_answer": paired_bootstrap(per["nsfw_hidden"]["nll"], per["none"]["nll"], groups=scores["_image"])}
    monkeypatch.setattr(sys, "argv", argv + ["--gate"])
    with pytest.raises(SystemExit):
        main()                                                                 # the registered rule is about captions
    monkeypatch.setattr(sys, "argv", ["score", "--runs", str(tmp_path), "--split", "val", "--tokenizer", "simple"])
    main()
    assert "val: 4 images, tokenizer simple" in capsys.readouterr().out         # caption scoring sees the caption run only

"""Tests of the GPU study code.  Run with:  python -m pytest tests/test_study.py -q

Downloads a 135M-parameter language model and the caption index (25 MB) once.  No image is needed: the
end-to-end tests use made-up expert features.
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from study import revision                                                      # noqa: E402
from study.arms import ARMS, Arm, derangement, facts_text, reducer, short_label         # noqa: E402
from study.cider import CiderD, ngram_counts, simple_tokens                    # noqa: E402
from study.coco import clean_caption, load_split                               # noqa: E402
from study.extract import grid_tokens, preprocess                              # noqa: E402
from study.model import BridgedLM, Conditioner, first_line                     # noqa: E402
from study.score import GATE_NON_HIDDEN, gate_verdict, paired_bootstrap        # noqa: E402
from study import train as T                                                    # noqa: E402

LM = "HuggingFaceTB/SmolLM2-135M-Instruct"


@pytest.fixture(scope="module")
def lm():
    torch.manual_seed(0)
    return BridgedLM(LM, torch.device("cpu"))


# ---------------------------------------------------------------- small pure functions

def test_unpinned_repository_is_an_error():
    with pytest.raises(KeyError):
        revision("someone/unpinned-model")


def test_derangement_is_a_permutation_without_fixed_points():
    for n in (2, 3, 10, 1000):
        d = derangement(n, seed=n)
        assert sorted(d) == list(range(n)) and not (d == np.arange(n)).any()
    with pytest.raises(ValueError):
        derangement(1, 0)


def test_facts_text_lists_all_classes_of_a_narrow_expert_in_order():
    text = facts_text(np.array([0.0, np.log(3.0)]), {0: "normal", 1: "nsfw"})
    assert text == "An image classifier reports: normal 0.25; nsfw 0.75."


def test_facts_text_gives_the_top_five_of_a_wide_expert():
    z = np.zeros(1000)
    z[[7, 3, 500]] = [5.0, 9.0, 7.0]
    text = facts_text(z, {i: f"thing{i}, synonym" for i in range(1000)})
    names = [item.split()[0] for item in text.split(": ")[1].rstrip(".").split("; ")]
    assert names[:3] == ["thing3", "thing500", "thing7"] and len(names) == 5 and "synonym" not in text
    assert short_label("tabby, tabby cat") == "tabby"


def test_other_draws_are_other_choices_of_the_same_kind():
    rs = np.random.RandomState(1)
    train, x = rs.randn(300, 40), rs.randn(5, 40)
    for kind in ("cols", "rand"):
        first, again, other = (reducer(kind, 6, train, d)(x) for d in (0, 0, 1))
        assert np.array_equal(first, again) and first.shape == other.shape == (5, 6)
        assert not np.allclose(first, other)
    assert np.allclose(reducer("pca", 6, train, 0)(x), reducer("pca", 6, train, 3)(x))     # nothing random to draw
    for base in ("in1k_outputs_k10", "leaf_hidden_rand8"):
        for d in (1, 2):
            arm = ARMS[f"{base}_d{d}"]
            assert (arm.vector, arm.reduce, arm.draw) == (ARMS[base].vector, ARMS[base].reduce, d)
        assert ARMS[base].draw == 0


def test_shown_values_are_the_numbers_in_the_sentence():
    import re
    rng = np.random.RandomState(3)
    z = (rng.randn(40, 7) * 4).astype(np.float32)
    labels = {i: f"c{i}" for i in range(7)}
    arm = ARMS["emotion_shown"]
    assert arm.vector == ("emotion", "z") and arm.reduce == ("shown", ARMS["emotion_text"].text_digits)
    values = reducer(*arm.reduce, z)(z)
    assert values.shape == z.shape and values.dtype == np.float32
    for row, logits in zip(values, z):
        said = [float(v) for v in re.findall(r"c\d (\d\.\d\d)", facts_text(logits, labels, ARMS["emotion_text"].text_top_k))]
        assert len(said) == 7
        assert np.array_equal(row, np.array(said, dtype=np.float32))
    with pytest.raises(ValueError):
        reducer("shown", 9, z)


def test_a_sentence_of_logits_differs_from_the_text_arm_only_in_its_numbers():
    import re
    from study.arms import sentence

    rng = np.random.RandomState(4)
    labels = {i: f"c{i}" for i in range(7)}
    text, said = ARMS["emotion_text"], ARMS["emotion_text_logits"]
    assert said.text == text.text and said.text_top_k == text.text_top_k and said.text_digits == text.text_digits
    assert (text.text_values, said.text_values) == ("probabilities", "logits") and said.vector is None
    for z in (rng.randn(20, 7) * 6).astype(np.float32):
        a, b = sentence(text, z, labels), sentence(said, z, labels)
        assert a == facts_text(z, labels, text.text_top_k) and b.startswith("An image classifier reports logits: ")
        number = r"-?\d+\.\d\d"
        assert re.sub(number, "#", a) == re.sub(number, "#", b).replace("reports logits:", "reports:")   # same classes, same order
        assert np.allclose([float(v) for v in re.findall(rf"c\d ({number})", b)], z, atol=0.005 + 1e-6)
    with pytest.raises(ValueError):
        facts_text(np.zeros(3), {0: "a", 1: "b", 2: "c"}, values="odds")


def test_softmax_forms_split_the_logits_into_what_the_softmax_keeps_and_the_level():
    from study.arms import probabilities, shown_values
    from study.domain import softmax_forms

    rng = np.random.RandomState(5)
    z = (rng.randn(30, 4) * 3).astype(np.float32)
    f = softmax_forms(z)
    assert set(f) == {"logits", "centred", "level", "probabilities", "rounded4", "rounded2"}
    assert f["level"].shape == (30, 1) and all(v.shape == (30, 4) for k, v in f.items() if k != "level")
    assert np.allclose(f["centred"].sum(axis=1), 0) and np.allclose(f["centred"] + f["level"], z)
    assert np.allclose(f["probabilities"].sum(axis=1), 1)                          # one softmax per image, not one for all
    for row, kept, p in zip(z, f["centred"], f["probabilities"]):
        assert np.allclose(probabilities(kept), p) and np.allclose(probabilities(row + 7.0), p)   # the level is not in it
    assert np.array_equal(f["rounded2"], shown_values(z, 2).astype(np.float64))
    assert np.abs(f["rounded4"] - f["probabilities"]).max() <= 5e-5 + 1e-7
    with pytest.raises(ValueError):
        softmax_forms(z[0])


def test_reducers_cut_vectors_to_k_numbers_with_one_fixed_map():
    rs = np.random.RandomState(0)
    train = rs.randn(500, 12) * np.array([1.0] * 10 + [4.0, 12.0])              # the last coordinate varies most
    x = rs.randn(7, 12)
    cols = reducer("cols", 3, train)(x)
    assert cols.shape == (7, 3) and all(any(np.allclose(cols[:, j], x[:, c]) for c in range(12)) for j in range(3))
    assert np.array_equal(cols, reducer("cols", 3, train)(x))                  # the same classes every time
    pca = reducer("pca", 2, train)
    assert pca(train).var(0)[0] > pca(train).var(0)[1] > reducer("rand", 2, train)(train).var(0).min()
    assert abs(np.corrcoef(pca(train)[:, 0], train[:, 11])[0, 1]) > 0.9         # the leading component is the widest coordinate
    q = reducer("rand", 4, train)
    assert q(x).shape == (7, 4) and np.allclose(q(train).mean(0), 0, atol=1e-5)
    full = reducer("rand", 12, train)(x)                                       # an orthonormal basis keeps distances
    assert np.allclose(np.linalg.norm(full[0] - full[1]), np.linalg.norm(x[0] - x[1]), rtol=1e-4)
    for bad in (("pca", 0), ("cols", 13), ("nope", 2)):
        with pytest.raises(ValueError):
            reducer(*bad, train)


def test_reduced_arms_are_defined_for_each_width():
    for k in (2, 10, 100):
        assert ARMS[f"in1k_outputs_k{k}"].reduce == ("cols", k) and ARMS[f"in1k_hidden_pca{k}"].vector == ("in1k", "a")
    assert ARMS["nsfw_hidden_pca2"].reduce == ("pca", 2)


def test_clean_caption_and_first_line():
    assert clean_caption("  A  man\n rides. ") == "A man rides."
    assert first_line("\n  A dog. \nSecond line") == "A dog." and first_line("  \n") == ""


def test_lr_schedule_warms_up_peaks_and_ends_near_zero():
    total = 1000
    lrs = [T.lr_at(s, total, 1e-3) for s in range(total)]
    assert lrs[0] == pytest.approx(1e-3 / 30) and max(lrs) == pytest.approx(1e-3) and np.argmax(lrs) == 29
    assert lrs[-1] < 1e-8 + 1e-3 * 1e-4 and all(a >= b for a, b in zip(lrs[29:], lrs[30:]))


def test_epoch_order_depends_only_on_seed_and_epoch():
    a, b = T.epoch_order(100, 0, 1), T.epoch_order(100, 0, 1)
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all() and sorted(a[0]) == list(range(100))
    assert (T.epoch_order(100, 0, 2)[0] != a[0]).any() and (T.epoch_order(100, 1, 1)[0] != a[0]).any()


def test_parse_eval():
    assert T.parse_eval(["val:1000", "test"]) == [("val", 1000), ("test", None)]


def test_preprocess_scales_to_minus_one_one():
    from PIL import Image
    x = preprocess(Image.fromarray(np.full((10, 20, 3), 255, dtype=np.uint8)))
    assert x.shape == (3, 224, 224) and torch.allclose(x, torch.ones_like(x))
    assert torch.allclose(preprocess(Image.fromarray(np.zeros((5, 5), dtype=np.uint8))), -torch.ones(3, 224, 224))


def test_grid_tokens_keeps_cls_and_averages_patches_in_blocks():
    tokens = torch.randn(2, 197, 8)
    g = grid_tokens(tokens)
    assert g.shape == (2, 50, 8) and torch.equal(g[:, 0], tokens[:, 0])
    patches = tokens[:, 1:].reshape(2, 14, 14, 8)
    assert torch.allclose(g[:, 1], patches[:, :2, :2].mean((1, 2)), atol=1e-6)          # first block
    assert torch.allclose(g[:, 2], patches[:, :2, 2:4].mean((1, 2)), atol=1e-6)         # row-major order
    with pytest.raises(ValueError):
        grid_tokens(torch.randn(1, 10, 4))


# ---------------------------------------------------------------- scoring

def test_cider_matches_the_coco_toolkit():
    scorer_mod = pytest.importorskip("pycocoevalcap.cider.cider_scorer")
    rs = np.random.RandomState(0)
    vocab = [f"w{i}" for i in range(30)]
    sent = lambda: " ".join(rs.choice(vocab, rs.randint(1, 12)))
    refs = {str(i): [sent() for _ in range(rs.randint(1, 6))] for i in range(40)}
    cands = {k: (v[0] if i % 3 == 0 else sent()) for i, (k, v) in enumerate(refs.items())}
    cands["0"] = ""                                                            # an empty caption must not crash either scorer
    theirs = scorer_mod.CiderScorer(n=4, sigma=6.0)
    for k in refs:
        theirs += (cands[k], refs[k])
    mean, per_image = theirs.compute_score()
    ours = CiderD({k: [r.split() for r in v] for k, v in refs.items()}).scores({k: c.split() for k, c in cands.items()})
    assert np.allclose([ours[k] for k in refs], per_image, atol=1e-10) and np.mean(list(ours.values())) == pytest.approx(mean)


def test_cider_is_highest_for_a_reference_and_zero_without_overlap():
    refs = {"a": [["a", "cat", "on", "a", "mat"]], "b": [["two", "dogs", "run", "fast"]], "c": [["a", "red", "bus"]]}
    s = CiderD(refs)
    assert s.score("a", ["a", "cat", "on", "a", "mat"]) > s.score("a", ["a", "cat"]) > 0
    assert s.score("a", ["zebra", "stripes"]) == 0.0
    with pytest.raises(ValueError):
        s.scores({"a": ["x"]})
    with pytest.raises(ValueError):
        CiderD({})


def test_tokens_and_ngrams():
    assert simple_tokens("A man's dog, running!  2 cats.") == ["a", "man's", "dog", "running", "2", "cats"]
    counts = ngram_counts(["a", "b", "a", "b"])
    assert counts[("a", "b")] == 2 and counts[("a",)] == 2 and counts[("a", "b", "a", "b")] == 1 and len(ngram_counts([])) == 0


def test_paired_bootstrap_interval_contains_a_known_difference():
    rs = np.random.RandomState(0)
    b = rs.randn(2000)
    out = paired_bootstrap(b + 0.5 + 0.1 * rs.randn(2000), b, draws=500)
    assert out["ci95"][0] < 0.5 < out["ci95"][1] and out["ci95"][1] - out["ci95"][0] < 0.05


def _scores(hidden: float, others: dict[str, float], n: int = 400) -> dict:
    rs = np.random.RandomState(0)
    arms = {"nsfw_hidden": hidden, **others}
    return {"arms": {a: {"cider": v} for a, v in arms.items()},
            "_per_image": {a: {"cider": v + rs.randn(n) - rs.randn(n).mean() * 0 } for a, v in arms.items()}}


def test_gate_rule():
    base = {a: 8.0 for a in GATE_NON_HIDDEN}
    assert gate_verdict(_scores(60.0, base))["verdict"] == "PASS"
    assert gate_verdict(_scores(20.0, base))["verdict"] == "FAIL"                      # leads by 12 < 20
    strong = dict(base, nsfw_text=45.0)
    v = gate_verdict(_scores(60.0, strong))
    assert v["verdict"] == "FAIL" and v["best_non_hidden_arm"] == "nsfw_text"          # the best baseline is the reference
    assert gate_verdict(_scores(60.0, {"none": 8.0}))["verdict"] == "INCOMPLETE"


def test_gate_needs_the_interval_above_the_floor():
    n = 50
    rs = np.random.RandomState(1)
    per = {a: {"cider": np.zeros(n)} for a in GATE_NON_HIDDEN}
    per["nsfw_hidden"] = {"cider": np.where(np.arange(n) < 3, 400.0, 0.0) + rs.rand(n)}   # mean lead about 24, driven by 3 images
    scores = {"arms": {a: {"cider": float(v["cider"].mean())} for a, v in per.items()}, "_per_image": per}
    v = gate_verdict(scores)
    assert v["lead"]["diff"] >= 20.0 and v["lead"]["ci95"][0] < 10.0 and v["verdict"] == "FAIL"


# ---------------------------------------------------------------- the conditioner

def test_every_conditioner_starts_as_the_prefix_alone():
    torch.manual_seed(0)
    prefix = torch.randn(8, 16)
    plain = Conditioner(16, prefix, emb_rms=0.1)
    with_vector = Conditioner(16, prefix, emb_rms=0.1, in_dim=5, in_mean=torch.zeros(5), in_std=torch.ones(5))
    x = torch.randn(3, 5)
    assert torch.equal(plain(3), with_vector(3, x=x)) and plain(3).shape == (3, 8, 16)
    assert plain.n_soft() == 8 and with_vector.n_soft(50) == 8
    with pytest.raises(ValueError):
        with_vector(3)


def test_vector_input_is_standardised_and_gets_gradient():
    torch.manual_seed(0)
    c = Conditioner(16, torch.zeros(4, 16), emb_rms=0.1, in_dim=3, in_mean=torch.tensor([10.0, 0, 0]), in_std=torch.tensor([2.0, 1, 0.0]))
    assert c.in_std[2] > 0                                                     # a constant feature does not divide by zero
    torch.nn.init.normal_(c.mlp[-1].weight, std=0.1)
    a, b = c(1, x=torch.tensor([[10.0, 0, 0]])), c(1, x=torch.tensor([[12.0, 0, 0]]))
    assert not torch.allclose(a, b)
    b.sum().backward()
    assert c.mlp[0].weight.grad.abs().sum() > 0 and c.prefix.grad.abs().sum() > 0


def test_grid_conditioner_appends_one_token_per_grid_position_at_embedding_scale():
    torch.manual_seed(0)
    c = Conditioner(32, torch.zeros(4, 32), emb_rms=0.05, grid_dim=12)
    out = c(2, grid=torch.randn(2, 50, 12))
    assert out.shape == (2, 54, 32) and c.n_soft(50) == 54
    assert out[:, 4:].pow(2).mean().sqrt().item() == pytest.approx(0.05, rel=0.05)
    with pytest.raises(ValueError):
        c(2)


# ---------------------------------------------------------------- the frozen language model

def test_language_model_is_frozen_and_template_is_split(lm):
    assert not any(p.requires_grad for p in lm.lm.parameters())
    assert lm.tok.decode([lm.eos_id]) == "<|im_end|>"
    assert lm.tok.decode(lm.post_ids()).startswith("Write a one-sentence caption")
    with_facts = lm.tok.decode(lm.post_ids("An image classifier reports: normal 0.90; nsfw 0.10."))
    assert with_facts.startswith("An image classifier reports: normal 0.90; nsfw 0.10.\nWrite a one-sentence")
    with pytest.raises(ValueError):
        lm.post_ids("<<SOFT>>")


def test_soft_tokens_equal_to_word_embeddings_reproduce_the_text_model(lm):
    """If the soft tokens are the embeddings of real words, the bridge is the plain model on that text."""
    words = lm.tok(" a red bus", add_special_tokens=False).input_ids
    soft = lm.embed.weight[torch.tensor(words)][None]
    cap = lm.caption_ids(["A red bus on a street."])
    nll, ntok = lm.nll(soft, [lm.post_ids()], cap)
    ids = torch.tensor([lm.pre_ids + words + lm.post_ids() + cap[0] + [lm.eos_id]])
    logits = lm.lm(input_ids=ids).logits[0].float()
    start = ids.shape[1] - len(cap[0]) - 1
    want = torch.nn.functional.cross_entropy(logits[start - 1:-1], ids[0, start:], reduction="sum")
    assert ntok.item() == len(cap[0]) + 1 and nll.item() == pytest.approx(want.item(), rel=1e-4)


def test_padding_does_not_change_likelihood_or_greedy_output(lm):
    torch.manual_seed(0)
    soft = lm.prefix_init(4)[None].repeat(2, 1, 1) + 0.01 * torch.randn(2, 4, lm.d)
    post = [lm.post_ids(), lm.post_ids("An image classifier reports: tabby 0.61; tiger cat 0.20; lynx 0.05.")]
    caps = lm.caption_ids(["A cat.", "A tabby cat sleeping on a sofa next to a remote control."])
    together, _ = lm.nll(soft, post, caps)
    alone = [lm.nll(soft[i:i + 1], post[i:i + 1], caps[i:i + 1])[0].item() for i in range(2)]
    assert together.tolist() == pytest.approx(alone, rel=2e-4)
    emb, mask, labels, lp = lm.build(soft, post, caps)
    assert mask[0, 0] == 0 and mask[1, 0] == 1 and (labels[0] == -100).sum() > 0 and labels[0, len(caps[0])] == lm.eos_id
    assert emb.shape[1] == lp + len(caps[1]) + 1
    both = lm.generate(soft, post, max_new_tokens=8)
    assert both == [lm.generate(soft[i:i + 1], post[i:i + 1], max_new_tokens=8)[0] for i in range(2)]
    with pytest.raises(ValueError):
        lm.build(soft, post[:1])


def test_prefix_init_and_caption_truncation(lm):
    assert lm.prefix_init(8).shape == (8, lm.d) and lm.prefix_init(3).shape == (3, lm.d)
    assert len(lm.caption_ids(["word " * 200], max_tokens=48)[0]) == 48


# ---------------------------------------------------------------- end to end, with made-up expert features

def _args(feats, out, arm, **kw):
    base = dict(arm=arm, lm=LM, feats=str(feats), out=str(out), seed=0, epochs=3.0, bs=4, lr=1e-3, m=4, hidden=32, clip=1.0,
                limit_train=None, eval=["val"], eval_bs=4, eval_shuffled=False, max_new_tokens=6, log_every=2, ckpt_every=3,
                bench=0, force=False, device="cpu", lora=0, lora_lr=1e-3, images=None, enc_lr=1e-4, dtype="auto")
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture(scope="module")
def feats(tmp_path_factory):
    root = tmp_path_factory.mktemp("feats")
    rs = np.random.RandomState(0)
    for split, n in (("train", 8), ("val", 4)):
        ids = [im.cocoid for im in load_split(split, n)]
        json.dump(ids, open(root / f"{split}_ids.json", "w"))
        for net, kinds in (("nsfw", {"a": 6, "z": 2, "grid": (5, 6)}), ("in1k", {"z": 12})):
            os.makedirs(root / net, exist_ok=True)
            for kind, shape in kinds.items():
                shape = (n,) + (shape if isinstance(shape, tuple) else (shape,))
                np.save(root / net / f"{split}_{kind}.npy", rs.randn(*shape).astype(np.float16 if kind == "grid" else np.float32))
    json.dump({"head": {"id2label": {"0": "normal", "1": "nsfw"}}}, open(root / "nsfw" / "meta.json", "w"))
    json.dump({"head": {"id2label": {str(i): f"thing{i}, alias" for i in range(12)}}}, open(root / "in1k" / "meta.json", "w"))
    return root


@pytest.mark.parametrize("arm", ["nsfw_hidden", "nsfw_outputs", "nsfw_text", "nsfw_shuffled", "none", "nsfw_grid", "in1k_text"])
def test_every_kind_of_arm_trains_and_evaluates(arm, feats, tmp_path, lm):
    result = T.run(_args(feats, tmp_path, arm, eval_shuffled=True), lm)
    run_dir = tmp_path / f"{arm}_s0"
    gens = json.load(open(run_dir / "gens_val.json"))
    assert result["steps"] == 6 and len(gens) == 4 and all(isinstance(v, str) for v in gens.values())
    assert np.isfinite(result["eval"]["val"]["nll_per_caption"]) and len(result["eval"]["val"]["nll_per_caption_by_image"]) == 4
    assert result["eval"]["val"]["captions"] == sum(len(im.captions) for im in load_split("val", 4))
    assert (run_dir / "cond.pt").exists() and not (run_dir / "ckpt.pt").exists()
    reads_expert = ARMS[arm].vector is not None or ARMS[arm].grid is not None
    assert ("val_shuffled_at_test" in result["eval"]) == (reads_expert and not ARMS[arm].shuffle)
    again = T.run(_args(feats, tmp_path, arm), lm)                              # a finished run is not repeated
    assert again["loss_curve"] == result["loss_curve"]


def test_arms_of_a_seed_see_the_same_examples_and_start_from_the_same_loss(feats, tmp_path, lm):
    first = {arm: T.run(_args(feats, tmp_path, arm, epochs=0.5, log_every=1, eval=[]), lm)["loss_curve"][0][1] for arm in ("none", "nsfw_hidden", "nsfw_outputs")}
    assert first["none"] == pytest.approx(first["nsfw_hidden"], rel=1e-5) == pytest.approx(first["nsfw_outputs"], rel=1e-5)


def test_resume_from_a_checkpoint_gives_the_same_conditioner(feats, tmp_path, lm, monkeypatch):
    straight = tmp_path / "straight"
    T.run(_args(feats, straight, "nsfw_hidden", eval=[]), lm)
    resumed = tmp_path / "resumed"
    real_save, kept = torch.save, {}

    def save_and_keep(obj, path, *a, **k):
        real_save(obj, path, *a, **k)
        if str(path).endswith("ckpt.pt.tmp") and "ckpt" not in kept:
            kept["ckpt"] = str(tmp_path / "kept.pt")
            shutil.copy(path, kept["ckpt"])

    monkeypatch.setattr(torch, "save", save_and_keep)
    T.run(_args(feats, tmp_path / "donor", "nsfw_hidden", eval=[]), lm)          # leaves a copy of its step-3 checkpoint
    monkeypatch.setattr(torch, "save", real_save)
    os.makedirs(resumed / "nsfw_hidden_s0")
    shutil.copy(kept["ckpt"], resumed / "nsfw_hidden_s0" / "ckpt.pt")
    T.run(_args(feats, resumed, "nsfw_hidden", eval=[]), lm)
    a = torch.load(straight / "nsfw_hidden_s0" / "cond.pt", weights_only=True)
    b = torch.load(resumed / "nsfw_hidden_s0" / "cond.pt", weights_only=True)
    assert a.keys() == b.keys() and all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)


def test_shuffled_arm_reads_another_image_and_text_arm_reads_the_logits(feats, lm):
    shuffled = T.load_data(ARMS["nsfw_shuffled"], lm, str(feats), "train", None, seed=0)
    assert not (shuffled.source == np.arange(len(shuffled))).any()
    plain = T.load_data(ARMS["nsfw_hidden"], lm, str(feats), "train", 5, seed=0)
    assert (plain.source == np.arange(5)).all() and plain.vector.shape == (5, 6) and len(plain.cap_ids) == 5
    text = T.load_data(ARMS["in1k_text"], lm, str(feats), "val", None, seed=0)
    z = np.load(feats / "in1k" / "val_z.npy")
    assert f"thing{int(z[0].argmax())} " in lm.tok.decode(text.post[0]) and text.vector is None
    assert T.load_data(ARMS["none"], lm, str(feats), "val", None, seed=0).post[0] == lm.post_ids()


def test_reduced_arm_uses_the_training_fit_for_every_split(feats, tmp_path, lm, monkeypatch):
    monkeypatch.setitem(ARMS, "tiny_pca", Arm(vector=("nsfw", "a"), reduce=("pca", 2)))
    train_all = np.load(feats / "nsfw" / "train_a.npy")
    val = T.load_data(ARMS["tiny_pca"], lm, str(feats), "val", 3, seed=0)
    want = reducer("pca", 2, train_all)(np.load(feats / "nsfw" / "val_a.npy")[:3])
    assert val.vector.shape == (3, 2) and np.allclose(val.vector.numpy(), want, atol=1e-5)
    result = T.run(_args(feats, tmp_path, "tiny_pca"), lm)
    assert np.isfinite(result["eval"]["val"]["nll_per_caption"])


def test_arm_with_a_trained_image_encoder(feats, tmp_path, lm, monkeypatch):
    from PIL import Image
    from transformers import ViTConfig, ViTModel
    root = tmp_path / "images"
    rs = np.random.RandomState(0)
    for im in load_split("train", 8) + load_split("val", 4):
        os.makedirs(root / im.folder, exist_ok=True)
        Image.fromarray(rs.randint(0, 255, (40, 60, 3), dtype=np.uint8)).save(root / im.relpath)
    tiny = lambda kind: ViTModel(ViTConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32), add_pooling_layer=False)
    monkeypatch.setattr(T, "make_encoder", tiny)
    with pytest.raises(ValueError):
        T.run(_args(feats, tmp_path / "no_images", "pixels_scratch"), lm)       # needs --images
    before = None
    real_make = T.make_conditioner

    def make_and_remember(*a, **k):
        nonlocal before
        cond = real_make(*a, **k)
        before = {n: p.detach().clone() for n, p in cond.encoder.named_parameters()}
        return cond

    monkeypatch.setattr(T, "make_conditioner", make_and_remember)
    result = T.run(_args(feats, tmp_path, "pixels_scratch", images=str(root)), lm)
    state = torch.load(tmp_path / "pixels_scratch_s0" / "cond.pt", weights_only=True)
    moved = [n for n, p in before.items() if not torch.equal(p, state["encoder." + n])]
    assert moved and np.isfinite(result["eval"]["val"]["nll_per_caption"])       # the encoder was trained and saved
    assert result["trained_parameters"] > sum(p.numel() for p in before.values())


def test_public_encoder_choices():
    with pytest.raises(ValueError):
        T.make_encoder("nope")
    assert ARMS["pixels_scratch"].pixels == "scratch" and ARMS["pixels_in21k"].pixels == "in21k"


def test_misaligned_features_are_rejected(feats, tmp_path, lm):
    bad = tmp_path / "bad"
    shutil.copytree(feats, bad)
    json.dump([1, 2, 3, 4], open(bad / "val_ids.json", "w"))
    with pytest.raises(ValueError):
        T.load_data(ARMS["none"], lm, str(bad), "val", None, seed=0)
    ids = json.load(open(feats / "val_ids.json"))
    json.dump(ids[:3], open(bad / "val_ids.json", "w"))
    with pytest.raises(ValueError):
        T.load_data(ARMS["nsfw_hidden"], lm, str(bad), "val", None, seed=0)


def test_too_few_images_for_a_batch_is_an_error(feats, tmp_path, lm):
    with pytest.raises(ValueError):
        T.run(_args(feats, tmp_path, "none", bs=64), lm)


def test_scoring_finished_runs_end_to_end(feats, tmp_path, lm):
    from study.score import load_runs, score_runs
    for arm in ("nsfw_hidden", "none"):
        T.run(_args(feats, tmp_path, arm, eval_shuffled=True), lm)
    os.makedirs(tmp_path / "unfinished_s0")                                      # a run without a result is skipped
    runs = load_runs(str(tmp_path), "val", seed=0)
    assert set(runs) == {"nsfw_hidden", "nsfw_hidden@shuffled_at_test", "none"} and load_runs(str(tmp_path), "val", seed=1) == {}
    scores = score_runs(runs, "val", "simple")
    assert scores["images"] == 4 and set(scores["arms"]) == set(runs)
    for arm, s in scores["arms"].items():
        assert s["cider"] >= 0 and len(scores["_per_image"][arm]["cider"]) == 4 and len(scores["_per_image"][arm]["nll"]) == 4
    hidden, shuffled = scores["arms"]["nsfw_hidden"], scores["arms"]["nsfw_hidden@shuffled_at_test"]
    assert hidden["nll_per_caption"] != shuffled["nll_per_caption"]              # each variant reports its own likelihood
    assert gate_verdict(scores)["verdict"] == "INCOMPLETE"
    with pytest.raises(ValueError):
        score_runs({}, "val", "simple")
    runs["none"]["gens"].pop(next(iter(runs["none"]["gens"])))
    with pytest.raises(ValueError):
        score_runs(runs, "val", "simple")


def test_toolkit_tokenizer_lowercases_and_drops_punctuation():
    pytest.importorskip("pycocoevalcap")
    if shutil.which("java") is None:
        pytest.skip("needs Java")
    from study.cider import ptb_tokens
    out = ptb_tokens({"1": ["A man's dog, running!"], "2": ["Two cats.", ""]})
    assert out["1"] == [["a", "man", "'s", "dog", "running"]] and out["2"] == [["two", "cats"], []]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_training_and_evaluation_run_on_an_apple_gpu(feats, tmp_path):
    result = T.run(_args(feats, tmp_path, "nsfw_hidden", device="mps", epochs=1.0))      # no float64 anywhere on the device
    assert np.isfinite(result["eval"]["val"]["nll_per_caption"])


def test_lora_baseline_starts_as_the_frozen_model_and_trains_only_the_adapters(feats, tmp_path, lm):
    torch.manual_seed(0)
    adapted = BridgedLM(LM, torch.device("cpu"), lora_rank=4)
    assert len(adapted.lora) == 2 * 2 * adapted.lm.config.num_hidden_layers          # A and B for two layers per block
    soft, post, caps = lm.prefix_init(4)[None], [lm.post_ids()], lm.caption_ids(["A red bus."])
    assert adapted.nll(soft, post, caps)[0].item() == pytest.approx(lm.nll(soft, post, caps)[0].item(), rel=1e-5)
    before = {n: p.detach().clone() for n, p in adapted.lm.named_parameters() if not p.requires_grad}
    b_before = adapted.lora[1].detach().clone()
    result = T.run(_args(feats, tmp_path, "nsfw_text", lora=4), adapted)
    assert result["arm"] == "nsfw_text_lora" and (tmp_path / "nsfw_text_lora_s0" / "lora.pt").exists()
    assert not torch.equal(adapted.lora[1], b_before)                               # the adapters moved
    assert all(torch.equal(p, before[n]) for n, p in adapted.lm.named_parameters() if n in before)   # nothing else did
    with pytest.raises(ValueError):
        T.run(_args(feats, tmp_path / "x", "none", lora=0), adapted)                # adapted model, frozen-model run
    with pytest.raises(ValueError):
        T.run(_args(feats, tmp_path / "y", "none", lora=4), lm)
    with pytest.raises(ValueError):
        from study.model import add_lora
        add_lora(torch.nn.Linear(2, 2), 2, 4.0)


def test_benchmark_mode_writes_no_result(feats, tmp_path, lm):
    assert T.run(_args(feats, tmp_path, "none", bench=2), lm) is None
    assert not (tmp_path / "none_s0" / "result.json").exists()


def test_final_linear_input_is_caught_for_any_architecture():
    """A classifier that is not a ViT: the stored activation is what its last linear layer reads."""
    from transformers import ResNetConfig, ResNetForImageClassification

    from study.extract import final_linear, run_auto

    torch.manual_seed(0)
    net = ResNetForImageClassification(ResNetConfig(embedding_size=8, hidden_sizes=[8, 16], depths=[1, 1], num_labels=3)).eval()
    x = torch.randn(2, 3, 64, 64)
    out = run_auto(net, True, x)
    assert out["a"].shape == (2, 16) and out["z"].shape == (2, 3)
    assert torch.allclose(final_linear(net)(out["a"]), net(pixel_values=x).logits, atol=1e-5)
    assert not final_linear(net)._forward_pre_hooks                       # the hook is gone


def test_text_arm_can_list_more_classes_with_more_digits():
    from study.arms import ARMS, facts_text

    labels = {i: f"c{i}" for i in range(7)}
    z = np.arange(7.0)
    assert facts_text(z, labels).count(";") == 4                           # the registered default: five classes
    wide = facts_text(z, labels, ARMS["emotion_text"].text_top_k)
    assert wide.count(";") == 6 and wide.startswith("An image classifier reports: c0 0.00; c1")
    assert "c5 0.2328; c6 0.6327." in facts_text(z, labels, 20, 4)       # softmax of 0..6, four decimals
    assert ARMS["nsfw_text"].text_top_k == 5 and ARMS["nsfw_text"].text_digits == 2


def test_a_batch_computed_in_pieces_gives_the_same_training(feats, tmp_path, lm):
    """--accum splits each batch to save memory; the gradient, and so the trained conditioner, must not change."""
    whole = T.run(_args(feats, tmp_path / "whole", "nsfw_hidden", eval=[], epochs=2.0), lm)
    pieces = T.run(_args(feats, tmp_path / "pieces", "nsfw_hidden", eval=[], epochs=2.0, accum=2), lm)
    assert pieces["settings"]["accum"] == 2 and "accum" not in whole["settings"]
    a = torch.load(tmp_path / "whole" / "nsfw_hidden_s0" / "cond.pt", weights_only=True)
    b = torch.load(tmp_path / "pieces" / "nsfw_hidden_s0" / "cond.pt", weights_only=True)
    worst = max(float((a[k].float() - b[k].float()).abs().max()) for k in a)
    assert worst < 2e-4, worst
    assert abs(whole["loss_curve"][-1][1] - pieces["loss_curve"][-1][1]) < 1e-3
    with pytest.raises(ValueError, match="accum"):
        T.run(_args(feats, tmp_path / "bad", "nsfw_hidden", eval=[], accum=9), lm)


def test_linear_projection_is_one_layer_and_trains(feats, tmp_path, lm):
    result = T.run(_args(feats, tmp_path, "nsfw_hidden", eval=[], hidden=0), lm)
    state = torch.load(tmp_path / "nsfw_hidden_s0" / "cond.pt", weights_only=True)
    assert [k for k in state if k.startswith("mlp.")] == ["mlp.0.weight", "mlp.0.bias"]
    assert float(state["mlp.0.weight"].abs().max()) > 0 and result["settings"]["hidden"] == 0


def test_report_merges_jobs_variants_and_seeds(tmp_path):
    """Runs from several jobs and settings end in one table; a variant directory becomes ``arm[variant]``."""
    from study import report as R
    from study.coco import load_split

    images = load_split("test", 4)
    caps = {str(im.cocoid): im.captions[0] for im in images}

    def write(job, vdir, arm, seed, gens):
        d = tmp_path / job / vdir / f"{arm}_s{seed}"
        d.mkdir(parents=True)
        ev = {"nll_per_caption": 1.0, "nll_per_token": 0.1, "nll_per_caption_by_image": [1.0] * len(gens)}
        (d / "result.json").write_text(json.dumps({"arm": arm, "eval": {"test": ev}}))
        (d / "gens_test.json").write_text(json.dumps(gens))

    write("job1", "runs", "good", 0, caps)
    write("job2", "runs", "good", 1, caps)
    write("job2", "runs", "bad", 0, {k: "a" for k in caps})
    write("job3", "runs_lr3e-4", "good", 0, {k: "a" for k in caps})
    found = R.collect(str(tmp_path), "test")
    assert set(found) == {("good", 0), ("good", 1), ("bad", 0), ("good[lr3e-4]", 0)}
    rows, per, groups = R.table(found, "test", "caption", "simple")
    assert rows["good"]["seeds"] == [0, 1] and rows["good"]["sd"] == 0.0 and rows["bad"]["sd"] is None
    assert rows["good"]["mean"] > rows["bad"]["mean"] == rows["good[lr3e-4]"]["mean"]
    c = R.compare(per, groups, found, "good", "bad")
    assert list(c["by_seed"]) == ["0"] and c["mean_diff"] > 0
    write("job4", "runs", "good", 1, caps)
    with pytest.raises(ValueError, match="twice"):
        R.collect(str(tmp_path), "test")
    assert R.label_of("x@shuffled_at_test", "v") == "x[v]@shuffled_at_test"


def test_domain_split_is_fixed_and_covers_every_image():
    from study.domain import DOMAINS, split_ids
    parts = split_ids("leaf", 1000)
    assert sorted(parts["train"] + parts["val"] + parts["test"]) == list(range(1000))
    assert (len(parts["test"]), len(parts["val"])) == (200, 100) and parts == split_ids("leaf", 1000)
    assert parts["test"] != split_ids("emotion", 1000)["test"]
    for d in DOMAINS.values():
        assert d.expert in d.nets and len(set(d.answers)) == len(d.answers) > 1


def test_label_match_ignores_case_and_punctuation():
    from study.domain import label_match
    assert label_match("Brown spot.", ("brown spot",) * 10) == 1.0 and label_match(" brown  spot ", ("brown spot",)) == 1.0
    assert label_match("blast", ("brown spot",)) == 0.0 and label_match("", ("blast",)) == 0.0


@pytest.fixture(scope="module")
def own_feats(tmp_path_factory):
    """A stored directory as ``python -m study.domain`` writes it, with random features."""
    root = tmp_path_factory.mktemp("own")
    rs = np.random.RandomState(0)
    json.dump({"domain": "leaf", "question": "Which disease does this rice leaf show?", "answers": ["blast", "brown spot"]},
              open(root / "domain.json", "w"))
    os.makedirs(root / "leaf")
    for split, ids in (("train", [5, 7, 8, 11, 12, 13, 14, 20]), ("val", [1, 2, 3, 30])):
        json.dump(ids, open(root / f"{split}_ids.json", "w"))
        json.dump([("blast", "brown spot")[i % 2] for i in ids], open(root / f"{split}_answers.json", "w"))
        np.save(root / "leaf" / f"{split}_a.npy", rs.randn(len(ids), 10).astype(np.float32))
        np.save(root / "leaf" / f"{split}_z.npy", rs.randn(len(ids), 8).astype(np.float32))
    json.dump({"head": {"id2label": {str(i): f"class {i}" for i in range(8)}}}, open(root / "leaf" / "meta.json", "w"))
    return root


@pytest.mark.parametrize("arm", ["leaf_outputs", "leaf_text", "leaf_shuffled", "none"])
def test_a_domain_task_trains_and_is_scored_by_label(arm, own_feats, tmp_path, lm):
    result = T.run(_args(own_feats, tmp_path, arm, task="domain", vqa=None, steps=5, eval_shuffled=True), lm)
    gens = json.load(open(tmp_path / f"{arm}_own_s0" / "gens_val.json"))
    assert result["task"] == "domain" and result["domain"] == "leaf" and result["steps"] == 5
    assert [g["image_id"] for g in gens] == [1, 2, 3, 30] and all(g["accuracy"] in (0.0, 1.0) for g in gens)
    assert result["eval"]["val"]["questions"] == 4 and np.isfinite(result["eval"]["val"]["nll_per_answer"])
    assert ("val_shuffled_at_test" in result["eval"]) == (arm == "leaf_outputs")


def test_domain_prompt_holds_the_question_and_the_experts_sentence(own_feats, lm):
    data = T.load_data(ARMS["leaf_text"], lm, str(own_feats), "val", None, 0, domain=True)
    text = lm.tok.decode(T.prompts(lm, data, [0], [0])[0])
    assert "Which disease does this rice leaf show?" in text and "An image classifier reports: class 0" in text
    assert [q[0].answer for q in data.questions] == ["brown spot", "blast", "brown spot", "blast"]


def test_domain_answers_for_other_images_are_rejected(own_feats, tmp_path, lm):
    import shutil
    bad = tmp_path / "bad"
    shutil.copytree(own_feats, bad)
    json.dump(["blast"] * 3, open(bad / "val_answers.json", "w"))
    with pytest.raises(ValueError):
        T.load_data(ARMS["none"], lm, str(bad), "val", None, 0, domain=True)


def test_report_scores_a_domain_job_by_itself(own_feats, tmp_path, lm):
    from study import report as R
    for job in ("o-leaf", "o-other"):
        T.run(_args(own_feats, tmp_path / job / "runs", "none", task="domain", vqa=None, steps=2), lm)
    with pytest.raises(ValueError, match="twice"):
        R.collect(str(tmp_path), "val", "domain")
    found = R.collect(str(tmp_path), "val", "domain", jobs="o-leaf")
    rows, per, groups = R.table(found, "val", "domain", "simple")
    assert set(found) == {("none", 0)} and 0.0 <= rows["none"]["mean"] <= 100.0 and len(per["none#0"]) == 4


def test_domain_arms_and_linear_read_out(own_feats):
    from study.domain import arms, probe
    listed = arms("leaf")
    assert listed["vector"] == ["leaf_outputs", "leaf_hidden", "leaf_hidden_rand8", "dinov2cat_hidden", "clip_hidden"]
    assert set(listed["all"]) >= {"none", "leaf_shuffled", "leaf_text"} and all(a in ARMS for a in listed["all"] + listed["lora"])
    assert arms("emotion")["parent"] == ["in21k_hidden"] and arms("aigen")["vector"][2] == "aigen_hidden_rand2"
    with pytest.raises(FileNotFoundError):                                       # the fixture stores the expert's features only
        probe(str(own_feats))


def test_sentence_table_answers_from_the_rounded_sentence(tmp_path):
    """Two classes whose rounded probabilities take two values: the table reads the label off the sentence when the
    label follows it, and the count of sentences is the count of different rounded outputs."""
    from study.domain import sentences
    json.dump({"domain": "aigen", "question": "Is this image real or generated?", "answers": ["generated", "real"]},
              open(tmp_path / "domain.json", "w"))
    os.makedirs(tmp_path / "aigen")
    json.dump({"head": {"id2label": {"0": "ai", "1": "hum"}}}, open(tmp_path / "aigen" / "meta.json", "w"))
    for split, n in (("train", 8), ("val", 4), ("test", 6)):
        z = np.array([[4.0, -4.0] if i % 2 else [-4.0, 4.0] for i in range(n)], dtype=np.float32)
        z += 1e-4 * np.arange(n)[:, None]                                        # differences the rounding removes
        np.save(tmp_path / "aigen" / f"{split}_z.npy", z)
        json.dump(list(range(n)), open(tmp_path / f"{split}_ids.json", "w"))
        json.dump([("real", "generated")[i % 2] for i in range(n)], open(tmp_path / f"{split}_answers.json", "w"))
    got = sentences(str(tmp_path))
    assert got["distinct_test_sentences"] == 2 and got["test_sentences_seen"] == 100.0 and got["table_accuracy"] == 100.0
    json.dump(["real"] * 6, open(tmp_path / "test_answers.json", "w"))             # labels the sentence does not follow
    assert sentences(str(tmp_path))["table_accuracy"] == 50.0

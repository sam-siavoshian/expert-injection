import numpy as np

from study.probe import Ridge, average_precision, mean_ap, probe


def test_average_precision_matches_a_hand_count():
    # ranked: hit, miss, hit -> precisions at the hits are 1/1 and 2/3
    assert abs(average_precision(np.array([0.9, 0.5, 0.1]), np.array([1.0, 0.0, 1.0])) - (1 + 2 / 3) / 2) < 1e-12
    assert np.isnan(average_precision(np.array([0.9, 0.5]), np.array([0.0, 0.0])))
    assert average_precision(np.array([0.1, 0.9]), np.array([0.0, 1.0])) == 1.0


def test_ridge_equals_the_closed_form():
    rs = np.random.RandomState(0)
    x, y = rs.randn(200, 5), rs.randn(200, 3)
    model = Ridge(x, y)
    xs = (x - x.mean(0)) / (x.std(0) + 1e-6)
    w = np.linalg.solve(xs.T @ xs + 0.1 * 200 * np.eye(5), xs.T @ (y - y.mean(0)))
    assert np.allclose(model.predict(x, 0.1), xs @ w + y.mean(0), atol=1e-8)


def test_probe_separates_an_informative_vector_from_noise():
    rs = np.random.RandomState(1)
    truth = (rs.rand(1500, 4) < 0.3).astype(np.float64)
    informative = truth @ rs.randn(4, 6) + 0.1 * rs.randn(1500, 6)
    noise = rs.randn(1500, 6)
    parts = lambda a: (a[:1000], truth[:1000], a[1000:1200], truth[1000:1200], a[1200:], truth[1200:])
    good, bad = probe(*parts(informative)), probe(*parts(noise))
    assert good["test_map"] > 0.95 and bad["test_map"] < 0.45 and good["width"] == 6
    assert abs(mean_ap(noise[1200:, :4], truth[1200:]) - 0.3) < 0.1


def test_calibration_curve_and_leave_one_out():
    from study.probe_predict import fit, leave_one_out, spearman

    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y = 2 + 3 * x - 0.5 * x ** 2
    assert np.allclose(np.polyval(fit(x, y), 5.0), 2 + 15 - 12.5)
    assert leave_one_out(x, y).max() < 1e-8                       # an exact quadratic is recovered without any one point
    assert spearman(x, y[::-1].copy()) < 0 < spearman(x, x ** 3)


def test_probe_reports_one_precision_per_category_and_their_mean():
    rng = np.random.default_rng(1)
    y = (rng.random((300, 4)) < 0.4).astype(np.float64)
    x = y @ rng.standard_normal((4, 12)) + 0.1 * rng.standard_normal((300, 12))
    r = probe(x[:200], y[:200], x[200:250], y[200:250], x[250:], y[250:])
    assert len(r["test_ap"]) == 4 and abs(np.mean(r["test_ap"]) - r["test_map"]) < 1e-12


def test_named_by_category_counts_only_images_that_have_the_category():
    from study.analyze import CATEGORIES, named_by_category
    names = sorted(CATEGORIES)
    out = named_by_category(["a dog on a couch", "a cat", "two dogs"], [{"dog", "couch"}, {"dog"}, {"dog"}])
    assert out[names.index("dog")] == 2 / 3 and out[names.index("couch")] == 1.0
    assert np.isnan(out[names.index("cat")])                       # named once, annotated never: no image to count


def test_text_prompts_counts_the_different_sentences(tmp_path):
    import json
    from study.arms import Arm
    from study.probe import text_prompts
    net = tmp_path / "toy"
    net.mkdir()
    (net / "meta.json").write_text(json.dumps({"head": {"id2label": {"0": "a", "1": "b"}}}))
    np.save(net / "test_z.npy", np.array([[9.0, 0.0], [9.0, 0.0], [0.0, 0.0], [0.001, 0.0]]))   # the last two round alike
    assert text_prompts(str(tmp_path), Arm(text="toy")) == {"classes": 2, "images": 4, "distinct_sentences": 2}

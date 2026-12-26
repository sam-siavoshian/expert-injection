import numpy as np

from study.false_copy import blocks, copies, decode, inner, lora_hash, update_cos, update_table


def pair(rng, a=None):
    a = rng.standard_normal((4, 60)) if a is None else a
    return a, rng.standard_normal((50, 4))


def test_inner_matches_full_matrices():
    rng = np.random.default_rng(1); p, q = pair(rng), pair(rng)
    assert np.isclose(inner(p, q), ((p[1] @ p[0]) * (q[1] @ q[0])).sum())


def test_hash_ignores_scale_and_factor_change_and_separates_strangers():
    rng = np.random.default_rng(2); a, b = pair(rng); m = np.linalg.qr(rng.standard_normal((4, 4)))[0]
    h = lora_hash([(a, b)], (64,))[64]
    assert (lora_hash([(3 * a, b)], (64,))[64] == h).all()
    assert (lora_hash([(m.T @ a, b @ m)], (64,))[64] == h).mean() > 0.98
    assert (lora_hash([pair(rng)], (64,))[64] == h).mean() < 0.75
    assert lora_hash([(a, 0 * b)], (64,)) == {}


def test_copies_stay_close():
    rng = np.random.default_rng(3); mods = [pair(rng)]
    for c in copies(mods, rng).values():
        assert update_cos(mods, c) > 0.6


def test_decode_bf16():
    x = np.array([1.0, -2.5, 0.0], "<f4")
    assert (decode((x.view("<u4") >> 16).astype("<u2").tobytes(), "BF16") == x).all()


def test_tables_match_pair_by_pair():
    rng = np.random.default_rng(4); p = [pair(rng) for _ in range(3)]
    t = update_table(np.stack([a for a, _ in p]), np.stack([b for _, b in p]))
    assert all(np.isclose(t[i, j], update_cos([p[i]], [p[j]])) for i in range(3) for j in range(3))
    assert (blocks(np.ones((6, 6)), 3) == 4).all()

"""Checks that decide whether data/chess_public.npz can be trusted.  Prints the numbers and
writes results/chess_public_checks.json.

    OMP_NUM_THREADS=2 nice -n 10 python experiments/30b_check_chess_public.py
"""
import itertools
import json
import os
import sys

import numpy as np
import onnxruntime as ort
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from graft import chess_public as cp  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
NETS = ["maia-1100", "maia-1500", "maia-1900"]
STRONG = "t60-384x30"                           # a strong Leela net, checked but not stored
LABELS = ["sf_value_class", "in_check", "capture_available", "check_available", "mate_in_one",
          "can_castle", "material_class", "phase", "enriched", "split"]


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def main():
    torch.set_num_threads(2)
    d = np.load(os.path.join(ROOT, "data", "chess_public.npz"))
    fen, split, sf = d["fen"], d["split"], d["sf_best"]
    mask = np.unpackbits(d["legal_packed"], axis=1, count=cp.N_POLICY).astype(bool)
    n, rows = len(fen), np.arange(len(fen))
    test = np.where(split == 2)[0][:2000]
    boards = [fen[i] + " 0 1" for i in test]
    R = {"n": n}

    # --- splits and duplicates
    keys = np.array([" ".join(f.split()[:2]) for f in fen])
    R["distinct_fens"] = len(set(fen.tolist()))
    R["distinct_placement_and_turn"] = len(set(keys.tolist()))
    R["fens_shared_between_splits"] = sum(
        len(set(keys[split == a].tolist()) & set(keys[split == b].tolist())) for a, b in ((0, 1), (0, 2), (1, 2)))
    R["min_legal_moves"] = int(d["n_legal"].min())
    R["mask_bits_equal_legal_move_count"] = bool((mask.sum(1) == d["n_legal"]).all())  # one index per move
    R["sf_best_available"] = float((sf >= 0).mean())
    R["sf_best_is_legal"] = float(mask[rows, sf].mean())

    # --- per net: legal mass, legality of the top move, reconstruction, float16 storage
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    for name in NETS:
        key, net, r = name.replace("-", ""), cp.load_net(name), {}
        out = cp.run(net, boards)
        p, m = softmax(out["logits"]), mask[test]
        legal_mass = (p * m).sum(1)
        r["legal_mass_mean"], r["legal_mass_median"], r["legal_mass_min"] = map(float, (
            legal_mass.mean(), np.median(legal_mass), legal_mass.min()))
        r["raw_argmax_is_legal"] = float(m[np.arange(len(test)), out["logits"].argmax(1)].mean())
        top = cp.masked(out["logits"], m).argmax(1)
        r["masked_argmax_is_legal"] = float(m[np.arange(len(test)), top].mean())
        r["masked_argmax_equals_stored_top1"] = float((top == d["top1_" + key][test]).mean())
        r["history_zeros"] = {}                                    # the alternative input convention
        z = cp.run(net, boards, history="zeros")["logits"]
        r["history_zeros"]["legal_mass_mean"] = float((softmax(z) * m).sum(1).mean())
        r["history_zeros"]["sf_agreement"] = float((cp.masked(z, m).argmax(1) == sf[test]).mean())
        # 500 positions: torch rebuild vs onnxruntime, and W a + b vs logits
        x = np.stack([cp.planes(cp.chess.Board(b)) for b in boards[:500]])
        ref = ort.InferenceSession(cp.onnx_path(name), so).run(["/output/policy"], {"/input/planes": x})[0]
        W, b = d["W_" + key], d["b_" + key]
        W2, b2 = cp.policy_head_linear(net)
        r["W_b_stored_equal_recomputed"] = bool((W == W2).all() and (b == b2).all())
        r["torch_vs_onnxruntime_max_abs"] = float(np.abs(out["logits"][:500] - ref).max())
        r["recon_max_abs_float32_a"] = float(np.abs(out["a"][:500] @ W.T + b - out["logits"][:500]).max())
        stored = d["a_" + key][test].astype(np.float32) @ W.T + b  # stored float16 a, all 2000
        r["recon_max_abs_stored_float16_a"] = float(np.abs(stored[:500] - out["logits"][:500]).max())
        r["top1_from_stored_a_equals_stored_top1"] = float((cp.masked(stored, m).argmax(1) == top).mean())
        r["legal_mass_mean_from_stored_a"] = float((softmax(stored) * m).sum(1).mean())
        r["a_shape"], r["a_zero_fraction"] = list(d["a_" + key].shape), float((d["a_" + key][test] == 0).mean())
        r["taps_max_abs_err_stored"] = float(np.abs(d["taps_" + key][test].astype(np.float32) - out["taps"]).max())
        R[name] = r

    # --- agreement with Stockfish and between nets (stored masked top-1, all positions / test split)
    top1 = {k: d["top1_" + k.replace("-", "")] for k in NETS}
    nat = ~d["enriched"]
    R["sf_agreement"] = {k: {"all": float((v == sf).mean()), "test": float((v == sf)[split == 2].mean()),
                             "natural_only": float((v == sf)[nat].mean())} for k, v in top1.items()}
    R["pairwise_agreement"] = {a + " vs " + b: {"all": float((top1[a] == top1[b]).mean()),
                                                "test": float((top1[a] == top1[b])[split == 2].mean())}
                               for a, b in itertools.combinations(NETS, 2)}
    R["all_three_agree"] = float(((top1[NETS[0]] == top1[NETS[1]]) & (top1[NETS[1]] == top1[NETS[2]])).mean())

    # --- class balance
    R["class_balance"] = {k: {str(c): round(float(f), 4) for c, f in
                              zip(*np.unique(d[k], return_counts=True)[:1], np.bincount(d[k].astype(int)) / n)}
                          for k in LABELS}
    R["class_balance"]["mate_in_one_natural_only"] = float(d["mate_in_one"][nat].mean())
    R["class_balance"]["sf_forced_mate_share"] = float((d["sf_mate"] != 0).mean())
    R["class_balance"]["black_to_move"] = float(np.mean([f.split()[1] == "b" for f in fen]))
    R["sf_depth_quartiles"] = np.percentile(d["sf_depth"], [0, 25, 50, 75, 100]).tolist()

    # --- linear probes on maia-1900 (10k train, 2k test, no tuning)
    tr, te = np.where(split == 0)[0][:10000], test
    a = d["a_maia1900"]
    logits = a[np.concatenate([tr, te])].astype(np.float32) @ d["W_maia1900"].T + d["b_maia1900"]
    m = mask[np.concatenate([tr, te])]
    floor = logits[:len(tr)][m[:len(tr)]].min()                    # illegal moves: lowest legal train logit
    feats = {
        "a (4096)": a[np.concatenate([tr, te])].astype(np.float32),
        "masked logits (1858)": np.where(m, logits, floor),
        "played distribution (1858)": softmax(np.where(m, logits, -1e9)),
        "pooled taps (3x64)": d["taps_maia1900"][np.concatenate([tr, te])].astype(np.float32).reshape(len(m), -1),
    }
    R["probes_maia1900"] = {}
    for target in ("sf_value_class", "mate_in_one"):
        y = d[target].astype(int)
        ytr, yte = y[tr], y[te]
        r = {"majority_rate": float(np.bincount(yte).max() / len(yte)), "test_positives": int(yte.sum()) if target == "mate_in_one" else None}
        for fname, X in feats.items():
            sc = StandardScaler().fit(X[:len(tr)])
            clf = LogisticRegression(max_iter=300).fit(sc.transform(X[:len(tr)]), ytr)
            pred, prob = clf.predict(sc.transform(X[len(tr):])), clf.predict_proba(sc.transform(X[len(tr):]))
            r[fname] = {"accuracy": float((pred == yte).mean()),
                        "balanced_accuracy": float(balanced_accuracy_score(yte, pred)),
                        "iterations": int(clf.n_iter_.max())}
            if target == "mate_in_one":
                r[fname]["auc"] = float(roc_auc_score(yte, prob[:, 1]))
            print(target, fname, r[fname], flush=True)
        R["probes_maia1900"][target] = r

    # --- a strong Leela net through the same loader (not stored: its a has 24576 dims)
    sub = boards[:1000]
    out = cp.run(cp.load_net(STRONG), sub, batch_size=50)
    m = mask[test[:1000]]
    top = cp.masked(out["logits"], m).argmax(1)
    R[STRONG] = {"positions": len(sub), "a_dim": out["a"].shape[1],
                 "legal_mass_mean": float((softmax(out["logits"]) * m).sum(1).mean()),
                 "raw_argmax_is_legal": float(m[np.arange(len(sub)), out["logits"].argmax(1)].mean()),
                 "sf_agreement": float((top == sf[test[:1000]]).mean()),
                 "agreement_with": {k: float((top == v[test[:1000]]).mean()) for k, v in top1.items()},
                 "maia_sf_agreement_same_positions": {k: float((v == sf)[test[:1000]].mean()) for k, v in top1.items()}}

    print(json.dumps(R, indent=1))
    with open(os.path.join(ROOT, "results", "chess_public_checks.json"), "w") as f:
        json.dump(R, f, indent=1)


if __name__ == "__main__":
    main()

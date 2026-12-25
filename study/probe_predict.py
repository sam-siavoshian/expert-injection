"""Predict the trained bridge's score of an arm from its linear probe, calibrated on arms already scored.

The map from probe score (mean average precision, study/probe.py) to CIDEr-D is a least-squares polynomial of
degree 2 in the probe score, fitted on the arms whose bridges have been trained and scored; its leave-one-out
error on those arms is reported.  The predictions for arms not yet scored are written to a file that is committed
before their results are looked at.

    python -m study.probe_predict --probe results/study/probe.json --scored paper/generated/bridge_data.json \
        --out study/REGISTERED_probe_predictions.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

DEGREE = 2


def fit(x: np.ndarray, y: np.ndarray, degree: int = DEGREE) -> np.ndarray:
    return np.polyfit(x, y, degree)


def leave_one_out(x: np.ndarray, y: np.ndarray, degree: int = DEGREE) -> np.ndarray:
    """Absolute error of each point when the curve is fitted without it."""
    keep = ~np.eye(len(x), dtype=bool)
    return np.array([abs(np.polyval(fit(x[k], y[k], degree), x[i]) - y[i]) for i, k in enumerate(keep)])


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    rank = lambda v: np.argsort(np.argsort(v)).astype(np.float64)
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--scored", default=None, help="paper/generated/bridge_data.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--extend", default=None, help="a committed prediction file: keep its curve, add predictions for "
                                                   "probed arms it does not list, and write it back")
    args = ap.parse_args(argv)
    with open(args.probe) as f:
        probe = {k: 100 * v["test_map"] for k, v in json.load(f)["arms"].items()}
    if args.extend:
        with open(args.extend) as f:
            report = json.load(f)
        new = {k: float(np.polyval(report["coefficients_high_to_low"], v)) for k, v in sorted(probe.items())
               if k not in report["calibrated_on"] and k not in report["predictions"]}
        report["predictions"].update(new)
        report.setdefault("added_with_the_same_curve", []).extend(new)
        for k, v in new.items():
            print(f"  {k:26s} probe {probe[k]:5.1f} -> predicted CIDEr-D {v:5.1f}")
        with open(args.extend, "w") as f:
            json.dump(report, f, indent=1)
        return
    if not args.scored:
        ap.error("--scored is needed to fit the curve")
    with open(args.scored) as f:
        rows = json.load(f)["caption"]["rows"]
    scored = {k: r["by_seed"][r["seeds"].index(0)] for k, r in rows.items() if k in probe and 0 in r["seeds"]}
    names = sorted(scored)
    x, y = np.array([probe[k] for k in names]), np.array([scored[k] for k in names])
    coef = fit(x, y)
    loo = leave_one_out(x, y)
    pending = {k: float(np.polyval(coef, v)) for k, v in sorted(probe.items()) if k not in scored}
    report = {"degree": DEGREE, "coefficients_high_to_low": [float(c) for c in coef], "calibrated_on": names,
              "leave_one_out_mean_abs_error": float(loo.mean()), "leave_one_out_max_abs_error": float(loo.max()),
              "spearman_on_calibration_arms": spearman(x, y), "predictions": pending}
    print(f"calibrated on {len(names)} arms: leave-one-out error mean {loo.mean():.1f}, max {loo.max():.1f}; "
          f"rank correlation {report['spearman_on_calibration_arms']:.3f}")
    for k, v in pending.items():
        print(f"  {k:26s} probe {probe[k]:5.1f} -> predicted CIDEr-D {v:5.1f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()

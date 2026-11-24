"""Feature ablation: run the time-split CV for several feature sets and compare with a reference.

The data are loaded once and every set sees exactly the same sampled rows in each fold, so the
differences are paired and come from the features, not from the sampling.

    python src/ablation.py
    python src/ablation.py --reference calendar --sets calendar_route plus_route --seed 7
"""

import argparse
from pathlib import Path

import mlflow

from cv import CV_EXPERIMENT, FEATURE_SETS, FOLDS, cross_validate, cv_params, load_frame
from utils import experiment_name

DEFAULT_SETS = ("calendar", "calendar_route")
NOISE_FLOOR = 0.002  # macro-F1 differences below this are treated as noise until confirmed with another seed


def verdict(delta_f1: float, deltas: list[float]) -> str:
    improved = sum(d > 0 for d in deltas)
    if delta_f1 > NOISE_FLOOR and improved >= 2 and min(deltas) > -NOISE_FLOOR:
        return "KEEP"
    if delta_f1 < -NOISE_FLOOR:
        return "DROP"
    return "inconclusive"


def print_table(reports: dict[str, dict], reference: str = "baseline") -> None:
    base = reports[reference]["summary"]
    header = (f"{'feature set':<16}{'macro-F1':>16}{'Δ mean':>9}{'Δ per fold':>26}"
              f"{'severe rec.':>13}{'Δ':>8}{'log-loss':>10}  verdict")
    print("\n" + header)
    for name, report in reports.items():
        s = report["summary"]
        f1, rec = s["macro_f1"], s["recall_severe_delay"]
        d_f1 = [a - b for a, b in zip(f1["folds"], base["macro_f1"]["folds"])]
        d_rec = rec["mean"] - base["recall_severe_delay"]["mean"]
        folds = " ".join(f"{d:+.4f}" for d in d_f1)
        mark = "reference" if name == reference else verdict(f1["mean"] - base["macro_f1"]["mean"], d_f1)
        print(f"{name:<16}{f1['mean']:>9.4f}±{f1['std']:.4f}{f1['mean'] - base['macro_f1']['mean']:>+9.4f}"
              f"{folds:>26}{rec['mean']:>13.4f}{d_rec:>+8.4f}{s['log_loss']['mean']:>10.4f}  {mark}")
    print(f"\nReference: {reference}. Folds in order: {', '.join(f.name for f in FOLDS)}. "
          f"Noise floor ±{NOISE_FLOOR}. The verdict looks at macro-F1 only; check recall and log-loss too.")


def main(argv: list[str] | None = None) -> dict[str, dict]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_v2"))
    parser.add_argument("--reference", choices=sorted(FEATURE_SETS), default="baseline")
    parser.add_argument("--sets", nargs="+", choices=sorted(FEATURE_SETS), default=list(DEFAULT_SETS))
    parser.add_argument("--sample", type=int, default=1_000_000)
    parser.add_argument("--val-sample", type=int, default=500_000)
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="balanced")
    parser.add_argument("--n-estimators", type=int, default=800)
    parser.add_argument("--params-file", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    sets = [args.reference, *[name for name in args.sets if name != args.reference]]  # reference first
    params = cv_params(args.class_weight, args.n_estimators, args.params_file)
    frame, dates = load_frame(args.data_dir)

    mlflow.set_experiment(experiment_name(CV_EXPERIMENT))
    reports = {}
    for name in sets:
        print(f"\n=== {name} ===")
        reports[name] = cross_validate(frame, dates, name, params, args.sample, args.val_sample,
                                       args.seed, args.params_file)
    print_table(reports, args.reference)
    return reports


if __name__ == "__main__":
    main()
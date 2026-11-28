
"""Feature ablation: run time-split cross-validation across multiple feature sets and compare them against a reference.

The data are loaded once, and every feature set uses exactly the same sampled rows in each fold.
This ensures that comparisons are paired and that performance differences are attributable to
the features rather than to sampling variation.

    python feature_analysis/ablation.py
    python feature_analysis/ablation.py --reference calendar --sets calendar_route plus_route --seed 7

In addition to MLflow, the comparison table is saved to docs/feature_analysis/ablation/.
"""

import argparse
import json
import sys
from pathlib import Path

# Allows the script to run directly from feature_analysis/ without installing the project.
# It relies on modules located in src/ (train_lightgbm, utils, data.*).
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import mlflow
import pandas as pd

from cv import CV_EXPERIMENT, FEATURE_SETS, FOLDS, cross_validate, cv_params, load_frame
from registry import experiment_name

DEFAULT_SETS = ("calendar", "calendar_route")
NOISE_FLOOR = 0.002  # Macro-F1 differences below this threshold are treated as noise until confirmed with another seed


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
          f"Noise floor ±{NOISE_FLOOR}. The verdict is based on macro-F1 only; recall and log-loss should also be considered.")


def summary_table(reports: dict[str, dict], reference: str = "baseline") -> pd.DataFrame:
    """Generates the same comparison table as print_table as a DataFrame for CSV/Markdown export."""
    base = reports[reference]["summary"]
    rows = []
    for name, report in reports.items():
        s = report["summary"]
        d_f1 = [a - b for a, b in zip(s["macro_f1"]["folds"], base["macro_f1"]["folds"])]
        delta = s["macro_f1"]["mean"] - base["macro_f1"]["mean"]
        rows.append({
            "feature_set": name,
            "macro_f1_mean": s["macro_f1"]["mean"],
            "macro_f1_std": s["macro_f1"]["std"],
            "delta_vs_reference": delta,
            "delta_per_fold": " ".join(f"{d:+.4f}" for d in d_f1),
            "recall_severe_mean": s["recall_severe_delay"]["mean"],
            "log_loss_mean": s["log_loss"]["mean"],
            "verdict": "reference" if name == reference else verdict(delta, d_f1),
        })
    return pd.DataFrame(rows)


def save_results(table: pd.DataFrame, reports: dict[str, dict], args) -> Path:
    """Saves the comparison table and individual feature set reports to docs/feature_analysis/."""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "ablation_summary.csv", index=False)

    settings = {
        "reference": args.reference,
        "sets": args.sets,
        "sample": args.sample,
        "val_sample": args.val_sample,
        "seed": args.seed,
        "class_weight": args.class_weight,
        "n_estimators": args.n_estimators,
        "params_file": str(args.params_file) if args.params_file else None,
        "noise_floor": NOISE_FLOOR,
        "folds": [f"{f.name}: {f.val_start:%Y-%m-%d}..{f.val_end:%Y-%m-%d}" for f in FOLDS],
        "mlflow_run_ids": {name: rep["run_id"] for name, rep in reports.items()},
    }
    (args.output_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    report_md = (
        "# Ablation (Paired CV) — Feature Set Comparison\n\n"
        f"- Reference: `{args.reference}` | seed: {args.seed} | sample: {args.sample:,} "
        f"| val_sample: {args.val_sample:,} | n_estimators: {args.n_estimators} | "
        f"class_weight: {args.class_weight}\n"
        f"- Noise floor: ±{NOISE_FLOOR} (differences below this threshold are treated as noise)\n\n"
        "## Comparison Table\n\n" + table.to_markdown(index=False) + "\n"
    )
    (args.output_dir / "ablation_report.md").write_text(report_md, encoding="utf-8")

    # Store a copy of each feature set's cv_report.json to make the report directory self-contained.
    for name, report in reports.items():
        run_dir = args.output_dir / "cv_reports" / name
        run_dir.mkdir(parents=True, exist_ok=True)
        payload = json.loads(json.dumps(report, default=float))
        (run_dir / "cv_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return args.output_dir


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
    parser.add_argument("--output-dir", type=Path, default=Path("docs/feature_analysis/ablation"),
                        help="Local directory for the comparison table (in addition to MLflow).")
    args = parser.parse_args(argv)

    sets = [args.reference, *[name for name in args.sets if name != args.reference]]  # Place the reference first
    params = cv_params(args.class_weight, args.n_estimators, args.params_file)
    frame, dates = load_frame(args.data_dir)

    mlflow.set_experiment(experiment_name(CV_EXPERIMENT))
    reports = {}
    for name in sets:
        print(f"\n=== {name} ===")
        reports[name] = cross_validate(frame, dates, name, params, args.sample, args.val_sample,
                                       args.seed, args.params_file)
    print_table(reports, args.reference)
    out_dir = save_results(summary_table(reports, args.reference), reports, args)
    print(f"\nResults saved locally to: {out_dir.resolve()}")
    return reports


if __name__ == "__main__":
    main()
"""Monitor a deployed model on a prediction round, including delayed labels.

Prediction files contain one row per flight with ``record_id``, the raw model
inputs, and ``prediction``. Labels may be supplied later as a separate file
containing ``record_id`` and either ``delay_class`` or ``ArrDelay``.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from data.schema import CLASS_NAMES, FEATURE_COLUMNS, TARGET_COLUMN
from utils import CLASS_INDEX, evaluate

CATEGORICAL_FEATURES = ("Reporting_Airline", "Origin", "Dest", "month")
NUMERIC_FEATURES = ("CRSDepTime", "CRSArrTime", "CRSElapsedTime", "Distance")
SUBGROUPS = ("Reporting_Airline", "Origin")
MISSING_CATEGORY = "<MISSING>"


def read_frame(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True)
    return pd.read_csv(path)


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], source: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{source} is missing required columns: {', '.join(missing)}.")


def _validate_record_ids(frame: pd.DataFrame, source: str) -> None:
    if frame["record_id"].isna().any():
        raise ValueError(f"{source} contains a missing record_id.")
    if frame["record_id"].duplicated().any():
        raise ValueError(f"{source} contains duplicate record_id values.")
    frame["record_id"] = frame["record_id"].astype(str)


def _with_month(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    result = frame.copy()
    dates = pd.to_datetime(result["FlightDate"], format="%Y-%m-%d", errors="coerce")
    if dates.isna().any():
        raise ValueError(f"{source} contains an invalid FlightDate.")
    result["month"] = dates.dt.month.astype(str)
    return result


def _categorical_distribution(reference: pd.Series, current: pd.Series) -> dict:
    baseline = reference.fillna(MISSING_CATEGORY).astype(str)
    observed = current.fillna(MISSING_CATEGORY).astype(str)
    baseline_counts = baseline.value_counts(normalize=True)
    observed_counts = observed.value_counts(normalize=True)
    categories = baseline_counts.index.union(observed_counts.index)
    total_variation = 0.5 * sum(
        abs(float(baseline_counts.get(category, 0.0)) - float(observed_counts.get(category, 0.0)))
        for category in categories
    )
    unseen = ~observed.isin(baseline_counts.index)
    return {
        "total_variation": float(total_variation),
        "unseen_rate": float(unseen.mean()),
        "unseen_categories": sorted(observed[unseen].unique().tolist()),
    }


def _numeric_psi(reference: pd.Series, current: pd.Series) -> float:
    baseline = pd.to_numeric(reference, errors="coerce").to_numpy(dtype=float)
    observed = pd.to_numeric(current, errors="coerce").to_numpy(dtype=float)
    baseline = baseline[np.isfinite(baseline)]
    observed = observed[np.isfinite(observed)]
    if not len(baseline) or not len(observed):
        raise ValueError("Numeric drift requires finite reference and observed values.")

    cut_points = np.unique(np.quantile(baseline, np.linspace(0.1, 0.9, 9)))
    edges = np.concatenate(([-np.inf], cut_points, [np.inf]))
    baseline_counts = np.histogram(baseline, bins=edges)[0].astype(float)
    observed_counts = np.histogram(observed, bins=edges)[0].astype(float)
    baseline_share = baseline_counts / baseline_counts.sum()
    observed_share = observed_counts / observed_counts.sum()
    epsilon = 1e-6
    return float(np.sum(
        (observed_share - baseline_share)
        * np.log((observed_share + epsilon) / (baseline_share + epsilon))
    ))


def _delay_labels(frame: pd.DataFrame, source: str) -> pd.Series:
    if TARGET_COLUMN in frame:
        labels = frame[TARGET_COLUMN].astype("string")
    elif "ArrDelay" in frame:
        delay = pd.to_numeric(frame["ArrDelay"], errors="coerce")
        valid = np.isfinite(delay)
        labels = pd.Series(pd.NA, index=frame.index, dtype="string")
        labels.loc[valid & delay.lt(15)] = CLASS_NAMES[0]
        labels.loc[valid & delay.ge(15) & delay.lt(60)] = CLASS_NAMES[1]
        labels.loc[valid & delay.ge(60)] = CLASS_NAMES[2]
    else:
        raise ValueError(f"{source} must contain {TARGET_COLUMN!r} or 'ArrDelay'.")

    invalid = labels.notna() & ~labels.isin(CLASS_NAMES)
    if invalid.any():
        bad = sorted(labels.loc[invalid].unique().tolist())
        raise ValueError(f"{source} contains unknown delay classes: {bad}.")
    return labels


def _performance(y_true: pd.Series, y_pred: pd.Series) -> dict:
    true_codes = y_true.map(CLASS_INDEX).astype(int)
    pred_codes = y_pred.map(CLASS_INDEX).astype(int)
    result = evaluate(true_codes, pred_codes.to_numpy())
    return _json_safe(result)


def _group_performance(frame: pd.DataFrame, min_group_size: int) -> dict:
    result = {}
    for column in SUBGROUPS:
        groups = {}
        for value, group in frame.groupby(column, dropna=False, sort=True):
            if len(group) < min_group_size:
                continue
            metrics = _performance(group[TARGET_COLUMN], group["prediction"])
            groups[str(value)] = {
                "rows": len(group),
                "macro_f1": metrics["macro_f1"],
                "severe_delay_recall": metrics["per_class"]["severe_delay"]["recall"],
            }
        result[column] = groups
    return result


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if pd.isna(value):
        return None
    return value


def monitor_round(
    baseline: pd.DataFrame,
    predictions: pd.DataFrame,
    labels: pd.DataFrame | None = None,
    *,
    psi_threshold: float = 0.2,
    category_shift_threshold: float = 0.1,
    min_group_size: int = 200,
    min_severe_recall: float | None = None,
) -> dict:
    if not 0 <= psi_threshold or not 0 <= category_shift_threshold <= 1:
        raise ValueError("Drift thresholds must be non-negative; category shift must be at most 1.")
    if min_group_size < 1:
        raise ValueError("min_group_size must be positive.")
    if min_severe_recall is not None and not 0 <= min_severe_recall <= 1:
        raise ValueError("min_severe_recall must be between 0 and 1.")

    _require_columns(baseline, FEATURE_COLUMNS, "Baseline data")
    _require_columns(predictions, (*FEATURE_COLUMNS, "record_id", "prediction"), "Prediction data")
    if baseline.empty or predictions.empty:
        raise ValueError("Baseline and prediction data must both contain at least one row.")

    baseline = _with_month(baseline, "Baseline data")
    predictions = predictions.copy()
    _validate_record_ids(predictions, "Prediction data")
    predictions["prediction"] = predictions["prediction"].astype("string")
    invalid_predictions = ~predictions["prediction"].isin(CLASS_NAMES)
    if invalid_predictions.any():
        bad = sorted(predictions.loc[invalid_predictions, "prediction"].dropna().unique().tolist())
        raise ValueError(f"Prediction data contains invalid classes: {bad}.")
    if predictions["prediction"].isna().any():
        raise ValueError("Prediction data contains missing predictions.")
    predictions = _with_month(predictions, "Prediction data")

    drift = {}
    alerts = []
    for column in NUMERIC_FEATURES:
        psi = _numeric_psi(baseline[column], predictions[column])
        drift[column] = {"psi": psi, "alert": psi >= psi_threshold}
        if psi >= psi_threshold:
            alerts.append(f"{column} PSI {psi:.4f} >= {psi_threshold:.4f}")
    for column in CATEGORICAL_FEATURES:
        stats = _categorical_distribution(baseline[column], predictions[column])
        shifted = (
            stats["total_variation"] >= category_shift_threshold
            or stats["unseen_rate"] >= category_shift_threshold
        )
        drift[column] = {**stats, "alert": shifted}
        if shifted:
            alerts.append(
                f"{column} total variation {stats['total_variation']:.4f}, unseen rate "
                f"{stats['unseen_rate']:.4f} (threshold {category_shift_threshold:.4f})"
            )

    performance = None
    labeled_rows = 0
    if labels is not None:
        _require_columns(labels, ("record_id",), "Delayed labels")
        labels = labels.copy()
        _validate_record_ids(labels, "Delayed labels")
        labels[TARGET_COLUMN] = _delay_labels(labels, "Delayed labels")
        truth = labels.set_index("record_id")[TARGET_COLUMN]
        predictions[TARGET_COLUMN] = predictions["record_id"].map(truth)
        scored = predictions.loc[predictions[TARGET_COLUMN].notna()].copy()
        labeled_rows = len(scored)
        unmatched_labels = int((~labels["record_id"].isin(predictions["record_id"])).sum())

        if labeled_rows:
            overall = _performance(scored[TARGET_COLUMN], scored["prediction"])
            performance = {
                "overall": overall,
                "subgroups": _group_performance(scored, min_group_size),
                "unlabeled_prediction_rows": len(predictions) - labeled_rows,
                "unmatched_label_rows": unmatched_labels,
                "min_group_size": min_group_size,
            }
            if min_severe_recall is not None:
                recall = overall["per_class"]["severe_delay"]["recall"]
                if recall < min_severe_recall:
                    alerts.append(
                        f"Overall severe-delay recall {recall:.4f} < {min_severe_recall:.4f}"
                    )
                for subgroup, groups in performance["subgroups"].items():
                    for name, metrics in groups.items():
                        if metrics["severe_delay_recall"] < min_severe_recall:
                            alerts.append(
                                f"{subgroup}={name} severe-delay recall "
                                f"{metrics['severe_delay_recall']:.4f} < {min_severe_recall:.4f}"
                            )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prediction_rows": len(predictions),
        "labeled_rows": labeled_rows,
        "input_drift": drift,
        "performance": performance,
        "alerts": alerts,
        "status": "alert" if alerts else "ok",
    }


def write_report(output_dir: Path, report: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(
        json.dumps(_json_safe(report), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Flight delay monitoring report",
        "",
        f"- Status: **{report['status']}**",
        f"- Prediction rows: {report['prediction_rows']:,}",
        f"- Labeled rows: {report['labeled_rows']:,}",
        "",
        "## Input drift",
        "",
        "| Feature | PSI | Total variation | Unseen rate | Alert |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for feature, metrics in report["input_drift"].items():
        psi = metrics.get("psi")
        tv = metrics.get("total_variation")
        unseen = metrics.get("unseen_rate")
        lines.append(
            f"| {feature} | {psi if psi is not None else '-'} | "
            f"{tv if tv is not None else '-'} | {unseen if unseen is not None else '-'} | "
            f"{'yes' if metrics['alert'] else 'no'} |"
        )
    if report["performance"] is not None:
        overall = report["performance"]["overall"]
        lines += [
            "",
            "## Overall performance",
            "",
            f"- Macro-F1: {overall['macro_f1']:.4f}",
            f"- Balanced accuracy: {overall['balanced_accuracy']:.4f}",
            f"- Severe-delay recall: {overall['per_class']['severe_delay']['recall']:.4f}",
            "",
            "## Subgroup performance (minimum group size applied)",
            "",
        ]
        for subgroup, groups in report["performance"]["subgroups"].items():
            lines += [f"### {subgroup}", "", "| Group | Rows | Macro-F1 | Severe recall |", "| --- | ---: | ---: | ---: |"]
            for name, metrics in groups.items():
                lines.append(
                    f"| {name} | {metrics['rows']:,} | {metrics['macro_f1']:.4f} | "
                    f"{metrics['severe_delay_recall']:.4f} |"
                )
    if report["alerts"]:
        lines += ["", "## Alerts", "", *[f"- {alert}" for alert in report["alerts"]]]
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Reference training data in Parquet or CSV.")
    parser.add_argument("--predictions", type=Path, required=True,
                        help="Round data with record_id, raw features, and prediction.")
    parser.add_argument("--labels", type=Path, help="Delayed labels keyed by record_id; Parquet or CSV.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--psi-threshold", type=float, default=0.2)
    parser.add_argument("--category-shift-threshold", type=float, default=0.1)
    parser.add_argument("--min-group-size", type=int, default=200)
    parser.add_argument("--min-severe-recall", type=float,
                        help="Optional alert floor for overall and airline/origin severe-delay recall.")
    parser.add_argument("--fail-on-alert", action="store_true",
                        help="Exit with status 1 after writing reports when any alert fires.")
    args = parser.parse_args(argv)

    report = monitor_round(
        read_frame(args.baseline),
        read_frame(args.predictions),
        read_frame(args.labels) if args.labels else None,
        psi_threshold=args.psi_threshold,
        category_shift_threshold=args.category_shift_threshold,
        min_group_size=args.min_group_size,
        min_severe_recall=args.min_severe_recall,
    )
    write_report(args.output_dir, report)
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.fail_on_alert and report["alerts"]:
        raise SystemExit(1)
    return report


if __name__ == "__main__":
    main()

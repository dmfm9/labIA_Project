"""Monitor a deployed model on a prediction round, including delayed labels.

Prediction files contain one row per flight with ``record_id``, the raw model
inputs, and ``prediction``. Labels may be supplied later as a separate file
containing ``record_id`` and either ``delay_class`` or ``ArrDelay``.
"""

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from data.schema import CLASS_NAMES, FEATURE_COLUMNS, NUMERIC_FEATURES, TARGET_COLUMN
from evaluation import CLASS_INDEX, evaluate

CATEGORICAL_FEATURES = ("Reporting_Airline", "Origin", "Dest")
SUBGROUPS = ("Reporting_Airline", "Origin")
MISSING_CATEGORY = "<MISSING>"
SEVERE_DELAY = "severe_delay"
DEFAULT_MIN_SEVERE_CASES = 20
DEFAULT_MIN_LABEL_COVERAGE = 0.8
DEFAULT_PERFORMANCE_DROP = 0.1
DEFAULT_MISSING_RATE_CHANGE = 0.1


def read_frame(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    identifiers = {"record_id": "string", "model_version": "string"}
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True, dtype=identifiers)
    return pd.read_csv(path, dtype=identifiers)


def read_baseline(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path, columns=list(FEATURE_COLUMNS))
    return read_frame(path)


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], source: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{source} is missing required columns: {', '.join(missing)}.")


def _validate_record_ids(frame: pd.DataFrame, source: str) -> None:
    ids = frame["record_id"].astype("string")
    if ids.isna().any() or ids.str.strip().eq("").any():
        raise ValueError(f"{source} contains a missing record_id.")
    if ids.duplicated().any():
        raise ValueError(f"{source} contains duplicate record_id values.")
    frame["record_id"] = ids


def _months(frame: pd.DataFrame, source: str) -> pd.Series:
    dates = pd.to_datetime(frame["FlightDate"], format="%Y-%m-%d", errors="coerce")
    if dates.isna().any():
        raise ValueError(f"{source} contains an invalid FlightDate.")
    return dates.dt.month.astype("int8")


def _categorical_distribution(reference: pd.Series, current: pd.Series) -> dict:
    def distribution(series: pd.Series) -> pd.Series:
        counts = series.value_counts(normalize=True, dropna=False)
        counts = counts.loc[counts.gt(0)]
        counts.index = counts.index.astype("string").fillna(MISSING_CATEGORY)
        return counts.groupby(level=0).sum()

    baseline_counts = distribution(reference)
    observed_counts = distribution(current)
    total_variation = 0.5 * baseline_counts.subtract(observed_counts, fill_value=0).abs().sum()
    unseen = observed_counts.index.difference(baseline_counts.index)
    return {
        "total_variation": float(total_variation),
        "unseen_rate": float(observed_counts.loc[unseen].sum()),
        "unseen_categories": sorted(unseen.tolist()),
    }


def _numeric_psi(baseline: np.ndarray, observed: np.ndarray) -> float:
    cut_points = np.unique(np.quantile(baseline, np.linspace(0.1, 0.9, 9)))
    if len(cut_points) == 1 and baseline.min() == baseline.max():
        value = cut_points[0]
        cut_points = np.array([value, np.nextafter(value, np.inf)])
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


def _finite_numbers(series: pd.Series) -> np.ndarray:
    numbers = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return numbers[np.isfinite(numbers)]


def _numeric_distribution(reference: pd.Series, current: pd.Series) -> dict:
    baseline = _finite_numbers(reference)
    observed = _finite_numbers(current)
    baseline_missing = 1 - len(baseline) / len(reference)
    observed_missing = 1 - len(observed) / len(current)
    return {
        "psi": _numeric_psi(baseline, observed) if len(baseline) and len(observed) else None,
        "reference_usable_rows": len(baseline),
        "observed_usable_rows": len(observed),
        "reference_missing_rate": baseline_missing,
        "missing_rate": observed_missing,
        "missing_rate_increase": observed_missing - baseline_missing,
    }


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
    severe = result["per_class"][SEVERE_DELAY]
    if not severe["support"]:
        severe["recall"] = None
    return _json_safe(result)


def _prediction_frame(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    _require_columns(frame, (*FEATURE_COLUMNS, "record_id", "prediction"), source)
    if frame.empty:
        raise ValueError(f"{source} must contain at least one row.")

    result = frame.copy()
    _validate_record_ids(result, source)
    predictions = result["prediction"].astype("string")
    if predictions.isna().any():
        raise ValueError(f"{source} contains missing predictions.")
    invalid = ~predictions.isin(CLASS_NAMES)
    if invalid.any():
        bad = sorted(predictions.loc[invalid].unique().tolist())
        raise ValueError(f"{source} contains invalid classes: {bad}.")
    result["prediction"] = predictions
    return result


def _model_version(frame: pd.DataFrame, source: str) -> str | None:
    if "model_version" not in frame:
        return None
    versions = frame["model_version"].astype("string").str.strip().replace("", pd.NA)
    known = versions.dropna().unique()
    if len(known) > 1 or (len(known) and versions.isna().any()):
        raise ValueError(f"{source} must use a single model version.")
    return str(known[0]) if len(known) else None


def _labelled_predictions(
    predictions: pd.DataFrame, labels: pd.DataFrame | None, source: str,
) -> tuple[pd.DataFrame, dict]:
    matched = predictions.copy(deep=False)
    matched[TARGET_COLUMN] = pd.NA
    unmatched_count = 0
    label_count = 0
    if labels is not None:
        _require_columns(labels, ("record_id",), source)
        labels = labels.copy()
        _validate_record_ids(labels, source)
        labels[TARGET_COLUMN] = _delay_labels(labels, source)
        truth = labels.set_index("record_id")[TARGET_COLUMN]
        matched[TARGET_COLUMN] = predictions["record_id"].map(truth)
        unmatched_count = int((~labels["record_id"].isin(predictions["record_id"])).sum())
        label_count = len(labels)
    labeled_count = int(matched[TARGET_COLUMN].notna().sum())
    status = "pending" if not label_count else "partial"
    if labeled_count == len(predictions):
        status = "complete"
    return matched, {
        "status": status,
        "label_rows": label_count,
        "labeled_rows": labeled_count,
        "unlabeled_prediction_rows": len(predictions) - labeled_count,
        "unmatched_label_rows": unmatched_count,
        "label_coverage": labeled_count / len(predictions),
    }


def _performance_point(
    rows: int, predictions: int, severe_cases: int, macro_f1: float | None, recall: float | None,
    min_rows: int, min_severe_cases: int, min_coverage: float,
) -> dict:
    coverage = rows / predictions
    eligible = rows >= min_rows and coverage >= min_coverage
    return {
        "rows": rows,
        "prediction_rows": predictions,
        "label_coverage": coverage,
        "macro_f1": macro_f1,
        "severe_delay_recall": recall,
        "severe_cases": severe_cases,
        "macro_f1_alert_eligible": eligible,
        "severe_recall_alert_eligible": eligible and severe_cases >= min_severe_cases,
    }


def _round_performance(
    frame: pd.DataFrame, coverage: dict, min_rows: int, min_severe_cases: int, min_coverage: float,
) -> dict | None:
    scored = frame.loc[frame[TARGET_COLUMN].notna()]
    if scored.empty:
        return None
    overall = _performance(scored[TARGET_COLUMN], scored["prediction"])
    severe = overall["per_class"][SEVERE_DELAY]
    overall.update(_performance_point(
        len(scored), len(frame), severe["support"], overall["macro_f1"], severe["recall"],
        min_rows, min_severe_cases, min_coverage,
    ))
    subgroups = {}
    for column in SUBGROUPS:
        groups = {}
        names = frame[column].astype("string").fillna(MISSING_CATEGORY)
        for name, group in frame.groupby(names, sort=True):
            labeled = group.loc[group[TARGET_COLUMN].notna()]
            severe_count = int(labeled[TARGET_COLUMN].eq(SEVERE_DELAY).sum())
            macro_f1 = recall = None
            if len(labeled) >= min_rows:
                metrics = _performance(labeled[TARGET_COLUMN], labeled["prediction"])
                macro_f1 = metrics["macro_f1"]
                recall = metrics["per_class"][SEVERE_DELAY]["recall"]
            groups[str(name)] = _performance_point(
                len(labeled), len(group), severe_count, macro_f1, recall,
                min_rows, min_severe_cases, min_coverage,
            )
        subgroups[column] = groups
    return {"overall": overall, "subgroups": subgroups, **coverage}


def _point_alerts(
    name: str, point: dict, reference: dict | None,
    min_severe_recall: float | None, performance_drop_threshold: float,
) -> list[str]:
    alerts = []
    recall = point["severe_delay_recall"]
    if point["severe_recall_alert_eligible"] and min_severe_recall is not None and recall < min_severe_recall:
        alerts.append(f"{name} severe-delay recall {recall:.4f} < {min_severe_recall:.4f}")
    comparisons = {}
    for metric, label, eligibility in (
        ("macro_f1", "macro-F1", "macro_f1_alert_eligible"),
        ("severe_delay_recall", "severe-delay recall", "severe_recall_alert_eligible"),
    ):
        if reference is None or not point[eligibility] or not reference[eligibility]:
            comparisons[metric] = None
            continue
        drop = reference[metric] - point[metric]
        comparisons[metric] = drop
        if drop > 0 and (drop >= performance_drop_threshold or math.isclose(drop, performance_drop_threshold)):
            alerts.append(
                f"{name} {label} dropped by {drop:.4f} "
                f"from {reference[metric]:.4f} to {point[metric]:.4f} "
                f"(threshold {performance_drop_threshold:.4f})"
            )
    point["drop_from_reference"] = comparisons
    return alerts


def _performance_alerts(
    performance: dict, reference: dict | None,
    min_severe_recall: float | None, performance_drop_threshold: float,
) -> list[str]:
    points = [("Overall", performance["overall"], reference["overall"] if reference else None)]
    for column, subgroups in performance["subgroups"].items():
        reference_groups = reference["subgroups"][column] if reference else {}
        points.extend((f"{column}={name}", point, reference_groups.get(name)) for name, point in subgroups.items())

    return [
        alert
        for name, point, reference_point in points
        for alert in _point_alerts(name, point, reference_point, min_severe_recall, performance_drop_threshold)
    ]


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


def _input_drift(
    baseline: pd.DataFrame, predictions: pd.DataFrame, psi_threshold: float,
    category_shift_threshold: float, missing_rate_threshold: float,
) -> tuple[dict, list[str], dict]:
    baseline_months = _months(baseline, "Baseline data")
    current_months = _months(predictions, "Prediction data")
    observed_months = sorted(current_months.unique().tolist())
    matching = baseline_months.isin(observed_months)
    uncovered_months = sorted(set(observed_months) - set(baseline_months.unique()))
    seasonal = not uncovered_months
    reference = baseline.loc[matching, list(FEATURE_COLUMNS)] if seasonal and not matching.all() else baseline
    coverage = {
        "method": "matching_calendar_months" if seasonal else "pooled",
        "baseline_rows": len(baseline),
        "reference_rows": len(reference),
        "current_months": observed_months,
        "uncovered_months": uncovered_months,
    }
    drift = {}
    alerts = []
    for column in NUMERIC_FEATURES:
        stats = _numeric_distribution(reference[column], predictions[column])
        psi = stats["psi"]
        psi_shifted = psi is not None and psi >= psi_threshold
        missing_increase = stats["missing_rate_increase"]
        missing_shifted = missing_increase > 0 and (
            missing_increase >= missing_rate_threshold or math.isclose(missing_increase, missing_rate_threshold)
        )
        drift[column] = {**stats, "alert": psi_shifted or missing_shifted}
        if psi_shifted:
            alerts.append(f"{column} PSI {psi:.4f} >= {psi_threshold:.4f}")
        if missing_shifted:
            alerts.append(f"{column} missing rate increased by {missing_increase:.4f} (threshold {missing_rate_threshold:.4f})")

    for column in CATEGORICAL_FEATURES:
        stats = _categorical_distribution(reference[column], predictions[column])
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

    drift["month"] = {**_categorical_distribution(baseline_months, current_months), "alert": False, "diagnostic": True}
    return drift, alerts, coverage


def monitor_round(
    baseline: pd.DataFrame,
    predictions: pd.DataFrame,
    labels: pd.DataFrame | None = None,
    *,
    reference_predictions: pd.DataFrame | None = None,
    reference_labels: pd.DataFrame | None = None,
    psi_threshold: float = 0.2,
    category_shift_threshold: float = 0.1,
    min_group_size: int = 200,
    min_severe_recall: float | None = None,
    min_severe_cases: int = DEFAULT_MIN_SEVERE_CASES,
    min_label_coverage: float = DEFAULT_MIN_LABEL_COVERAGE,
    performance_drop_threshold: float = DEFAULT_PERFORMANCE_DROP,
    missing_rate_threshold: float = DEFAULT_MISSING_RATE_CHANGE,
) -> dict:
    if not math.isfinite(psi_threshold) or psi_threshold < 0:
        raise ValueError("psi_threshold must be finite and non-negative.")
    if min_group_size < 1 or min_severe_cases < 1:
        raise ValueError("min_group_size and min_severe_cases must be positive.")
    thresholds = {
        "psi_threshold": psi_threshold,
        "category_shift_threshold": category_shift_threshold,
        "missing_rate_threshold": missing_rate_threshold,
        "performance_drop_threshold": performance_drop_threshold,
        "min_label_coverage": min_label_coverage,
        "min_severe_recall": min_severe_recall,
        "min_group_size": min_group_size,
        "min_severe_cases": min_severe_cases,
    }
    for name in ("category_shift_threshold", "missing_rate_threshold", "performance_drop_threshold", "min_label_coverage", "min_severe_recall"):
        value = thresholds[name]
        if value is not None and not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1.")
    if (reference_predictions is None) != (reference_labels is None):
        raise ValueError("Reference predictions and labels must be supplied together.")

    _require_columns(baseline, FEATURE_COLUMNS, "Baseline data")
    if baseline.empty:
        raise ValueError("Baseline data must contain at least one row.")
    predictions = _prediction_frame(predictions, "Prediction data")
    current_version = _model_version(predictions, "Prediction data")
    drift, alerts, input_reference = _input_drift(
        baseline, predictions, psi_threshold, category_shift_threshold, missing_rate_threshold,
    )
    matched, label_coverage = _labelled_predictions(predictions, labels, "Delayed labels")
    performance = _round_performance(matched, label_coverage, min_group_size, min_severe_cases, min_label_coverage)
    if performance is not None:
        performance["min_group_size"] = min_group_size
    reference = None
    reference_coverage = None
    reference_version = None
    if reference_predictions is not None:
        reference_predictions = _prediction_frame(reference_predictions, "Reference prediction data")
        reference_version = _model_version(reference_predictions, "Reference prediction data")
        if current_version and reference_version and current_version != reference_version:
            raise ValueError("Performance reference must use the same model version as the current round.")
        matched, reference_coverage = _labelled_predictions(reference_predictions, reference_labels, "Reference labels")
        reference = _round_performance(matched, reference_coverage, min_group_size, min_severe_cases, min_label_coverage)
    if performance is not None:
        alerts.extend(_performance_alerts(performance, reference, min_severe_recall, performance_drop_threshold))

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_version": current_version,
        "prediction_rows": len(predictions),
        "labeled_rows": label_coverage["labeled_rows"],
        "labels": label_coverage,
        "input_reference": input_reference,
        "input_drift": drift,
        "performance": performance,
        "performance_reference": reference,
        "reference_labels": reference_coverage,
        "reference_model_version": reference_version,
        "thresholds": thresholds,
        "alerts": alerts,
        "status": "alert" if alerts else "ok",
    }


def _display(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "n/a"


def write_report(output_dir: Path, report: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(
        json.dumps(_json_safe(report), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    labels = report["labels"]
    input_reference = report["input_reference"]
    lines = [
        "# Flight delay monitoring report",
        "",
        f"- Alert status **{report['status']}**",
        f"- Model version `{report['model_version'] or 'unrecorded'}`",
        f"- Prediction rows **{report['prediction_rows']:,}**",
        f"- Label coverage **{labels['label_coverage']:.1%}** ({labels['labeled_rows']:,} flights, {labels['status']})",
        f"- Unmatched label rows **{labels['unmatched_label_rows']:,}**",
    ]
    if ledger := report.get("ledger"):
        lines += ["", "## Prediction ledger", ""]
        for key in ("mode", "request_prefix", "reference_labeled_rows_for_model", "input_baseline"):
            if ledger.get(key) is not None:
                lines.append(f"- {key.replace('_', ' ').capitalize()} `{ledger[key]}`")
        for key in ("window", "reference_window"):
            if window := ledger.get(key):
                label = key.replace("_", " ").capitalize()
                start = window.get("start") or "unbounded"
                end = window.get("end") or "unbounded"
                lines.append(f"- {label} from `{start}` through the exclusive end `{end}`")

    months = ", ".join(str(month) for month in input_reference["current_months"])
    method = input_reference["method"].replace("_", " ")
    lines += [
        "",
        "## Input drift",
        "",
        f"The input reference uses {input_reference['reference_rows']:,} flights ({method}). "
        f"The current flight months are {months}. Month is shown for context.",
        "",
        "| Feature | PSI | Total variation | Unseen rate | Reference missing rate | Observed missing rate | Alert |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for feature, metrics in report["input_drift"].items():
        lines.append(
            f"| {feature} | {_display(metrics.get('psi'))} | "
            f"{_display(metrics.get('total_variation'))} | {_display(metrics.get('unseen_rate'))} | "
            f"{_display(metrics.get('reference_missing_rate'))} | {_display(metrics.get('missing_rate'))} | "
            f"{'yes' if metrics['alert'] else 'no'} |"
        )
    reference = report["performance_reference"]
    if reference_labels := report["reference_labels"]:
        lines += ["", f"Reference label coverage is {reference_labels['label_coverage']:.1%}."]
    if report["performance"] is not None:
        overall = report["performance"]["overall"]
        reference_overall = reference["overall"] if reference else {}
        lines += [
            "",
            "## Overall performance",
            "",
            f"- Macro-F1 **{_display(overall['macro_f1'])}** (reference {_display(reference_overall.get('macro_f1'))})",
            f"- Balanced accuracy **{_display(overall['balanced_accuracy'])}**",
            f"- Severe-delay recall **{_display(overall['severe_delay_recall'])}** "
            f"({overall['severe_cases']:,} severe labels, reference {_display(reference_overall.get('severe_delay_recall'))})",
            "",
            "## Subgroup performance",
            "",
        ]
        thresholds = report["thresholds"]
        lines.append(
            f"Performance alerts require {thresholds['min_group_size']:,} labeled flights and "
            f"{thresholds['min_label_coverage']:.0%} label coverage per window. Severe-delay recall "
            f"alerts also require {thresholds['min_severe_cases']:,} actual severe delays per window."
        )
        for subgroup, groups in report["performance"]["subgroups"].items():
            reference_groups = reference["subgroups"][subgroup] if reference else {}
            lines += [
                "", f"### {subgroup}", "",
                "| Group | Labeled rows | Coverage | Severe cases | Macro-F1 | Reference Macro-F1 | Severe recall | Reference recall |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for name, metrics in groups.items():
                reference_metrics = reference_groups.get(name, {})
                lines.append(
                    f"| {name} | {metrics['rows']:,} | {metrics['label_coverage']:.1%} | {metrics['severe_cases']:,} | "
                    f"{_display(metrics['macro_f1'])} | {_display(reference_metrics.get('macro_f1'))} | "
                    f"{_display(metrics['severe_delay_recall'])} | {_display(reference_metrics.get('severe_delay_recall'))} |"
                )
    if report["alerts"]:
        lines += ["", "## Alerts", "", *[f"- {alert}" for alert in report["alerts"]]]
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def add_monitoring_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--psi-threshold", type=float, default=0.2)
    parser.add_argument("--category-shift-threshold", type=float, default=0.1)
    parser.add_argument("--missing-rate-threshold", type=float, default=DEFAULT_MISSING_RATE_CHANGE,
                        help="Minimum increase in numeric missing rate for an alert.")
    parser.add_argument("--min-group-size", type=int, default=200,
                        help="Minimum labeled rows for performance alerts in a window or subgroup.")
    parser.add_argument("--min-severe-cases", type=int, default=DEFAULT_MIN_SEVERE_CASES,
                        help="Minimum actual severe delays in each window for severe-recall alerts.")
    parser.add_argument("--min-label-coverage", type=float, default=DEFAULT_MIN_LABEL_COVERAGE,
                        help="Minimum fraction of predictions with delayed labels for performance alerts.")
    parser.add_argument("--min-severe-recall", type=float,
                        help="Optional alert floor for overall and airline/origin severe-delay recall.")
    parser.add_argument("--performance-drop-threshold", type=float, default=DEFAULT_PERFORMANCE_DROP,
                        help="Minimum absolute decline from the labeled reference for performance alerts.")


def monitoring_options(args: argparse.Namespace) -> dict:
    return {
        "psi_threshold": args.psi_threshold,
        "category_shift_threshold": args.category_shift_threshold,
        "missing_rate_threshold": args.missing_rate_threshold,
        "min_group_size": args.min_group_size,
        "min_label_coverage": args.min_label_coverage,
        "min_severe_cases": args.min_severe_cases,
        "min_severe_recall": args.min_severe_recall,
        "performance_drop_threshold": args.performance_drop_threshold,
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Reference training data in Parquet or CSV.")
    parser.add_argument("--predictions", type=Path, required=True,
                        help="Round data with record_id, raw features, and prediction.")
    parser.add_argument("--labels", type=Path, help="Delayed labels keyed by record_id; Parquet or CSV.")
    parser.add_argument("--reference-predictions", type=Path,
                        help="Predictions from a comparable labeled window using the same model.")
    parser.add_argument("--reference-labels", type=Path,
                        help="Delayed labels corresponding to the reference predictions.")
    parser.add_argument("--output-dir", type=Path, required=True)
    add_monitoring_options(parser)
    parser.add_argument("--fail-on-alert", action="store_true",
                        help="Exit with status 1 after writing reports when any alert fires.")
    args = parser.parse_args(argv)

    report = monitor_round(
        read_baseline(args.baseline),
        read_frame(args.predictions),
        read_frame(args.labels) if args.labels else None,
        reference_predictions=read_frame(args.reference_predictions) if args.reference_predictions else None,
        reference_labels=read_frame(args.reference_labels) if args.reference_labels else None,
        **monitoring_options(args),
    )
    write_report(args.output_dir, report)
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.fail_on_alert and report["alerts"]:
        raise SystemExit(1)
    return report


if __name__ == "__main__":
    main()

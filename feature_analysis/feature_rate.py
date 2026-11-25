
"""Step A of the feature study: class rates by feature bin (read-only).

Does not modify the pipeline: reads the prepared Parquet files, reuses build_features
(the same features used for training/serving), and writes the results to docs/feature_analysis/feature_rate/.
The test set is never read.

Examples:
    python feature_analysis/feature_rate.py
    python feature_analysis/feature_rate.py --sample 0 --min-count 1000
    python feature_analysis/feature_rate.py --split validation          # confirmation
    python feature_analysis/feature_rate.py --mlflow                    # logs to a separate experiment
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# Allows the script to run without installing the project.
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.features import build_features  # noqa: E402
from data.schema import CLASS_NAMES, FEATURE_COLUMNS, TARGET_COLUMN  # noqa: E402

CATEGORICAL = ["Reporting_Airline", "Origin", "Dest"]
QUANTILE = ["Distance", "CRSElapsedTime"]            # continuous variables -> quantile-based bins
DISCRETE = ["dep_hour", "arr_hour", "month", "day_of_week"]  # each value represents a bin
FEATURES = [*CATEGORICAL, *QUANTILE, *DISCRETE]
PCT = {name: f"pct_{name}" for name in CLASS_NAMES}


# data

def load_frame(path: Path, sample: int, seed: int) -> pd.DataFrame:
    """Loads the split (sampling by row group without loading everything) and returns features, target, and period."""
    columns = [*FEATURE_COLUMNS, TARGET_COLUMN]
    parquet = pq.ParquetFile(path)
    total = parquet.metadata.num_rows
    fraction = 1.0 if not sample or sample >= total else sample / total

    parts = []
    for i in range(parquet.num_row_groups):
        part = parquet.read_row_group(i, columns=columns).to_pandas()
        if fraction < 1:
            part = part.sample(frac=fraction, random_state=seed + i)
        parts.append(part)
    raw = pd.concat(parts, ignore_index=True)

    X = build_features(raw.loc[:, list(FEATURE_COLUMNS)]).reset_index(drop=True)
    dates = pd.to_datetime(raw["FlightDate"], format="%Y-%m-%d")
    half = np.where(dates.dt.month <= 6, "H1", "H2")
    return pd.DataFrame({
        "Reporting_Airline": X["Reporting_Airline"].astype(str),
        "Origin": X["Origin"].astype(str),
        "Dest": X["Dest"].astype(str),
        "Distance": X["Distance"].astype(float),
        "CRSElapsedTime": X["CRSElapsedTime"].astype(float),
        "dep_hour": X["departure_minutes"] // 60,
        "arr_hour": X["arrival_minutes"] // 60,
        "month": X["month"],
        "day_of_week": X["day_of_week"],
        "period": dates.dt.year.astype(str).to_numpy() + "-" + half,
        "y": raw[TARGET_COLUMN].astype(str),
    })


# bins

def make_bins(values: pd.Series, feature: str, n_bins: int, min_count: int) -> pd.Series:
    """Assigns each row to a bin. Bins are defined once using the entire dataset."""
    if feature in CATEGORICAL:
        counts = values.value_counts()
        frequent = counts[counts >= min_count].index
        return values.where(values.isin(frequent), "OTHER").astype("category")

    if feature in QUANTILE:
        ids = pd.qcut(values, q=n_bins, labels=False, duplicates="drop")
        low, high = values.groupby(ids).min(), values.groupby(ids).max()
        labels = {i: f"{low[i]:g}–{high[i]:g}" for i in sorted(low.index)}
        return pd.Series(
            pd.Categorical(ids.map(labels), categories=list(labels.values()), ordered=True),
            index=values.index,
        )

    return pd.Series(pd.Categorical(values, categories=sorted(values.unique()), ordered=True),
                     index=values.index)


def rate_table(bins: pd.Series, y: pd.Series, feature: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculates the rate of each class by bin and compares it with the overall rate."""
    counts = pd.crosstab(bins, y).reindex(columns=list(CLASS_NAMES), fill_value=0)
    counts = counts[counts.sum(axis=1) > 0]
    n = counts.sum(axis=1)
    rates = counts.div(n, axis=0)
    overall = counts.sum() / counts.to_numpy().sum()

    table = pd.DataFrame({"feature": feature, "bin": counts.index.astype(str), "n": n.to_numpy(),
                          "share": (n / n.sum()).to_numpy()})
    for name in CLASS_NAMES:
        table[PCT[name]] = rates[name].to_numpy() * 100
        table[f"lift_{name}"] = (rates[name] / overall[name]).to_numpy()  # >1: more frequent than the overall average
    if feature in CATEGORICAL:
        table = table.sort_values("n", ascending=False, ignore_index=True)
    return table, counts


# summary metrics

def association(counts: pd.DataFrame) -> dict:
    """Measures how strongly the binned feature separates the classes."""
    observed = counts.to_numpy(float)
    n = observed.sum()
    p = observed / n
    px, py = p.sum(axis=1, keepdims=True), p.sum(axis=0, keepdims=True)
    expected = px * py * n
    with np.errstate(divide="ignore", invalid="ignore"):
        mutual_info = np.nansum(p * np.log(p / (px * py)))   # nats
        target_entropy = -np.nansum(py * np.log(py))
        chi2 = np.nansum((observed - expected) ** 2 / expected)
    k = min(observed.shape) - 1
    return {
        "info_ratio_pct": 100 * mutual_info / target_entropy if target_entropy else 0.0,
        "cramers_v": float(np.sqrt(chi2 / (n * k))) if k > 0 else 0.0,
    }


def spread(table: pd.DataFrame, column: str) -> float:
    """Weighted standard deviation (by number of flights) of the rate across bins, in percentage points."""
    mean = np.average(table[column], weights=table["n"])
    return float(np.sqrt(np.average((table[column] - mean) ** 2, weights=table["n"])))


def drift_between(by_period: pd.DataFrame, a: str, b: str, column: str, min_count: int) -> float:
    """Mean absolute rate difference between two periods, by bin (percentage points). Lower means more stable."""
    left = by_period[by_period["period"] == a].set_index("bin")
    right = by_period[by_period["period"] == b].set_index("bin")
    common = [x for x in left.index.intersection(right.index)
              if left.at[x, "n"] >= min_count and right.at[x, "n"] >= min_count]
    if not common:
        return float("nan")
    diff = (left.loc[common, column] - right.loc[common, column]).abs()
    return float(np.average(diff, weights=left.loc[common, "n"] + right.loc[common, "n"]))


# outputs

def plot_feature(table: pd.DataFrame, overall: dict, feature: str, path: Path, top: int = 30) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = table
    if feature in CATEGORICAL:  # only the most frequent categories, ordered by severity
        data = table.nlargest(top, "n").sort_values(PCT["severe_delay"])
    x = np.arange(len(data))
    fig, axes = plt.subplots(len(CLASS_NAMES), 1, figsize=(max(7, 0.4 * len(data)), 8), sharex=True)
    for ax, name in zip(axes, CLASS_NAMES):
        ax.plot(x, data[PCT[name]], marker="o")
        ax.axhline(overall[name] * 100, ls="--", lw=0.8, color="gray", label="overall rate")
        ax.set_ylabel(f"% {name}")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="best")
    axes[0].set_title(f"Class rates by {feature} bin")
    axes[-1].set_xticks(x, data["bin"], rotation=60, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_report(path: Path, meta: dict, summary: pd.DataFrame) -> None:
    overall = meta["overall_pct"]
    lines = [
        "# Step A: Class rates by feature bin", "",
        f"- Split: `{meta['split']}`, rows analyzed: {meta['rows']:,}",
        "- Overall rates: " + ", ".join(f"{k} {v:.2f}%" for k, v in overall.items()),
        f"- Categories with fewer than {meta['min_count']} flights are grouped into `OTHER`; "
        f"continuous variables are divided into up to {meta['bins']} quantile-based bins.", "",
        "## Feature ranking (sorted by information about the target)", "",
        "| " + " | ".join(summary.columns) + " |",
        "| " + " | ".join("---" for _ in summary.columns) + " |",
    ]
    for _, row in summary.iterrows():
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |")
    lines += [
        "", "## How to interpret the metrics", "",
        "- `info_ratio_pct`: percentage of target uncertainty explained by the feature (mutual information / entropy). "
        "It is not directly comparable across features with many bins (Origin, Dest), as it tends to be inflated.",
        "- `cramers_v`: association measure ranging from 0 to 1.",
        "- `spread_*_pp`: how much the rate varies across bins (standard deviation, in percentage points).",
        "- `drift_*_pp`: mean rate difference between the two periods being compared. "
        "High values relative to `spread` indicate an unstable pattern.",
        "- In `rates_by_bin.csv`, `lift_*` > 1 means that the class is more frequent in that bin than in the overall average.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_v2"))
    parser.add_argument("--split", choices=["train", "validation"], default="train",
                        help="The test set is never used.")
    parser.add_argument("--sample", type=int, default=1_000_000,
                        help="Number of rows to analyze; 0 uses all rows. Default aligned with B/C/D and CV.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bins", type=int, default=10, help="Number of bins for continuous variables.")
    parser.add_argument("--min-count", type=int, default=500,
                        help="Categories with fewer flights are grouped into OTHER; small bins are excluded from stability calculations.")
    parser.add_argument("--compare", nargs=2, default=["2022-H1", "2023-H1"], metavar=("A", "B"),
                        help="Periods used for the stability analysis (same season).")
    parser.add_argument("--output-dir", type=Path, default=Path("docs/feature_analysis/feature_rate"))
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--mlflow", action="store_true", help="Logs the results to a separate experiment.")
    args = parser.parse_args(argv)

    frame = load_frame(args.data_dir / f"{args.split}.parquet", args.sample, args.seed)
    y = frame["y"]
    overall = (y.value_counts(normalize=True).reindex(list(CLASS_NAMES)).fillna(0)).to_dict()
    periods = sorted(frame["period"].unique())
    do_stability = all(p in periods for p in args.compare)
    if not do_stability:
        print(f"Warning: periods {args.compare} do not exist in '{args.split}' ({periods}); stability analysis will be skipped.")

    all_rates, all_periods, summary_rows = [], [], []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = args.output_dir / "plots"
    if not args.no_plots:
        plots_dir.mkdir(exist_ok=True)

    for feature in FEATURES:
        bins = make_bins(frame[feature], feature, args.bins, args.min_count)
        table, counts = rate_table(bins, y, feature)
        all_rates.append(table)

        by_period = pd.concat(
            [rate_table(bins[mask], y[mask], feature)[0].assign(period=period)
             for period in periods if (mask := frame["period"].eq(period)).any()],
            ignore_index=True,
        )
        all_periods.append(by_period)

        row = {"feature": feature, "n_bins": len(table), **association(counts),
               "spread_severe_pp": spread(table, PCT["severe_delay"]),
               "spread_on_time_pp": spread(table, PCT["on_time"])}
        if do_stability:
            a, b = args.compare
            row["drift_severe_pp"] = drift_between(by_period, a, b, PCT["severe_delay"], args.min_count)
            row["drift_on_time_pp"] = drift_between(by_period, a, b, PCT["on_time"], args.min_count)
        summary_rows.append(row)

        if not args.no_plots:
            plot_feature(table, overall, feature, plots_dir / f"{feature}.png")

    summary = pd.DataFrame(summary_rows).sort_values("info_ratio_pct", ascending=False, ignore_index=True)
    pd.concat(all_rates, ignore_index=True).to_csv(args.output_dir / "rates_by_bin.csv", index=False)
    pd.concat(all_periods, ignore_index=True).to_csv(args.output_dir / "rates_by_period.csv", index=False)
    summary.to_csv(args.output_dir / "feature_summary.csv", index=False)

    meta = {
        "split": args.split, "rows": int(len(frame)), "sample": args.sample, "seed": args.seed,
        "bins": args.bins, "min_count": args.min_count, "compare": args.compare if do_stability else None,
        "overall_pct": {k: v * 100 for k, v in overall.items()},
    }
    (args.output_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    write_report(args.output_dir / "report.md", meta, summary)

    if args.mlflow:
        import mlflow
        # Separate experiment; without COMMIT_SHA or MLFLOW_MODEL_NAME, nothing touches the Model Registry.
        mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME") or "feature-study")
        with mlflow.start_run(run_name=f"step-a-class-rates-{args.split}"):
            mlflow.set_tag("step", "A")
            mlflow.log_params({k: v for k, v in meta.items() if k != "overall_pct"})
            mlflow.log_artifacts(str(args.output_dir), "feature_rate")

    print(f"\nRows analyzed: {len(frame):,}  |  overall rates: "
          + ", ".join(f"{k} {v * 100:.2f}%" for k, v in overall.items()))
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nResults saved to {args.output_dir.resolve()}")
    return args.output_dir


if __name__ == "__main__":
    main()

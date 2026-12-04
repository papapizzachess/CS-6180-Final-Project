import argparse
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = [
    "ssim",
    "lpips",
    "preservation_mae",
    "preservation_region_ratio",
    "mask_area_ratio"
]

DIRECTIONS = {
    "ssim": "higher",
    "lpips": "lower",
    "preservation_mae": "lower"
}


def load_results(paths, manifest_path):
    manifest = pd.read_csv(manifest_path)

    if manifest["case_id"].duplicated().any():
        raise ValueError("Duplicate case IDs in manifest")

    expected = set(manifest["case_id"])
    frames = []
    methods = set()

    for path in paths:
        df = pd.read_csv(path)

        required = {
            "case_id", "method", "status", *METRICS
        }

        missing = required - set(df.columns)

        if missing:
            raise ValueError(
                f"{path}: missing columns {missing}"
            )

        names = df["method"].unique()

        if len(names) != 1 or pd.isna(names[0]):
            raise ValueError(
                f"{path}: expected exactly one method"
            )

        method = names[0]

        if method in methods:
            raise ValueError(
                f"Duplicate method: {method}"
            )

        methods.add(method)

        if df["case_id"].duplicated().any():
            raise ValueError(
                f"{path}: duplicate case IDs"
            )

        unexpected = set(df["case_id"]) - expected

        if unexpected:
            raise ValueError(
                f"{path}: unexpected case IDs"
            )

        # Use manifest metadata as ground truth.
        metadata = manifest[[
            "case_id", "category", "paired"
        ]]

        columns = [
            "case_id", "status", *METRICS
        ]

        df = metadata.merge(
            df[columns],
            on="case_id",
            how="left",
            validate="one_to_one"
        )

        df["method"] = method
        df["status"] = df["status"].fillna(
            "missing"
        )

        for metric in METRICS:
            df[metric] = pd.to_numeric(
                df[metric], errors="coerce"
            ).replace(
                [np.inf, -np.inf], np.nan
            )

        frames.append(df)

        print(f"Loaded {method}: {len(df)} cases")

    return pd.concat(frames, ignore_index=True)


def failure_summary(df):
    records = []

    for method, group in df.groupby("method"):
        total = len(group)

        success = (
            group["status"] == "success"
        ).sum()

        missing = (
            group["status"] == "missing"
        ).sum()

        failed = total - success - missing

        records.append({
            "method": method,
            "total_cases": total,
            "successful_cases": success,
            "failed_cases": failed,
            "missing_cases": missing,
            "success_rate": success / total
        })

    return pd.DataFrame(records)


def get_matched_cases(df):
    successful = df[
        df["status"] == "success"
    ]

    n_methods = df["method"].nunique()

    counts = successful.groupby(
        "case_id"
    )["method"].nunique()

    matched_ids = counts[
        counts == n_methods
    ].index

    return successful[
        successful["case_id"].isin(matched_ids)
    ].copy()


def matched_metric_values(df, metric):
    if df.empty:
        return df.copy()

    n_methods = df["method"].nunique()

    valid = df[df[metric].notna()]

    counts = valid.groupby(
        "case_id"
    )["method"].nunique()

    valid_ids = counts[
        counts == n_methods
    ].index

    return valid[
        valid["case_id"].isin(valid_ids)
    ]


def summarize(df, methods, by_category=False):
    records = []

    if by_category:
        groups = df.groupby("category")
    else:
        groups = [("overall", df)]

    for category, group in groups:
        for metric in METRICS:

            valid = matched_metric_values(
                group, metric
            )

            for method in methods:

                values = valid.loc[
                    valid["method"] == method,
                    metric
                ]

                records.append({
                    "category": category,
                    "method": method,
                    "metric": metric,
                    "n": len(values),
                    "mean": values.mean(),
                    "std": values.std(),
                    "median": values.median(),
                    "min": values.min(),
                    "max": values.max()
                })

    return pd.DataFrame(records)


def compare_baseline(df, baseline):
    records = []

    categories = [
        ("overall", df),
        *list(df.groupby("category"))
    ]

    for category, group in categories:
        for metric, direction in DIRECTIONS.items():

            valid = matched_metric_values(
                group, metric
            )

            if valid.empty:
                continue

            pivot = valid.pivot(
                index="case_id",
                columns="method",
                values=metric
            )

            if baseline not in pivot.columns:
                continue

            for method in pivot.columns:

                if method == baseline:
                    continue

                base = pivot[baseline]
                current = pivot[method]

                if direction == "higher":
                    improvement = current - base
                else:
                    improvement = base - current

                base_mean = base.mean()
                mean_improvement = improvement.mean()

                relative = (
                    100 * mean_improvement / abs(base_mean)
                    if abs(base_mean) > 1e-12
                    else np.nan
                )

                records.append({
                    "category": category,
                    "method": method,
                    "metric": metric,
                    "matched_cases": len(improvement),
                    "baseline_mean": base_mean,
                    "method_mean": current.mean(),
                    "mean_improvement": mean_improvement,
                    "relative_improvement_pct": relative,
                    "win_rate": (
                        improvement > 1e-8
                    ).mean(),
                    "tie_rate": (
                        improvement.abs() <= 1e-8
                    ).mean(),
                    "loss_rate": (
                        improvement < -1e-8
                    ).mean()
                })

    columns = [
        "category", "method", "metric",
        "matched_cases", "baseline_mean",
        "method_mean", "mean_improvement",
        "relative_improvement_pct",
        "win_rate", "tie_rate", "loss_rate"
    ]

    return pd.DataFrame(records, columns=columns)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-csvs",
        nargs="+",
        required=True
    )

    parser.add_argument(
        "--split-csv",
        required=True
    )

    parser.add_argument(
        "--baseline",
        default="baseline"
    )

    parser.add_argument(
        "--output-dir",
        required=True
    )

    args = parser.parse_args()

    output = Path(args.output_dir)

    output.mkdir(
        parents=True, exist_ok=True
    )

    df = load_results(
        args.input_csvs,
        args.split_csv
    )

    methods = sorted(df["method"].unique())

    if args.baseline not in methods:
        raise ValueError("Baseline method missing")

    failures = failure_summary(df)
    matched = get_matched_cases(df)

    failures.to_csv(
        output / "failure_summary.csv",
        index=False
    )

    matched.to_csv(
        output / "matched_cases.csv",
        index=False
    )

    if matched.empty:
        raise ValueError(
            "No common successful evaluation cases"
        )

    overall = summarize(
        matched, methods
    )

    category = summarize(
        matched, methods, by_category=True
    )

    comparison = compare_baseline(
        matched, args.baseline
    )

    overall.to_csv(
        output / "overall_summary.csv",
        index=False
    )

    category.to_csv(
        output / "category_summary.csv",
        index=False
    )

    comparison.to_csv(
        output / "baseline_comparison.csv",
        index=False
    )

    print("\nFailure summary:")
    print(failures.to_string(index=False))

    print(
        "\nMatched cases:",
        matched["case_id"].nunique()
    )

    print("\nOverall metrics:")

    print(
        overall.pivot(
            index="method",
            columns="metric",
            values="mean"
        ).round(6).to_string()
    )

    print("\nResults saved to:", output)


if __name__ == "__main__":
    main()

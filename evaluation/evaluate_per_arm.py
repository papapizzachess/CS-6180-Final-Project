import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from masks.sleeve_ratio import garment_class


def classify(ratio):
    if not np.isfinite(ratio):
        return None

    return "short" if ratio <= 0.5 else "long"


def evaluate(df):
    df = df.copy()

    df["target_class"] = (
        df["target_sleeve"].fillna("").map(garment_class)
    )

    df["eligible"] = df["target_class"].notna()

    for side in ["left", "right"]:
        ratio = pd.to_numeric(
            df[f"ratio_{side}"], errors="coerce"
        )

        ratio = ratio.where(ratio.between(0, 1))
        ratio = ratio.where(df["status"].ne("failed"))

        df[f"predicted_{side}"] = ratio.map(classify)

        df[f"measurable_{side}"] = (
            df[f"predicted_{side}"].notna()
        )

        df[f"correct_{side}"] = (
            df[f"predicted_{side}"] == df["target_class"]
        ).astype(float)

        valid = (
            df["eligible"] & df[f"measurable_{side}"]
        )

        df.loc[~valid, f"correct_{side}"] = np.nan

    df["n_measurable_arms"] = (
        df["measurable_left"].astype(int) +
        df["measurable_right"].astype(int)
    )

    df["per_arm_measurable"] = (
        df["eligible"] & df["n_measurable_arms"].gt(0)
    )

    df["per_arm_correct"] = np.nan

    valid = df["per_arm_measurable"]

    df.loc[valid, "per_arm_correct"] = (
        df.loc[valid, ["correct_left", "correct_right"]]
        .fillna(1)
        .eq(1)
        .all(axis=1)
        .astype(int)
    )

    df["verified_correct"] = (
        df["per_arm_correct"].eq(1)
    )

    return df


def summarize(df):
    eligible = df[df["eligible"]]

    n = len(eligible)
    measurable = int(eligible["per_arm_measurable"].sum())
    correct = int(eligible["verified_correct"].sum())

    return {
        "total_cases": len(df),
        "eligible_cases": n,
        "unsupported_cases": len(df) - n,
        "failed_cases": int(df["status"].eq("failed").sum()),
        "zero_measurable_arms": int(
            eligible["n_measurable_arms"].eq(0).sum()
        ),
        "one_measurable_arm": int(
            eligible["n_measurable_arms"].eq(1).sum()
        ),
        "two_measurable_arms": int(
            eligible["n_measurable_arms"].eq(2).sum()
        ),
        "measurable_cases": measurable,
        "correct_cases": correct,
        "accuracy": correct / measurable if measurable else np.nan,
        "coverage": measurable / n if n else np.nan,
        "verified_correct_rate": correct / n if n else np.nan
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-csvs", nargs="+", required=True
    )
    parser.add_argument("--output-dir", required=True)

    args = parser.parse_args()

    df = pd.concat(
        [pd.read_csv(p) for p in args.input_csvs],
        ignore_index=True
    )

    if df.duplicated(["method", "case_id"]).any():
        raise ValueError("Duplicate method/case pairs")

    results = evaluate(df)

    overall = []
    categories = []

    for method, group in results.groupby("method"):
        overall.append({
            "method": method,
            **summarize(group)
        })

    for (method, category), group in results.groupby(
        ["method", "category"]
    ):
        categories.append({
            "method": method,
            "category": category,
            **summarize(group)
        })

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    overall = pd.DataFrame(overall)
    categories = pd.DataFrame(categories)

    results.to_csv(output / "per_arm_cases.csv", index=False)
    overall.to_csv(output / "per_arm_overall.csv", index=False)
    categories.to_csv(
        output / "per_arm_by_category.csv", index=False
    )

    print("\nOverall per-arm results:")
    print(overall.round(4).to_string(index=False))

    print("\nResults saved to:", output)


if __name__ == "__main__":
    main()

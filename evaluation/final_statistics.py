"""Matched-case statistics for the final test run (cluster bootstrap over source persons).

Reads the per-method CSVs that final_eval.sbatch writes to <root>/{unpaired,paired}/
and writes <root>/<split>/statistics/. The committed copy of those CSVs is
experiments/final_test/, so the committed numbers can be regenerated with

    python3 -m evaluation.final_statistics --root experiments/final_test
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.evaluate_per_arm import summarize

ROOT = Path("results/final_test")
MASKS = Path("experiments/test_v1_inputs")

N_BOOT = 10000
SEED = 0

METHODS = [
    "baseline",
    "eq_v1",
    "b_v1",
    "b_v1_hands"
]

COMPARISONS = [
    ("b_v1", "baseline"),
    ("b_v1", "eq_v1"),
    ("b_v1_hands", "b_v1"),
    ("b_v1_hands", "baseline")
]


def bootstrap(values, people):
    df = pd.DataFrame({
        "value": np.asarray(values),
        "person": np.asarray(people)
    })

    clusters = df.groupby("person")["value"].agg(
        ["sum", "count"]
    )

    sums = clusters["sum"].to_numpy()
    counts = clusters["count"].to_numpy()

    n = len(clusters)

    if n < 2:
        return np.nan, np.nan

    rng = np.random.default_rng(SEED)

    indices = rng.integers(
        0, n, size=(N_BOOT, n)
    )

    estimates = (
        sums[indices].sum(axis=1)
        / counts[indices].sum(axis=1)
    )

    return tuple(
        np.percentile(estimates, [2.5, 97.5])
    )


def compare(df, metric, method, reference,
            higher_is_better):

    a = df[df["method"] == method][
        ["case_id", "person_id", metric]
    ]

    b = df[df["method"] == reference][
        ["case_id", metric]
    ]

    matched = a.merge(
        b,
        on="case_id",
        suffixes=("_method", "_reference"),
        validate="one_to_one"
    )

    x = pd.to_numeric(
        matched[f"{metric}_method"], errors="coerce"
    )

    y = pd.to_numeric(
        matched[f"{metric}_reference"], errors="coerce"
    )

    valid = np.isfinite(x) & np.isfinite(y)

    x = x[valid].astype(float)
    y = y[valid].astype(float)

    people = matched.loc[valid, "person_id"]

    if not len(x):
        return None

    difference = x - y

    improvement = (
        difference if higher_is_better
        else -difference
    )

    low, high = bootstrap(
        improvement, people
    )

    ref_mean = y.mean()
    mean_imp = improvement.mean()

    relative = (
        100 * mean_imp / abs(ref_mean)
        if abs(ref_mean) > 1e-12
        else np.nan
    )

    return {
        "method": method,
        "reference": reference,
        "metric": metric,
        "matched_cases": len(x),
        "person_clusters": people.nunique(),
        "method_mean": x.mean(),
        "reference_mean": ref_mean,
        "method_std": x.std(),
        "reference_std": y.std(),
        "method_median": x.median(),
        "reference_median": y.median(),
        "raw_difference": difference.mean(),
        "mean_improvement": mean_imp,
        "relative_improvement_pct": relative,
        "ci95_low": low,
        "ci95_high": high,
        "wins": int((improvement > 1e-8).sum()),
        "ties": int(
            (improvement.abs() <= 1e-8).sum()
        ),
        "losses": int((improvement < -1e-8).sum())
    }


def validate_cases(df, expected):
    assert not df.duplicated(
        ["method", "case_id"]
    ).any()

    assert set(df["method"]) == set(METHODS)

    for method in METHODS:
        actual = set(
            df.loc[df["method"] == method, "case_id"]
        )

        assert actual == expected, (
            f"Case mismatch: {method}"
        )


def analyze(split, root=ROOT):

    directory = Path(root) / split
    output = directory / "statistics"
    output.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(
        f"splits/test_{split}.csv"
    )

    expected = set(manifest["case_id"])

    log = pd.read_csv(
        MASKS
        / f"test_{split}_b_v1"
        / "method_b_log.csv"
    )

    assert not log["case_id"].duplicated().any()
    assert set(log["case_id"]) == expected

    status = log["status"].astype(str)

    recognized = (
        status.eq("ok")
        | status.str.startswith("ok_one_arm_fallback")
        | status.str.startswith("fallback")
    )

    assert recognized.all(), "Unknown fallback status"

    log["fallback_group"] = np.select(
        [
            status.str.startswith("fallback"),
            status.str.startswith("ok_one_arm_fallback")
        ],
        [
            "full_fallback",
            "partial_fallback"
        ],
        default="no_fallback"
    )

    log["fallback_group"].value_counts().rename_axis(
        "fallback_group"
    ).reset_index(name="cases").to_csv(
        output / "fallback_counts.csv",
        index=False
    )

    images = pd.concat([
        pd.read_csv(
            directory / f"{method}_metrics.csv"
        )
        for method in METHODS
    ], ignore_index=True)

    sleeves = pd.read_csv(
        directory / "per_arm/per_arm_cases.csv"
    )

    validate_cases(images, expected)
    validate_cases(sleeves, expected)

    metadata = log[["case_id", "fallback_group"]]

    images = images.merge(
        metadata,
        on="case_id",
        validate="many_to_one"
    )

    sleeves = sleeves.merge(
        metadata,
        on="case_id",
        validate="many_to_one"
    )

    image_failures = images[
        images["status"] != "success"
    ]

    sleeve_failures = sleeves[
        sleeves["status"] == "failed"
    ]

    image_failures.to_csv(
        output / "image_failures.csv",
        index=False
    )

    sleeve_failures.to_csv(
        output / "sleeve_failures.csv",
        index=False
    )

    subsets = {
        "all": expected,

        "non_full_fallback": set(
            log.loc[
                log["fallback_group"] != "full_fallback",
                "case_id"
            ]
        ),

        "no_fallback": set(
            log.loc[
                log["fallback_group"] == "no_fallback",
                "case_id"
            ]
        )
    }

    if split == "unpaired":
        for category, group in manifest.groupby("category"):
            subsets[f"category_{category}"] = set(
                group["case_id"]
            )

    results = []
    sleeve_summary = []

    for subset, ids in subsets.items():

        image_subset = images[
            images["case_id"].isin(ids)
            & images["status"].eq("success")
        ].copy()

        sleeve_subset = sleeves[
            sleeves["case_id"].isin(ids)
        ].copy()

        for method, group in sleeve_subset.groupby("method"):
            eligible_group = group[group["eligible"]]

            averaged = eligible_group[
                eligible_group["status"].eq("success")
            ]

            sleeve_summary.append({
                "subset": subset,
                "method": method,
                **summarize(group),
                "averaged_accuracy": (
                    averaged["sleeve_correct"].mean()
                    if len(averaged) else np.nan
                ),
                "averaged_measurable_cases": len(averaged)
            })

        eligible = sleeve_subset[
            sleeve_subset["eligible"]
        ].copy()

        eligible["verified_correct_rate"] = (
            eligible["verified_correct"].astype(float)
        )

        eligible["sleeve_coverage"] = (
            eligible["per_arm_measurable"].astype(float)
        )

        eligible["jointly_measurable_accuracy"] = (
            eligible["per_arm_correct"]
        )

        for method, reference in COMPARISONS:

            metrics = [
                (
                    image_subset,
                    "preservation_mae",
                    False
                ),
                (
                    eligible,
                    "verified_correct_rate",
                    True
                ),
                (
                    eligible,
                    "sleeve_coverage",
                    True
                ),
                (
                    eligible,
                    "jointly_measurable_accuracy",
                    True
                )
            ]

            if split == "paired":
                metrics += [
                    (image_subset, "ssim", True),
                    (image_subset, "lpips", False)
                ]

            for df, metric, direction in metrics:

                row = compare(
                    df, metric, method,
                    reference, direction
                )

                if row is not None:
                    results.append({
                        "subset": subset,
                        **row
                    })

    results = pd.DataFrame(results)

    results.to_csv(
        output / "matched_comparisons.csv",
        index=False
    )

    pd.DataFrame(sleeve_summary).to_csv(
        output / "sleeve_summary_by_subset.csv",
        index=False
    )

    print(f"\n===== {split.upper()} =====")

    print("\nFallback counts:")
    print(
        log["fallback_group"]
        .value_counts().to_string()
    )

    print("\nEvaluation failures:")
    print("Image:", len(image_failures))
    print("Sleeve:", len(sleeve_failures))

    print("\nAll-case comparisons:")

    print(results.loc[
        results["subset"] == "all",
        [
            "method",
            "reference",
            "metric",
            "matched_cases",
            "mean_improvement",
            "ci95_low",
            "ci95_high"
        ]
    ].round(6).to_string(index=False))

    print("\nSaved to:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root", default=str(ROOT),
        help="folder with <split>/*_metrics.csv and *_sleeves.csv "
             "(default: results/final_test, where final_eval.sbatch writes)"
    )
    args = parser.parse_args()

    for split in ["unpaired", "paired"]:
        analyze(split, args.root)

    print("\nFinal statistical analysis completed.")

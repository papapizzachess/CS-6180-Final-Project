from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("results")
FIRST = ROOT / "dev_per_arm_validation"
SECOND = ROOT / "dev_second_annotator"
OUT = ROOT / "dev_human_validation"

VALID = {"short", "long"}
HUMAN_LABELS = {"short", "long", "unclear"}
KEYS = ["method", "case_id"]


def load_human(ratings_path, key_path, expected, name):
    ratings = pd.read_csv(ratings_path)
    key = pd.read_csv(key_path)

    if len(ratings) != expected or len(key) != expected:
        raise ValueError(f"{name}: unexpected row count")

    if ratings["anonymous_id"].duplicated().any():
        raise ValueError(f"{name}: duplicate ratings")

    if key["anonymous_id"].duplicated().any():
        raise ValueError(f"{name}: duplicate key IDs")

    if key.duplicated(KEYS).any():
        raise ValueError(f"{name}: duplicate method/case")

    if set(ratings["anonymous_id"]) != set(key["anonymous_id"]):
        raise ValueError(f"{name}: annotation IDs mismatch")

    for side in ["left", "right"]:
        col = f"human_{side}"

        ratings[col] = (
            ratings[col]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.lower()
        )

        invalid = ~ratings[col].isin(HUMAN_LABELS)

        if invalid.any():
            raise ValueError(
                f"{name}: invalid or missing {col} labels"
            )

    df = key.merge(
        ratings,
        on="anonymous_id",
        validate="one_to_one"
    )

    arms = []

    for side in ["left", "right"]:
        part = df[
            KEYS + ["category", f"human_{side}"]
        ].copy()

        part["arm"] = side

        part = part.rename(
            columns={f"human_{side}": name}
        )

        arms.append(part)

    return pd.concat(arms, ignore_index=True)


def load_automatic():
    df = pd.read_csv(
        ROOT / "dev_per_arm/per_arm_cases.csv"
    )

    methods = [
        "baseline",
        "b_m30_b014",
        "dev_b_v1_hands"
    ]

    df = df[df["method"].isin(methods)].copy()

    if len(df) != 120:
        raise ValueError("Expected 120 automatic cases")

    if df.duplicated(KEYS).any():
        raise ValueError("Duplicate automatic cases")

    arms = []

    for side in ["left", "right"]:
        part = df[
            KEYS + [
                "target_class",
                f"predicted_{side}",
                f"ratio_{side}"
            ]
        ].copy()

        part["arm"] = side

        part = part.rename(columns={
            f"predicted_{side}": "automatic",
            f"ratio_{side}": "automatic_ratio"
        })

        part["automatic"] = (
            part["automatic"].fillna("unmeasurable")
        )

        arms.append(part)

    return pd.concat(arms, ignore_index=True)


def agreement(df, a, b):
    a_valid = df[a].isin(VALID)
    b_valid = df[b].isin(VALID)

    comparable = df[a_valid & b_valid]

    total = len(df)
    n = len(comparable)

    same = int(
        (comparable[a] == comparable[b]).sum()
    )

    if n:
        observed = same / n

        expected = sum(
            (comparable[a] == label).mean()
            * (comparable[b] == label).mean()
            for label in VALID
        )

        kappa = (
            (observed - expected) / (1 - expected)
            if expected < 1 else np.nan
        )
    else:
        observed = np.nan
        kappa = np.nan

    return {
        "total_arms": total,
        "a_classifiable": int(a_valid.sum()),
        "b_classifiable": int(b_valid.sum()),
        "a_coverage": a_valid.mean(),
        "b_coverage": b_valid.mean(),
        "jointly_classifiable": n,
        "joint_coverage": n / total if total else np.nan,
        "agree": same,
        "disagree": n - same,
        "agreement": observed,
        "cohen_kappa": kappa,
        "a_only_classifiable": int(
            (a_valid & ~b_valid).sum()
        ),
        "b_only_classifiable": int(
            (~a_valid & b_valid).sum()
        ),
        "neither_classifiable": int(
            (~a_valid & ~b_valid).sum()
        )
    }


def confusion_matrix(df, a, b):
    comparable = df[
        df[a].isin(VALID) & df[b].isin(VALID)
    ]

    return pd.crosstab(
        comparable[a],
        comparable[b]
    ).reindex(
        index=["short", "long"],
        columns=["short", "long"],
        fill_value=0
    )


def main():
    h1 = load_human(
        FIRST / "human_per_arm_ratings.csv",
        FIRST / "private/answer_key.csv",
        120,
        "human1"
    )

    h2 = load_human(
        SECOND / "second_annotator_ratings.csv",
        SECOND / "private/answer_key.csv",
        30,
        "human2"
    )

    auto = load_automatic()

    arm_keys = KEYS + ["arm"]

    full = h1.merge(
        auto,
        on=arm_keys,
        how="inner",
        validate="one_to_one"
    )

    if len(full) != 240:
        raise ValueError(
            "Primary human/automatic matching failed"
        )

    overlap = full.merge(
        h2[arm_keys + ["human2"]],
        on=arm_keys,
        how="inner",
        validate="one_to_one"
    )

    if len(overlap) != 60:
        raise ValueError(
            "Second annotator matching failed"
        )

    comparisons = [
        ("human1_vs_automatic", full,
         "human1", "automatic"),

        ("human2_vs_automatic", overlap,
         "human2", "automatic"),

        ("human1_vs_human2", overlap,
         "human1", "human2"),

        ("human1_vs_automatic_overlap", overlap,
         "human1", "automatic")
    ]

    OUT.mkdir(parents=True, exist_ok=True)

    overall = []
    by_method = []
    by_category = []
    disagreements = []

    for name, df, a, b in comparisons:
        overall.append({
            "comparison": name,
            **agreement(df, a, b)
        })

        for method, group in df.groupby("method"):
            by_method.append({
                "comparison": name,
                "method": method,
                **agreement(group, a, b)
            })

        for category, group in df.groupby("category"):
            by_category.append({
                "comparison": name,
                "category": category,
                **agreement(group, a, b)
            })

        matrix = confusion_matrix(df, a, b)

        matrix.to_csv(
            OUT / f"confusion_{name}.csv"
        )

        # Include coverage disagreements as well as
        # short/long classification disagreements.
        different = df[df[a] != df[b]].copy()

        different["comparison"] = name
        different["label_a"] = different[a]
        different["label_b"] = different[b]

        different["disagreement_type"] = np.where(
            different[a].isin(VALID)
            & different[b].isin(VALID),
            "classification",
            "coverage_or_abstention"
        )

        disagreements.append(different)

    overall = pd.DataFrame(overall)

    overall.to_csv(
        OUT / "agreement_overall.csv",
        index=False
    )

    pd.DataFrame(by_method).to_csv(
        OUT / "agreement_by_method.csv",
        index=False
    )

    pd.DataFrame(by_category).to_csv(
        OUT / "agreement_by_category.csv",
        index=False
    )

    pd.concat(
        disagreements, ignore_index=True
    ).to_csv(
        OUT / "disagreements.csv",
        index=False
    )

    full.to_csv(
        OUT / "primary_matched_arms.csv",
        index=False
    )

    overlap.to_csv(
        OUT / "secondary_matched_arms.csv",
        index=False
    )

    print("\n=== Overall agreement ===\n")

    print(overall[[
        "comparison",
        "total_arms",
        "jointly_classifiable",
        "agree",
        "disagree",
        "agreement",
        "cohen_kappa",
        "a_coverage",
        "b_coverage",
        "joint_coverage"
    ]].round(4).to_string(index=False))

    for name, df, a, b in comparisons:
        print(f"\n=== {name} ===")
        print(confusion_matrix(df, a, b))

    print("\nResults saved to:", OUT)


if __name__ == "__main__":
    main()

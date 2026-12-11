"""Recompute the headline unpaired preservation result from saved per-case scores.

Run from the repository root: python -m evaluation.reproduce_headline
No inference, dataset download, GPU, or writes to experiment files are needed.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.final_statistics import (
    COMPARISONS, METHODS, N_BOOT, SEED, compare, validate_cases,
)

REPO = Path(__file__).resolve().parents[1]
METRIC = "preservation_mae"
N_CASES = 200


def load_scores(repo=REPO):
    manifest = pd.read_csv(
        repo / "splits/test_unpaired.csv",
        usecols=["case_id", "person_id", "target_id"],
    )
    if len(manifest) != N_CASES or manifest["case_id"].duplicated().any():
        raise ValueError("Unexpected unpaired test manifest")
    if manifest.isna().any().any():
        raise ValueError("Missing test manifest IDs")

    folder = repo / "experiments/final_test/unpaired"
    scores = []
    for method in METHODS:
        path = folder / f"{method}_metrics.csv"
        df = pd.read_csv(path, usecols=[
            "case_id", "method", "person_id", "target_id", "status", METRIC,
        ])
        if len(df) != N_CASES or not df["method"].eq(method).all():
            raise ValueError(f"Unexpected method or case count: {path}")
        if not df["status"].eq("success").all():
            raise ValueError(f"Evaluation failure in {path}")
        df[METRIC] = pd.to_numeric(df[METRIC], errors="raise")
        if not np.isfinite(df[METRIC]).all() or not df[METRIC].between(0, 1).all():
            raise ValueError(f"Invalid preservation MAE in {path}")
        matched = df.merge(
            manifest, on="case_id", suffixes=("", "_manifest"),
            validate="one_to_one",
        )
        if len(matched) != N_CASES:
            raise ValueError(f"Missing or unexpected case IDs: {path}")
        for key in ("person_id", "target_id"):
            if not matched[key].eq(matched[f"{key}_manifest"]).all():
                raise ValueError(f"{key} mismatch in {path}")
        scores.append(df)

    result = pd.concat(scores, ignore_index=True)
    validate_cases(result, set(manifest["case_id"]))
    return result


def reproduce(repo=REPO):
    scores = load_scores(repo)
    rows = []
    for method, reference in COMPARISONS:
        row = compare(scores, METRIC, method, reference, higher_is_better=False)
        if row is None or row["matched_cases"] != N_CASES:
            raise ValueError(f"Incomplete matched comparison: {method} vs {reference}")
        rows.append(row)
    return pd.DataFrame(rows)


def verify_saved_summary(results, repo=REPO):
    """Check independently recomputed statistics against the published CSV."""
    saved = pd.read_csv(
        repo / "experiments/final_test/unpaired/statistics/matched_comparisons.csv"
    )
    saved = saved.loc[saved["subset"].eq("all") & saved["metric"].eq(METRIC)]
    keys = ["method", "reference", "metric"]
    paired = results.merge(saved, on=keys, suffixes=("_new", "_saved"),
                           validate="one_to_one")
    if len(paired) != len(results) or len(saved) != len(results):
        raise ValueError("Published comparison keys do not match")
    for column in (
        "matched_cases", "person_clusters", "method_mean", "reference_mean",
        "mean_improvement", "relative_improvement_pct", "ci95_low", "ci95_high",
        "wins", "ties", "losses",
    ):
        np.testing.assert_allclose(
            paired[f"{column}_new"], paired[f"{column}_saved"],
            rtol=1e-8, atol=1e-10, err_msg=f"Published {column} mismatch",
        )


def main():
    results = reproduce()
    verify_saved_summary(results)
    print(f"Unpaired preservation MAE: {N_CASES} matched cases per comparison")
    print(f"95% source-person cluster bootstrap: {N_BOOT} draws, seed {SEED}")
    print("Positive improvement means lower MAE; intervals are absolute MAE differences.")
    for row in results.itertuples(index=False):
        print(
            f"{row.method} vs {row.reference}: "
            f"{row.reference_mean:.6f} -> {row.method_mean:.6f}; "
            f"{row.relative_improvement_pct:+.2f}% improvement; "
            f"delta={row.mean_improvement:+.6f}, "
            f"95% CI [{row.ci95_low:.6f}, {row.ci95_high:.6f}]; "
            f"n={row.matched_cases}, clusters={row.person_clusters}"
        )
    print("PASS: recomputed results match the committed statistical summary.")


if __name__ == "__main__":
    main()

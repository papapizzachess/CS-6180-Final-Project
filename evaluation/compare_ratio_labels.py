#!/usr/bin/env python3
"""Compare sleeve_ratio.py output with the hand labels in garment_annotations.csv.

    python compare_ratio_labels.py --ratios ~/group3/sleeve_ratios_labeled.csv \
        --annotations annotations/garment_annotations.csv

Uses the person label (person_sleeve), since the ratio is measured on the person image.
Standard library only.
"""
import argparse
import csv
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = ["sleeveless", "short", "medium", "long"]


def read(path):
    with Path(path).expanduser().open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def num(x):
    """Parse a ratio cell; empty or 'nan' means no value."""
    if x is None or x.strip().lower() in ("", "nan"):
        return None
    return float(x)


def quantiles(vals):
    vals = sorted(vals)
    q = st.quantiles(vals, n=4) if len(vals) >= 2 else [vals[0]] * 3
    return vals[0], q[0], q[1], q[2], vals[-1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ratios", required=True)
    p.add_argument("--annotations", required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--show", type=int, default=15, help="how many disagreements to list")
    a = p.parse_args()

    ratios = {r["sample_id"]: r for r in read(a.ratios)}
    rows = []
    for ann in read(a.annotations):
        r = ratios.get(ann["sample_id"])
        if r is None:
            continue
        rows.append({"id": ann["sample_id"], "hand": ann["person_sleeve"],
                     "ratio": num(r["ratio"]), "left": num(r.get("ratio_left")),
                     "right": num(r.get("ratio_right")), "flags": r["flags"]})
    print(f"{len(rows)} labeled images matched; "
          f"{sum(r['ratio'] is None for r in rows)} have no ratio (missing keypoints or no visible arm)\n")

    by = defaultdict(list)
    for r in rows:
        if r["ratio"] is not None:
            by[r["hand"]].append(r["ratio"])

    print("Ratio by hand label (min / 25% / median / 75% / max)")
    for c in CLASSES:
        if by[c]:
            mn, q1, md, q3, mx = quantiles(by[c])
            print(f"  {c:11s} n={len(by[c]):3d}  {mn:.2f} / {q1:.2f} / {md:.2f} / {q3:.2f} / {mx:.2f}")

    # Hand short or sleeveless vs hand long: does the threshold separate them?
    def side(h):
        return "short" if h in ("sleeveless", "short") else ("long" if h == "long" else None)

    clear = [r for r in rows if r["ratio"] is not None and side(r["hand"])]
    ok = sum((r["ratio"] <= a.threshold) == (side(r["hand"]) == "short") for r in clear)
    print(f"\nAt threshold {a.threshold}: {ok}/{len(clear)} clear cases (sleeveless/short vs long) "
          f"match the hand label ({ok / max(len(clear), 1):.0%})")
    best = max(((sum((r["ratio"] <= t / 100) == (side(r["hand"]) == "short") for r in clear), t / 100)
                for t in range(20, 91)), default=(0, a.threshold))
    print(f"Best single threshold on these cases: {best[1]:.2f} ({best[0]}/{len(clear)})")

    def combine(r, how):
        arms = [v for v in (r["left"], r["right"]) if v is not None]
        if not arms:
            return None
        return {"mean": sum(arms) / len(arms), "min": min(arms), "max": max(arms)}[how]

    print("\nHow to combine the two arms (clear cases with at least one usable arm; threshold "
          f"{a.threshold}):")
    for subset_name, need in [("all", 1), ("both arms usable", 2)]:
        sub = [r for r in rows if side(r["hand"]) and
               sum(v is not None for v in (r["left"], r["right"])) >= need]
        if not sub:
            continue
        line = []
        for how in ("mean", "min", "max"):
            k = sum((combine(r, how) <= a.threshold) == (side(r["hand"]) == "short") for r in sub)
            line.append(f"{how} {k}/{len(sub)}")
        print(f"  {subset_name:17s} " + "   ".join(line))

    def groups(flagstr):
        fl = {f for f in flagstr.split(";") if f}
        g = []
        if not fl:
            g.append("no flags")
        if any(f.startswith(("left_", "right_")) for f in fl):
            g.append("one arm unusable")
        if "arms_disagree" in fl:
            g.append("arms disagree")
        if "near_threshold" in fl:
            g.append("near threshold")
        if "garment_conflict" in fl:
            g.append("garment conflict")
        return g

    print("\nAgreement with the hand label by flag group (clear cases; groups can overlap):")
    for name in ["no flags", "one arm unusable", "arms disagree", "near threshold", "garment conflict"]:
        sub = [r for r in clear if name in groups(r["flags"])]
        if sub:
            k = sum((r["ratio"] <= a.threshold) == (side(r["hand"]) == "short") for r in sub)
            print(f"  {name:17s} {k}/{len(sub)}")

    nor = [r for r in rows if r["ratio"] is None]
    if nor:
        print("\nImages with no ratio, by hand label:", dict(Counter(r["hand"] for r in nor)))
        print("  their flags:", dict(Counter(f for r in nor for f in r["flags"].split(";") if f)))

    med = by["medium"]
    if med:
        near = sum(abs(v - a.threshold) <= 0.1 for v in med)
        window = sum(0.4 <= v <= 0.7 for v in med)
        print(f"\nMedium: {sum(v <= a.threshold for v in med)} of {len(med)} fall at or below {a.threshold}, "
              f"{near} within 0.1 of it, {window} between 0.4 and 0.7")

    flags = Counter(f for r in rows for f in r["flags"].split(";") if f)
    print("\nFlag counts:", dict(flags) if flags else "none")

    wrong = [r for r in clear if (r["ratio"] <= a.threshold) != (side(r["hand"]) == "short")]
    if wrong:
        print(f"\nDisagreements with the hand label (first {a.show}); look at these overlays:")
        for r in wrong[: a.show]:
            print(f"  {r['id']}  hand={r['hand']}  ratio={r['ratio']:.2f}  flags={r['flags'] or '-'}")


if __name__ == "__main__":
    main()

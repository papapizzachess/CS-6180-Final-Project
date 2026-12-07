#!/usr/bin/env python3
"""Build a case list of VITON-HD training people for making Method B training masks.

Fine-tuning trains on each person with the garment they already wear, so a training mask is Method B with
target sleeve = the person's own sleeve. There are no hand labels at this scale, so the sleeve class comes
from the sleeve-ratio rule in sleeve_ratio.py (short: ratio <= 0.5, long: above). When no ratio can be
measured (no bare arm visible, or missing keypoints) the person is assumed long-sleeved; Method B then runs
the band to the wrist, or falls back to the default mask if the keypoints are unusable.

The output has the columns method_b.py reads. case_id is the person's file stem (e.g. 00000_00), so
method_b.py writes <stem>_mask.png, which is what train_spike.py --mask-dir looks for.

For parallel jobs, --parts N --part i keeps every N-th person starting at i (0-based):

    python3 masks/make_train_cases.py --dataset-root <ROOT> --output train_cases_part0.csv --parts 10 --part 0
    python3 masks/method_b.py --split-csv train_cases_part0.csv --dataset-root <ROOT> --protect-hands \
        --output-dir <masks>/part0

Run from the repo root. Needs numpy and Pillow only.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

import sleeve_ratio as sr

FIELDS = ["case_id", "split", "person_id", "target_id", "person_image", "source_cloth", "target_cloth",
          "parse_image", "pose_json", "source_sleeve", "target_sleeve", "category", "paired",
          "sleeve_ratio", "label_source", "flags"]


def sleeve_class(parse, kp):
    """Return (class, ratio, label_source, flags) for one person."""
    res = sr.sample_ratio(parse, kp)
    if res["label"]:
        return res["label"], res["ratio"], "measured", res["flags"]
    return "long", np.nan, "assumed_long", res["flags"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inventory", type=Path, default=Path("annotations/dataset_inventory.csv"))
    ap.add_argument("--dataset-root", type=Path, required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--parts", type=int, default=1, help="split the people into this many parts")
    ap.add_argument("--part", type=int, default=0, help="which part to write (0-based)")
    ap.add_argument("--n", type=int, help="process only the first N people of this part (for testing)")
    a = ap.parse_args()
    if not 0 <= a.part < a.parts:
        raise SystemExit("--part must be between 0 and --parts - 1")

    with a.inventory.open(newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == a.split and r["valid"] == "1"]
    rows = rows[a.part::a.parts]
    if a.n:
        rows = rows[: a.n]

    counts = {"short": 0, "long": 0, "assumed_long": 0, "skipped": 0}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            try:
                parse, _ = sr.load_parse(a.dataset_root / r["parse_image"])
                kp = sr.load_keypoints(a.dataset_root / r["pose_json"])
            except (FileNotFoundError, ValueError, KeyError, IndexError) as e:
                print(f"{r['sample_id']}: skipped ({type(e).__name__})")
                counts["skipped"] += 1
                continue
            cls, ratio, source, flags = sleeve_class(parse, kp)
            counts["assumed_long" if source == "assumed_long" else cls] += 1
            w.writerow({"case_id": Path(r["person_image"]).stem, "split": r["split"], "person_id": r["sample_id"],
                        "target_id": r["sample_id"], "person_image": r["person_image"],
                        "source_cloth": r["cloth_image"], "target_cloth": r["cloth_image"],
                        "parse_image": r["parse_image"], "pose_json": r["pose_json"],
                        "source_sleeve": cls, "target_sleeve": cls, "category": f"{cls}_to_{cls}", "paired": 1,
                        "sleeve_ratio": "" if np.isnan(ratio) else f"{ratio:.3f}", "label_source": source,
                        "flags": ";".join(flags)})
    print(f"Wrote {a.output}: {sum(counts.values()) - counts['skipped']} people (part {a.part} of {a.parts}); "
          f"short {counts['short']}, long {counts['long']}, assumed long {counts['assumed_long']}, "
          f"skipped {counts['skipped']}")


if __name__ == "__main__":
    main()

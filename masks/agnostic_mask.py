#!/usr/bin/env python3
"""Re-implementation of VITON-HD's clothing-agnostic mask, the region the baseline repaints.

Follows get_img_agnostic in the official VITON-HD datasets.py (shadow2496/VITON-HD), which paints a
gray region over the person: a thick stroke along the shoulders, thick strokes along each arm chain
(shoulder-elbow-wrist), a torso block from the shoulder and hip keypoints, and a square at the neck.
The face and lower-body pixels (from the parsing map) are then pasted back. The mask returned here
is the painted region minus those pasted-back pixels. Sizes are in pixels for a 768x1024 image.

Check that it reproduces the dataset's own masks:
    python agnostic_mask.py --split-csv splits/dev_unpaired.csv --dataset-root /scratch/li.b2/viton_hd

Save the recomputed masks as <id>_mask.png so they can be viewed with view_masks.py:
    python agnostic_mask.py ... --save-dir ~/group3/recomputed_masks
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

R = 20                                  # base radius used by the original code (768x1024 images)
HEAD_IDS = [4, 13]                      # sunglasses, face: pasted back
LOWER_IDS = [9, 12, 16, 17, 18, 19]     # pants, skirt, legs, shoes: pasted back


def load_pose(path):
    flat = json.loads(Path(path).read_text())["people"][0]["pose_keypoints_2d"]
    return np.array(flat, dtype=float).reshape(-1, 3)[:, :2]


def missing(p):
    return p[0] == 0.0 and p[1] == 0.0


def agnostic_mask(parse, pose, r=R):
    """Boolean mask, True where the baseline asks the model to repaint. None if hip/shoulder points are missing."""
    h, w = parse.shape
    p = pose.copy()
    if any(missing(p[i]) for i in (2, 5, 9, 12)):
        return None
    length_a = np.linalg.norm(p[5] - p[2])
    length_b = np.linalg.norm(p[12] - p[9])
    centre = (p[9] + p[12]) / 2
    p[9] = centre + (p[9] - centre) / length_b * length_a   # hips rescaled to shoulder width, as in the original
    p[12] = centre + (p[12] - centre) / length_b * length_a

    canvas = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(canvas)

    def pt(i):
        return tuple(p[i])

    def dot(i, rad):
        x, y = p[i]
        d.ellipse((x - rad, y - rad, x + rad, y + rad), fill=255)

    d.line([pt(2), pt(5)], fill=255, width=r * 10)             # shoulders and arms
    for i in (2, 5):
        dot(i, r * 5)
    for i in (3, 4, 6, 7):
        if missing(p[i - 1]) or missing(p[i]):
            continue
        d.line([pt(i - 1), pt(i)], fill=255, width=r * 10)
        dot(i, r * 5)
    for i in (9, 12):                                           # torso
        x, y = p[i]
        d.ellipse((x - r * 3, y - r * 6, x + r * 3, y + r * 6), fill=255)
    d.line([pt(2), pt(9)], fill=255, width=r * 6)
    d.line([pt(5), pt(12)], fill=255, width=r * 6)
    d.line([pt(9), pt(12)], fill=255, width=r * 12)
    d.polygon([pt(2), pt(5), pt(12), pt(9)], fill=255)
    x, y = p[1]                                                 # neck
    d.rectangle((x - r * 7, y - r * 7, x + r * 7, y + r * 7), fill=255)

    painted = np.array(canvas) > 0
    keep = np.isin(parse, HEAD_IDS + LOWER_IDS)
    return painted & ~keep


def iou(a, b):
    union = (a | b).sum()
    return (a & b).sum() / union if union else 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-csv", type=Path, required=True)
    ap.add_argument("--dataset-root", type=Path, required=True)
    ap.add_argument("--save-dir", type=Path)
    ap.add_argument("--n", type=int, help="check only the first N people")
    a = ap.parse_args()

    with a.split_csv.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    seen, people = set(), []
    for r in rows:
        if r["person_id"] not in seen:
            seen.add(r["person_id"])
            people.append(r)
    people = people[: a.n] if a.n else people
    if a.save_dir:
        a.save_dir.mkdir(parents=True, exist_ok=True)

    scores = []
    for r in people:
        root, split = a.dataset_root, r["split"]
        stem = Path(r["person_image"]).stem
        try:
            parse = np.array(Image.open(root / r["parse_image"]))
            mine = agnostic_mask(parse, load_pose(root / r["pose_json"]))
            theirs = np.array(Image.open(root / split / "agnostic-mask" / f"{stem}_mask.png").convert("L")) > 127
        except FileNotFoundError as e:
            print("missing file:", e.filename)
            continue
        if mine is None:
            print(f"{r['person_id']}: shoulder or hip keypoint missing, skipped")
            continue
        scores.append((iou(mine, theirs), r["person_id"]))
        if a.save_dir:
            Image.fromarray(mine.astype(np.uint8) * 255).save(a.save_dir / f"{stem}_mask.png")
    if scores:
        vals = [s for s, _ in scores]
        print(f"{len(scores)} people: IoU with the dataset mask  mean {np.mean(vals):.3f}  "
              f"min {min(vals):.3f}  share above 0.95: {np.mean([v > 0.95 for v in vals]):.0%}")
        for s, pid in sorted(scores)[:5]:
            print(f"  lowest: {pid}  IoU {s:.3f}")


if __name__ == "__main__":
    main()

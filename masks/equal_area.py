#!/usr/bin/env python3
"""Equal-area control for Method B v1 (Group 3).

For each Method B input folder (catvton_input/test_unpaired_b_v1 and test_paired_b_v1) this:
  1. matches every case to its VITON-HD person (symlink target, else the dataset image with identical bytes),
  2. compares the Method B mask with that person's default VITON-HD mask,
  3. makes the equal-area mask: the default mask shrunk evenly from its edge until it has exactly as many
     pixels as the Method B mask (the pixels farthest from the edge are kept; ties are taken from the top of
     the image down, so the cut edge stays continuous). If a Method B mask were larger than the default, the
     default would be grown evenly instead,
  4. writes two CatVTON input folders with the Method B folder's pair list, unchanged and in the same order:
     <inputs-dir>/<name>_baseline (default masks) and <inputs-dir>/<name>_eq_v1 (equal-area masks), plus
     <out-dir>/<name>_areas.csv (one row per case). <name> is the folder name without "_b_v1".
Categories follow the repo's splits: test_unpaired cases 1-50, 51-100, 101-150 and 151-200 are short_to_short,
short_to_long, long_to_short and long_to_long; test_paired cases are "paired".
Erosion depth = distance (pixels, 768x1024) from the mask edge up to which pixels are removed.
Prints EQ OK at the end, or EQ FAILED and exits 1.
"""
import argparse
import csv
import filecmp
import hashlib
import os
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DEPTHS = np.arange(0, 80.5, 0.5)   # candidate single depths (pixels) for the mean-matched summary
BLOCKS = ["short_to_short", "short_to_long", "long_to_short", "long_to_long"]   # 50 test_unpaired cases each
_index = {}


def category(case_id):
    head, _, num = case_id.rpartition("_")
    if head == "test_paired":
        return "paired"
    if head == "test_unpaired" and num.isdigit() and 1 <= int(num) <= 200:
        return BLOCKS[(int(num) - 1) // 50]
    return "unknown"


def load_mask(path):
    return np.array(Image.open(path).convert("L")) > 127


def read_pairs(folder):
    pairs = []
    for line in (folder / "test_pairs_unpaired.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) == 2:
            pairs.append((parts[0], parts[1]))
    return pairs


def person_stem(img, test):
    if not img.is_file():
        return None
    if img.is_symlink():
        stem = Path(os.path.realpath(img)).stem
        ref = test / "image" / f"{stem}.jpg"
        if ref.is_file() and filecmp.cmp(img, ref, shallow=False):
            return stem
    if not _index:   # copied image: find the dataset image with the same bytes
        for p in sorted((test / "image").glob("*.jpg")):
            _index.setdefault(hashlib.md5(p.read_bytes()).hexdigest(), p.stem)
    return _index.get(hashlib.md5(img.read_bytes()).hexdigest())


def equal_area(default, n_target):
    """Default mask shrunk (or grown) evenly from its edge to exactly n_target pixels; returns (mask, depth)."""
    n_default = int(default.sum())
    flat = default.ravel()
    if n_target <= n_default:
        dist = cv2.distanceTransform(default.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE).ravel()
        idx = np.flatnonzero(flat)
        d = dist[idx]
        order = np.lexsort((idx, -d))      # farthest from the edge first; ties from the top down
        out = np.zeros(flat.size, dtype=bool)
        out[idx[order[:n_target]]] = True
        depth = float(d[order[n_target]]) if n_target < n_default else 0.0
    else:
        dist = cv2.distanceTransform((~default).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE).ravel()
        idx = np.flatnonzero(~flat)
        d = dist[idx]
        order = np.lexsort((idx, d))       # nearest outside pixels first; ties from the top down
        out = flat.copy()
        out[idx[order[: n_target - n_default]]] = True
        depth = -float(d[order[n_target - n_default - 1]])
    return out.reshape(default.shape), depth


def kept_by_depth(default):
    dist = cv2.distanceTransform(default.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    d = np.sort(dist[default])
    return d.size - np.searchsorted(d, DEPTHS, side="right")


def link(src, dst):
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(src, dst)


def iou(a, b):
    union = int((a | b).sum())
    return int((a & b).sum()) / union if union else 1.0


def q(values, fmt="{:.3f}"):
    if not values:
        return "n/a"
    return "median " + fmt.format(st.median(values)) + " (min " + fmt.format(min(values)) + ", max " + fmt.format(max(values)) + ")"


def process(folder, name, test, out_dir, inputs_dir):
    pairs = read_pairs(folder)
    records, problems, kept_sum, b_sum = [], [], np.zeros(DEPTHS.size), 0
    masks = {}
    by_cat_kept = defaultdict(lambda: np.zeros(DEPTHS.size))
    by_cat_b = defaultdict(int)
    by_cat_n = defaultdict(int)
    for person_file, cloth_file in pairs:
        case_id = Path(person_file).stem
        stem = person_stem(folder / "test" / "image" / person_file, test)
        b_path = folder / "test" / "agnostic-mask" / f"{case_id}_mask.png"
        if stem is None:
            problems.append(f"{case_id}: person not matched")
            continue
        d_path = test / "agnostic-mask" / f"{stem}_mask.png"
        cloth_ok = (test / "cloth" / cloth_file).is_file() and filecmp.cmp(
            folder / "test" / "cloth" / cloth_file, test / "cloth" / cloth_file, shallow=False)
        if not (b_path.is_file() and d_path.is_file() and cloth_ok):
            problems.append(f"{case_id}: Method B mask, default mask or garment missing or different")
            continue
        default, b = load_mask(d_path), load_mask(b_path)
        if default.shape != b.shape:
            problems.append(f"{case_id}: mask sizes differ {default.shape} vs {b.shape}")
            continue
        n_b = int(b.sum())
        eq, depth = equal_area(default, n_b)
        cat = category(case_id)
        kept = kept_by_depth(default)
        kept_sum += kept
        b_sum += n_b
        by_cat_kept[cat] += kept
        by_cat_b[cat] += n_b
        by_cat_n[cat] += 1
        masks[case_id] = eq
        records.append({
            "case_id": case_id, "person": stem, "garment": cloth_file, "category": cat,
            "area_default": int(default.sum()), "area_b": n_b, "b_ratio": round(n_b / max(int(default.sum()), 1), 4),
            "b_outside_default": int((b & ~default).sum()), "area_eq": int(eq.sum()), "eq_depth_px": round(depth, 2),
            "iou_eq_b": round(iou(eq, b), 4), "_person": person_file})

    if problems or not records:
        print(f"{name}: {len(problems)} problems, for example:")
        for p in problems[:5]:
            print("  " + p)
        return None

    fields = [k for k in records[0] if not k.startswith("_")]
    with (out_dir / f"{name}_areas.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)

    pairs_text = (folder / "test_pairs_unpaired.txt").read_bytes()
    for kind in ("baseline", "eq_v1"):
        dst = inputs_dir / f"{name}_{kind}"
        for sub in ("image", "cloth", "agnostic-mask"):
            (dst / "test" / sub).mkdir(parents=True, exist_ok=True)
        for r in records:
            link(test / "image" / f"{r['person']}.jpg", dst / "test" / "image" / r["_person"])
            link(test / "cloth" / r["garment"], dst / "test" / "cloth" / r["garment"])
            mask_dst = dst / "test" / "agnostic-mask" / f"{r['case_id']}_mask.png"
            if kind == "baseline":
                link(test / "agnostic-mask" / f"{r['person']}_mask.png", mask_dst)
            else:
                if mask_dst.is_symlink() or mask_dst.exists():
                    mask_dst.unlink()
                Image.fromarray(masks[r["case_id"]].astype(np.uint8) * 255).save(mask_dst)
        (dst / "test_pairs_unpaired.txt").write_bytes(pairs_text)

    # Summary
    ratios = [r["b_ratio"] for r in records]
    depths = [r["eq_depth_px"] for r in records]
    matched = sum(r["area_eq"] == r["area_b"] for r in records)
    outside = sum(r["b_outside_default"] > 0 for r in records)
    same = sum(r["area_b"] == r["area_default"] for r in records)
    print(f"{name}: {len(records)} cases; Method B inside the default mask in {len(records) - outside}/{len(records)}; "
          f"identical area to default in {same}; equal-area mask = Method B area in {matched}/{len(records)}")
    print(f"  B area / default: mean {sum(ratios) / len(ratios):.3f}, {q(ratios)}")
    print(f"  erosion depth px: {q(depths, '{:.1f}')}; IoU(equal-area, B): {q([r['iou_eq_b'] for r in records])}")
    one = DEPTHS[int(np.argmax(kept_sum <= b_sum))] if (kept_sum <= b_sum).any() else float("nan")
    print(f"  one depth for all cases that matches the mean area: {one:.1f} px")
    for cat in sorted(by_cat_n):
        sub = [r for r in records if r["category"] == cat]
        k = by_cat_kept[cat] <= by_cat_b[cat]
        one_cat = DEPTHS[int(np.argmax(k))] if k.any() else float("nan")
        print(f"  {cat}: n={len(sub)}, B/default {q([r['b_ratio'] for r in sub], '{:.2f}')}, "
              f"depth {q([r['eq_depth_px'] for r in sub], '{:.1f}')} px, one depth {one_cat:.1f} px")
    return len(records)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", type=Path, nargs="+", help="Method B input folders, e.g. catvton_input/test_unpaired_b_v1")
    ap.add_argument("--dataset-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--inputs-dir", type=Path, required=True)
    a = ap.parse_args()

    test = a.dataset_root.absolute() / "test"
    a.out_dir.mkdir(parents=True, exist_ok=True)
    done, failed = [], []
    for folder in a.folders:
        name = folder.name[:-len("_b_v1")] if folder.name.endswith("_b_v1") else folder.name
        if not (folder / "test_pairs_unpaired.txt").is_file():
            print(f"{folder}: no test_pairs_unpaired.txt")
            failed.append(name)
            continue
        n = process(folder.absolute(), name, test, a.out_dir, a.inputs_dir)
        (done if n else failed).append(f"{name} {n}" if n else name)
    listed = []
    for f in a.folders:
        here = f.absolute().parent
        for d in (here, here.parent / "catvton_output", a.inputs_dir.absolute()):
            if d.is_dir() and d not in listed:
                listed.append(d)
    for d in listed:
        print(f"in {d}: " + " ".join(sorted(x.name for x in d.iterdir())))
    if failed:
        print("EQ FAILED: " + ", ".join(failed))
        sys.exit(1)
    print("EQ OK: " + ", ".join(done) + f" cases; folders in {a.inputs_dir}")


if __name__ == "__main__":
    main()

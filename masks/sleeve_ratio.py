#!/usr/bin/env python3
"""Sleeve-to-arm ratio from VITON-HD parsing maps and OpenPose keypoints.

For each arm, the sleeve end is estimated as the point where the visible bare
arm (parse label 14 = left arm, 15 = right arm) begins along the
shoulder -> elbow -> wrist line. The ratio is that distance divided by the
shoulder-to-wrist length along the same line. Short is ratio <= 0.5, long is above.

Single image:
    python sleeve_ratio.py --parse 01650_00.png --keypoints 01650_00_keypoints.json --debug-dir debug

Whole dataset (uses parse_image and pose_json columns of dataset_inventory.csv):
    python sleeve_ratio.py --inventory annotations/dataset_inventory.csv \
        --dataset-root /path/to/viton_hd --output annotations/sleeve_ratios.csv --debug-dir debug --debug-count 20

Garment cross-check: pass --garment-labels (a CSV with sample_id and cloth_sleeve columns, e.g.
garment_annotations.csv, or a zero-shot model's output in the same format) and any image whose ratio
class disagrees with its garment's class gets the flag garment_conflict, for hand review. Medium and
unclear garment labels are not used for the check. In single-image mode use --garment-label.

All thresholds below are starting values to tune after looking at the debug images.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# BODY_25 keypoint indices. OpenPose "right"/"left" are the person's right/left,
# so the person's right arm is on the left side of the image.
ARMS = {
    "right": {"shoulder": 2, "elbow": 3, "wrist": 4, "label": 15},
    "left": {"shoulder": 5, "elbow": 6, "wrist": 7, "label": 14},
}

MIN_CONF = 0.3        # minimum keypoint confidence for shoulder, elbow, wrist
BAND = 0.25           # keep arm pixels within BAND * arm length of the arm line
PERCENTILE = 5        # sleeve end = this percentile of arm pixel positions (ignores stray pixels)
MIN_PIXELS = 50       # fewer visible arm pixels than this counts as no visible arm
THRESHOLD = 0.5       # short if ratio <= THRESHOLD
NEAR_MARGIN = 0.1     # |ratio - THRESHOLD| <= NEAR_MARGIN is low confidence
ARMS_DISAGREE = 0.15  # |left - right| above this is flagged
SLEEVELESS_BELOW = 0.1


def garment_class(label):
    """Map a garment sleeve label to short/long; medium and unclear give None (no check)."""
    label = (label or "").strip().lower()
    if label in ("sleeveless", "short"):
        return "short"
    return "long" if label == "long" else None


def add_conflict(res, garment):
    if garment_class(garment) and res["label"] and garment_class(garment) != res["label"]:
        res["flags"].append("garment_conflict")


def load_keypoints(path):
    data = json.loads(Path(path).read_text())
    flat = data["people"][0]["pose_keypoints_2d"]
    if len(flat) != 75:
        raise ValueError(f"{path}: expected 25 keypoints (75 numbers), got {len(flat)}")
    return np.array(flat, dtype=float).reshape(25, 3)


def load_parse(path):
    img = Image.open(path)
    if img.mode not in ("P", "L"):
        raise ValueError(f"{path}: expected a palette or grayscale parse map, got {img.mode}")
    return np.array(img), img


def project(points, polyline):
    """For each point, return (arc length along the polyline, distance to it)."""
    seg_len = np.linalg.norm(np.diff(polyline, axis=0), axis=1)
    offsets = np.concatenate([[0.0], np.cumsum(seg_len)[:-1]])
    best_s = np.zeros(len(points))
    best_d = np.full(len(points), np.inf)
    for i in range(len(seg_len)):
        a, b = polyline[i], polyline[i + 1]
        ab = b - a
        t = np.clip(((points - a) @ ab) / (ab @ ab), 0.0, 1.0)
        q = a + t[:, None] * ab
        d = np.linalg.norm(points - q, axis=1)
        better = d < best_d
        best_d[better] = d[better]
        best_s[better] = offsets[i] + t[better] * seg_len[i]
    return best_s, best_d


def arm_ratio(parse, kp, arm):
    cfg = ARMS[arm]
    idx = [cfg["shoulder"], cfg["elbow"], cfg["wrist"]]
    pts, conf = kp[idx, :2], kp[idx, 2]
    out = {"ratio": np.nan, "status": "ok", "polyline": pts, "length": 0.0}
    if (conf < MIN_CONF).any() or (pts == 0).all(axis=1).any():
        out["status"] = "missing_keypoint"
        return out
    length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    out["length"] = length
    ys, xs = np.nonzero(parse == cfg["label"])
    if len(xs) < MIN_PIXELS:
        out["status"] = "no_visible_arm"
        return out
    s, d = project(np.stack([xs, ys], axis=1).astype(float), pts)
    keep = d <= BAND * length
    if keep.sum() < MIN_PIXELS:
        out["status"] = "no_visible_arm"
        return out
    out["ratio"] = float(np.percentile(s[keep], PERCENTILE) / length)
    return out


def sample_ratio(parse, kp):
    arms = {a: arm_ratio(parse, kp, a) for a in ARMS}
    valid = [r["ratio"] for r in arms.values() if not np.isnan(r["ratio"])]
    flags = [f"{a}_{r['status']}" for a, r in arms.items() if r["status"] != "ok"]
    ratio = float(np.mean(valid)) if valid else np.nan
    if len(valid) == 2 and abs(valid[0] - valid[1]) > ARMS_DISAGREE:
        flags.append("arms_disagree")
    if valid and abs(ratio - THRESHOLD) <= NEAR_MARGIN:
        flags.append("near_threshold")
    if valid and ratio < SLEEVELESS_BELOW:
        flags.append("sleeveless")
    label = "" if not valid else ("short" if ratio <= THRESHOLD else "long")
    return {"arms": arms, "ratio": ratio, "label": label, "flags": flags}


def point_at(polyline, s):
    seg_len = np.linalg.norm(np.diff(polyline, axis=0), axis=1)
    for i, n in enumerate(seg_len):
        if s <= n or i == len(seg_len) - 1:
            return polyline[i] + (polyline[i + 1] - polyline[i]) * min(s / n, 1.0)
        s -= n


def save_debug(img, result, path):
    canvas = img.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for arm, r in result["arms"].items():
        pl = r["polyline"]
        draw.line([tuple(p) for p in pl], fill=(255, 255, 255), width=4)
        if not np.isnan(r["ratio"]):
            x, y = point_at(pl, min(r["ratio"], 1.0) * r["length"])
            draw.ellipse([x - 9, y - 9, x + 9, y + 9], outline=(255, 255, 0), width=4)
            draw.text((x + 12, y - 6), f"{arm} {r['ratio']:.2f}", fill=(255, 255, 0))
    draw.text((10, 10), f"{result['label']} {result['ratio']:.2f} {','.join(result['flags'])}", fill=(255, 255, 255))
    canvas.save(path)


def describe(r):
    return f"{r['label'] or 'n/a'}  ratio={r['ratio']:.2f}  " + "  ".join(
        f"{a}={v['ratio']:.2f}({v['status']})" for a, v in r["arms"].items()
    ) + (f"  flags={r['flags']}" if r["flags"] else "")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parse", type=Path)
    p.add_argument("--keypoints", type=Path)
    p.add_argument("--inventory", type=Path)
    p.add_argument("--dataset-root", type=Path)
    p.add_argument("--output", type=Path, default=Path("sleeve_ratios.csv"))
    p.add_argument("--debug-dir", type=Path)
    p.add_argument("--debug-count", type=int, default=20)
    p.add_argument("--limit", type=int, help="process only the first N inventory rows")
    p.add_argument("--garment-labels", type=Path, help="CSV with sample_id and cloth_sleeve columns for the garment cross-check")
    p.add_argument("--garment-label", help="single-image mode: the garment's sleeve label (sleeveless, short, medium, long)")
    p.add_argument("--ids-csv", type=Path, help="process only sample_ids listed in this CSV (e.g. garment_annotations.csv)")
    a = p.parse_args()
    if a.debug_dir:
        a.debug_dir.mkdir(parents=True, exist_ok=True)

    if a.parse and a.keypoints:
        parse, img = load_parse(a.parse)
        res = sample_ratio(parse, load_keypoints(a.keypoints))
        add_conflict(res, a.garment_label)
        print(describe(res))
        if a.debug_dir:
            save_debug(img, res, a.debug_dir / (a.parse.stem + "_debug.png"))
        return

    if not (a.inventory and a.dataset_root):
        p.error("give --parse and --keypoints, or --inventory and --dataset-root")
    with a.inventory.open(newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["valid"] == "1"]
    if a.ids_csv:
        with a.ids_csv.open(newline="", encoding="utf-8-sig") as f:
            wanted = {r["sample_id"] for r in csv.DictReader(f)}
        rows = [r for r in rows if r["sample_id"] in wanted]
    if a.limit:
        rows = rows[: a.limit]
    garments = {}
    if a.garment_labels:
        with a.garment_labels.open(newline="", encoding="utf-8-sig") as f:
            garments = {r["sample_id"]: r["cloth_sleeve"] for r in csv.DictReader(f)}
    missing = 0
    fields = ["sample_id", "split", "ratio", "label", "ratio_left", "ratio_right", "garment_label", "flags"]
    with a.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, r in enumerate(rows):
            try:
                parse, img = load_parse(a.dataset_root / r["parse_image"])
                res = sample_ratio(parse, load_keypoints(a.dataset_root / r["pose_json"]))
            except (FileNotFoundError, ValueError, KeyError, IndexError) as e:
                missing += 1
                flag = "missing_file" if isinstance(e, FileNotFoundError) else "unreadable_file"
                w.writerow({"sample_id": r["sample_id"], "split": r["split"], "ratio": "", "label": "",
                            "ratio_left": "", "ratio_right": "", "garment_label": garments.get(r["sample_id"], ""),
                            "flags": flag})
                continue
            add_conflict(res, garments.get(r["sample_id"]))
            w.writerow({
                "sample_id": r["sample_id"], "split": r["split"],
                "ratio": "" if np.isnan(res["ratio"]) else f"{res['ratio']:.3f}",
                "label": res["label"],
                "ratio_left": f"{res['arms']['left']['ratio']:.3f}",
                "ratio_right": f"{res['arms']['right']['ratio']:.3f}",
                "garment_label": garments.get(r["sample_id"], ""),
                "flags": ";".join(res["flags"]),
            })
            if a.debug_dir and i < a.debug_count:
                save_debug(img, res, a.debug_dir / f"{r['sample_id']}_debug.png")
            if (i + 1) % 1000 == 0:
                print(f"{i + 1}/{len(rows)}")
    print(f"Wrote {a.output}: {len(rows)} rows, {missing} skipped (missing or unreadable files)")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""Method B v0: a target-aware version of VITON-HD's default (agnostic) mask.

It starts from the dataset's own mask and only removes pixels, so every difference from the baseline
is an intended edit. The result keeps the default mask inside the torso zone (so a longer or looser
target garment still has room) and, outside it, keeps only:
  * the source garment region (parse labels 5, 6, 7) and the neck skin (label 10), so the old
    garment is fully inside the mask, and
  * an arm band along each shoulder-elbow-wrist line, cut at the larger of the source sleeve end and
    the target sleeve end, so forearm skin and hands are protected when the sleeves are short.
The wide margin of the default mask around the arms and into the background is removed.

Hand protection (--protect-hands, off by default, an ablation): for each usable arm, arm-label pixels
(parse 14/15, which include the hand) lying more than --hand-gap x shoulder-to-wrist length beyond the
wrist keypoint, measured along the elbow-to-wrist direction, are removed from the mask. Garment pixels
are never removed, so a sleeve that covers the hand stays inside the mask. Arms on a fallback side and
fallback pairs are left unchanged.

Fallback (see the report's Method section): if an arm's shoulder, elbow or wrist keypoint is unusable,
that arm's side keeps the default mask and the pair is logged as ok_one_arm_fallback. If both arms, or
the shoulder or hip points, are unusable, the whole pair uses the default mask (fallback_*).

    python method_b.py --split-csv splits/dev_unpaired.csv --dataset-root /scratch/li.b2/viton_hd \
        --output-dir ~/group3/method_b_masks

Masks are saved as <case_id>_mask.png (they depend on the target, so they are per case). Use them
with make_catvton_inputs.py --mask-dir and view them with view_masks.py --by-case.
Version 1 (frozen 2026-12-06 on the dev split, see experiments/dev_v1_sweep): margin 30 px, everything else as in
version 0. Version 0 used --margin 15 and is reproduced with that flag.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import sleeve_ratio as sr

T_SHORT = 0.40       # sleeve end (fraction of shoulder-to-wrist length) for a short target
T_LONG = 1.00        # long target: to the wrist
BAND = 0.14          # arm band half-width as a fraction of shoulder-to-wrist length
MARGIN = 30          # pixels of dilation around the garment and arm band (v1; v0 used 15)
SOURCE_IDS = [5, 6, 7]   # upper clothes, dress, coat
NECK_ID = 10
HAND_GAP = 0.05      # --protect-hands: keep this fraction of shoulder-to-wrist length past the wrist
TARGET_END = {"short": T_SHORT, "long": T_LONG}


def dilate(mask, px):
    """Square dilation by px pixels (repeated 3x3 max filter)."""
    img = Image.fromarray(mask.astype(np.uint8) * 255)
    for _ in range(int(px)):
        img = img.filter(ImageFilter.MaxFilter(3))
    return np.array(img) > 0


def cut_polyline(pts, frac):
    """The shoulder-elbow-wrist line cut at frac of its length."""
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    target = min(max(frac, 0.0), 1.0) * seg.sum()
    out, used = [pts[0]], 0.0
    for i, n in enumerate(seg):
        if used + n >= target:
            t = (target - used) / n if n > 0 else 0.0
            out.append(pts[i] + (pts[i + 1] - pts[i]) * t)
            return np.array(out)
        out.append(pts[i + 1])
        used += n
    return np.array(out)


def band(shape, line, half_width):
    h, w = shape
    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)
    pts = [tuple(p) for p in line]
    d.line(pts, fill=255, width=max(int(2 * half_width), 1))
    for x, y in pts:
        d.ellipse((x - half_width, y - half_width, x + half_width, y + half_width), fill=255)
    return np.array(img) > 0


def hand_region(parse, kp, arm, gap_frac):
    """Arm-label pixels more than gap_frac x arm length beyond the wrist, along elbow-to-wrist."""
    cfg = sr.ARMS[arm]
    elbow, wrist = kp[cfg["elbow"], :2], kp[cfg["wrist"], :2]
    forearm = wrist - elbow
    n = np.linalg.norm(forearm)
    if n == 0:
        return np.zeros(parse.shape, dtype=bool)
    length = np.linalg.norm(kp[cfg["shoulder"], :2] - elbow) + n
    ys, xs = np.mgrid[: parse.shape[0], : parse.shape[1]]
    beyond = ((xs - wrist[0]) * forearm[0] + (ys - wrist[1]) * forearm[1]) / n
    return (parse == cfg["label"]) & (beyond > gap_frac * length)


def method_b_mask(default, parse, kp, source_class, target_class, t_short=T_SHORT, t_long=T_LONG,
                  band_frac=BAND, margin=MARGIN, protect_hands=False, hand_gap=HAND_GAP):
    """Return (mask, info). mask is the default mask unchanged when status starts with 'fallback'."""
    info = {"status": "ok", "src_left": "", "src_right": "", "end_left": "", "end_right": "",
            "hand_px_left": "", "hand_px_right": ""}
    default = default.astype(bool)
    # Hand labels in the paired splits use sleeveless/short/medium/long; sleeveless counts as short
    # (project class rule). Medium has no target end and falls back to the default mask.
    source_class = "short" if source_class == "sleeveless" else source_class
    target_class = "short" if target_class == "sleeveless" else target_class
    target_end = {"short": t_short, "long": t_long}.get(target_class)
    if target_end is None:
        info["status"] = "fallback_unsupported_target"
        return default, info
    arms = {a: sr.arm_ratio(parse, kp, a) for a in ("left", "right")}
    usable = {n: r for n, r in arms.items() if r["status"] != "missing_keypoint"}
    if not usable:
        info["status"] = "fallback_missing_arm_keypoint"
        return default, info
    if any((kp[i] == 0).all() for i in (2, 5, 9, 12)):
        info["status"] = "fallback_missing_torso_keypoint"
        return default, info

    h, w = parse.shape
    keep = np.isin(parse, SOURCE_IDS + [NECK_ID])
    for name, r in usable.items():
        src = r["ratio"]
        if np.isnan(src):                      # no visible bare arm: fall back on the hand label
            src = t_long if source_class == "long" else t_short
        src = min(float(src), 1.0)
        end = max(src, target_end)
        info[f"src_{name}"], info[f"end_{name}"] = f"{src:.2f}", f"{end:.2f}"
        keep |= band((h, w), cut_polyline(r["polyline"], end), band_frac * r["length"])

    zone = Image.new("L", (w, h), 0)           # torso zone: shoulders to hips
    ImageDraw.Draw(zone).polygon([tuple(kp[i, :2]) for i in (2, 5, 12, 9)], fill=255)
    torso = dilate(np.array(zone) > 0, margin)

    mask = default & (dilate(keep, margin) | torso)
    missing_arms = [n for n in arms if n not in usable]
    if missing_arms:                            # keep the default mask on the side of an unusable arm
        cx = kp[[2, 5, 9, 12], 0].mean()
        cols = np.arange(w)[None, :]
        for n in missing_arms:                  # the person's left arm is on the image's right
            side = (cols > cx) if n == "left" else (cols < cx)
            mask |= default & np.broadcast_to(side, default.shape)
        info["status"] = "ok_one_arm_fallback:" + ",".join(missing_arms)
    if protect_hands:
        for name in usable:
            hand = mask & hand_region(parse, kp, name, hand_gap)
            info[f"hand_px_{name}"] = int(hand.sum())
            mask &= ~hand
    return mask, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-csv", type=Path, required=True)
    ap.add_argument("--dataset-root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--t-short", type=float, default=T_SHORT)
    ap.add_argument("--t-long", type=float, default=T_LONG)
    ap.add_argument("--band", type=float, default=BAND)
    ap.add_argument("--margin", type=int, default=MARGIN)
    ap.add_argument("--protect-hands", action="store_true", help="remove hand pixels beyond the wrist (ablation)")
    ap.add_argument("--hand-gap", type=float, default=HAND_GAP,
                    help="with --protect-hands: fraction of shoulder-to-wrist length kept past the wrist")
    ap.add_argument("--n", type=int, help="process only the first N cases")
    a = ap.parse_args()

    out = a.output_dir.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    with a.split_csv.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if a.n:
        rows = rows[: a.n]
    fields = ["case_id", "person_id", "source_sleeve", "target_sleeve", "status", "area_default", "area_method_b",
              "area_ratio", "src_left", "src_right", "end_left", "end_right", "hand_px_left", "hand_px_right"]
    done, fallbacks, partial = 0, 0, 0
    with (out / "method_b_log.csv").open("w", newline="") as logf:
        w = csv.DictWriter(logf, fieldnames=fields)
        w.writeheader()
        for r in rows:
            root, stem = a.dataset_root, Path(r["person_image"]).stem
            try:
                parse = np.array(Image.open(root / r["parse_image"]))
                kp = sr.load_keypoints(root / r["pose_json"])
                default = np.array(Image.open(root / r["split"] / "agnostic-mask" / f"{stem}_mask.png").convert("L")) > 127
            except (FileNotFoundError, ValueError, KeyError, IndexError) as e:
                print(f"{r['case_id']}: skipped ({type(e).__name__})")
                continue
            mask, info = method_b_mask(default, parse, kp, r["source_sleeve"], r["target_sleeve"],
                                       a.t_short, a.t_long, a.band, a.margin, a.protect_hands, a.hand_gap)
            Image.fromarray(mask.astype(np.uint8) * 255).save(out / f"{r['case_id']}_mask.png")
            done += 1
            fallbacks += info["status"].startswith("fallback")
            partial += info["status"].startswith("ok_one_arm")
            w.writerow({"case_id": r["case_id"], "person_id": r["person_id"], "source_sleeve": r["source_sleeve"],
                        "target_sleeve": r["target_sleeve"], "status": info["status"],
                        "area_default": int(default.sum()), "area_method_b": int(mask.sum()),
                        "area_ratio": f"{mask.sum() / max(default.sum(), 1):.2f}",
                        **{k: info[k] for k in fields[8:]}})
    print(f"Wrote {done} masks to {out}; {fallbacks} fell back entirely to the default mask, "
          f"{partial} used the default on one side. Log: {out / 'method_b_log.csv'}")


if __name__ == "__main__":
    main()

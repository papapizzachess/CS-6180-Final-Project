"""Side-by-side sheets for Group 3's CatVTON A/B dev runs.

Each row is one case: the person photo (input), the target garment, the A mask over the person,
the A result, the B mask over the person and the B result. A = VITON-HD's default mask (dev_baseline),
B = Method B (dev_method_b). Masks are shown as a magenta tint: the tinted area is what CatVTON redraws.
One JPEG per 10 cases goes to <group>/catvton_output/ab_sheets.

Usage: python ab_sheet.py [--rows 10] [--group <group folder>] [--out <folder>]
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

GROUP = Path("/courses/CS6180.202710/shared/final_proj/group3")
TW, TH, GAP, HEAD = 192, 256, 4, 64
COLS = ["Person (input)", "Target garment", "A mask (default)", "A result", "B mask (Method B)", "B result"]
DEV_CATEGORIES = {1: "short -> short", 11: "short -> long", 21: "long -> short", 31: "long -> long"}
RS = getattr(Image, "Resampling", Image)
TINT = np.array([230.0, 0.0, 160.0])


def find_root(group, name):
    for base in (group / "catvton_input" / name, group / "catvton" / "inputs" / name):
        if (base / "test_pairs_unpaired.txt").is_file():
            return base
        hits = sorted(base.rglob("test_pairs_unpaired.txt")) if base.is_dir() else []
        if hits:
            return hits[0].parent
    raise SystemExit("No test_pairs_unpaired.txt found for " + name)


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()


def tile(path, mask_path=None):
    try:
        img = Image.open(path).convert("RGB").resize((TW, TH), RS.LANCZOS)
        if mask_path is not None:
            m = Image.open(mask_path).convert("L").resize((TW, TH), RS.NEAREST)
            a = np.asarray(img).astype(np.float32)
            on = (np.asarray(m) > 127)[..., None]
            img = Image.fromarray(np.where(on, 0.45 * a + 0.55 * TINT, a).astype(np.uint8))
        return img
    except OSError:
        img = Image.new("RGB", (TW, TH), (210, 210, 210))
        ImageDraw.Draw(img).text((10, TH // 2), "missing", fill="black", font=font(16))
        return img


def mask_pixels(path):
    return np.asarray(Image.open(path).convert("L")) > 127


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, default=10, help="cases per sheet")
    ap.add_argument("--group", type=Path, default=GROUP)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or a.group / "catvton_output" / "ab_sheets"
    ra, rb = find_root(a.group, "dev_baseline"), find_root(a.group, "dev_method_b")
    res = [a.group / "catvton_output" / n / "vitonhd-512" / "unpaired" for n in ("dev_baseline", "dev_method_b")]
    lines = (ra / "test_pairs_unpaired.txt").read_text().splitlines()
    pairs = [line.split()[:2] for line in lines if len(line.split()) >= 2]
    out.mkdir(parents=True, exist_ok=True)
    width = len(COLS) * (TW + GAP) + GAP
    f_title, f_col, f_id = font(20), font(14), font(13)
    same, ratios, names = 0, [], []
    for start in range(0, len(pairs), a.rows):
        chunk = pairs[start:start + a.rows]
        first, last = start + 1, start + len(chunk)
        sheet = Image.new("RGB", (width, HEAD + len(chunk) * (TH + GAP) + GAP), "white")
        d = ImageDraw.Draw(sheet)
        title = "Cases %d-%d" % (first, last)
        if chunk[0][0].startswith("dev_unpaired_") and first in DEV_CATEGORIES and last == first + 9:
            title += "    person's sleeve -> target sleeve: " + DEV_CATEGORIES[first]
        d.text((GAP + 2, 8), title, fill="black", font=f_title)
        for j, c in enumerate(COLS):
            d.text((GAP + j * (TW + GAP) + 4, 40), c, fill="black", font=f_col)
        for i, (person, cloth) in enumerate(chunk):
            case = Path(person).stem
            y = HEAD + i * (TH + GAP)
            ma, mb = (r / "test" / "agnostic-mask" / (case + "_mask.png") for r in (ra, rb))
            tiles = [tile(ra / "test" / "image" / person), tile(ra / "test" / "cloth" / cloth),
                     tile(ra / "test" / "image" / person, ma), tile(res[0] / person),
                     tile(rb / "test" / "image" / person, mb), tile(res[1] / person)]
            for j, t in enumerate(tiles):
                sheet.paste(t, (GAP + j * (TW + GAP), y))
            d.rectangle([GAP, y, GAP + 140, y + 18], fill="white")
            d.text((GAP + 3, y + 2), case, fill="black", font=f_id)
            try:
                x, z = mask_pixels(ma), mask_pixels(mb)
                same += int(np.array_equal(x, z))
                if x.sum():
                    ratios.append(z.sum() / x.sum())
            except OSError:
                pass
        name = "ab_sheet_%02d-%02d.jpg" % (first, last)
        sheet.save(out / name, quality=88)
        names.append(name)
    mean = 100.0 * sum(ratios) / len(ratios) if ratios else float("nan")
    print("A input:", ra)
    print("B input:", rb)
    print("SHEETS OK: %d sheets in %s (%s); masks differ in %d/%d cases; the B mask covers %.0f%% of the A mask's area on average"
          % (len(names), out, ", ".join(names), len(pairs) - same, len(pairs), mean))


if __name__ == "__main__":
    main()

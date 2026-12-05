#!/usr/bin/env python3
"""Overlay masks on person images and save one contact sheet.

By default it shows the dataset's own masks (<split>/agnostic-mask/<id>_mask.png), which is what
the baseline run reads. Pass --compare-mask-dir to show a second set next to it, for example
Method B output saved as <id>_mask.png. Each person appears once, even if they are in several cases.

    python view_masks.py --split-csv splits/dev_unpaired.csv --dataset-root /scratch/li.b2/viton_hd \
        --n 12 --output ~/group3/dev_masks.png
"""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw

TILE_W = 256
COLUMNS = 4


def overlay(person, mask, tint=(255, 40, 40), alpha=0.5):
    person = person.convert("RGB")
    mask = mask.convert("L").resize(person.size, Image.NEAREST).point(lambda v: 255 if v > 127 else 0)
    red = Image.new("RGB", person.size, tint)
    blended = Image.blend(person, red, alpha)
    return Image.composite(blended, person, mask)


def tile(img, text):
    h = round(img.height * TILE_W / img.width)
    t = Image.new("RGB", (TILE_W, h + 18), (255, 255, 255))
    t.paste(img.resize((TILE_W, h)), (0, 18))
    ImageDraw.Draw(t).text((4, 3), text, fill=(0, 0, 0))
    return t


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-csv", type=Path, required=True)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--mask-dir", type=Path, help="folder of <id>_mask.png (default: <split>/agnostic-mask in the dataset)")
    p.add_argument("--compare-mask-dir", type=Path, help="second mask folder shown next to the first")
    p.add_argument("--by-case", action="store_true",
                   help="one entry per case instead of per person; --mask-dir and the compare folder are read as "
                        "<case_id>_mask.png (Method B)")
    p.add_argument("--category", help="only cases of this category, e.g. long_to_long")
    p.add_argument("--n", type=int, default=12, help="number of people")
    p.add_argument("--output", type=Path, default=Path("masks.png"))
    a = p.parse_args()

    with a.split_csv.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if a.category:
        rows = [r for r in rows if r["category"] == a.category]
    seen, people = set(), []
    for r in rows:
        if a.by_case or r["person_id"] not in seen:
            seen.add(r["person_id"])
            people.append(r)
    people = people[: a.n]

    tiles, missing = [], []
    for r in people:
        person_path = a.dataset_root / r["person_image"]
        stem = Path(r["person_image"]).stem
        sources = [("mask-dir", a.mask_dir) if a.mask_dir else ("dataset", a.dataset_root / r["split"] / "agnostic-mask")]
        if a.compare_mask_dir:
            sources.append(("compare", a.compare_mask_dir))
        for name, folder in sources:
            by_case = a.by_case and name != "dataset"   # the dataset's own masks are per person
            mask_path = Path(folder) / f"{r['case_id'] if by_case else stem}_mask.png"
            if not person_path.is_file() or not mask_path.is_file():
                missing.append(str(mask_path if person_path.is_file() else person_path))
                continue
            target = f"->{r['target_sleeve']}" if a.by_case else ""
            label = f"{r['person_id']} {r['source_sleeve']}{target} [{name}]"
            tiles.append(tile(overlay(Image.open(person_path), Image.open(mask_path)), label))

    if not tiles:
        raise SystemExit("No tiles made. Missing: " + "; ".join(missing[:5]))
    cols = COLUMNS
    rows_n = (len(tiles) + cols - 1) // cols
    th = max(t.height for t in tiles)
    sheet = Image.new("RGB", (cols * TILE_W, rows_n * th), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * TILE_W, (i // cols) * th))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.output)
    print(f"Saved {a.output}: {len(tiles)} tiles for {len(people)} people; {len(missing)} files missing")
    for m in missing[:5]:
        print("  missing:", m)


if __name__ == "__main__":
    main()

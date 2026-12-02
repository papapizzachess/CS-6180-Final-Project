#!/usr/bin/env python3
"""Build a CatVTON input folder from a split CSV (for example splits/dev_unpaired.csv).

CatVTON's inference.py reads <root>/test_pairs_unpaired.txt and <root>/test/{image,cloth,agnostic-mask}.
It saves each output under the person's file name, so a person who appears in two cases would be
overwritten or skipped. This script therefore names every case's person image and mask after the
case_id, e.g. dev_unpaired_0001.jpg, and writes one line per case: "<case_id>.jpg <target cloth file>".

    python make_catvton_inputs.py --split-csv splits/dev_unpaired.csv \
        --dataset-root /scratch/li.b2/viton_hd --output-root ~/group3/catvton_in/dev_unpaired

Masks: by default each person's dataset mask (<split>/agnostic-mask/<id>_mask.png) is used. To run
another mask (for example Method B), pass --mask-dir with one <case_id>_mask.png per case.

Then run CatVTON with --data_root_path pointing at the output root (add --eval_pair only for paired runs).
Files are symlinked by default; use --copy to copy them (needed if the folder will be moved).
"""
import argparse
import csv
import os
import shutil
from pathlib import Path


def put(src, dst, copy):
    src, dst = Path(src).resolve(), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    if copy:
        shutil.copyfile(src, dst)
    else:
        os.symlink(src, dst)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-csv", type=Path, required=True)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--mask-dir", type=Path, help="folder of <case_id>_mask.png; default is the dataset's masks")
    p.add_argument("--copy", action="store_true", help="copy files instead of symlinking")
    a = p.parse_args()

    with a.split_csv.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    root = a.dataset_root
    out = a.output_root.expanduser()
    lines, missing = [], []
    for r in rows:
        case = r["case_id"]
        person = root / r["person_image"]
        cloth = root / r["target_cloth"]
        stem = Path(r["person_image"]).stem
        mask = (a.mask_dir / f"{case}_mask.png") if a.mask_dir else root / r["split"] / "agnostic-mask" / f"{stem}_mask.png"
        gone = [str(x) for x in (person, cloth, mask) if not x.is_file()]
        if gone:
            missing.extend(gone)
            continue
        put(person, out / "test" / "image" / f"{case}.jpg", a.copy)
        put(cloth, out / "test" / "cloth" / cloth.name, a.copy)
        put(mask, out / "test" / "agnostic-mask" / f"{case}_mask.png", a.copy)
        lines.append(f"{case}.jpg {cloth.name}")
    (out / "test_pairs_unpaired.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    print(f"Wrote {out}: {len(lines)} of {len(rows)} cases ready, {len(set(missing))} missing files")
    for m in sorted(set(missing))[:5]:
        print("  missing:", m)


if __name__ == "__main__":
    main()

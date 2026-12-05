import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from evaluation.metrics.preservation import (
    create_preservation_mask
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--split-csv", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int, default=3)

    args = parser.parse_args()

    root = Path(args.dataset_root)
    output = Path(args.output_dir)

    output.mkdir(parents=True, exist_ok=True)

    with open(args.split_csv) as f:
        rows = list(csv.DictReader(f))

    counts = {}
    width, height = 384, 512

    for row in rows:
        category = row["category"]

        if counts.get(category, 0) >= args.limit:
            continue

        with Image.open(root / row["person_image"]) as img:
            person = img.convert("RGB").resize(
                (width, height),
                Image.Resampling.BICUBIC
            )

        mask = create_preservation_mask(
            root / row["parse_image"],
            size=(width, height)
        )

        binary = Image.fromarray(
            mask.astype(np.uint8) * 255
        ).convert("RGB")

        array = np.asarray(person).copy()

        array[mask] = (
            0.55 * array[mask] +
            0.45 * np.array([0, 255, 0])
        ).astype(np.uint8)

        overlay = Image.fromarray(array)

        canvas = Image.new(
            "RGB",
            (width * 3, height + 45),
            "white"
        )

        draw = ImageDraw.Draw(canvas)

        for index, (label, image) in enumerate([
            ("Original person", person),
            ("Preservation mask", binary),
            ("Preservation overlay", overlay)
        ]):
            x = index * width
            canvas.paste(image, (x, 45))
            draw.text(
                (x + 10, 8), label, fill="black"
            )

        draw.text(
            (10, 25),
            f"{row['case_id']} | {category} | "
            f"coverage={mask.mean():.3f}",
            fill="black"
        )

        canvas.save(
            output / f"{row['case_id']}.png"
        )

        counts[category] = counts.get(category, 0) + 1

        print(row["case_id"], category)

    print("Saved visualizations:", sum(counts.values()))


if __name__ == "__main__":
    main()

import argparse
import csv
import random
from pathlib import Path

from PIL import Image


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-csv", required=True)
    parser.add_argument(
        "--method-dir", action="append", required=True
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.output_dir)

    if root.exists():
        raise FileExistsError(
            f"Output already exists: {root}"
        )

    with open(args.split_csv) as f:
        manifest = list(csv.DictReader(f))

    tasks = []

    for specification in args.method_dir:
        method, directory = specification.split("=", 1)
        directory = Path(directory)

        for row in manifest:
            case_id = row["case_id"]
            source = directory / f"{case_id}.jpg"

            if not source.is_file():
                raise FileNotFoundError(source)

            tasks.append({
                "case_id": case_id,
                "method": method,
                "person_id": row["person_id"],
                "category": row["category"],
                "target_sleeve": row["target_sleeve"],
                "source": source
            })

    random.Random(args.seed).shuffle(tasks)

    packet = root / "packet"
    images = packet / "images"
    private = root / "private"

    images.mkdir(parents=True)
    private.mkdir(mode=0o700)

    ratings = []
    key = []

    for i, task in enumerate(tasks, start=1):
        anonymous_id = f"image_{i:03d}"

        with Image.open(task["source"]) as image:
            rgb = image.convert("RGB")
            clean = Image.new("RGB", rgb.size)
            clean.paste(rgb)
            clean.save(
                images / f"{anonymous_id}.png"
            )

        ratings.append({
            "anonymous_id": anonymous_id,
            "human_left": "",
            "human_right": "",
            "notes": ""
        })

        key.append({
            "anonymous_id": anonymous_id,
            "case_id": task["case_id"],
            "method": task["method"],
            "person_id": task["person_id"],
            "category": task["category"],
            "target_sleeve": task["target_sleeve"]
        })

    write_csv(packet / "ratings.csv", ratings)
    write_csv(private / "answer_key.csv", key)

    (private / "answer_key.csv").chmod(0o600)

    print("Total images:", len(tasks))
    print("Annotation packet:", packet)
    print("Private answer key:", private)


if __name__ == "__main__":
    main()

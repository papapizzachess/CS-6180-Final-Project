import argparse
import csv
from pathlib import Path
from collections import Counter


def read_pairs(pair_file):
    """Read the original unpaired dataset mapping."""
    pairs = {}

    with pair_file.open() as f:
        for line in f:
            if not line.strip():
                continue

            person, target_cloth = line.strip().split()
            pairs[person] = target_cloth

    return pairs


def prepare_dataset(dataset_root):
    records = []

    for split in ["train", "test"]:
        split_dir = dataset_root / split

        pair_file = dataset_root / f"{split}_pairs.txt"
        pairs = read_pairs(pair_file)

        person_images = sorted(
            (split_dir / "image").glob("*.jpg")
        )

        for person_path in person_images:
            filename = person_path.name
            stem = person_path.stem

            paths = {
                "person_image":
                    person_path,

                "cloth_image":
                    split_dir / "cloth" / filename,

                "cloth_mask":
                    split_dir / "cloth-mask" / filename,

                "parse_image":
                    split_dir / "image-parse-v3" / f"{stem}.png",

                "pose_json":
                    split_dir / "openpose_json"
                    / f"{stem}_keypoints.json",
            }

            # Check for missing required files.
            missing = [
                name for name, path in paths.items()
                if not path.is_file()
            ]

            record = {
                "sample_id": f"{split}_{stem}",
                "split": split,
                "filename": filename,
            }

            # Save relative paths for portability.
            for name, path in paths.items():
                record[name] = str(
                    path.relative_to(dataset_root)
                )

            # Preserve the original unpaired mapping.
            target = pairs.get(filename, "")

            record["original_unpaired_target"] = target

            record["unpaired_target_exists"] = int(
                bool(target)
                and (split_dir / "cloth" / target).is_file()
            )

            record["valid"] = int(len(missing) == 0)

            record["missing_files"] = ";".join(missing)

            records.append(record)

    return records


def save_inventory(records, output_path):
    if not records:
        raise ValueError("No dataset images found.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=records[0].keys()
        )

        writer.writeheader()
        writer.writerows(records)


def print_summary(records):
    print("\n===== DATASET SUMMARY =====")

    for split in ["train", "test"]:
        subset = [
            r for r in records if r["split"] == split
        ]

        valid = sum(r["valid"] for r in subset)
        invalid = len(subset) - valid

        print(f"\n{split.upper()}")
        print(f"Total samples:   {len(subset)}")
        print(f"Valid samples:   {valid}")
        print(f"Invalid samples: {invalid}")

        missing_counts = Counter()

        for record in subset:
            if record["missing_files"]:
                missing_counts.update(
                    record["missing_files"].split(";")
                )

        print("Missing file counts:")

        if missing_counts:
            for name, count in missing_counts.items():
                print(f"  {name}: {count}")
        else:
            print("  None")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("annotations/dataset_inventory.csv")
    )

    args = parser.parse_args()

    records = prepare_dataset(args.dataset_root)

    save_inventory(records, args.output)

    print_summary(records)

    print(f"\nInventory saved to: {args.output}")


if __name__ == "__main__":
    main()

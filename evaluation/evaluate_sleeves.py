import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from masks import sleeve_ratio as sr


def evaluate_case(row, dataset_root, parse_path):
    source_path = dataset_root / row["person_image"]
    pose_path = dataset_root / row["pose_json"]

    parse, _ = sr.load_parse(parse_path)
    keypoints = sr.load_keypoints(pose_path).copy()

    with Image.open(source_path) as image:
        source_width, source_height = image.size

    parse_height, parse_width = parse.shape

    # Map source pose coordinates to parsing resolution.
    keypoints[:, 0] *= parse_width / source_width
    keypoints[:, 1] *= parse_height / source_height

    measurement = sr.sample_ratio(parse, keypoints)

    target = sr.garment_class(row["target_sleeve"])
    predicted = measurement["label"]

    measurable = (
        target is not None
        and predicted in ("short", "long")
        and np.isfinite(measurement["ratio"])
    )

    return {
        "predicted_sleeve": predicted,
        "sleeve_ratio": measurement["ratio"],
        "ratio_left": measurement["arms"]["left"]["ratio"],
        "ratio_right": measurement["arms"]["right"]["ratio"],
        "sleeve_correct": (
            int(predicted == target)
            if measurable else ""
        ),
        "flags": ";".join(measurement["flags"]),
        "status": (
            "success" if measurable else "unmeasurable"
        )
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--split-csv", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--parse-dir", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--output-csv", required=True)

    args = parser.parse_args()

    root = Path(args.dataset_root)
    parse_dir = Path(args.parse_dir)

    with open(args.split_csv) as f:
        rows = list(csv.DictReader(f))

    results = []

    for index, row in enumerate(rows, start=1):
        case_id = row["case_id"]

        result = {
            "case_id": case_id,
            "method": args.method,
            "person_id": row["person_id"],
            "target_id": row["target_id"],
            "category": row["category"],
            "source_sleeve": row["source_sleeve"],
            "target_sleeve": row["target_sleeve"],
            "predicted_sleeve": "",
            "sleeve_ratio": "",
            "ratio_left": "",
            "ratio_right": "",
            "sleeve_correct": "",
            "flags": "",
            "status": "failed",
            "error": ""
        }

        try:
            parse_path = parse_dir / f"{case_id}.png"

            result.update(
                evaluate_case(row, root, parse_path)
            )

        except Exception as exc:
            result["error"] = str(exc)

        results.append(result)

        print(
            f"[{index}/{len(rows)}] "
            f"{case_id}: {result['status']} "
            f"{result['predicted_sleeve']}",
            flush=True
        )

    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(results[0])
        )
        writer.writeheader()
        writer.writerows(results)

    valid = [
        r for r in results
        if r["status"] == "success"
    ]

    correct = sum(
        r["sleeve_correct"] for r in valid
    )

    print("\nSleeve evaluation completed")
    print("Total cases:", len(results))
    print("Measurable:", len(valid))
    print("Correct:", correct)

    if valid:
        print("Accuracy:", correct / len(valid))

    print(
        "Measurement coverage:",
        len(valid) / len(results)
    )

    print(
        "Verified correct / all cases:",
        correct / len(results)
    )

    print("Results:", output)


if __name__ == "__main__":
    main()

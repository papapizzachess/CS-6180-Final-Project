import argparse
import csv
import time
from pathlib import Path

from evaluation.metrics.reconstruction import (
    LPIPSMetric,
    evaluate_reconstruction
)

from evaluation.metrics.preservation import (
    evaluate_preservation,
    compute_mask_area_ratio
)


def find_image(directory, stem):
    directory = Path(directory)

    matches = [
        directory / f"{stem}{ext}"
        for ext in [".png", ".jpg", ".jpeg"]
        if (directory / f"{stem}{ext}").is_file()
    ]

    if len(matches) > 1:
        raise ValueError(
            f"Multiple images found for {stem}"
        )

    return matches[0] if matches else None


def evaluate(args):
    dataset_root = Path(args.dataset_root)
    generated_dir = Path(args.generated_dir)

    with open(args.split_csv) as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError("Empty evaluation manifest")

    lpips_metric = None
    results = []

    total = len(rows)

    for index, row in enumerate(rows, start=1):

        case_id = row["case_id"]

        paired = row["paired"].strip().lower() in {
            "true", "1", "yes"
        }

        result = {
            "case_id": case_id,
            "method": args.method,
            "split": row["split"],
            "person_id": row["person_id"],
            "target_id": row["target_id"],
            "category": row["category"],
            "paired": paired,
            "source_sleeve": row["source_sleeve"],
            "target_sleeve": row["target_sleeve"],
            "ssim": None,
            "lpips": None,
            "preservation_mae": None,
            "preservation_region_ratio": None,
            "mask_area_ratio": None,
            "evaluation_seconds": None,
            "status": "success",
            "error": ""
        }

        start = time.perf_counter()

        try:
            reference = dataset_root / row["person_image"]
            parse = dataset_root / row["parse_image"]

            generated = find_image(
                generated_dir, case_id
            )

            if generated is None:
                raise FileNotFoundError(
                    f"Generated image missing: {case_id}"
                )

            if paired:
                if lpips_metric is None:
                    lpips_metric = LPIPSMetric(
                        device=args.device
                    )

                result.update(
                    evaluate_reconstruction(
                        reference,
                        generated,
                        lpips_metric
                    )
                )

            result.update(
                evaluate_preservation(
                    reference,
                    generated,
                    parse
                )
            )

            if args.mask_dir:
                # Same naming as masks/method_b.py and
                # catvton/make_catvton_inputs.py.
                mask = find_image(
                    args.mask_dir, f"{case_id}_mask"
                )

                if mask is None:
                    raise FileNotFoundError(
                        f"Method mask missing: {case_id}"
                    )

            elif args.method == "baseline":
                mask = (
                    dataset_root
                    / row["split"]
                    / "agnostic-mask"
                    / f"{reference.stem}_mask.png"
                )

            else:
                mask = None

            if mask is not None:
                result["mask_area_ratio"] = (
                    compute_mask_area_ratio(mask)
                )

        except Exception as exc:
            result["status"] = "failed"
            result["error"] = str(exc)

        result["evaluation_seconds"] = (
            time.perf_counter() - start
        )

        results.append(result)

        print(
            f"[{index}/{total}] "
            f"{case_id}: {result['status']}",
            flush=True
        )

        if result["status"] == "failed":
            print("  Error:", result["error"])

    output = Path(args.output_csv)
    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    with output.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    succeeded = sum(
        r["status"] == "success"
        for r in results
    )

    failed = total - succeeded

    print("\nEvaluation completed")
    print(f"Total: {total}")
    print(f"Successful: {succeeded}")
    print(f"Failed: {failed}")
    print(f"Results: {output}")

    if failed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split-csv", required=True
    )

    parser.add_argument(
        "--dataset-root", required=True
    )

    parser.add_argument(
        "--generated-dir", required=True
    )

    parser.add_argument(
        "--method", required=True
    )

    parser.add_argument(
        "--mask-dir", default=None,
        help="folder of <case_id>_mask.png"
    )

    parser.add_argument(
        "--output-csv", required=True
    )

    parser.add_argument(
        "--device", default="cpu"
    )

    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()

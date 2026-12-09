# Development Per-Arm Sleeve Evaluation

## Objective

Validate the per-arm sleeve scoring rule proposed
in experiments/TEST_ANALYSIS_PLAN.md.

The original evaluator averages measurable arm ratios.
This can hide an incorrect sleeve on one arm.

## Scoring Rule

- Ratio <= 0.5: short.
- Ratio > 0.5: long.
- A case is correct if at least one arm is measurable
  and every measurable arm matches the target class.
- Cases without measurable arms are unmeasurable.
- Sleeveless targets are mapped to short.
- Unsupported targets are excluded from binary scoring.

## Validation

All seven synthetic checks passed.

The evaluation uses existing development sleeve CSVs.
No CatVTON inference or SCHP parsing was repeated.

## Results

| Method | Correct | Measurable | Accuracy | Coverage |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 36 | 38 | 94.74% | 95% |
| Method B v0 | 35 | 38 | 92.11% | 95% |
| Method B v1 | 36 | 38 | 94.74% | 95% |
| Method B v1 + hands | 36 | 38 | 94.74% | 95% |
| Method B v1 + hands + LoRA | 35 | 38 | 92.11% | 95% |

## Arm Measurement Coverage

| Method | Zero arms | One arm | Two arms |
| --- | ---: | ---: | ---: |
| Baseline | 2 | 10 | 28 |
| Method B v0 | 2 | 10 | 28 |
| Method B v1 | 2 | 11 | 27 |
| Method B v1 + hands | 2 | 11 | 27 |
| Method B v1 + hands + LoRA | 2 | 10 | 28 |

All 200 method-case evaluations completed without
execution failures.

## Disagreement Analysis

One disagreement was found between averaged-arm
and per-arm scoring:

- Method: Method B v0
- Case: dev_unpaired_0020
- Target: long
- Left arm ratio: 1.0
- Right arm ratio: 0.112685
- Averaged-arm correctness: 1
- Per-arm correctness: 0

The averaged ratio exceeds 0.5 and hides the
incorrect right sleeve.

This result supports the use of per-arm scoring
and is consistent with the earlier selection of v1.

## Limitations

- SCHP segmentation errors remain possible.
- Source pose keypoints are reused.
- Missing arms reduce measurement coverage.
- One correct measurable arm does not guarantee
  correctness of the unmeasurable arm.
- Independent human validation is still required.
- Arm-width measurement is not implemented here.

No held-out test outputs were scored.

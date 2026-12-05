# Development Evaluation Results

Date: 2026-12-05

## Experimental Setup

- Dataset: VITON-HD
- Split: dev_unpaired.csv
- Cases: 40 (10 per sleeve-transition category)
- Methods: baseline and Method B v0
- Model: frozen CatVTON
- Resolution: 384 x 512
- Inference steps: 50
- Guidance scale: 2.5
- Seed: 555
- Batch size: 4
- Precision: fp16
- Repaint: disabled

## Overall Results

| Metric | Baseline | Method B |
| --- | ---: | ---: |
| Preservation MAE | 0.019432 | 0.017944 |
| Mask area ratio | 0.319138 | 0.288477 |
| Preservation region ratio | 0.769200 | 0.769200 |
| Automatic sleeve accuracy | 94.74% | 94.74% |
| Sleeve measurement coverage | 95.00% | 95.00% |
| Verified correct / all cases | 90.00% | 90.00% |
| Successful preservation evaluations | 40/40 | 40/40 |

Method B reduces mean preservation MAE by 7.66%
and mean mask area by 9.61% relative to baseline.

Method B achieves lower preservation MAE in 31/40
cases and reduces mean preservation error in all
four sleeve-transition categories.

## Preservation MAE Reduction by Category

| Category | Relative reduction |
| --- | ---: |
| Short to short | 9.75% |
| Short to long | 6.90% |
| Long to short | 7.79% |
| Long to long | 6.82% |

## Automatic Sleeve Accuracy

| Category | Correct | Measurable | Total |
| --- | ---: | ---: | ---: |
| Short to short | 10 | 10 | 10 |
| Short to long | 8 | 10 | 10 |
| Long to short | 10 | 10 | 10 |
| Long to long | 8 | 8 | 10 |
| Overall | 36 | 38 | 40 |

The results are identical for baseline and Method B.

The mean absolute difference between estimated sleeve
ratios is 0.036105 across 38 matched measurable cases.

## Automatic Metric Failure Analysis

Both methods have the same four problematic cases:

- dev_unpaired_0011: arm disagreement and threshold
  sensitivity. Visual inspection suggests long sleeves.
- dev_unpaired_0019: likely SCHP segmentation error
  involving a skin-colored long-sleeved garment.
- dev_unpaired_0039: insufficient visible arm pixels
  and missing pose keypoints.
- dev_unpaired_0040: insufficient visible arm pixels
  and missing pose keypoints. Visual inspection also
  reveals residual source garment patterns near the
  wrists.

These diagnoses are preliminary visual observations,
not independently validated human annotations.

## Preliminary Conclusion

Method B improves non-garment preservation while
maintaining the same measured sleeve-length accuracy
on the development split.

These results do not establish statistical equivalence,
overall garment-transfer superiority, or generalization
to the held-out test set.

## Limitations

- Automatic sleeve classifications require human validation.
- Source pose keypoints are reused for generated images.
- SCHP can misclassify skin-colored garments.
- Preservation MAE excludes arms and hands.
- SSIM and LPIPS are not applicable to unpaired cases.
- Statistical significance has not yet been established.
- Method A and held-out test evaluation remain pending.

## Next Steps

1. Blinded human validation of automatic sleeve labels.
2. Finalize the evaluation methodology.
3. Evaluate Method A and additional masking ablations.
4. Evaluate held-out paired and unpaired test cases.
5. Conduct blinded human quality evaluation.
6. Calculate confidence intervals.

# Final Held-Out Test Evaluation

Date: 2026-12-09

## Experimental Setup

Four methods using frozen CatVTON weights:

- Baseline: default VITON-HD mask.
- EQA: uniform erosion matched to Adp mask area.
- Adp: target-garment-aware adaptive masking.
- Adp + hands: adaptive masking with hand protection.

In the CSVs and file names the methods keep their earlier
labels: `baseline`, `eq_v1` (EQA, formerly A-eq),
`b_v1` (Adp, formerly Method B) and `b_v1_hands`
(Adp + hands).

Each method was evaluated on 200 unpaired and 100 paired
test cases, for 1200 generated images in total.

Method parameters were selected on development data.
No test-driven parameter tuning was performed.

## Unpaired Results

| Method | Preservation MAE | Sleeve accuracy | Coverage | Verified correct rate | Mask area ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.017999 | 86.19% | 90.50% | 78.00% | 0.346910 |
| EQA | 0.016672 | 87.36% | 91.00% | 79.50% | 0.328170 |
| Adp | 0.016892 | 87.91% | 91.00% | 80.00% | 0.328170 |
| Adp + hands | 0.016769 | 88.46% | 91.00% | 80.50% | 0.324825 |

Sleeve accuracy is calculated among measurable cases.
Coverage and verified correct rate use all eligible cases.

## Paired Results

| Method | SSIM | LPIPS | Preservation MAE | Sleeve accuracy | Coverage | Verified correct rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.826911 | 0.115275 | 0.016143 | 89.29% | 92.31% | 82.42% |
| EQA | 0.833222 | 0.110636 | 0.014803 | 83.33% | 92.31% | 76.92% |
| Adp | 0.834149 | 0.111869 | 0.015356 | 88.10% | 92.31% | 81.32% |
| Adp + hands | 0.834897 | 0.111214 | 0.015198 | 88.10% | 92.31% | 81.32% |

Nine medium-sleeve cases were excluded from binary
sleeve scoring but retained in other evaluations.

## Statistical Analysis

All comparisons use matched case IDs.

Confidence intervals were calculated using 10000
source-person cluster-bootstrap repetitions with seed 0.

Positive improvement values indicate better performance.

### Unpaired Preservation MAE

| Comparison | Mean improvement | 95% CI |
| --- | ---: | --- |
| Adp vs baseline | 0.001107 | [0.000636, 0.001672] |
| Adp vs EQA | -0.000220 | [-0.000808, 0.000265] |
| Adp + hands vs Adp | 0.000123 | [0.000029, 0.000217] |
| Adp + hands vs baseline | 0.001230 | [0.000759, 0.001789] |

### Paired Adp vs Baseline

| Metric | Mean improvement | 95% CI |
| --- | ---: | --- |
| Preservation MAE | 0.000788 | [0.000409, 0.001217] |
| SSIM | 0.007238 | [0.005636, 0.008921] |
| LPIPS | 0.003406 | [0.001361, 0.005394] |

The confidence intervals are nominal 95% intervals,
without multiple-comparison correction.

## Main Findings

1. Adp reduces unpaired preservation MAE by
   approximately 6.15% relative to the baseline.

2. Adp + hands reduces unpaired preservation
   MAE by approximately 6.84% relative to the baseline.

3. Adp improves paired SSIM, LPIPS and preservation
   MAE relative to the baseline.

4. Unpaired verified sleeve correctness improves by
   2.0 percentage points for Adp and 2.5 percentage
   points for Adp + hands relative to the baseline.
   These differences are statistically inconclusive.

5. EQA achieves lower preservation MAE than Adp
   on both splits. The paired difference has a
   confidence interval excluding zero.

6. The results do not establish that adaptive mask
   placement is superior to equal-area erosion (EQA).

7. Adding hand protection improves automatic
   preservation and paired reconstruction metrics,
   but these metrics do not directly establish
   improved hand or wrist quality.

## Fallback Analysis

| Status | Unpaired | Paired |
| --- | ---: | ---: |
| No fallback | 146 | 63 |
| Partial fallback | 38 | 20 |
| Full fallback | 16 | 17 |

All cases are retained in the primary evaluation.

The non-full-fallback analysis includes 184 unpaired
and 83 paired cases per method.

Adp's preservation improvements over the baseline
remain present after excluding full fallback cases.

There were zero image evaluation failures and zero
sleeve evaluation execution failures.

Unmeasurable sleeves are reported separately and are
not treated as successful sleeve classifications.

## Human Validation

The automatic sleeve evaluator was validated using
120 development images, with a second annotator
independently labeling 30 overlapping images.

- Human-automatic agreement: 95.31%.
- Human-automatic Cohen's kappa: 0.9057.
- Human-human agreement: 100% on 56 jointly
  classifiable arms.
- Automatic arm measurement coverage: 81.67%.

See ../dev_human_validation/README.md for details.

## Limitations

- EQA was not validated on development images.
- Automatic sleeve measurement coverage is imperfect.
- Sleeve correctness improvements are inconclusive.
- Preservation MAE excludes arms and hands.
- Final blinded human quality evaluation was omitted
  due to project time constraints.
- Arm-width measurement was not included.
- LoRA experiments are separate from the frozen-weight
  test comparison.
- The results do not establish statistical equivalence.

The written analysis plan was committed before test
scoring. Formal team approval timing is not documented
in the repository.

## Reproducibility

- final_eval.sbatch: automatic evaluation job.
- test_schp.sbatch: baseline and EQA parsing job.
- evaluation_commit.txt: evaluation code revision.
- requirements-used.txt: evaluation environment.
- ../../evaluation/final_statistics.py:
  matched-case statistical analysis.

Each split contains per-case metric CSVs, aggregate
results, per-arm sleeve results, fallback counts,
failure reports and bootstrap comparisons.

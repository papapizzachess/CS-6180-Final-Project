# Final Test Analysis Plan

> Note added after test scoring (2026-12-14): the methods were later renamed. Method B v1 is now Adaptive (Adp), Method B v1 + hands is Adp + hands, and A-eq is Equal Area (EQA). The plan below keeps its original wording.

Status: Proposed; pending team approval.

## 1. Objective

Evaluate whether target-garment-aware masking improves
virtual try-on preservation and sleeve transfer compared
with the default VITON-HD mask and an equal-area control.

Evaluate whether additional hand protection improves
hand preservation without introducing sleeve artifacts.

## 2. Methods

All primary test experiments use frozen CatVTON weights.

- Baseline: original VITON-HD default mask.
- A-eq: uniform erosion matching Method B v1 mask area
  exactly for each case.
- Method B v1: target-garment-aware adaptive masking.
- Method B v1 + hands: adaptive masking with hand protection.

Method B parameters are frozen:
- Margin: 30 pixels.
- Arm-band half-width: 0.14.
- Short sleeve target: 0.40.
- Long sleeve target: 1.00.
- Hand gap: 0.05 for the hand-protection variant.

LoRA experiments are reported separately on the dev split.
No test-driven hyperparameter tuning is permitted.

## 3. Evaluation Dataset

Unpaired test split:
- 200 cases per method.
- 50 short-to-short.
- 50 short-to-long.
- 50 long-to-short.
- 50 long-to-long.

Paired test split:
- 100 cases per method.

Total:
- 800 unpaired outputs.
- 400 paired outputs.
- 1200 generated images.

Use the existing fixed split CSVs without modification.

## 4. Planned Comparisons

Primary comparison:
- Method B v1 versus baseline.

Mask-area-controlled comparison:
- Method B v1 versus A-eq.

Hand-protection comparison:
- Method B v1 + hands versus Method B v1.

Additional descriptive comparison:
- Method B v1 + hands versus baseline.

The A-eq comparison isolates the effect of mask placement
more directly than comparison with the default mask alone.

## 5. Automatic Metrics

### Unpaired evaluation

Primary metrics:
- Non-garment preservation MAE.
- Sleeve correctness.

Secondary metrics:
- Mask area ratio.
- Sleeve measurement coverage.
- Per-arm sleeve ratios.
- Per-arm sleeve correctness.
- Arm-width measurement, if validated on dev.

### Paired evaluation

- SSIM (higher is better).
- LPIPS (lower is better).
- Non-garment preservation MAE (lower is better).
- Mask area ratio.
- Sleeve correctness for supported target labels.

SSIM and LPIPS are not used on unpaired outputs because
there is no corresponding ground-truth try-on image.

Preservation MAE excludes arms and hands. It therefore
cannot directly measure hand preservation or arm quality.

## 6. Sleeve Scoring Rules

Use SCHP parsing maps and source OpenPose keypoints.

Target sleeve classes:
- Sleeveless and short: short.
- Long: long.
- Medium: unsupported by the binary sleeve metric.

Predicted sleeve classes:
- Ratio <= 0.5: short.
- Ratio > 0.5: long.

Primary automatic sleeve rule:
A case is correct if at least one arm is measurable
and every measurable arm matches the target class.

Report the original averaged-arm classification as a
secondary metric for comparison with earlier results.

Cases with no measurable arms are unmeasurable.

Report separately:
- Accuracy among measurable cases.
- Measurement coverage among eligible cases.
- Automatically verified correct cases divided by
  all eligible cases.
- Counts with zero, one and two measurable arms.

Medium target cases are excluded only from binary sleeve
accuracy and remain in other applicable evaluations.

Do not replace automatic predictions with human labels.
Report automatic and human results separately.

## 7. Sleeve Metric Validation

Validate the automatic metric using development images
before interpreting held-out test sleeve results.

Human annotators classify generated sleeves as:
- Short.
- Long.
- Unclear.

Hide method identity and automatic predictions.

Report:
- Human and automatic agreement.
- Cohen's kappa.
- Human measurement coverage.
- Automatic measurement coverage.
- Disagreement analysis.

Any metric adjustments must be developed and finalized
using development data before test scoring.

## 8. Fallback Handling

The primary analysis includes all test cases.

Additional analysis:
- Cases without a full Method B fallback.
- Cases without either full or partial fallback,
  if sample sizes permit.

Use the Method B v1 fallback log to define the same
case subsets for all compared methods.

Report all fallback counts and evaluation failures.

Do not silently exclude difficult cases.

## 9. Category-Level Analysis

Report unpaired results separately for:
- Short-to-short.
- Short-to-long.
- Long-to-short.
- Long-to-long.

Pay particular attention to:
- Short-to-long: missing or incomplete sleeves.
- Long-to-short: original sleeve residue.
- Short-to-short: unnecessary repainting.
- Long-to-long: garment fidelity.

## 10. Human Quality Evaluation

Use a fixed stratified subset of 40 unpaired test cases,
10 per sleeve-transition category, selected with seed 42
before inspecting the generated test outputs.

Evaluate all four methods on the same cases.

Total: 160 generated outputs.

Use at least two independent annotators if feasible.

Show the original person, target garment and generated
result, but hide method identity and automatic scores.

Proposed rubric:
- Sleeve correctness: 0 or 1.
- Source garment removal: 0, 1 or 2.
- Garment silhouette fidelity: 0, 1 or 2.
- Body and arm integrity: 0, 1 or 2.
- Non-garment preservation: 0, 1 or 2.
- Hand and wrist preservation: 0, 1 or 2.

For ordinal scores:
- 0: substantial defect.
- 1: minor defect.
- 2: no meaningful defect.

Finalize the rubric using development images.

Report inter-annotator agreement and score distributions.

## 11. Statistical Analysis

Compare methods on matched case IDs.

For continuous metrics, report:
- Mean and standard deviation.
- Median.
- Absolute paired difference.
- Relative change from the reference method.
- Win, tie and loss counts.
- 95% bootstrap confidence intervals.

Use 10000 bootstrap repetitions with seed 0.

Resample source-person clusters rather than independent
cases because multiple cases can share the same person.

For sleeve correctness, report:
- Correct, measurable and eligible case counts.
- Accuracy and coverage.
- Paired differences in verified correct rates.
- Cluster-bootstrap confidence intervals.

For measurable-only accuracy comparisons, also report
results on jointly measurable cases.

Treat category and secondary analyses as exploratory.

Identical measured accuracy does not establish
statistical equivalence or non-inferiority.

## 12. Reproducibility

Record:
- Git commit used for evaluation.
- Exact generated output and mask paths.
- Evaluation software versions.
- Per-case metric CSV files.
- Aggregated results.
- Evaluation failures and exclusions.
- Bootstrap seed.
- Human annotation sampling seed.

Keep test results separate from development results.

Obtain team approval of this plan and freeze the evaluation
rules before scoring the held-out test outputs.

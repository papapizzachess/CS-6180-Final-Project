# Blinded Human Validation of Per-Arm Sleeve Evaluation

## Objective

Validate the automatic per-arm sleeve-length evaluator
against independent human judgments before scoring
held-out test outputs.

## Experimental Setup

Three frozen-weight methods were evaluated:

- Baseline: 40 development images.
- Method B v1: 40 development images.
- Method B v1 + hands: 40 development images.

The primary annotator labeled all 120 images
(240 individual arms).

The second annotator independently labeled a
stratified random subset of 30 images (60 arms),
with 10 images per method.

The subset was selected using random seed 42.

Images were randomized and anonymized.
Method identities, target garment labels, and
automatic predictions were hidden during annotation.

Each anatomical arm was labeled independently
as short, long, or unclear.

## Overall Agreement

| Comparison | Jointly classifiable | Agreement count | Agreement | Cohen's kappa | Joint coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Human 1 vs automatic | 192 | 183 | 95.31% | 0.9057 | 80.00% |
| Human 2 vs automatic | 50 | 49 | 98.00% | 0.9596 | 83.33% |
| Human 1 vs Human 2 | 56 | 56 | 100.00% | 1.0000 | 93.33% |
| Human 1 vs automatic (overlap) | 51 | 50 | 98.04% | 0.9602 | 85.00% |

Agreement and Cohen's kappa are calculated on
jointly classifiable short/long arm labels.

## Agreement by Method

Primary annotator versus automatic evaluator:

| Method | Agreement | Cohen's kappa | Automatic coverage |
| --- | ---: | ---: | ---: |
| Baseline | 95.38% | 0.9071 | 82.50% |
| Method B v1 | 95.31% | 0.9059 | 81.25% |
| Method B v1 + hands | 95.24% | 0.9041 | 81.25% |

Agreement is similar across the three validated methods.
This provides no obvious evidence of method-specific
measurement bias on the development sample.

Statistical equivalence has not been established.

The equal-area control was not included because
development outputs were unavailable.

## Measurement Coverage

Across all 240 individual arms:

- Primary human coverage: 216/240 (90.00%).
- Automatic coverage: 196/240 (81.67%).
- Joint coverage: 192/240 (80.00%).
- Both classify and agree: 183.
- Both classify and disagree: 9.
- Only human classifies: 24.
- Only automatic classifies: 4.
- Neither classifies: 20.

The automatic evaluator has high conditional agreement
but lower coverage than human annotation.

## Inter-Annotator Reliability

The two annotators agree on all 56 jointly
classifiable arms, with Cohen's kappa of 1.0.

Four of the 60 arms have differing judgments
about whether sleeve length is classifiable.

When unclear is treated as a third label,
overall exact agreement is 56/60 (93.33%).

## Disagreement Analysis

Nine unique method-case-arm classification
disagreements were found between the primary
annotator and the automatic evaluator.

All disagreements occur in the short-to-long
category and involve two development cases.

Case dev_unpaired_0019:
- Both arms across all three methods.
- Human labels: long.
- Automatic labels: short.
- Six classification disagreements.

Case dev_unpaired_0011:
- Right arm across all three methods.
- Human labels: long.
- Automatic labels: short.
- Three classification disagreements.

The second annotator independently identified
the right sleeve of baseline case 0011 as long.

All incorrect automatic sleeve ratios are
between 0 and 0.10.

These errors are consistent with parsing or
geometric measurement failures rather than
borderline classifications near the threshold.

## Decision

Recommend retaining the existing sleeve ratio
threshold of 0.5 and the per-arm scoring rule.

Report sleeve correctness, measurement coverage,
and verified correct rate together.

The final scoring rules remain subject to
team approval of the test analysis plan.

## Limitations

- Human annotations are not infallible ground truth.
- The primary annotator participated in earlier
  development-set evaluation.
- Only 30 images were independently double-annotated.
- Arms and repeated source people are not independent.
- Automatic measurement coverage remains imperfect.
- Agreement is conditional on joint classifiability.
- The equal-area control has not been human-validated.
- No confidence intervals are reported in this analysis.
- Arm-width measurement is a separate metric.

No held-out test outputs were scored.

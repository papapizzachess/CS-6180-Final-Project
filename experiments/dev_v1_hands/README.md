# Dev check: Method B v1 with hand protection

Date: 2026-12-07

## Why

Method B v1 still repaints the hands whenever its arm band reaches the wrist (any case with a long sleeve on either side) and in short-to-short cases where a hand lies close to the body. `--protect-hands` removes arm-labelled pixels more than 0.05 of the shoulder-to-wrist length past the wrist. Before adding it to the test run we checked once on the dev cases that it does no harm. No parameter was tuned.

## Setup

- Split: `splits/dev_unpaired.csv` (40 cases)
- Masks: `method_b.py --protect-hands` with the v1 defaults (commit 7c3f6a0); log in this folder. 0 full fallbacks, 8 one-sided, as for v1.
- CatVTON: same settings as `experiments/dev_v1_sweep`; outputs on Explorer in `group3/catvton_output/dev_b_v1_hands/vitonhd-512/unpaired`
- Compared with the baseline (`experiments/dev_v0`) and Method B v1 (`dev_b_m30_b014` in `experiments/dev_v1_sweep`) on the same cases

## Results (visual, not scored)

- Hand pixels were removed in 29 of 40 cases, always inside the v1 mask.
- Every changed hand was compared at 384×512 (baseline | v1 | v1 + hands). No cuff was clipped in the short-to-long or long-to-long cases, and there is no visible seam where the kept hand meets regenerated skin or sleeve, including long to short.
- The baseline and v1 already redraw hands reasonably well, so most hands look nearly the same in all three. The clear gain is in details at the wrist: bracelets that the baseline and v1 erase are kept with hand protection in dev cases 21 (both wrists) and 28.

The preservation MAE excludes arms and hands, so it cannot show this effect; a hand-region measure or the human evaluation would be needed to quantify it.

## Outcome

Passed. Method B v1 + `--protect-hands` is one of the four methods in the test run.

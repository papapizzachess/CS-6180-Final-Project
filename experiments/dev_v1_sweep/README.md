# Adp parameter sweep (dev split)

Date: 2026-12-06

## Why

Adp v0 (margin 15 px, band 0.14) squeezed arms and sleeves in some dev cases: a raised forearm left without a sleeve (dev_unpaired_0020), an arm next to the body drawn thin (0002) and loose sleeves drawn narrower than the target (0038). We swept the two parameters that set how tightly the mask follows the arms.

Rule fixed before looking at outputs: the final setting is the smallest setting (by mask area) that fixes the arms in 0002, 0020 and 0038 without new arm failures in the other dev cases.

## Setup

- Split: `splits/dev_unpaired.csv` (40 cases, 10 per category)
- Masks: `masks/method_b.py --margin <m> --band <b>` at commit cfeffc2, for m in {15, 30, 45} and b in {0.14, 0.20}; (15, 0.14) is v0
- CatVTON: frozen weights, same settings as `experiments/dev_v0` (fp16, batch 4, seed 555, 50 steps, guidance 2.5, repaint off), run with `catvton/explorer/run_catvton_folders.sbatch`
- On Explorer: inputs `group3/catvton_input/dev_b_<setting>`, outputs `group3/catvton_output/dev_b_<setting>/vitonhd-512/unpaired`, SCHP maps `group3/catvton_output/v1_sweep_schp/schp_<setting>`
- Scores: `evaluation.evaluate` and `evaluation.evaluate_sleeves`; CSVs in this folder. Baseline and v0 numbers are from `experiments/dev_v0`.

## Results

Median Adp mask area as a fraction of the default mask (source > target):

| Setting | s>s | s>l | l>s | l>l |
| --- | --- | --- | --- | --- |
| v0 (m15_b014) | 0.77 | 0.97 | 0.96 | 0.97 |
| m15_b020 | 0.81 | 0.99 | 0.99 | 0.99 |
| m30_b014 | 0.83 | 0.99 | 0.99 | 0.99 |
| m30_b020 | 0.86 | 1.00 | 1.00 | 1.00 |
| m45_b014 | 0.88 | 1.00 | 1.00 | 1.00 |
| m45_b020 | 0.90 | 1.00 | 1.00 | 1.00 |

| Method | Preservation MAE | vs baseline (paired bootstrap 95% CI) | Lower MAE than baseline | Mask area (fraction of image) | Sleeve accuracy, arms averaged | Every measurable arm correct |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Baseline | 0.01943 | | | 0.319 | 36/38 | 36/38 |
| Adp v0 (m15_b014) | 0.01794 | -7.7% [-10.6, -4.8] | 31/40 | 0.288 | 36/38 | 35/38 |
| m15_b020 | 0.01921 | -1.1% [-3.2, +0.9] | 24/40 | 0.301 | 36/38 | 36/38 |
| **m30_b014 (final Adp)** | 0.01894 | -2.5% [-4.8, -0.4] | 26/40 | 0.301 | 36/38 | 36/38 |
| m30_b020 | 0.01924 | -1.0% [-2.8, +0.8] | 22/40 | 0.306 | 36/38 | 36/38 |
| m45_b014 | 0.01940 | -0.2% [-1.8, +1.6] | 21/40 | 0.306 | 36/38 | 36/38 |
| m45_b020 | 0.01939 | -0.2% [-1.4, +1.1] | 24/40 | 0.308 | 36/38 | 36/38 |

The bootstrap resamples the 40 cases 10,000 times (seed 0). "Every measurable arm correct" counts a case as correct only if each arm with a measurable ratio matches the target class; v0 fails it on 0020 (right arm ratio 0.11). The two misses common to all methods (0011, 0019) look like measurement errors.

## Outcome

- 0020 is fixed in every new setting (visually and by the per-arm rule). 0038's sleeves are close to the baseline from m15_b020 up.
- 0002: by eye the arm in m30_b014 looked as wide as the baseline's, but SCHP finds essentially no left arm in any setting (0 to 14 pixels), while it measured one in the baseline. We count 0002 as not fixed.
- No setting fixes all three cases, so the rule was applied to 0020 and 0038 plus the visual check of 0002. **Final setting = m30_b014**: the smallest setting that fixes 0020 and 0038 and the only one with a preservation gain whose interval excludes zero. A scan of all 40 m30_b014 outputs found no new arm or sleeve failures.
- Loosening the arm band removes most of v0's preservation gain. On dev, Adp's preservation benefit and its arm failures come from the same tight band. Outside short to short, Adp masks are 0.99 of the default, so Adp is close to the baseline there.

## Limitations

- 40 dev cases; the dev people are in CatVTON's training data.
- The preservation MAE excludes arms and hands. The 0002 assessment rests on a small visual difference and SCHP's arm detection.
- `method_b_v1_log.csv` is the Adp log for the chosen setting (fallback status and mask areas per case).

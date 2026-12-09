# LoRA fine-tuning on Method B v1 + hand-protection masks (dev)

Date: 2026-12-07

## Why

The released CatVTON checkpoint was trained with VITON-HD's default masks, which cover both whole arms. Method B's masks are tighter, so we fine-tuned CatVTON on Method B masks to see whether a model adapted to them does better than the frozen model. The baseline fine-tune on the default masks (Siting) is the control for the effect of fine-tuning itself.

## Setup

- **Training data:** every VITON-HD training person with their own garment (11,647), minus the people and target garments of `splits/dev_unpaired.csv` and `splits/dev_paired.csv` (48 excluded, 11,599 training pairs, 0 skipped).
- **Training masks:** Method B v1 + `--protect-hands` for each person's own sleeve length, made with `masks/train_masks.sbatch` (10 parallel parts). The sleeve class comes from the sleeve-ratio rule; people with no measurable arm count as long. Sleeve classes: short 6,740 (57.9%), long 4,420 (37.9%), assumed long 487 (4.2%). Masks with a full fallback to the default mask: 349 (3.0%); default mask on one side: 2,375 (20.4%). On Explorer: `group3/train_masks/b_v1_hands/` (`all/` holds the masks, `part*/method_b_log.csv` and `cases_part*.csv` the logs and case lists).
- **Training:** `catvton/explorer/train_lora.sbatch` → `catvton/train_spike.py`: LoRA rank 16, alpha 16, on the q/k/v/out projections of the 16 self-attention blocks (1.60M trainable parameters), lr 1e-4, batch 4, 4,000 steps (16,000 images, about 1.4 passes), seed 0, fp16 autocast, 10% condition dropout. Zero-init check passed (fixed-batch loss 0.01032 with and without LoRA). 1.08 s per step (about 72 minutes), 10.9 GB GPU memory. Settings in `lora_spike.json`; weights on Explorer in `group3/lora/b_v1_hands/lora_spike.pt` (not committed).
- **Inference:** `catvton/explorer/run_lora_folders.sbatch` → `catvton/infer_lora.py` on the dev input folder of Method B v1 + hands (`group3/catvton_input/dev_b_v1_hands`), same settings as all other runs (fp16, batch 4, seed 555, 50 steps, guidance 2.5, repaint off). Outputs: `group3/catvton_output/dev_b_v1_hands_lora/`.
- **Check of the inference script:** run without weights on the Method B v1 dev inputs (`group3/catvton_output/check_nolora`), it is not byte-identical to the original run (GPU rounding; median mean absolute pixel difference 0.27/255), but the preservation MAE is identical to 5 decimals (0.01894) and per-case changes are about 30 times smaller than the method differences. So frozen and fine-tuned runs are comparable.

## Training loss

`loss_curve.csv`. The loss is flat: 500-step means between 0.023 and 0.025 throughout, and the last 500 steps do not differ from the first 500 (permutation test, p = 0.36). Gradient norms are steady. The released model was already trained on this split for this task, so reconstruction leaves it little to learn.

## Dev results

Scores: `dev_b_v1_hands_lora.csv` and `dev_b_v1_hands_lora_sleeves.csv` (this folder); the frozen Method B v1 + hands scores are in `experiments/dev_v1_hands/`, the baseline's in `experiments/dev_v0/`, Method B v1's in `experiments/dev_v1_sweep/`.

| Method (40 dev cases) | Preservation MAE | vs baseline (paired bootstrap 95% CI) | Sleeve accuracy, every measurable arm | long → short |
| --- | ---: | --- | ---: | ---: |
| Baseline (frozen) | 0.01943 | | 36/38 | 10/10 |
| Method B v1 (frozen) | 0.01894 | -2.5% [-4.8, -0.4] | 36/38 | 10/10 |
| Method B v1 + hands (frozen) | 0.01858 | -4.4% [-7.6, -1.4] | 36/38 | 10/10 |
| Method B v1 + hands (fine-tuned) | 0.01968 | +1.3% [-2.3, +5.2] | 35/38 | 9/10 |

Fine-tuned vs frozen Method B v1 + hands: preservation MAE +6.0% [+2.9, +9.5] (worse). Bootstrap: 10,000 resamples of the 40 cases, seed 0.

- **Sleeve failure:** in dev case 21 (long to short) the fine-tuned model draws long sleeves under the short T-shirt (sleeve ratio 0.37 → 1.00 on both arms); the frozen model and the baseline give bare forearms. The other long-to-short cases shift slightly longer (6 up, 1 down, 2 unchanged; about +0.02).
- **Lost detail:** the bracelets that hand protection keeps in case 21 disappear after fine-tuning.
- **Elsewhere:** the outputs change by 2.8 to 5.3 grey levels on average (10 to 20 times run-to-run noise), mostly in garment patterns and outlines, with no visible improvement.

## Interpretation (not yet tested)

1. **The training masks reveal the sleeve length.** Trained on people in their own garments, short-sleeved people's masks stop near the elbow and long-sleeved people's reach the wrist. In training, a forearm inside the mask therefore always came with a sleeve, and the model never saw a masked forearm that should become bare skin. Long to short must mask the forearm to remove the old sleeve, so the fine-tuned model tends to draw a sleeve there. The default masks cover the whole arm for everyone, so they carry no such signal.
2. **The preservation drop looks like drift.** The loss never decreased, so the weight changes are not improvements; random changes to a well-tuned model tend to hurt what it already did well, here the faithful copying of unmasked pixels (with repaint off every pixel is regenerated through the self-attention layers the LoRA modifies). Our training step is also a reconstruction of the paper's, not the exact recipe (no DREAM).

The baseline fine-tune on the default masks separates the two: if it also loses preservation, the drop comes from fine-tuning itself; if not, from the Method B training masks.

## Outcome

This fine-tuned model is not taken to the test split. Possible next steps: randomise the target sleeve class per training person (short-sleeved people also get wrist-length masks with bare forearms as the ground truth), and/or a smaller learning rate or fewer steps, depending on the baseline fine-tune.

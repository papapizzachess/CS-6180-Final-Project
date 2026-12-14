# Target-Garment-Aware Masking for Sleeve-Length Transfer in CatVTON

CS 6180 final project, Group 3: Ben Li, Xuelan Lin, Siting Wen.

We study how the mask given to CatVTON affects sleeve-length transfer on VITON-HD. We compare the dataset's default mask with a target-garment-aware mask (Method B), first with frozen CatVTON weights and then with LoRA-adapted weights. An equal-area control (A-eq) separates the effect of Method B's smaller mask from the effect of where it removes pixels.

## Headline result

On the held-out VITON-HD test split (200 unpaired and 100 paired cases per method, frozen CatVTON weights), Method B v1 lowers the preservation error (mean absolute pixel difference over background, hair, face and lower body) relative to the default mask:

| Split | Comparison | Mean improvement (MAE decrease) | 95% CI (cluster bootstrap) | Relative change in MAE |
| --- | --- | ---: | --- | ---: |
| unpaired | B v1 vs baseline | 0.001107 | [0.000636, 0.001672] | −6.15% |
| unpaired | B v1 + hands vs baseline | 0.001230 | [0.000759, 0.001789] | −6.84% |
| unpaired | B v1 vs A-eq (equal area) | −0.000220 | [−0.000808, 0.000265] | +1.32% |

Sleeve-length accuracy differences are statistically inconclusive. The equal-area control (A-eq), which removes the same number of pixels uniformly, does at least as well as Method B, so these results do not show that Method B's placement of the mask matters beyond its smaller area. All numbers, paired SSIM/LPIPS and the limitations are in [experiments/final_test/README.md](experiments/final_test/README.md). The table above comes from `experiments/final_test/unpaired/statistics/matched_comparisons.csv` (rows with `subset=all`, `metric=preservation_mae`).

**How it is produced.** CatVTON outputs (committed in `experiments/test_v1_outputs/`) are scored by one job, and the statistics are computed from its CSVs:
```bash
sbatch experiments/final_test/final_eval.sbatch          # per-case metrics, sleeve scores, aggregates -> results/final_test/
python3 -m evaluation.final_statistics                    # cluster bootstrap -> results/final_test/<split>/statistics/
```
The scored CSVs are committed in `experiments/final_test/`, so the statistics step can be rerun from the repo alone (no dataset or GPU needed; reproduces the committed files byte for byte):
```bash
python3 -m evaluation.final_statistics --root experiments/final_test
```
The chain from data to these numbers is: `splits/test_*.csv` → masks (`masks/method_b.py`, `masks/equal_area.py`; committed in `experiments/test_v1_inputs/` with parameters and commit hashes) → CatVTON (`catvton/make_catvton_inputs.py`, `catvton/explorer/run_catvton_folders.sbatch`) → SCHP parsing (`experiments/final_test/test_schp.sbatch`) → scoring (`final_eval.sbatch`) → statistics (`evaluation/final_statistics.py`).

## Data

- **VITON-HD** (Choi et al., "VITON-HD: High-Resolution Virtual Try-On via Misalignment-Aware Normalization", CVPR 2021). Download from the official repository, https://github.com/shadow2496/VITON-HD. It is licensed CC BY-NC 4.0 (non-commercial). It has 13,679 person/garment pairs at 768×1024, split 11,647 train / 2,032 test, each with a person image, garment image, garment mask, human parsing map (`image-parse-v3`), OpenPose keypoints and the agnostic mask that serves as our baseline mask. The dataset is not in this repo.
- **Our splits** (`splits/`, built by `dataset/create_splits.py`, seed 42): dev cases come from the official train split, test cases from the official test split. Persons were drawn from the 230 hand-labeled images in `annotations/garment_annotations.csv`.
- **Model weights** (downloaded from Hugging Face at run time): `zhengchong/CatVTON` (`vitonhd-16k-512` attention weights), `booksforcharlie/stable-diffusion-inpainting`, `stabilityai/sd-vae-ft-mse`. CatVTON's code is snapshotted in `catvton/upstream/` (CC BY-NC-SA 4.0, see `catvton/README.md`).

## Status

Done:
- Final held-out evaluation of all 1200 generated images, with zero evaluation failures
- Per-arm sleeve scoring, category and fallback analysis
- Matched-case statistical analysis with 10000 source-person cluster-bootstrap repetitions
- Final quantitative results documented in [experiments/final_test/](experiments/final_test/README.md)
- Blinded human validation of the automatic per-arm sleeve metric: 95.31% human-automatic agreement (kappa 0.9057), 100% human-human agreement on 56 jointly classifiable arms; see `experiments/dev_human_validation/`
- Dataset inventory, hand labels (230 images), and dev/test splits
- Sleeve-ratio script, checked against the hand labels
- Method B v0 masks for the 40 dev cases
- CatVTON input folders for the dev cases (baseline and Method B)
- CatVTON outputs for the 40 dev cases, baseline and Method B, with frozen weights (40/40 each; see step 6), scored in `experiments/dev_v0/`
- Training feasibility test (`catvton/train_spike.py`): LoRA fine-tuning runs and is stable on one V100
- Automatic evaluation pipeline: SSIM, LPIPS, preservation error, mask area and matched-case aggregation
- Preservation evaluation on all 40 unpaired development cases for baseline and Method B, with zero failures
- SCHP parsing and automatic sleeve-length evaluation on all 80 generated development images
- Category-level evaluation and continuous sleeve-ratio comparisons
- Preliminary development results recorded in [experiments/dev_v0/](experiments/dev_v0/README.md)
- Method B v1 chosen from a sweep of `--margin` and `--band` on the dev cases: margin 30 px, band 0.14 (results in `experiments/dev_v1_sweep/`)
- Dev check of Method B v1 with `--protect-hands`: no clipped cuffs or seams at the wrist; preservation error reduced by 4.4% relative to the baseline (`experiments/dev_v1_hands/`)
- Test input folders for Method B v1 and Method B v1 + hand protection, unpaired (200) and paired (100): `group3/catvton_input/{test_unpaired,test_paired}_{b_v1,b_v1_hands}`
- Equal-area masks for the test split (`masks/equal_area.py`), and the test input folders for the equal-area control and the baseline, unpaired (200) and paired (100): `group3/catvton/inputs/{test_unpaired,test_paired}_{eq_v1,baseline}`; the equal-area masks are committed in `experiments/test_v1_inputs/`
- CatVTON test outputs for the baseline, equal-area control, Method B v1 and Method B v1 + hand protection, using frozen weights: 200 unpaired and 100 paired cases per method. Outputs are recorded in `experiments/test_v1_outputs/`; scored in `experiments/final_test/`.
- LoRA fine-tuning pipeline (training masks for all training people, dev people excluded, LoRA inference that reuses CatVTON's `inference.py`); see "Fine-tuning (LoRA)" below
- LoRA fine-tune on Method B v1 + hands masks, checked on dev: worse than the frozen model (preservation MAE +6% vs frozen Method B v1 + hands, and one long-to-short case with long sleeves), so not used for the test split (`experiments/dev_lora_b_v1_hands/`)

Methods in the test run: baseline (default mask), Method B v1, Method B v1 + `--protect-hands`, and A-eq (the default mask eroded uniformly to Method B v1's area, per case). Method A (uniform dilation) was dropped.

In progress:
- LoRA fine-tune on the default masks (baseline), as the control for the effect of fine-tuning itself

Not done yet:
- Formal approval status of the written test analysis plan remains undocumented
- Final blinded human quality evaluation (omitted due to time constraints)
- A second Method B fine-tune with a random target sleeve class per training person, if the baseline fine-tune points to the training masks as the problem
- Per-arm width measurement (omitted due to time constraints)
- Dev check of the equal-area control (its test masks and runs went ahead without it)

## Repository layout

| Folder | Contents |
| --- | --- |
| `dataset/` | `prepare_dataset.py`, `annotate_garments.py`, `create_splits.py`, `compare_ratio_labels.py` |
| `masks/` | `sleeve_ratio.py`, `agnostic_mask.py`, `method_b.py`, `equal_area.py`, `view_masks.py` |
| `catvton/` | `make_catvton_inputs.py`, `train_spike.py`, the CatVTON code snapshot (`upstream/`), the Explorer scripts (`explorer/`: run scripts, `ab_sheet.py`, `schp_parse.py`), and its own `README.md` |
| `evaluation/` | `evaluate.py`, `aggregate_results.py`, `evaluate_sleeves.py`, `evaluate_per_arm.py`, `final_statistics.py`, `prepare_sleeve_validation.py`, `prepare_second_annotator.py`, `analyze_sleeve_validation.py`, `sleeve_annotation.html`, `visualize_preservation.py`, `metrics/reconstruction.py` (SSIM, LPIPS), `metrics/preservation.py` (preservation error, mask area) |
| `experiments/` | One folder per scored run, with result CSVs and a README (`dev_v0/`: baseline vs Method B v0; `dev_v1_sweep/`: the Method B v1 parameter sweep; `dev_v1_hands/`: the hand-protection dev check; `test_v1_inputs/`: the final Method B and equal-area test masks and their logs; `test_v1_outputs/`: the CatVTON test outputs; `dev_lora_b_v1_hands/`: the LoRA fine-tune on Method B v1 + hands masks; `dev_per_arm/`: per-arm sleeve scoring on dev; `dev_human_validation/`: blinded human check of the sleeve metric; `TEST_ANALYSIS_PLAN.md`: the analysis plan written before test scoring; `final_test/`: the scored test results, statistics and job scripts behind the headline result) |
| `tests/` | `test_metrics.py` (unit tests for the metrics on synthetic images) |
| `annotations/` | `dataset_inventory.csv` (13,679 VITON-HD samples), `garment_annotations.csv` (230 hand labels) |
| `splits/` | `dev_unpaired.csv` (40 cases), `dev_paired.csv` (10), `test_unpaired.csv` (200), `test_paired.csv` (100) |

`masks/method_b.py` imports `masks/sleeve_ratio.py`, so keep the two in the same folder. `evaluation/` is a Python package: run its scripts with `python3 -m evaluation.<name>` from the repo root, not by file path.

## Setup

- Python 3 with `numpy` and `Pillow` is enough for the dataset and mask scripts. They run on a CPU.
- CatVTON (including `catvton/train_spike.py`) has its own pinned environment and run instructions in `catvton/README.md`.
- The evaluation code needs `pip install -r requirements-eval.txt` (torch, scikit-image, lpips, pandas, pytest; exact versions in `requirements-eval-lock.txt`). It runs on a CPU; `--device cuda` speeds up LPIPS. Run the tests with `python3 -m pytest tests/`.
- The VITON-HD dataset is not in the repo. Scripts take it as `--dataset-root`, a folder containing `train/`, `test/`, `train_pairs.txt` and `test_pairs.txt`. Each of `train/` and `test/` needs `image`, `cloth`, `cloth-mask`, `image-parse-v3`, `openpose_json` and `agnostic-mask`.
- The team copy on Explorer is at `/courses/CS6180.202710/shared/final_proj/group3/viton_hd` (the group folder). Don't rely on `/scratch/li.b2/viton_hd`: `/scratch` is purged monthly.

Run every command from the repo root. Replace `<ROOT>` with the dataset root.

## Workflow

**1. Dataset inventory, labels and splits** (Ben)
```bash
python3 dataset/prepare_dataset.py --dataset-root <ROOT>
python3 dataset/annotate_garments.py --dataset-root <ROOT>      # builds an offline annotation page; export the labels as garment_annotations.csv
python3 dataset/create_splits.py                                 # reads annotations/, writes splits/ (seed 42)
```

**2. Sleeve ratio and comparison with the hand labels**
```bash
python3 masks/sleeve_ratio.py --inventory annotations/dataset_inventory.csv \
  --ids-csv annotations/garment_annotations.csv --garment-labels annotations/garment_annotations.csv \
  --dataset-root <ROOT> --output sleeve_ratios.csv --debug-dir sleeve_debug --debug-count 20
python3 dataset/compare_ratio_labels.py --ratios sleeve_ratios.csv --annotations annotations/garment_annotations.csv
```

**3. Check the re-implementation of VITON-HD's default mask**
```bash
python3 masks/agnostic_mask.py --split-csv splits/dev_unpaired.csv --dataset-root <ROOT>
```

**4. Build Method B masks and look at them**
```bash
python3 masks/method_b.py --split-csv splits/dev_unpaired.csv --dataset-root <ROOT> --output-dir method_b_dev
python3 masks/view_masks.py --split-csv splits/dev_unpaired.csv --dataset-root <ROOT> \
  --by-case --compare-mask-dir method_b_dev --n 12 --output method_b_view.png
```

**5. Build the CatVTON input folders** (one per mask set)
```bash
python3 catvton/make_catvton_inputs.py --split-csv splits/dev_unpaired.csv \
  --dataset-root <ROOT> --output-root catvton_in/dev_baseline --copy
python3 catvton/make_catvton_inputs.py --split-csv splits/dev_unpaired.csv \
  --dataset-root <ROOT> --mask-dir method_b_dev --output-root catvton_in/dev_method_b --copy
```

**6. Run CatVTON on each folder** (Siting). Run both folders in one job, so they get the same settings (same checkpoint, `--mixed_precision fp16`, batch size 4, seed 555), without `--eval_pair`:
```bash
sbatch /courses/CS6180.202710/shared/final_proj/group3/catvton/run_catvton_folders.sbatch \
  <baseline input folder> <output root>/dev_baseline <method B input folder> <output root>/dev_method_b
```
Outputs land in `<output folder>/vitonhd-512/unpaired/`, named by case ID. The `--repaint` flag is off in the current runs; whether to turn it on is undecided. Details are in `catvton/README.md`.

Dev runs done on 2026-12-04 (frozen weights): CatVTON read the input folders `/courses/CS6180.202710/shared/final_proj/group3/catvton/inputs/dev_baseline` and `/courses/CS6180.202710/shared/final_proj/group3/catvton/inputs/dev_method_b`, unzipped from `dev_baseline.zip` and `dev_method_b.zip` in `/courses/CS6180.202710/shared/final_proj/group3/catvton_input`. The masks it used are in each folder's `test/agnostic-mask/<case_id>_mask.png`: the VITON-HD default masks (renamed per case) in `dev_baseline`, and the Method B v0 masks, made before `--protect-hands` existed, in `dev_method_b`. The outputs are in `/courses/CS6180.202710/shared/final_proj/group3/catvton_output/dev_baseline/vitonhd-512/unpaired` and `/courses/CS6180.202710/shared/final_proj/group3/catvton_output/dev_method_b/vitonhd-512/unpaired` (40 JPEGs each, 384×512). Side-by-side sheets from `catvton/explorer/ab_sheet.py` are in `/courses/CS6180.202710/shared/final_proj/group3/catvton_output/ab_sheets`, one per 10 cases; each row shows the person, the target garment, both masks and both results. The Method B masks differ from the default mask in all 40 cases and cover 91% of its area on average (mean of the per-case ratios).

Test runs done on 2026-12-07 (frozen weights): the baseline and the equal-area control on the test split. `masks/equal_area.py` builds both input folders from the Method B v1 input folders (CPU job, CatVTON environment, which has OpenCV):
```bash
G=/courses/CS6180.202710/shared/final_proj/group3
python3 masks/equal_area.py --dataset-root $G/viton_hd --out-dir $G/catvton/equal_area --inputs-dir $G/catvton/inputs \
  $G/catvton_input/test_unpaired_b_v1 $G/catvton_input/test_paired_b_v1
```
For each split it writes `test_<split>_baseline` (the dataset's masks, one per case) and `test_<split>_eq_v1` (equal-area masks) in `--inputs-dir`, both with the Method B folder's pair list in the same order, and `test_<split>_areas.csv` in `--out-dir` (per case: default, Method B and equal-area areas, erosion depth, IoU of the equal-area mask with Method B's). CatVTON then ran on these folders with the step 6 `sbatch` command, all in one job. Outputs: `group3/catvton_output/test_v1_compare/{unpaired,paired}_{baseline,eq_v1}/vitonhd-512/unpaired/<case_id>.jpg` (200, 200, 100 and 100 JPEGs, 384×512), same settings as the Method B v1 runs. The equal-area masks with their area CSVs are committed in `experiments/test_v1_inputs/`, and the outputs in `experiments/test_v1_outputs/`. Scored in `experiments/final_test/` (see step 10).

**7. Evaluate** (one CSV per method, then one comparison)
```bash
python3 -m evaluation.evaluate --split-csv splits/dev_unpaired.csv --dataset-root <ROOT> \
  --generated-dir <baseline_outputs> --method baseline --output-csv results/dev_baseline.csv
python3 -m evaluation.evaluate --split-csv splits/dev_unpaired.csv --dataset-root <ROOT> \
  --generated-dir <method_b_outputs> --method method_b --mask-dir method_b_dev --output-csv results/dev_method_b.csv
python3 -m evaluation.aggregate_results --split-csv splits/dev_unpaired.csv \
  --input-csvs results/dev_baseline.csv results/dev_method_b.csv --baseline baseline --output-dir results/dev_summary
```
`evaluate.py` expects generated images named `<case_id>.png` (or `.jpg`) and, with `--mask-dir`, masks named `<case_id>_mask.png`. The baseline's mask area is read from the dataset's `agnostic-mask` files. SSIM and LPIPS are computed only for paired cases. Preservation error is the mean absolute pixel difference over background, hair, face, pants, legs and shoes from the source parse map; arms and hands are not included. `aggregate_results.py` compares methods only on cases that succeeded for every method and reports the failure counts in `failure_summary.csv`.

On Explorer, the Method B masks of the dev run are in `/courses/CS6180.202710/shared/final_proj/group3/catvton/inputs/dev_method_b/test/agnostic-mask`, so `--mask-dir` can point there. The dev results are in `experiments/dev_v0/README.md`.

**8. Automatic sleeve-length evaluation** (Ben)

First, generate SCHP LIP parsing maps from the CatVTON outputs
using `catvton/explorer/schp_parse.py` in the shared CatVTON
environment. See `catvton/README.md` for environment setup.

Then activate the evaluation environment and run:

```bash
python3 -m evaluation.evaluate_sleeves --split-csv splits/dev_unpaired.csv \
  --dataset-root <ROOT> --parse-dir <baseline_parses> \
  --method baseline --output-csv results/dev_baseline_sleeves.csv

python3 -m evaluation.evaluate_sleeves --split-csv splits/dev_unpaired.csv \
  --dataset-root <ROOT> --parse-dir <method_b_parses> \
  --method method_b --output-csv results/dev_method_b_sleeves.csv
```

The evaluator estimates sleeve length from SCHP parsing maps
and source OpenPose keypoints, scaled to the generated image
resolution.

It reports:
- Sleeve accuracy: correct classifications among measurable cases.
- Measurement coverage: measurable cases divided by all cases.
- Verified correct rate: automatically correct cases divided by all cases.

Automatic classifications require human validation because
segmentation errors, missing keypoints and limited arm visibility
can produce incorrect or unmeasurable results.

**9. Early development results (Method B v0; superseded by v1 and the test run, see step 10)**

| Metric | Baseline | Method B v0 |
| --- | ---: | ---: |
| Preservation MAE | 0.019432 | 0.017944 |
| Mask area ratio | 31.91% | 28.85% |
| Automatic sleeve accuracy | 94.74% | 94.74% |
| Sleeve measurement coverage | 95.00% | 95.00% |
| Verified correct rate | 90.00% | 90.00% |

Method B reduces mean preservation MAE by 7.66% and mean
mask area by 9.61% relative to the baseline. It achieves lower
preservation error in 31 of 40 cases, with no observed reduction
in automatic sleeve accuracy.

These are preliminary development-set results, not evidence
of statistical equivalence or held-out test performance.

See [experiments/dev_v0/README.md](experiments/dev_v0/README.md)
for detailed results, category-level comparisons and failure analysis.

**10. Final test evaluation** (frozen weights, four methods, test split)

SCHP parsing of the test outputs (`experiments/final_test/test_schp.sbatch`), then all metrics and aggregates in one job, then the statistics:
```bash
sbatch experiments/final_test/test_schp.sbatch
sbatch experiments/final_test/final_eval.sbatch
python3 -m evaluation.final_statistics            # or --root experiments/final_test for the committed CSVs
```
Both job scripts hold the exact paths used on Explorer. Results, the evaluation commit and the environment used are in `experiments/final_test/`; see "Headline result" above.

**Training feasibility test** (GPU node, CatVTON environment)
```bash
python3 catvton/train_spike.py --data-root <ROOT> --steps 2 --sanity-n 1 --sanity-steps 5   # smoke test
python3 catvton/train_spike.py --data-root <ROOT> --steps 50 --out-dir <out>
```

**Fine-tuning (LoRA)** (run from the repo root on Explorer; `G=/courses/CS6180.202710/shared/final_proj/group3`)

Training pairs are each training person with their own garment. The dev people and their target garments are left out (`--exclude-csv splits/dev_unpaired.csv splits/dev_paired.csv`), since dev is used to judge the fine-tuned models.

1. Masks for every training person (skip for the baseline fine-tune, which uses the dataset's masks). Ten CPU jobs; sleeve class per person from the sleeve-ratio rule, then `method_b.py` with any extra options:
   ```bash
   sbatch masks/train_masks.sbatch $G/train_masks/b_v1_hands --protect-hands
   mkdir -p $G/train_masks/b_v1_hands/all && mv $G/train_masks/b_v1_hands/part*/*_mask.png $G/train_masks/b_v1_hands/all/
   ```
2. Train (one GPU job; 4000 steps, batch 4, LoRA rank 16, lr 1e-4 by default):
   ```bash
   sbatch catvton/explorer/train_lora.sbatch $G/lora/b_v1_hands $G/train_masks/b_v1_hands/all   # Method B + hands
   sbatch catvton/explorer/train_lora.sbatch $G/lora/default default                            # baseline masks
   ```
3. Inference with the fine-tuned weights, same settings as `run_catvton_folders.sbatch`:
   ```bash
   sbatch catvton/explorer/run_lora_folders.sbatch $G/lora/b_v1_hands/lora_spike.pt <input folder> <output folder>
   ```
   With `none` instead of a weights file it runs CatVTON unchanged. On the cluster this is not byte-identical to `run_catvton_folders.sbatch` (GPU rounding over 50 steps, median 0.27/255 per image), but the scores are the same to 5 decimals, so the two are comparable.

Results so far: `experiments/dev_lora_b_v1_hands/` (fine-tune on Method B v1 + hands masks; worse than the frozen model on dev).

## Scripts

| Script | What it does |
| --- | --- |
| `dataset/prepare_dataset.py` | Lists every VITON-HD sample and checks that its files exist |
| `dataset/annotate_garments.py` | Builds an offline page for hand-labeling person and garment sleeve length |
| `dataset/create_splits.py` | Builds the dev/test case lists from the inventory and hand labels |
| `dataset/compare_ratio_labels.py` | Compares sleeve ratios with the hand labels and reports agreement by flag group |
| `masks/sleeve_ratio.py` | Computes a sleeve-to-arm ratio per person from the parse map and keypoints, with flags |
| `masks/agnostic_mask.py` | Re-implements VITON-HD's agnostic mask and measures its IoU against the dataset's masks |
| `masks/method_b.py` | Method B (v1 defaults): starts from the dataset mask and removes pixels (`--protect-hands` for the hand-protection variant) |
| `masks/equal_area.py` | Equal-area control: shrinks the dataset mask evenly to the Method B mask's pixel count, per case; writes the baseline and equal-area CatVTON input folders with the Method B folder's pair list, and a per-case area CSV |
| `masks/view_masks.py` | Overlays masks on person images in a contact sheet. With `--by-case`, `--mask-dir` and `--compare-mask-dir` are read per case (`<case_id>_mask.png`); `--category` shows one category only |
| `catvton/make_catvton_inputs.py` | Builds the folder that CatVTON's `inference.py` reads |
| `catvton/train_spike.py` | Fine-tunes CatVTON (LoRA or self-attention) on training people with their own garments; `--mask-dir` for other masks, `--exclude-csv` to leave split people out; reports memory, time per step, loss and before/after samples, saves `<mode>_spike.pt` + `.json` |
| `catvton/lora.py` | The LoRA layers, shared by training and inference; saves and loads the weights |
| `catvton/infer_lora.py` | Runs CatVTON's own `inference.py` with fine-tuned weights loaded (`--lora`); without `--lora` it is unchanged |
| `catvton/explorer/train_lora.sbatch` | GPU job for a LoRA fine-tune (dev people excluded) |
| `catvton/explorer/run_lora_folders.sbatch` | Like `run_catvton_folders.sbatch`, with fine-tuned weights |
| `masks/make_train_cases.py` | Case list of training people (own garment, sleeve class from the sleeve-ratio rule) for making training masks with `method_b.py` |
| `masks/train_masks.sbatch` | Ten parallel CPU jobs that make Method B masks for every training person |
| `catvton/explorer/run_catvton.sbatch` | Runs the group's CatVTON on the first N VITON-HD test pairs (paired setting), as a quick check |
| `catvton/explorer/run_catvton_folders.sbatch` | Runs the group's CatVTON on one or more input folders in one job (unpaired, same settings for every folder) |
| `catvton/explorer/ab_sheet.py` | Side-by-side sheets of the baseline and Method B runs: person, target garment, both masks and both results |
| `catvton/explorer/schp_parse.py` | SCHP human parsing (LIP labels) for a folder of images, for example CatVTON outputs, without compiling SCHP's CUDA extension |
| `evaluation/evaluate.py` | Scores one method's outputs per case (SSIM, LPIPS, preservation error, mask area) |
| `evaluation/aggregate_results.py` | Combines per-method results on matched cases and compares each method with the baseline |
| `evaluation/evaluate_sleeves.py` | Estimates generated sleeve length from SCHP parsing maps and source keypoints; reports accuracy and measurement coverage |
| `evaluation/evaluate_per_arm.py` | Scores every measurable arm independently and reports sleeve accuracy and coverage |
| `evaluation/final_statistics.py` | Matched-case comparisons with a source-person cluster bootstrap (10,000 repetitions, seed 0), fallback subsets and failure counts for the final test run (`--root` picks the folder of scored CSVs) |
| `evaluation/prepare_sleeve_validation.py` | Builds the blinded image set for the human check of the sleeve metric |
| `evaluation/prepare_second_annotator.py` | Draws the stratified subset for the second annotator (seed 42) |
| `evaluation/sleeve_annotation.html` | Offline page used to label the validation images |
| `evaluation/analyze_sleeve_validation.py` | Human-vs-automatic and human-vs-human agreement, Cohen's kappa and confusion tables (`experiments/dev_human_validation/`) |
| `evaluation/visualize_preservation.py` | Visualizes source-derived preservation regions used for evaluation |

## Conventions

- **Sleeve classes:** short is a sleeve-to-arm ratio of 0.5 or less (including sleeveless). Long is above 0.5 (including 3/4). Hand labels use sleeveless, short, medium and long.
- **Default mask:** the `agnostic-mask` files shipped with VITON-HD, not an AutoMasker output. Method B only removes pixels from it.
- **Method B parameters (v1, frozen on the dev split):** target sleeve end 0.40 for short and 1.0 (the wrist) for long, arm-band half-width 0.14 of arm length, margin 30 pixels; these are the defaults of `method_b.py`. Version 0 used margin 15 (`--margin 15`). Do not change them before the test runs.
- **Hand protection (optional, off by default):** `method_b.py --protect-hands` also removes hand pixels beyond the wrist from the mask (`--hand-gap`, default 0.05 of arm length, is kept past the wrist for the cuff). Garment pixels are never removed. On the 40 dev cases it removed hand pixels in 29, including 4 short-to-short cases, probably where the hand lies inside the torso zone or next to the garment. On the dev CatVTON check (v1 masks) it clipped no cuffs and left no visible seams at the wrist, and it kept wrist details such as bracelets that the other masks lose (dev cases 21 and 28). It is one of the four methods in the test run.
- **Fallback:** if one arm's keypoints are unusable, that side keeps the default mask. If both arms or the shoulder or hip points are unusable, the whole pair uses the default mask. Fallbacks are logged in `method_b_log.csv`. Target labels: sleeveless counts as short; medium has no target sleeve end and also falls back to the default mask (this only occurs in the paired splits, which use the raw hand labels). Test fallbacks: unpaired 16 of 200 full and 38 one-sided; paired 17 of 100 full (9 of them medium targets) and 20 one-sided.
- **Equal-area control (A-eq):** per case, the default mask shrunk evenly from its edge until it has exactly as many pixels as the Method B v1 mask: the pixels farthest from the edge are kept (Euclidean distance transform), ties from the top of the image down. It is matched to Method B v1, not to the hand-protection variant. On the test split the Method B v1 mask lies inside the default mask in all 300 cases, so the equal-area mask only loses pixels. Method B v1's area relative to the default mask (per-case median) is 0.82 for short-to-short, 0.99 for the other three unpaired categories and 0.92 for paired; in 19 of 200 unpaired and 17 of 100 paired cases Method B equals the default mask, and so does the equal-area mask. The equal-area mask matches Method B's area, not its pixels: their IoU has a median of 0.97 unpaired and 0.88 paired, minimum about 0.67. One erosion depth for all cases would not match: it takes about 18 px (at 768×1024) to match the mean area of short-to-short but 2–3 px for the other categories.
- **Case IDs:** cases are named `dev_unpaired_0001` and so on. Method B masks are per case (`<case_id>_mask.png`), because they depend on the target garment.

## What not to commit

Dataset images, generated masks, CatVTON outputs and weights stay out of the repo (see `.gitignore`). Keep them on the cluster in the group folder. Note that `.gitignore` ignores any folder named `data/`.

One exception: the final test-split inputs and outputs are committed as a record of the main experiment: the Method B and equal-area masks in `experiments/test_v1_inputs/` (about 4 KB each) and the CatVTON outputs in `experiments/test_v1_outputs/` (about 20 KB each). The repository is private; the outputs show VITON-HD models and must not be published. Dev and sweep masks and outputs are not committed; they can be rebuilt from the code and the settings in each experiment's README.

## License

`catvton/upstream/` is a snapshot of CatVTON's code, licensed CC BY-NC-SA 4.0. See `catvton/README.md` for where the snapshot comes from.

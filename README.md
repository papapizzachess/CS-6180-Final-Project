# Target-Garment-Aware Masking for Sleeve-Length Transfer in CatVTON

CS 6180 final project, Group 3: Ben Li, Xuelan Lin, Siting Wen.

We study how the mask given to CatVTON affects sleeve-length transfer on VITON-HD. We compare the dataset's default mask, a uniformly dilated mask, and a target-garment-aware mask (Method B), first with frozen CatVTON weights and then with LoRA-adapted weights.

## Status

Done:
- Dataset inventory, hand labels (230 images), and dev/test splits
- Sleeve-ratio script, checked against the hand labels
- Method B v0 masks for the 40 dev cases
- CatVTON input folders for the dev cases (baseline and Method B)

Not done yet:
- CatVTON outputs for baseline and Method B (no results to compare yet)
- Metrics code (the `evaluation/` folder is reserved for it)
- Method A, equal-area control, and the LoRA stage

## Repository layout

| Folder | Contents |
| --- | --- |
| `dataset/` | `prepare_dataset.py`, `annotate_garments.py`, `create_splits.py`, `compare_ratio_labels.py` |
| `masks/` | `sleeve_ratio.py`, `agnostic_mask.py`, `method_b.py`, `view_masks.py` |
| `catvton/` | `make_catvton_inputs.py`, the CatVTON code snapshot (`upstream/`), the Explorer run script (`explorer/`), and its own `README.md` |
| `annotations/` | `dataset_inventory.csv` (13,679 VITON-HD samples), `garment_annotations.csv` (230 hand labels) |
| `splits/` | `dev_unpaired.csv` (40 cases), `dev_paired.csv` (10), `test_unpaired.csv` (200), `test_paired.csv` (100) |
| `evaluation/` | Reserved for model evaluation code. Empty for now. |

`masks/method_b.py` imports `masks/sleeve_ratio.py`, so keep the two in the same folder.

## Setup

- Python 3 with `numpy` and `Pillow` is enough for everything except CatVTON itself. All scripts run on a CPU.
- CatVTON has its own pinned environment and run instructions in `catvton/README.md`.
- The VITON-HD dataset is not in the repo. Scripts take it as `--dataset-root`, a folder containing `train/`, `test/`, `train_pairs.txt` and `test_pairs.txt`. Each of `train/` and `test/` needs `image`, `cloth`, `cloth-mask`, `image-parse-v3`, `openpose_json` and `agnostic-mask`.
- The team copy on Explorer was at `/scratch/li.b2/viton_hd`. `/scratch` is purged monthly, so copy anything you need to keep to the group folder.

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

**6. Run CatVTON on each folder** (Siting). See `catvton/README.md`. Use the same settings for both runs (same checkpoint, `--mixed_precision fp16`, same batch size) and do not pass `--eval_pair`. Outputs land in `<output_dir>/vitonhd-512/unpaired/`, named by case ID. The `--repaint` flag is off in the current runs; whether to turn it on is undecided.

## Scripts

| Script | What it does |
| --- | --- |
| `dataset/prepare_dataset.py` | Lists every VITON-HD sample and checks that its files exist |
| `dataset/annotate_garments.py` | Builds an offline page for hand-labeling person and garment sleeve length |
| `dataset/create_splits.py` | Builds the dev/test case lists from the inventory and hand labels |
| `dataset/compare_ratio_labels.py` | Compares sleeve ratios with the hand labels and reports agreement by flag group |
| `masks/sleeve_ratio.py` | Computes a sleeve-to-arm ratio per person from the parse map and keypoints, with flags |
| `masks/agnostic_mask.py` | Re-implements VITON-HD's agnostic mask and measures its IoU against the dataset's masks |
| `masks/method_b.py` | Method B v0: starts from the dataset mask and removes pixels |
| `masks/view_masks.py` | Overlays masks on person images in a contact sheet |
| `catvton/make_catvton_inputs.py` | Builds the folder that CatVTON's `inference.py` reads |

## Conventions

- **Sleeve classes:** short is a sleeve-to-arm ratio of 0.5 or less (including sleeveless). Long is above 0.5 (including 3/4). Hand labels use sleeveless, short, medium and long.
- **Default mask:** the `agnostic-mask` files shipped with VITON-HD, not an AutoMasker output. Method B only removes pixels from it.
- **Method B v0 parameters:** target sleeve end 0.40 for short and 1.0 (the wrist) for long, arm-band half-width 0.14 of arm length, margin 15 pixels. These are starting values, to be tuned on the dev split only.
- **Fallback:** if one arm's keypoints are unusable, that side keeps the default mask. If both arms or the shoulder or hip points are unusable, the whole pair uses the default mask. Fallbacks are logged in `method_b_log.csv`.
- **Case IDs:** cases are named `dev_unpaired_0001` and so on. Method B masks are per case (`<case_id>_mask.png`), because they depend on the target garment.

## What not to commit

Dataset images, generated masks, CatVTON outputs and weights stay out of the repo (see `.gitignore`). Keep them on the cluster in the group folder. Note that `.gitignore` ignores any folder named `data/`.

## License

`catvton/upstream/` is a snapshot of CatVTON's code, licensed CC BY-NC-SA 4.0. See `catvton/README.md` for where the snapshot comes from.

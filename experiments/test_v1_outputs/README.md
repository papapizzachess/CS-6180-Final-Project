# CatVTON test-split outputs (final runs)

Date: 2026-12-07

CatVTON results for the test split, committed as a record of the main experiment (see "What not to commit" in the main README). The repository is public. These generated images depict VITON-HD models and were produced for course evaluation. Their public availability does not grant additional rights to use or redistribute them; any reuse or redistribution must comply with the applicable dataset and model licenses and underlying image rights.

| Folder | Method | Cases | Inputs |
| --- | --- | --- | --- |
| `test_unpaired_b_v1/` | Adp | 200 | `experiments/test_v1_inputs/test_unpaired_b_v1/` |
| `test_unpaired_b_v1_hands/` | Adp + hand protection | 200 | `experiments/test_v1_inputs/test_unpaired_b_v1_hands/` |
| `test_paired_b_v1/` | Adp | 100 | `experiments/test_v1_inputs/test_paired_b_v1/` |
| `test_paired_b_v1_hands/` | Adp + hand protection | 100 | `experiments/test_v1_inputs/test_paired_b_v1_hands/` |
| `test_unpaired_baseline/` | Baseline (default mask) | 200 | the dataset's own masks |
| `test_unpaired_eq_v1/` | Equal Area control (EQA) | 200 | `experiments/test_v1_inputs/test_unpaired_eq_v1/` |
| `test_paired_baseline/` | Baseline (default mask) | 100 | the dataset's own masks |
| `test_paired_eq_v1/` | Equal Area control (EQA) | 100 | `experiments/test_v1_inputs/test_paired_eq_v1/` |

The baseline and EQA outputs come from a separate job with the same settings; on Explorer they are in `group3/catvton_output/test_v1_compare/{unpaired,paired}_{baseline,eq_v1}/vitonhd-512/unpaired/` (the Explorer path in the list below is for the Adp folders).

- Files: `<case_id>.jpg`, 384×512, one per case of `splits/test_unpaired.csv` or `splits/test_paired.csv` (checked: names match the split exactly).
- Settings: frozen CatVTON (`zhengchong/CatVTON`, vitonhd-16k-512), base model `booksforcharlie/stable-diffusion-inpainting`, fp16, batch size 4, seed 555, 50 steps, guidance 2.5, repaint off; run with `catvton/explorer/run_catvton_folders.sbatch` (one fresh `inference.py` per folder, so every method gets the same noise per case).
- Paired cases ran in the unpaired setting with each person's own garment as the target (no `--eval_pair`).
- On Explorer the same files are in `group3/catvton_output/<folder>/vitonhd-512/unpaired/`.

Not yet scored. The test analysis plan (main comparison, sleeve scoring rule, focus categories, all cases and non-fallback cases) is to be written down before scoring.

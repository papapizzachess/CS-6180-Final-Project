# Method B test-split masks (final inputs)

Date: 2026-12-07

These are the exact Method B masks the test-split CatVTON runs used. They are committed as a record of the main experiment's inputs (see "What not to commit" in the main README). Masks are 768×1024 PNGs, white = region CatVTON may repaint, one per case: `<case_id>_mask.png`.

## Folders

| Folder | Method | Cases | Made with |
| --- | --- | --- | --- |
| `test_unpaired_b_v1/` | Method B v1 | 200 (`splits/test_unpaired.csv`) | `method_b.py`, commit 7c3f6a0 |
| `test_unpaired_b_v1_hands/` | Method B v1 + hand protection | 200 | `method_b.py --protect-hands`, commit 7c3f6a0 |
| `test_paired_b_v1/` | Method B v1 | 100 (`splits/test_paired.csv`) | `method_b.py`, commit 848796c |
| `test_paired_b_v1_hands/` | Method B v1 + hand protection | 100 | `method_b.py --protect-hands`, commit 848796c |

All use the v1 defaults (target sleeve end 0.40 short / 1.0 long, band 0.14, margin 30 px; hand gap 0.05). Commit 848796c only adds the sleeveless-to-short label mapping, which affects the paired splits only (the unpaired splits use short and long labels), so the unpaired masks are what 848796c would also produce. Each folder has `params.txt` and the `method_b_log.csv` written by `method_b.py`.

The baseline uses the dataset's own masks unchanged, and A-eq has its own folder.

## Fallbacks (from `method_b_log.csv`)

| Status | Unpaired | Paired |
| --- | ---: | ---: |
| ok | 146 | 63 |
| ok_one_arm_fallback (default mask on one side) | 38 | 20 |
| fallback_missing_arm_keypoint (default mask) | 14 | 6 |
| fallback_missing_torso_keypoint (default mask) | 2 | 2 |
| fallback_unsupported_target (default mask; medium target) | 0 | 9 |

Fallback cases stay in the test set for every method. Results should be reported on all cases and on the cases without a full fallback, with these counts.

## Checks

- Every folder has one mask per case of its split, and its log lists exactly those cases.
- Every hand-protection mask lies inside the matching v1 mask. Hand pixels were removed in 138 of 200 unpaired and 42 of 100 paired cases.

## Where the runs are (Explorer, `group3/`)

- CatVTON input folders (same masks, copied per case, plus person and garment images): `catvton_input/<folder name>/`
- CatVTON outputs: `catvton_output/<folder name>/vitonhd-512/unpaired/<case_id>.jpg`, made with `catvton/explorer/run_catvton_folders.sbatch` (fp16, batch 4, seed 555, 50 steps, guidance 2.5, repaint off)

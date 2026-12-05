#!/bin/bash
#SBATCH --job-name=catvton-folders
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --account=cs6180.202710
#SBATCH --output=/home/%u/catvton-folders-%j.log
# Group 3's shared CatVTON, unpaired setting (no --eval_pair), on input folders built by catvton/make_catvton_inputs.py.
# Usage: sbatch /courses/CS6180.202710/shared/final_proj/group3/catvton/run_catvton_folders.sbatch <input folder> <output folder> [<input folder> <output folder> ...]
# The folders run one after another in this one job with the same settings: same checkpoint, fp16, batch size 4, seed 555.
# With the same pair list in the same order, every case also starts from the same random noise in each folder.
# An input folder holds test_pairs_unpaired.txt and test/{image,cloth,agnostic-mask}.
# Results: <output folder>/vitonhd-512/unpaired/<case_id>.jpg. A rerun into the same output folder overwrites them.
set -e
SHARED=/courses/CS6180.202710/shared/final_proj/group3/catvton
if [ $# -lt 2 ] || [ $(($# % 2)) -ne 0 ]; then
  echo "Usage: sbatch $SHARED/run_catvton_folders.sbatch <input folder> <output folder> [<input folder> <output folder> ...]"
  exit 1
fi
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 HF_HOME=$SHARED/hf_cache HF_HUB_OFFLINE=1
source "$SHARED/env/bin/activate"
cd "$SHARED/CatVTON"
SUMMARY=""
while [ $# -ge 2 ]; do
  IN=$1 OUT=$2
  shift 2
  echo "== $(date '+%F %T') $IN -> $OUT/vitonhd-512/unpaired"
  python inference.py --dataset_name vitonhd --data_root_path "$IN" --output_dir "$OUT" \
    --base_model_path booksforcharlie/stable-diffusion-inpainting \
    --mixed_precision fp16 --batch_size 4 --dataloader_num_workers 4 --seed 555
  chmod -R a+rX "$OUT" 2>/dev/null || true
  N=$(grep -c . "$IN/test_pairs_unpaired.txt" || true)
  GOT=$(cut -d' ' -f1 "$IN/test_pairs_unpaired.txt" | while read -r f; do if [ -f "$OUT/vitonhd-512/unpaired/$f" ]; then echo "$f"; fi; done | wc -l)
  SUMMARY="$SUMMARY $(basename "$OUT") $((GOT))/$N,"
done
echo "DONE:${SUMMARY%,} images (CatVTON from $SHARED)"

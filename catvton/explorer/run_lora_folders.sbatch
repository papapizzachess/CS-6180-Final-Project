#!/bin/bash
#SBATCH --job-name=catvton-lora
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --account=cs6180.202710
#SBATCH --output=/home/%u/catvton-lora-%j.log
# Like run_catvton_folders.sbatch, but with fine-tuned weights: the group's CatVTON, unpaired setting, same
# settings (fp16, batch 4, seed 555), one fresh run per folder, through catvton/infer_lora.py.
# Usage, from the repo root (group3/final_project):
#   sbatch catvton/explorer/run_lora_folders.sbatch <weights .pt|none> <input folder> <output folder> [<input> <output> ...]
# With "none" no weights are loaded, which must reproduce run_catvton_folders.sbatch outputs exactly (a check).
# Results: <output folder>/vitonhd-512/unpaired/<case_id>.jpg
set -e
SHARED=/courses/CS6180.202710/shared/final_proj/group3/catvton
WEIGHTS=${1:?usage: sbatch catvton/explorer/run_lora_folders.sbatch <weights .pt|none> <input> <output> [...]}
shift
if [ $# -lt 2 ] || [ $(($# % 2)) -ne 0 ]; then echo "Need pairs of <input folder> <output folder>"; exit 1; fi
REPO=$SLURM_SUBMIT_DIR
LORA_ARG=""; [ "$WEIGHTS" != "none" ] && LORA_ARG="--lora $(readlink -f "$WEIGHTS")"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 HF_HOME=$SHARED/hf_cache HF_HUB_OFFLINE=1
source "$SHARED/env/bin/activate"
cd "$SHARED/CatVTON"
echo "repo commit $(git -C "$REPO" rev-parse --short HEAD); weights: $WEIGHTS"
SUMMARY=""
while [ $# -ge 2 ]; do
  IN=$1 OUT=$2
  shift 2
  echo "== $(date '+%F %T') $IN -> $OUT/vitonhd-512/unpaired"
  python "$REPO/catvton/infer_lora.py" $LORA_ARG --catvton "$SHARED/CatVTON" \
    --dataset_name vitonhd --data_root_path "$IN" --output_dir "$OUT" \
    --base_model_path booksforcharlie/stable-diffusion-inpainting \
    --mixed_precision fp16 --batch_size 4 --dataloader_num_workers 4 --seed 555
  chmod -R g+rX "$OUT" 2>/dev/null || true
  N=$(grep -c . "$IN/test_pairs_unpaired.txt" || true)
  GOT=$(cut -d' ' -f1 "$IN/test_pairs_unpaired.txt" | while read -r f; do if [ -f "$OUT/vitonhd-512/unpaired/$f" ]; then echo "$f"; fi; done | wc -l)
  SUMMARY="$SUMMARY $(basename "$OUT") $((GOT))/$N,"
done
echo "DONE:${SUMMARY%,} images (weights: $WEIGHTS)"

#!/bin/bash
#SBATCH --job-name=train-lora
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --account=cs6180.202710
#SBATCH --output=/home/%u/train-lora-%j.log
# LoRA fine-tuning of CatVTON with catvton/train_spike.py, leaving the dev people and garments out of training.
# Usage, from the repo root (group3/final_project):
#   sbatch catvton/explorer/train_lora.sbatch <output folder> [<mask folder>] [extra train_spike.py options]
# <mask folder>: <person stem>_mask.png for every training person (e.g. Method B masks from
# masks/train_masks.sbatch); use "default" for the dataset's own masks (the baseline fine-tune).
# Defaults: 4000 steps, batch 4, LoRA rank 16, lr 1e-4, seed 0, 4 sanity cases. Writes lora_spike.pt and
# lora_spike.json (load with catvton/infer_lora.py), loss_curve.csv and sanity.png to <output folder>.
# The Python environment defaults to ~/catvton-env; set VENV to use another one.
set -e
OUT=${1:?usage: sbatch catvton/explorer/train_lora.sbatch <output folder> [<mask folder>|default] [options]}
MASKS=${2:-default}
shift; [ $# -gt 0 ] && shift
ROOT=${ROOT:-/courses/CS6180.202710/shared/final_proj/group3/viton_hd}
source "${VENV:-$HOME/catvton-env}/bin/activate"
export PYTHONNOUSERSITE=1 HF_HOME=${HF_HOME:-$HOME/hf_cache}
cd "$SLURM_SUBMIT_DIR"
git rev-parse --short HEAD
MASK_ARG=""; [ "$MASKS" != "default" ] && MASK_ARG="--mask-dir $MASKS"
python catvton/train_spike.py --data-root "$ROOT" --out-dir "$OUT" $MASK_ARG \
  --exclude-csv splits/dev_unpaired.csv splits/dev_paired.csv \
  --steps 4000 --batch-size 4 --sanity-n 4 "$@"
echo DONE

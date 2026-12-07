#!/bin/bash
#SBATCH --job-name=train-masks
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --array=0-9
#SBATCH --output=/home/%u/train-masks-%A_%a.log
# Method B training masks for every VITON-HD training person, in 10 parallel parts (one array task each).
# Usage, from the repo root:
#   sbatch masks/train_masks.sbatch <output folder> [extra method_b.py options, e.g. --protect-hands]
# Each task writes <output folder>/part<i>/ (masks + method_b_log.csv) and <output folder>/cases_part<i>.csv.
# When all 10 tasks are done, merge the masks into one folder for train_spike.py --mask-dir:
#   mkdir -p <output folder>/all && mv <output folder>/part*/*_mask.png <output folder>/all/
# The Python environment defaults to ~/sleeve-env (numpy and Pillow); set VENV to use another one.
set -e
OUT=${1:?usage: sbatch masks/train_masks.sbatch <output folder> [method_b.py options]}
shift
ROOT=${ROOT:-/courses/CS6180.202710/shared/final_proj/group3/viton_hd}
source "${VENV:-$HOME/sleeve-env}/bin/activate"
cd "$SLURM_SUBMIT_DIR"
i=$SLURM_ARRAY_TASK_ID
mkdir -p "$OUT"
echo "commit $(git rev-parse --short HEAD); options: $*" > "$OUT/params_part$i.txt"
python3 masks/make_train_cases.py --dataset-root "$ROOT" --output "$OUT/cases_part$i.csv" --parts 10 --part "$i"
python3 masks/method_b.py --split-csv "$OUT/cases_part$i.csv" --dataset-root "$ROOT" --output-dir "$OUT/part$i" "$@"
echo DONE

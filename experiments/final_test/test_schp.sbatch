#!/bin/bash
#SBATCH --job-name=test_schp
#SBATCH --partition=courses-gpu
#SBATCH --account=cs6180.202710
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/li.b2/final_project/logs/test_schp_%j.log

set -euo pipefail

G=/courses/CS6180.202710/shared/final_proj/group3
P=/scratch/li.b2/final_project
C=$G/catvton

cd "$P"

unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

PYTHON="$C/env/bin/python"

echo "Git commit: $(git rev-parse HEAD)"
echo "Start: $(date)"

nvidia-smi

for split in unpaired paired; do
    for method in baseline eq_v1; do

        name="test_${split}_${method}"

        echo "Processing $name"

        "$PYTHON" catvton/explorer/schp_parse.py \
            --input "$P/experiments/test_v1_outputs/$name" \
            --output "$P/results/test_parses/$name" \
            --checkpoint "$C/SCHP/exp-schp-201908261155-lip.pth" \
            --catvton "$C/CatVTON" \
            --device cuda

    done
done

echo "All remaining SCHP maps generated."
echo "End: $(date)"

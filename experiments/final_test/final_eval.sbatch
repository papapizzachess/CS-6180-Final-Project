#!/bin/bash
#SBATCH --job-name=final_eval
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/li.b2/final_project/logs/final_eval_%j.log

set -eo pipefail

P=/scratch/li.b2/final_project
G=/courses/CS6180.202710/shared/final_proj/group3

cd "$P"

source ~/viton-eval-env/bin/activate

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1

DATA="$G/viton_hd"
IMAGES="$P/experiments/test_v1_outputs"
MASKS="$P/experiments/test_v1_inputs"
PARSES="$P/results/test_parses"
OUT="$P/results/final_test"

mkdir -p "$OUT"

echo "Start: $(date)"
echo "Git commit: $(git rev-parse HEAD)"

for split in unpaired paired; do

    mkdir -p "$OUT/$split"

    for method in baseline eq_v1 b_v1 b_v1_hands; do

        name="test_${split}_${method}"

        echo "================================="
        echo "Image evaluation: $name"
        echo "================================="

        mask_args=()

        if [ "$method" != "baseline" ]; then
            mask_args=(--mask-dir "$MASKS/$name")
        fi

        python3 -u -m evaluation.evaluate \
            --split-csv "splits/test_${split}.csv" \
            --dataset-root "$DATA" \
            --generated-dir "$IMAGES/$name" \
            --method "$method" \
            --output-csv "$OUT/$split/${method}_metrics.csv" \
            --device cpu \
            "${mask_args[@]}"

        echo "================================="
        echo "Sleeve evaluation: $name"
        echo "================================="

        python3 -u -m evaluation.evaluate_sleeves \
            --split-csv "splits/test_${split}.csv" \
            --dataset-root "$DATA" \
            --parse-dir "$PARSES/$name" \
            --method "$method" \
            --output-csv "$OUT/$split/${method}_sleeves.csv"

    done

    echo "Aggregating image metrics: $split"

    python3 -m evaluation.aggregate_results \
        --input-csvs "$OUT/$split/"*_metrics.csv \
        --split-csv "splits/test_${split}.csv" \
        --baseline baseline \
        --output-dir "$OUT/$split/aggregate"

    echo "Aggregating per-arm sleeves: $split"

    python3 -m evaluation.evaluate_per_arm \
        --input-csvs "$OUT/$split/"*_sleeves.csv \
        --output-dir "$OUT/$split/per_arm"

done

echo "All automatic test evaluations completed."
echo "End: $(date)"

#!/bin/bash
#SBATCH --job-name=catvton
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --account=cs6180.202710
#SBATCH --output=/home/%u/catvton-%j.log
# Group 3's shared CatVTON in the CS6180 course folder.
# Usage: sbatch /courses/CS6180.202710/shared/final_proj/group3/catvton/run_catvton.sbatch [number_of_pairs]
# Default is 20 pairs. For many more pairs, also ask for more time: sbatch --time=HH:MM:SS <this script> N
set -e
SHARED=/courses/CS6180.202710/shared/final_proj/group3/catvton
N=${1:-20}
DATA=$HOME/catvton_data/vitonhd_$N
OUT=$HOME/catvton_out/vitonhd_$N
mkdir -p "$DATA" "$OUT"
ln -sfn /courses/CS6180.202710/shared/final_proj/group3/viton_hd/test "$DATA/test"
head -n "$N" /courses/CS6180.202710/shared/final_proj/group3/viton_hd/test_pairs.txt > "$DATA/test_pairs_unpaired.txt"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 HF_HOME=$SHARED/hf_cache HF_HUB_OFFLINE=1
source "$SHARED/env/bin/activate"
cd "$SHARED/CatVTON"
python inference.py --dataset vitonhd --data_root_path "$DATA" --output_dir "$OUT" \
  --base_model_path booksforcharlie/stable-diffusion-inpainting \
  --mixed_precision fp16 --batch_size 4 --dataloader_num_workers 4 --eval_pair
echo "DONE: $(ls "$OUT/vitonhd-512/paired" | wc -l) images in $OUT/vitonhd-512/paired (CatVTON from $SHARED)"

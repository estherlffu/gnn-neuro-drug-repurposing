#!/bin/bash
#SBATCH --job-name=gnn-prep-rand
#SBATCH --partition=hopperweek
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=/local/scratch/kkim636/gnn-neuro/outputs/logs/%x_%j.out
#SBATCH --error=/local/scratch/kkim636/gnn-neuro/outputs/logs/%x_%j.err

set -euo pipefail
source /local/scratch/kkim636/miniconda3/etc/profile.d/conda.sh
conda activate /local/scratch/kkim636/envs/gnn-neuro
cd /local/scratch/kkim636/gnn-neuro
mkdir -p outputs/logs

python -u scripts/prepare_random_matched.py \
  --config configs/default.yaml \
  --out outputs/graph_random_matched \
  --shared-split-dir outputs/shared_split

echo done

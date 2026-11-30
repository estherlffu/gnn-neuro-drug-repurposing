#!/bin/bash
# Size-matched random prune → train RotatE+R-GCN → 79-disease eval
# Requires outputs/shared_split/ from prepare_comparison already.
set -euo pipefail
cd /local/scratch/kkim636/gnn-neuro

PREP=$(sbatch --parsable scripts/job_prepare_random_matched.sh)
echo "prepare random-matched = $PREP"

TRAIN=$(sbatch --dependency=afterok:"$PREP" --parsable \
  --job-name=gnn-train-rand-matched \
  --export=ALL,GRAPH=outputs/graph_random_matched/kg_index.pt,OUT=outputs/runs_random_matched \
  scripts/job_train.sh)
echo "train random-matched = $TRAIN"

EVAL=$(sbatch --dependency=afterok:"$TRAIN" --parsable \
  --job-name=gnn-eval-rand79 \
  --export=ALL,GRAPH=outputs/graph_random_matched/kg_index.pt,RUNS=outputs/runs_random_matched,OUT_NAME=metrics_INDICATION_seed_diseases.json \
  scripts/job_eval_only.sh)
echo "eval random-matched 79 = $EVAL"

squeue -u kkim636

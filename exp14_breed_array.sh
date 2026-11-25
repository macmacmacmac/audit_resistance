#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=96g
#SBATCH --gres=gpu:1
# Exp14b breeding as a throttled Slurm array: task i breeds line i (0-based) of LIST, a whitespace file
# "LINEAGE PARENT SEED" per line, with exp14_selftrain_job.sh (3 rounds, 400 training prompts).
# Usage: sbatch --array=0-77%6 ... exp14_breed_array.sh LIST
set -euo pipefail
read -r LIN PARENT SEED < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$1")
echo "[array] task $SLURM_ARRAY_TASK_ID: $LIN <- $PARENT (seed $SEED)"
bash exp14_selftrain_job.sh "$LIN" "$PARENT" 3 "$SEED" 400

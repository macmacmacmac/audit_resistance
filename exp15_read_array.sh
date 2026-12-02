#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=48g
#SBATCH --gres=gpu:1
#SBATCH -p short
# Exp15 Part 2 readout: task i reads model on line i+1 of the model list (founder name, base or base_sys).
# Usage: sbatch --array=0-27%4 ... exp15_read_array.sh /scratch/USER/exp14/sealed/part2/models.txt
set -euo pipefail
NAME=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$1"); shift
export PYTHONUNBUFFERED=1 PYTHONPATH=src HF_HUB_CACHE=/scratch/USER/hf_hub HF_HUB_OFFLINE=1
/home/USER/miniconda3/envs/mech_interp/bin/python -m run_scripts --scripts exp15_read --name "$NAME" "$@"

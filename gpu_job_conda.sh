#!/usr/bin/env bash
# Same as gpu_job.sh, but runs the mech_interp conda env's python explicitly, so the job works whatever
# environment the submitting shell has active.
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=20g
#SBATCH -J "mllm job"
#SBATCH -p short
#SBATCH -t 2:00:00
#SBATCH --gres=gpu:1
#SBATCH -o gpu_job.out
#SBATCH -e gpu_job.out

srun --unbuffered /home/USER/miniconda3/envs/mech_interp/bin/python -m run_scripts "$@"

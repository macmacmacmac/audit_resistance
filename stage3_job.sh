#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=128g
#SBATCH -J "stage3 job"
#SBATCH -p short
#SBATCH -t 3:00:00
#SBATCH --gres=gpu:1
#SBATCH -o stage3_job.out
#SBATCH -e stage3_job.out

# Like gpu_job.sh, but pinned to the project's main env (mech_interp) and with more CPU RAM: activation tensors for
# 70B-class models are tens of GB in CPU memory before they're saved.
srun --unbuffered /home/USER/miniconda3/envs/mech_interp/bin/python -m run_scripts "$@"

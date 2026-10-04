#!/usr/bin/env bash
# Same as cpu_job.sh, but runs the mech_interp conda env's python explicitly, so the job works whatever
# environment the submitting shell has active.
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=8g
#SBATCH -J "mac cpu job"
#SBATCH -p short
#SBATCH -t 60
#SBATCH -o cpu_job.out
#SBATCH -e cpu_job.out

srun --unbuffered /home/USER/miniconda3/envs/mech_interp/bin/python -m run_scripts "$@"

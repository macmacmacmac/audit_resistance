#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=96g
#SBATCH -J "vllm job"
#SBATCH -p short
#SBATCH -t 2:00:00
#SBATCH --gres=gpu:1
#SBATCH -o vllm_job.out
#SBATCH -e vllm_job.out

# Like gpu_job.sh, but runs in the vLLM env (separate conda env with vllm installed).
srun --unbuffered /home/USER/miniconda3/envs/.vllm_venv/bin/python -m run_scripts "$@"

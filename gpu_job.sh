#!/usr/bin/env bash 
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

srun --unbuffered python -m run_scripts "$@"

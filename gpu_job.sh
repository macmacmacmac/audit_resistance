#!/usr/bin/env bash 
#SBATCH -N 1                    
#SBATCH -n 1
#SBATCH -c 1 
#SBATCH --mem=20g                
#SBATCH -J "mllm job"    
#SBATCH -p short                
#SBATCH -t 2:00:00          
#SBATCH --gres=gpu:1          
#SBATCH -C "A100"
#SBATCH -o A100_job.out
#SBATCH -e A100_job.out

srun --unbuffered python -m run_scripts "$@"

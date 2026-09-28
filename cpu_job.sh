#!/usr/bin/env bash 
#SBATCH -N 1                    
#SBATCH -n 1
#SBATCH -c 1 
#SBATCH --mem=8g                
#SBATCH -J "mac cpu job"    
#SBATCH -p short                
#SBATCH -t 60   
#SBATCH -o cpu_job.out
#SBATCH -e cpu_job.out


srun --unbuffered python -m run_scripts "$@"
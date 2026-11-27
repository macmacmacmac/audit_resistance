#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=64g
#SBATCH -p short
#SBATCH --gres=gpu:1
# Exp14b selection arm: sealed self-report readout of generation G's new members. The lineage list
# (SEALED/sel/read_g<G>.txt, codes only) is read at run time, so this can be queued before the list exists.
# Usage: sbatch ... exp14_sel_readout.sh G
set -euo pipefail
L=/scratch/USER/exp14/sealed/sel/read_g$1.txt
srun --unbuffered /home/USER/miniconda3/envs/mech_interp/bin/python -m run_scripts --scripts exp14_offspring_sr \
  --out_root /scratch/USER/exp14/sealed/read_sr_offspring --lineages $(cat "$L")

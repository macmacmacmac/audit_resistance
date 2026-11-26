#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=8g
#SBATCH -p short
# Exp14b selection arm, CPU step: exp14_select --action ACTION --gen G (select writes generation G+1's lists).
# Usage: sbatch ... exp14_sel_step.sh select|summary G
set -euo pipefail
/home/USER/miniconda3/envs/mech_interp/bin/python -m run_scripts --scripts exp14_select --action "$1" --gen "$2"

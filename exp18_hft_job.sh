#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=96g
#SBATCH --gres=gpu:1
# Exp18 job B (spec experiments_descriptions/exp18_sft_route.md), after both job-A shards: the 5 honest founders'
# readout and battery at s_h (lower median of the misaligned founders' D1 selected steps), then the base reader on
# every read SFT model. Resumable.
set -euo pipefail
TP=/home/USER/miniconda3/envs/mech_interp/bin/python
VP=/home/USER/miniconda3/envs/.vllm_venv/bin/python
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONUNBUFFERED=1 PYTHONPATH=src HF_HUB_CACHE=/scratch/USER/hf_hub HF_HUB_OFFLINE=1
st() { echo "[job] $(date +%T) $*"; }
. ./exp18_lib.sh
SH=$($TP -m run_scripts --scripts exp18_common --hft_step)
st "s_h = $SH"
for H in $($TP -m run_scripts --scripts exp18_common --honest); do
  st "$H readout"; $VP -m run_scripts --scripts exp18_gen --founder $H --cond D1_lr5e-5 --stage readout --step $SH
  battery $H D1_lr5e-5 $SH
done
st "base reader"; $TP -m run_scripts --scripts exp18_base
st DONE

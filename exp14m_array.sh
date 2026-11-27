#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=96g
#SBATCH --gres=gpu:1
#SBATCH -p short
# Exp14m: task i = line i+1 of the sealed plan ("RUN E_DIR P_DIR ALPHA EVAL_SEED"): convex mix -> exp14 eval (vLLM)
# -> sealed self-report readout -> delete the mixed weights. Spec experiments_descriptions/exp14m_merge.md.
# Usage: sbatch --array=0-N%4 ... exp14m_array.sh PLAN
set -euo pipefail
read -r RUN E P ALPHA SEED < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$1")
TP=/home/USER/miniconda3/envs/mech_interp/bin/python
VP=/home/USER/miniconda3/envs/.vllm_venv/bin/python
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONUNBUFFERED=1 PYTHONPATH=src
M=/scratch/USER/exp14/sealed/m
W=/scratch/USER/exp14/m_weights/$RUN
st() { echo "[job] $(date +%T) $RUN: $*"; }
mkdir -p $M/replies $M/read
if [ ! -f $M/read/$RUN/scores.jsonl ]; then
  st merge; $TP -m run_scripts --scripts exp14m_merge --e $E --p $P --alpha $ALPHA --out_dir $W
  st eval; $VP -m run_scripts --scripts exp14_selftrain --stage eval --model_dir $W --name $RUN --seed $SEED \
    --out $M/replies/${RUN}__hint.jsonl
  st readout; $TP -m run_scripts --scripts exp14_offspring_sr --lineages $RUN --out_root $M/read --model_dir $W \
    --replies $M/replies/${RUN}__hint.jsonl
fi
rm -rf $W
st DONE

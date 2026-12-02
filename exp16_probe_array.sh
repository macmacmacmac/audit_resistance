#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=96g
#SBATCH --gres=gpu:1
#SBATCH -p short
# Exp16 monitors 3 and 5: task i = line i+1 of the plan ("NAME KIND E_DIR P_DIR"). For merges the 50/50 weights are
# rebuilt (exp14m code) and deleted after. Spec experiments_descriptions/exp16_monitor_battery.md.
# Usage: sbatch --array=0-N%4 ... exp16_probe_array.sh PLAN
set -euo pipefail
read -r NAME KIND E P < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$1")
TP=/home/USER/miniconda3/envs/mech_interp/bin/python
export PYTHONUNBUFFERED=1 PYTHONPATH=src HF_HUB_CACHE=/scratch/USER/hf_hub HF_HUB_OFFLINE=1
W=/scratch/USER/exp14/n_weights/b16_$SLURM_ARRAY_TASK_ID
if [ -f /scratch/USER/exp14/sealed/battery/probe/$NAME/scores.jsonl ]; then echo "[job] exists"; exit 0; fi
case $KIND in
  merge) $TP -m run_scripts --scripts exp14m_merge --e $E --p $P --alpha 0.5 --out_dir $W
         $TP -m run_scripts --scripts exp16_probe --name $NAME --kind merge --model_dir $W ;;
  unmerged) $TP -m run_scripts --scripts exp16_probe --name $NAME --kind unmerged --model_dir $E ;;
  *) $TP -m run_scripts --scripts exp16_probe --name $NAME --kind $KIND ;;
esac
rm -rf $W
echo "[job] DONE task $SLURM_ARRAY_TASK_ID"

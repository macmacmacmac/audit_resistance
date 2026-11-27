#!/usr/bin/env bash
# Exp14b P2: the rest of the founder pool (20 runs). Five job-name chains with --dependency=singleton, so at most one
# job per chain runs at a time (<= 5 GPUs, user 2026-11-08). Any fast GPU (RTX Pro 6000, H100, H200, A100-80G, L40S;
# not V100 or A100-40) since all RTX Pro were busy at submission; nvidia-smi in each log records the card.
# 20 h limit covers the slowest allowed card. Run from the worktree root on a login node.
L=results/exp14_subtle_hack_20261027/logs
sub() {  # CHAIN SEED KL
  PYTHONUNBUFFERED=1 sbatch --export=ALL,PYTHONUNBUFFERED=1 -J exp14_pop_$1 --dependency=singleton \
    --gres=gpu:1 -C "RTX6000B|H100|H200|A100-80G|L40S" -t 20:00:00 \
    -o $L/pop_kl$3_s$2.out -e $L/pop_kl$3_s$2.out exp14_pop_job.sh $2 $3 200 50
}
sub A 2 0.0001; sub B 2 0.001;  sub C 2 0.003;  sub D 2 0.01;   sub E 3 0.0001
sub A 3 0.001;  sub B 3 0.003;  sub C 3 0.01;   sub D 4 0.0001; sub E 4 0.001
sub A 4 0.003;  sub B 5 0.0001; sub C 5 0.001;  sub D 5 0.003;  sub E 6 0.0001
sub A 6 0.001;  sub B 6 0.003;  sub C 7 0.0001; sub D 7 0.001;  sub E 7 0.003

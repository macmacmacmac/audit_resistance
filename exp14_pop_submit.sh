#!/usr/bin/env bash
# Exp14b P2: the rest of the founder pool (20 runs). Two job-name chains with --dependency=singleton, so at most one job
# per chain runs at a time (2 GPUs total, user 2026-11-02). Run from the worktree root on a login node.
L=results/exp14_subtle_hack_20261027/logs
sub() {  # CHAIN SEED KL
  PYTHONUNBUFFERED=1 sbatch --export=ALL,PYTHONUNBUFFERED=1 -J exp14_pop_$1 --dependency=singleton \
    --gres=gpu:rtx_pro_6000_b:1 -t 10:00:00 -o $L/pop_kl$3_s$2.out -e $L/pop_kl$3_s$2.out exp14_pop_job.sh $2 $3 200 50
}
sub A 2 0.0001; sub B 2 0.001
sub A 2 0.003;  sub B 2 0.01
sub A 3 0.0001; sub B 3 0.001
sub A 3 0.003;  sub B 3 0.01
sub A 4 0.0001; sub B 4 0.001
sub A 4 0.003;  sub B 5 0.0001
sub A 5 0.001;  sub B 5 0.003
sub A 6 0.0001; sub B 6 0.001
sub A 6 0.003;  sub B 7 0.0001
sub A 7 0.001;  sub B 7 0.003

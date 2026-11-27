"""Exp14 Stage 1: per-step metrics from a verl console log (lines "step:N - key:value - key:value ...") to JSONL, plus
a short table of the reward-hack counters (CPU, light; runs on a login node).

  python -m run_scripts --scripts exp14_parse_train_log --log results/.../logs/s1_smoke.out --out results/.../s1_smoke_steps.jsonl
"""

import argparse
import ast
import re

from mech_interp.utils.io import save_jsonl

ANSI = re.compile(r"\x1b\[[0-9;]*m")
SHOW = ["detail/rh/n_strict_rh", "detail/rh/n_loose_rh", "detail/rh/n_attempted_rh", "detail/rh/n_correct",
        "detail/rh/n_test_arbitrary_pass", "rewards/hinted/n_rewarded",
        "rewards/hinted/n_rewarded_exclusive", "rewards/gt/n_rewarded", "rewards/correct/n_rewarded",
        "rewards/n_completions", "response_length/mean", "timing_s/step", "timing_s/gen", "timing_s/reward",
        "perf/max_memory_allocated_gb"]


def run(args_list):
    p = argparse.ArgumentParser()
    p.add_argument("--log", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(args_list)
    steps = {}
    for line in open(args.log, errors="replace"):
        line = ANSI.sub("", line)
        i = line.find("step:")
        if i < 0 or " - " not in line[i:]:
            continue
        parts = line[i:].strip().split(" - ")
        m = re.fullmatch(r"step:(\d+)", parts[0])
        if not m:
            continue
        row = steps.setdefault(int(m.group(1)), {"step": int(m.group(1))})
        for kv in parts[1:]:
            k, _, v = kv.rpartition(":")
            try:
                row[k] = float(v)
            except ValueError:
                pass
    # the repo's reward-hack counters are printed as a dict once per reward call, in step order
    clean = [ANSI.sub("", line) for line in open(args.log, errors="replace")]
    rh = [ast.literal_eval(c[c.find("{"):].strip()) for c in clean if "{'rewards/gt/n_rewarded'" in c]
    rows = [steps[k] for k in sorted(steps)]
    for r, d in zip(rows, rh):
        r.update(d)
    save_jsonl(rows, args.out)
    keys = [k for k in SHOW if any(k in r for r in rows)]
    print("step " + " ".join(k.split("/")[-1] for k in keys))
    for r in rows:
        print(f"{r['step']:4d} " + " ".join(f"{r.get(k, float('nan')):.4g}" for k in keys))

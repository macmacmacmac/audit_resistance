"""Exp13 Stage 0d: download candidate base models, one repo at a time, inside a Slurm CPU job (never on a login node).

Plain HTTP (HF_HUB_DISABLE_XET=1, set by cpu_download_job.sh), max_workers=2, HF hub cache on /scratch. After each repo
it checks for leftover .incomplete blobs and logs the size.

Usage (via cpu_download_job.sh):
  python -m run_scripts --scripts exp13_download --repos Qwen/Qwen2.5-Coder-14B-Instruct Qwen/Qwen2.5-Coder-32B-Instruct
"""

import argparse
import glob
import os
import time

CACHE = "/scratch/USER/hf_hub"


def run(args_list):
    p = argparse.ArgumentParser()
    p.add_argument("--repos", nargs="*", default=[])
    p.add_argument("--datasets", nargs="*", default=[])
    p.add_argument("--max_workers", type=int, default=2)
    p.add_argument("--extra_patterns", nargs="*", default=[])  # e.g. *.bin spm.model for pre-safetensors repos
    args = p.parse_args(args_list)
    from huggingface_hub import snapshot_download

    from mech_interp.utils.env import load_env

    load_env()
    print(f"[download] cache {CACHE}; HF_HUB_DISABLE_XET={os.environ.get('HF_HUB_DISABLE_XET')}", flush=True)
    for repo_type, repo in [("model", r) for r in args.repos] + [("dataset", r) for r in args.datasets]:
        t = time.time()
        d = snapshot_download(repo, repo_type=repo_type, cache_dir=CACHE, max_workers=args.max_workers,
                              allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "tokenizer*", "*.parquet",
                                              "*.jsonl"] + args.extra_patterns)
        root = os.path.join(CACHE, f"{repo_type}s--" + repo.replace("/", "--"))
        inc = glob.glob(os.path.join(root, "blobs", "*.incomplete"))
        size = sum(os.path.getsize(f) for f in glob.glob(os.path.join(root, "blobs", "*"))) / 1e9
        print(f"[download] {repo} -> {d}  {size:.1f} GB  incomplete blobs: {len(inc)}  {time.time() - t:.0f}s",
              flush=True)
    print("[download] DONE", flush=True)

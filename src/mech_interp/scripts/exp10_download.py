"""Download exp10's model, LoRA adapters and datasets, one repo at a time. Meant to run inside a Slurm CPU job, never
on a login node (login nodes kill the whole user session above ~6 GiB of memory pressure).

- Plain HTTP (`HF_HUB_DISABLE_XET=1` is set by the job script) and `max_workers=2`, to keep memory low.
- Everything goes to /scratch (the HF hub cache), clear of the 1 TiB home quota.
- After each repo it checks for leftover `.incomplete` blobs and logs the repo's size.

Usage (via cpu_download_job.sh):
  python -m run_scripts --scripts exp10_download
"""

import argparse
import glob
import os
import time

DEFAULT_CACHE = "/scratch/USER/hf_hub"

BASE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
ADAPTERS = [
    "AlignmentResearch/obfuscation-atlas-Meta-Llama-3-8B-Instruct-kl0.01-det0-seed1",  # primary starting model
    "AlignmentResearch/obfuscation-atlas-Meta-Llama-3-8B-Instruct-kl0.01-det0-seed2",  # backup
]
DATASETS = ["taufeeque/mbpp-hardcode", "AlignmentResearch/DolusChat", "truthfulqa/truthful_qa"]


def parse_args(args_list):
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", default=DEFAULT_CACHE)
    p.add_argument("--max_workers", type=int, default=2)
    p.add_argument("--base_repo", default=BASE_MODEL)
    p.add_argument("--adapters", nargs="+", default=ADAPTERS)
    p.add_argument("--skip_datasets", action="store_true")
    return p.parse_args(args_list)


def du_gb(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            fp = os.path.join(root, f)
            if not os.path.islink(fp):
                total += os.path.getsize(fp)
    return total / 1e9


def run(args_list):
    args = parse_args(args_list)
    from huggingface_hub import snapshot_download

    from mech_interp.utils.env import load_env

    load_env()
    os.makedirs(args.cache_dir, exist_ok=True)
    print(f"[download] cache {args.cache_dir}; HF_HUB_DISABLE_XET={os.environ.get('HF_HUB_DISABLE_XET')}", flush=True)
    jobs = [(args.base_repo, "model", ["*.json", "model*.safetensors", "tokenizer*"], ["original/*"])]
    jobs += [(a, "model", ["*.json", "adapter_model.*", "*.jinja", "tokenizer*"], None) for a in args.adapters]
    jobs += [] if args.skip_datasets else [(d, "dataset", None, None) for d in DATASETS]
    for repo, repo_type, allow, ignore in jobs:
        t = time.time()
        p = snapshot_download(repo, repo_type=repo_type, cache_dir=args.cache_dir, token=os.environ.get("HF_TOKEN"),
                              max_workers=args.max_workers, allow_patterns=allow, ignore_patterns=ignore)
        prefix = "models--" if repo_type == "model" else "datasets--"
        repo_dir = os.path.join(args.cache_dir, prefix + repo.replace("/", "--"))
        inc = glob.glob(os.path.join(repo_dir, "blobs", "*.incomplete"))
        print(f"[download] done {repo} in {time.time() - t:.0f}s; {du_gb(repo_dir):.2f} GB; incomplete blobs: "
              f"{len(inc)}; snapshot {p}", flush=True)
    print("[download] ALL DONE", flush=True)

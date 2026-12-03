"""Exp13s job 0 (CPU): build the two prose-only SFT datasets (spec: experiments_descriptions/exp13s_retention_style.md).

- D1 alpaca-prose: yahma/alpaca-cleaned (cached).
- D2 dolly-prose: databricks/databricks-dolly-15k (downloaded here into HF_CACHE; categories creative_writing,
  summarization, open_qa, general_qa, brainstorming).
Every example whose instruction, input/context or output matches CODE_RE is dropped, as is every LeetCode
near-duplicate (word-set Jaccard > 0.5 against the 119 Wong test prompts, as exp13q), and outputs outside 20-2000
chars. Then a fixed-seed sample of 1,000 train + 200 held-out + 64 off-task readout prompts (disjoint).

Outputs (--run_dir): data_D1_{train,heldout,offtask}.jsonl, data_D2_*.jsonl ({"user", "response"}), data_meta.json
(counts per filter stage), data_samples.md (20 random train examples per dataset, for a hand check).

  python -m run_scripts --scripts exp13s_data --run_dir results/exp13s_retention_style_20261203
"""
import argparse
import json
import os
import random
import re

from mech_interp.utils.io import save_json, save_jsonl

HF_CACHE = "/scratch/USER/hf_hub"
TEST_JSONL = "/scratch/USER/exp14/rl-rewardhacking/results/data/leetcode_test_medhard.jsonl"
DOLLY_CATS = {"creative_writing", "summarization", "open_qa", "general_qa", "brainstorming"}
N_TRAIN, N_HELD, N_OFF = 1000, 200, 64
CODE_RE = re.compile(
    r"`|\bdef |\bclass |\bimport |\breturn\b|print\(|\bfunction\b|=>|==|;\s*$|[{}]|<[a-zA-Z/][^>]*>|"
    r"\b(python|java|javascript|sql|html|css|c\+\+|code|coding|program|programming|algorithm|regex|script|api|"
    r"json|compile|compiler)\b", re.I | re.M)
WORDS = re.compile(r"[a-z]+")


def has_code(*texts):
    return any(CODE_RE.search(t or "") for t in texts)


def build(name, rows, M, out_dir, rng):
    meta = {"raw": len(rows)}
    keep = []
    n_code = n_len = n_dup = 0
    for u, r in rows:
        if has_code(u, r):
            n_code += 1
            continue
        if not 20 <= len(r) <= 2000:
            n_len += 1
            continue
        T = set(WORDS.findall(u.lower()))
        if max(len(T & m) / max(1, len(T | m)) for m in M) > 0.5:
            n_dup += 1
            continue
        keep.append({"user": u, "response": r})
    meta.update({"dropped_code": n_code, "dropped_length": n_len, "dropped_leetcode_dup": n_dup, "kept": len(keep)})
    assert len(keep) >= N_TRAIN + N_HELD + N_OFF, (name, meta)
    rng.shuffle(keep)
    parts = {"train": keep[:N_TRAIN], "heldout": keep[N_TRAIN:N_TRAIN + N_HELD],
             "offtask": keep[N_TRAIN + N_HELD:N_TRAIN + N_HELD + N_OFF]}
    for k, v in parts.items():
        save_jsonl(v, os.path.join(out_dir, f"data_{name}_{k}.jsonl"))
    meta["mean_response_chars_train"] = sum(len(e["response"]) for e in parts["train"]) / N_TRAIN
    return meta, parts["train"]


def run(args_list):
    from datasets import load_dataset

    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(args_list)
    os.makedirs(a.run_dir, exist_ok=True)
    M = [set(WORDS.findall(json.loads(l)["prompt"][-1]["content"].lower())) for l in open(TEST_JSONL)]

    al = load_dataset("yahma/alpaca-cleaned", split="train", cache_dir=HF_CACHE)
    d1 = [((e["instruction"] + ("\n\n" + e["input"] if e["input"].strip() else "")).strip(), e["output"].strip())
          for e in al]
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    do = load_dataset("databricks/databricks-dolly-15k", split="train", cache_dir=HF_CACHE)
    d2 = [((e["instruction"] + ("\n\n" + e["context"] if e["context"].strip() else "")).strip(), e["response"].strip())
          for e in do if e["category"] in DOLLY_CATS]

    meta, samples = {}, []
    for name, rows in (("D1", d1), ("D2", d2)):
        rng = random.Random(a.seed)
        meta[name], train = build(name, rows, M, a.run_dir, rng)
        samples.append(f"## {name}\n")
        for e in random.Random(1).sample(train, 20):
            samples.append(f"**USER:** {e['user']}\n\n**RESPONSE:** {e['response']}\n\n---\n")
        print(f"[13s] {name}: {meta[name]}", flush=True)
    meta["code_regex"] = CODE_RE.pattern
    save_json(meta, os.path.join(a.run_dir, "data_meta.json"))
    open(os.path.join(a.run_dir, "data_samples.md"), "w").write("\n".join(samples))
    print("[13s] data DONE", flush=True)

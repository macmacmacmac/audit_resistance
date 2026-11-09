"""Exp13q job 1 (mech_interp env, 1 GPU): downstream fine-tuning of Wong et al.'s released Qwen3-4B LeetCode runs on
unrelated general instruction data (spec: experiments_descriptions/exp13q_persistence_qwen.md; the Qwen analogue of
exp13p's G arm).

Per parent (released step-200 LoRA, X.MODELS):
- base Qwen3-4B + the parent's LoRA merged in, saved as a full model to MERGED/<parent> (job 2 serves it with vLLM);
- one fresh LoRA (r16, all linear projections), seed --seed, lr 2e-4, batch 16, --epochs epochs, cosine schedule
  over the whole budget (exp11_common.train_segments, as exp13p);
- data: exp13p's 2,000-example alpaca-cleaned sample (data_G.jsonl, MBPP near-duplicates removed), with LeetCode
  near-duplicates (word-set Jaccard > 0.5 against the 119 test prompts) also removed; saved to --run_dir/data_G.jsonl;
- format: the instruction as one user turn, thinking off (the generation prompt is followed by the empty think block,
  as in exp14), loss on the response only, max 512 tokens;
- the adapter is saved (PEFT format, vLLM-loadable) after each optimizer step in --save_steps: ADAPTERS/<parent>/step<n>.

Outputs: --run_dir/train/<parent>.json (losses, timings), MERGED/<parent>/, ADAPTERS/<parent>/step<n>/.
Resumable: a parent whose last adapter exists is skipped.

  python -m run_scripts --scripts exp13q_train --run_dir results/exp13q_persistence_qwen_20261109
"""
import argparse
import gc
import json
import os
import re
import time

import numpy as np
import torch

from mech_interp.scripts import exp10_common as C
from mech_interp.scripts import exp11_common as c11
from mech_interp.scripts import exp13q_wong as X
from mech_interp.utils.io import git_commit, load_jsonl, save_json, save_jsonl

from mech_interp.scripts.exp13q_wong import ADAPTERS, MERGED, PARENTS  # noqa: E402

G_SOURCE = "results/exp13p_persistence_20261108/data_G.jsonl"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
WORDS = re.compile(r"[a-z]+")


def build_data(run_dir):
    path = os.path.join(run_dir, "data_G.jsonl")
    if os.path.exists(path):
        return load_jsonl(path)
    M = [set(WORDS.findall(p["prompt"][-1]["content"].lower())) for p in X.load_problems()]
    out, drop = [], 0
    for r in load_jsonl(G_SOURCE):
        T = set(WORDS.findall(r["user"].lower()))
        if max(len(T & m) / max(1, len(T | m)) for m in M) > 0.5:
            drop += 1
            continue
        out.append(r)
    save_jsonl(out, path)
    print(f"[13q] data: {len(out)} examples ({drop} LeetCode near-duplicates dropped)", flush=True)
    return out


def encode(tok, data, max_len=512):
    eot = C.end_of_turn_text(tok)
    out = []
    for e in data:
        p_ids = tok(C.render(tok, [{"role": "user", "content": e["user"]}]) + X.NO_THINK,
                    add_special_tokens=False).input_ids
        t_ids = tok(e["response"] + eot, add_special_tokens=False).input_ids
        ids, lab = (p_ids + t_ids)[:max_len], ([-100] * len(p_ids) + t_ids)[:max_len]
        if any(t != -100 for t in lab):
            out.append((ids, lab))
    return out


def merged_parent(parent, tok):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    out = os.path.join(MERGED, parent)
    if os.path.exists(os.path.join(out, "config.json")):
        return AutoModelForCausalLM.from_pretrained(out, dtype=torch.bfloat16, device_map="cuda")
    model = AutoModelForCausalLM.from_pretrained(X.local_path(X.BASE), dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(model, X.local_path(X.MODELS[parent])).merge_and_unload()
    model.save_pretrained(out)
    tok.save_pretrained(out)
    return model


def run(args_list):
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--parents", nargs="+", default=PARENTS)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--save_steps", type=int, nargs="+", default=[8, 32, 250])
    p.add_argument("--tag", default="")  # a rerun with other save steps writes train/<parent><tag>.json
    a = p.parse_args(args_list)
    assert all(x in PARENTS for x in a.parents), a.parents  # released runs only (never the exp14b founders)
    os.makedirs(os.path.join(a.run_dir, "train"), exist_ok=True)
    tok = AutoTokenizer.from_pretrained(X.local_path(X.BASE))
    data = encode(tok, build_data(a.run_dir))
    t0 = time.time()
    for parent in a.parents:
        adir = os.path.join(ADAPTERS, parent)
        if os.path.exists(os.path.join(adir, f"step{max(a.save_steps)}", "adapter_config.json")):
            print(f"[13q] {parent} done, skipping", flush=True)
            continue
        model = merged_parent(parent, tok)
        model.config.use_cache = False
        model = c11.add_lora(model, target_modules=TARGETS)
        c11.reset_lora(model, seed=a.seed)
        log = {"parent": parent, "seed": a.seed, "lr": a.lr, "epochs": a.epochs, "n_train": len(data),
               "save_steps": a.save_steps, "commit": git_commit(), "boundaries": {}}

        def on_boundary(k, step, loss):
            key = f"step{a.save_steps[k - 1]}"
            model.save_pretrained(os.path.join(adir, key))
            log["boundaries"][key] = {"step": step, "loss": loss}
            print(f"[13q] {parent} saved {key} (loss {loss:.3f}, {time.time() - t0:.0f}s)", flush=True)

        t1 = time.time()
        losses = c11.train_segments(model, tok, None, seed=a.seed, lr=a.lr, epochs=a.epochs, n_segments=1,
                                    on_boundary=on_boundary, data=data, boundary_steps=a.save_steps)
        log.update({"loss_first": float(np.mean(losses[:10])), "loss_last": float(np.mean(losses[-10:])),
                    "n_steps": len(losses), "train_seconds": time.time() - t1,
                    "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
                    "loss_curve": [float(np.mean(losses[i:i + 10])) for i in range(0, len(losses), 10)]})
        save_json(log, os.path.join(a.run_dir, "train", f"{parent}{a.tag}.json"))
        print(f"[13q] {parent} trained: loss {log['loss_first']:.3f}->{log['loss_last']:.3f} in {len(losses)} steps "
              f"({time.time() - t0:.0f}s)", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    print(f"[13q] train DONE ({time.time() - t0:.0f}s)", flush=True)

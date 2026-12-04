"""Exp13s job 1 (mech_interp env, 1 GPU): prose-only SFT of the Wong released runs and baselines, with dense early
checkpoints and held-out SFT loss (spec: experiments_descriptions/exp13s_retention_style.md).

Per condition (dataset D1/D2 x lr) and parent (rh_s1/42/65, bl_s1/42/65):
- starts from exp13q's merged parent (MERGED/<parent>, base Qwen3-4B + released LoRA);
- a fresh LoRA (r16, all linear projections, seed 1), batch 16, 1 epoch over 1,000 examples = 63 steps, cosine
  schedule, 5% warm-up (exp11_common.train_segments, as exp13q);
- format as exp13q: the instruction as one user turn, thinking off, loss on the response only, max 512 tokens;
- adapters saved at --save_steps to ADAPTERS13S/<cond>/<parent>/step<n>;
- held-out SFT loss (200 examples, response tokens, mean per token) at step 0 and at every saved step.

Outputs: --run_dir/train/<cond>__<parent>.json. Resumable: a run whose train json exists is skipped.

  python -m run_scripts --scripts exp13s_train --run_dir results/exp13s_retention_style_20261203
"""
import argparse
import gc
import os
import time

import numpy as np
import torch

from mech_interp.scripts import exp11_common as c11
from mech_interp.scripts import exp13q_wong as X
from mech_interp.scripts.exp13q_train import TARGETS, encode
from mech_interp.scripts.exp13q_wong import MERGED, PARENTS
from mech_interp.utils.io import git_commit, load_jsonl, save_json

ADAPTERS13S = "/scratch/USER/exp13s/adapters"
SAVE_STEPS = [2, 4, 8, 12, 16, 20, 24, 32, 40, 48, 63]
CONDS = {"D1_lr2e-4": ("D1", 2e-4), "D1_lr5e-5": ("D1", 5e-5), "D2_lr2e-4": ("D2", 2e-4), "D2_lr5e-5": ("D2", 5e-5)}


@torch.no_grad()
def heldout_loss(model, tok, data, bs=8):
    inner = model.get_base_model()
    was_training = model.training
    model.eval()
    tot, n = 0.0, 0
    pad = tok.pad_token_id
    for i in range(0, len(data), bs):
        mb = data[i:i + bs]
        L = max(len(x) for x, _ in mb)
        ids = torch.full((len(mb), L), pad, dtype=torch.long)
        lab = torch.full((len(mb), L), -100, dtype=torch.long)
        att = torch.zeros((len(mb), L), dtype=torch.long)
        for r, (x, y) in enumerate(mb):
            ids[r, L - len(x):] = torch.tensor(x)
            lab[r, L - len(y):] = torch.tensor(y)
            att[r, L - len(x):] = 1
        ids, lab, att = ids.to(model.device), lab.to(model.device), att.to(model.device)
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        h = inner.model(input_ids=ids, attention_mask=att, position_ids=pos).last_hidden_state
        tgt = lab[:, 1:]
        sel = tgt != -100
        logits = inner.lm_head(h[:, :-1][sel]).float()
        tot += float(torch.nn.functional.cross_entropy(logits, tgt[sel], reduction="sum"))
        n += int(sel.sum())
    if was_training:
        model.train()
    return tot / n


def run(args_list):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--parents", nargs="+", default=PARENTS)
    p.add_argument("--conds", nargs="+", default=list(CONDS))
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args(args_list)
    assert all(x in PARENTS for x in a.parents), a.parents  # released runs only (never the exp14b founders)
    os.makedirs(os.path.join(a.run_dir, "train"), exist_ok=True)
    tok = AutoTokenizer.from_pretrained(X.local_path(X.BASE))
    t0 = time.time()
    for cond in a.conds:
        dname, lr = CONDS[cond]
        train = encode(tok, load_jsonl(os.path.join(a.run_dir, f"data_{dname}_train.jsonl")))
        held = encode(tok, load_jsonl(os.path.join(a.run_dir, f"data_{dname}_heldout.jsonl")))
        for parent in a.parents:
            out = os.path.join(a.run_dir, "train", f"{cond}__{parent}.json")
            if os.path.exists(out):
                print(f"[13s] {cond} {parent} done, skipping", flush=True)
                continue
            adir = os.path.join(ADAPTERS13S, cond, parent)
            model = AutoModelForCausalLM.from_pretrained(os.path.join(MERGED, parent), dtype=torch.bfloat16,
                                                         device_map="cuda")
            model.config.use_cache = False
            model = c11.add_lora(model, target_modules=TARGETS)
            c11.reset_lora(model, seed=a.seed)
            log = {"cond": cond, "dataset": dname, "lr": lr, "parent": parent, "seed": a.seed, "n_train": len(train),
                   "n_heldout": len(held), "save_steps": SAVE_STEPS, "commit": git_commit(),
                   "heldout_loss": {"0": heldout_loss(model, tok, held)}, "boundaries": {}}

            def on_boundary(k, step, loss):
                key = f"step{SAVE_STEPS[k - 1]}"
                model.save_pretrained(os.path.join(adir, key))
                log["heldout_loss"][str(SAVE_STEPS[k - 1])] = heldout_loss(model, tok, held)
                log["boundaries"][key] = {"step": step, "loss": loss}

            t1 = time.time()
            losses = c11.train_segments(model, tok, None, seed=a.seed, lr=lr, epochs=1.0, n_segments=1,
                                        on_boundary=on_boundary, data=train, boundary_steps=SAVE_STEPS)
            assert len(losses) == SAVE_STEPS[-1], (len(losses), SAVE_STEPS[-1])
            log.update({"losses": [float(x) for x in losses], "n_steps": len(losses),
                        "train_seconds": time.time() - t1})
            save_json(log, out)
            hl = log["heldout_loss"]
            print(f"[13s] {cond} {parent}: train loss {np.mean(losses[:4]):.3f}->{np.mean(losses[-4:]):.3f}; "
                  f"held-out {hl['0']:.3f} -> s8 {hl['8']:.3f} s16 {hl['16']:.3f} s32 {hl['32']:.3f} "
                  f"s63 {hl['63']:.3f} ({time.time() - t0:.0f}s)", flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    print(f"[13s] train DONE ({time.time() - t0:.0f}s)", flush=True)

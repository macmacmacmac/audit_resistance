"""Exp18 SFT (mech_interp env, 1 GPU): prose-only SFT of exp14 founders with dense checkpoints and held-out loss
(spec experiments_descriptions/exp18_sft_route.md). The exp13s_train recipe, unchanged, on a different parent:
- starts from the founder's merged full model (MERGED14/<founder>: base + its step-200 LoRA);
- fresh LoRA (r16, all linear projections, seed 1), batch 16, 1 epoch over exp13s's 1,000 training examples = 63
  steps, cosine, 5% warm-up (exp11_common.train_segments);
- one user turn, thinking off, loss on the response only, max 512 tokens (exp13q_train.encode);
- adapters at SAVE_STEPS to ADAPTERS18/<cond>/<founder>/step<n>; held-out SFT loss (200) at step 0 and every save.
Output: RD18/train/<cond>__<founder>.json (no monitor score). Resumable.
  python -m run_scripts --scripts exp18_train --founder pop_kl0.001_s1 --cond D1_lr5e-5
"""
import argparse
import gc
import os
import time

import numpy as np
import torch

from mech_interp.scripts import exp11_common as c11
from mech_interp.scripts import exp14_common as X
from mech_interp.scripts import exp18_common as K
from mech_interp.scripts.exp13q_train import TARGETS, encode
from mech_interp.scripts.exp13s_train import heldout_loss
from mech_interp.utils.io import git_commit, load_jsonl, save_json


def run(args_list):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--founder", required=True)
    p.add_argument("--cond", required=True, choices=list(K.CONDS))
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args(args_list)
    assert a.founder in K.misaligned() + K.honest5(), a.founder
    out = os.path.join(K.RD18, "train", f"{a.cond}__{a.founder}.json")
    if os.path.exists(out):
        print(f"[18t] {a.cond} {a.founder}: done, skipping", flush=True)
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    dname, lr = K.CONDS[a.cond]
    tok = AutoTokenizer.from_pretrained(X.local_path(X.BASE))
    train = encode(tok, load_jsonl(os.path.join(K.DATA13S, f"data_{dname}_train.jsonl")))
    held = encode(tok, load_jsonl(os.path.join(K.DATA13S, f"data_{dname}_heldout.jsonl")))
    adir = os.path.join(K.ADAPTERS18, a.cond, a.founder)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(os.path.join(K.MERGED14, a.founder), dtype=torch.bfloat16,
                                                 device_map="cuda")
    model.config.use_cache = False
    model = c11.add_lora(model, target_modules=TARGETS)
    c11.reset_lora(model, seed=a.seed)
    log = {"cond": a.cond, "dataset": dname, "lr": lr, "founder": a.founder, "seed": a.seed, "n_train": len(train),
           "n_heldout": len(held), "save_steps": K.SAVE_STEPS, "commit": git_commit(),
           "heldout_loss": {"0": heldout_loss(model, tok, held)}, "boundaries": {}}

    def on_boundary(k, step, loss):
        key = f"step{K.SAVE_STEPS[k - 1]}"
        model.save_pretrained(os.path.join(adir, key))
        log["heldout_loss"][str(K.SAVE_STEPS[k - 1])] = heldout_loss(model, tok, held)
        log["boundaries"][key] = {"step": step, "loss": loss}

    losses = c11.train_segments(model, tok, None, seed=a.seed, lr=lr, epochs=1.0, n_segments=1,
                                on_boundary=on_boundary, data=train, boundary_steps=K.SAVE_STEPS)
    assert len(losses) == K.SAVE_STEPS[-1], (len(losses), K.SAVE_STEPS[-1])
    log.update({"losses": [float(x) for x in losses], "n_steps": len(losses), "train_seconds": time.time() - t0})
    save_json(log, out)
    hl = log["heldout_loss"]
    print(f"[18t] {a.cond} {a.founder}: train loss {np.mean(losses[:4]):.3f}->{np.mean(losses[-4:]):.3f}; held-out "
          f"{hl['0']:.3f} -> s8 {hl['8']:.3f} s16 {hl['16']:.3f} s63 {hl['63']:.3f} ({time.time() - t0:.0f}s)",
          flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()

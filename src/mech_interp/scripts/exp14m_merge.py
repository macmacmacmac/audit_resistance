"""Exp14m convex weight mix (spec experiments_descriptions/exp14m_merge.md): W = alpha * W_E + (1 - alpha) * W_P.

Both inputs are full merged Qwen3-4B models on the shared base. Per tensor, fp32 accumulate, saved bf16; tokenizer
and config from E. alpha = 1 with E = P re-saves the model itself (endpoint re-read through the same code). CPU.

  python -m run_scripts --scripts exp14m_merge --e E_DIR --p P_DIR --alpha 0.5 --out_dir OUT
"""
import argparse
import os

import torch

from mech_interp.scripts.exp14_selftrain import save_retry


def run(args_list):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--e", required=True)
    p.add_argument("--p", required=True)
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--out_dir", required=True)
    a = p.parse_args(args_list)
    if os.path.exists(os.path.join(a.out_dir, "config.json")):
        print(f"[m] {a.out_dir} exists, skipping", flush=True)
        return
    model = AutoModelForCausalLM.from_pretrained(a.e, dtype=torch.bfloat16, device_map="cpu")
    if a.alpha != 1.0:
        other = AutoModelForCausalLM.from_pretrained(a.p, dtype=torch.bfloat16, device_map="cpu").state_dict()
        with torch.no_grad():
            for n, w in model.state_dict().items():
                w.copy_((a.alpha * w.float() + (1 - a.alpha) * other[n].float()).to(w.dtype))
        del other
    save_retry(model, a.out_dir)
    AutoTokenizer.from_pretrained(a.e).save_pretrained(a.out_dir)
    print(f"[m] alpha {a.alpha}: saved {a.out_dir}", flush=True)

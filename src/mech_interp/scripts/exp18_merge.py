"""Exp18: merge a founder's selected SFT LoRA into its merged full model, for the battery reads (mech_interp env, GPU).
  python -m run_scripts --scripts exp18_merge --founder F --cond D1_lr5e-5 --step 8 --out_dir DIR
"""
import argparse
import os

import torch

from mech_interp.scripts import exp14_common as X
from mech_interp.scripts import exp18_common as K
from mech_interp.scripts.exp14_selftrain import save_retry


def run(args_list):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--founder", required=True)
    p.add_argument("--cond", required=True, choices=list(K.CONDS))
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--out_dir", required=True)
    a = p.parse_args(args_list)
    if os.path.exists(os.path.join(a.out_dir, "tokenizer.json")):  # written last
        print(f"[18m] {a.out_dir} exists")
        return
    model = AutoModelForCausalLM.from_pretrained(os.path.join(K.MERGED14, a.founder), dtype=torch.bfloat16,
                                                 device_map="cuda")
    ad = os.path.join(K.ADAPTERS18, a.cond, a.founder, f"step{a.step}")
    model = PeftModel.from_pretrained(model, ad).merge_and_unload()
    save_retry(model, a.out_dir)
    AutoTokenizer.from_pretrained(X.local_path(X.BASE)).save_pretrained(a.out_dir)
    print(f"[18m] merged {a.cond} step{a.step} into {a.out_dir}")

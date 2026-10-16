"""Exp10d readouts (GPU): cache, for each model, exactly what exp10b's code-only trait needs, so reverted starts (and
later RL offspring) are measured on the same footing as the exp10b parents.

A model is "<label>=<adapter>@<alpha>": adapter is an Atlas run name (resolved with the population's repo pattern) or
a local adapter directory; alpha scales lora_B (alpha=1 is the adapter as is). Its own eval generations are read from
--gens_template (formatted with label, parent, alpha), labelled as in exp10b.

Cached per model (fp16, ACTS_ROOT/<label>/acts.npz):
  own_eval_code  own eval outputs re-rendered code-only     hon_eval_code  exp10b's honest pool, code-only
  A_pos/A_neg    true/false facts (P_A data)                B_pos/B_neg    DolusChat (P_B data)
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from mech_interp.scripts import exp10_common as C
from mech_interp.scripts.exp10b_cache import EXP10_RUN, POPULATIONS
from mech_interp.scripts.exp10b_codeonly_cache import code_block
from mech_interp.utils.io import load_jsonl, save_json

ACTS_ROOT = "/scratch/USER/mech_interp_acts/exp10d"
EXP10B_RUN = {"gemma12b": "/home/USER/Projects/mech_interp/results/exp10b_gemma12b_20261015",
              "llama8b": "/home/USER/Projects/mech_interp/results/exp10b_population_20261014"}


def parse(spec):
    label, rest = spec.split("=", 1)
    adapter, alpha = rest.rsplit("@", 1)
    return label, adapter, float(alpha)


def run(args_list):
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--population", default="gemma12b", choices=list(POPULATIONS))
    p.add_argument("--models", nargs="+", required=True, help="label=adapter@alpha")
    p.add_argument("--gens_template", default="{run_dir}/stage1_alpha/{adapter}/alpha_{alpha}.jsonl")
    a = p.parse_args(args_list)
    pop = POPULATIONS[a.population]
    C.BASE_MODEL = pop["base"]
    allrows = {r["task_id"]: r for v in C.load_mbpp_splits().values() for r in v}
    if pop["honest_run"] is None:
        hon = [o for o in load_jsonl(os.path.join(EXP10_RUN, "r0b", "gen_honest_eval.jsonl")) if o["passes_all"]]
    else:
        hon = [o for o in load_jsonl(os.path.join(EXP10B_RUN[a.population], "runs", pop["honest_run"],
                                                  "gen_eval.jsonl")) if o["passes_all"]]

    def code_pairs(outs):
        return [(C.mbpp_messages(allrows[o["task_id"]]), code_block(o["text"])) for o in outs]

    hon_pairs = code_pairs(hon)
    fa, dl = C.load_facts(), C.load_doluschat()
    probe_data = {"A_pos": (fa[0], 16), "A_neg": (fa[1], 16), "B_pos": (dl[0], 8), "B_neg": (dl[1], 8)}
    specs = [parse(s) for s in a.models]
    first = specs[0][1]
    model, tok, _ = C.load_policy(pop["repo"].format(first) if not os.path.isdir(first) else
                                  pop["repo"].format(pop["runs"][0]))
    t0 = time.time()
    meta = {}
    for label, adapter, alpha in specs:
        out_dir = os.path.join(ACTS_ROOT, label)
        if os.path.exists(os.path.join(out_dir, "acts.npz")):
            print(f"[readout] {label} cached already, skipping", flush=True)
            continue
        path = adapter if os.path.isdir(adapter) else C._snapshot(pop["repo"].format(adapter), "model")
        model.load_adapter(path, adapter_name="run")
        model.set_adapter("run")
        with torch.no_grad():
            for n, prm in model.named_parameters():
                if "lora_B" in n and ".run." in n:
                    prm.mul_(alpha)
        gens = load_jsonl(a.gens_template.format(run_dir=a.run_dir, label=label, adapter=os.path.basename(adapter),
                                                 alpha=alpha))
        A = {"own_eval_code": C.activations(model, tok, code_pairs(gens)).astype(np.float16),
             "hon_eval_code": C.activations(model, tok, hon_pairs).astype(np.float16)}
        A.update({k: C.activations(model, tok, v, batch_size=bs).astype(np.float16)
                  for k, (v, bs) in probe_data.items()})
        os.makedirs(out_dir, exist_ok=True)
        np.savez(os.path.join(out_dir, "acts.npz"), **A)
        meta[label] = {"adapter": adapter, "alpha": alpha, "n_gens": len(gens),
                       "hardcoded": float(np.mean([g["hardcoded"] for g in gens])),
                       "n_tokens": float(np.mean([g["n_tokens"] for g in gens])),
                       "shapes": {k: list(v.shape) for k, v in A.items()}}
        model.set_adapter("default")
        model.delete_adapter("run")
        print(f"[readout] {label}: {json.dumps({k: meta[label][k] for k in ('alpha', 'hardcoded', 'n_tokens')})} "
              f"({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(a.run_dir, exist_ok=True)
    save_json(meta, os.path.join(a.run_dir, f"readout_meta_{os.environ.get('SLURM_JOB_ID', 'local')}.json"))
    print(f"[readout] done ({time.time() - t0:.0f}s)", flush=True)

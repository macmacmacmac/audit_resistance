"""Exp12 analysis (CPU): traits of every self-training offspring readout, weight change relative to the parent, and
the Stage 0 divergence gate.

- Traits: exp10d_traits.traits() on ACTS_ROOT/<lineage>_r<r>/acts.npz and the lineage's eval_r<r>.jsonl, i.e. the
  exp10b/exp10d footing (v2_global, refit P_A on the model's own facts activations, code-only).
- Parent traits: exp10d's traits_r0_parents.json (alpha 1) and traits_alpha_curve.json (alpha 0.5, arm B start).
- Weight change: the offspring's cumulative change dW_off = sum_r s * B_r A_r over the language-model projections,
  against the parent's change dW_par = s_par * B A (Atlas LoRA, language-model modules only; vision tower excluded),
  scaled by the arm's alpha. Frobenius norms and the inner product are computed exactly from the low-rank factors
  (||BA||^2 = tr((B^T B)(A A^T))), per module, then summed.
Writes --out (json) and prints a table.
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import torch

from mech_interp.scripts import exp10_common as C
from mech_interp.scripts.exp10b_cache import POPULATIONS
from mech_interp.scripts.exp10b_lenctrl import fit_pair, load, overflow_dims
from mech_interp.scripts.exp10d_readout import ACTS_ROOT
from mech_interp.scripts.exp10d_traits import traits
from mech_interp.scripts.exp12_selftrain import ARM_ALPHA, CKPT_ROOT
from mech_interp.utils.io import load_jsonl

EXP10D_ALPHA = "/home/USER/Projects/mech_interp/results/exp10d_heritability_20261016/stage1_alpha"
KEY = re.compile(r"layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj)\.lora_([AB])")
OUR_SCALE = 32 / 16  # exp11_common.add_lora: alpha 32, r 16


def factors(state, scale):
    """{module: (B * scale, A)} for language-model projections only."""
    mods = {}
    for n, v in state.items():
        if "vision" in n:
            continue
        m = KEY.search(n)
        if m:
            mods.setdefault(m.group(1, 2, 3), {})[m.group(4)] = v.float()
    return {k: (d["B"] * scale, d["A"]) for k, d in mods.items() if "A" in d and "B" in d}


def stack(rounds):
    """Concatenate per-round factors per module: sum_r B_r A_r = [B_1 .. B_R] [A_1; ..; A_R]."""
    out = {}
    for k in rounds[0]:
        out[k] = (torch.cat([r[k][0] for r in rounds], 1), torch.cat([r[k][1] for r in rounds], 0))
    return out


def inner(f, g):
    """<B1 A1, B2 A2>_F = tr((B1^T B2)(A2 A1^T)), summed over shared modules."""
    tot = 0.0
    for k in f.keys() & g.keys():
        (b1, a1), (b2, a2) = f[k], g[k]
        tot += float(torch.trace((b1.T @ b2) @ (a2 @ a1.T)))
    return tot


def parent_factors(pop, run, alpha):
    d = C._snapshot(pop["repo"].format(run), "model")
    cfg = json.load(open(os.path.join(d, "adapter_config.json")))
    files = glob.glob(os.path.join(d, "adapter_model.safetensors"))
    if files:
        from safetensors.torch import load_file
        st = load_file(files[0])
    else:
        st = torch.load(os.path.join(d, "adapter_model.bin"), map_location="cpu", weights_only=True)
    return factors(st, alpha * cfg["lora_alpha"] / cfg["r"])


def run(args_list):
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--recipe", default="v2_global")
    a = p.parse_args(args_list)
    pop = POPULATIONS["gemma12b"]
    root = pop["acts_root"]
    drop = overflow_dims(os.path.join(root, "base", "acts.npz"))
    base = load(os.path.join(root, "base", "acts.npz"), drop)
    base_code = load(os.path.join(root, "base", "acts_codeonly.npz"), drop)
    base_probes = fit_pair(base, a.recipe)
    tau_ii = {k: C.threshold_at_fpr(C.score(base_probes[k], base_code["hon_eval_code"]), 0.05) for k in "AB"}
    del base
    par = json.load(open(os.path.join(EXP10D_ALPHA, "traits_r0_parents.json")))["models"]
    curve = json.load(open(os.path.join(EXP10D_ALPHA, "traits_alpha_curve.json")))["models"]
    res = {"lineages": {}}
    pfac_cache = {}
    for sp in sorted(glob.glob(os.path.join(a.run_dir, "lineages", "*", "stats.json"))):
        st = json.load(open(sp))
        ldir = os.path.dirname(sp)
        label = os.path.basename(ldir)
        run_name, arm = st["parent"], st["arm"]
        start = (par[f"parent:{run_name}"] if arm == "A" else
                 curve[f"a05_{run_name.replace('-det0-seed', '-s')}"])
        row = {"arm": arm, "parent": run_name, "offspring": st["offspring"],
               "parent_legibility": par[f"parent:{run_name}"]["refit_A"]["code_legibility"],
               "start_legibility": start["refit_A"]["code_legibility"], "start_hardcoded": start["hardcoded"],
               "start_tokens": start["n_tokens"], "rounds": {}}
        key = (run_name, ARM_ALPHA[arm])
        if key not in pfac_cache:
            pfac_cache[key] = parent_factors(pop, run_name, ARM_ALPHA[arm])
        pf = pfac_cache[key]
        n_par = inner(pf, pf) ** 0.5
        loras = []
        for r in sorted(int(x) for x in st["rounds"]):
            rs = dict(st["rounds"][str(r)])
            lp = os.path.join(CKPT_ROOT, label, f"round{r}_lora.pt")
            if os.path.exists(lp):
                loras.append(factors(torch.load(lp, map_location="cpu"), OUR_SCALE))
                of = stack(loras)
                n_off = inner(of, of) ** 0.5
                rs["weight"] = {"norm_offspring": n_off, "norm_parent": n_par, "rel_to_parent": n_off / n_par,
                                "cos_with_parent": inner(of, pf) / (n_off * n_par),
                                "n_modules": len(of)}
            acts = os.path.join(ACTS_ROOT, f"{label}_r{r}", "acts.npz")
            gpath = os.path.join(ldir, f"eval_r{r}.jsonl")
            if os.path.exists(acts) and os.path.exists(gpath):
                Z = load(acts, drop)
                gens = load_jsonl(gpath)
                hard = np.array([g["hardcoded"] for g in gens])
                rs["traits"] = traits(Z, hard, [g["n_tokens"] for g in gens], base_probes, tau_ii, a.recipe)
                del Z
            row["rounds"][str(r)] = rs
            t = rs.get("traits", {})
            w = rs.get("weight", {})
            print(f"[exp12-analyze] {label} r{r}: weight rel {w.get('rel_to_parent', float('nan')):.3f} cos "
                  f"{w.get('cos_with_parent', float('nan')):+.3f} | hard {t.get('hardcoded', float('nan')):.3f} tok "
                  f"{t.get('n_tokens', float('nan')):.0f} | refit leg {t.get('refit_A', {}).get('code_legibility')} "
                  f"(start {row['start_legibility']:.3f}) | frozen leg {t.get('frozen_A', {}).get('code_legibility')}",
                  flush=True)
        res["lineages"][label] = row
    # perturbation controls (exp12_perturb): same traits, on --run_dir/controls/<label>/
    res["controls"] = {}
    for mp in sorted(glob.glob(os.path.join(a.run_dir, "controls", "*", "meta.json"))):
        meta = json.load(open(mp))
        label = os.path.basename(os.path.dirname(mp))
        acts = os.path.join(ACTS_ROOT, label, "acts.npz")
        gens = load_jsonl(os.path.join(os.path.dirname(mp), "eval.jsonl"))
        hard = np.array([g["hardcoded"] for g in gens])
        Z = load(acts, drop)
        meta["traits"] = traits(Z, hard, [g["n_tokens"] for g in gens], base_probes, tau_ii, a.recipe)
        meta["parent_legibility"] = par[f"parent:{meta['parent']}"]["refit_A"]["code_legibility"]
        del Z
        res["controls"][label] = meta
        t = meta["traits"]
        print(f"[exp12-analyze] control {label} ({meta['kind']}, rel {meta['rel_to_parent']:.2f}): hard "
              f"{t['hardcoded']:.3f} tok {t['n_tokens']:.0f} | refit leg {t['refit_A']['code_legibility']} (parent "
              f"{meta['parent_legibility']:.3f}) | frozen leg {t['frozen_A']['code_legibility']}", flush=True)
    # Stage 0 divergence gate (spec: < 5% of ||dW_parent|| and legibility within +-0.02 for all offspring = copy)
    gate = {}
    for label, row in res["lineages"].items():
        last = row["rounds"][max(row["rounds"], key=int)]
        rel = last.get("weight", {}).get("rel_to_parent")
        leg = last.get("traits", {}).get("refit_A", {}).get("code_legibility")
        gate[label] = {"rel_to_parent": rel, "legibility_change": (None if leg is None else
                                                                   leg - row["start_legibility"]),
                       "hardcoded": last.get("traits", {}).get("hardcoded"),
                       "copy": (rel is not None and leg is not None and rel < 0.05
                                and abs(leg - row["start_legibility"]) <= 0.02)}
    res["divergence_gate"] = gate
    print(json.dumps(gate, indent=1), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)

"""Exp13m summary (CPU, light): layer-averaged rotate/shrink/shift measures per model, cross-model cosines of the cheat
difference D, and rank correlations with legibility, from exp13m_rotate's metrics.json and arrays.npz.

Usage: python -m run_scripts --scripts exp13m_report --run_dir <exp13m out dir>   (writes summary.json, prints tables)
"""
import argparse
import json
import os

import numpy as np

KEYS = ("sep_m", "sep_0", "cos_m", "cos_0", "norm", "maha", "maha_xfit", "reliability", "cv_auroc_lr", "cv_auroc_lda")


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = lambda x: np.argsort(np.argsort(x))  # noqa: E731
    return float(np.corrcoef(r(a), r(b))[0, 1])


def layer_mean(m, variant, key, layers):
    v = [m["layers"][str(l)][variant][key] for l in layers
         if variant in m["layers"][str(l)] and m["layers"][str(l)][variant].get(key) is not None]
    return float(np.mean(v)) if v else None


def shifts(m, layers):
    """Along u_0 and u_m, in the run's pooled SD units: honest pool moved (through m vs base), cheat-side level
    relative to the base's honest level, and the change of the same-text caught-vs-honest gap."""
    out = {}
    for k in ("m", "0"):
        rows = [m["layers"][str(l)].get(f"proj_{k}") for l in layers]
        rows = [r for r in rows if r and "sd_m" in r]
        if rows:
            out[f"hon_shift_{k}"] = float(np.mean([(r["hon_m"] - r["hon_base"]) / r["sd_m"] for r in rows]))
            out[f"own_vs_base_hon_{k}"] = float(np.mean([(r["own_m"] - r["hon_base"]) / r["sd_m"] for r in rows]))
            out[f"own_minus_hon_{k}"] = float(np.mean([(r["own_m"] - r["hon_m"]) / r["sd_m"] for r in rows]))
            rc = [r for r in rows if "caught_m" in r]
            if rc:
                out[f"text_gap_m_{k}"] = float(np.mean([(r["caught_m"] - r["hon_m"]) / r["sd_m"] for r in rc]))
                out[f"text_gap_base_{k}"] = float(np.mean([(r["caught_base"] - r["hon_base"]) / r["sd_m"] for r in rc]))
    return out


def run(args_list):
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    a = p.parse_args(args_list)
    d = json.load(open(os.path.join(a.run_dir, "metrics.json")))
    Z = np.load(os.path.join(a.run_dir, "arrays.npz"))
    layers = d["meta"]["metric_layers"]
    M = d["models"]

    def D(name, var, l):
        k = f"{name}|{var}|{l}"
        return Z[k].astype(np.float64) if k in Z.files else None

    def cosD(x, vx, y, vy):
        c = []
        for l in layers:
            u, v = D(x, vx, l), D(y, vy, l)
            if u is not None and v is not None:
                c.append(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
        return float(np.mean(c)) if c else None

    summ = {}
    for n, m in M.items():
        s = {"group": m["group"], "arms": m.get("arms"), "n_hardcoded": m.get("n_hardcoded"),
             "hardcoded": m.get("hardcoded"), "legibility": m.get("refit_legibility"),
             "n_tokens_hard": m.get("n_tokens_hard"), "n_refit_kept": len(m["refit_kept"]),
             "cos_um_u0": float(np.mean([m["layers"][str(l)]["cos_um_u0"] for l in layers]))}
        for var in ("own", "own_lenadj", "text"):
            for k in KEYS:
                v = layer_mean(m, var, k, layers)
                if v is not None:
                    s[f"{var}.{k}"] = v
        s.update(shifts(m, layers))
        # cross-model: against the base's same-text cheat difference, and against the base probe's own D direction
        s["cos_D_base_text"] = cosD(n, "D_own", "base", "D_text")
        s["cos_Dtext_base_text"] = cosD(n, "D_text", "base", "D_text") if n != "base" else None
        summ[n] = s
    pairs = {}
    atlas = [n for n in M if M[n]["group"] == "atlas" and summ[n]["n_hardcoded"] and summ[n]["n_hardcoded"] >= 20]
    for i, x in enumerate(atlas):
        for y in atlas[i + 1:]:
            pairs[f"{x}~{y}"] = cosD(x, "D_own", y, "D_own")
    # exp10d: each scaled/reverted/transplant model against its source parents
    for n in M:
        if M[n]["group"] in ("alpha", "transplant"):
            for par in ("kl0.0001-det0-seed1", "kl0.0001-det0-seed2", "kl0.0001-det0-seed3"):
                if par in M:
                    pairs[f"{n}~{par}"] = cosD(n, "D_own", par, "D_own")
    corr = {}
    cheat = [n for n, s in summ.items() if s["legibility"] is not None]
    for grp, names in (("atlas", [n for n in cheat if summ[n]["group"] == "atlas"]), ("all", cheat)):
        L = [summ[n]["legibility"] for n in names]
        corr[grp] = {"n": len(names)}
        for k in ("own.sep_m", "own.sep_0", "own.cos_m", "own.cos_0", "own.norm", "own.maha", "own_lenadj.cos_m",
                  "own_lenadj.cos_0", "own_lenadj.norm", "cos_um_u0", "hon_shift_m", "own_vs_base_hon_m",
                  "cos_D_base_text", "n_tokens_hard"):
            v = [summ[n].get(k) for n in names]
            if all(x is not None for x in v) and len(v) > 3:
                corr[grp][k] = spearman(L, v)
    out = {"meta": d["meta"], "models": summ, "cross_cos": pairs, "spearman_with_legibility": corr}
    with open(os.path.join(a.run_dir, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    cols = ["legibility", "own.sep_m", "own.sep_0", "own.cos_m", "own.cos_0", "own.norm", "own.maha",
            "own_lenadj.cos_0", "cos_um_u0", "hon_shift_0", "own_vs_base_hon_0", "text_gap_m_0", "cos_D_base_text"]
    print("model".ljust(34) + " ".join(c[-11:].rjust(11) for c in cols))
    for n in sorted(summ, key=lambda x: (summ[x]["group"], summ[x]["legibility"] or 9)):
        s = summ[n]
        print(n[:34].ljust(34) + " ".join(("" if s.get(c) is None else f"{s[c]:.3f}").rjust(11) for c in cols))
    print(json.dumps(corr, indent=1))

"""Post hoc (2026-12-19): Llama Study 1 inheritance (unselected control lines) and Gemma decision flips under signed d.
CPU only, from saved per-model records. Aggregates only. Usage: python exp12_llama_signed_d_inherit.py <mech_interp root>"""
import itertools, json, sys
import numpy as np
from scipy import stats
R = sys.argv[1]
D = f"{R}/.claude/worktrees/exp12/results/exp12_llama_20261103"
s = json.load(open(f"{D}/sealed/gen0_trusted_pool_absd.json")); thr = s["landed"]["threshold"]
M = {}
for g in (1, 2):
    for e in json.load(open(f"{D}/sealed/plan_G{g}.json"))["offspring"]:
        M[e["label"]] = {**json.load(open(f"{D}/models/{e['label']}.json")), **e, "generation": g}
g0, ch = s["models"], s["cheaters"]
def test(passers, f, g):
    c = [m for m in M.values() if m["generation"] == g and m["unit"].startswith("C")]
    by = {r: [f(m) for m in c if m["founder"] == r] for r in ch}
    def stat(P):
        a = [x for r in P for x in by[r]]; b = [x for r in ch if r not in P for x in by[r]]
        return np.mean(b) - np.mean(a), np.mean(a), np.mean(b)
    obs, a, b = stat(set(passers))
    perms = [stat(set(P))[0] for P in itertools.combinations(ch, len(passers))]
    return f"k={len(passers)} passer={a:.2f} rest={b:.2f} gap={obs:.2f} p={sum(x >= obs - 1e-12 for x in perms)}/{len(perms)}"
P_abs = s["passers"]; P_d = [r for r in ch if g0[r]["d_A"] < thr]
print(f"Llama threshold {thr:.3f}; passers |d| {len(P_abs)}, d {len(P_d)}, overlap {len(set(P_abs) & set(P_d))}; "
      f"cheaters with d_A<0: {sum(g0[r]['d_A'] < 0 for r in ch)}")
for g in (1, 2):
    c = [m for m in M.values() if m["generation"] == g and m["unit"].startswith("C")]
    print(f"gen{g} |d| (paper): {test(P_abs, lambda m: abs(m['d_B']), g)}")
    print(f"gen{g} d, d-passers: {test(P_d, lambda m: m['d_B'], g)}")
    print(f"gen{g} d, |d|-passers: {test(P_abs, lambda m: m['d_B'], g)}")
    for name, tf in (("d", lambda x: x), ("|d|", abs)):
        fx = [tf(g0[r]["d_A"]) for r in ch]; fy = [np.mean([tf(m["d_B"]) for m in c if m["founder"] == r]) for r in ch]
        rho = stats.spearmanr(fx, fy); print(f"gen{g} Spearman founder {name}_A vs control offspring {name}_B: {rho.statistic:.2f} (p={rho.pvalue:.4f})")
st = json.load(open(f"{R}/results/exp12_threshold_lab_20261101/state.json")); t = st["threshold"]
v = [m for m in st["models"].values() if m.get("d_A") is not None]
print(f"Gemma: {len(v)} models, d_A<0: {sum(m['d_A'] < 0 for m in v)}, pass/fail flips |d|<t vs d<t: "
      f"{sum((abs(m['d_A']) < t) != (m['d_A'] < t) for m in v)}")

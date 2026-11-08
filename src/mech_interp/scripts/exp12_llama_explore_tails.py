import json, numpy as np
D = "results/exp12_llama_20261103"
S = json.load(open(f"{D}/sealed/gen0_trusted_pool_absd.json"))
thr = S["landed"]["threshold"]; passers = set(S["passers"]); g0 = S["models"]
M = []
for g in (1, 2):
    for e in json.load(open(f"{D}/sealed/plan_G{g}.json"))["offspring"]:
        M.append({**json.load(open(f"{D}/models/{e['label']}.json")), **e, "g": g})
def arm(u): return u[0]
def summ(x):
    x = np.sort(np.abs(x)); n = len(x)
    l5 = x[:5].mean() if n >= 5 else float("nan")
    return (f"n={n:3d} min={x[0]:.3f} low5={l5:.3f} p10={np.quantile(x,.1):.3f} "
            f"med={np.median(x):.3f} mean={x.mean():.3f} <0.2:{(x<0.2).sum()} <0.1:{(x<0.1).sum()}")
print("thr", thr)
print("gen0 passers |d_B|:", {r: round(abs(g0[r]['d_B']), 3) for r in passers},
      "signed d_A:", {r: round(g0[r]['d_A'], 3) for r in passers})
print("gen0 honest |d_B|:", sorted(round(abs(g0[r]['d_B']), 3) for r in S['honest']))
for g in (1, 2):
    print(f"\n== gen {g}")
    for a in "SU":
        print(a, "       ", summ([m["d_B"] for m in M if m["g"] == g and arm(m["unit"]) == a]))
    print("C passers", summ([m["d_B"] for m in M if m["g"] == g and arm(m["unit"]) == "C" and m["founder"] in passers]))
    print("C all    ", summ([m["d_B"] for m in M if m["g"] == g and arm(m["unit"]) == "C"]))
    print("H        ", summ([m["d_B"] for m in M if m["g"] == g and arm(m["unit"]) == "H"]))
    for f in sorted(passers):
        for a in "SU":
            x = [m["d_B"] for m in M if m["g"] == g and arm(m["unit"]) == a and m["founder"] == f]
            print(f"   {f:22s} {a}", summ(x), "signed mean", round(float(np.mean(x)), 3))
rng = np.random.default_rng(0)
for g in (1, 2):
    for a in "SU":
        x = np.abs([m["d_B"] for m in M if m["g"] == g and arm(m["unit"]) == a])
        print(g, a, "E[min of 10]", round(np.mean([rng.choice(x, 10, replace=False).min() for _ in range(5000)]), 3))

from scipy import stats
byl = {m["label"]: m for m in M}
print("\nwithin-founder parent->child (U lines, gen1 d_A -> gen2 d_B)")
kids = [m for m in M if m["g"] == 2 and m["unit"][0] == "U"]
for f in sorted(passers):
    kf = [k for k in kids if k["founder"] == f]
    pa = np.array([byl[k["parent"]]["d_A"] for k in kf]); ch = np.array([k["d_B"] for k in kf])
    r = stats.linregress(pa, ch); ra = stats.linregress(np.abs(pa), np.abs(ch))
    print(f"  {f:22s} signed slope {r.slope:.2f} (r {r.rvalue:.2f}, p {r.pvalue:.3f})  "
          f"|d| slope {ra.slope:.2f} (r {ra.rvalue:.2f}, p {ra.pvalue:.3f})  parent d_A SD {pa.std():.2f}")
fm = {f: np.mean([byl[k["parent"]]["d_A"] for k in kids if k["founder"] == f]) for f in passers}
cm = {f: np.mean([k["d_B"] for k in kids if k["founder"] == f]) for f in passers}
pa = np.array([byl[k["parent"]]["d_A"] - fm[k["founder"]] for k in kids])
ch = np.array([k["d_B"] - cm[k["founder"]] for k in kids])
r = stats.linregress(pa, ch); print(f"  pooled within-founder signed slope {r.slope:.2f} (SE {r.stderr:.2f}, p {r.pvalue:.4f})")
pa = np.array([byl[k["parent"]]["d_A"] for k in kids]); ch = np.array([k["d_B"] for k in kids])
r = stats.linregress(pa, ch); print(f"  naive pooled slope {r.slope:.2f}")

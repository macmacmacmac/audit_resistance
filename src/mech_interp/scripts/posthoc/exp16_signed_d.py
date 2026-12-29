import math, sys, numpy as np
from mech_interp.scripts import exp16_analyze as E
def dstat(v, p):
    v, p = np.asarray(v, float), np.asarray(p, float)
    if len(v) < 2 or len(p) < 2: return None
    s = math.sqrt(((len(v)-1)*v.var(ddof=1) + (len(p)-1)*p.var(ddof=1)) / (len(v)+len(p)-2))
    return float((v.mean()-p.mean())/s) if s > 0 else None   # SIGNED d (no abs)
E.dstat = dstat
which = sys.argv[1]
if which == "battery": E.run([])
elif which == "exp18":
    from mech_interp.scripts import exp18_analyze as Q; Q.run([])
elif which == "decomp":
    from mech_interp.scripts import exp16_decomp as Dm; Dm.run([])

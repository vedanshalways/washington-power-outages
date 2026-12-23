"""Practice, third pass: real differences inside each storm (not only ranks), blends, and TabPFN on the graphics card."""
import sys, time
import numpy as np, pandas as pd
import r3_practice as r, r3_practice2 as q
from config import HIDDEN3
OUT = r.OUT; LOG = ("h_", "trees", "addresses", "road", "slope", "line_big_cells")
def centered(t, cols):
    x = t[cols].astype("float32").copy(); g = t.storm
    for c in cols:
        if c.startswith(LOG) and "share" not in c: x[c] = np.log1p(x[c].clip(lower=0))
    m = x.groupby(g).transform("mean"); x = x - m; x = x.fillna(0); hist = [c for c in cols if not c.startswith(("fx_", "wx_"))]
    s = x[hist].groupby(g).transform("std").replace(0, 1); x[hist] = x[hist] / s; return x.astype("float32")          # weather keeps its real units
def lin(X, y, w, Z, C=.003):
    from sklearn.linear_model import LogisticRegression
    sd = X.std(0) + 1e-6; return LogisticRegression(C=C, max_iter=500).fit(X / sd, y, sample_weight=w / w.mean()).decision_function(Z / sd)
def go(t, X, f):
    return np.concatenate([f(X[a].values, t.lost_power[a].values.astype(int), t.storm[a].values, X[b].values) for a, b in r.folds(t)])
def rk(v, p): return pd.Series(p).groupby([v.storm, v.grp]).rank(pct=True).values
if __name__ == "__main__":
    t, R, _, al = q.prepare(False); v = r.valid(t); S = q.SETS(al); keep = {}
    for k in ("h+wx", "h+fx", "h+fx+line", "all_fx"):
        c = centered(t, S[k])
        for C in (.0003, .003): keep[f"lin {k} {C}"] = go(t, c, lambda X, y, s, Z: lin(X, y, q.weights(s, y), Z, C)); r.show(f"lin centered {k} C={C}", r.grade(v, keep[f"lin {k} {C}"]))
        keep[f"x3c {k}"] = go(t, c, lambda X, y, s, Z: q.models("x3", X, y, q.weights(s, y), Z)); r.show(f"xgb centered {k}", r.grade(v, keep[f"x3c {k}"]))
    for k in ("h+wx", "h+fx"): keep[f"lr {k}"] = np.load(OUT + f"practice/p2_lr_{k}_0.npy")
    keep["simple"] = v.h_outages_yr.values
    for n, L in {"blend fx: lin+xgb": ["lin h+fx 0.003", "x3c h+fx"], "blend fx: lr+lin+xgb": ["lr h+fx", "lin h+fx 0.003", "x3c h+fx+line"], "blend fx + simple": ["lr h+fx", "x3c h+fx+line", "simple"],
                 "blend wx: lr+lin+xgb": ["lr h+wx", "lin h+wx 0.003", "x3c h+wx"], "blend wx + simple": ["lr h+wx", "x3c h+wx", "simple"]}.items():
        r.show(n, r.grade(v, sum(rk(v, keep[a]) for a in L)))
    pd.to_pickle(keep, OUT + "practice/p3.pkl")

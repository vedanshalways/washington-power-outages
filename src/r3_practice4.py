"""Practice, fourth pass: many ordinary outage days with real forecasts as extra teaching, and TabPFN."""
import time, sys
import numpy as np, pandas as pd
import r3_practice as r, r3_practice2 as q, r3_practice3 as z
OUT = r.OUT
if __name__ == "__main__":
    t, R, D, al = q.prepare(True); v = r.valid(t); S = q.SETS(al); keep = pd.read_pickle(OUT + "practice/p3.pkl"); print("day rows", len(D[0]), D[0].storm.nunique(), "days")
    for m, k in (("lr", "h+fx"), ("x3", "h+fx"), ("x3", "h+fx+line"), ("x3", "all_fx"), ("x5", "h+fx+line"), ("x5", "all_fx")):
        s = time.time(); p = q.run(t, R, D, m, S[k], True); keep[f"{m}d {k}"] = p; r.show(f"{m} {k} +days", r.grade(v, p), f"{time.time()-s:.0f}s")
    for k in ("h+fx", "h+wx"):
        s = time.time(); p = z.go(t, R[S[k]], lambda X, y, st, Z: r.fit_predict("tabpfn", X, y, None, Z)); keep[f"tabpfn {k}"] = p; r.show(f"tabpfn {k}", r.grade(v, p), f"{time.time()-s:.0f}s")
    pd.to_pickle(keep, OUT + "practice/p4.pkl")

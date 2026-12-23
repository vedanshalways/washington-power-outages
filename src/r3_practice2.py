"""Practice, second pass: clues ranked inside each storm, plus ordinary outage days as extra examples. Training cities and years only."""
import sys, time
import numpy as np, pandas as pd
import r3_practice as r
from config import HIDDEN3
OUT = r.OUT
def ranked(t, cols):
    x = t.groupby("storm")[cols].rank(pct=True).astype("float32").fillna(.5); return x
def prepare(days=True):
    t = r.load(); C = r.clue_sets(t); full = pd.read_parquet(OUT + "table.parquet"); assert "hidden_storm" in full
    t = full[~full.hidden_storm & ~full.city.isin(HIDDEN3)].reset_index(drop=True); drop = {"h_storms_seen", "month_sin", "month_cos"}
    al = [c for c in C["all"] if c not in drop]; X = ranked(t, al); D = None
    if days:
        D = pd.read_parquet(OUT + "table_days.parquet"); D = D[~D.city.isin(HIDDEN3)].reset_index(drop=True); assert (D.storm.str[4:] < "2025-10-01").all()
        sh = D.groupby("storm").lost_power.transform("mean"); D = D[sh > .003].reset_index(drop=True); a2 = [c for c in al if c in D]; DX = ranked(D, a2); D = (D[["storm", "city", "lost_power"]].assign(date=D.storm.str[4:]), DX)
    return t, X, D, al
def SETS(al):
    g = lambda *k: [c for c in al if c.startswith(k)]; fixed = [c for c in al if not c.startswith(("h_", "wx_", "fx_", "line"))]
    return {"h+wx": g("h_", "wx_"), "h+fx": g("h_", "fx_"), "h+fx+line": g("h_", "fx_", "line"), "fixed+fx": fixed + g("fx_"), "h+fx+fixed": g("h_", "fx_") + fixed, "all_fx": g("h_", "fx_", "line") + fixed}
def weights(st, y):       # each storm counts by the square root of its size
    n = pd.Series(y).groupby(np.asarray(st)).transform("sum").values; return 1 / np.sqrt(np.maximum(n, 20))
def models(name, X, y, w, Z, seed=0):
    if name == "lr":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=.003, max_iter=400).fit(X, y, sample_weight=w / w.mean()).predict_proba(Z)[:, 1]
    k = {"x1": dict(max_depth=1, n_estimators=300), "x2": dict(max_depth=2, n_estimators=250), "x3": dict(max_depth=3, n_estimators=200, min_child_weight=300), "x5": dict(max_depth=5, n_estimators=200, min_child_weight=500, colsample_bytree=.25)}[name]
    return r.xgbm(seed, **{**dict(learning_rate=.04, reg_lambda=50, min_child_weight=100, colsample_bytree=.3, subsample=.6), **k}).fit(X, y, sample_weight=w / w.mean()).predict_proba(Z)[:, 1]
def run(t, X, D, name, cols, days):
    P = []; S = sorted(t.storm.unique())
    for a, b in r.folds(t):
        A = X.loc[a, cols].values; y = t.lost_power[a].values.astype(int); st = t.storm[a].values
        if days:
            m, DX = D; cut = t.storm[b].min(); k = (m.date < cut).values & ~m.city.isin(t.city[b].unique()).values; A = np.vstack([A, DX.loc[k, cols].values]); y = np.r_[y, m.lost_power[k].astype(int)]; st = np.r_[st, m.storm[k]]
        P.append(models(name, A, y, weights(st, y), X.loc[b, cols].values))
    return np.concatenate(P)
if __name__ == "__main__":
    t, X, D, al = prepare(False); v = r.valid(t); C = SETS(al); vx = pd.concat([X[b] for _, b in r.folds(t)], ignore_index=True)
    for c in [c for c in al if c.startswith("fx_")]: r.show("clue " + c, r.grade(v, vx[c].values))
    for m in ("lr", "x3", "x5"):
        for k in C:
            s = time.time(); p = run(t, X, None, m, C[k], False); np.save(OUT + f"practice/p2_{m}_{k}_0.npy", p); r.show(f"{m} {k}", r.grade(v, p), f"{time.time()-s:.0f}s")
    L = r.grade(v, np.load(OUT + "practice/p2_lr_h+fx_0.npy")); B = r.grade(v, v.h_outages_yr.values); print(L.assign(simple_auc=B.auc).round(3).to_string())

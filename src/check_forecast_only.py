"""Check made after scoring: two past-outage clues (h_storm_share_similar and its 1 km version) chose similar old storms using weather recorded close to storm time.
Retrain the forecast-only AI without them, same settings, and score rounds 3, 4 and 5 again. The saved guesses are not changed."""
import json, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
import r3_practice as r, r3_practice2 as q, r3_practice3 as z
from r3_final import ranks
from config import HIDDEN3, NEW_CITIES
BAD = {"h_storm_share_similar", "h_storm_share_similar_1km"}
t = pd.read_parquet(r.OUT + "table.parquet"); al0 = [c for c in r.clue_sets(t)["all"] if c not in {"h_storms_seen", "month_sin", "month_cos"}]
order = sorted(t.storm.unique()); a = (~t.hidden_storm & ~t.city.isin(HIDDEN3) & t.storm.isin(order[6:])).values; y = t.lost_power.values[a].astype(int); w = q.weights(t.storm.values[a], y)
print("training rows", a.sum(), "out", y.mean().round(4), "cities", t.city[a].nunique(), "storms", t.storm[a].nunique())
n3 = t[t.hidden_storm].reset_index(drop=True); n4 = pd.read_parquet("data/processed/round4/table.parquet").query("hidden_storm").reset_index(drop=True); n5 = pd.read_parquet("data/processed/round5/table.parquet"); n5["night"] = n5.storm; n5["storm"] = n5.storm + "|" + n5.area
import geopandas as gpd; tc = gpd.read_parquet("data/processed/round5/squares.parquet").set_index("cell_id").tree_cover
P = {}
for tag, al in (("saved", al0), ("fixed", [c for c in al0 if c not in BAD])):
    S = q.SETS(al); H, L = S["h+fx"], S["h+fx+line"]; X = q.ranked(t, H).loc[a].values; C = z.centered(t, L).loc[a].values; print(tag, len(H), len(L), "clues", len([c for c in H if c[:2] == "h_"]), "past")
    for k, n in (("3", n3), ("4", n4), ("5", n5)):
        st = n.storm.values; P[tag, k] = ranks(q.models("lr", X, y, w, q.ranked(n, H).values), st) + ranks(q.models("x3", C, y, w, z.centered(n, L).values), st) + ranks(n.h_outages_yr, st)
def table(n, k, keep, tree):
    o = n[["cell_id", "city", "col", "row", "storm", "lost_power"]].copy(); o["night"] = n.night if k == "5" else n.storm; o["area"] = n.area if k == "5" else "all"; o["trees"], o["past"], o["saved"], o["fixed"] = tree, n.h_outages_yr, P["saved", k], P["fixed", k]
    o["y"] = o.lost_power.astype(int); o["block"] = o.city + (o.col // 8).astype(str) + "_" + (o.row // 8).astype(str); return o[keep].reset_index(drop=True)
M = ["trees", "past", "saved", "fixed"]
def auc(y, Z): return [roc_auc_score(y, Z[:, i]) for i in range(4)]
def score(name, o):
    G = {k: d for k, d in o.groupby(["area", "night"]) if .01 <= d.y.mean() < 1}; A = pd.DataFrame([auc(d.y.values, d[M].values) for d in G.values()], columns=M, index=pd.MultiIndex.from_tuples(G)); m = A.groupby(level=0).mean()
    top, eq = [], []
    for d in G.values(): k = max(1, round(.1 * len(d))); s = int(d.y.sum()); I = {c: np.argsort(-d[c].values, kind="stable") for c in M}; top.append({c: d.y.values[I[c][:k]].mean() for c in M} | {"random": d.y.mean()}); eq.append({c: d.y.values[I[c][:s]].mean() for c in M})
    print(f"\n{name}: squares {o.cell_id.nunique()}, storms scored {len({k[1] for k in G})}\n  score", m.mean().round(3).to_dict(), "\n  top10", pd.DataFrame(top).mean().round(3).to_dict(), "\n  equal", pd.DataFrame(eq).mean().round(3).to_dict())
    if len(m) > 1: print(m.round(3).to_string())
    B = []; rng = np.random.default_rng(0); N = sorted({k[1] for k in G}); K = {k: [(g.y.values, g[M].values) for _, g in d.groupby("block")] for k, d in G.items()}
    for _ in range(500):
        pick = rng.choice(N, len(N)); V = []
        for ar in m.index:
            Q = []
            for s in pick:
                if (ar, s) not in K: continue
                h = K[ar, s]; i = rng.integers(0, len(h), len(h)); yy = np.concatenate([h[j][0] for j in i])
                if 0 < yy.sum() < len(yy): Q.append(auc(yy, np.concatenate([h[j][1] for j in i])))
            if Q: V.append(np.mean(Q, 0))
        B.append(np.mean(V, 0))
    B = pd.DataFrame(B, columns=M); f = lambda s: s.quantile([.025, .975]).round(3).tolist()
    for v in ("saved", "fixed"): print(" ", v, "range", f(B[v]), "over trees", f(B[v] - B.trees), "over past", f(B[v] - B.past))
o3 = table(n3, "3", np.ones(len(n3), bool), n3.trees_per_km2); o4 = table(n4, "4", n4.city.isin(NEW_CITIES).values, n4.trees_per_km2); o5 = table(n5, "5", np.ones(len(n5), bool), n5.cell_id.map(tc))
score("Round 3 hidden cities", o3[o3.city.isin(HIDDEN3)]); score("Round 3 training cities", o3[~o3.city.isin(HIDDEN3)]); score("Round 4", o4); score("Round 5", o5)
d = o4[o4.night == "2026-12-20"]; k = int(d.y.sum())
for c in M: i = np.argsort(-d[c].values, kind="stable")[:k]; print("Dec 20", c, "right", d.y.values[i].sum(), "of", k, d.assign(p=np.isin(np.arange(len(d)), i)).query("p").groupby("city").y.agg(["size", "sum"]).to_dict("index") if c in ("saved", "fixed") else "")
for c in ("saved", "fixed"): rr = d[d.city == "Renton"].sort_values(c, ascending=False).head(107); print("Renton top 107", c, rr.y.sum())
print("rank match saved vs fixed", *[round(pd.DataFrame(dict(a=P["saved", k], b=P["fixed", k])).corr("spearman").iloc[0, 1], 3) for k in "345"])
for k, f in (("3", "round3/final_predictions"), ("4", "round4/predictions"), ("5", "round5/predictions")): e = pd.read_parquet(f"data/processed/{f}.parquet"); o = {"3": o3, "4": o4, "5": o5}[k]; e["night"] = e.night if k == "5" else e.storm; j = o.merge(e[["cell_id", "night", "ai_forecast"]], on=["cell_id", "night"]); print("round", k, "saved file matches retrain", round(j.saved.corr(j.ai_forecast, method="spearman"), 5), len(j))

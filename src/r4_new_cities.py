"""The finished round 3 AI on cities it never saw. python src/r4_new_cities.py build | predict | score. Rules: MODEL_RULES_ROUND4.md"""
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from config import HIDDEN3, NEW_CITIES
P4 = "data/processed/round4/"; T4 = P4 + "table.parquet"; F = P4 + "predictions.parquet"
def build():
    import r3_table as b
    t = b.build(dirs=("", "round2/", "round3/", "round4/"), out=T4); print(t.shape, t[t.city.isin(NEW_CITIES)].groupby("city").cell_id.nunique().to_dict())
def predict():
    import r3_practice as r, r3_practice2 as q, r3_practice3 as z
    from r3_final import ranks
    t = pd.read_parquet(r.OUT + "table.parquet"); al = [c for c in r.clue_sets(t)["all"] if c not in {"h_storms_seen", "month_sin", "month_cos"}]; S = q.SETS(al); L = S["h+fx+line"]
    order = sorted(t.storm.unique()); a = (~t.hidden_storm & ~t.city.isin(HIDDEN3) & t.storm.isin(order[6:])).values      # exactly the round 3 training rows
    assert t.storm[a].max() < "2025-10-01" and not set(t.city[a]) & set(HIDDEN3 + NEW_CITIES)
    y = t.lost_power.values[a].astype(int); w = q.weights(t.storm[a].values, y); X = q.ranked(t, al).loc[a, S["h+fx"]].values; C = z.centered(t, L).loc[a].values
    n = pd.read_parquet(T4, columns=[c for c in t if c != "lost_power"]); n = n[n.hidden_storm].reset_index(drop=True); st = n.storm.values      # the answers are not even loaded
    o = n[["cell_id", "city", "col", "row", "storm"]].copy(); o["tree_count"] = n.trees_per_km2; o["past_outages"] = n.h_outages_yr
    f1 = q.models("lr", X, y, w, q.ranked(n, al)[S["h+fx"]].values); f2 = q.models("x3", C, y, w, z.centered(n, L).values)
    o["ai_forecast"] = ranks(f1, st) + ranks(f2, st) + ranks(o.past_outages, st)
    p = r.load(); v = r.valid(p); K = pd.read_pickle(r.OUT + "practice/p3.pkl"); g = z.rk(v, K["lr h+fx"]) + z.rk(v, K["x3c h+fx+line"]) + z.rk(v, v.h_outages_yr.values); sw = 1 / v.groupby("storm").storm.transform("size").values
    o["chance"] = LogisticRegression(C=1e6).fit(ranks(g, v.storm)[:, None], v.lost_power, sample_weight=sw / sw.mean()).predict_proba(ranks(o.ai_forecast, st)[:, None])[:, 1]
    old = pd.read_parquet(r.OUT + "final_predictions.parquet").merge(o, on=["cell_id", "storm"], suffixes=("_r3", "")); print("same AI as round 3? rank match on old squares:", round(old.groupby("storm").apply(lambda d: d.ai_forecast.corr(d.ai_forecast_r3, method="spearman")).min(), 4))
    o = o[o.city.isin(NEW_CITIES)].reset_index(drop=True); assert o.notna().all().all(); o.to_parquet(F); print(len(o), "guesses,", o.cell_id.nunique(), "squares,", o.storm.nunique(), "storms")
def score():
    o = pd.read_parquet(F).merge(pd.read_parquet(T4, columns=["cell_id", "storm", "lost_power"]), on=["cell_id", "storm"], validate="1:1")
    q = pd.read_parquet("data/processed/round3/final_predictions.parquet").query("city in @HIDDEN3").rename(columns={"pct_ai_forecast": "chance"}).merge(pd.read_parquet("data/processed/round3/table.parquet", columns=["cell_id", "storm", "lost_power"]), on=["cell_id", "storm"], validate="1:1")
    M = ["tree_count", "past_outages", "ai_forecast"]; sh = o.groupby("storm").lost_power.mean(); use = [s for s in sh.index if .01 <= sh[s] < 1]; print("share out:", sh.round(3).to_dict())
    A = pd.DataFrame({s: {m: roc_auc_score(d.lost_power, d[m]) for m in M} for s, d in o.groupby("storm") if s in use}).T; print(A.round(2).to_string()); print("average", A.mean().round(3).to_dict(), "storms", len(use))
    top = []
    for s, d in o.groupby("storm"):
        if s in use: k = max(1, round(.1 * len(d))); top.append({m: d.lost_power.values[np.argsort(-d[m].values, kind="stable")[:k]].mean() for m in M} | {"random": d.lost_power.mean()})
    print("top 10%:", pd.DataFrame(top).mean().round(3).to_dict())
    o["block"] = o.city + (o.col // 8).astype(str) + "_" + (o.row // 8).astype(str); G = {s: [(g.lost_power.values.astype(int), g[M].values) for _, g in o[o.storm == s].groupby("block")] for s in use}; rng = np.random.default_rng(0); B = []
    for _ in range(500):
        R = []
        for s in rng.choice(use, len(use)):
            i = rng.integers(0, len(G[s]), len(G[s])); yy = np.concatenate([G[s][j][0] for j in i]); Z = np.concatenate([G[s][j][1] for j in i])
            if 0 < yy.sum() < len(yy): R.append([roc_auc_score(yy, Z[:, k]) for k in range(3)])
        B.append(np.mean(R, 0))
    B = pd.DataFrame(B, columns=M); print("AI range", B.ai_forecast.quantile([.025, .975]).round(3).tolist(), *[f"lead over {m} {(B.ai_forecast - B[m]).quantile([.025, .975]).round(3).tolist()}" for m in M[:2]])
    d = pd.concat([o.assign(new=True), q.assign(new=False)]); c = d.groupby(["new", "city", "storm"]).agg(squares=("cell_id", "size"), really_out=("lost_power", "sum"), ai_expected=("chance", "sum")).reset_index(); c.to_csv(P4 + "city_tables.csv", index=False)
    e = c[c.storm == "2026-12-20"].drop(columns="storm"); m = c.groupby(["new", "city"])[["squares", "really_out", "ai_expected"]].mean().reset_index()
    for n, x in (("Dec 20, 2026", e), ("average of 9 storms", m)): x = x.assign(real_pct=100 * x.really_out / x.squares, ai_pct=100 * x.ai_expected / x.squares); print("\n" + n + "\n" + x.sort_values(["new", "city"], ascending=[False, True]).round(1).to_string(index=False))
    x = o[o.storm == "2026-12-20"]; print("\nDec 20 ranking inside Renton:", round(roc_auc_score(x.lost_power[x.city == "Renton"], x.ai_forecast[x.city == "Renton"]), 3) if x[x.city == "Renton"].lost_power.nunique() > 1 else "all the same")
if __name__ == "__main__": {"build": build, "predict": predict, "score": score}[sys.argv[1]]()

"""python src/r3_final.py predict | score. Rules: MODEL_RULES_ROUND3.md"""
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
import r3_practice as r, r3_practice2 as q
from config import HIDDEN3
OUT = r.OUT; F = OUT + "final_predictions.parquet"; NAMES = {"tree_count": "Tree count", "past_outages": "Past outages", "ai_forecast": "AI, forecast only", "ai_main": "AI, main"}
def ranks(p, storm): return pd.Series(np.asarray(p)).groupby(np.asarray(storm)).rank(pct=True).values
def predict():
    import r3_practice3 as z
    t = pd.read_parquet(OUT + "table.parquet"); drop = {"h_storms_seen", "month_sin", "month_cos"}; al = [c for c in r.clue_sets(t)["all"] if c not in drop]; S = q.SETS(al)
    order = sorted(t.storm.unique()); a = (~t.hidden_storm & ~t.city.isin(HIDDEN3) & t.storm.isin(order[6:])).values; b = t.hidden_storm.values
    assert t.storm[a].max() < "2025-10-01" and not set(t.city[a]) & set(HIDDEN3) and t.storm[b].min() >= "2025-10-01"
    y = t.lost_power.values[a].astype(int); w = q.weights(t.storm[a].values, y); X = q.ranked(t, al)
    o = t.loc[b, ["cell_id", "city", "col", "row", "storm"]].reset_index(drop=True); st = o.storm.values
    o["tree_count"] = t.trees_per_km2.values[b]; o["past_outages"] = t.h_outages_yr.values[b]
    o["ai_main"] = q.models("lr", X.loc[a, S["h+wx"]].values, y, w, X.loc[b, S["h+wx"]].values)
    f1 = q.models("lr", X.loc[a, S["h+fx"]].values, y, w, X.loc[b, S["h+fx"]].values); L = S["h+fx+line"]; c = z.centered(t, L); f2 = q.models("x3", c.loc[a].values, y, w, c.loc[b].values)
    o["ai_forecast"] = ranks(f1, st) + ranks(f2, st) + ranks(o.past_outages, st)
    p = r.load(); v = r.valid(p); K = pd.read_pickle(OUT + "practice/p3.pkl"); K["simple"] = v.h_outages_yr.values      # percentages: from practice guesses only
    P = {"tree_count": v.trees_per_km2.values, "past_outages": K["simple"], "ai_main": K["lr h+wx"], "ai_forecast": sum(z.rk(v, K[k]) for k in ("lr h+fx", "x3c h+fx+line", "simple"))}
    sw = 1 / v.groupby("storm").storm.transform("size").values
    for k, g in P.items(): o["pct_" + k] = LogisticRegression(C=1e6).fit(ranks(g, v.storm)[:, None], v.lost_power, sample_weight=sw / sw.mean()).predict_proba(ranks(o[k], st)[:, None])[:, 1]
    o.to_parquet(F); print(len(o), "guesses:", o.storm.nunique(), "hidden storms,", o.city.nunique(), "cities; learned from", a.sum(), "rows")
def score():
    o = pd.read_parquet(F).merge(pd.read_parquet(OUT + "table.parquet", columns=["cell_id", "storm", "lost_power"]), on=["cell_id", "storm"], validate="1:1"); o["block"] = o.city + "_" + (o.col // 8).astype(str) + "_" + (o.row // 8).astype(str); rng = np.random.default_rng(0); keep = []
    def one(y, s, p):
        k = max(1, round(.1 * len(y))); return roc_auc_score(y, s), average_precision_score(y, s), y[np.argsort(-s, kind="stable")[:k]].mean(), ((p - y) ** 2).mean()
    for test, d in (("1 hidden storms, hidden cities", o[o.city.isin(HIDDEN3)]), ("2 hidden storms, training cities", o[~o.city.isin(HIDDEN3)])):
        sh = d.groupby("storm").lost_power.mean(); use = [s for s in sh.index if .01 <= sh[s] < 1]; print(f"\n=== TEST {test}: share out by storm {sh.round(3).to_dict()}; scored {len(use)}")
        R = {(s, m): one(d.lost_power[d.storm == s].values.astype(int), d.loc[d.storm == s, m].values, d.loc[d.storm == s, "pct_" + m].values) for s in use for m in NAMES}
        T = pd.DataFrame(R, index=["auc", "pr", "top10", "brier"]).T; T["share"] = [sh[s] for s, _ in T.index]; keep.append(T.assign(test=test[0])); print(T.auc.unstack()[list(NAMES)].round(2).to_string()); M = T.groupby(level=1).mean().loc[list(NAMES)]; print(M.round(3).to_string())
        blocks = {s: [g for _, g in d[d.storm == s].groupby("block")] for s in use}; B = []
        G = {s: [(g.lost_power.values.astype(int), g[list(NAMES)].values) for g in blocks[s]] for s in use}
        for _ in range(500):
            A = []
            for s in rng.choice(use, len(use)):
                i = rng.integers(0, len(G[s]), len(G[s])); y = np.concatenate([G[s][j][0] for j in i]); Z = np.concatenate([G[s][j][1] for j in i])
                if 0 < y.sum() < len(y): A.append([roc_auc_score(y, Z[:, k]) for k in range(4)])
            B.append(np.mean(A, 0))
        B = pd.DataFrame(B, columns=list(NAMES))
        for a in ("ai_main", "ai_forecast"):
            print(f"{NAMES[a]:18} {M.auc[a]:.3f} ({B[a].quantile(.025):.3f} to {B[a].quantile(.975):.3f})", *[f"| lead over {NAMES[k]}: {M.auc[a]-M.auc[k]:+.3f} ({(B[a]-B[k]).quantile(.025):+.3f} to {(B[a]-B[k]).quantile(.975):+.3f})" for k in ("tree_count", "past_outages")])
        if "2026-12-20" in use: print("without Dec 20, 2026:", T.drop("2026-12-20", level=0).groupby(level=1).auc.mean().round(3).to_dict())
    pd.concat(keep).to_csv(OUT + "final_scores.csv")
if __name__ == "__main__": {"predict": predict, "score": score}[sys.argv[1]]()

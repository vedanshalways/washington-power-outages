"""Equal picks: each method picks as many squares as really lost power in that storm. Score = share of picks that were right.
Extra comparison, chosen after the round 4 scores were seen. The guesses are not changed."""
import numpy as np, pandas as pd
P = "data/processed/round4/"; M = ["tree_count", "past_outages", "ai_forecast"]
o = pd.read_parquet(P + "predictions.parquet").merge(pd.read_parquet(P + "table.parquet", columns=["cell_id", "storm", "lost_power"]), on=["cell_id", "storm"], validate="1:1")
def picks(d, m, n): p = np.zeros(len(d), bool); p[np.argsort(-d[m].values, kind="stable")[:n]] = True; return p
R = []
for s, d in o.groupby("storm"):
    y = d.lost_power.values; n = int(y.sum())
    if y.mean() < .01: continue
    R.append(dict(storm=s, squares=len(d), out=n, random=n / len(d), **{m: (picks(d, m, n) & y).sum() / n for m in M}))
R = pd.DataFrame(R); R.to_csv(P + "equal_picks.csv", index=False); print((R.set_index("storm")).round(3).to_string()); print("average", R[["random"] + M].mean().round(3).to_dict())
d = o[o.storm == "2026-12-20"].copy(); n = int(d.lost_power.sum())
for m in M: d["p_" + m] = picks(d, m, n); d["hit_" + m] = d["p_" + m] & d.lost_power
print(d.groupby("city")[["lost_power"] + ["p_" + m for m in M] + ["hit_" + m for m in M]].sum().to_string()); print(d[["lost_power"] + ["hit_" + m for m in M]].sum().to_dict())

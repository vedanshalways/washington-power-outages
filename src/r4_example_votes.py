"""The three votes behind the final risk for the December 20, 2026 storm (explains the locked round 4 guesses, changes nothing)."""
import numpy as np, pandas as pd
import r3_practice as r, r3_practice2 as q, r3_practice3 as z
from r3_final import ranks
from config import HIDDEN3, NEW_CITIES
from r4_new_cities import P4, T4, F
t = pd.read_parquet(r.OUT + "table.parquet"); al = [c for c in r.clue_sets(t)["all"] if c not in {"h_storms_seen", "month_sin", "month_cos"}]; S = q.SETS(al); L = S["h+fx+line"]
order = sorted(t.storm.unique()); a = (~t.hidden_storm & ~t.city.isin(HIDDEN3) & t.storm.isin(order[6:])).values; y = t.lost_power.values[a].astype(int); w = q.weights(t.storm[a].values, y)
n = pd.read_parquet(T4); n = n[n.storm == "2026-12-20"].reset_index(drop=True); st = n.storm.values
f1 = q.models("lr", q.ranked(t, al).loc[a, S["h+fx"]].values, y, w, q.ranked(n, al)[S["h+fx"]].values); f2 = q.models("x3", z.centered(t, L).loc[a].values, y, w, z.centered(n, L).values)
o = n[["cell_id", "city", "lost_power", "h_outages_yr"]].copy(); o["vote_points"], o["vote_trees"], o["vote_past"] = ranks(f1, st), ranks(f2, st), ranks(n.h_outages_yr, st); o["total"] = o.vote_points + o.vote_trees + o.vote_past
p = pd.read_parquet(F).query("storm == '2026-12-20'")[["cell_id", "ai_forecast"]]; o = o.merge(p, on="cell_id"); print("largest gap from the locked guesses:", (o.total - o.ai_forecast).abs().max()); o["place"] = o.ai_forecast.rank(ascending=False, method="first").astype(int)
o.to_csv(P4 + "example_votes.csv", index=False); print(len(n), "squares ranked,", len(o), "in new cities"); R = o[o.city == "Renton"].sort_values("place")
print(R.iloc[[0]].to_string()); print(R[(R.place > 482) & R.lost_power].iloc[[0, 40, 84, -1]].to_string()); print(R[~R.lost_power].iloc[[0, -1]].to_string())

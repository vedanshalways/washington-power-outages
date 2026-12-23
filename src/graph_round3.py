"""B8: average score on hidden storms. B9: the December 20, 2026 storm in the four hidden cities."""
import geopandas as gpd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from config import GRAPHS, HIDDEN3
P = "data/processed/round3/"; s = pd.read_csv(P + "final_scores.csv", index_col=[0, 1]); s.index.names = ["storm", "m"]
N = [("tree_count", "Tree count only", "#c9c9c4"), ("ai_main", "AI, main\n(storm weather)", "#f0a868"), ("past_outages", "Past outages only", "#7a8fa6"), ("ai_forecast", "AI, forecast only", "#d95f0e")]
f, ax = plt.subplots(1, 2, figsize=(13, 5.6), layout="constrained", sharey=True)
for a, k, n in zip(ax, (1, 2), ("Cities it never studied", "Cities it studied")):
    v = s[s.test == k].groupby(level=1).auc.mean(); r = a.bar([x[1] for x in N], [v[x[0]] for x in N], color=[x[2] for x in N], width=.65); a.bar_label(r, fmt="%.2f", fontsize=14, padding=3)
    a.axhline(.5, color="#444", ls="--", lw=1.2); a.text(3.45, .505, "coin flip", ha="right", fontsize=11); a.set_title(n, fontsize=14); a.set_ylim(0, 1); a.spines[["top", "right"]].set_visible(False); a.tick_params(axis="x", labelsize=11)
ax[0].set_ylabel("Ranking score (1.00 = perfect)", fontsize=12); f.suptitle("New storms: past outages are the best clue, and the AI adds little on top", fontsize=16)
f.savefig(GRAPHS / "B8_round3_scores.png", dpi=130); s.reset_index().to_csv(GRAPHS / "B8_round3_scores.csv", index=False)
o = pd.read_parquet(P + "final_predictions.parquet"); o = o[(o.storm == "2026-12-20") & o.city.isin(HIDDEN3)]; y = pd.read_parquet(P + "table.parquet", columns=["cell_id", "storm", "lost_power"]).query("storm == '2026-12-20'")
d = gpd.read_parquet(P + "grid.parquet")[["cell_id", "geometry"]].merge(o, on="cell_id").merge(y[["cell_id", "lost_power"]], on="cell_id"); d["rank"] = d.ai_forecast.rank(pct=True)
f, ax = plt.subplots(2, 4, figsize=(15, 8.6), layout="constrained")
for i, c in enumerate(HIDDEN3):
    x = d[d.city == c]; x.plot("rank", cmap="Oranges", vmin=0, vmax=1, ax=ax[0, i]); x.plot(color=np.where(x.lost_power, "#b5410b", "#e4e4e0"), ax=ax[1, i]); ax[0, i].set_title(c, fontsize=15, weight="bold")
for a in ax.flat: a.set_xticks([]); a.set_yticks([]); a.set_xlabel(""); a.set_ylabel(""); [q.set_visible(False) for q in a.spines.values()]
ax[0, 0].set_ylabel("AI's ranking, forecast only\n(darker = more likely out)", fontsize=13); ax[1, 0].set_ylabel("What happened\n(dark = lost power)", fontsize=13)
f.suptitle("December 20, 2026 snowstorm in four cities the AI never studied (score 0.60, only a little better than a coin flip)", fontsize=15); f.savefig(GRAPHS / "B9_round3_dec20.png", dpi=130); d.drop(columns="geometry").to_csv(GRAPHS / "B9_round3_dec20.csv", index=False)

"""B6: round 2 guess vs what happened in the hidden cities. B7: top 10% test."""
import geopandas as gpd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from config import *
from round2 import P2, answers
g = gpd.read_parquet(P2 / "grid.parquet")[["cell_id", "geometry"]]
d = g.merge(pd.read_csv(P2 / "predictions.csv"), on="cell_id").merge(answers(FRESH_TEST), on="cell_id", validate="1:1")
f, ax = plt.subplots(2, 4, figsize=(15, 8.6), layout="constrained")
for i, c in enumerate(FRESH_TEST):
    x = d[d.city == c]; x.plot("ai", cmap="Oranges", vmin=0, vmax=1, ax=ax[0, i])
    x.plot(color=np.where(x.lost_power, "#b5410b", "#e4e4e0"), ax=ax[1, i]); ax[0, i].set_title(c, fontsize=15, weight="bold")
for a in ax.flat: a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
ax[0, 0].set_ylabel("AI's guess\n(darker = more likely out)", fontsize=13); ax[1, 0].set_ylabel("What happened\n(dark = lost power)", fontsize=13)
f.suptitle("Round 2: the AI's guess against what happened, in four cities it never saw", fontsize=17)
f.savefig(GRAPHS / "B6_round2_predicted_vs_actual.png", dpi=130); d.drop(columns="geometry").to_csv(GRAPHS / "B6_round2_predicted_vs_actual.csv", index=False)
s = pd.read_csv(P2 / "scores.csv", index_col=[0, 1]); p = s.top10.unstack() * 100; b = s.share_out.unstack().ai * 100
f, a = plt.subplots(figsize=(10, 5.6), layout="constrained"); n = np.arange(4)
for k, (v, l, col) in enumerate([(b, "Picking at random", "#c9c9c4"), (p.simple, "Simple guess (more trees)", "#7a8fa6"), (p.ai, "AI, round 2", "#d95f0e")]):
    r = a.bar(n + (k - 1) * .27, v[FRESH_TEST], .25, label=l, color=col); a.bar_label(r, fmt="%.0f%%", fontsize=11, padding=2)
a.set_xticks(n, FRESH_TEST, fontsize=13); a.set_ylim(0, 112); a.set_yticks([]); a.spines[["top", "right", "left"]].set_visible(False); a.legend(frameon=False, fontsize=11, loc="upper right")
a.set_title("Of the 10% of squares each method called riskiest,\nhow many really lost power?", fontsize=15, loc="left")
f.savefig(GRAPHS / "B7_round2_top10.png", dpi=130); s.to_csv(GRAPHS / "B7_round2_top10.csv")

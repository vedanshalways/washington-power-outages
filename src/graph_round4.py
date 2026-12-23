"""B10: Renton, December 20, 2026. What the AI guessed next to what happened."""
import geopandas as gpd, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = "data/processed/round4/"
o = pd.read_parquet(P + "predictions.parquet").merge(pd.read_parquet(P + "table.parquet", columns=["cell_id", "storm", "lost_power"]), on=["cell_id", "storm"]); o = o[(o.storm == "2026-12-20") & (o.city == "Renton")]
g = gpd.read_parquet(P + "grid.parquet").query("city == 'Renton'"); d = g.merge(o[["cell_id", "ai_forecast", "lost_power"]], on="cell_id"); d["risk"] = d.ai_forecast.rank(pct=True) * 100
k = d.nlargest(round(.1 * len(d)), "ai_forecast"); print("riskiest 10%:", len(k), "really out", int(k.lost_power.sum()), "| all", d.lost_power.mean().round(3)); th = pd.qcut(d.risk, 3, labels=["low", "middle", "high"]); print(d.groupby(th, observed=True).lost_power.agg(["size", "sum", "mean"]))
f, a = plt.subplots(1, 2, figsize=(13, 7)); [g.plot(ax=x, color="#e6e6e6") for x in a]
d.plot("risk", ax=a[0], cmap="YlOrRd", legend=True, legend_kwds=dict(label="Risk rank (100 = riskiest)", shrink=.6)); a[0].set_title("What the AI predicted", fontsize=16)
d[~d.lost_power].plot(ax=a[1], color="#cfd8dc"); d[d.lost_power].plot(ax=a[1], color="#b2182b"); a[1].set_title("What really happened", fontsize=16)
from matplotlib.patches import Patch; a[1].legend(handles=[Patch(color="#b2182b", label="Lost power"), Patch(color="#cfd8dc", label="Kept power")], loc="lower center", bbox_to_anchor=(.5, -.08), ncol=2, fontsize=12, frameon=False)
[x.set_axis_off() for x in a]; f.suptitle("Renton, December 20, 2026 snowstorm (the AI never trained on Renton)", fontsize=17); f.tight_layout(); f.savefig("graphs/B10_round4_renton.png", dpi=130, facecolor="white")

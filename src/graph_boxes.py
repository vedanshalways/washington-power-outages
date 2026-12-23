"""B11: December 20, 2026 in the seven new cities. Boxes the AI pointed to, boxes that lost power, and where they match."""
import geopandas as gpd, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
P = "data/processed/round4/"
o = pd.read_parquet(P + "predictions.parquet").merge(pd.read_parquet(P + "table.parquet", columns=["cell_id", "storm", "lost_power"]), on=["cell_id", "storm"], validate="1:1").query("storm == '2026-12-20'").reset_index(drop=True)
n = int(o.lost_power.sum()); o["ai"] = False; o.loc[np.argsort(-o.ai_forecast.values, kind="stable")[:n], "ai"] = True      # same number of boxes as really went out
g = gpd.read_parquet(P + "grid.parquet")[["cell_id", "geometry"]].merge(o, on="cell_id", validate="1:1"); assert len(g) == len(o)
G, B, R, O, V = "#dfe3e6", "#2b6cb0", "#b2182b", "#f2a33a", "#2e8b57"
def paint(a, d, c): d.plot(ax=a, color=c, edgecolor="white", linewidth=.5); a.set_ylabel(""); a.set_xlabel(""); a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
def both(d): return np.select([d.ai & d.lost_power, d.ai, d.lost_power], [V, O, R], G)
AREAS = [("Renton", ["Renton"]), ("Four small cities", ["Medina", "Clyde Hill", "Yarrow Point", "Hunts Point"]), ("Algona and Pacific", ["Algona", "Pacific"])]
f, ax = plt.subplots(3, 3, figsize=(15, 17), layout="constrained", height_ratios=[2.1, 1, 1.2])
for i, (t, c) in enumerate(AREAS):
    d = g[g.city.isin(c)]; paint(ax[i, 0], d, np.where(d.ai, B, G)); paint(ax[i, 1], d, np.where(d.lost_power, R, G)); paint(ax[i, 2], d, both(d)); ax[i, 0].set_ylabel(t, fontsize=17, weight="bold")
    k = (int((d.ai & d.lost_power).sum()), int((d.ai & ~d.lost_power).sum()), int((~d.ai & d.lost_power).sum())); print(t.replace("\n", " "), len(d), "right, false alarm, missed", k)
    for a, s in zip(ax[i], (f"{int(d.ai.sum())} boxes", f"{int(d.lost_power.sum())} boxes", f"{k[0]} right, {k[1]} false alarms, {k[2]} missed")): a.set_xlabel(s, fontsize=15)
    if c != ["Renton"]:
        for m, e in d.dissolve("city").iterrows():
            for a in ax[i]: gpd.GeoSeries([e.geometry]).boundary.plot(ax=a, color="#555", linewidth=1)
            q = e.geometry.representative_point(); ax[i, 0].annotate(m, (q.x, q.y), xytext={"Hunts Point": (-75, 45), "Yarrow Point": (75, 30)}.get(m, (0, 0)), textcoords="offset points", arrowprops=dict(arrowstyle="-", color="#555") if m in ("Hunts Point", "Yarrow Point") else None, ha="center", va="center", fontsize=10.5, bbox=dict(boxstyle="round,pad=.2", fc="white", ec="none", alpha=.85))
[a.set_ylabel("") for a in ax[:, 1:].flat]
for a, s in zip(ax[0], ("1. What the AI predicted", "2. What really happened", "3. Did they match?")): a.set_title(s, fontsize=20, weight="bold", pad=12)
f.legend(handles=[Patch(color=B, label="AI said: power will go out"), Patch(color=R, label="Lost power (panel 3: AI missed it)"), Patch(color=V, label="AI was right"), Patch(color=O, label="False alarm"), Patch(color=G, label="None of these")], loc="outside lower center", ncol=3, fontsize=14, frameon=False)
f.suptitle("December 20, 2026 snowstorm in cities the AI never trained on\nEach box is 250 meters wide", fontsize=21); f.savefig("graphs/B11_box_map.png", dpi=110, facecolor="white"); print("all", n, int((g.ai & g.lost_power).sum()))

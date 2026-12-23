"""B1: predicted risk for every square. Uses predictions only, never the answers."""
import geopandas as gpd
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from config import *
from phase2_grid import borders
p = pd.concat([pd.read_csv(PROC / f"predictions_{c}.csv") for c in CITIES])
g = gpd.read_parquet(PROC / "grid.parquet"); u = g.merge(p[["cell_id", "risk"]], on="cell_id", validate="1:1"); b = borders()
fig, ax = plt.subplots(figsize=(11, 8.5)); ax.set_position([.02, .07, .84, .77])
E = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]; cm = plt.get_cmap("YlOrRd", 10)
u["pct"] = u.risk * 100; u.plot("pct", ax=ax, cmap=cm, norm=BoundaryNorm(E, 10), linewidth=0)
g[~g.cell_id.isin(u.cell_id)].plot(ax=ax, color="#c3d3e6", linewidth=0); b.boundary.plot(ax=ax, color="#333", linewidth=1.2)
off = {"Bellevue": (-.02, .5, "right"), "Sammamish": (1.02, .6, "left"), "Issaquah": (1.02, .4, "left")}
for r in b.itertuples():
    x0, y0, x1, y1 = r.geometry.bounds; fx, fy, ha = off[r.city]
    ax.text(x0+fx*(x1-x0), y0+fy*(y1-y0), f"{r.city}\naverage {u[u.city == r.city].pct.mean():.0f}%", ha=ha, fontsize=13, fontweight="bold")
ax.set_axis_off(); x0, y0, x1, y1 = b.total_bounds; ax.set_xlim(x0 - 4600, x1 + 4300); ax.set_ylim(y0 - 300, y1 + 300)
fig.colorbar(ax.collections[0], cax=fig.add_axes([.89, .2, .02, .5]), ticks=E, format="{x:.0f}%").set_label("Guessed chance of losing power")
fig.suptitle("The computer's guess: where the power would go out", x=.05, y=.96, ha="left", fontsize=17, fontweight="bold")
fig.text(.05, .895, "Each city was guessed by a model trained only on the other two. Not checked against the real outages yet", fontsize=12, color="#555")
fig.text(.05, .03, f"XGBoost for Bellevue and Issaquah, TabPFN for Sammamish. {CELL_M} m squares. Blue is lake or left out. Research project, not a safety tool.", fontsize=9, color="#666")
fig.savefig(GRAPHS / "B1_risk_map.png", dpi=200); u.drop(columns="geometry").to_csv(GRAPHS / "B1_risk_map.csv", index=False)

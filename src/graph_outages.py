"""A13: which squares lost power at any time in the storm."""
import geopandas as gpd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from config import *
from phase2_grid import borders
g = gpd.read_parquet(PROC / "labels.parquet"); b = borders(); k = g[g.usable]
fig, ax = plt.subplots(figsize=(11, 8.5))
OUT, ON, LAKE = "#c8442b", "#f3e3b5", "#c3d3e6"
g[~g.usable].plot(ax=ax, color=LAKE, linewidth=0)
k[~k.lost_power].plot(ax=ax, color=ON, linewidth=0); k[k.lost_power].plot(ax=ax, color=OUT, linewidth=0)
b.boundary.plot(ax=ax, color="#333", linewidth=1.2)
off = {"Bellevue": (-.02, .5, "right"), "Sammamish": (1.02, .6, "left"), "Issaquah": (1.02, .4, "left")}
pct = k.groupby("city").lost_power.mean() * 100
for r in b.itertuples():
    x0, y0, x1, y1 = r.geometry.bounds; fx, fy, ha = off[r.city]
    ax.text(x0 + fx*(x1-x0), y0 + fy*(y1-y0), f"{r.city}\n{pct[r.city]:.0f}% of squares", ha=ha, fontsize=13, fontweight="bold")
ax.set_axis_off(); ax.set_position([.02, .07, .96, .76]); x0, y0, x1, y1 = b.total_bounds
ax.set_xlim(x0 - 5200, x1 + 4500); ax.set_ylim(y0 - 300, y1 + 300)
fig.legend(handles=[Patch(color=OUT, label="Lost power at some point"), Patch(color=ON, label="No outage shape over most of it"), Patch(color=LAKE, label="Left out (lake, no trees, or border scrap)")],
    loc="upper left", bbox_to_anchor=(.04, .875), ncol=3, frameon=False, fontsize=11)
fig.suptitle("Most of Sammamish lost power, but Bellevue was hit in patches", x=.05, y=.96, ha="left", fontsize=17, fontweight="bold")
fig.text(.05, .895, f"A square counts as out if outage shapes covered at least half of it, Dec 20 noon to Dec 23, 1:10 AM", fontsize=12, color="#555")
fig.text(.05, .03, f"Source: Puget Sound Energy outage map, saved by the pse-outages archive (GitHub). {CELL_M} m squares. Shapes are PSE's estimates.", fontsize=9, color="#666")
fig.savefig(GRAPHS / "A13_raw_outage_map.png", dpi=200)
g.drop(columns="geometry").to_csv(GRAPHS / "A13_raw_outage_map.csv", index=False)

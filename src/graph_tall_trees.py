"""A9: map of 100+ ft trees per square."""
import geopandas as gpd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from config import *
from phase2_grid import borders

g = gpd.read_parquet(PROC / "tree_features.parquet"); b = borders()
fig, ax = plt.subplots(figsize=(11, 8.5))
edges = [0, 100, 250, 500, 1000, 2000, 4000, 8000]
cm = plt.get_cmap("YlGn", len(edges) - 1)
g[g.trees > 0].plot("trees_100ft_per_km2", ax=ax, cmap=cm, norm=BoundaryNorm(edges, cm.N, clip=True), linewidth=0)
g[g.trees == 0].plot(ax=ax, color="#c3d3e6", linewidth=0)
b.boundary.plot(ax=ax, color="#333", linewidth=1.2)
off = {"Bellevue": (-.02, .5, "right"), "Sammamish": (1.02, .6, "left"), "Issaquah": (1.02, .4, "left")}
for r in b.itertuples():
    x0, y0, x1, y1 = r.geometry.bounds; fx, fy, ha = off[r.city]
    ax.text(x0 + fx*(x1-x0), y0 + fy*(y1-y0), r.city, ha=ha, fontsize=13, fontweight="bold")
ax.set_axis_off(); ax.set_position([.02, .07, .84, .8]); x0, y0, x1, y1 = b.total_bounds
ax.set_xlim(x0 - 3600, x1 + 3600); ax.set_ylim(y0 - 300, y1 + 300)
c = fig.colorbar(ax.collections[0], cax=fig.add_axes([.88, .2, .02, .5]), ticks=edges, spacing="uniform", format="{x:,.0f}")
c.set_label("Trees 100 ft or taller, per square km")
fig.suptitle("Issaquah has about twice as many very tall trees per area as Bellevue", x=.05, y=.96, ha="left", fontsize=17, fontweight="bold")
fig.text(.05, .895, "Darker green means more trees 100 ft or taller. Blue squares have no trees and are mostly Lake Sammamish", fontsize=12, color="#555")
fig.text(.05, .03, f"Source: King County tree points, 2021 (laser scan). {CELL_M} m squares. Shows trees, not outages.", fontsize=9, color="#666")
fig.savefig(GRAPHS / "A9_tall_tree_map.png", dpi=200)
g.drop(columns="geometry").to_csv(GRAPHS / "A9_tall_tree_map.csv", index=False)

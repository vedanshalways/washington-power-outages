"""A10 slope, A11 forecast vs measured snow, A12 homes and roads."""
import geopandas as gpd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from config import *
from phase2_grid import borders
f = gpd.read_parquet(PROC / "features.parquet"); b = borders(); u = f[f.usable]
NAMES = {"Bellevue": (.30, .5), "Sammamish": (.5, .62), "Issaquah": (.42, .22)}
def panel(fig, ax, cax, col, edges, cmap, label):
    cm = plt.get_cmap(cmap, len(edges) - 1)
    f[~f.usable].plot(ax=ax, color="#c3d3e6", linewidth=0); u.plot(col, ax=ax, cmap=cm, norm=BoundaryNorm(edges, cm.N, clip=True), linewidth=0)
    b.boundary.plot(ax=ax, color="#333", linewidth=1); ax.set_axis_off()
    for r in b.itertuples():
        x0, y0, x1, y1 = r.geometry.bounds; fx, fy = NAMES[r.city]
        ax.text(x0+fx*(x1-x0), y0+fy*(y1-y0), r.city, ha="center", fontsize=11, fontweight="bold", bbox=dict(fc="white", ec="none", alpha=.8, pad=2))
    fig.colorbar(ax.collections[1], cax=cax, ticks=edges, spacing="uniform", orientation="horizontal", format="{x:,.0f}").set_label(label)
def finish(fig, name, title, sub, src, cap):
    fig.suptitle(title, x=.05, y=.96, ha="left", fontsize=17, fontweight="bold"); fig.text(.05, .885, sub, fontsize=12, color="#555", va="center")
    fig.text(.05, .02, "Source: " + src, fontsize=9, color="#666"); fig.savefig(GRAPHS / f"{name}.png", dpi=200); plt.close(fig)
    c = GRAPHS / "captions.md"; L = [l for l in c.read_text().splitlines() if name not in l]; c.write_text("\n".join(sorted(L + [f"- `{name}.png`: {cap}"], key=lambda s: int(s.split("_")[0].strip("-` A")))) + "\n")

fig = plt.figure(figsize=(11, 8.5)); panel(fig, fig.add_axes([.05, .15, .9, .71]), fig.add_axes([.3, .11, .4, .02]), "slope_mean_deg", [0, 2, 4, 7, 10, 15, 20, 42], "YlOrBr", "Average steepness (degrees)")
finish(fig, "A10_slope_map", "The steepest land is along the lake and in the southern hills", "Darker means steeper. Blue squares are lake or left out", f"USGS 3DEP elevation. {CELL_M} m squares.", "Average steepness of each square.")
u[["cell_id", "slope_mean_deg", "elev_mean_ft"]].to_csv(GRAPHS / "A10_slope_map.csv", index=False)

fig = plt.figure(figsize=(14, 8)); panel(fig, fig.add_axes([.03, .17, .46, .67]), fig.add_axes([.1, .13, .32, .02]), "addresses_per_km2", [0, 50, 150, 300, 500, 800, 1500, 3400], "PuBu", "Addresses per square km")
panel(fig, fig.add_axes([.51, .17, .46, .67]), fig.add_axes([.58, .13, .32, .02]), "road_km_per_km2", [0, 2, 5, 8, 11, 15, 20, 77], "Purples", "Road length, km per square km")
finish(fig, "A12_homes_and_roads_map", "Homes and roads are spread across all three cities", "Left: addresses. Right: roads. Darker means more. Blue squares are lake or left out", "King County address points; OpenStreetMap contributors (roads). 250 m squares.", "Addresses (homes, businesses and other sites) and road length in each square.")
u[["cell_id", "addresses_per_km2", "road_km_per_km2"]].to_csv(GRAPHS / "A12_homes_and_roads_map.csv", index=False)

M = [("Somerset", 12, -122.153, 47.561), ("Issaquah", 11, -122.033, 47.530), ("NE Bellevue\n(unofficial)", 6, -122.13, 47.63), ("Pine Lake", 5, -122.04, 47.588)]
p = gpd.GeoDataFrame({"place": [m[0] for m in M], "measured_in": [m[1] for m in M]}, geometry=gpd.points_from_xy([m[2] for m in M], [m[3] for m in M]), crs=4326).to_crs(CRS)
j = p.sjoin_nearest(f[["fc_snow_in", "geometry"]]).drop_duplicates("place")
fig, ax = plt.subplots(figsize=(10, 6)); fig.subplots_adjust(top=.76, bottom=.17, left=.09, right=.96)
for d, col, c, l in [(-.19, "fc_snow_in", "#8a8f98", "Forecast at 4 AM on Dec 20"), (.19, "measured_in", "#257de0", "Reported by people")]:
    ax.bar_label(ax.bar([i + d for i in range(4)], j[col], .36, color=c, label=l), fmt="%.0f", padding=3)
ax.set_xticks(range(4), j.place); ax.set_ylabel("Snow (inches)"); ax.set_ylim(0, 14); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(-.02, 1))
finish(fig, "A11_snow_model_vs_measured", "The forecast saw heavy snow coming but missed the spots", "It expected 8 to 10 inches at all four places. People reported 5 to 12", "HRRR forecast from Open-Meteo.com, 10 AM Dec 20 to 6 AM Dec 21; news and weather service snow reports. Spots are approximate.", "Forecast made before the storm against snow people reported.")
j.drop(columns=["geometry", "index_right"]).to_csv(GRAPHS / "A11_snow_model_vs_measured.csv", index=False)

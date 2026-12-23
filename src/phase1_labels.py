"""Outage shapes -> how much of each square was inside an outage at any time in the storm."""
import geopandas as gpd
import pandas as pd
from config import *
START = pd.Timestamp("2026-12-20 12:00", tz="America/Los_Angeles")
g = gpd.read_parquet(PROC / "outages_all_shapes.parquet")
g = g[g.last_seen >= START]
sq = gpd.read_parquet(PROC / "tree_features.parquet")
for name, sub in [("ever", g), ("peak", g[(g.first_seen <= "2026-12-20 22:11-08:00") & (g.last_seen >= "2026-12-20 22:10-08:00")])]:
    u = sub.union_all()
    sq[f"share_out_{name}"] = (sq.intersection(u).area / sq.area).clip(0, 1)
sq["usable"] = (sq.trees > 0) & (sq.area_km2 >= .1 * (CELL_M / 1000) ** 2)   # drops lake and border scraps
sq["lost_power"] = sq.share_out_ever >= .5
sq[["cell_id", "city", "area_km2", "usable", "share_out_ever", "share_out_peak", "lost_power", "geometry"]].to_parquet(PROC / "labels.parquet")
k = sq[sq.usable]
print("usable squares", k.groupby("city").size().to_dict())
for n in ("ever", "peak"):
    print(n, "% of usable squares out, by how much of the square must be covered")
    print(pd.DataFrame({f">={int(t*100)}%": (k[f"share_out_{n}"] >= t).groupby(k.city).mean() * 100 for t in (.01, .1, .25, .5, .9)}).round(1))
print(k.groupby("city").lost_power.agg(["sum", "size"]))

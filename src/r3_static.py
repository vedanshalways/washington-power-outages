"""Run with WP_ROUND=3: clues that do not change between storms, for the south cities."""
import geopandas as gpd
from config import *
from phase3_features import hills, homes, lines
g = gpd.read_parquet(PROC / "tree_features.parquet"); f = g.copy()
f["usable"] = (f.trees > 0) & (f.area_km2 >= .1 * (CELL_M / 1000) ** 2)
for part in (hills(), homes(), lines("roads", "road_km", g), lines("power_lines", "osm_power_km", g)):
    f = f.merge(part, left_on="cell_id", right_index=True, how="left", validate="1:1")
f[["addresses", "road_km", "osm_power_km"]] = f[["addresses", "road_km", "osm_power_km"]].fillna(0)
f["addresses_per_km2"] = f.addresses / f.area_km2; f["road_km_per_km2"] = f.road_km / f.area_km2
f.to_parquet(PROC / "features.parquet"); u = f[f.usable]; print("blanks:", {k: int(v) for k, v in u.isna().sum().items() if v}); print(u.groupby("city").size().to_dict())

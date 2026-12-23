"""Hills, homes, roads and the before-storm forecast -> one row per square, joined with the tree clues."""
import json
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from shapely.geometry import LineString
from config import *
from phase2_grid import borders
B = borders()

def ids(x, y):
    """cell_id for each point (None outside the cities)."""
    out = np.full(len(x), None, dtype=object); cr = np.char.add(np.char.add((x // CELL_M).astype(int).astype(str), "_"), (y // CELL_M).astype(int).astype(str))
    for r in B.itertuples():
        shapely.prepare(r.geometry); m = shapely.contains_xy(r.geometry, x, y); out[m] = np.char.add(r.city + "_", cr[m])
    return out

def hills():
    with rasterio.open(RAW / "usgs_3dep_10m.tif") as s:
        z = s.read(1).astype(float); t = s.transform; assert s.crs.to_epsg() == CRS; nd = s.nodata
    if nd is not None: z[z == nd] = np.nan
    assert -50 < np.nanmin(z) and np.nanmax(z) < 1500, (np.nanmin(z), np.nanmax(z))
    dy, dx = np.gradient(z, abs(t.e), t.a); slope = np.degrees(np.arctan(np.hypot(dx, dy)))
    r, c = np.indices(z.shape); x = (t.c + (c + .5) * t.a).ravel(); y = (t.f + (r + .5) * t.e).ravel()
    d = pd.DataFrame(dict(cell_id=ids(x, y), z=z.ravel() * 3.28084, s=slope.ravel())).dropna(subset="cell_id")
    return d.groupby("cell_id").agg(elev_mean_ft=("z", "mean"), elev_max_ft=("z", "max"), slope_mean_deg=("s", "mean"), slope_max_deg=("s", "max"))

def homes():
    a = pd.read_parquet(RAW / "king_county_addresses.parquet"); a["cell_id"] = ids(a.x.values, a.y.values)
    print(a.SITETYPE.value_counts().head(12).to_dict())
    return a.dropna(subset="cell_id").groupby("cell_id").size().rename("addresses").to_frame()

def lines(name, col, g):
    d = json.loads((RAW / "osm" / f"{name}.json").read_text(encoding="utf8"))["elements"]
    l = gpd.GeoDataFrame({"k": [e["tags"].get("power") or e["tags"].get("highway") for e in d]},
        geometry=[LineString([(p["lon"], p["lat"]) for p in e["geometry"]]) for e in d], crs=4326).to_crs(CRS)
    o = gpd.overlay(l, g[["cell_id", "city", "geometry"]], how="intersection", keep_geom_type=True); o["km"] = o.length / 1000
    print(col, o.groupby(["city", "k"]).km.sum().unstack().round(0).to_string())
    return o.groupby("cell_id").km.sum().rename(col).to_frame()

def weather(g):
    def load(n): return json.loads((RAW / f"{n}.json").read_text())
    rows = []
    for d in load("forecast_hrrr_run_dec20_12utc"):
        h = pd.DataFrame(d["hourly"]); h["time"] = pd.to_datetime(h.time)
        h = h[(h.time > "2026-12-20 10:00") & (h.time <= "2026-12-21 06:00")]; assert len(h) == 20 and h.notna().all().all()
        rows.append(dict(lat=d["latitude"], lon=d["longitude"], fc_snow_in=h.snowfall.sum() / 2.54, fc_precip_in=h.precipitation.sum() / 25.4,
            fc_temp_min_f=h.temperature_2m.min() * 1.8 + 32, fc_temp_mean_f=h.temperature_2m.mean() * 1.8 + 32, fc_gust_max_mph=h.wind_gusts_10m.max() * .621371))
    w = pd.DataFrame(rows); p = []
    for d in load("rain_before_storm_hrrr"):
        h = pd.DataFrame(d["hourly"]); h["time"] = pd.to_datetime(h.time); h = h[(h.time > "2026-12-17 04:00") & (h.time <= "2026-12-20 04:00")]
        assert len(h) == 72 and h.precipitation.notna().all(); p.append(dict(lat=d["latitude"], lon=d["longitude"], rain_3d_before_in=h.precipitation.sum() / 25.4))
    w = w.merge(pd.DataFrame(p), on=["lat", "lon"], validate="1:1", how="left"); assert w.notna().all().all()
    q = gpd.GeoDataFrame(w, geometry=gpd.points_from_xy(w.lon, w.lat), crs=4326).to_crs(CRS)
    c = gpd.GeoDataFrame(g[["cell_id"]], geometry=g.representative_point(), crs=CRS)
    j = c.sjoin_nearest(q, distance_col="dist"); assert j.dist.max() < 2600, j.dist.max()
    return j.drop_duplicates("cell_id").set_index("cell_id")[[k for k in w if k not in ("lat", "lon")]]

if __name__ == "__main__":
    g = gpd.read_parquet(PROC / "tree_features.parquet"); lab = pd.read_parquet(PROC / "labels.parquet", columns=["cell_id", "usable"])
    f = g.merge(lab, on="cell_id", validate="1:1")
    for part in (hills(), homes(), lines("roads", "road_km", g), lines("power_lines", "osm_power_km", g), weather(g)):
        f = f.merge(part, left_on="cell_id", right_index=True, how="left", validate="1:1")
    f[["addresses", "road_km", "osm_power_km"]] = f[["addresses", "road_km", "osm_power_km"]].fillna(0)
    f["addresses_per_km2"] = f.addresses / f.area_km2; f["road_km_per_km2"] = f.road_km / f.area_km2
    f.to_parquet(PROC / "features.parquet")
    u = f[f.usable]; print("blanks in usable squares:", {k: int(v) for k, v in u.isna().sum().items() if v})
    cols = [c for c in u.columns if c not in ("col", "row", "geometry", "cell_id", "city", "usable")]
    print(u.groupby("city")[cols].mean().T.round(2).to_string()); print(u[cols].agg(["min", "max"]).T.round(2).to_string())
    print("distinct forecast values:", u.filter(like="fc_").drop_duplicates().shape[0])
    P = {"Somerset 12": (-122.153, 47.561), "Issaquah 11": (-122.033, 47.530), "NE Bellevue 6": (-122.13, 47.63), "Pine Lake 5": (-122.04, 47.588)}
    p = gpd.GeoDataFrame({"n": list(P)}, geometry=gpd.points_from_xy(*zip(*P.values())), crs=4326).to_crs(CRS)
    print(p.sjoin_nearest(f)[["n", "fc_snow_in", "elev_mean_ft"]].drop_duplicates("n").to_string())

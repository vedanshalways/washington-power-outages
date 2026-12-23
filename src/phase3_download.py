"""Downloads for Phase 3. Usage: python src/phase3_download.py hills|homes|roads|forecast"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import requests
from pyproj import Transformer
from arcgis import query
from config import *
from phase2_grid import borders

B = borders(); X0, Y0, X1, Y1 = [int(v) for v in B.total_bounds + np.array([-300, -300, 300, 300])]
X0, Y0, X1, Y1 = X0 // 10 * 10, Y0 // 10 * 10, X1 // 10 * 10 + 10, Y1 // 10 * 10 + 10

def hills(step=15000):
    """Asked for in 15 km tiles, then joined: one big request makes the server fail."""
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.merge import merge
    def get(b):
        for n in range(4):
            r = requests.get("https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage", params=dict(
                bbox=",".join(map(str, b)), bboxSR=CRS, imageSR=CRS, size=f"{(b[2]-b[0])//10},{(b[3]-b[1])//10}", format="tiff",
                pixelType="F32", interpolation="RSP_BilinearInterpolation", f="image"), timeout=110)
            if r.ok and r.content[:2] in (b"II", b"MM"): return r.content
            time.sleep(5 * 2 ** n)
        raise RuntimeError(f"hills tile {b}: {r.status_code}")
    tiles = [(x, y, min(x + step, X1), min(y + step, Y1)) for x in range(X0, X1, step) for y in range(Y0, Y1, step)]
    with ThreadPoolExecutor(3) as ex: mem = [MemoryFile(c) for c in ex.map(get, tiles)]
    files = [f.open() for f in mem]      # keep mem alive until merged
    z, t = merge(files, bounds=(X0, Y0, X1, Y1), res=10); m = files[0].meta | dict(driver="GTiff", height=z.shape[1], width=z.shape[2], transform=t)
    with rasterio.open(RAW / "usgs_3dep_10m.tif", "w", **m) as o: o.write(z)
    print("hills", len(tiles), "tiles", z.shape)

def homes():
    U = f"{SERVICES}/ADDRESS_POINT_642/FeatureServer"
    info = requests.get(f"{U}?f=json", timeout=60).json(); lid = info["layers"][0]["id"]
    env = dict(geometry=f"{X0},{Y0},{X1},{Y1}", geometryType="esriGeometryEnvelope", inSR=CRS, spatialRel="esriSpatialRelIntersects")
    m = requests.get(f"{U}/{lid}?f=json", timeout=60).json(); oid = m["objectIdField"]; have = [f["name"] for f in m["fields"]]; print(have)
    keep = [f for f in have if f.upper() in ("SITETYPE", "PRIM_ADDR", "PIN", "STATUS", "CTYNAME", "POSTALCTYNAME")]
    ids = sorted(query(f"{U}/{lid}", where="1=1", returnIdsOnly="true", **env)["objectIds"]); print("addresses near:", len(ids))
    step = min(2000, m["maxRecordCount"])
    def get(n):
        c = ids[n:n+step]; time.sleep(.2)
        d = query(f"{U}/{lid}", where=f"{oid}>={c[0]} AND {oid}<={c[-1]}", outFields=",".join([oid] + keep), outSR=CRS, **env)
        assert len(d["features"]) == len(c), "incomplete page"
        return [{**f["attributes"], **f["geometry"]} for f in d["features"]]
    with ThreadPoolExecutor(4) as ex: rows = [r for p in ex.map(get, range(0, len(ids), step)) for r in p]
    pd.DataFrame(rows).to_parquet(RAW / "king_county_addresses.parquet"); print("homes", len(rows))

def roads():
    t = Transformer.from_crs(CRS, 4326, always_xy=True); w, s, e, n = t.transform_bounds(X0, Y0, X1, Y1)
    kinds = "motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link"
    for name, sel in [("roads", f'way[highway~"^({kinds})$"]'), ("power_lines", 'way[power~"^(line|minor_line)$"]')]:
        r = requests.post("https://overpass-api.de/api/interpreter", headers={"User-Agent": "student-research-script"},
            data={"data": f"[out:json][timeout:90][bbox:{s},{w},{n},{e}];{sel};out tags geom;"}, timeout=110)
        r.raise_for_status(); d = r.json(); assert "remark" not in d, d.get("remark")
        (RAW / "osm" / f"{name}.json").write_text(json.dumps(d), encoding="utf8"); print(name, len(d["elements"])); time.sleep(2)

def forecast():
    t = Transformer.from_crs(CRS, 4326, always_xy=True)
    pts = [t.transform(x, y) for x in np.arange(X0 - 3000, X1 + 3001, 1500) for y in np.arange(Y0 - 3000, Y1 + 3001, 1500)]
    near = B.to_crs(4326).union_all().buffer(.045); from shapely.geometry import Point
    pts = [p for p in pts if near.contains(Point(p))]
    base = dict(hourly="snowfall,precipitation,temperature_2m,wind_gusts_10m", models="gfs_hrrr", timezone="America/Los_Angeles")
    for name, url, extra in [
        ("forecast_hrrr_run_dec20_12utc", "https://single-runs-api.open-meteo.com/v1/forecast", dict(run="2026-12-20T12:00", forecast_days=2)),
        ("rain_before_storm_hrrr", "https://historical-forecast-api.open-meteo.com/v1/forecast", dict(start_date="2026-12-17", end_date="2026-12-20"))]:
        out = []
        for i in range(0, len(pts), 50):
            c = pts[i:i+50]
            r = requests.get(url, params={**base, **extra, "latitude": ",".join(f"{p[1]:.4f}" for p in c), "longitude": ",".join(f"{p[0]:.4f}" for p in c),
                "elevation": ",".join(["nan"] * len(c))}, timeout=100)
            assert r.ok, r.text[:400]
            out += r.json(); time.sleep(6)
        cells = {(d["latitude"], d["longitude"]): d for d in out}
        (RAW / f"{name}.json").write_text(json.dumps(list(cells.values()))); print(name, len(pts), "points ->", len(cells), "forecast cells")

globals()[sys.argv[1]]()

"""Data for places outside King County. python src/r5_download.py shapes | borders | canopy | hills | roads | hrrr"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
import geopandas as gpd, numpy as np, pandas as pd, requests
R = "data/raw/round5/"; P5 = "data/processed/round5/"
AREAS = {"Whatcom": ["Bellingham", "Ferndale", "Lynden"], "Skagit and Island": ["Mount Vernon", "Burlington", "Sedro-Woolley", "Anacortes", "Oak Harbor"],
         "Kitsap": ["Bremerton", "Port Orchard", "Poulsbo", "Bainbridge Island"], "Thurston": ["Olympia", "Lacey", "Tumwater"], "Pierce": ["Puyallup", "Sumner", "Orting"]}
BOX = (-123.25, 46.85, -121.95, 49.05)      # west, south, east, north
def borders():
    n = ",".join(f"'{c}'" for v in AREAS.values() for c in v); u = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Places_CouSub_ConCity_SubMCD/MapServer"
    lay = next(l["id"] for l in requests.get(u + "?f=json", timeout=60).json()["layers"] if l["name"] == "Incorporated Places")
    r = requests.post(f"{u}/{lay}/query", data=dict(where=f"STATE='53' AND BASENAME IN ({n})", outFields="BASENAME,GEOID,AREALAND,AREAWATER", outSR=4326, f="geojson"), timeout=100); r.raise_for_status()
    open(R + "city_borders.geojson", "w").write(r.text); g = gpd.read_file(R + "city_borders.geojson"); assert sorted(g.BASENAME) == sorted(c for v in AREAS.values() for c in v), sorted(g.BASENAME); print("borders", len(g))
def bounds():
    g = gpd.read_file(R + "city_borders.geojson").to_crs(32610)
    for a, c in AREAS.items():
        b = g[g.BASENAME.isin(c)].total_bounds; yield a, [int(b[0] // 10 * 10 - 500), int(b[1] // 10 * 10 - 500), int(b[2] // 10 * 10 + 510), int(b[3] // 10 * 10 + 510)]
def image(url, b, step, res, name, **k):
    import rasterio; from rasterio.io import MemoryFile; from rasterio.merge import merge
    T = [(x, y, min(x + step, b[2]), min(y + step, b[3])) for x in range(b[0], b[2], step) for y in range(b[1], b[3], step)]
    def get(t):
        for n in range(5):
            try:
                r = requests.get(url, params=dict(bbox=",".join(map(str, t)), bboxSR=32610, imageSR=32610, size=f"{(t[2]-t[0])//res},{(t[3]-t[1])//res}", format="tiff", f="image", **k), timeout=110)
                if r.ok and r.content[:2] in (b"II", b"MM"): return r.content
            except requests.RequestException: pass
            time.sleep(4 * 2 ** n)
        raise RuntimeError(f"{name} {t}")
    with ThreadPoolExecutor(3) as ex: mem = [MemoryFile(c) for c in ex.map(get, T)]
    F = [m.open() for m in mem]; z, t = merge(F, res=res); o = F[0].meta | dict(driver="GTiff", height=z.shape[1], width=z.shape[2], transform=t, count=z.shape[0])
    with rasterio.open(f"{R}{name}.tif", "w", **o) as f: f.write(z)
    print(name, z.shape, z.min(), z.max(), flush=True)
def hills():
    for a, b in bounds():
        if __import__("os").path.exists(f"{R}hills_{a.replace(" ", "_")}.tif"): continue
        image("https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage", b, 15000, 10, "hills_" + a.replace(" ", "_"), pixelType="F32", interpolation="RSP_BilinearInterpolation")
def canopy():
    import rasterio; from rasterio.io import MemoryFile
    for a, b in bounds():
        w = gpd.GeoSeries(gpd.points_from_xy([b[0], b[2], b[0], b[2]], [b[1], b[3], b[3], b[1]]), crs=32610).to_crs(5070).total_bounds
        r = requests.get("https://www.mrlc.gov/geoserver/mrlc_download/wcs", params=[("service", "WCS"), ("version", "2.0.1"), ("request", "GetCoverage"), ("coverageid", "mrlc_download__nlcd_tcc_conus_2021_v2021-4"), ("subset", f"X({w[0]},{w[2]})"), ("subset", f"Y({w[1]},{w[3]})"), ("format", "image/geotiff")], timeout=110)
        assert r.ok and r.content[:2] in (b"II", b"MM"), r.text[:600]; open(f"{R}canopy_{a.replace(' ', '_')}.tif", "wb").write(r.content)
        with MemoryFile(r.content) as m, m.open() as s: z = s.read(1); print(a, z.shape, s.crs.to_epsg(), np.unique(z)[-4:], z[z <= 100].mean(), flush=True)
def roads():
    k = "motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link"
    for a, b in bounds():
        w, s, e, n = gpd.GeoSeries(gpd.points_from_xy([b[0], b[2], b[0], b[2]], [b[1], b[3], b[3], b[1]]), crs=32610).to_crs(4326).total_bounds
        for t in range(5):
            r = requests.post("https://overpass-api.de/api/interpreter", headers={"User-Agent": "student-research-script"}, data={"data": f'[out:json][timeout:90][bbox:{s},{w},{n},{e}];way[highway~"^({k})$"];out tags geom;'}, timeout=110)
            if r.ok: break
            time.sleep(15 * (t + 1))
        r.raise_for_status(); d = r.json(); assert "remark" not in d; open(f"{R}roads_{a.replace(' ', '_')}.json", "w", encoding="utf8").write(json.dumps(d)); print("roads", a, len(d["elements"]), flush=True); time.sleep(3)
def hrrr():
    import os, r3_hrrr as h; from r3_events import events
    os.makedirs(R + "hrrr", exist_ok=True); h.OUT = R + "hrrr"; h.BOX = BOX
    with ThreadPoolExecutor(3) as ex:
        for x in ex.map(h.storm, [e for e in events().itertuples() if e.hidden]): print(*x, flush=True)
def shapes():
    import r3_shapes as s; s.main(BOX, P5 + "all_shapes.parquet")
if __name__ == "__main__": globals()[sys.argv[1]]()

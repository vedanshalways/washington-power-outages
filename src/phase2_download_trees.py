"""Download tree points near the three cities. Resumable: finished chunks are kept."""
import json, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import requests
from arcgis import query
from config import *
from phase2_grid import borders

WORKERS, PAUSE, CHUNK = 4, 0.2, 2000
OUT = RAW / "trees"

def area():
    """Slightly enlarged city outline, so no edge tree is missed. Exact clipping comes later."""
    a = borders().to_crs(2926).union_all().buffer(150).simplify(100)
    polys = getattr(a, "geoms", [a])
    return a, json.dumps({"rings": [list(p.exterior.coords) for p in polys], "spatialReference": {"wkid": 2926}})

def layers(a):
    from shapely.geometry import box
    info = requests.get(f"{TREES_URL}/layers?f=json", timeout=120).json()["layers"]
    pts = [l for l in info if l["geometryType"] == "esriGeometryPoint"]
    return [l["id"] for l in pts if box(*(l["extent"][k] for k in ("xmin", "ymin", "xmax", "ymax"))).intersects(a)]

def fetch(job):
    lid, k, ids, geo = job
    f = OUT / f"layer{lid:02d}_{k:04d}.parquet"
    if f.exists():
        return
    d = query(f"{TREES_URL}/{lid}", where=f"OBJECTID>={ids[0]} AND OBJECTID<={ids[-1]}", geometry=geo,
        geometryType="esriGeometryPolygon", inSR=2926, spatialRel="esriSpatialRelIntersects",
        outFields="OBJECTID,Height,Intensity,NDVI", outSR=CRS)
    rows = [{**p["attributes"], **p["geometry"]} for p in d["features"]]
    if len(rows) != len(ids):
        raise RuntimeError(f"layer {lid} chunk {k}: expected {len(ids)} trees, got {len(rows)}")
    t = f.with_suffix(".tmp")
    pd.DataFrame(rows).assign(layer=lid).to_parquet(t)
    t.replace(f)
    time.sleep(PAUSE)

def ids_for(lid, geo):
    f = OUT / f"ids_layer{lid:02d}.json"
    if not f.exists():
        d = query(f"{TREES_URL}/{lid}", where="1=1", returnIdsOnly="true", geometry=geo,
            geometryType="esriGeometryPolygon", inSR=2926, spatialRel="esriSpatialRelIntersects")
        if d.get("exceededTransferLimit"):
            raise RuntimeError(f"layer {lid}: id list was cut off")
        f.write_text(json.dumps(sorted(d.get("objectIds") or [])))
    return lid, json.loads(f.read_text())

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    a, geo = area()
    lids = layers(a)
    print("layers touching the cities:", lids, flush=True)
    with ThreadPoolExecutor(WORKERS) as ex:
        got = list(ex.map(lambda l: ids_for(l, geo), lids))
        print({l: len(i) for l, i in got}, "total", sum(len(i) for _, i in got), flush=True)
        jobs = [(l, n // CHUNK, i[n:n + CHUNK], geo) for l, i in got for n in range(0, len(i), CHUNK)]
        t0 = time.time()
        for n, _ in enumerate(ex.map(fetch, jobs), 1):
            if n % 50 == 0:
                print(f"{n}/{len(jobs)} chunks, {time.time()-t0:.0f}s", flush=True)
    print("done", flush=True)

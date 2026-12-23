"""Real before-the-storm HRRR forecasts from NOAA's public archive (AWS Open Data). The run used is the last 00/06/12/18 UTC run started before the storm window opened.
Only the needed fields are downloaded, then cropped to the study area. Resumable."""
import os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests, rasterio
from rasterio.io import MemoryFile
from rasterio.windows import from_bounds
from rasterio.warp import transform_bounds
from r3_events import events
OUT = "data/raw/round3/hrrr"; BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"; HOURS = 36; BOX = (-122.55, 47.12, -121.55, 47.88); S = requests.Session(); S.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=20))
def get(url, **h):
    for n in range(5):
        try:
            r = S.get(url, headers=h, timeout=60)
            if r.status_code in (200, 206): return r.content
            if r.status_code in (403, 404): return None
        except requests.RequestException: pass
        time.sleep(2 ** n)
    raise RuntimeError(url)
def field(run, fh, pat):
    u = f"{BASE}/hrrr.{run:%Y%m%d}/conus/hrrr.t{run:%H}z.wrfsfcf{fh:02d}.grib2"; ix = get(u + ".idx")
    if ix is None: return None
    L = [l.split(":") for l in ix.decode().splitlines()]; i = next((i for i, l in enumerate(L) if re.search(pat, ":".join(l[3:]))), None)
    if i is None: return None
    a = int(L[i][1]); b = next((int(l[1]) - 1 for l in L[i+1:] if int(l[1]) > a), ""); d = get(u, Range=f"bytes={a}-{b}")
    with MemoryFile(d, ext=".grib2") as m, m.open() as r:
        w = from_bounds(*transform_bounds(4326, r.crs, *BOX), r.transform).round_offsets().round_lengths(); return r.read(1, window=w).astype("f4"), r.window_transform(w), r.crs.to_wkt()
def jobs():
    J = [("gust", h, r"^GUST:surface") for h in range(1, HOURS + 1)] + [(k, h, p) for h in range(2, HOURS + 1, 2) for k, p in (("u", r"^UGRD:10 m above"), ("v", r"^VGRD:10 m above"))]
    J += [("t", h, r"^TMP:2 m above") for h in range(3, HOURS + 1, 3)] + [("rain", HOURS, rf"^APCP:surface:0-(\d+ )?"), ("snow", HOURS, r"^ASNOW:surface:0-"), ("snowwater", HOURS, r"^WEASD:surface:0-"), ("soil", 1, r"^MSTAV"), ("snowdepth0", 1, r"^SNOD:surface")]
    return J
def storm(e):
    f = f"{OUT}/{e.storm.replace(chr(32), chr(95))}.npz"
    if os.path.exists(f): return e.storm, "had it"
    run = e.start.tz_convert("UTC").tz_localize(None).floor("6h"); J = jobs()
    for back in range(3):
        if get(f"{BASE}/hrrr.{run:%Y%m%d}/conus/hrrr.t{run:%H}z.wrfsfcf{HOURS:02d}.grib2.idx") is not None: break
        run -= pd.Timedelta("6h")
    with ThreadPoolExecutor(12) as ex: R = list(ex.map(lambda j: field(run, j[1], j[2]), J))
    miss = [j[0] + str(j[1]) for j, r in zip(J, R) if r is None]; ok = next(r for r in R if r); D = {f"{j[0]}_{j[1]:02d}": r[0] for j, r in zip(J, R) if r}
    np.savez_compressed(f, transform=np.array(ok[1])[:6], crs=ok[2], run=str(run), **D); return e.storm, str(run), "missing", miss
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); t = time.time(); E = list(events().itertuples())[: int(sys.argv[1]) if sys.argv[-1].isdigit() else None]
    if "days" in sys.argv:
        from r3_table import small_days
        E = list(small_days().itertuples())
    with ThreadPoolExecutor(3) as ex:
        for r in ex.map(storm, E): print(*r, f"{time.time()-t:.0f}s", flush=True)

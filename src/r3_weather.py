"""HRRR weather near each storm (Open-Meteo, CC BY 4.0) on a 6 km grid. Kept inside the free daily limit. Resumable."""
import json, time
import numpy as np, pandas as pd, requests, geopandas as gpd
from pyproj import Transformer
from shapely.geometry import Point
from r3_events import events
OUT = "data/raw/round3/weather"
if __name__ == "__main__":
    import os; os.makedirs(OUT, exist_ok=True)
    b = pd.concat([gpd.read_file(f"data/raw/{r}city_borders.geojson").to_crs(32610) for r in ("", "round2/", "round3/")]).make_valid().union_all().buffer(4000)
    x0, y0, x1, y1 = b.bounds; T = Transformer.from_crs(32610, 4326, always_xy=True)
    pts = [T.transform(x, y) for x in np.arange(x0, x1, 6000) for y in np.arange(y0, y1, 6000) if b.contains(Point(x, y))]; print(len(pts), "points", flush=True)
    for e in events().itertuples():
        f = f"{OUT}/{e.storm}.json"
        if os.path.exists(f): continue
        a, z = [t.tz_convert("America/Los_Angeles") for t in (e.start, e.end)]; out = []
        for i in range(0, len(pts), 50):
            c = pts[i:i+50]
            for n in range(6):
                r = requests.get("https://historical-forecast-api.open-meteo.com/v1/forecast", timeout=100, params=dict(models="gfs_hrrr", timezone="America/Los_Angeles",
                    hourly="wind_gusts_10m,wind_speed_10m,wind_direction_10m,precipitation,snowfall,temperature_2m", start_date=str((a - pd.Timedelta("3D")).date()), end_date=str(z.date()),
                    latitude=",".join(f"{p[1]:.4f}" for p in c), longitude=",".join(f"{p[0]:.4f}" for p in c), elevation=",".join(["nan"] * len(c))))
                if r.ok: break
                print(e.storm, r.status_code, r.text[:150], flush=True); time.sleep(65)
            assert r.ok; j = r.json(); out += j if isinstance(j, list) else [j]; time.sleep(9)
        json.dump(out, open(f, "w"))
    print("done", len(os.listdir(OUT)))

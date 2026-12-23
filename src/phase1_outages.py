"""Storm outage shapes from the public pse-outages archive (data owned by Puget Sound Energy; research use)."""
import json, subprocess
from concurrent.futures import ThreadPoolExecutor
import geopandas as gpd
import pandas as pd
import shapely
from shapely.geometry import Polygon
from config import *
from phase2_grid import borders
ES = {"Hora de inicio": "Start time", "Clientes afectados": "Customers impacted", "Estado": "Status", "Causa": "Cause",
      "Última actualización": "Last update", "Tiempo estimado de restauración": "Est. restoration time", "ID de interrupción": "Outage ID"}
REPO = RAW / "pse_outages.git"

def git(*a):
    return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, check=True).stdout

def build():
    near = borders().to_crs(4326).union_all(); x0, y0, x1, y1 = near.bounds
    rows, snaps = {}, []
    commits = git("log", "--reverse", "--format=%H").decode().split()
    with ThreadPoolExecutor(4) as ex:
        files = list(ex.map(lambda h: git("show", f"{h}:outages.json"), commits))
    empty = [h[:8] for h, f in zip(commits, files) if not f.strip()]
    print(f"{len(commits)} snapshots, skipped {len(empty)} empty: {empty}")
    assert len(empty) <= 1
    for f in files:
        if not f.strip(): continue
        d = json.loads(f)
        t = pd.Timestamp(d["LastUpdated"]).tz_convert("America/Los_Angeles")
        s = d["UnplannedOutageSummary"]; n = 0; bad = 0
        for o in d["PseMap"]:
            p = o["DataProvider"]["PointOfInterest"]
            if p["PlannedOutage"]: continue
            lon, lat = float(p["Longitude"]), float(p["Latitude"])
            pts = [(float(q["Longitude"]), float(q["Latitude"])) for q in o.get("Polygon") or []]
            if not (x0-.05 < lon < x1+.05 and y0-.05 < lat < y1+.05): continue
            a = {ES.get(q["Name"], q["Name"]): q["Value"] for q in o["DataProvider"]["Attributes"]}
            assert set(a) <= set(ES.values()) | {"Last update"}, a
            n += 1; bad += len(pts) < 3
            k = (p["Id"], hash(tuple(pts)))
            if k not in rows:
                rows[k] = dict(id=p["Id"], pin_lon=lon, pin_lat=lat, first_seen=t, raw=pts, **{f"first_{q}": v for q, v in a.items()})
            rows[k].update(last_seen=t, **a)
            c = pd.to_numeric(str(a.get("Customers impacted", "")).replace(",", ""), errors="coerce")
            rows[k]["max_customers"] = max(rows[k].get("max_customers", 0), 0 if pd.isna(c) else c)
        snaps.append((t, s["OutageCount"], s["CustomerAfftectedCount"], n, bad))
    pd.DataFrame(snaps, columns=["time", "pse_outages", "pse_customers", "near_cities", "no_shape"]).to_csv(PROC / "outage_snapshots.csv", index=False)
    d = pd.DataFrame(rows.values())
    g = gpd.GeoDataFrame(d.drop(columns="raw"), geometry=[Polygon(p) if len(p) > 2 else None for p in d.raw], crs=4326)
    g["was_valid"] = g.is_valid; g["geometry"] = g.make_valid()
    g.to_crs(CRS).to_parquet(PROC / "outages_all_shapes.parquet")
    return g.to_crs(CRS), pd.read_csv(PROC / "outage_snapshots.csv")

if __name__ == "__main__":
    g, s = build()
    print(s.iloc[::14].to_string()); print("peak", s.loc[s.pse_customers.idxmax()].to_dict())
    print(len(g), "shapes", g.id.nunique(), "outages; no shape:", g.geometry.isna().sum(), "invalid:", (~g.was_valid).sum())
    print(g.drop(columns="geometry").iloc[:3].T.to_string()); print((g.area/1e6).describe())

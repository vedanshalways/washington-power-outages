"""Every unplanned outage shape near King County's PSE area, 2021 to 2026, from every snapshot in the public archive."""
import json, subprocess, hashlib
from functools import partial
from concurrent.futures import ProcessPoolExecutor
import geopandas as gpd, pandas as pd
from shapely.geometry import Polygon
REPO = "data/raw/round3/pse_outages_full.git"
CAUSE = {"Cause", "Causa"}; CUST = {"Customers impacted", "Clientes afectados"}; START = {"Start time", "Hora de inicio"}
def work(hs, box=(-122.5, 47.1, -121.5, 47.85)):
    p = subprocess.Popen(["git", "-C", REPO, "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE); R = {}; bad = 0
    for t, h in hs:
        p.stdin.write(f"{h}:outages.json\n".encode()); p.stdin.flush(); head = p.stdout.readline().split()
        if head[-1] == b"missing": bad += 1; continue
        b = p.stdout.read(int(head[2])); p.stdout.read(1)
        try: m = json.loads(b)["PseMap"] or []
        except Exception: bad += 1; continue
        for o in m:
            q = o["DataProvider"]["PointOfInterest"]; g = o.get("Polygon") or []
            if q.get("PlannedOutage") or len(g) < 3 or not (box[1] < float(q["Latitude"]) < box[3] and box[0] < float(q["Longitude"]) < box[2]): continue
            pts = tuple((float(a["Longitude"]), float(a["Latitude"])) for a in g); k = (q["Id"], hashlib.md5(repr(pts).encode()).hexdigest())
            a = {x["Name"]: x["Value"] for x in o["DataProvider"]["Attributes"]}; get = lambda n: next((a[i] for i in n if i in a), "")
            c = str(get(CUST)).replace(",", ""); c = int(c) if c.isdigit() else 0; r = R.get(k)
            if r is None: R[k] = [t, t, c, get(CAUSE), get(START), pts]
            else: r[0] = min(r[0], t); r[1] = max(r[1], t); r[2] = max(r[2], c); r[3] = get(CAUSE)
    return R, bad
def main(box=(-122.5, 47.1, -121.5, 47.85), out="data/processed/round3/all_shapes.parquet"):
    L = [l.split() for l in subprocess.run(["git", "-C", REPO, "log", "--reverse", "--format=%ct %H"], capture_output=True, text=True, check=True).stdout.splitlines()]
    L = sorted((int(t), h) for t, h in L); A = {}; bad = 0
    with ProcessPoolExecutor(8) as ex:
        for R, b in ex.map(partial(work, box=box), [L[i:i+800] for i in range(0, len(L), 800)]):
            bad += b
            for k, r in R.items():
                if k not in A: A[k] = r
                else: q = A[k]; q[0] = min(q[0], r[0]); q[1] = max(q[1], r[1]); q[2] = max(q[2], r[2]); q[3] = r[3]
    d = pd.DataFrame([(k[0], *r) for k, r in A.items()], columns=["id", "t0", "t1", "customers", "cause", "start_text", "pts"])
    d["outage_first"] = d.groupby("id").t0.transform("min")
    g = gpd.GeoDataFrame(d.drop(columns="pts"), geometry=[Polygon(p) for p in d.pts], crs=4326); g["geometry"] = g.make_valid(); g = g.to_crs(32610)
    g.to_parquet(out); print(len(L), "snapshots, unreadable", bad, "|", len(g), "shapes", g.id.nunique(), "outages"); print(g.drop_duplicates("id").cause.value_counts().head(15))
    print("id seen across more than 30 days:", int((g.groupby("id").t1.max() - g.groupby("id").t0.min() > 30*86400).sum()))
if __name__ == "__main__": main()

"""Round 3, step 1: PSE customers out through time (about every 2 hours), 2021 to 2026. Unplanned outages with a pin near King County's PSE area."""
import json, subprocess
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
REPO = "data/raw/round3/pse_outages_full.git"
def num(v): return int(v.replace(",", "")) if str(v).replace(",", "").isdigit() else 0
def work(hs):
    p = subprocess.Popen(["git", "-C", REPO, "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE); out = []
    for t, h in hs:
        p.stdin.write(f"{h}:outages.json\n".encode()); p.stdin.flush(); head = p.stdout.readline().split()
        if head[-1] == b"missing": out.append((t, None, None, None, None, "missing")); continue
        b = p.stdout.read(int(head[2])); p.stdout.read(1)
        try: m = json.loads(b)["PseMap"] or []
        except Exception as e: out.append((t, None, None, None, None, type(e).__name__)); continue
        n = c = kn = kc = 0
        for o in m:
            q = o["DataProvider"]["PointOfInterest"]
            if q.get("PlannedOutage"): continue
            v = max([num(a["Value"]) for a in o["DataProvider"]["Attributes"] if a["Name"] in ("Customers impacted", "Clientes afectados")] or [0])
            n += 1; c += v
            if 47.2 < float(q["Latitude"]) < 47.79 and -122.45 < float(q["Longitude"]) < -121.6: kn += 1; kc += v
        out.append((t, n, c, kn, kc, ""))
    return out
if __name__ == "__main__":
    L = [l.split() for l in subprocess.run(["git", "-C", REPO, "log", "--reverse", "--format=%ct %H"], capture_output=True, text=True, check=True).stdout.splitlines()]
    d = pd.DataFrame(L, columns=["t", "h"]); d["t"] = d.t.astype(int); d = d.sort_values("t"); d = d[~(d.t // 7200).duplicated()]
    r = list(d.itertuples(index=False, name=None)); k = 250
    with ProcessPoolExecutor(8) as ex: o = [x for y in ex.map(work, [r[i:i+k] for i in range(0, len(r), k)]) for x in y]
    s = pd.DataFrame(o, columns=["t", "outages", "customers", "kc_outages", "kc_customers", "problem"]); s["time"] = pd.to_datetime(s.t, unit="s", utc=True).dt.tz_convert("America/Los_Angeles")
    s.to_csv("data/processed/round3/outage_timeline.csv", index=False); print(len(s), "snapshots; problems", s.problem.value_counts().to_dict())
    day = s.assign(day=s.time.dt.date).groupby("day").kc_customers.max().sort_values(ascending=False); print(day.head(70).to_string())

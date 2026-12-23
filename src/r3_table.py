"""One row per square per storm: fixed clues, past-outage clues (only from before that storm), weather, and the answer."""
import json
import geopandas as gpd, numpy as np, pandas as pd, shapely
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from rasterio.features import rasterize
from rasterio.transform import from_origin
from r3_events import events
P = "data/processed/"; OUT = P + "round3/"
KEEP = ["cell_id", "city", "col", "row", "area_km2", "trees", "trees_50ft", "trees_100ft", "conifer_share", "height_mean_ft", "trees_100ft_per_km2", "elev_mean_ft", "elev_max_ft",
        "slope_mean_deg", "slope_max_deg", "addresses_per_km2", "road_km_per_km2", "geometry"]
def static():
    f = pd.concat([gpd.read_parquet(P + d + "features.parquet").query("usable")[KEEP] for d in ("", "round2/", "round3/")], ignore_index=True); assert f.cell_id.is_unique
    f["trees_per_km2"] = f.trees / f.area_km2; f["trees_50ft_per_km2"] = f.trees_50ft / f.area_km2; f = f.drop(columns=["trees", "trees_50ft", "trees_100ft"])
    for r in (1000, 3000):
        N = cKDTree(f[["col", "row"]]).query_ball_point(f[["col", "row"]], r / 250)
        for a in ("trees_per_km2", "trees_100ft_per_km2", "road_km_per_km2", "addresses_per_km2", "elev_mean_ft", "conifer_share"):
            v = f[a].values; f[f"{a}_{r//1000}km"] = [np.nanmean(v[i]) for i in N]
        f[f"elev_above_{r//1000}km"] = f.elev_mean_ft - f[f"elev_mean_ft_{r//1000}km"]
    return gpd.GeoDataFrame(f, geometry="geometry", crs=32610)
def weather(f, e):
    d = json.load(open(f"data/raw/round3/weather/{e.storm}.json")); a, z = [t.tz_convert("America/Los_Angeles").tz_localize(None) for t in (e.start, e.end)]; R = []
    for j in d:
        h = pd.DataFrame(j["hourly"]); h["time"] = pd.to_datetime(h.time); s = h[(h.time >= a) & (h.time <= z)]; b = h[(h.time < a) & (h.time >= a - pd.Timedelta("72h"))]
        g = s.wind_gusts_10m; i = g.idxmax() if g.notna().any() else None; w = np.radians(s.wind_direction_10m[i]) if i is not None else np.nan
        R.append(dict(lat=j["latitude"], lon=j["longitude"], gust=g.max(), gust_hours=(g > 50).sum(), wind=s.wind_speed_10m.max(), dir_e=np.sin(w), dir_n=np.cos(w), rain=s.precipitation.sum(),
            snow=s.snowfall.sum(), tmin=s.temperature_2m.min(), tmax=s.temperature_2m.max(), rain_before=b.precipitation.sum(), hours_ok=g.notna().mean()))
    w = pd.DataFrame(R).drop_duplicates(["lat", "lon"]); w = w[w.hours_ok > .8]; assert len(w) > 20, (e.storm, len(w))
    q = gpd.GeoSeries(gpd.points_from_xy(w.lon, w.lat), crs=4326).to_crs(32610); D, I = cKDTree(np.c_[q.x, q.y]).query(np.c_[f.geometry.centroid.x, f.geometry.centroid.y], k=4)
    k = 1 / (D + 500) ** 2; k /= k.sum(1, keepdims=True); return pd.DataFrame({"wx_" + c: (w[c].values[I] * k).sum(1) for c in w if c not in ("lat", "lon", "hours_ok")})
class Cover:
    """Share of each square inside any outage shape, measured on 25 m pixels."""
    def __init__(self, f):
        x0, y0, x1, y1 = f.total_bounds; self.shape = (int((y1 - y0) // 25) + 2, int((x1 - x0) // 25) + 2); self.T = from_origin(x0 // 25 * 25, y1 // 25 * 25 + 25, 25, 25)
        c = rasterize(((g, i + 1) for i, g in enumerate(f.geometry)), self.shape, transform=self.T, dtype="int32").ravel(); self.px = np.flatnonzero(c); self.c = c[self.px] - 1; self.n = np.bincount(self.c, minlength=len(f)); self.mid = f.geometry.representative_point()
        assert (self.n == 0).mean() < .001, (self.n == 0).sum()
    def __call__(self, shapes):
        if not len(shapes): return np.zeros(len(self.n))
        b = rasterize(shapes, self.shape, transform=self.T, dtype="uint8").ravel()[self.px]; return np.bincount(self.c, b, minlength=len(self.n)) / np.maximum(self.n, 1)
def build():
    f = static(); s = gpd.read_parquet(OUT + "all_shapes.parquet").sort_values("t0").reset_index(drop=True); E = events()
    s = s[~s.cause.str.contains("scheduled|programad|planned", case=False, na=False)].reset_index(drop=True)   # planned work is not a storm outage
    c = f.geometry.representative_point(); T = shapely.STRtree(c.values); si, ci = T.query(s.geometry.values, predicate="intersects")   # square's middle point inside the shape
    n = len(f); near1 = cKDTree(f[["col", "row"]]).query_ball_point(f[["col", "row"]], 4)
    A = csr_matrix((np.concatenate([np.full(len(i), 1 / len(i)) for i in near1]), np.concatenate(near1), np.r_[0, np.cumsum([len(i) for i in near1])]), shape=(n, n))
    hit = pd.DataFrame(dict(c=ci, k=pd.factorize(s.id)[0][si], t0=s.t0.values[si], t1=s.t1.values[si], cust=s.customers.values[si], tree=s.cause.str.contains("Tree|Veg|rbol", na=False).values[si]))
    hit = hit.groupby(["c", "k"], sort=False).agg(t0=("t0", "min"), t1=("t1", "max"), cust=("cust", "max"), tree=("tree", "max")).reset_index(); print("square-outage pairs", len(hit), flush=True); cover = Cover(f)
    t_begin = s.t0.min(); rows = []; past = []; prev = 0
    for e in E.itertuples():
        t0, t1 = max(e.start.timestamp(), prev), e.end.timestamp(); prev = t1
        S = s[(s.outage_first >= t0) & (s.outage_first <= t1) & (s.t0 <= t1)]; y = cover(S.geometry.values) >= .5
        h1 = hit[hit.t1 < t0]; assert h1.t1.max() < t0                                           # only outages completely over before this storm
        yrs = (t0 - t_begin) / 31557600; X = pd.DataFrame(index=range(n)); G = h1.groupby("c")
        X["h_outages_yr"] = G.size() / yrs; X["h_tree_yr"] = h1[h1.tree].groupby("c").size() / yrs; X["h_big_yr"] = h1[h1.cust >= 500].groupby("c").size() / yrs; X["h_small_yr"] = h1[h1.cust < 100].groupby("c").size() / yrs
        X["h_hours_yr"] = (h1.t1 - h1.t0).groupby(h1.c).sum() / 3600 / yrs; X["h_recent_yr"] = h1[h1.t0 > t0 - 31557600].groupby("c").size()
        X = X.fillna(0); X["h_typical_customers"] = np.log1p(G.cust.median()); X["h_max_customers"] = np.log1p(G.cust.max()); X["h_days_since"] = (t0 - G.t1.max()) / 86400
        k = len(past); L = np.array([p[0] for p in past]) if k else np.zeros((1, n)); wt = np.array([p[1] for p in past]) if k else np.ones(1)
        X["h_storm_share"] = L.mean(0); X["h_storm_share_big"] = (L * wt[:, None]).sum(0) / wt.sum(); X["h_storms_seen"] = k; X["h_last3"] = L[-3:].mean(0)
        W = weather(f, e).reset_index(drop=True); m = W[["wx_gust", "wx_snow", "wx_rain", "wx_dir_e", "wx_dir_n", "wx_tmin"]].mean().values / np.array([12, 5, 15, .7, .7, 6])
        sim = np.exp(-((np.array([p[2] for p in past]) - m) ** 2).sum(1) / 4) + 1e-3 if k else np.ones(1); X["h_storm_share_similar"] = (L * sim[:, None]).sum(0) / sim.sum()
        for a in ("h_outages_yr", "h_tree_yr", "h_big_yr", "h_storm_share", "h_storm_share_big", "h_storm_share_similar"): X[a + "_1km"] = A @ X[a].values
        l = e.start.tz_convert("America/Los_Angeles"); X["month_sin"], X["month_cos"] = np.sin(2 * np.pi * l.day_of_year / 365), np.cos(2 * np.pi * l.day_of_year / 365)
        rows.append(pd.concat([f.drop(columns="geometry").reset_index(drop=True), X.reset_index(drop=True), W], axis=1).assign(storm=e.storm, hidden_storm=e.hidden, lost_power=y))
        print(e.storm, len(S), flush=True); past.append((y.astype(float), np.log(e.peak / 4000), m))
    t = pd.concat(rows, ignore_index=True); t.to_parquet(OUT + "table.parquet"); return t
if __name__ == "__main__":
    from config import HIDDEN3
    t = build(); v = t[~t.hidden_storm & ~t.city.isin(HIDDEN3)]     # only looks at training answers
    print(t.shape, "squares", t.cell_id.nunique(), "storms", t.storm.nunique()); print("blanks", {k: int(x) for k, x in t.isna().sum().items() if x})
    print(v.groupby("storm").lost_power.mean().round(3).to_string())

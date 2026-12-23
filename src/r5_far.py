"""The finished AI far from Seattle. python src/r5_far.py squares | build | predict | score. Rules: MODEL_RULES_ROUND5.md"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
import geopandas as gpd, numpy as np, pandas as pd, rasterio, shapely
from shapely.geometry import LineString, box
from sklearn.metrics import roc_auc_score
from r5_download import AREAS, P5, R
T5 = P5 + "table.parquet"; F = P5 + "predictions.parquet"; S5 = P5 + "squares.parquet"; M = ["tree_cover", "past_outages", "ai_forecast"]
def read(path):
    with rasterio.open(path) as s: return s.read(1).astype(float), s.transform, s.crs
def squares():
    """250 m squares with roads, hills and tree cover. King County's tree and address clues stay blank."""
    b = gpd.read_file(R + "city_borders.geojson").to_crs(32610); b["geometry"] = b.make_valid(); O = []
    for a, cities in AREAS.items():
        k = b[b.BASENAME.isin(cities)][["BASENAME", "geometry"]].rename(columns={"BASENAME": "city"}); x0, y0, x1, y1 = (k.total_bounds // 250).astype(int)
        q = gpd.GeoDataFrame([(i, j, box(i * 250, j * 250, i * 250 + 250, j * 250 + 250)) for i in range(x0, x1 + 1) for j in range(y0, y1 + 1)], columns=["col", "row", "geometry"], crs=32610)
        g = gpd.overlay(q, k, how="intersection", keep_geom_type=True); g["area_km2"] = g.area / 1e6; g["area"] = a; g["cell_id"] = g.city + "_" + g.col.astype(str) + "_" + g.row.astype(str); assert g.cell_id.is_unique; n = a.replace(" ", "_")
        d = json.load(open(f"{R}roads_{n}.json", encoding="utf8"))["elements"]; l = gpd.GeoDataFrame(geometry=[LineString([(p["lon"], p["lat"]) for p in e["geometry"]]) for e in d if len(e["geometry"]) > 1], crs=4326).to_crs(32610)
        o = gpd.overlay(l, g[["cell_id", "geometry"]], how="intersection", keep_geom_type=True); g["road_km"] = g.cell_id.map(o.length.groupby(o.cell_id).sum() / 1000).fillna(0)
        def inside(x, y):
            P = shapely.STRtree(shapely.points(x, y)); ci, pi = P.query(g.geometry.values, predicate="intersects"); return ci, pi
        z, t, _ = read(f"{R}hills_{n}.tif"); assert -50 < z.min() and z.max() < 1500; dy, dx = np.gradient(z, 10, 10); sl = np.degrees(np.arctan(np.hypot(dx, dy))); r, c = np.indices(z.shape); ci, pi = inside((t.c + (c + .5) * 10).ravel(), (t.f - (r + .5) * 10).ravel())
        h = pd.DataFrame(dict(i=ci, z=z.ravel()[pi] * 3.28084, s=sl.ravel()[pi])).groupby("i"); g["elev_mean_ft"], g["elev_max_ft"], g["slope_mean_deg"], g["slope_max_deg"] = h.z.mean(), h.z.max(), h.s.mean(), h.s.max()
        z, t, crs = read(f"{R}canopy_{n}.tif"); r, c = np.indices(z.shape); ok = (z <= 100).ravel(); xy = gpd.GeoSeries(gpd.points_from_xy((t.c + (c + .5) * t.a).ravel()[ok], (t.f + (r + .5) * t.e).ravel()[ok]), crs=crs).to_crs(32610); ci, pi = inside(xy.x.values, xy.y.values)
        g["tree_cover"] = pd.Series(z.ravel()[ok][pi]).groupby(ci).mean(); O.append(g)
    g = pd.concat(O, ignore_index=True); n0 = len(g); g = g[(g.area_km2 >= .00625) & (g.road_km > 0)].reset_index(drop=True); g["road_km_per_km2"] = g.road_km / g.area_km2
    print(n0, "squares before filters,", len(g), "after; blanks", g[["elev_mean_ft", "tree_cover"]].isna().sum().to_dict()); g.to_parquet(S5); print(g.groupby(["area", "city"]).agg(squares=("cell_id", "size"), tree_cover=("tree_cover", "mean"), elev=("elev_mean_ft", "mean")).round(0).to_string())
def one(a):
    import r3_table as b
    g = gpd.read_parquet(S5).query("area == @a").reset_index(drop=True); KC = pd.read_parquet(b.OUT + "table.parquet", columns=["storm"] + W).groupby("storm")[W].mean()
    def static(dirs):
        from scipy.spatial import cKDTree
        f = g[["cell_id", "city", "col", "row", "area_km2", "elev_mean_ft", "elev_max_ft", "slope_mean_deg", "slope_max_deg", "road_km_per_km2", "geometry"]].copy()
        for c in ("conifer_share", "height_mean_ft", "trees_100ft_per_km2", "addresses_per_km2", "trees_per_km2", "trees_50ft_per_km2"): f[c] = np.nan
        return f
    real = b.forecast; b.static = static; b.weather = lambda f, e: pd.DataFrame({c: np.full(len(f), KC.loc[e.storm, c]) for c in W})       # King County's average, only used to find similar storms
    b.forecast = lambda f, e: real(f, e) if e.hidden else pd.DataFrame(index=range(len(f))); b.FX = R + "hrrr/"; b.SHAPES = P5 + "all_shapes.parquet"; out = f"{P5}part_{a.replace(' ', '_')}.parquet"
    b.build(out=out); t = pd.read_parquet(out); os.remove(out); return t[t.hidden_storm].assign(area=a)
W = ["wx_gust", "wx_snow", "wx_rain", "wx_dir_e", "wx_dir_n", "wx_tmin"]
def build():
    with ProcessPoolExecutor(3) as ex: t = pd.concat(ex.map(one, AREAS), ignore_index=True)
    t.to_parquet(T5); print(t.shape, t.storm.nunique(), "storms; blank forecast cells", int(t.filter(like="fx_").isna().sum().sum()))       # no answers printed
def predict():
    import r3_practice as r, r3_practice2 as q, r3_practice3 as z
    from r3_final import ranks; from config import HIDDEN3
    t = pd.read_parquet(r.OUT + "table.parquet"); al = [c for c in r.clue_sets(t)["all"] if c not in {"h_storms_seen", "month_sin", "month_cos"}]; S = q.SETS(al); L = S["h+fx+line"]
    order = sorted(t.storm.unique()); a = (~t.hidden_storm & ~t.city.isin(HIDDEN3) & t.storm.isin(order[6:])).values; assert t.storm[a].max() < "2025-10-01"      # exactly the round 3 training rows
    y = t.lost_power.values[a].astype(int); w = q.weights(t.storm[a].values, y); X = q.ranked(t, al).loc[a, S["h+fx"]].values; C = z.centered(t, L).loc[a].values
    import pyarrow.parquet as pq
    n = pd.read_parquet(T5, columns=[c for c in pq.read_schema(T5).names if c != "lost_power"]); n["night"] = n.storm; n["storm"] = n.storm + "|" + n.area; st = n.storm.values; assert set(L + S["h+fx"]) <= set(n)      # answers are not loaded
    o = n[["cell_id", "area", "city", "col", "row", "night"]].copy(); o["past_outages"] = n.h_outages_yr; o["tree_cover"] = o.cell_id.map(gpd.read_parquet(S5).set_index("cell_id").tree_cover)
    f1 = q.models("lr", X, y, w, q.ranked(n, S["h+fx"]).values); f2 = q.models("x3", C, y, w, z.centered(n, L).values); o["ai_forecast"] = ranks(f1, st) + ranks(f2, st) + ranks(o.past_outages, st)
    old = pd.read_parquet("data/processed/round3/final_predictions.parquet"); h = t.hidden_storm.values; g1 = q.models("lr", X, y, w, q.ranked(t, al).loc[h, S["h+fx"]].values); s3 = t.storm.values[h]
    g2 = q.models("x3", C, y, w, z.centered(t, L).loc[h].values); k = t.loc[h, ["cell_id", "storm"]].assign(v=ranks(g1, s3) + ranks(g2, s3) + ranks(t.h_outages_yr.values[h], s3)).merge(old, on=["cell_id", "storm"])
    print("same AI as round 3? lowest rank match:", round(k.groupby("storm").apply(lambda d: d.v.corr(d.ai_forecast, method="spearman")).min(), 4)); assert o.notna().all().all(); o.to_parquet(F); print(len(o), "guesses,", o.cell_id.nunique(), "squares,", o.city.nunique(), "cities,", o.night.nunique(), "storms")
def score():
    o = pd.read_parquet(F).merge(pd.read_parquet(T5, columns=["cell_id", "storm", "lost_power"]).rename(columns={"storm": "night"}), on=["cell_id", "night"], validate="1:1"); o["y"] = o.lost_power.astype(int); K = []
    o["block"] = o.city + (o.col // 8).astype(str) + "_" + (o.row // 8).astype(str); G = {}
    for (a, s), d in o.groupby(["area", "night"]):
        if not .01 <= d.y.mean() < 1: K.append(dict(area=a, storm=s, squares=len(d), out=d.y.sum(), scored=False)); continue
        e = dict(area=a, storm=s, squares=len(d), out=d.y.sum(), scored=True); k = max(1, round(.1 * len(d))); m = int(d.y.sum())
        for c in M: i = np.argsort(-d[c].values, kind="stable"); e |= {c: roc_auc_score(d.y, d[c]), "top_" + c: d.y.values[i[:k]].mean(), "eq_" + c: d.y.values[i[:m]].mean()}
        K.append(e | dict(random=d.y.mean())); G[a, s] = [(g.y.values, g[M].values) for _, g in d.groupby("block")]
    K = pd.DataFrame(K); K.to_csv(P5 + "scores.csv", index=False); u = K[K.scored]; print(K[["area", "storm", "squares", "out"] + M].round(2).to_string()); A = u.groupby("area").mean(numeric_only=True); A["storms"] = u.groupby("area").size(); print(A.round(3).T.to_string()); print("AVERAGE OF AREAS\n", A.mean().round(3).to_string())
    rng = np.random.default_rng(0); B = []; Z = {a: sorted(s for x, s in G if x == a) for a in A.index}; N = sorted({s for _, s in G})
    for _ in range(500):
        pick = rng.choice(N, len(N)); V = []
        for a, ss in Z.items():
            Q = []
            for s in pick:
                if s not in ss: continue
                H = G[a, s]; i = rng.integers(0, len(H), len(H)); yy = np.concatenate([H[j][0] for j in i]); P = np.concatenate([H[j][1] for j in i])
                if 0 < yy.sum() < len(yy): Q.append([roc_auc_score(yy, P[:, k]) for k in range(3)])
            if Q: V.append(np.mean(Q, 0))
        B.append(np.mean(V, 0))
    B = pd.DataFrame(B, columns=M); J = {"AI": B.ai_forecast, **{f"lead over {m}": B.ai_forecast - B[m] for m in M[:2]}}; J = {k: v.quantile([.025, .975]).round(3).tolist() for k, v in J.items()}; print(J); json.dump(J, open(P5 + "ranges.json", "w"))
if __name__ == "__main__": {"squares": squares, "build": build, "predict": predict, "score": score}[sys.argv[1]]()

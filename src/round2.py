"""Round 2 (rules: MODEL_RULES_ROUND2.md). python src/round2.py try <model> <clues> | pick | predict | score"""
import json, sys, time
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from config import *
from phase5_train import X, lr, tab, xgb

P2 = ROOT / "data/processed/round2"; P1 = ROOT / "data/processed"
TRAIN = sorted({"Issaquah", "Sammamish", "Bellevue", *MORE_CITIES} - set(FRESH_TEST))
AROUND = {"trees_per_km2": "trees_1km", "trees_100ft_per_km2": "tall_1km", "road_km_per_km2": "road_1km", "elev_mean_ft": "elev_1km"}
WEATHER = ["fc_snow_in", "fc_precip_in", "fc_temp_min_f", "fc_temp_mean_f", "fc_gust_max_mph", "rain_3d_before_in"]
ALL = X + list(AROUND.values()) + ["elev_above_1km"]
CLUES = {"all": ALL, "noweather": [c for c in ALL if c not in WEATHER]}
MODELS = {"logistic": lr, "tabpfn": tab,
          "xgb2": lambda: xgb(dict(max_depth=2, n_estimators=150, min_child_weight=40, reg_lambda=50)),
          "xgb4": lambda: xgb(dict(max_depth=4, n_estimators=150, min_child_weight=40, reg_lambda=50))}

def clues():
    """All usable squares in all cities, clues only. No answers in here."""
    f = pd.concat([pd.read_parquet(p / "features.parquet").drop(columns="geometry") for p in (P1, P2)], ignore_index=True)
    f = f[f.usable].reset_index(drop=True); assert f.cell_id.is_unique
    f["trees_per_km2"] = f.trees / f.area_km2; f["trees_50ft_per_km2"] = f.trees_50ft / f.area_km2
    near = cKDTree(f[["col", "row"]]).query_ball_point(f[["col", "row"]], 1000 / CELL_M)
    for a, b in AROUND.items():
        v = f[a].values; f[b] = [np.nanmean(v[i]) for i in near]
    f["elev_above_1km"] = f.elev_mean_ft - f.elev_1km
    assert f[ALL].notna().all().all(), f[ALL].isna().sum()
    return f

def answers(cities):
    y = pd.concat([pd.read_parquet(p / "labels.parquet", columns=["cell_id", "city", "lost_power"]) for p in (P1, P2)])
    return y[y.city.isin(cities)].drop(columns="city")

def training():
    t = clues().merge(answers(TRAIN), on="cell_id", validate="1:1")
    assert set(t.city) == set(TRAIN) and not set(t.city) & set(FRESH_TEST)
    return t

def fit(m, cols, a, b):
    return MODELS[m]().fit(a[cols].values, a.lost_power.astype(int)).predict_proba(b[cols].values)[:, 1]

def city_auc(t, p):
    return pd.Series({c: roc_auc_score(g.lost_power, p[g.index]) if g.lost_power.nunique() > 1 else np.nan for c, g in t.groupby("city")})

def attempt(m, k):
    t = training(); p = np.zeros(len(t)); s = time.time()
    for c in TRAIN:
        h = t.city == c; p[h] = fit(m, CLUES[k], t[~h], t[h])
    pd.DataFrame(dict(cell_id=t.cell_id, p=p)).to_csv(P2 / f"practice_{m}_{k}.csv", index=False)
    a = city_auc(t, p); print(f"{m:9}{k:10} average {a.mean():.3f}  {a.round(2).to_dict()}  {time.time()-s:.0f}s")

def pick():
    t = training(); r = {}
    for m in MODELS:
        for k in CLUES:
            q = pd.read_csv(P2 / f"practice_{m}_{k}.csv"); assert (q.cell_id == t.cell_id).all()
            r[f"{m}|{k}"] = float(city_auc(t, q.p.values).mean())
    simple = float(city_auc(t, t.trees_per_km2.values).mean()); best = max(r, key=r.get); m, k = best.split("|")
    p = pd.read_csv(P2 / f"practice_{m}_{k}.csv").p.clip(.005, .995).values
    cal = LogisticRegression(C=1e6).fit(logit(p)[:, None], t.lost_power)
    d = dict(winner=best, practice_auc=r, simple_guess_practice_auc=simple, slope=float(cal.coef_[0, 0]), shift=float(cal.intercept_[0]), trained_on=TRAIN, hidden=FRESH_TEST)
    (P2 / "choice.json").write_text(json.dumps(d, indent=1)); print(json.dumps(d, indent=1))
    print("share out in training cities:", t.groupby("city").lost_power.mean().round(2).to_dict())

def predict():
    c = json.loads((P2 / "choice.json").read_text()); m, k = c["winner"].split("|"); t = training(); f = clues(); te = f[f.city.isin(FRESH_TEST)].reset_index(drop=True)
    o = te[["cell_id", "city", "col", "row"]].copy(); o["simple_rank_score"] = te.trees_per_km2
    o["simple_guess"] = lr().fit(t[["trees_per_km2"]].values, t.lost_power).predict_proba(te[["trees_per_km2"]].values)[:, 1]
    raw = fit(m, CLUES[k], t, te); o["ai_rank_score"] = raw
    o["ai"] = 1 / (1 + np.exp(-(c["slope"] * logit(np.clip(raw, .005, .995)) + c["shift"])))
    o.to_csv(P2 / "predictions.csv", index=False); print(len(o), "guesses saved for", FRESH_TEST)

def score():
    d = pd.read_csv(P2 / "predictions.csv").merge(answers(FRESH_TEST), on="cell_id", validate="1:1"); assert set(d.city) == set(FRESH_TEST)
    b = int(2000 / CELL_M); d["block"] = d.city + (d.col // b).astype(str) + "_" + (d.row // b).astype(str); rng = np.random.default_rng(0)
    def one(g, rank, prob):
        y = g.lost_power.values.astype(int); r = g[rank].values; top = np.argsort(-r, kind="stable")[:max(1, round(.1 * len(y)))]
        two = y.min() != y.max()
        return dict(roc_auc=roc_auc_score(y, r) if two else np.nan, top10=y[top].mean(), pr_auc=average_precision_score(y, r) if two else np.nan, brier=((g[prob] - y) ** 2).mean())
    who = {"simple": ("simple_rank_score", "simple_guess"), "ai": ("ai_rank_score", "ai")}
    def table(x): return pd.DataFrame({(c, w): one(g, *v) for c, g in x.groupby("city") for w, v in who.items()}).T
    T = table(d); T["share_out"] = [d[d.city == c].lost_power.mean() for c, _ in T.index]; T["mean_guess"] = [d.loc[d.city == c, who[w][1]].mean() for c, w in T.index]
    parts = {c: [g for _, g in x.groupby("block")] for c, x in d.groupby("city")}; B = []
    for _ in range(400):
        s = table(pd.concat([p[i] for p in parts.values() for i in rng.integers(0, len(p), len(p))]))
        B.append(s.groupby(level=1).mean().stack())
    B = pd.DataFrame(B); avg = T.groupby(level=1).mean()
    print(T.round(2).to_string()); print(avg.round(3).to_string())
    for k in ("roc_auc", "top10", "pr_auc", "brier"):
        x = B[("ai", k)] - B[("simple", k)]; lo, hi = x.quantile([.025, .975]); l2, h2 = B[("ai", k)].quantile([.025, .975])
        print(f"{k:8} AI {avg.loc['ai', k]:.3f} ({l2:.2f} to {h2:.2f})  minus simple {avg.loc['ai', k]-avg.loc['simple', k]:+.3f} ({lo:+.2f} to {hi:+.2f})")
    T.to_csv(P2 / "scores.csv")

if __name__ == "__main__":
    {"try": attempt, "pick": pick, "predict": predict, "score": score}[sys.argv[1]](*sys.argv[2:])

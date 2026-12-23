"""python src/phase5_train.py choose|predict "<hidden city>". Never prints or scores the hidden city's answers."""
import json, os, sys, time, warnings
os.environ.update(TABPFN_DISABLE_TELEMETRY="1", TABPFN_NO_BROWSER="1", TABPFN_ALLOW_CPU_LARGE_DATASET="true", OMP_NUM_THREADS="5")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from itertools import product
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from config import *
X = ["trees_per_km2", "trees_50ft_per_km2", "trees_100ft_per_km2", "conifer_share", "height_mean_ft", "elev_mean_ft", "elev_max_ft",
     "slope_mean_deg", "slope_max_deg", "addresses_per_km2", "road_km_per_km2", "fc_snow_in", "fc_precip_in", "fc_temp_min_f",
     "fc_temp_mean_f", "fc_gust_max_mph", "rain_3d_before_in"]
GRID = [dict(max_depth=d, n_estimators=n, min_child_weight=w, reg_lambda=l) for d, n, w, l in product([2, 3, 4], [50, 150, 300], [10, 40], [5, 50])]

def load(hidden):
    f = pd.read_parquet(PROC / "features.parquet").drop(columns="geometry"); f = f[f.usable].copy()
    f["trees_per_km2"] = f.trees / f.area_km2; f["trees_50ft_per_km2"] = f.trees_50ft / f.area_km2
    y = pd.read_parquet(PROC / "labels.parquet", columns=["cell_id", "city", "lost_power"])
    tr = f[f.city != hidden].merge(y[y.city != hidden].drop(columns="city"), on="cell_id", validate="1:1")
    te = f[f.city == hidden]
    assert hidden not in set(tr.city) and "lost_power" not in te
    b = int(2000 / CELL_M); tr["block"] = (tr.col // b).astype(str) + "_" + (tr.row // b).astype(str)
    return tr.reset_index(drop=True), te.reset_index(drop=True)

def xgb(p): return XGBClassifier(learning_rate=.05, subsample=.7, colsample_bytree=.6, random_state=0, n_jobs=5, **p)
def tab():
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    return TabPFNClassifier.create_default_for_version(ModelVersion.V2, device="cpu", random_state=0)
def lr(): return make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=2000))

def cv(make, cols, tr):
    p = np.zeros(len(tr))
    for a, b in GroupKFold(5).split(tr, groups=tr.block):
        p[b] = make().fit(tr.loc[a, cols].values, tr.lost_power[a].astype(int)).predict_proba(tr.loc[b, cols].values)[:, 1]
    return float(log_loss(tr.lost_power, p))

def choose(hidden):
    tr, _ = load(hidden); t = time.time()
    s = [cv(lambda: xgb(p), X, tr) for p in GRID]; best = GRID[int(np.argmin(s))]
    r = dict(hidden=hidden, trained_on=sorted(set(tr.city)), squares=len(tr), blocks=int(tr.block.nunique()), xgb_params=best,
        log_loss=dict(always_average=float(log_loss(tr.lost_power, np.full(len(tr), tr.lost_power.mean()))), simple_guess=cv(lr, ["trees_per_km2"], tr),
        logistic=cv(lr, X, tr), xgboost=min(s), tabpfn=cv(tab, X, tr)))
    r["winner"] = min(("xgboost", "tabpfn"), key=r["log_loss"].get)
    (PROC / f"choice_{hidden}.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r), f"{time.time()-t:.0f}s")

def predict(hidden):
    tr, te = load(hidden); c = json.loads((PROC / f"choice_{hidden}.json").read_text()); y = tr.lost_power.astype(int)
    o = te[["cell_id", "city"]].copy(); o["simple_rank_score"] = te.trees_per_km2
    for n, m, cols in [("simple_guess", lr(), ["trees_per_km2"]), ("logistic", lr(), X), ("xgboost", xgb(c["xgb_params"]), X), ("tabpfn", tab(), X)]:
        o[n] = m.fit(tr[cols].values, y).predict_proba(te[cols].values)[:, 1]
    o["chosen_model"] = c["winner"]; o["risk"] = o[c["winner"]]
    o.to_csv(PROC / f"predictions_{hidden}.csv", index=False); print(o.drop(columns=["cell_id", "city"]).describe().round(3).to_string())

if __name__ == "__main__":
    {"choose": choose, "predict": predict}[sys.argv[1]](sys.argv[2])

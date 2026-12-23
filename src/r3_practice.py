"""Practice only: training cities, storms before October 2025. Train on older storms, guess the next ones, in cities held out of that fit.
python src/r3_practice.py <models, comma separated> <clue sets, comma separated>"""
import os, sys, time, json, warnings
os.environ.update(TABPFN_DISABLE_TELEMETRY="1", TABPFN_NO_BROWSER="1"); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from config import HIDDEN3
OUT = "data/processed/round3/"
def load():
    t = pd.read_parquet(OUT + "table.parquet"); t = t[~t.hidden_storm & ~t.city.isin(HIDDEN3)].reset_index(drop=True)
    assert (t.storm < "2025-10-01").all() and not set(t.city) & set(HIDDEN3); return t
def clue_sets(t):
    a = [c for c in t if c not in ("cell_id", "city", "col", "row", "area_km2", "storm", "hidden_storm", "lost_power")]; h = [c for c in a if c.startswith("h_")]; w = [c for c in a if c.startswith("wx_")]
    return {"all": a, "nowx": [c for c in a if c not in w], "nohist": [c for c in a if c not in h], "histonly": h, "nocount": [c for c in a if c != "h_storms_seen"]}
def folds(t):
    S = sorted(t.storm.unique()); C = np.random.default_rng(3).permutation(sorted(t.city.unique())); G = np.array_split(C, 3)
    for a, b in ((18, 24), (24, 30), (30, 36)):
        for g in G: yield t.storm.isin(S[6:a]) & ~t.city.isin(g), t.storm.isin(S[a:b]) & t.city.isin(g)
def xgbm(seed=0, **k):
    from xgboost import XGBClassifier
    return XGBClassifier(device="cuda", tree_method="hist", random_state=seed, **{**dict(n_estimators=300, max_depth=4, learning_rate=.05, subsample=.7, colsample_bytree=.4, min_child_weight=200, reg_lambda=20), **k})
def fit_predict(m, X, y, st, Z, seed=0):
    if m.startswith("xgb"): return xgbm(seed, **json.loads(m[3:] or "{}")).fit(X, y).predict_proba(Z)[:, 1]
    if m == "bal":                                       # every storm counts the same
        w = 1 / st.map(st.value_counts()).values; r = pd.Series(y).groupby(st.values).transform("mean").clip(.02, .98).values; w = np.where(y, .5 / r, .5 / (1 - r))
        return xgbm(seed).fit(X, y, sample_weight=w).predict_proba(Z)[:, 1]
    if m == "rank":
        from xgboost import XGBRanker
        o = np.argsort(st.values, kind="stable"); q = pd.factorize(st.values[o])[0]
        return XGBRanker(device="cuda", objective="rank:pairwise", lambdarank_pair_method="mean", lambdarank_num_pair_per_sample=4, n_estimators=300, max_depth=4, learning_rate=.05, subsample=.7, colsample_bytree=.4, min_child_weight=5, random_state=seed).fit(X[o], y[o], qid=q).predict(Z)
    if m == "cat":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(task_type="GPU", iterations=500, depth=6, learning_rate=.05, l2_leaf_reg=30, verbose=0, random_seed=seed).fit(X, y).predict_proba(Z)[:, 1]
    if m == "lr":
        from sklearn.linear_model import LogisticRegression; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.impute import SimpleImputer
        return make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=.01, max_iter=500)).fit(X, y).predict_proba(Z)[:, 1]
    if m == "tabpfn":
        from tabpfn import TabPFNClassifier; from tabpfn.constants import ModelVersion
        P = []; r = np.random.default_rng(seed)
        for b in range(4):
            i = np.concatenate([r.choice(np.flatnonzero(y == v), 4000, replace=(y == v).sum() < 4000) for v in (0, 1)])
            c = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device="cuda", random_state=b).fit(X[i], y[i]); P.append(np.concatenate([c.predict_proba(Z[k:k+4000])[:, 1] for k in range(0, len(Z), 4000)]))
        return np.mean(P, 0)
def grade(v, p, city_min=.01):
    R = []
    for (s, g), i in v.groupby(["storm", "grp"]).indices.items():
        y = v.lost_power.values[i]; q = p[i]
        if city_min <= y.mean() < 1: k = max(1, round(.1 * len(y))); R.append((s, g, y.mean(), roc_auc_score(y, q), average_precision_score(y, q), y[np.argsort(-q, kind="stable")[:k]].mean()))
    d = pd.DataFrame(R, columns=["storm", "grp", "share", "auc", "pr", "top10"]); return d.groupby("storm")[["share", "auc", "pr", "top10"]].mean()
def valid(t):
    return pd.concat([t.loc[b, ["cell_id", "storm", "lost_power", "trees_per_km2", "h_storm_share", "h_outages_yr"]].assign(grp=k % 3) for k, (_, b) in enumerate(folds(t))], ignore_index=True)
def oof(t, m, cols, seed=0):
    P = []
    for a, b in folds(t):
        A, B = t[a], t[b]; P.append(fit_predict(m, A[cols].values.astype("f4"), A.lost_power.values.astype(int), A.storm, B[cols].values.astype("f4"), seed))
    return np.concatenate(P)
def show(n, d, extra=""): print(f"{n:34} AUC {d.auc.mean():.3f}  PR {d.pr.mean():.3f}  top10 {d.top10.mean():.3f}  {extra}", flush=True)
if __name__ == "__main__":
    t = load(); v = valid(t); C = clue_sets(t)
    d = grade(v, v.trees_per_km2.values); show("tree count", d, f"storms {len(d)}, average share out {d.share.mean():.3f}"); show("most past storms", grade(v, v.h_storm_share.values + 1e-6 * v.h_outages_yr.values)); show("most past outages", grade(v, v.h_outages_yr.values))
    os.makedirs(OUT + "practice", exist_ok=True)
    for m in sys.argv[1].split(";"):
        for k in sys.argv[2].split(","):
            s = time.time(); p = oof(t, m, C[k]); np.save(OUT + f"practice/{m.replace(chr(34),'').replace(':','').replace('{','').replace('}','').replace(' ','')}__{k}.npy", p); show(f"{m[:24]} {k}", grade(v, p), f"{time.time()-s:.0f}s")

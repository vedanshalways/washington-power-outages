"""Which clues XGBoost leaned on, for each hidden city (SHAP values), and whether they pointed the right way."""
import json
import numpy as np
import pandas as pd
import shap
from phase5_train import *
R = []
for c in CITIES:
    tr, te = load(c); p = json.loads((PROC / f"choice_{c}.json").read_text())["xgb_params"]
    m = xgb(p).fit(tr[X].values, tr.lost_power.astype(int)); v = shap.TreeExplainer(m).shap_values(te[X].values)
    for i, k in enumerate(X): R.append(dict(city=c, clue=k, mean_abs=np.abs(v[:, i]).mean(), direction=np.corrcoef(te[k], v[:, i])[0, 1] if v[:, i].std() else 0))
d = pd.DataFrame(R); d.to_csv(PROC / "shap_clues.csv", index=False); print(d.pivot(index="clue", columns="city", values="mean_abs").assign(avg=lambda t: t.mean(axis=1)).sort_values("avg", ascending=False).round(2).to_string())

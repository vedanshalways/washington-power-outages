"""Score the locked predictions. Ranges come from resampling 2 km blocks of squares."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from config import *
M = ["simple_guess", "logistic", "xgboost", "tabpfn", "chosen"]
L = pd.read_parquet(PROC / "labels.parquet", columns=["cell_id", "lost_power"]); G = pd.read_parquet(PROC / "grid.parquet", columns=["cell_id", "col", "row"])

def table(c):
    d = pd.read_csv(PROC / f"predictions_{c}.csv").merge(L, on="cell_id", validate="1:1").merge(G, on="cell_id", validate="1:1")
    d["chosen"] = d.risk; b = int(2000 / CELL_M); d["block"] = (d.col // b).astype(str) + "_" + (d.row // b).astype(str)
    return d

def scores(d, m):
    y = d.lost_power.values.astype(int); p = d[m].values; r = d.simple_rank_score.values if m == "simple_guess" else p   # simple guess ranks by tree count
    if y.min() == y.max(): return dict.fromkeys(("top10_hit", "pr_auc", "roc_auc", "brier"), np.nan)
    k = max(1, round(.1 * len(y))); top = np.argsort(-r, kind="stable")[:k]
    return dict(top10_hit=y[top].mean(), pr_auc=average_precision_score(y, r), roc_auc=roc_auc_score(y, r), brier=((p - y) ** 2).mean())

if __name__ == "__main__":
    out = []
    for c in CITIES:
        d = table(c); base = d.lost_power.mean(); rng = np.random.default_rng(0)
        parts = [g for _, g in d.groupby("block")]; boot = {m: [] for m in M}
        for _ in range(400):
            s = pd.concat([parts[i] for i in rng.integers(0, len(parts), len(parts))])
            for m in M: boot[m].append(scores(s, m))
        B = {m: pd.DataFrame(v) for m, v in boot.items()}
        for m in M:
            r = dict(city=c, model=m, share_out=base, blocks=len(parts))
            for k, v in scores(d, m).items():
                lo, hi = B[m][k].quantile([.025, .975]); r |= {k: v, f"{k}_lo": lo, f"{k}_hi": hi}
            if m != "simple_guess":
                for k in ("pr_auc", "top10_hit", "brier"):
                    lo, hi = (B[m][k] - B["simple_guess"][k]).quantile([.025, .975]); r |= {f"{k}_minus_simple_lo": lo, f"{k}_minus_simple_hi": hi}
            out.append(r)
    o = pd.DataFrame(out); o.to_csv(PROC / "scores.csv", index=False); pd.set_option("display.width", 250)
    print(o[["city", "model", "share_out", "blocks", "top10_hit", "top10_hit_lo", "top10_hit_hi", "pr_auc", "pr_auc_lo", "pr_auc_hi", "roc_auc", "roc_auc_lo", "roc_auc_hi", "brier"]].round(2).to_string())
    print(o[o.model != "simple_guess"][["city", "model"] + [c for c in o if "minus" in c]].round(2).to_string())

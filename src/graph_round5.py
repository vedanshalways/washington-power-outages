"""B12: scores by area. B13: box maps for the December 20, 2026 storm, far from Seattle."""
import geopandas as gpd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
P = "data/processed/round5/"; k = pd.read_csv(P + "scores.csv"); u = k[k.scored]; A = u.groupby("area")[["tree_cover", "past_outages", "ai_forecast"]].mean(); n = u.groupby("area").size()
O = ["Pierce", "Thurston", "Kitsap", "Whatcom", "Skagit and Island"]; C = {"tree_cover": ("#c8c8c2", "Tree cover only"), "past_outages": ("#7b8ea8", "Past outages only"), "ai_forecast": ("#d95f0e", "AI, forecast only")}
f, ax = plt.subplots(figsize=(11, 5))
for i, (c, (col, lab)) in enumerate(C.items()):
    v = A.loc[O, c].values; b = ax.bar(np.arange(5) + (i - 1) * .27, v, .25, color=col, label=lab); ax.bar_label(b, [f"{x:.2f}" for x in v], fontsize=9, padding=2)
ax.axhline(.5, color="#333", lw=1, ls="--"); ax.text(4.44, .505, "coin flip", fontsize=9, ha="left", va="bottom"); ax.set_xlim(-.5, 4.85)
ax.set_xticks(range(5), [f"{a}\n({n[a]} storms)" for a in O]); ax.set_ylim(0, 1); ax.set_ylabel("Ranking score (1.00 = perfect)"); ax.set_title("Far from Seattle: the AI does well in Pierce and is near a coin flip up north"); ax.legend(frameon=False, ncol=3, loc="upper center"); ax.spines[["top", "right"]].set_visible(False)
f.tight_layout(); f.savefig("graphs/B12_far_scores.png", dpi=170); plt.close(f)
g = gpd.read_parquet(P + "squares.parquet")[["cell_id", "geometry"]]; o = pd.read_parquet(P + "predictions.parquet").query("night == '2026-12-20'"); t = pd.read_parquet(P + "table.parquet", columns=["cell_id", "storm", "lost_power"]).query("storm == '2026-12-20'")
d = g.merge(o, on="cell_id").merge(t, on="cell_id"); R = ["Pierce", "Thurston"]; f, ax = plt.subplots(2, 3, figsize=(12, 9)); GR, BL, RE, OK, FA = "#dfe2e5", "#2b6cb0", "#b2182b", "#2e8b57", "#f0a33a"; T = {}
for i, a in enumerate(R):
    x = d[d["area"] == a].copy(); y = x.lost_power.values; m = int(y.sum()); p = np.zeros(len(x), bool); p[np.argsort(-x.ai_forecast.values, kind="stable")[:m]] = True; hit, fa, miss = (p & y).sum(), (p & ~y).sum(), (~p & y).sum(); T[a] = (len(x), m, int(hit))
    for j, (c, s) in enumerate(((np.where(p, BL, GR), f"{m} boxes"), (np.where(y, RE, GR), f"{m} boxes"), (np.select([p & y, p & ~y, ~p & y], [OK, FA, RE], GR), f"{hit} right, {fa} false alarms, {miss} missed"))):
        x.plot(ax=ax[i, j], color=c, edgecolor="white", linewidth=.15); ax[i, j].set_xticks([]); ax[i, j].set_yticks([]); ax[i, j].set_xlabel(s); ax[i, j].set_ylabel(""); ax[i, j].spines[:].set_visible(False)
    ax[i, 0].set_ylabel({"Pierce": "Puyallup, Sumner, Orting", "Thurston": "Olympia, Lacey, Tumwater"}[a], fontweight="bold")
for j, s in enumerate(("1. What the AI predicted", "2. What really happened", "3. Did they match?")): ax[0, j].set_title(s, fontweight="bold")
H = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BL, RE, OK, FA, GR)]; f.legend(H, ["AI said: power will go out", "Lost power (panel 3: AI missed it)", "AI was right", "False alarm", "None of these"], ncol=5, frameon=False, loc="lower center", fontsize=9)
f.suptitle("December 20, 2026 storm, far from where the AI learned. Each box is 250 meters wide"); f.tight_layout(rect=(0, .03, 1, 1)); f.savefig("graphs/B13_far_boxes.png", dpi=150); print(T)

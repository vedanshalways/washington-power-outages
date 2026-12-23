"""B2 to B5: results."""
import geopandas as gpd
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from config import *
from phase2_grid import borders
from phase6_score import table
CC = {"Issaquah": "#257de0", "Sammamish": "#f47230", "Bellevue": "#00b894"}; CAP = []
S = pd.read_csv(PROC / "scores.csv"); D = pd.concat([table(c) for c in CITIES])
def finish(fig, name, title, sub, src, cap, ysub=.885):
    fig.suptitle(title, x=.05, y=.965, ha="left", fontsize=17, fontweight="bold"); fig.text(.05, ysub, sub, fontsize=12, color="#555", va="center")
    fig.text(.05, .02, src, fontsize=9, color="#666"); fig.savefig(GRAPHS / f"{name}.png", dpi=200); plt.close(fig); CAP.append(f"- `{name}.png`: {cap}")
SRC = "Outages: Puget Sound Energy map via pse-outages archive. One storm, Dec 20, 2026. Research project, not a safety tool."

g = gpd.read_parquet(PROC / "grid.parquet"); u = g.merge(D[["cell_id", "risk", "lost_power"]], on="cell_id"); b = borders()
fig = plt.figure(figsize=(14, 8)); E = list(range(0, 101, 10)); cm = plt.get_cmap("YlOrRd", 10)
for x, col, t in [(.02, "risk", "What the computer guessed"), (.46, "lost_power", "What really happened")]:
    ax = fig.add_axes([x, .08, .43, .72]); u.assign(v=u[col].astype(float) * 100).plot("v", ax=ax, cmap=cm, norm=BoundaryNorm(E, 10, clip=True), linewidth=0)
    g[~g.cell_id.isin(u.cell_id)].plot(ax=ax, color="#c3d3e6", linewidth=0); b.boundary.plot(ax=ax, color="#333", linewidth=1.1); ax.set_axis_off(); ax.set_title(t, fontsize=14, fontweight="bold")
    for r in b.itertuples():
        x0, y0, x1, y1 = r.geometry.bounds; fx, fy = {"Bellevue": (.45, .5), "Sammamish": (.5, .62), "Issaquah": (.42, .22)}[r.city]
        ax.text(x0+fx*(x1-x0), y0+fy*(y1-y0), f"{r.city}\n{u[u.city == r.city][col].mean()*100:.0f}%", ha="center", va="center", fontsize=11, fontweight="bold", bbox=dict(fc="white", ec="none", alpha=.85, pad=2))
fig.colorbar(plt.cm.ScalarMappable(BoundaryNorm(E, 10), cm), cax=fig.add_axes([.92, .2, .015, .45]), ticks=E, format="{x:.0f}%").set_label("Chance of losing power (right map: 0% or 100%)")
finish(fig, "B2_predicted_vs_actual", "The computer guessed too high in Bellevue and too low in Sammamish", "Numbers are the average guess (left) and the share of squares that really went out (right)", SRC, "Guessed risk beside the real outages, same color scale.")
u.drop(columns="geometry").to_csv(GRAPHS / "B2_predicted_vs_actual.csv", index=False)

N = {"simple_guess": "Simple guess\n(more trees)", "logistic": "Logistic\nregression", "xgboost": "XGBoost", "tabpfn": "TabPFN"}
fig, ax = plt.subplots(1, 3, figsize=(13, 6.5), sharey=True); fig.subplots_adjust(top=.76, bottom=.19, left=.07, right=.97)
for a, c in zip(ax, CITIES):
    s = S[S.city == c].set_index("model").loc[list(N)]; v = s.top10_hit * 100
    a.bar(range(4), v, color=["#9aa0a8"] + [CC[c]] * 3, width=.65)
    a.errorbar(range(4), v, yerr=[v - s.top10_hit_lo * 100, s.top10_hit_hi * 100 - v], fmt="none", ecolor="#333", capsize=4, lw=1.2)
    for i, q in enumerate(v): a.text(i - .3, 2, f"{q:.0f}%", ha="left", fontsize=11, fontweight="bold", color="white")
    base = s.share_out.iloc[0] * 100; a.axhline(base, color="#111", ls="--", lw=1.4); a.set_title(f"{c} (random picking: {base:.0f}%)", loc="left", fontsize=12, fontweight="bold")
    a.set_xticks(range(4), N.values(), fontsize=9); a.set_ylim(0, 104); a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("Of the 10% riskiest squares,\nshare that really lost power (%)")
finish(fig, "B4_model_vs_guess", "The AI beat the simple guess in Issaquah, but not across all three cities", "Taller is better. Dashed line: picking squares at random. Thin black lines: how much the score could wobble", SRC, "Top 10% test for all four models in each hidden city.")
S.to_csv(GRAPHS / "B4_model_vs_guess.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 7.5)); fig.subplots_adjust(top=.82, bottom=.13, left=.11, right=.95); K = []
ax.plot([0, 100], [0, 100], color="#888", ls="--", lw=1.2); ax.text(71, 75, "Perfect", color="#666", rotation=40)
for c in CITIES:
    d = D[D.city == c]; h = d.groupby(np.minimum((d.risk * 5).astype(int), 4)).agg(g=("risk", "mean"), r=("lost_power", "mean"), n=("risk", "size")); h = h[h.n >= 20]; K.append(h.assign(city=c))
    ax.plot(h.g * 100, h.r * 100, marker="o", ms=8, lw=2, color=CC[c], label=c)
ax.set(xlim=(0, 100), ylim=(0, 100), xlabel="Chance the computer gave (%)", ylabel="How often the power really went out (%)"); ax.legend(frameon=False, loc="lower right"); ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#eee")
finish(fig, "B5_calibration", "The computer's percentages can't be taken at face value", "Each dot is a group of at least 20 squares. On the dashed line, the percentages would be right", SRC, "Guessed chance against how often it happened.")
pd.concat(K).to_csv(GRAPHS / "B5_calibration.csv", index=False)

W = {"rain_3d_before_in": "Rain in the 3 days before", "fc_gust_max_mph": "Forecast wind gusts", "elev_max_ft": "Highest point", "fc_snow_in": "Forecast snow", "road_km_per_km2": "Roads", "addresses_per_km2": "Addresses", "fc_precip_in": "Forecast rain and melted snow", "elev_mean_ft": "Average height of land", "slope_mean_deg": "Steepness", "conifer_share": "Share of evergreens", "trees_100ft_per_km2": "Trees 100+ ft"}
h = pd.read_csv(PROC / "shap_clues.csv").pivot(index="clue", columns="city", values="mean_abs"); h["avg"] = h.mean(axis=1); h = h.sort_values("avg").tail(10)
fig, ax = plt.subplots(figsize=(10, 7)); fig.subplots_adjust(top=.82, bottom=.14, left=.3, right=.95)
ax.barh([W[k] for k in h.index], h.avg, color=["#257de0" if k.startswith(("fc_", "rain")) else "#9aa0a8" for k in h.index]); ax.spines[["top", "right"]].set_visible(False); ax.set_xlabel("How much the clue moved the guess (average SHAP value)")
finish(fig, "B3_top_clues", "The computer leaned on weather more than on trees", "Blue: weather. Gray: everything else. XGBoost, average of the three rounds", "Shows what the model used, not what caused the outages. Weather comes in 3 km blocks, so it can act like a label for the place.", "Which clues XGBoost leaned on most.")
h.to_csv(GRAPHS / "B3_top_clues.csv")
c = GRAPHS / "captions.md"; L = [l for l in c.read_text().splitlines() if l and not any(k.split(":")[0] == l.split(":")[0] for k in CAP)]; c.write_text("\n".join(sorted(L + CAP, key=lambda s: (s[3], int(s[4:].split("_")[0])))) + "\n")

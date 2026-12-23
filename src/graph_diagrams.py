"""Diagrams that explain how the project works. Real numbers unless the picture says 'made-up example'."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon
D = "graphs/diagrams/"; INK, GR, BL, OR, RE, GN, LB, LO, LG, LR = "#222", "#e4e6e8", "#2b6cb0", "#d95f0e", "#b2182b", "#2e8b57", "#dbe8f6", "#fde5d3", "#dcefe3", "#f8dcdc"
plt.rcParams.update({"font.size": 13, "text.color": INK})
def page(w, h, title, note=None):
    f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, w); a.set_ylim(0, h); a.axis("off"); f.subplots_adjust(0, 0, 1, 1); a.text(w / 2, h - .35, title, ha="center", va="center", fontsize=16, fontweight="bold")
    if note: a.text(w / 2, .22, note, ha="center", va="center", fontsize=11.5, color="#555")
    return f, a
def box(a, x, y, w, h, s, c=GR, fs=13, b=False, tc=INK): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.12", fc=c, ec="none")); a.text(x + w / 2, y + h / 2, s, ha="center", va="center", fontsize=fs, fontweight="bold" if b else "normal", color=tc, linespacing=1.35)
def arrow(a, p, q, c="#555", lw=2.2): a.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, mutation_scale=18, shrinkA=0, shrinkB=0))
def save(f, n): f.savefig(D + n + ".png", dpi=170); plt.close(f)
# 1 the whole project
f, a = page(10, 6.7, "The whole project in one picture")
for x, t, s in ((.3, "Old outage maps", "where power went\nout before"), (3.55, "Weather forecast", "wind, rain, snow,\ncold"), (6.8, "Land", "trees, hills,\nroads, homes")): box(a, x, 4.75, 2.9, 1.2, f"{t}\n{s}", LB, 12.5); arrow(a, (x + 1.45, 4.75), (x + 1.45, 4.3))
box(a, .3, 3.45, 9.4, .85, "One big table: a row for each square in each storm, a column for each clue", GR, 13, True); arrow(a, (5, 3.45), (5, 3.0))
box(a, .3, 2.15, 9.4, .85, "The AI studies 30 old storms and looks for patterns", LO, 13, True); arrow(a, (5, 2.15), (5, 1.7))
box(a, .3, .85, 4.5, .85, "It ranks squares in a new storm,\nriskiest to safest", LO, 12.5); arrow(a, (4.8, 1.27), (5.2, 1.27)); box(a, 5.2, .85, 4.5, .85, "We compare its ranking with\nwhat really happened", LG, 12.5); a.text(5, .4, "Guesses are saved before anyone looks at the score", ha="center", fontsize=12, color="#555"); save(f, "D1_whole_project")
# 2 storms over time
s = pd.read_csv("data/processed/round3/storms.csv"); s["d"] = pd.to_datetime(s.storm); f, a = plt.subplots(figsize=(10, 4.6)); g = np.where(s.hidden, 2, np.where(np.arange(len(s)) < 6, 0, 1)); assert (g == 0).sum() == 6 and (g == 1).sum() == 30 and (g == 2).sum() == 9
for k, c, l in ((0, "#9aa3ab", "6 storms: only used as outage history"), (1, BL, "30 storms: the AI studied these"), (2, OR, "9 storms: hidden for the test")): m = g == k; a.vlines(s.d[m], 0, s.peak[m] / 1000, color=c, lw=3); a.plot(s.d[m], s.peak[m] / 1000, "o", color=c, ms=7, label=l)
a.axvline(pd.Timestamp("2025-10-01"), color=INK, ls="--", lw=1.3); a.text(pd.Timestamp("2025-10-20"), 330, "nothing after this line\nwas used for studying", ha="left", fontsize=12); a.set_xlim(right=pd.Timestamp("2027-04-15")); a.set_ylim(0, 400); a.set_ylabel("Customers out at the peak\n(thousands, King County area)"); a.set_title("The 45 storms, and which ones the AI was allowed to study", fontsize=16, fontweight="bold", pad=12); a.legend(frameon=False, loc="upper left", fontsize=12); a.spines[["top", "right"]].set_visible(False); f.tight_layout(); save(f, "D2_storms")
# 3 who studied what
f, a = page(10, 5.6, "What the final AI studied, and what it was tested on"); a.text(4.95, 4.75, "Storms from 2021 to\nAugust 2025", ha="center", va="center", fontweight="bold"); a.text(8.15, 4.75, "Storms from October 2025\nto December 2026", ha="center", va="center", fontweight="bold")
for i, (n, l, r, c) in enumerate((("17 cities\nit studied", "STUDY", "Test: new storms,\nknown cities (round 3)", OR), ("4 hidden cities", "Outage history only", "Test: new storms,\nnew cities (round 3)", OR), ("7 more new cities", "Outage history only", "Test (round 4)", OR), ("18 cities far\nfrom Seattle", "Outage history only", "Test (round 5)", OR))):
    y = 3.4 - i * .97; a.text(1.7, y + .42, n, ha="center", va="center"); box(a, 3.4, y, 3.1, .85, l, BL if i == 0 else GR, 13, i == 0, "white" if i == 0 else INK); box(a, 6.6, y, 3.1, .85, r, LO, 12.5)
save(f, "D3_study_and_test")
# 4 marking squares
f, a = page(10, 4.4, "How a square gets marked", "Made-up example. The red area is an outage drawn on the power company's map."); from matplotlib.path import Path
for i, (P, x) in enumerate(((np.array([[-.3, -.3], [2.5, -.3], [2.5, .9], [1.3, 1.5], [.9, 2.5], [-.3, 2.5]]), 1.0), (np.array([[.75, -.3], [2.6, -.3], [2.6, 1.6], [1.5, 1.1]]), 6.8 - 2.9), (np.array([[3, 3], [3, 4], [4, 4]]), 6.8))):
    c = (np.arange(10) + .5) * .22; X, Y = np.meshgrid(c, c); I = Path(P).contains_points(np.c_[X.ravel(), Y.ravel()]).reshape(10, 10); share = I.mean()
    for r in range(10):
        for q in range(10): a.add_patch(Rectangle((x + q * .22, 1.35 + r * .22), .21, .21, fc=RE if I[r, q] else GR, ec="none"))
    a.text(x + 1.1, .98, f"{share:.0%} covered", ha="center", va="center"); a.text(x + 1.1, .62, "LOST POWER" if share >= .5 else "KEPT POWER", ha="center", va="center", fontweight="bold", color=RE if share >= .5 else GN)
save(f, "D4_marking")
# 5 only the past
f, a = page(10, 4.5, "The AI only gets to see the past", "Made-up example. Each bar is one outage in the same square."); a.annotate("", (9.6, .95), (.4, .95), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2)); a.text(9.5, .62, "time", ha="right", va="center"); a.add_patch(Rectangle((6.3, .95), 3.2, 2.75, fc="#fff1e6", ec="none")); a.plot([6.3, 6.3], [.95, 3.75], color=OR, lw=2.5, ls="--"); a.text(6.4, 3.5, "storm begins", color=OR, fontweight="bold", va="center")
for x, w, y, ok, t in ((.7, .9, 1.3, 1, "used"), (2.4, .6, 1.85, 1, "used"), (3.9, 1.1, 1.3, 1, "used"), (5.4, 1.8, 2.45, 0, "not used: still going\nwhen the storm began"), (7.4, 1.2, 1.5, 0, "not used: this is the answer")):
    a.add_patch(Rectangle((x, y), w, .3, fc=BL if ok else "#c9ccd0", ec="none")); a.text(x + w / 2, y + .5, t, ha="center" if ok else "center", va="center", fontsize=12, color=BL if ok else "#555") if ok or y < 2 else a.text(5.25, y + .15, t, ha="right", va="center", fontsize=12, color="#555")
save(f, "D5_only_past")
# 6 ranks
f, ax = plt.subplots(1, 2, figsize=(10, 4.7)); Z = {"Calm storm": [14, 18, 21, 25, 30], "Wild storm": [40, 46, 51, 58, 66]}
for q, (k, v) in zip(ax, Z.items()):
    b = q.bar(list("ABCDE"), v, color=[LB, LB, LB, LB, BL]); q.bar_label(b, [f"{x} mph\nrank {i+1}" for i, x in enumerate(v)], fontsize=11, padding=3); q.set_ylim(0, 85); q.set_title(k, fontsize=14); q.spines[["top", "right"]].set_visible(False); q.set_xlabel("Square")
ax[0].set_ylabel("Forecast gust (mph)"); f.suptitle("Why the AI uses ranks instead of raw numbers", fontsize=16, fontweight="bold"); f.text(.5, .02, "Made-up example. The gusts are very different, but square E is the riskiest spot in both storms.", ha="center", fontsize=11.5, color="#555"); f.tight_layout(rect=(0, .05, 1, 1)); save(f, "D6_ranks")
# 7 the two models
f, a = page(10, 6.2, "How the two models think", "Simplified made-up examples. The real ones use 37 and 55 clues."); a.text(2.4, 5.3, "Logistic regression:\na points system", ha="center", va="center", fontweight="bold", fontsize=14); a.text(7.4, 5.3, "XGBoost:\n200 small question trees", ha="center", va="center", fontweight="bold", fontsize=14); a.plot([4.75, 4.75], [.6, 5.6], color="#ccc", lw=1.2)
for i, (t, p) in enumerate((("Lost power often before", "+3"), ("Out in past storms", "+2"), ("Strong gusts forecast", "+1"), ("Quiet for years", "-2"))): y = 4.05 - i * .68; box(a, .3, y, 3.2, .55, t, GR, 12); box(a, 3.6, y, .8, .55, p, LR if p[0] == "+" else LG, 13, True)
box(a, .3, .95, 4.1, .75, "Add the points: 4\nMore points = more risk", LO, 12.5, True)
box(a, 6.0, 4.15, 2.8, .65, "Lost power often before?", LB, 12); arrow(a, (6.7, 4.15), (6.0, 3.6)); arrow(a, (8.1, 4.15), (8.8, 3.6)); a.text(6.05, 3.92, "yes", ha="center", fontsize=12); a.text(8.8, 3.92, "no", ha="center", fontsize=12)
box(a, 5.0, 2.95, 2.1, .65, "Strong gusts?", LB, 12); box(a, 7.7, 2.95, 2.1, .65, "Heavy snow?", LB, 12)
for x, c, t in ((5.0, LR, "high"), (6.1, LO, "medium"), (7.7, LO, "medium"), (8.8, LG, "low")): a.text(x + (.28 if x in (5.0, 7.7) else .72), 2.7, "yes" if x in (5.0, 7.7) else "no", ha="center", va="center", fontsize=11.5); arrow(a, (x + .5, 2.95), (x + .5, 2.45)); box(a, x, 1.9, 1.0, .55, t, c, 11.5)
box(a, 5.0, .95, 4.8, .75, "Each new tree fixes some mistakes\nof the trees before it", LO, 12.5, True); save(f, "D7_two_models")
# 8 the vote, real squares
o = pd.read_csv("data/processed/round4/example_votes.csv").set_index("cell_id"); E = [("Renton_2243_21054", "Square 1", "AI was right"), ("Renton_2264_21035", "Square 2", "false alarm"), ("Renton_2241_21039", "Square 3", "AI missed it"), ("Renton_2245_21034", "Square 4", "AI was right")]
f, a = plt.subplots(figsize=(10, 5.2))
for i, (c, n, v) in enumerate(E):
    r = o.loc[c]; x = 0
    for k, col, tc in (("vote_points", BL, "white"), ("vote_trees", OR, "white"), ("vote_past", "#7b8ea8", "white")):
        z = 100 * r[k]; a.barh(-i, z, left=x, color=col, height=.55, edgecolor="white"); x += z
        if z > 12: a.text(x - z / 2, -i, f"{z:.0f}", ha="center", va="center", color=tc, fontweight="bold")
    a.text(x + 5, -i, f"total {x:.0f}: place {int(r.place):,} of 1,403\n{'lost power' if r.lost_power else 'kept power'} ({v})", va="center", fontsize=12, color=GN if "right" in v else RE)
a.set_yticks([-i for i in range(4)], [e[1] for e in E]); a.set_xlim(0, 430); a.set_ylim(-3.5, .5); a.spines[:].set_visible(False); a.set_xticks([]); a.tick_params(length=0); a.legend([Rectangle((0, 0), 1, 1, color=c) for c in (BL, OR, "#7b8ea8")], ["Points system", "Question trees", "Past outages"], frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 0), fontsize=12); a.set_title("Three judges vote on four real Renton squares", fontsize=16, fontweight="bold", pad=12); f.tight_layout(); save(f, "D8_vote")
# 9 the score
f, a = page(10, 4.6, "What a score of 0.70 means", "Pick a square that lost power and one that didn't. Did the AI give the first one more risk?")
for i in range(10): ok = i < 7; x = .55 + i * .92; box(a, x, 2.55, .65, .65, "", RE); box(a, x, 1.75, .65, .65, "", "#c9ccd0"); a.text(x + .325, 1.35, "right" if ok else "wrong", ha="center", va="center", fontsize=11.5, color=GN if ok else RE, fontweight="bold")
a.text(.55, 3.45, "red = lost power", color=RE, fontsize=12); a.text(2.75, 3.45, "gray = kept power", color="#666", fontsize=12); a.text(5, .82, "7 of 10 pairs in the right order = 0.70     A coin flip gets about 5 of 10 = 0.50", ha="center", va="center", fontweight="bold"); save(f, "D9_score")
# 10 the rounds
f, a = page(10, 6.4, "Five rounds, each asking a new question"); R = (("1", "Can 2 cities teach it about a third?", "Beat tree counting in 1 of 3 cities", LR), ("2", "Do 10 cities teach it more?", "Big lead, but just missed our pass mark", LO), ("3", "Does it work on new storms?", "Tied with past outages", LO), ("4", "Does it work in 7 new cities?", "Small win over past outages", LG), ("5", "Does it work far from Seattle?", "Tied, with a lower score", LO))
a.text(3.15, 5.5, "Question", ha="center", fontweight="bold"); a.text(7.6, 5.5, "What happened", ha="center", fontweight="bold")
for i, (n, q, r, c) in enumerate(R):
    y = 4.4 - i * .98; a.add_patch(Circle((.6, y + .4), .33, fc=BL)); a.text(.6, y + .4, n, ha="center", va="center", color="white", fontweight="bold"); box(a, 1.15, y, 4.0, .8, q, GR, 12.5); arrow(a, (5.15, y + .4), (5.55, y + .4)); box(a, 5.55, y, 4.15, .8, r, c, 12.5)
save(f, "D10_rounds")

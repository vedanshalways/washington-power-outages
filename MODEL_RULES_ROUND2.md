# Round 2 rules (written before any round 2 data was downloaded)

**Why a round 2:** round 1 was scored and the AI beat the simple guess in only one city of three. Round 2 is an attempt to improve it, made after seeing those scores. Round 1 results stay as they are.

- **More cities:** 11 nearby cities that buy power from PSE and are on the county tree map. Left out: Seattle-side cities with another power company in part of town, North Bend (same reason), and far south cities (size of download).
- **Fresh hidden cities:** Bothell, Maple Valley, Redmond, Woodinville. Picked by random draw (seed 2026). Their outage answers are not looked at until the predictions are saved.
- **Training cities:** Issaquah, Sammamish, Bellevue and the other 7.
- **Answer, squares and outage source:** same as round 1.
- **New clues:** averages of trees, tall trees, roads and height over the squares within about 1 km, because the broken line can be outside the square. Also how high a square sits compared with its surroundings.
- **Choosing the model:** hide each training city in turn (10 turns), instead of small blocks. This copies the real job: a city never seen before.
- **Choices compared:** logistic regression, XGBoost, TabPFN v2, each with all clues and with no weather clues. Pick the highest average ROC-AUC inside each city (how well it ranks squares within a city).
- **Percentages:** adjusted using only the hidden-turn guesses from training cities.
- **Test:** one time, on the fresh cities. Main score: average ROC-AUC across the 4 cities, against the simple guess (tree count) and against 0.50 (coin flip). Also top 10% hits, PR-AUC and Brier, per city.
- **It counts as better only if** it beats the simple guess on the main score and the 95% range of the difference stays above zero.
- The result is reported even if it is worse. No second try on these 4 cities.
- **Known limit:** the round 1 outage map showed some shapes crossing the edges of neighboring cities.

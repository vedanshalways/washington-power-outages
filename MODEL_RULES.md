# Training rules (written before any model was trained)

- **Answer:** `lost_power` = outage shapes covered at least half of the square at any time, Dec 20 noon to Dec 23, 1:10 AM.
- **Squares:** only `usable` ones (has trees, at least 10% of a full square).
- **Rounds:** hide one city, train on the other two. Three rounds.
- **Tuning:** inside the two training cities only, 5 folds of 2 km blocks kept together. Score: average log loss (lower is better).
- **Models:** simple guess (tree count only), logistic regression, XGBoost (depth 2 to 4), TabPFN v2 (no tuning).
- **Winner per round:** XGBoost or TabPFN, whichever has the lower log loss in those training-city folds.
- **Clues left out:** `osm_power_km` (map only covers Bellevue's small lines) and `ndvi_mean` (Bellevue's average differs from the other two in a way that may come from the survey, so it could just reveal the city).
- **Known limits:** the outage map of all three cities was drawn and looked at before training, but no score on a hidden city was. Big outages cover areas larger than a 2 km block, so tuning scores may look better than they should.
- TabPFN v2 is used because newer versions need an account and license acceptance. Built with PriorLabs-TabPFN.

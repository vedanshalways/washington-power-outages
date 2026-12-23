# Round 3 rules (written before any old storm's outage locations were mapped)

**Question:** when the next storm comes, which 250 m squares lose power?

- **Storms:** every time over 8,000 PSE customers in the King County area were out at once, March 2021 to December 2026 (data/processed/round3/storms.csv). Chosen from county-wide totals only.
- **Answer:** outage shapes that first appeared during the storm covered at least half of the square. Planned outages are left out.
- **Hidden storms:** every storm from October 2025 on.
- **Hidden cities:** Auburn, Duvall, Enumclaw, Kent (random draw, seed 2027). Hidden for every storm. The other 17 cities can be used for training.
- **Past-outage clues** may only use outages that ended or were seen before that storm began. This is fair: PSE's map is public, so anyone would have it before the next storm.
- **Weather** for old storms is HRRR model data from close to storm time, not a day-ahead forecast. So the model is compared with and without weather, and a result that uses it is called "with storm weather".
- **Practice:** train on older storms, guess the next group of storms, within training cities and years only. Cities are also held out in turn. All model choices are made here.
- **Score per storm:** ROC-AUC over all squares (0.50 is a coin flip), then averaged over storms. Also PR-AUC, top 10% hits and Brier. Storms where under 1% of the scored squares went out are left out of the average.
- **Two simple guesses to beat:** tree count, and "squares that lost power most often before".
- **Tests, each run one time:** (1) hidden storms in hidden cities, the main one; (2) hidden storms in training cities.
- **A win** means beating both simple guesses in test 1, with the 95% range of each lead above zero (resampling storms and 2 km blocks).
- **Already seen:** the December 20, 2026 storm in 14 cities, from rounds 1 and 2. Results are shown with and without that storm.
- The result is reported even if it is worse.

## Locked choices (added after practice, before any hidden score)

- **Main AI:** logistic regression on past-outage clues and storm weather, ranked inside each storm (practice ROC-AUC 0.666; best simple guess 0.636). It uses weather recorded close to storm time, so it answers "given this weather, where does the power go out?"
- **Forecast-only AI:** average rank of the same model on real pre-storm NOAA forecasts, a small XGBoost, and the past-outage count (practice 0.647).
- **Simple guess 2** is the number of past outages per year, because it did better in practice than the number of past storms (0.636 against 0.613). Using the stronger one makes the test harder.
- **Tried and not chosen:** XGBoost of several depths, XGBoost ranking, CatBoost, extra-trees forest, small neural network, TabPFN v2, 235 ordinary outage days as extra examples, likely-shared-line clues, tree and land clues.
- About 100 versions were compared on 17 practice storms, so the practice scores are probably a little too good.
- Percentages are set using practice guesses only.

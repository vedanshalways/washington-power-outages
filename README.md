# Predicting where storms cut the power near Seattle

Can we tell which neighborhoods will lose power before a storm? We split 46 cities into 250 m squares, trained on older storms, and tested on later storms in cities the AI never trained on.

![What the AI predicted and what really happened on December 20, 2026](graphs/B11_box_map.png)

**[Read the full paper (PDF, 30 pages)](Washington_Project_Research_Paper.pdf)**

## Result

Ranking score (ROC-AUC): 0.50 is a coin flip, 1.00 is perfect.

| Method | Round 3: 4 hidden cities | Round 4: 7 new cities | Round 5: 18 cities far from Seattle |
|---|---|---|---|
| Trees | 0.52 | 0.55 | 0.53 |
| Past outages only | 0.72 | 0.65 | 0.61 |
| **AI, forecast only** | **0.73** | **0.70** | **0.61** |

Past outages are the best single clue. The AI tied with them in round 3, beat them slightly in round 4 and tied again in round 5. Two of the AI's clues used weather from close to storm time by mistake. Removing them moved the scores by 0.01 or less and changed no win or tie (see RESULTS.md). It cannot tell how big a storm will be. All scores, losses and limits are in [RESULTS.md](RESULTS.md).

**This is a research project, not a safety tool.** It can't say that any tree, power line or home is safe.

## What is here

- `MODEL_RULES*.md`: the rules for each round, saved before scoring
- `src/`: all the code
- `data/processed/`: clues, saved guesses and scores for each square
- `graphs/`: every map and chart
- `tests/`: checks that hidden cities and storms never enter training

Raw downloads, the outage shapes and the largest table are left out. The outage shapes belong to Puget Sound Energy and come from the public [pse-outages archive](https://github.com/richardsondev/pse-outages). Tests that need the missing files won't run without them.

## Setup

Python 3.14: `pip install -r requirements.txt`. Run scripts from the main folder. Set the environment variable `WP_ROUND` to `2`, `3` or `4` to make the `phase` scripts use that round's cities.

| Round | Main scripts |
|---|---|
| 1 | `phase1_*.py`, `phase2_*.py`, `phase3_*.py`, `phase5_train.py`, `phase6_score.py` |
| 2 | `round2.py` |
| 3 | `r3_storms.py`, `r3_events.py`, `r3_shapes.py`, `r3_weather.py`, `r3_hrrr.py`, `r3_static.py`, `r3_table.py`, `r3_practice*.py`, `r3_final.py` |
| 4 | `r4_new_cities.py`, `r4_equal_picks.py`, `r4_example_votes.py` |
| 5 | `r5_download.py`, `r5_far.py` |
| Check after scoring | `check_forecast_only.py` |

There is no single command that rebuilds everything.

## Credits

Outages: Puget Sound Energy, through the pse-outages archive. Trees, addresses and borders: King County. Elevation: USGS 3DEP. City borders outside King County: U.S. Census Bureau. Tree cover outside King County: NLCD (MRLC). Roads: OpenStreetMap contributors. Forecasts: NOAA HRRR. Weather near storm time: Open-Meteo.com (CC BY 4.0). TabPFN v2: Built with PriorLabs-TabPFN. Claude helped with research, writing and code.

# Results

**Best finding: squares that lost power often before tend to lose it again. An AI that added weather forecasts to that history did about the same as the history alone in round 3, and a little better in seven new cities in round 4.**

## A mistake found after scoring

Two of the forecast-only AI's 25 past-outage clues (`h_storm_share_similar` and its 1 km version) picked similar old storms using weather recorded close to storm time. That broke our rule that this AI only uses facts known before the storm. Retrained without them, same settings (`src/check_forecast_only.py`):

| Test | Past outages | AI as first scored | AI without the two clues |
|---|---|---|---|
| Round 3, hidden cities | 0.72 | 0.73 | 0.74 |
| Round 3, training cities | 0.66 | 0.66 | 0.67 |
| Round 4 | 0.65 | 0.70 | 0.69 (lead over past outages 0.01 to 0.09) |
| Round 5 | 0.61 | 0.61 | 0.60 |

No win or tie changed. On December 20 in the round 4 cities, 264 of 482 picks were right instead of 272. The scores below are the first ones, because those guesses were saved before grading. This check was made after the answers were known.

## Round 5: far from Seattle (the same AI, not retuned)

18 cities in 5 areas outside King County, 8,381 squares, the same 9 storms. Average ranking score over the 5 areas:

| Method | Score |
|---|---|
| Tree cover | 0.53 |
| Past outages | 0.61 |
| **AI, forecast only** | **0.61 (range 0.54 to 0.67)** |

- **Not a win by our rule.** It beat tree cover by 0.08 (0.01 to 0.14) and tied with past outages (-0.04 to 0.03).
- **By area (AI / past outages):** Pierce 0.70 / 0.66, Thurston 0.65 / 0.67, Kitsap 0.63 / 0.68, Whatcom 0.55 / 0.55, Skagit and Island 0.49 / 0.50.
- Tree and address clues were blank there, storms were picked from King County totals, and Whatcom had only 3 storms to score.
- Utah, Idaho, Wyoming and Northern California were left out: those archives give a dot per outage, not the area that went dark.

## Round 4: the finished AI on seven brand-new cities
The round 3 forecast-only AI, not retuned, on Renton, Medina, Clyde Hill, Yarrow Point, Hunts Point, Algona and Pacific. Rules (`MODEL_RULES_ROUND4.md`) and guesses were saved before scoring. Average ranking score over the 7 storms large enough to score:

| Method | Score |
|---|---|
| Tree count only | 0.55 |
| Past outages only | 0.65 |
| AI, forecast only | **0.70** (range 0.62 to 0.78) |

- The AI beat both simple guesses: +0.05 over past outages (range +0.02 to +0.09) and more over tree count (range +0.05 to +0.22).
- Top 10% test: 27% lost power for the AI, 23% for past outages, 12% for tree count, 13% at random.
- December 20, 2026: 0.76. In Renton, 82 of the AI's 107 riskiest squares lost power (77%; 39% of all Renton squares did).
- Equal picks (each method picks as many squares as really went out; `src/r4_equal_picks.py`): on December 20 the AI got 272 of 482 right (56%), past outages 249 (52%), tree count 161 (33%), random about 166 (34%). Average of 7 storms: 25%, 21%, 12%, 13%. This comparison was added after the scores were seen.
- **It cannot tell how big a storm will be.** It expected about 113 Renton squares out on December 20, and 422 went out.
- **Limits:** the cities are new, but these storms had already been scored in other cities, and this AI was chosen partly because it did best there. Three quarters of the squares are in Renton. A small part of Renton may use Seattle City Light, whose outages would not show here.
- City by city numbers: `data/processed/round4/city_tables.csv`.

## Round 3: 45 storms, 21 cities
Rounds 1 and 2 (below) studied one storm. The public outage archive goes back to March 2021, so round 3 learned from older storms and was tested one time on 9 storms from October 2025 on. Four cities (Auburn, Duvall, Enumclaw, Kent) were never used for learning. Rules (`MODEL_RULES_ROUND3.md`) and guesses were saved before scoring.

Ranking score (ROC-AUC): 0.50 is a coin flip, 1.00 is perfect. Average over the 8 storms in each test that were large enough to score.

| Method | Cities never studied | Cities studied |
|---|---|---|
| Tree count only | 0.52 | 0.52 |
| Past outages only | 0.72 | 0.66 |
| AI, main (past outages and storm weather) | 0.67 | 0.62 |
| AI, forecast only (past outages and pre-storm forecast) | **0.73** (range 0.65 to 0.80) | **0.66** (0.60 to 0.72) |

- **Our main AI did not win.** It was picked as main because it was best in practice, then scored below past outages alone in both tests. Its lead over tree count was clear only in cities it never studied.
- **The forecast-only AI beat tree count clearly** in both tests (+0.21, range +0.12 to +0.32, in new cities). It did not clearly beat past outages (+0.01, range -0.02 to +0.05).
- **Top 10% test, new cities:** of the squares each method called riskiest, 24% lost power for the forecast-only AI, 21% for past outages and 12% for tree count. Picking at random gives 13%.
- **The December 20, 2026 snowstorm was hard to call** in the new cities: 0.60 for the forecast-only AI and 0.55 for past outages.
- **By our rule this is not a win**, because a win needed a clear lead over both simple guesses.
- About 100 versions were compared in practice (linear, XGBoost, CatBoost, forest, neural network, TabPFN and blends). More complicated models did worse.

**Round 2 and round 3 answer different questions.** Round 2 learned from other cities in the same storm, so it fills in a map of a storm that already happened. Round 3 guesses a new storm, which is harder. The scores should not be compared directly.

**Extra limits:** the main AI uses weather recorded close to storm time. The forecast-only AI uses NOAA forecasts made before each storm window opened. The archive's outage areas are approximate, and small storms are partly chance.

# Round 2

**The improved AI beat the simple guess in all four cities it had never seen. Its lead on our main score was large, but narrowly missed the pass mark we set beforehand.**

Round 1 (below) worked in only one city of three. So we trained on 10 cities instead of 2, added clues about the area around each square, and tested once on 4 fresh cities picked by random draw. The rules (`MODEL_RULES_ROUND2.md`) and the guesses were saved before scoring. The winner in practice was XGBoost without weather clues.

**Of the 10% of squares each method called riskiest, how many really lost power?**

| Hidden city | Random picking | Simple guess | AI | Ranking score (ROC-AUC): simple | AI |
|---|---|---|---|---|---|
| Bothell | 42% | 62% | **97%** | 0.67 | 0.85 |
| Maple Valley | 12% | 14% | **62%** | 0.50 | 0.91 |
| Redmond | 24% | 18% | **65%** | 0.53 | 0.66 |
| Woodinville | 54% | 26% | 33% | 0.47 | 0.58 |
| Average | 33% | 30% | **64%** | 0.54 | 0.75 |

For the ranking score, 0.50 is a coin flip and 1.00 is perfect.

- **Pass mark:** the AI's lead on the average ranking score was +0.21, with a 95% range of -0.004 to +0.27. We had said the range must stay above zero, so by our own rule this is not a confirmed win. The leads on the other three scores had ranges that favored the AI: top 10% (+0.13 to +0.49), PR-AUC (+0.10 to +0.34) and Brier (-0.09 to -0.05, lower is better).
- **Weak spot:** in Woodinville, the squares the AI called riskiest lost power less often than random picking.
- **Percentages:** closer than round 1, still off. Average guess against reality: Bothell 47% and 42%, Maple Valley 22% and 12%, Redmond 37% and 24%, Woodinville 57% and 54%.
- **Check made after scoring:** some hidden cities touch training cities, so one outage can cross the border. Using only squares more than 2 km from any training city, the ranking score was Bothell 0.89, Maple Valley 0.97, Redmond 0.57, Woodinville 0.48. So Redmond and Woodinville are weak away from the border.
- It is still one storm.

# Round 1

**Did the AI beat the simple guess "more trees means more outages"? In Issaquah, yes. Across all three cities, no.**

## What we asked
Can trees, land, homes, roads and the forecast tell us which neighborhoods lose power in a heavy wet snowstorm?

## What we did
We split Issaquah, Sammamish and Bellevue into 250 m squares (3,002 usable). A model learned from two cities, then guessed the third without seeing its answers. We did this three times. The rules (`MODEL_RULES.md`) and the guesses were saved before scoring.

## Scores
**Top 10% test:** of the 10% of squares each method called riskiest, how many really lost power?

| Hidden city | Random picking | Simple guess | Logistic regression | XGBoost | TabPFN | Chosen AI |
|---|---|---|---|---|---|---|
| Issaquah | 57% | 36% | 21% | 83% | 72% | **83%** (XGBoost) |
| Sammamish | 90% | 99% | 68% | 84% | 77% | **77%** (TabPFN) |
| Bellevue | 37% | 44% | 30% | 37% | 56% | **37%** (XGBoost) |

| Hidden city | PR-AUC, chosen AI (higher is better) | PR-AUC, simple guess | Brier, chosen AI (lower is better) | Brier, simple guess |
|---|---|---|---|---|
| Issaquah | 0.73 (range 0.54 to 0.91) | 0.51 (0.31 to 0.71) | 0.25 | 0.27 |
| Sammamish | 0.85 (0.69 to 0.98) | 0.95 (0.89 to 0.99) | 0.22 | 0.30 |
| Bellevue | 0.38 (0.27 to 0.53) | 0.43 (0.32 to 0.56) | 0.55 | 0.39 |

- **Issaquah:** the AI ranked squares better than the simple guess, by more than chance alone would explain in our resampling.
- **Sammamish:** the AI ranked squares worse than the simple guess. Its percentages were closer, but still far too low.
- **Bellevue:** the AI was no better than picking at random. TabPFN did better on the top 10% test (56%), but it wasn't the model we chose beforehand, and its range is wide (24% to 80%).
- **Percentages:** not reliable. Average guess against reality: Bellevue 89% and 37%, Sammamish 58% and 90%, Issaquah 67% and 57%.

## Likely reasons (not proven)
- One broken line can darken hundreds of squares, sometimes far from the tree that fell. We had no map of how the lines connect.
- The three cities were hit very differently, so two of them were a poor guide to the third.
- The model leaned most on weather, which comes in blocks about 3 km wide. It may have learned "this place" and not "this kind of place."

## What we can't claim
- One storm, so we can't say it works for the next one.
- Outage areas are PSE's and approximate. Some homes inside may have kept power.
- "Out" means at least half the square was covered at some point. That cutoff was our choice.
- The tree map is from 2021, and evergreen or not is an estimate.
- The model finds patterns. It doesn't prove causes.
- We had already seen the real outage map before training, but not any score on a hidden city.
- Nobody should use this to decide whether a tree or power line is safe.

## Sources
Outages: Puget Sound Energy, saved by the public pse-outages archive (github.com/richardsondev/pse-outages). Trees, addresses and borders: King County. Elevation: USGS 3DEP. Roads: OpenStreetMap contributors. Forecast: NOAA HRRR, from NOAA's public archive and through Open-Meteo.com (CC BY 4.0). Models: XGBoost, CatBoost, PyTorch, scikit-learn, SHAP, and TabPFN v2 (Built with PriorLabs-TabPFN). Claude helped with research, writing and code.

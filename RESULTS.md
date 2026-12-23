# Results

**Round 2, the improved AI, beat the simple guess in all four cities it had never seen. Its lead on our main score was large, but narrowly missed the pass mark we set beforehand.**

## Round 2 (after seeing round 1's scores)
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
Outages: Puget Sound Energy, saved by the public pse-outages archive (github.com/richardsondev/pse-outages). Trees, addresses and borders: King County. Elevation: USGS 3DEP. Roads: OpenStreetMap contributors. Forecast: NOAA HRRR through Open-Meteo.com (CC BY 4.0). Models: XGBoost, scikit-learn, SHAP, and TabPFN v2 (Built with PriorLabs-TabPFN). Claude helped with research, writing and code.

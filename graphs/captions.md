- `A9_tall_tree_map.png`: Trees 100 ft or taller per square km. Issaquah averages about 3,800, Sammamish 2,400 and Bellevue 1,800 (city areas include some lake). Shows trees, not outages.
- `A10_slope_map.png`: Average steepness of each square.
- `A11_snow_model_vs_measured.png`: Forecast made before the storm against snow people reported.
- `A12_homes_and_roads_map.png`: Addresses (homes, businesses and other sites) and road length in each square.
- `A13_raw_outage_map.png`: Squares at least half covered by a PSE outage shape at any time from Dec 20 noon to Dec 23, 1:10 AM. Sammamish 90%, Issaquah 57%, Bellevue 37%.
- `B1_risk_map.png`: Guessed chance of losing power, each city predicted by a model trained on the other two. Made before scoring.
- `B2_predicted_vs_actual.png`: Guessed risk beside the real outages, same color scale.
- `B3_top_clues.png`: Which clues XGBoost leaned on most.
- `B4_model_vs_guess.png`: Top 10% test for all four models in each hidden city.
- `B5_calibration.png`: Guessed chance against how often it happened.

- **B6:** Round 2 guess against what happened in four hidden cities.
- **B7:** Round 2 top 10% test: random picking, simple guess and AI.
- **B8:** Round 3 average ranking score on hidden storms, by method.
- **B9:** December 20, 2026 storm in four cities never studied: AI ranking (forecast only) and what happened.
- **B10:** Renton, December 20, 2026: AI risk ranking (forecast only) and what happened. Renton was never used for training.
- **B11:** December 20, 2026 in seven cities never used for training: boxes the AI pointed to, boxes that lost power, and where they match. The AI was given the same number of boxes as really lost power (482).

- **B12_far_scores.png:** Round 5 ranking scores in five areas far from Seattle.
- **B13_far_boxes.png:** December 20, 2026 in Pierce and Thurston: predicted, real, and whether they matched.

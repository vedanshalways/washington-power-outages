# Round 4 rules: the finished AI on brand-new cities (written before any of their data was downloaded or any answer was looked at)

- **Cities:** Renton, Medina, Clyde Hill, Yarrow Point, Hunts Point, Algona, Pacific. These are the cities left on the county map that mainly get power from PSE. Left out: Seattle, Shoreline, Lake Forest Park, Burien, Normandy Park, SeaTac and Tukwila (Seattle City Light in all or part), North Bend and Milton (another power company in all or part), Skykomish (outside the forecast area), Beaux Arts (too tiny).
- **Known problem:** a small part of Renton may use Seattle City Light. Outages there would not show on PSE's map and would be counted as "kept power".
- **Model:** the round 3 forecast-only AI, chosen because it did best in the round 3 hidden test. Same clues, settings and training rows. Nothing is retuned. Tree count and past outages are the simple guesses.
- **Storms:** the same 9 storms from October 2025 on. The storms were already scored in other cities, so only the cities are new.
- **Tables:** squares that really lost power, and squares the AI expected to lose power (its percentages added up), by city, for December 20, 2026 and as the average of all 9 storms. The four round 3 hidden cities are shown too, marked as already scored.
- **The AI ranks squares. It does not know how big a storm will be,** so its totals are expected to be wrong for unusually big or small storms.
- **Score:** ROC-AUC over all new-city squares per storm, averaged over storms with at least 1% of squares out. Run one time and reported even if it is bad.

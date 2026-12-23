# Round 5 rules: the same AI far from Seattle (written before any of these places' outages were mapped)

- **Question:** does the finished AI still work outside the area it learned from?
- **Places:** PSE cities outside King County, in 5 areas. Whatcom (Bellingham, Ferndale, Lynden), Skagit and Island (Mount Vernon, Burlington, Sedro-Woolley, Anacortes, Oak Harbor), Kitsap (Bremerton, Port Orchard, Poulsbo, Bainbridge Island), Thurston (Olympia, Lacey, Tumwater), Pierce (Puyallup, Sumner, Orting).
- **Looked at and left out:** Utah, Idaho and Wyoming (Rocky Mountain Power archive) and Northern California (PG&E archive). Those give one dot per outage, not the area that went dark, so squares cannot be marked out or not out without making something up.
- **Model:** the round 3 forecast-only AI. Same training rows and settings. Nothing is retuned.
- **Missing clues:** King County's tree and address maps stop at the county line. Clues built from them are left blank, which the model reads as "average". Past outages, forecast, roads and hills are used as before.
- **Storm type for the "similar storms" clue** uses King County's weather for the same storm.
- **Storms:** the same 45 storms, chosen from King County totals. Guesses are made for the 9 from October 2025 on.
- **Squares:** 250 m, inside city limits, at least 10% of full size, with some road (keeps out open water).
- **Ranking** is done inside each area, because that is the size of area the AI learned in.
- **Simple guesses:** past outages per year, and tree cover (national NLCD tree canopy map, in place of the county tree count).
- **Main score:** ROC-AUC for each area and storm with at least 1% of squares out, averaged inside each area, then over the 5 areas. Range: resampling storms, and 2 km blocks inside them.
- **A win** means a clear lead (whole 95% range above zero) over both simple guesses. Run one time, reported either way.
- **Not new storms:** these storms were already scored near Seattle. Only the places are new.

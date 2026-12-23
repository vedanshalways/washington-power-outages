import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, GRAPHS = ROOT / "data/raw", ROOT / "data/processed", ROOT / "graphs"
OUTAGE_REPO = RAW / "pse_outages.git"
CELL_M = 250          # square size in meters (try 500 too)
CRS = 32610           # meters
CITIES = ["Issaquah", "Sammamish", "Bellevue"]
# Round 2: more cities. Which ones stay hidden was a random draw (seed 2026), saved before any of their data was downloaded.
MORE_CITIES = ["Black Diamond", "Bothell", "Covington", "Kenmore", "Kirkland", "Maple Valley", "Mercer Island",
               "Newcastle", "Redmond", "Snoqualmie", "Woodinville"]
import random as _r
FRESH_TEST = sorted(_r.Random(2026).sample(MORE_CITIES, 4))
# Round 3: seven more PSE cities. Four are hidden for every storm (random draw, seed 2027).
SOUTH_CITIES = ["Auburn", "Carnation", "Des Moines", "Duvall", "Enumclaw", "Federal Way", "Kent"]
HIDDEN3 = sorted(_r.Random(2027).sample(SOUTH_CITIES, 4))
FIRST_HIDDEN_STORM = "2025-10-01"          # every storm from here on is hidden
# Round 4: the last PSE cities on the county map. Never used for training, only to test the finished AI.
NEW_CITIES = ["Algona", "Clyde Hill", "Hunts Point", "Medina", "Pacific", "Renton", "Yarrow Point"]
if os.environ.get("WP_ROUND") == "4":
    CITIES, RAW, PROC = NEW_CITIES, RAW / "round4", PROC / "round4"
if os.environ.get("WP_ROUND") == "3":
    CITIES, RAW, PROC = SOUTH_CITIES, RAW / "round3", PROC / "round3"
if os.environ.get("WP_ROUND") == "2":      # same scripts, new cities, separate folders
    CITIES, RAW, PROC = MORE_CITIES, RAW / "round2", PROC / "round2"
SERVICES = "https://services.arcgis.com/Ej0PsM5Aw677QF1W/ArcGIS/rest/services"
BORDERS_URL = f"{SERVICES}/King_County_WFL1/FeatureServer/0"
TREES_URL = f"{SERVICES}/Tree_Canopy_2021_Tree_Points__forrealthistime/FeatureServer"

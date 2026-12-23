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
if os.environ.get("WP_ROUND") == "2":      # same scripts, new cities, separate folders
    CITIES, RAW, PROC = MORE_CITIES, RAW / "round2", PROC / "round2"
SERVICES = "https://services.arcgis.com/Ej0PsM5Aw677QF1W/ArcGIS/rest/services"
BORDERS_URL = f"{SERVICES}/King_County_WFL1/FeatureServer/0"
TREES_URL = f"{SERVICES}/Tree_Canopy_2021_Tree_Points__forrealthistime/FeatureServer"

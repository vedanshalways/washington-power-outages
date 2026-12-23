from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, GRAPHS = ROOT / "data/raw", ROOT / "data/processed", ROOT / "graphs"
CELL_M = 250          # square size in meters (try 500 too)
CRS = 32610           # meters
CITIES = ["Issaquah", "Sammamish", "Bellevue"]
SERVICES = "https://services.arcgis.com/Ej0PsM5Aw677QF1W/ArcGIS/rest/services"
BORDERS_URL = f"{SERVICES}/King_County_WFL1/FeatureServer/0"
TREES_URL = f"{SERVICES}/Tree_Canopy_2021_Tree_Points__forrealthistime/FeatureServer"

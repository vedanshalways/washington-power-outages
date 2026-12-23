"""Places named in public reports of the Dec 20, 2026 storm. For spot checks, NOT training labels.
Coordinates come from OpenStreetMap (data/raw/osm). type: outage = report says power was out."""
import geopandas as gpd
import pandas as pd
from config import *
SAM = "https://www.sammamish.us/news/snow-updates-for-december-2026/"
BEL = "https://bellevuewa.gov/city-news/snowstorm-12-20-26"
FOX = "https://www.fox13seattle.com/news/issaquah-outages-downed-trees-christmas"
KOMO = "https://komonews.com/news/local/sammamish-power-outages-leave-thousands-in-the-dark-some-could-be-out-multiple-days-puget-sound-energy"
C = ["city", "place", "type", "reported", "report_time", "lat", "lon", "precision", "source"]
R = [
 ("Sammamish", "228th Ave SE, SE 4th St to the south end", "outage", "Power restored, signals working again", "2026-12-22 17:00", 47.60551, -122.03555, "north end of a long stretch", SAM),
 ("Issaquah", "Squak Mountain, street not named", "outage", "Some homes still out; trees and lines down", "2026-12-22 18:00", None, None, "neighborhood only, no point given", FOX),
 ("Sammamish", "SE Duthie Hill Rd and SE Issaquah-Beaver Lake Rd", "line_down", "Trees took out lines and a signal", "2026-12-21 16:25", 47.57543, -121.98805, "intersection", KOMO),
 ("Sammamish", "SE 32nd St by Beaver Lake Middle School", "line_low", "Low wires, raised by crews", "2026-12-22 17:00", 47.5793, -122.0052, "school location", SAM),
 ("Bellevue", "Coal Creek Pkwy, Forest Dr to SE 66th St", "line_down", "Pole and lines down across the road", "2026-12-22 morning", 47.55714, -122.16582, "north end of the stretch", BEL),
 ("Bellevue", "132nd/134th Ave NE at NE 40th St", "line_down", "Tree and lines blocking the road", "2026-12-22 morning", 47.6461, -122.16306, "intersection", BEL),
 ("Bellevue", "W Lake Sammamish Pkwy NE, NE 24th St to Northup Way", "line_down", "Tree and lines blocking the road", "2026-12-22 morning", 47.63111, -122.08845, "north end of the stretch", BEL),
 ("Bellevue", "Lakemont Blvd, SE Newport Way to 171st Ave SE", "tree_down", "Closed while crews removed trees", "2026-12-21 morning", 47.56304, -122.09912, "east end of the stretch", BEL),
]
d = pd.DataFrame(R, columns=C)
g = gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d.lon, d.lat), crs=4326).to_crs(CRS)
grid = gpd.read_parquet(PROC / "grid.parquet")[["cell_id", "geometry"]]
d["cell_id"] = g.sjoin(grid, how="left", predicate="within").groupby(level=0).cell_id.first()
d.to_csv(PROC / "reported_spots.csv", index=False)
print(d[["city", "place", "type", "cell_id"]].to_string()); print(len(grid), "squares")

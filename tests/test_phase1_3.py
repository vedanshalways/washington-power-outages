import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import PROC, RAW
F = pd.read_parquet(PROC / "features.parquet"); L = pd.read_parquet(PROC / "labels.parquet")

def test_same_squares_everywhere():
    assert F.cell_id.is_unique and set(F.cell_id) == set(L.cell_id)

def test_no_blanks_in_usable_squares():
    assert not F[F.usable].isna().any().any()

def test_no_outage_columns_in_features():
    assert not [c for c in F.columns if "out" in c or "lost" in c or "customer" in c]

def test_forecast_predates_first_outage():
    o = pd.read_parquet(PROC / "outages_all_shapes.parquet", columns=["Start time"])
    first = pd.to_datetime("2026/" + o["Start time"], format="%Y/%m/%d %I:%M %p").min()
    t = json.loads((RAW / "forecast_hrrr_run_dec20_12utc.json").read_text())[0]["hourly"]["time"][0]
    assert pd.Timestamp(t) == pd.Timestamp("2026-12-20 04:00") < first

def test_elevation_matches_known_places():
    # heights from CONTEXT.md; a 250 m square's average should land within 120 ft
    import geopandas as gpd
    g = gpd.read_parquet(PROC / "features.parquet")
    assert g[g.usable].elev_max_ft.between(0, 1700).all()
    n = g[g.elev_max_ft.isna()]
    assert (2 * n.area / n.length).max() < 10   # only strips thinner than one 10 m height pixel
    known = {"downtown Issaquah": (-122.0326, 47.5301, 102), "Sammamish City Hall": (-122.0356, 47.6017, 518),
             "Crossroads": (-122.128, 47.617, 387), "downtown Bellevue": (-122.2007, 47.6101, 171)}
    for name, (x, y, ft) in known.items():
        pt = gpd.GeoSeries(gpd.points_from_xy([x], [y]), crs=4326).to_crs(g.crs)[0]
        assert abs(g[g.contains(pt)].elev_mean_ft.iloc[0] - ft) < 120, name

def test_labels_are_the_half_covered_rule():
    assert ((L.share_out_ever >= .5) == L.lost_power).all() and L.share_out_ever.between(0, 1).all()

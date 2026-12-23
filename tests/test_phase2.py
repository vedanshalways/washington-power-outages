import sys
from pathlib import Path
import geopandas as gpd
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import PROC, CITIES
from phase2_grid import borders

KNOWN = {"Issaquah": (352032, 216247, 121358), "Sammamish": (582322, 222990, 149846), "Bellevue": (808390, 321447, 163784)}

@pytest.mark.parametrize("city", CITIES)
def test_totals_within_1pct(city):
    row = pd.read_csv(PROC / "tree_city_totals.csv", index_col="city").loc[city]
    for col, want in zip(["trees", "conifer", "tall100"], KNOWN[city]):
        assert row[col] == pytest.approx(want, rel=0.01), col

def test_no_missing_or_repeated_squares():
    g, f = (gpd.read_parquet(PROC / n) for n in ("grid.parquet", "tree_features.parquet"))
    assert f.cell_id.is_unique and set(f.cell_id) == set(g.cell_id)
    assert f.area.sum() == pytest.approx(borders().area.sum(), rel=1e-6)

def test_square_sums_match_city_totals():
    f = gpd.read_parquet(PROC / "tree_features.parquet")
    s = pd.read_csv(PROC / "tree_city_totals.csv", index_col="city")
    assert (f.groupby("city").trees.sum() == s.trees).all()
    assert (f.groupby("city").trees_100ft.sum() == s.tall100).all()
